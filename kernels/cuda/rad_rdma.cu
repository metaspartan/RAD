#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

typedef struct __attribute__((aligned(128))) {
    volatile uint64_t dev_seq;
    uint32_t gpu_poll;
    uint32_t n_rails;
    uint32_t dual_thresh;
    uint32_t pad_cfg;
    uint64_t recv_footer_base;
    uint64_t send_base;
    uint64_t recv_base;
    uint64_t buf_bytes;
    uint64_t pad0[9];
    volatile uint64_t gpu_ready_seq;
    volatile uint32_t gpu_slot;
    volatile uint32_t gpu_nbytes;
    uint64_t pad1[14];
    volatile uint64_t cpu_done_seq;
    volatile uint32_t fault;
    uint32_t pad2;
    uint64_t pad3[14];
    volatile uint64_t entries[16];
} RadRdmaRingCtrl;

typedef struct {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t addr;
    uint8_t gid[16];
} RadRdmaInfo;

typedef struct {
    uint32_t n_rails;
    uint32_t has_ctrl;
    uint32_t has_cmd;
    uint32_t pad0;
    RadRdmaInfo rail[2];
    RadRdmaInfo ctrl_rail;
    RadRdmaInfo cmd_rail;
} RadRdmaDualInfo;

typedef struct {
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* scq;
    struct ibv_cq* rcq;
    struct ibv_qp* qp;
    struct ibv_mr* send_mr;
    struct ibv_mr* recv_mr;
    uint32_t remote_rkey;
    uint64_t remote_addr;
    uint8_t gid_index;
    uint64_t seq;
    uint64_t last_sig_seq;
    uint64_t completed_seq;
    uint64_t slot_seq[6];
    uint32_t recv_pending;
    uint32_t recv_ring_idx;
    uint32_t pending_sig;
    uint32_t max_inline;
} RadRdmaRail;

typedef struct {
    int n_rails;
    int dual_thresh;
    RadRdmaRail rails[2];
    RadRdmaRail ctrl_rail;
    RadRdmaRail cmd_rail;
    int has_ctrl;
    int has_cmd;
    uint8_t* send_buf;
    uint8_t* recv_buf;
    uint8_t* ctrl_send_buf;
    uint8_t* ctrl_recv_buf;
    uint8_t* cmd_send_buf;
    uint8_t* cmd_recv_buf;
    uint64_t cmd_prod_seq;
    uint64_t cmd_cons_seq;
    uint64_t cmd_ack_seq;
    uint64_t cmd_slot_seq[64];
    void* send_dptr;
    void* recv_dptr;
    size_t buf_bytes;
    size_t footer_off;
    int gpu_poll;
    RadRdmaRingCtrl* ring_ctrl;
    RadRdmaRingCtrl* ring_ctrl_dptr;
    pthread_t proxy_thread;
    int proxy_started;
    int ring_active;
    volatile int proxy_stop;
} RadRdmaCtx;

static inline void rad_cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

static inline uint64_t rad_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
}

__device__ __forceinline__ uint64_t rad_rdma_dev_slot_off(const RadRdmaRingCtrl* ctrl, uint32_t slot) {
    if (slot == 1u) return ctrl->buf_bytes;
    if (slot == 2u) return ctrl->buf_bytes * 2ULL;
    if (slot == 3u) return ctrl->buf_bytes * 2ULL + 524288ULL;
    if (slot == 4u) return 1048576ULL;
    if (slot == 5u) return ctrl->buf_bytes + 1048576ULL;
    return 0ULL;
}

__device__ __forceinline__ void rad_rdma_gpu_submit_and_wait(
    RadRdmaRingCtrl* ctrl,
    uint32_t slot,
    uint32_t nbytes,
    uint64_t next
) {
    const uint64_t tag = next ^ 0xA55A5AA513579BDFULL;
    const uint64_t off = rad_rdma_dev_slot_off(ctrl, slot);
    const uint64_t max_bytes = (slot == 2u || slot == 3u) ? 524288ULL : ((slot >= 4u) ? (ctrl->buf_bytes - 1048576ULL) : ctrl->buf_bytes);
    const uint32_t foff = (nbytes + 7u) & ~7u;
    const int inline_f = ((uint64_t)foff + 8ULL <= max_bytes) ? 1 : 0;
    const int use_dual = (ctrl->n_rails == 2u && nbytes >= ctrl->dual_thresh) ? 1 : 0;

    const uint32_t eidx = (uint32_t)((next - 1ULL) & 15ULL);
    ctrl->entries[eidx] = (uint64_t)slot | ((uint64_t)nbytes << 32);
    __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
    ctrl->gpu_ready_seq = next;
    __threadfence_system();
#endif

    uint64_t* f0;
    uint64_t* f1;
    if (!use_dual) {
        f0 = inline_f
            ? reinterpret_cast<uint64_t*>(ctrl->recv_base + off + (uint64_t)foff)
            : reinterpret_cast<uint64_t*>(ctrl->recv_footer_base + ((uint64_t)slot * 2ULL) * 128ULL);
        f1 = f0;
    } else {
        f0 = reinterpret_cast<uint64_t*>(ctrl->recv_footer_base + ((uint64_t)slot * 2ULL) * 128ULL);
        f1 = inline_f
            ? reinterpret_cast<uint64_t*>(ctrl->recv_base + off + (uint64_t)foff)
            : reinterpret_cast<uint64_t*>(ctrl->recv_footer_base + ((uint64_t)slot * 2ULL + 1ULL) * 128ULL);
    }

    uint32_t spins = 0u;
    for (;;) {
        uint64_t v0 = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v0) : "l"(f0) : "memory");
#else
        v0 = *(const volatile uint64_t*)f0;
        __threadfence_system();
#endif
        if (v0 == tag) {
            if (!use_dual) {
                return;
            }
            uint64_t v1 = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v1) : "l"(f1) : "memory");
#else
            v1 = *(const volatile uint64_t*)f1;
            __threadfence_system();
#endif
            if (v1 == tag) {
                return;
            }
        }
        if ((spins & 63u) == 0u) {
            uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
            flt = ctrl->fault;
#endif
            if (flt != 0u) return;
        }
        if (++spins >= 120000000u) {
            atomicOr_system((uint32_t*)&ctrl->fault, 1u);
            __threadfence_system();
            return;
        }
        if (spins > 8192u) __nanosleep(32u);
    }
}

__global__ void __launch_bounds__(32, 1) rad_rdma_ring_exchange_k(
    RadRdmaRingCtrl* __restrict__ ctrl,
    uint32_t slot,
    uint32_t nbytes
) {
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
        ctrl->dev_seq = next;
        if (ctrl->gpu_poll != 0u) {
            rad_rdma_gpu_submit_and_wait(ctrl, slot, nbytes, next);
            return;
        }
        ctrl->gpu_slot = slot;
        ctrl->gpu_nbytes = nbytes;
        __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
        ctrl->gpu_ready_seq = next;
        __threadfence_system();
#endif
        uint32_t spins = 0u;
        for (;;) {
            uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
            done = ctrl->cpu_done_seq;
            __threadfence_system();
#endif
            if (done >= next) {
                return;
            }
            if ((spins & 63u) == 0u) {
                uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                flt = ctrl->fault;
#endif
                if (flt != 0u) return;
            }
            if (++spins >= 120000000u) {
                atomicOr_system((uint32_t*)&ctrl->fault, 1u);
                __threadfence_system();
                return;
            }
            if (spins > 8192u) __nanosleep(32u);
        }
    }
}

template <int NT>
__device__ __forceinline__ uint32_t rad_bcast_u32_0(uint32_t val) {
    __shared__ uint32_t s_val;
    if (threadIdx.x == 0) s_val = val;
    __syncthreads();
    return s_val;
}

template <>
__device__ __forceinline__ uint32_t rad_bcast_u32_0<32>(uint32_t val) {
    return __shfl_sync(0xFFFFFFFFu, val, 0);
}

template <int NT>
__global__ void __launch_bounds__(NT, 1) rad_rdma_ring_xchg_inline_k(
    RadRdmaRingCtrl* __restrict__ ctrl,
    uint32_t* __restrict__ send_slot,
    const uint32_t* __restrict__ recv_slot,
    const uint32_t* __restrict__ src_u32,
    uint32_t* __restrict__ dst_u32,
    uint32_t slot,
    uint32_t nbytes
) {
    uint32_t gp = ctrl->gpu_poll;
    uint32_t dyn_slot = slot;
    uint32_t u32_off = 0u;
    uint64_t next = 0ULL;
    if (gp != 0u) {
        if (threadIdx.x == 0) {
            next = ctrl->dev_seq + 1ULL;
        }
        uint32_t next_lo = rad_bcast_u32_0<NT>((uint32_t)next);
        dyn_slot = 2u + (next_lo & 1u);
        u32_off = (dyn_slot == 3u) ? 131072u : 0u;
    }
    uint32_t* s_dst = send_slot + u32_off;
    const uint32_t* r_src = recv_slot + u32_off;
    uint32_t n_u32 = (nbytes + 3u) >> 2;
    uint32_t n_u4 = nbytes >> 4;
    if ((((uintptr_t)s_dst | (uintptr_t)src_u32) & 15u) == 0u) {
        uint4* s_dst4 = reinterpret_cast<uint4*>(s_dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src_u32);
        for (uint32_t i = threadIdx.x; i < n_u4; i += (uint32_t)NT) {
            s_dst4[i] = src4[i];
        }
        for (uint32_t i = (n_u4 << 2) + threadIdx.x; i < n_u32; i += (uint32_t)NT) {
            s_dst[i] = src_u32[i];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n_u32; i += (uint32_t)NT) {
            s_dst[i] = src_u32[i];
        }
    }
    if constexpr (NT > 32) {
        __syncthreads();
    } else {
        __syncwarp();
    }
    if (threadIdx.x == 0) {
        if (gp != 0u) {
            ctrl->dev_seq = next;
            rad_rdma_gpu_submit_and_wait(ctrl, dyn_slot, nbytes, next);
        } else {
            next = ctrl->dev_seq + 1ULL;
            ctrl->dev_seq = next;
            ctrl->gpu_slot = slot;
            ctrl->gpu_nbytes = nbytes;
            __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
            ctrl->gpu_ready_seq = next;
            __threadfence_system();
#endif
            uint32_t spins = 0u;
            for (;;) {
                uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
                done = ctrl->cpu_done_seq;
                __threadfence_system();
#endif
                if (done >= next) {
                    break;
                }
                if ((spins & 63u) == 0u) {
                    uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                    flt = ctrl->fault;
#endif
                    if (flt != 0u) break;
                }
                if (++spins >= 120000000u) {
                    atomicOr_system((uint32_t*)&ctrl->fault, 1u);
                    __threadfence_system();
                    break;
                }
                if (spins > 8192u) __nanosleep(32u);
            }
        }
    }
    if constexpr (NT > 32) {
        __syncthreads();
    } else {
        __syncwarp();
    }
    if ((((uintptr_t)r_src | (uintptr_t)dst_u32) & 15u) == 0u) {
        const uint4* r_src4 = reinterpret_cast<const uint4*>(r_src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst_u32);
        for (uint32_t i = threadIdx.x; i < n_u4; i += (uint32_t)NT) {
            dst4[i] = __ldcv(r_src4 + i);
        }
        for (uint32_t i = (n_u4 << 2) + threadIdx.x; i < n_u32; i += (uint32_t)NT) {
            dst_u32[i] = __ldcv(r_src + i);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n_u32; i += (uint32_t)NT) {
            dst_u32[i] = __ldcv(r_src + i);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_rdma_pack_b32_i8(
    const half* __restrict__ src,
    uint8_t* __restrict__ dst,
    int n_blk
) {
    int wid = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int stride = ((int)gridDim.x * blockDim.x) >> 5;
    for (int b = wid; b < n_blk; b += stride) {
        float v = __half2float(src[(size_t)b * 32ULL + lane]);
        float am = fabsf(v);
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, s));
        }
        float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q = __float2int_rn(fminf(fmaxf(v * inv, -127.0f), 127.0f));
        uint8_t* out = dst + (size_t)b * 36ULL;
        if (lane == 0) {
            *reinterpret_cast<half*>(out) = __float2half(sc);
            *reinterpret_cast<uint16_t*>(out + 2) = 0u;
        }
        out[4 + lane] = (uint8_t)(int8_t)q;
    }
}

__global__ void __launch_bounds__(256, 4) k_rdma_unpack_b32_i8(
    const uint8_t* __restrict__ src,
    half* __restrict__ dst,
    int n_blk
) {
    int wid = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int stride = ((int)gridDim.x * blockDim.x) >> 5;
    for (int b = wid; b < n_blk; b += stride) {
        const uint8_t* in = src + (size_t)b * 36ULL;
        float sc = 0.0f;
        if (lane == 0) {
            uint16_t sh = __ldcv(reinterpret_cast<const uint16_t*>(in));
            sc = __half2float(*reinterpret_cast<const half*>(&sh));
        }
        sc = __shfl_sync(0xFFFFFFFFu, sc, 0);
        int8_t q = (int8_t)__ldcv(in + 4 + lane);
        dst[(size_t)b * 32ULL + lane] = __float2half((float)q * sc);
    }
}

template <int NT>
__global__ void __launch_bounds__(NT, 1) rad_rdma_ring_xchg_inline_b32_i8_k(
    RadRdmaRingCtrl* __restrict__ ctrl,
    uint8_t* __restrict__ send_slot,
    const uint8_t* __restrict__ recv_slot,
    const half* __restrict__ src_f16,
    half* __restrict__ dst_f16,
    uint32_t slot,
    uint32_t n_blk,
    uint32_t comp_bytes
) {
    uint32_t gp = ctrl->gpu_poll;
    uint32_t dyn_slot = slot;
    uint32_t byte_off = 0u;
    uint64_t next = 0ULL;
    if (gp != 0u) {
        if (threadIdx.x == 0) {
            next = ctrl->dev_seq + 1ULL;
        }
        uint32_t next_lo = rad_bcast_u32_0<NT>((uint32_t)next);
        dyn_slot = 2u + (next_lo & 1u);
        byte_off = (dyn_slot == 3u) ? 524288u : 0u;
    }
    uint8_t* s_dst = send_slot + byte_off;
    const uint8_t* r_src = recv_slot + byte_off;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_warps = (uint32_t)NT >> 5;
    for (uint32_t b = warp; b < n_blk; b += n_warps) {
        float v = __half2float(src_f16[(size_t)b * 32ULL + lane]);
        float am = fabsf(v);
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, s));
        }
        float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int q = __float2int_rn(fminf(fmaxf(v * inv, -127.0f), 127.0f));
        uint8_t* out = s_dst + (size_t)b * 36ULL;
        if (lane == 0u) {
            *reinterpret_cast<half*>(out) = __float2half(sc);
            *reinterpret_cast<uint16_t*>(out + 2) = 0u;
        }
        out[4 + lane] = (uint8_t)(int8_t)q;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (gp != 0u) {
            ctrl->dev_seq = next;
            rad_rdma_gpu_submit_and_wait(ctrl, dyn_slot, comp_bytes, next);
        } else {
            next = ctrl->dev_seq + 1ULL;
            ctrl->dev_seq = next;
            ctrl->gpu_slot = slot;
            ctrl->gpu_nbytes = comp_bytes;
            __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
#else
            ctrl->gpu_ready_seq = next;
            __threadfence_system();
#endif
            uint32_t spins = 0u;
            for (;;) {
                uint64_t done = 0ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
#else
                done = ctrl->cpu_done_seq;
                __threadfence_system();
#endif
                if (done >= next) break;
                if ((spins & 63u) == 0u) {
                    uint32_t flt = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
#else
                    flt = ctrl->fault;
#endif
                    if (flt != 0u) break;
                }
                if (++spins >= 120000000u) {
                    atomicOr_system((uint32_t*)&ctrl->fault, 1u);
                    __threadfence_system();
                    break;
                }
                if (spins > 8192u) __nanosleep(32u);
            }
        }
    }
    __syncthreads();
    for (uint32_t b = warp; b < n_blk; b += n_warps) {
        const uint8_t* in = r_src + (size_t)b * 36ULL;
        float sc = 0.0f;
        if (lane == 0u) {
            uint16_t sh = __ldcv(reinterpret_cast<const uint16_t*>(in));
            sc = __half2float(*reinterpret_cast<const half*>(&sh));
        }
        sc = __shfl_sync(0xFFFFFFFFu, sc, 0);
        int8_t q = (int8_t)__ldcv(in + 4 + lane);
        dst_f16[(size_t)b * 32ULL + lane] = __float2half((float)q * sc);
    }
}

static int find_roce_v2_gid(struct ibv_context* ctx, uint8_t port, union ibv_gid* out_gid) {
    int fallback = -1;
    union ibv_gid fb_gid;
    for (int i = 0; i < 16; ++i) {
        union ibv_gid g;
        if (ibv_query_gid(ctx, port, i, &g) != 0) continue;
        if (g.raw[10] == 0xff && g.raw[11] == 0xff && g.raw[12] == 10 && g.raw[13] == 100) {
            if (i == 3) {
                *out_gid = g;
                return i;
            }
            if (fallback < 0 && (i == 2 || i == 1)) {
                fallback = i;
                fb_gid = g;
            }
        }
    }
    if (fallback >= 0) {
        *out_gid = fb_gid;
        return fallback;
    }
    if (ibv_query_gid(ctx, port, 3, out_gid) == 0) return 3;
    if (ibv_query_gid(ctx, port, 1, out_gid) == 0) return 1;
    ibv_query_gid(ctx, port, 0, out_gid);
    return 0;
}

static struct ibv_device* find_ib_dev(struct ibv_device** dev_list, int num_devs, const char* dev_name, int allow_any) {
    if (dev_name && dev_name[0]) {
        for (int i = 0; i < num_devs; ++i) {
            const char* name = ibv_get_device_name(dev_list[i]);
            if (strcmp(name, dev_name) == 0) {
                struct ibv_context* tc = ibv_open_device(dev_list[i]);
                if (!tc) continue;
                struct ibv_port_attr pa;
                int ok = (ibv_query_port(tc, 1, &pa) == 0 && pa.state == IBV_PORT_ACTIVE);
                ibv_close_device(tc);
                if (ok) return dev_list[i];
            }
        }
    }
    if (!allow_any) return NULL;
    for (int i = 0; i < num_devs; ++i) {
        struct ibv_context* tc = ibv_open_device(dev_list[i]);
        if (!tc) continue;
        struct ibv_port_attr pa;
        int ok = (ibv_query_port(tc, 1, &pa) == 0 && pa.state == IBV_PORT_ACTIVE);
        ibv_close_device(tc);
        if (ok) return dev_list[i];
    }
    return NULL;
}

static int init_rail(
    RadRdmaRail* rl,
    struct ibv_device* dev,
    uint8_t* send_buf,
    uint8_t* recv_buf,
    size_t total_bytes,
    RadRdmaInfo* out_info
) {
    rl->ctx = ibv_open_device(dev);
    if (!rl->ctx) return -1;
    rl->pd = ibv_alloc_pd(rl->ctx);
    rl->scq = ibv_create_cq(rl->ctx, 128, NULL, NULL, 0);
    rl->rcq = ibv_create_cq(rl->ctx, 128, NULL, NULL, 0);
    if (!rl->pd || !rl->scq || !rl->rcq) return -2;

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    rl->send_mr = ibv_reg_mr(rl->pd, send_buf, total_bytes, access);
    rl->recv_mr = ibv_reg_mr(rl->pd, recv_buf, total_bytes, access);
    if (!rl->send_mr || !rl->recv_mr) return -3;

    struct ibv_qp_init_attr qia;
    memset(&qia, 0, sizeof(qia));
    qia.send_cq = rl->scq;
    qia.recv_cq = rl->rcq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 128;
    qia.cap.max_recv_wr = 128;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 528;
    rl->qp = ibv_create_qp(rl->pd, &qia);
    if (!rl->qp) {
        qia.cap.max_inline_data = 512;
        rl->qp = ibv_create_qp(rl->pd, &qia);
    }
    if (!rl->qp) return -4;
    rl->max_inline = qia.cap.max_inline_data;

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = access;
    if (ibv_modify_qp(rl->qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        return -5;
    }

    union ibv_gid gid;
    rl->gid_index = (uint8_t)find_roce_v2_gid(rl->ctx, 1, &gid);
    out_info->qpn = rl->qp->qp_num;
    out_info->psn = 0x12345;
    out_info->rkey = rl->recv_mr->rkey;
    out_info->addr = (uint64_t)(uintptr_t)recv_buf;
    memcpy(out_info->gid, gid.raw, 16);
    return 0;
}

static void close_rail(RadRdmaRail* rl) {
    if (rl->qp) ibv_destroy_qp(rl->qp);
    if (rl->scq) ibv_destroy_cq(rl->scq);
    if (rl->rcq) ibv_destroy_cq(rl->rcq);
    if (rl->send_mr) ibv_dereg_mr(rl->send_mr);
    if (rl->recv_mr) ibv_dereg_mr(rl->recv_mr);
    if (rl->pd) ibv_dealloc_pd(rl->pd);
    if (rl->ctx) ibv_close_device(rl->ctx);
    memset(rl, 0, sizeof(*rl));
}

static int connect_rail(RadRdmaRail* rl, const RadRdmaInfo* remote_info) {
    rl->remote_rkey = remote_info->rkey;
    rl->remote_addr = remote_info->addr;

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.dest_qp_num = remote_info->qpn;
    attr.rq_psn = remote_info->psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.sgid_index = rl->gid_index;
    attr.ah_attr.grh.hop_limit = 64;
    memcpy(attr.ah_attr.grh.dgid.raw, remote_info->gid, 16);

    int flags = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    if (ibv_modify_qp(rl->qp, &attr, flags) != 0) return -2;

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = 0x12345;
    attr.max_rd_atomic = 1;
    flags = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
    if (ibv_modify_qp(rl->qp, &attr, flags) != 0) return -3;

    struct ibv_recv_wr rwrs[64];
    struct ibv_recv_wr* bad_rwr = NULL;
    memset(rwrs, 0, sizeof(rwrs));
    for (int i = 0; i < 64; ++i) {
        rwrs[i].wr_id = (uint64_t)i;
        rwrs[i].next = (i + 1 < 64) ? &rwrs[i + 1] : NULL;
    }
    if (ibv_post_recv(rl->qp, &rwrs[0], &bad_rwr) != 0) return -4;
    rl->recv_pending = 0;
    rl->recv_ring_idx = 0;
    return 0;
}

static inline void rail_maybe_refill_recv(RadRdmaRail* rl) {
    rl->recv_pending++;
    if (rl->recv_pending >= 16u) {
        struct ibv_recv_wr rwrs[16];
        struct ibv_recv_wr* bad_rwr = NULL;
        memset(rwrs, 0, sizeof(rwrs));
        uint32_t base = rl->recv_ring_idx;
        for (int i = 0; i < 16; ++i) {
            rwrs[i].wr_id = (uint64_t)((base + (uint32_t)i) & 63u);
            rwrs[i].next = (i + 1 < 16) ? &rwrs[i + 1] : NULL;
        }
        ibv_post_recv(rl->qp, &rwrs[0], &bad_rwr);
        rl->recv_ring_idx = (base + 16u) & 63u;
        rl->recv_pending = 0;
    }
}

static inline size_t rdma_slot_offset(const RadRdmaCtx* r, int slot) {
    if (slot == 1) return r->buf_bytes;
    if (slot == 2) return r->buf_bytes * 2;
    if (slot == 3) return r->buf_bytes * 2 + 524288;
    if (slot == 4) return 1048576ULL;
    if (slot == 5) return r->buf_bytes + 1048576ULL;
    return 0;
}

static int rail_drain_nonblock(RadRdmaRail* rl) {
    struct ibv_wc swc;
    int n;
    while ((n = ibv_poll_cq(rl->scq, 1, &swc)) > 0) {
        if (swc.status != IBV_WC_SUCCESS) return -3;
        if (swc.wr_id > rl->completed_seq) rl->completed_seq = swc.wr_id;
        if (rl->pending_sig > 0) rl->pending_sig--;
    }
    return n < 0 ? -3 : 0;
}

static int rail_drain_until(RadRdmaRail* rl, uint64_t target_seq) {
    if (target_seq > rl->last_sig_seq) {
        if (rl->qp != NULL && rl->seq > rl->last_sig_seq) {
            struct ibv_send_wr fwr;
            struct ibv_send_wr* bad_wr = NULL;
            memset(&fwr, 0, sizeof(fwr));
            uint64_t fseq = ++rl->seq;
            fwr.wr_id = fseq;
            fwr.opcode = IBV_WR_RDMA_WRITE;
            fwr.send_flags = IBV_SEND_SIGNALED;
            fwr.wr.rdma.remote_addr = rl->remote_addr;
            fwr.wr.rdma.rkey = rl->remote_rkey;
            if (ibv_post_send(rl->qp, &fwr, &bad_wr) != 0) return -2;
            rl->last_sig_seq = fseq;
            rl->pending_sig++;
            target_seq = fseq;
        } else {
            target_seq = rl->last_sig_seq;
        }
    }
    while (rl->completed_seq < target_seq) {
        struct ibv_wc swc;
        int n = ibv_poll_cq(rl->scq, 1, &swc);
        if (n < 0) return -3;
        if (n == 0) {
            rad_cpu_relax();
            continue;
        }
        if (swc.status != IBV_WC_SUCCESS) return -3;
        if (swc.wr_id > rl->completed_seq) rl->completed_seq = swc.wr_id;
        if (rl->pending_sig > 0) rl->pending_sig--;
    }
    return 0;
}

static inline void rad_rdma_sync_proxy(RadRdmaCtx* r) {
    if (!r || !r->ring_active || !r->ring_ctrl) return;
    RadRdmaRingCtrl* ctrl = r->ring_ctrl;
    uint64_t target = __atomic_load_n(&ctrl->gpu_ready_seq, __ATOMIC_ACQUIRE);
    while (__atomic_load_n(&ctrl->cpu_done_seq, __ATOMIC_ACQUIRE) < target) {
        if (__atomic_load_n(&ctrl->fault, __ATOMIC_ACQUIRE) != 0u) break;
        rad_cpu_relax();
    }
}

static int rad_rdma_post_gpu_poll_1wr(
    RadRdmaCtx* r,
    RadRdmaRail* rl,
    size_t data_off,
    size_t total_len,
    int slot
) {
    int rc = rail_drain_nonblock(rl);
    if (rc != 0) return rc;
    while (rl->pending_sig >= 4u) {
        rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (rl->pending_sig >= 4u) rad_cpu_relax();
    }
    uint64_t seq = ++rl->seq;
    int is_inline = (total_len <= (size_t)rl->max_inline);
    int do_sig = ((seq & 15ULL) == 0ULL);

    struct ibv_sge sge;
    sge.addr = (uint64_t)(uintptr_t)(r->send_buf + data_off);
    sge.length = (uint32_t)total_len;
    sge.lkey = rl->send_mr->lkey;

    struct ibv_send_wr wr;
    struct ibv_send_wr* bad_wr = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = seq;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = (is_inline ? IBV_SEND_INLINE : 0u) | (do_sig ? IBV_SEND_SIGNALED : 0u);
    wr.wr.rdma.remote_addr = rl->remote_addr + data_off;
    wr.wr.rdma.rkey = rl->remote_rkey;
    if (ibv_post_send(rl->qp, &wr, &bad_wr) != 0) return -2;
    if (do_sig) {
        rl->last_sig_seq = seq;
        rl->pending_sig++;
    }
    if (!is_inline) rl->slot_seq[slot] = seq;
    return 0;
}

static int rad_rdma_post_gpu_poll_rail(
    RadRdmaCtx* r,
    RadRdmaRail* rl,
    size_t data_off,
    size_t data_len,
    int slot,
    int rail_idx,
    uint64_t tag
) {
    int rc = rail_drain_nonblock(rl);
    if (rc != 0) return rc;
    while (rl->pending_sig >= 4u) {
        rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (rl->pending_sig >= 4u) rad_cpu_relax();
    }
    size_t foff = r->footer_off + ((size_t)slot * 2ULL + (size_t)rail_idx) * 128ULL;
    *(uint64_t*)(r->send_buf + foff) = tag;

    uint64_t seq = ++rl->seq;
    int do_sig = ((seq & 15ULL) == 0ULL);

    struct ibv_sge sge1;
    sge1.addr = (uint64_t)(uintptr_t)(r->send_buf + foff);
    sge1.length = 8u;
    sge1.lkey = rl->send_mr->lkey;

    struct ibv_send_wr wr1;
    memset(&wr1, 0, sizeof(wr1));
    wr1.wr_id = seq;
    wr1.sg_list = &sge1;
    wr1.num_sge = 1;
    wr1.opcode = IBV_WR_RDMA_WRITE;
    wr1.send_flags = IBV_SEND_INLINE | (do_sig ? IBV_SEND_SIGNALED : 0u);
    wr1.wr.rdma.remote_addr = rl->remote_addr + foff;
    wr1.wr.rdma.rkey = rl->remote_rkey;

    struct ibv_send_wr* bad_wr = NULL;
    if (data_len > 0) {
        struct ibv_sge sge0;
        sge0.addr = (uint64_t)(uintptr_t)(r->send_buf + data_off);
        sge0.length = (uint32_t)data_len;
        sge0.lkey = rl->send_mr->lkey;

        struct ibv_send_wr wr0;
        memset(&wr0, 0, sizeof(wr0));
        wr0.wr_id = seq;
        wr0.next = &wr1;
        wr0.sg_list = &sge0;
        wr0.num_sge = 1;
        wr0.opcode = IBV_WR_RDMA_WRITE;
        wr0.send_flags = (data_len <= (size_t)rl->max_inline) ? IBV_SEND_INLINE : 0u;
        wr0.wr.rdma.remote_addr = rl->remote_addr + data_off;
        wr0.wr.rdma.rkey = rl->remote_rkey;
        if (ibv_post_send(rl->qp, &wr0, &bad_wr) != 0) return -2;
    } else {
        if (ibv_post_send(rl->qp, &wr1, &bad_wr) != 0) return -2;
    }
    if (do_sig) {
        rl->last_sig_seq = seq;
        rl->pending_sig++;
    }
    if (data_len > (size_t)rl->max_inline) rl->slot_seq[slot] = seq;
    return 0;
}

static int rad_rdma_post_gpu_poll(RadRdmaCtx* r, int n_bytes, int slot, uint64_t next) {
    size_t max_bytes = (slot == 2 || slot == 3) ? 524288 : ((slot >= 4) ? (r->buf_bytes - 1048576) : r->buf_bytes);
    if (!r || slot < 0 || slot >= 6 || n_bytes < 0 || (size_t)n_bytes > max_bytes) return -1;
    uint64_t tag = next ^ 0xA55A5AA513579BDFULL;
    size_t off = rdma_slot_offset(r, slot);
    size_t foff = ((size_t)n_bytes + 7ULL) & ~7ULL;
    int inline_f = (foff + 8ULL <= max_bytes);
    if (inline_f) {
        *(uint64_t*)(r->send_buf + off + foff) = tag;
    }
    int use_dual = (r->n_rails == 2 && n_bytes >= r->dual_thresh);
    if (!use_dual) {
        if (inline_f) {
            return rad_rdma_post_gpu_poll_1wr(r, &r->rails[0], off, foff + 8ULL, slot);
        }
        return rad_rdma_post_gpu_poll_rail(r, &r->rails[0], off, (size_t)n_bytes, slot, 0, tag);
    }
    size_t half0 = ((size_t)n_bytes >> 1) & ~(size_t)63;
    size_t half1 = (size_t)n_bytes - half0;
    int rc = rad_rdma_post_gpu_poll_rail(r, &r->rails[0], off, half0, slot, 0, tag);
    if (rc != 0) return rc;
    if (inline_f) {
        return rad_rdma_post_gpu_poll_1wr(r, &r->rails[1], off + half0, (foff + 8ULL) - half0, slot);
    }
    return rad_rdma_post_gpu_poll_rail(r, &r->rails[1], off + half0, half1, slot, 1, tag);
}

extern "C" int rad_rdma_exchange_mapped_slot(void* handle, int n_bytes, int slot);

extern "C" int rad_rdma_exchange_mapped_slot_impl(void* handle, int n_bytes, int slot, int do_barrier);

static void* rad_rdma_proxy_main(void* arg) {
    RadRdmaCtx* r = (RadRdmaCtx*)arg;
    RadRdmaRingCtrl* ctrl = r->ring_ctrl;
    cpu_set_t avail;
    if (sched_getaffinity(0, sizeof(avail), &avail) == 0) {
        const int prefs[5] = {6, 5, 16, 15, 4};
        for (int i = 0; i < 5; ++i) {
            if (CPU_ISSET(prefs[i], &avail)) {
                cpu_set_t pin;
                CPU_ZERO(&pin);
                CPU_SET(prefs[i], &pin);
                pthread_setaffinity_np(pthread_self(), sizeof(pin), &pin);
                break;
            }
        }
    }
    uint64_t cur_seq = 0;
    uint32_t idle_spins = 0;
    uint64_t last_active_us = 0;
    while (!__atomic_load_n(&r->proxy_stop, __ATOMIC_ACQUIRE)) {
        uint64_t ready = __atomic_load_n(&ctrl->gpu_ready_seq, __ATOMIC_ACQUIRE);
        if (ready > cur_seq) {
            if (r->gpu_poll) {
                while (cur_seq < ready) {
                    uint64_t next = cur_seq + 1ULL;
                    uint64_t ent = ctrl->entries[(next - 1ULL) & 15ULL];
                    int slot = (int)(ent & 0xFFFFFFFFULL);
                    int nbytes = (int)(ent >> 32);
                    int rc = rad_rdma_post_gpu_poll(r, nbytes, slot, next);
                    if (rc != 0) {
                        __atomic_store_n(&ctrl->fault, 2u, __ATOMIC_RELEASE);
                        return NULL;
                    }
                    cur_seq = next;
                    __atomic_store_n(&ctrl->cpu_done_seq, cur_seq, __ATOMIC_RELEASE);
                }
                idle_spins = 0;
                continue;
            }
            int slot = (int)ctrl->gpu_slot;
            int nbytes = (int)ctrl->gpu_nbytes;
            int rc = rad_rdma_exchange_mapped_slot_impl(r, nbytes, slot, 0);
#if defined(__aarch64__)
            asm volatile("dsb sy" ::: "memory");
#else
            __sync_synchronize();
#endif
            if (rc != 0) {
                __atomic_store_n(&ctrl->fault, 2u, __ATOMIC_RELEASE);
                break;
            }
            cur_seq = ready;
            __atomic_store_n(&ctrl->cpu_done_seq, cur_seq, __ATOMIC_RELEASE);
            idle_spins = 0;
        } else {
            if (++idle_spins >= 4096u) {
                if (idle_spins == 4096u) {
                    last_active_us = rad_now_us();
                } else if ((idle_spins & 4095u) == 0u) {
                    if (rad_now_us() - last_active_us > 500000ULL) {
                        usleep(250);
                    }
                }
            }
            rad_cpu_relax();
        }
    }
    return NULL;
}

extern "C" {

void* rad_rdma_init_dual(const char* dev0, const char* dev1, size_t buf_bytes, RadRdmaDualInfo* local_info) {
    memset(local_info, 0, sizeof(*local_info));
    int num_devs = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs == 0) return NULL;

    struct ibv_device* d0 = find_ib_dev(dev_list, num_devs, dev0, 1);
    if (!d0) {
        ibv_free_device_list(dev_list);
        return NULL;
    }
    struct ibv_device* d1 = NULL;
    const char* single_env = getenv("RAD_RDMA_SINGLE_RAIL");
    if (!(single_env && single_env[0] == '1')) {
        d1 = find_ib_dev(dev_list, num_devs, dev1, 0);
        if (d1 == d0) d1 = NULL;
    }

    RadRdmaCtx* r = (RadRdmaCtx*)calloc(1, sizeof(RadRdmaCtx));
    r->buf_bytes = buf_bytes;
    r->dual_thresh = 16384;
    const char* th_env = getenv("RAD_RDMA_DUAL_THRESH");
    if (th_env && th_env[0]) {
        int tv = atoi(th_env);
        if (tv >= 4096) r->dual_thresh = tv;
    }
    size_t footer_off = buf_bytes * 2 + 1048576;
    size_t total_bytes = footer_off + 4096;
    r->footer_off = footer_off;
    if (cudaHostAlloc((void**)&r->send_buf, total_bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**)&r->recv_buf, total_bytes, cudaHostAllocMapped) != cudaSuccess) {
        ibv_free_device_list(dev_list);
        if (r->send_buf) cudaFreeHost(r->send_buf);
        if (r->recv_buf) cudaFreeHost(r->recv_buf);
        free(r);
        return NULL;
    }
    cudaHostGetDevicePointer(&r->send_dptr, r->send_buf, 0);
    cudaHostGetDevicePointer(&r->recv_dptr, r->recv_buf, 0);
    memset(r->send_buf, 0, total_bytes);
    memset(r->recv_buf, 0, total_bytes);

    if (init_rail(&r->rails[0], d0, r->send_buf, r->recv_buf, total_bytes, &local_info->rail[0]) != 0) {
        close_rail(&r->rails[0]);
        ibv_free_device_list(dev_list);
        cudaFreeHost(r->send_buf);
        cudaFreeHost(r->recv_buf);
        free(r);
        return NULL;
    }
    r->n_rails = 1;
    if (d1 != NULL) {
        if (init_rail(&r->rails[1], d1, r->send_buf, r->recv_buf, total_bytes, &local_info->rail[1]) == 0) {
            r->n_rails = 2;
        } else {
            close_rail(&r->rails[1]);
        }
    }
    const size_t ctrl_bytes = 1048576ULL;
    if (cudaHostAlloc((void**)&r->ctrl_send_buf, ctrl_bytes, cudaHostAllocMapped) == cudaSuccess &&
        cudaHostAlloc((void**)&r->ctrl_recv_buf, ctrl_bytes, cudaHostAllocMapped) == cudaSuccess) {
        memset(r->ctrl_send_buf, 0, ctrl_bytes);
        memset(r->ctrl_recv_buf, 0, ctrl_bytes);
        if (init_rail(&r->ctrl_rail, d0, r->ctrl_send_buf, r->ctrl_recv_buf, ctrl_bytes, &local_info->ctrl_rail) == 0) {
            r->has_ctrl = 1;
            local_info->has_ctrl = 1u;
        } else {
            close_rail(&r->ctrl_rail);
            cudaFreeHost(r->ctrl_send_buf);
            cudaFreeHost(r->ctrl_recv_buf);
            r->ctrl_send_buf = NULL;
            r->ctrl_recv_buf = NULL;
        }
    } else {
        if (r->ctrl_send_buf) cudaFreeHost(r->ctrl_send_buf);
        if (r->ctrl_recv_buf) cudaFreeHost(r->ctrl_recv_buf);
        r->ctrl_send_buf = NULL;
        r->ctrl_recv_buf = NULL;
    }
    const char* cmd_env = getenv("RAD_RDMA_CMD");
    int want_cmd = (cmd_env == NULL) || (atoi(cmd_env) != 0);
    if (want_cmd) {
        const size_t cmd_bytes = 262208ULL;
        if (cudaHostAlloc((void**)&r->cmd_send_buf, cmd_bytes, cudaHostAllocMapped) == cudaSuccess &&
            cudaHostAlloc((void**)&r->cmd_recv_buf, cmd_bytes, cudaHostAllocMapped) == cudaSuccess) {
            memset(r->cmd_send_buf, 0, cmd_bytes);
            memset(r->cmd_recv_buf, 0, cmd_bytes);
            if (init_rail(&r->cmd_rail, d0, r->cmd_send_buf, r->cmd_recv_buf, cmd_bytes, &local_info->cmd_rail) == 0) {
                r->has_cmd = 1;
                local_info->has_cmd = 1u;
            } else {
                close_rail(&r->cmd_rail);
                cudaFreeHost(r->cmd_send_buf);
                cudaFreeHost(r->cmd_recv_buf);
                r->cmd_send_buf = NULL;
                r->cmd_recv_buf = NULL;
            }
        } else {
            if (r->cmd_send_buf) cudaFreeHost(r->cmd_send_buf);
            if (r->cmd_recv_buf) cudaFreeHost(r->cmd_recv_buf);
            r->cmd_send_buf = NULL;
            r->cmd_recv_buf = NULL;
        }
    }
    ibv_free_device_list(dev_list);
    local_info->n_rails = (uint32_t)r->n_rails;
    return (void*)r;
}

int rad_rdma_connect_dual(void* handle, const RadRdmaDualInfo* remote_info) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || !remote_info || remote_info->n_rails < 1) return -1;
    int rc = connect_rail(&r->rails[0], &remote_info->rail[0]);
    if (rc != 0) return rc;
    if (r->n_rails == 2 && remote_info->n_rails >= 2) {
        if (connect_rail(&r->rails[1], &remote_info->rail[1]) != 0) {
            close_rail(&r->rails[1]);
            r->n_rails = 1;
        }
    } else if (r->n_rails == 2) {
        close_rail(&r->rails[1]);
        r->n_rails = 1;
    }
    if (r->has_ctrl && remote_info->has_ctrl != 0u) {
        if (connect_rail(&r->ctrl_rail, &remote_info->ctrl_rail) != 0) {
            close_rail(&r->ctrl_rail);
            r->has_ctrl = 0;
        }
    } else if (r->has_ctrl) {
        close_rail(&r->ctrl_rail);
        r->has_ctrl = 0;
    }
    if (r->has_cmd && remote_info->has_cmd != 0u) {
        if (connect_rail(&r->cmd_rail, &remote_info->cmd_rail) != 0) {
            close_rail(&r->cmd_rail);
            r->has_cmd = 0;
        }
    } else if (r->has_cmd) {
        close_rail(&r->cmd_rail);
        r->has_cmd = 0;
    }
    if (r->n_rails > 0) {
        const char* ring_env = getenv("RAD_ROCE_RING");
        int want_ring = (ring_env == NULL) || (atoi(ring_env) != 0);
        if (want_ring) {
            const char* gpoll_env = getenv("RAD_RDMA_GPU_POLL");
            int want_gpoll = (gpoll_env != NULL) ? (atoi(gpoll_env) != 0) : 0;
            if (cudaHostAlloc((void**)&r->ring_ctrl, sizeof(RadRdmaRingCtrl), cudaHostAllocMapped) == cudaSuccess) {
                memset(r->ring_ctrl, 0, sizeof(RadRdmaRingCtrl));
                r->gpu_poll = want_gpoll;
                r->ring_ctrl->gpu_poll = (uint32_t)want_gpoll;
                r->ring_ctrl->n_rails = (uint32_t)r->n_rails;
                r->ring_ctrl->dual_thresh = (uint32_t)r->dual_thresh;
                r->ring_ctrl->recv_footer_base = (uint64_t)(uintptr_t)((uint8_t*)r->recv_dptr + r->footer_off);
                r->ring_ctrl->send_base = (uint64_t)(uintptr_t)r->send_dptr;
                r->ring_ctrl->recv_base = (uint64_t)(uintptr_t)r->recv_dptr;
                r->ring_ctrl->buf_bytes = (uint64_t)r->buf_bytes;
                cudaHostGetDevicePointer((void**)&r->ring_ctrl_dptr, r->ring_ctrl, 0);
                r->proxy_stop = 0;
                if (pthread_create(&r->proxy_thread, NULL, rad_rdma_proxy_main, r) == 0) {
                    r->proxy_started = 1;
                    r->ring_active = 1;
                } else {
                    cudaFreeHost(r->ring_ctrl);
                    r->ring_ctrl = NULL;
                    r->ring_ctrl_dptr = NULL;
                }
            }
        }
    }
    return 0;
}

int rad_rdma_ring_active(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return (r && r->ring_active && r->ring_ctrl_dptr) ? 1 : 0;
}

void rad_rdma_ring_enqueue(void* handle, int slot, int n_bytes, cudaStream_t stream) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || !r->ring_active || !r->ring_ctrl_dptr) return;
    static int ring_i8_min = -1;
    if (ring_i8_min < 0) {
        const char* en = getenv("RAD_RDMA_RING_I8");
        if (en != NULL && atoi(en) != 0) {
            const char* mv = getenv("RAD_RDMA_RING_I8_MIN");
            ring_i8_min = (mv && mv[0]) ? atoi(mv) : 163840;
            if (ring_i8_min < 4096) ring_i8_min = 4096;
        } else {
            ring_i8_min = 1 << 30;
        }
    }
    if ((slot == 0 || slot == 1)
        && n_bytes >= ring_i8_min
        && (n_bytes & 63) == 0
        && r->buf_bytes >= 2097152ULL
        && (size_t)n_bytes <= 1048576ULL) {
        int n_blk = n_bytes >> 6;
        int comp_bytes = ((n_blk * 36) + 63) & ~63;
        int cslot = slot + 4;
        size_t raw_off = rdma_slot_offset(r, slot);
        size_t cmp_off = rdma_slot_offset(r, cslot);
        const half* s_raw = (const half*)((const uint8_t*)r->send_dptr + raw_off);
        uint8_t* s_cmp = (uint8_t*)r->send_dptr + cmp_off;
        const uint8_t* r_cmp = (const uint8_t*)r->recv_dptr + cmp_off;
        half* r_raw = (half*)((uint8_t*)r->recv_dptr + raw_off);
        int grid = (n_blk + 7) / 8;
        if (grid > 192) grid = 192;
        if (grid < 1) grid = 1;
        k_rdma_pack_b32_i8<<<grid, 256, 0, stream>>>(s_raw, s_cmp, n_blk);
        rad_rdma_ring_exchange_k<<<1, 32, 0, stream>>>(r->ring_ctrl_dptr, (uint32_t)cslot, (uint32_t)comp_bytes);
        k_rdma_unpack_b32_i8<<<grid, 256, 0, stream>>>(r_cmp, r_raw, n_blk);
        return;
    }
    rad_rdma_ring_exchange_k<<<1, 32, 0, stream>>>(r->ring_ctrl_dptr, (uint32_t)slot, (uint32_t)n_bytes);
}

void rad_rdma_ring_exchange_inline(
    void* handle,
    const void* src_dptr,
    void* dst_dptr,
    int n_bytes,
    cudaStream_t stream
) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || !r->ring_active || !r->ring_ctrl_dptr || n_bytes <= 0) return;
    size_t off = rdma_slot_offset(r, 2);
    static int inline_i8_min = -1;
    if (inline_i8_min < 0) {
        const char* en = getenv("RAD_RDMA_INLINE_I8");
        if (en != NULL && atoi(en) != 0) {
            inline_i8_min = 163840;
        } else {
            inline_i8_min = 1 << 30;
        }
    }
    if (n_bytes >= inline_i8_min && (n_bytes & 63) == 0 && n_bytes <= 524288) {
        uint32_t n_blk = (uint32_t)(n_bytes >> 6);
        uint32_t comp_bytes = ((n_blk * 36u) + 63u) & ~63u;
        uint8_t* s_slot = (uint8_t*)r->send_dptr + off;
        const uint8_t* r_slot = (const uint8_t*)r->recv_dptr + off;
        rad_rdma_ring_xchg_inline_b32_i8_k<256><<<1, 256, 0, stream>>>(
            r->ring_ctrl_dptr,
            s_slot,
            r_slot,
            (const half*)src_dptr,
            (half*)dst_dptr,
            2u,
            n_blk,
            comp_bytes
        );
        return;
    }
    uint32_t* s_slot = (uint32_t*)((uint8_t*)r->send_dptr + off);
    const uint32_t* r_slot = (const uint32_t*)((const uint8_t*)r->recv_dptr + off);
    if (n_bytes >= 4096) {
        rad_rdma_ring_xchg_inline_k<128><<<1, 128, 0, stream>>>(
            r->ring_ctrl_dptr,
            s_slot,
            r_slot,
            (const uint32_t*)src_dptr,
            (uint32_t*)dst_dptr,
            2u,
            (uint32_t)n_bytes
        );
    } else {
        rad_rdma_ring_xchg_inline_k<32><<<1, 32, 0, stream>>>(
            r->ring_ctrl_dptr,
            s_slot,
            r_slot,
            (const uint32_t*)src_dptr,
            (uint32_t*)dst_dptr,
            2u,
            (uint32_t)n_bytes
        );
    }
}

int rad_rdma_num_rails(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? r->n_rails : 0;
}

void* rad_rdma_init(const char* dev_name, size_t buf_bytes, RadRdmaInfo* local_info) {
    RadRdmaDualInfo dinfo;
    void* h = rad_rdma_init_dual(dev_name, NULL, buf_bytes, &dinfo);
    if (!h) return NULL;
    *local_info = dinfo.rail[0];
    return h;
}

int rad_rdma_connect(void* handle, const RadRdmaInfo* remote_info) {
    RadRdmaDualInfo dinfo;
    memset(&dinfo, 0, sizeof(dinfo));
    dinfo.n_rails = 1;
    dinfo.rail[0] = *remote_info;
    return rad_rdma_connect_dual(handle, &dinfo);
}

void* rad_rdma_send_dptr(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? r->send_dptr : NULL;
}

void* rad_rdma_send_dptr_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)((uint8_t*)r->send_dptr + rdma_slot_offset(r, slot)) : NULL;
}

void* rad_rdma_recv_dptr(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? r->recv_dptr : NULL;
}

void* rad_rdma_recv_dptr_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)((uint8_t*)r->recv_dptr + rdma_slot_offset(r, slot)) : NULL;
}

int rad_rdma_drain_send(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r) return 0;
    rad_rdma_sync_proxy(r);
    for (int i = 0; i < r->n_rails; ++i) {
        int rc = rail_drain_until(&r->rails[i], r->rails[i].seq);
        if (rc != 0) return rc;
    }
    return 0;
}

int rad_rdma_drain_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || slot < 0 || slot >= 6) return 0;
    rad_rdma_sync_proxy(r);
    for (int i = 0; i < r->n_rails; ++i) {
        int rc = rail_drain_until(&r->rails[i], r->rails[i].slot_seq[slot]);
        if (rc != 0) return rc;
    }
    return 0;
}

int rad_rdma_exchange_mapped_slot_impl(void* handle, int n_bytes, int slot, int do_barrier) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    size_t max_bytes = (slot == 2 || slot == 3) ? 524288 : ((slot >= 4) ? (r->buf_bytes - 1048576) : r->buf_bytes);
    if (!r || slot < 0 || slot >= 6 || n_bytes < 0 || (size_t)n_bytes > max_bytes) return -1;
    if (do_barrier) rad_rdma_sync_proxy(r);

    size_t off = rdma_slot_offset(r, slot);
    int use_dual = (r->n_rails == 2 && n_bytes >= r->dual_thresh);

    if (!use_dual) {
        RadRdmaRail* rl = &r->rails[0];
        int rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (rl->slot_seq[slot] > rl->completed_seq) {
            rc = rail_drain_until(rl, rl->slot_seq[slot]);
            if (rc != 0) return rc;
        }
        if (r->n_rails == 2 && r->rails[1].slot_seq[slot] > r->rails[1].completed_seq) {
            rc = rail_drain_until(&r->rails[1], r->rails[1].slot_seq[slot]);
            if (rc != 0) return rc;
        }

        while (rl->pending_sig >= 8) {
            rc = rail_drain_nonblock(rl);
            if (rc != 0) return rc;
            if (rl->pending_sig >= 8) rad_cpu_relax();
        }

        struct ibv_sge sge;
        sge.addr = (uint64_t)(uintptr_t)(r->send_buf + off);
        sge.length = (uint32_t)n_bytes;
        sge.lkey = rl->send_mr->lkey;

        struct ibv_send_wr wr;
        struct ibv_send_wr* bad_wr = NULL;
        memset(&wr, 0, sizeof(wr));
        uint64_t seq = ++rl->seq;
        int is_inline = (n_bytes <= 512);
        int do_sig = (!is_inline) || ((seq & 7ULL) == 0ULL);
        wr.wr_id = seq;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = (do_sig ? IBV_SEND_SIGNALED : 0u) | (is_inline ? IBV_SEND_INLINE : 0u);
        wr.imm_data = (uint32_t)seq;
        wr.wr.rdma.remote_addr = rl->remote_addr + off;
        wr.wr.rdma.rkey = rl->remote_rkey;
        if (ibv_post_send(rl->qp, &wr, &bad_wr) != 0) return -2;
        if (do_sig) {
            rl->last_sig_seq = seq;
            rl->pending_sig++;
        }
        if (!is_inline) rl->slot_seq[slot] = seq;

        struct ibv_wc wc;
        while (ibv_poll_cq(rl->rcq, 1, &wc) == 0) {
            rad_cpu_relax();
        }
        if (wc.status != IBV_WC_SUCCESS) return -4;
        rail_maybe_refill_recv(rl);

        if (rl->pending_sig > 0) {
            rc = rail_drain_nonblock(rl);
            if (rc != 0) return rc;
        }
        if (do_barrier) __sync_synchronize();
        return 0;
    }

    for (int i = 0; i < 2; ++i) {
        RadRdmaRail* rl = &r->rails[i];
        int rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (rl->slot_seq[slot] > rl->completed_seq) {
            rc = rail_drain_until(rl, rl->slot_seq[slot]);
            if (rc != 0) return rc;
        }
        while (rl->pending_sig >= 8) {
            rc = rail_drain_nonblock(rl);
            if (rc != 0) return rc;
            if (rl->pending_sig >= 8) rad_cpu_relax();
        }
    }

    size_t half0 = ((size_t)n_bytes >> 1) & ~(size_t)63;
    size_t half1 = (size_t)n_bytes - half0;
    size_t offs[2] = {off, off + half0};
    size_t lens[2] = {half0, half1};

    for (int i = 0; i < 2; ++i) {
        RadRdmaRail* rl = &r->rails[i];
        struct ibv_sge sge;
        sge.addr = (uint64_t)(uintptr_t)(r->send_buf + offs[i]);
        sge.length = (uint32_t)lens[i];
        sge.lkey = rl->send_mr->lkey;

        struct ibv_send_wr wr;
        struct ibv_send_wr* bad_wr = NULL;
        memset(&wr, 0, sizeof(wr));
        uint64_t seq = ++rl->seq;
        wr.wr_id = seq;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.imm_data = (uint32_t)seq;
        wr.wr.rdma.remote_addr = rl->remote_addr + offs[i];
        wr.wr.rdma.rkey = rl->remote_rkey;
        if (ibv_post_send(rl->qp, &wr, &bad_wr) != 0) return -2;
        rl->last_sig_seq = seq;
        rl->pending_sig++;
        rl->slot_seq[slot] = seq;
    }

    int got0 = 0, got1 = 0;
    while (!got0 || !got1) {
        if (!got0) {
            struct ibv_wc wc;
            int n = ibv_poll_cq(r->rails[0].rcq, 1, &wc);
            if (n < 0) return -4;
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) return -4;
                rail_maybe_refill_recv(&r->rails[0]);
                got0 = 1;
            }
        }
        if (!got1) {
            struct ibv_wc wc;
            int n = ibv_poll_cq(r->rails[1].rcq, 1, &wc);
            if (n < 0) return -4;
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) return -4;
                rail_maybe_refill_recv(&r->rails[1]);
                got1 = 1;
            }
        }
    }

    for (int i = 0; i < 2; ++i) {
        int rc = rail_drain_nonblock(&r->rails[i]);
        if (rc != 0) return rc;
    }
    if (do_barrier) __sync_synchronize();
    return 0;
}

int rad_rdma_exchange_mapped_slot(void* handle, int n_bytes, int slot) {
    return rad_rdma_exchange_mapped_slot_impl(handle, n_bytes, slot, 1);
}

int rad_rdma_exchange_mapped(void* handle, int n_bytes) {
    return rad_rdma_exchange_mapped_slot(handle, n_bytes, 0);
}

void* rad_rdma_send_hptr(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)r->send_buf : NULL;
}

void* rad_rdma_send_hptr_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)(r->send_buf + rdma_slot_offset(r, slot)) : NULL;
}

void* rad_rdma_recv_hptr(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)r->recv_buf : NULL;
}

void* rad_rdma_recv_hptr_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return r ? (void*)(r->recv_buf + rdma_slot_offset(r, slot)) : NULL;
}

void* rad_rdma_ctrl_send_hptr(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || !r->has_ctrl || !r->ctrl_send_buf) return NULL;
    return (void*)(r->ctrl_send_buf + ((size_t)(slot & 1) * 524288ULL));
}

void* rad_rdma_ctrl_recv_hptr(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || !r->has_ctrl || !r->ctrl_recv_buf) return NULL;
    return (void*)(r->ctrl_recv_buf + ((size_t)(slot & 1) * 524288ULL));
}

int rad_rdma_ctrl_drain_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || !r->has_ctrl) return 0;
    int s = slot & 1;
    return rail_drain_until(&r->ctrl_rail, r->ctrl_rail.slot_seq[s]);
}

int rad_rdma_ctrl_exchange_slot(void* handle, int n_bytes, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || !r->has_ctrl || n_bytes < 0 || n_bytes > 524288) return -1;
    int s = slot & 1;
    size_t off = (size_t)s * 524288ULL;
    RadRdmaRail* rl = &r->ctrl_rail;
    int rc = rail_drain_nonblock(rl);
    if (rc != 0) return rc;
    if (rl->slot_seq[s] > rl->completed_seq) {
        rc = rail_drain_until(rl, rl->slot_seq[s]);
        if (rc != 0) return rc;
    }
    while (rl->pending_sig >= 8) {
        rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (rl->pending_sig >= 8) rad_cpu_relax();
    }

    struct ibv_sge sge;
    sge.addr = (uint64_t)(uintptr_t)(r->ctrl_send_buf + off);
    sge.length = (uint32_t)n_bytes;
    sge.lkey = rl->send_mr->lkey;

    struct ibv_send_wr wr;
    struct ibv_send_wr* bad_wr = NULL;
    memset(&wr, 0, sizeof(wr));
    uint64_t seq = ++rl->seq;
    int is_inline = (n_bytes <= 512);
    int do_sig = (!is_inline) || ((seq & 7ULL) == 0ULL);
    wr.wr_id = seq;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
    wr.send_flags = (do_sig ? IBV_SEND_SIGNALED : 0u) | (is_inline ? IBV_SEND_INLINE : 0u);
    wr.imm_data = (uint32_t)seq;
    wr.wr.rdma.remote_addr = rl->remote_addr + off;
    wr.wr.rdma.rkey = rl->remote_rkey;
    if (ibv_post_send(rl->qp, &wr, &bad_wr) != 0) return -2;
    if (do_sig) {
        rl->last_sig_seq = seq;
        rl->pending_sig++;
    }
    if (!is_inline) rl->slot_seq[s] = seq;

    struct ibv_wc wc;
    while (ibv_poll_cq(rl->rcq, 1, &wc) == 0) {
        rad_cpu_relax();
    }
    if (wc.status != IBV_WC_SUCCESS) return -4;
    rail_maybe_refill_recv(rl);

    if (rl->pending_sig > 0) {
        rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
    }
    __sync_synchronize();
    return 0;
}

int rad_rdma_cmd_active(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    return (r && r->has_cmd && r->cmd_send_buf && r->cmd_recv_buf) ? 1 : 0;
}

int rad_rdma_cmd_write(void* handle, const uint8_t* data, int n_bytes) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || !r->has_cmd || n_bytes < 0) return -1;
    if (n_bytes == 0) return 0;
    RadRdmaRail* rl = &r->cmd_rail;
    volatile uint64_t* remote_cons = (volatile uint64_t*)(r->cmd_recv_buf + 262144ULL);
    int sent = 0;
    while (sent < n_bytes) {
        int ch = n_bytes - sent;
        if (ch > 4096) ch = 4096;
        while ((r->cmd_prod_seq - __atomic_load_n(remote_cons, __ATOMIC_ACQUIRE)) >= 40ULL) {
            rad_cpu_relax();
        }
        uint32_t slot = (uint32_t)(r->cmd_prod_seq & 63ULL);
        int is_inline = (ch <= 512);
        int rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (!is_inline && r->cmd_slot_seq[slot] > rl->completed_seq) {
            rc = rail_drain_until(rl, r->cmd_slot_seq[slot]);
            if (rc != 0) return rc;
        }
        while (rl->pending_sig >= 16u) {
            rc = rail_drain_nonblock(rl);
            if (rc != 0) return rc;
            if (rl->pending_sig >= 16u) rad_cpu_relax();
        }
        size_t off = (size_t)slot * 4096ULL;
        memcpy(r->cmd_send_buf + off, data + sent, (size_t)ch);
        struct ibv_sge sge;
        sge.addr = (uint64_t)(uintptr_t)(r->cmd_send_buf + off);
        sge.length = (uint32_t)ch;
        sge.lkey = rl->send_mr->lkey;

        struct ibv_send_wr wr;
        struct ibv_send_wr* bad_wr = NULL;
        memset(&wr, 0, sizeof(wr));
        uint64_t seq = ++rl->seq;
        int do_sig = (!is_inline) || ((seq & 7ULL) == 0ULL);
        wr.wr_id = seq;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = (do_sig ? IBV_SEND_SIGNALED : 0u) | (is_inline ? IBV_SEND_INLINE : 0u);
        wr.imm_data = (uint32_t)ch;
        wr.wr.rdma.remote_addr = rl->remote_addr + off;
        wr.wr.rdma.rkey = rl->remote_rkey;
        if (ibv_post_send(rl->qp, &wr, &bad_wr) != 0) return -2;
        if (do_sig) {
            rl->last_sig_seq = seq;
            rl->pending_sig++;
        }
        if (!is_inline) r->cmd_slot_seq[slot] = seq;
        r->cmd_prod_seq++;
        sent += ch;
    }
    return 0;
}

int rad_rdma_cmd_recv_chunk(void* handle, uint8_t* out_buf, int max_bytes) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || !r->has_cmd || !out_buf || max_bytes <= 0) return -1;
    RadRdmaRail* rl = &r->cmd_rail;
    struct ibv_wc wc;
    uint32_t idle_spins = 0;
    uint64_t last_active_us = 0;
    for (;;) {
        int n = ibv_poll_cq(rl->rcq, 1, &wc);
        if (n < 0) return -4;
        if (n > 0) break;
        if (++idle_spins >= 4096u) {
            if (idle_spins == 4096u) {
                last_active_us = rad_now_us();
            } else if ((idle_spins & 4095u) == 0u) {
                if (rad_now_us() - last_active_us > 500000ULL) {
                    usleep(250);
                }
            }
        }
        rad_cpu_relax();
    }
    if (wc.status != IBV_WC_SUCCESS) return -4;
    uint32_t ch = wc.imm_data;
    if (ch == 0u || ch > 4096u || (int)ch > max_bytes) return -5;
    uint32_t slot = (uint32_t)(r->cmd_cons_seq & 63ULL);
    __sync_synchronize();
    memcpy(out_buf, r->cmd_recv_buf + (size_t)slot * 4096ULL, (size_t)ch);
    r->cmd_cons_seq++;
    rail_maybe_refill_recv(rl);
    if ((r->cmd_cons_seq & 15ULL) == 0ULL) {
        int rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        while (rl->pending_sig >= 16u) {
            rc = rail_drain_nonblock(rl);
            if (rc != 0) return rc;
            if (rl->pending_sig >= 16u) rad_cpu_relax();
        }
        uint64_t ack_val = r->cmd_cons_seq;
        memcpy(r->cmd_send_buf, &ack_val, sizeof(uint64_t));
        struct ibv_sge sge;
        sge.addr = (uint64_t)(uintptr_t)r->cmd_send_buf;
        sge.length = 8u;
        sge.lkey = rl->send_mr->lkey;
        struct ibv_send_wr wr;
        struct ibv_send_wr* bad_wr = NULL;
        memset(&wr, 0, sizeof(wr));
        uint64_t seq = ++rl->seq;
        r->cmd_ack_seq++;
        int do_sig = ((r->cmd_ack_seq & 3ULL) == 0ULL);
        wr.wr_id = seq;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE;
        wr.send_flags = IBV_SEND_INLINE | (do_sig ? IBV_SEND_SIGNALED : 0u);
        wr.wr.rdma.remote_addr = rl->remote_addr + 262144ULL;
        wr.wr.rdma.rkey = rl->remote_rkey;
        if (ibv_post_send(rl->qp, &wr, &bad_wr) != 0) return -2;
        if (do_sig) {
            rl->last_sig_seq = seq;
            rl->pending_sig++;
        }
    }
    return (int)ch;
}

void rad_rdma_close(void* handle) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r) return;
    if (r->proxy_started) {
        __atomic_store_n(&r->proxy_stop, 1, __ATOMIC_RELEASE);
        pthread_join(r->proxy_thread, NULL);
        r->proxy_started = 0;
        r->ring_active = 0;
    }
    if (r->ring_ctrl) {
        cudaFreeHost(r->ring_ctrl);
        r->ring_ctrl = NULL;
        r->ring_ctrl_dptr = NULL;
    }
    if (r->has_cmd) {
        rail_drain_until(&r->cmd_rail, r->cmd_rail.last_sig_seq);
        close_rail(&r->cmd_rail);
        r->has_cmd = 0;
    }
    if (r->has_ctrl) {
        close_rail(&r->ctrl_rail);
        r->has_ctrl = 0;
    }
    for (int i = 0; i < r->n_rails; ++i) {
        close_rail(&r->rails[i]);
    }
    if (r->cmd_send_buf) cudaFreeHost(r->cmd_send_buf);
    if (r->cmd_recv_buf) cudaFreeHost(r->cmd_recv_buf);
    if (r->ctrl_send_buf) cudaFreeHost(r->ctrl_send_buf);
    if (r->ctrl_recv_buf) cudaFreeHost(r->ctrl_recv_buf);
    if (r->send_buf) cudaFreeHost(r->send_buf);
    if (r->recv_buf) cudaFreeHost(r->recv_buf);
    free(r);
}

typedef struct {
    int ring_fd;
    void* sq_ptr;
    size_t sq_sz;
    void* cq_ptr;
    size_t cq_sz;
    struct io_uring_sqe* sqes;
    size_t sqes_sz;
    uint32_t* sq_head;
    uint32_t* sq_tail;
    uint32_t* sq_mask;
    uint32_t* sq_array;
    uint32_t* cq_head;
    uint32_t* cq_tail;
    uint32_t* cq_mask;
    struct io_uring_cqe* cqes;
    uint8_t* reg_buf;
    size_t reg_buf_bytes;
    uint32_t max_entries;
    int registered;
} RadIoUringCtx;

void rad_uring_close(void* handle) {
    RadIoUringCtx* u = (RadIoUringCtx*)handle;
    if (!u) return;
    if (u->ring_fd >= 0 && u->registered) {
        syscall(__NR_io_uring_register, u->ring_fd, IORING_UNREGISTER_BUFFERS, NULL, 0);
        u->registered = 0;
    }
    if (u->reg_buf) free(u->reg_buf);
    if (u->sqes) munmap(u->sqes, u->sqes_sz);
    if (u->cq_ptr && u->cq_ptr != u->sq_ptr) munmap(u->cq_ptr, u->cq_sz);
    if (u->sq_ptr) munmap(u->sq_ptr, u->sq_sz);
    if (u->ring_fd >= 0) close(u->ring_fd);
    free(u);
}

static void* rad_uring_open_impl(uint32_t max_entries, size_t buf_bytes, int single_issuer) {
    RadIoUringCtx* u = (RadIoUringCtx*)calloc(1, sizeof(RadIoUringCtx));
    if (!u) return NULL;
    u->ring_fd = -1;
    u->max_entries = max_entries;

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    if (single_issuer) {
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_DEFER_TASKRUN)
        p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
#elif defined(IORING_SETUP_COOP_TASKRUN)
        p.flags = IORING_SETUP_COOP_TASKRUN;
#endif
    } else {
#ifdef IORING_SETUP_COOP_TASKRUN
        p.flags = IORING_SETUP_COOP_TASKRUN;
#endif
    }
    u->ring_fd = (int)syscall(__NR_io_uring_setup, max_entries, &p);
    if (u->ring_fd < 0 && p.flags != 0) {
        memset(&p, 0, sizeof(p));
#ifdef IORING_SETUP_COOP_TASKRUN
        if (single_issuer) {
            p.flags = IORING_SETUP_COOP_TASKRUN;
            u->ring_fd = (int)syscall(__NR_io_uring_setup, max_entries, &p);
        }
#endif
        if (u->ring_fd < 0) {
            memset(&p, 0, sizeof(p));
            u->ring_fd = (int)syscall(__NR_io_uring_setup, max_entries, &p);
        }
    }
    if (u->ring_fd < 0) {
        rad_uring_close(u);
        return NULL;
    }

    u->sq_sz = p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
    u->cq_sz = p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (u->cq_sz > u->sq_sz) u->sq_sz = u->cq_sz;
        u->cq_sz = u->sq_sz;
    }
    u->sq_ptr = mmap(NULL, u->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u->ring_fd, IORING_OFF_SQ_RING);
    if (u->sq_ptr == MAP_FAILED) {
        u->sq_ptr = NULL;
        rad_uring_close(u);
        return NULL;
    }
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        u->cq_ptr = u->sq_ptr;
    } else {
        u->cq_ptr = mmap(NULL, u->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u->ring_fd, IORING_OFF_CQ_RING);
        if (u->cq_ptr == MAP_FAILED) {
            u->cq_ptr = NULL;
            rad_uring_close(u);
            return NULL;
        }
    }
    u->sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
    u->sqes = (struct io_uring_sqe*)mmap(NULL, u->sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, u->ring_fd, IORING_OFF_SQES);
    if (u->sqes == MAP_FAILED) {
        u->sqes = NULL;
        rad_uring_close(u);
        return NULL;
    }

    uint8_t* sb = (uint8_t*)u->sq_ptr;
    u->sq_head = (uint32_t*)(sb + p.sq_off.head);
    u->sq_tail = (uint32_t*)(sb + p.sq_off.tail);
    u->sq_mask = (uint32_t*)(sb + p.sq_off.ring_mask);
    u->sq_array = (uint32_t*)(sb + p.sq_off.array);

    uint8_t* cb = (uint8_t*)u->cq_ptr;
    u->cq_head = (uint32_t*)(cb + p.cq_off.head);
    u->cq_tail = (uint32_t*)(cb + p.cq_off.tail);
    u->cq_mask = (uint32_t*)(cb + p.cq_off.ring_mask);
    u->cqes = (struct io_uring_cqe*)(cb + p.cq_off.cqes);

    u->reg_buf_bytes = (buf_bytes + 4095ULL) & ~4095ULL;
    if (posix_memalign((void**)&u->reg_buf, 4096, u->reg_buf_bytes) != 0) {
        u->reg_buf = NULL;
        rad_uring_close(u);
        return NULL;
    }
    memset(u->reg_buf, 0, u->reg_buf_bytes);
    struct iovec iov;
    iov.iov_base = u->reg_buf;
    iov.iov_len = u->reg_buf_bytes;
    if (syscall(__NR_io_uring_register, u->ring_fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
        u->registered = 1;
    }
    return (void*)u;
}

void* rad_uring_open(uint32_t max_entries, size_t buf_bytes) {
    return rad_uring_open_impl(max_entries, buf_bytes, 0);
}

void* rad_uring_open_single(uint32_t max_entries, size_t buf_bytes) {
    return rad_uring_open_impl(max_entries, buf_bytes, 1);
}

uint8_t* rad_uring_buf_ptr(void* handle) {
    RadIoUringCtx* u = (RadIoUringCtx*)handle;
    return u ? u->reg_buf : NULL;
}

int rad_uring_read_fixed_batch(
    void* handle,
    const int* fds,
    const uint64_t* offsets,
    const uint32_t* lens,
    const uint32_t* buf_offs,
    uint32_t count
) {
    RadIoUringCtx* u = (RadIoUringCtx*)handle;
    if (!u || count == 0) return 0;
    if (count > u->max_entries) return -1;
    uint32_t tail = *u->sq_tail;
    const uint32_t mask = *u->sq_mask;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t idx = tail & mask;
        struct io_uring_sqe* sqe = &u->sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = u->registered ? IORING_OP_READ_FIXED : IORING_OP_READ;
        sqe->fd = fds[i];
        sqe->off = offsets[i];
        sqe->addr = (uint64_t)(uintptr_t)(u->reg_buf + buf_offs[i]);
        sqe->len = lens[i];
        sqe->buf_index = 0;
        sqe->user_data = i;
        u->sq_array[idx] = idx;
        ++tail;
    }
    __atomic_store_n(u->sq_tail, tail, __ATOMIC_RELEASE);

    long ret;
    for (;;) {
        ret = syscall(__NR_io_uring_enter, u->ring_fd, count, count, IORING_ENTER_GETEVENTS, NULL, 0);
        if (ret >= 0) break;
        if (errno == EINTR) continue;
        return -2;
    }

    int err = 0;
    uint32_t completed = 0;
    uint32_t c_head = *u->cq_head;
    const uint32_t c_mask = *u->cq_mask;
    while (completed < count) {
        uint32_t c_tail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
        if (c_head == c_tail) {
            long r2 = syscall(__NR_io_uring_enter, u->ring_fd, 0, count - completed, IORING_ENTER_GETEVENTS, NULL, 0);
            if (r2 < 0) {
                if (errno == EINTR) continue;
                return -3;
            }
            continue;
        }
        while (c_head != c_tail && completed < count) {
            struct io_uring_cqe* cqe = &u->cqes[c_head & c_mask];
            if (cqe->res < 0 && err == 0) err = -4;
            ++c_head;
            ++completed;
        }
        __atomic_store_n(u->cq_head, c_head, __ATOMIC_RELEASE);
    }
    return err;
}

int rad_uring_read_fixed_stream(
    void* handle,
    const int* fds,
    const uint64_t* offsets,
    const uint32_t* lens,
    const uint32_t* op_copy_beg,
    const uint32_t* op_copy_end,
    const uint64_t* copy_dst_offs,
    const uint16_t* copy_leads,
    const uint16_t* copy_lens,
    uint8_t* dst_base,
    uint32_t total_ops,
    uint32_t max_inflight,
    uint32_t slot_bytes
) {
    RadIoUringCtx* u = (RadIoUringCtx*)handle;
    if (!u || total_ops == 0u) return 0;
    if (slot_bytes == 0u || (slot_bytes & 511u) != 0u) return -1;
    uint32_t max_slots = (uint32_t)(u->reg_buf_bytes / (size_t)slot_bytes);
    if (max_slots == 0u) return -1;
    uint32_t sq_cap = (*u->sq_mask) + 1u;
    uint32_t qd = max_inflight;
    if (qd == 0u) qd = 1u;
    if (qd > u->max_entries) qd = u->max_entries;
    if (qd > sq_cap) qd = sq_cap;
    if (qd > max_slots) qd = max_slots;
    if (qd > 1024u) qd = 1024u;
    if (qd > total_ops) qd = total_ops;

    uint32_t free_slots[1024];
    for (uint32_t i = 0; i < qd; ++i) {
        free_slots[i] = qd - 1u - i;
    }
    uint32_t free_top = qd;

    uint32_t sq_tail = *u->sq_tail;
    const uint32_t sq_mask = *u->sq_mask;
    uint32_t cq_head = *u->cq_head;
    const uint32_t cq_mask = *u->cq_mask;

    uint32_t next_op = 0;
    uint32_t inflight = 0;
    uint32_t pending_submits = 0;
    int err = 0;
    const uint32_t min_batch = (qd >= 64u) ? 16u : ((qd >= 8u) ? (qd / 4u) : 1u);

    while ((next_op < total_ops && err == 0) || inflight > 0) {
        while (err == 0 && next_op < total_ops && free_top > 0) {
            uint32_t op = next_op;
            if (lens[op] > slot_bytes) {
                err = -5;
                break;
            }
            uint32_t slot = free_slots[--free_top];
            uint32_t sq_idx = sq_tail & sq_mask;
            struct io_uring_sqe* sqe = &u->sqes[sq_idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = u->registered ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe->fd = fds[op];
            sqe->off = offsets[op];
            sqe->addr = (uint64_t)(uintptr_t)(u->reg_buf + (size_t)slot * (size_t)slot_bytes);
            sqe->len = lens[op];
            sqe->buf_index = 0;
            sqe->user_data = ((uint64_t)op << 16) | (uint64_t)slot;
            u->sq_array[sq_idx] = sq_idx;
            ++sq_tail;
            ++next_op;
            ++inflight;
            ++pending_submits;
        }

        if (pending_submits > 0) {
            __atomic_store_n(u->sq_tail, sq_tail, __ATOMIC_RELEASE);
        }

        uint32_t want_min = 0;
        if (inflight > 0) {
            want_min = (inflight < min_batch) ? inflight : min_batch;
        }
        uint32_t c_tail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
        uint32_t avail = c_tail - cq_head;
        uint32_t enter_min = (avail >= want_min) ? 0u : want_min;

        if (pending_submits > 0 || enter_min > 0) {
            unsigned int eflags = (enter_min > 0 || inflight > 0) ? IORING_ENTER_GETEVENTS : 0u;
            for (;;) {
                long r = syscall(__NR_io_uring_enter, u->ring_fd, pending_submits, enter_min, eflags, NULL, 0);
                if (r >= 0) {
                    uint32_t sub = (uint32_t)r;
                    if (sub >= pending_submits) {
                        pending_submits = 0;
                    } else {
                        pending_submits -= sub;
                    }
                    break;
                }
                if (errno == EINTR) {
                    continue;
                }
                if (errno == EAGAIN || errno == EBUSY) {
                    c_tail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
                    if (c_tail != cq_head) {
                        break;
                    }
                    sched_yield();
                    continue;
                }
                return -2;
            }
        }

        c_tail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
        if (cq_head != c_tail) {
            while (cq_head != c_tail) {
                struct io_uring_cqe* cqe = &u->cqes[cq_head & cq_mask];
                uint64_t ud = cqe->user_data;
                int32_t res = cqe->res;
                ++cq_head;
                uint32_t op = (uint32_t)(ud >> 16);
                uint32_t slot = (uint32_t)(ud & 0xffffu);
                if (inflight > 0) --inflight;
                if (res < 0) {
                    if (err == 0) err = -4;
                } else if (err == 0) {
                    const uint8_t* slot_ptr = u->reg_buf + (size_t)slot * (size_t)slot_bytes;
                    uint32_t beg = op_copy_beg[op];
                    uint32_t end = op_copy_end[op];
                    uint32_t ures = (uint32_t)res;
                    for (uint32_t k = beg; k < end; ++k) {
                        uint32_t lead = (uint32_t)copy_leads[k];
                        uint32_t clen = (uint32_t)copy_lens[k];
                        if (lead + clen > ures) {
                            err = -6;
                            break;
                        }
                        memcpy(dst_base + copy_dst_offs[k], slot_ptr + lead, clen);
                    }
                }
                free_slots[free_top++] = slot;
            }
            __atomic_store_n(u->cq_head, cq_head, __ATOMIC_RELEASE);
        }
    }
    return err;
}

void* rad_cuda_event_create(void) {
    cudaEvent_t ev = NULL;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return NULL;
    return (void*)ev;
}

void rad_cuda_event_destroy(void* ev) {
    if (ev) cudaEventDestroy((cudaEvent_t)ev);
}

void rad_cuda_event_record(void* ev, cudaStream_t stream) {
    if (ev) cudaEventRecord((cudaEvent_t)ev, stream);
}

void rad_cuda_stream_wait_event(cudaStream_t stream, void* ev) {
    if (ev) cudaStreamWaitEvent(stream, (cudaEvent_t)ev, 0);
}

}
