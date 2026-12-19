#include <cuda_runtime.h>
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
    uint64_t pad0[15];
    volatile uint64_t gpu_ready_seq;
    volatile uint32_t gpu_slot;
    volatile uint32_t gpu_nbytes;
    uint64_t pad1[14];
    volatile uint64_t cpu_done_seq;
    volatile uint32_t fault;
    uint32_t pad2;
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
    uint32_t pad;
    RadRdmaInfo rail[2];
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
    uint64_t completed_seq;
    uint64_t slot_seq[4];
} RadRdmaRail;

typedef struct {
    int n_rails;
    int dual_thresh;
    RadRdmaRail rails[2];
    uint8_t* send_buf;
    uint8_t* recv_buf;
    void* send_dptr;
    void* recv_dptr;
    size_t buf_bytes;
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

__global__ void __launch_bounds__(32, 1) rad_rdma_ring_exchange_k(
    RadRdmaRingCtrl* __restrict__ ctrl,
    uint32_t slot,
    uint32_t nbytes
) {
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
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
                __threadfence_system();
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

__global__ void __launch_bounds__(32, 1) rad_rdma_ring_xchg_inline_k(
    RadRdmaRingCtrl* __restrict__ ctrl,
    uint32_t* __restrict__ send_slot,
    const uint32_t* __restrict__ recv_slot,
    const uint32_t* __restrict__ src_u32,
    uint32_t* __restrict__ dst_u32,
    uint32_t slot,
    uint32_t nbytes
) {
    uint32_t n_u32 = (nbytes + 3u) >> 2;
    for (uint32_t i = threadIdx.x; i < n_u32; i += 32u) {
        send_slot[i] = src_u32[i];
    }
    __syncwarp();
    if (threadIdx.x == 0) {
        const uint64_t next = ctrl->dev_seq + 1ULL;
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
                __threadfence_system();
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
    __syncwarp();
    for (uint32_t i = threadIdx.x; i < n_u32; i += 32u) {
        dst_u32[i] = __ldcv(recv_slot + i);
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
    qia.cap.max_recv_wr = 64;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 512;
    rl->qp = ibv_create_qp(rl->pd, &qia);
    if (!rl->qp) return -4;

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

    for (int i = 0; i < 32; ++i) {
        struct ibv_recv_wr rwr;
        struct ibv_recv_wr* bad_rwr = NULL;
        memset(&rwr, 0, sizeof(rwr));
        rwr.wr_id = (uint64_t)i;
        if (ibv_post_recv(rl->qp, &rwr, &bad_rwr) != 0) return -4;
    }
    return 0;
}

static inline size_t rdma_slot_offset(const RadRdmaCtx* r, int slot) {
    if (slot == 1) return r->buf_bytes;
    if (slot == 2) return r->buf_bytes * 2;
    if (slot == 3) return r->buf_bytes * 2 + 524288;
    return 0;
}

static int rail_drain_nonblock(RadRdmaRail* rl) {
    struct ibv_wc swc;
    int n;
    while ((n = ibv_poll_cq(rl->scq, 1, &swc)) > 0) {
        if (swc.status != IBV_WC_SUCCESS) return -3;
        if (swc.wr_id > rl->completed_seq) rl->completed_seq = swc.wr_id;
    }
    return n < 0 ? -3 : 0;
}

static int rail_drain_until(RadRdmaRail* rl, uint64_t target_seq) {
    while (rl->completed_seq < target_seq) {
        struct ibv_wc swc;
        int n = ibv_poll_cq(rl->scq, 1, &swc);
        if (n < 0) return -3;
        if (n == 0) continue;
        if (swc.status != IBV_WC_SUCCESS) return -3;
        if (swc.wr_id > rl->completed_seq) rl->completed_seq = swc.wr_id;
    }
    return 0;
}

extern "C" int rad_rdma_exchange_mapped_slot(void* handle, int n_bytes, int slot);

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
            int slot = (int)ctrl->gpu_slot;
            int nbytes = (int)ctrl->gpu_nbytes;
            int rc = rad_rdma_exchange_mapped_slot(r, nbytes, slot);
#if defined(__aarch64__)
            asm volatile("dsb sy" ::: "memory");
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
                    if (rad_now_us() - last_active_us > 50000ULL) {
                        usleep(50);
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
    size_t total_bytes = buf_bytes * 2 + 1048576;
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
    if (r->n_rails > 0) {
        const char* ring_env = getenv("RAD_ROCE_RING");
        int want_ring = (ring_env == NULL) || (atoi(ring_env) != 0);
        if (want_ring) {
            if (cudaHostAlloc((void**)&r->ring_ctrl, sizeof(RadRdmaRingCtrl), cudaHostAllocMapped) == cudaSuccess) {
                memset(r->ring_ctrl, 0, sizeof(RadRdmaRingCtrl));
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
    uint32_t* s_slot = (uint32_t*)((uint8_t*)r->send_dptr + off);
    const uint32_t* r_slot = (const uint32_t*)((const uint8_t*)r->recv_dptr + off);
    rad_rdma_ring_xchg_inline_k<<<1, 32, 0, stream>>>(
        r->ring_ctrl_dptr,
        s_slot,
        r_slot,
        (const uint32_t*)src_dptr,
        (uint32_t*)dst_dptr,
        2u,
        (uint32_t)n_bytes
    );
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
    for (int i = 0; i < r->n_rails; ++i) {
        int rc = rail_drain_until(&r->rails[i], r->rails[i].seq);
        if (rc != 0) return rc;
    }
    return 0;
}

int rad_rdma_drain_slot(void* handle, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    if (!r || slot < 0 || slot >= 4) return 0;
    for (int i = 0; i < r->n_rails; ++i) {
        int rc = rail_drain_until(&r->rails[i], r->rails[i].slot_seq[slot]);
        if (rc != 0) return rc;
    }
    return 0;
}

int rad_rdma_exchange_mapped_slot(void* handle, int n_bytes, int slot) {
    RadRdmaCtx* r = (RadRdmaCtx*)handle;
    size_t max_bytes = (slot >= 2) ? 524288 : r->buf_bytes;
    if (!r || slot < 0 || slot >= 4 || n_bytes < 0 || (size_t)n_bytes > max_bytes) return -1;

    size_t off = rdma_slot_offset(r, slot);
    int use_dual = (r->n_rails == 2 && slot < 2 && n_bytes >= r->dual_thresh);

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

        struct ibv_sge sge;
        sge.addr = (uint64_t)(uintptr_t)(r->send_buf + off);
        sge.length = (uint32_t)n_bytes;
        sge.lkey = rl->send_mr->lkey;

        struct ibv_send_wr wr;
        struct ibv_send_wr* bad_wr = NULL;
        memset(&wr, 0, sizeof(wr));
        uint64_t seq = ++rl->seq;
        wr.wr_id = seq;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED | ((n_bytes <= 512) ? IBV_SEND_INLINE : 0);
        wr.imm_data = (uint32_t)seq;
        wr.wr.rdma.remote_addr = rl->remote_addr + off;
        wr.wr.rdma.rkey = rl->remote_rkey;
        if (ibv_post_send(rl->qp, &wr, &bad_wr) != 0) return -2;
        rl->slot_seq[slot] = seq;

        struct ibv_wc wc;
        while (ibv_poll_cq(rl->rcq, 1, &wc) == 0) {}
        if (wc.status != IBV_WC_SUCCESS) return -4;
        struct ibv_recv_wr rwr;
        struct ibv_recv_wr* bad_rwr = NULL;
        memset(&rwr, 0, sizeof(rwr));
        rwr.wr_id = wc.wr_id;
        ibv_post_recv(rl->qp, &rwr, &bad_rwr);

        rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (slot == 0 || slot == 1) {
            int other = slot ^ 1;
            if (rl->slot_seq[other] > rl->completed_seq) {
                rc = rail_drain_until(rl, rl->slot_seq[other]);
                if (rc != 0) return rc;
            }
        }
        __sync_synchronize();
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
                struct ibv_recv_wr rwr;
                struct ibv_recv_wr* bad_rwr = NULL;
                memset(&rwr, 0, sizeof(rwr));
                rwr.wr_id = wc.wr_id;
                ibv_post_recv(r->rails[0].qp, &rwr, &bad_rwr);
                got0 = 1;
            }
        }
        if (!got1) {
            struct ibv_wc wc;
            int n = ibv_poll_cq(r->rails[1].rcq, 1, &wc);
            if (n < 0) return -4;
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) return -4;
                struct ibv_recv_wr rwr;
                struct ibv_recv_wr* bad_rwr = NULL;
                memset(&rwr, 0, sizeof(rwr));
                rwr.wr_id = wc.wr_id;
                ibv_post_recv(r->rails[1].qp, &rwr, &bad_rwr);
                got1 = 1;
            }
        }
    }

    int other = slot ^ 1;
    for (int i = 0; i < 2; ++i) {
        RadRdmaRail* rl = &r->rails[i];
        int rc = rail_drain_nonblock(rl);
        if (rc != 0) return rc;
        if (rl->slot_seq[other] > rl->completed_seq) {
            rc = rail_drain_until(rl, rl->slot_seq[other]);
            if (rc != 0) return rc;
        }
    }
    __sync_synchronize();
    return 0;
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
    for (int i = 0; i < r->n_rails; ++i) {
        close_rail(&r->rails[i]);
    }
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

void* rad_uring_open(uint32_t max_entries, size_t buf_bytes) {
    RadIoUringCtx* u = (RadIoUringCtx*)calloc(1, sizeof(RadIoUringCtx));
    if (!u) return NULL;
    u->ring_fd = -1;
    u->max_entries = max_entries;

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
#ifdef IORING_SETUP_COOP_TASKRUN
    p.flags = IORING_SETUP_COOP_TASKRUN;
#endif
    u->ring_fd = (int)syscall(__NR_io_uring_setup, max_entries, &p);
    if (u->ring_fd < 0 && p.flags != 0) {
        memset(&p, 0, sizeof(p));
        u->ring_fd = (int)syscall(__NR_io_uring_setup, max_entries, &p);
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

    long ret = syscall(__NR_io_uring_enter, u->ring_fd, count, count, IORING_ENTER_GETEVENTS, NULL, 0);
    if (ret < 0) return -2;

    uint32_t completed = 0;
    uint32_t c_head = *u->cq_head;
    const uint32_t c_mask = *u->cq_mask;
    while (completed < count) {
        uint32_t c_tail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
        if (c_head == c_tail) {
            long r2 = syscall(__NR_io_uring_enter, u->ring_fd, 0, count - completed, IORING_ENTER_GETEVENTS, NULL, 0);
            if (r2 < 0) return -3;
            continue;
        }
        while (c_head != c_tail && completed < count) {
            struct io_uring_cqe* cqe = &u->cqes[c_head & c_mask];
            if (cqe->res < 0) return -4;
            ++c_head;
            ++completed;
        }
        __atomic_store_n(u->cq_head, c_head, __ATOMIC_RELEASE);
    }
    return 0;
}

}
