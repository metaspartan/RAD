#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <mutex>
#if defined(__aarch64__) && defined(__linux__)
#include <dlfcn.h>
#include <sys/auxv.h>
#include <atomic>
#endif

static std::mutex g_cublas_mtx;
static cublasHandle_t g_cublas_handle = nullptr;

#if defined(__aarch64__) && defined(__linux__)
namespace {
using CuWriteVal32Fn = int (*)(void*, uint64_t, uint32_t, unsigned int);
using CuStreamQueryFn = int (*)(void*);
using CuStreamCapFn = int (*)(void*, int*);
using CuMemHostAllocFn = int (*)(void**, size_t, unsigned int);
using CuMemHostGetDevFn = int (*)(uint64_t*, void*, unsigned int);

struct WfetApi {
    CuWriteVal32Fn write_val = nullptr;
    CuStreamQueryFn query = nullptr;
    CuStreamCapFn is_cap = nullptr;
    CuMemHostAllocFn host_alloc = nullptr;
    CuMemHostGetDevFn get_dev = nullptr;
    uint64_t ticks_100us = 100000;
    std::atomic<bool> disabled{false};
    bool ready = false;
};

static WfetApi& wfet_api() {
    static WfetApi api;
    static std::once_flag once;
    std::call_once(once, []() {
        const char* ev = getenv("RAD_CUDA_WFET");
        if (ev && ev[0] == '0') return;
        unsigned long hw2 = getauxval(AT_HWCAP2);
        if ((hw2 & (1UL << 31)) == 0) return;
        void* lib = dlopen("libcuda.so.1", RTLD_LAZY);
        if (!lib) return;
        api.write_val = reinterpret_cast<CuWriteVal32Fn>(dlsym(lib, "cuStreamWriteValue32_v2"));
        if (!api.write_val) api.write_val = reinterpret_cast<CuWriteVal32Fn>(dlsym(lib, "cuStreamWriteValue32"));
        api.query = reinterpret_cast<CuStreamQueryFn>(dlsym(lib, "cuStreamQuery"));
        api.is_cap = reinterpret_cast<CuStreamCapFn>(dlsym(lib, "cuStreamIsCapturing"));
        api.host_alloc = reinterpret_cast<CuMemHostAllocFn>(dlsym(lib, "cuMemHostAlloc"));
        api.get_dev = reinterpret_cast<CuMemHostGetDevFn>(dlsym(lib, "cuMemHostGetDevicePointer_v2"));
        if (!api.get_dev) api.get_dev = reinterpret_cast<CuMemHostGetDevFn>(dlsym(lib, "cuMemHostGetDevicePointer"));
        if (api.write_val && api.query && api.is_cap && api.host_alloc && api.get_dev) {
            uint64_t freq = 0;
            asm volatile("mrs %0, cntfrq_el0" : "=r"(freq));
            api.ticks_100us = (freq / 10000ULL > 1000ULL) ? (freq / 10000ULL) : 1000ULL;
            api.ready = true;
        }
    });
    return api;
}

struct WfetSlot {
    volatile uint32_t* host_ptr = nullptr;
    uint64_t dev_ptr = 0;
    uint32_t seq = 0;
    bool init = false;
};

static thread_local WfetSlot tls_wfet_slot;

static bool wfet_park_stream(void* s) {
    WfetApi& a = wfet_api();
    if (!a.ready || a.disabled.load(std::memory_order_relaxed)) return false;
    int cap = 0;
    if (a.is_cap(s, &cap) != 0 || cap != 0) return false;
    if (!tls_wfet_slot.init) {
        tls_wfet_slot.init = true;
        void* p = nullptr;
        uint64_t dp = 0;
        if (a.host_alloc(&p, 64, 2) == 0 && p && a.get_dev(&dp, p, 0) == 0 && dp != 0) {
            *reinterpret_cast<uint32_t*>(p) = 0;
            tls_wfet_slot.host_ptr = reinterpret_cast<volatile uint32_t*>(p);
            tls_wfet_slot.dev_ptr = dp;
        }
    }
    if (!tls_wfet_slot.host_ptr) return false;
    uint32_t next = tls_wfet_slot.seq + 1u;
    if (next == 0u) next = 1u;
    tls_wfet_slot.seq = next;
    int rc = a.write_val(s, tls_wfet_slot.dev_ptr, next, 0);
    if (rc != 0) {
        if (rc == 801) a.disabled.store(true, std::memory_order_relaxed);
        return false;
    }
    const uint32_t* hp = const_cast<const uint32_t*>(tls_wfet_slot.host_ptr);
    for (int iter = 0; iter < 5000; ++iter) {
        if (__atomic_load_n(hp, __ATOMIC_ACQUIRE) == next) return true;
        uint64_t now = 0;
        asm volatile("mrs %0, cntvct_el0" : "=r"(now));
        uint64_t dl = now + a.ticks_100us;
        uint32_t val = 0;
        asm volatile(
            ".arch armv8.7-a\n"
            "sevl\n"
            "wfe\n"
            "ldxr %w0, [%1]\n"
            "cmp %w0, %w2\n"
            "b.eq 2f\n"
            "wfet %3\n"
            "2:\n"
            "clrex\n"
            ".arch armv8-a\n"
            : "=&r"(val)
            : "r"(hp), "r"(next), "r"(dl)
            : "cc", "memory"
        );
        if (val == next || __atomic_load_n(hp, __ATOMIC_ACQUIRE) == next) return true;
        if (a.query(s) != 600) break;
    }
    return true;
}
}
#endif

extern "C" cublasHandle_t rad_cuda_cublas_handle(cudaStream_t s) {
    std::lock_guard<std::mutex> lk(g_cublas_mtx);
    if (!g_cublas_handle) {
        cublasCreate(&g_cublas_handle);
        cublasSetMathMode(g_cublas_handle, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(g_cublas_handle, s);
    return g_cublas_handle;
}

static inline cudaMemcpyKind to_cuda_kind(int kind) {
    if (kind == 1) return cudaMemcpyHostToDevice;
    if (kind == 2) return cudaMemcpyDeviceToHost;
    if (kind == 3) return cudaMemcpyDeviceToDevice;
    return cudaMemcpyDefault;
}

__global__ void rad_memset_d32_k(uint32_t* dst, uint32_t val, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

extern "C" {

int hipMalloc(void** ptr, size_t size) {
    return (int)cudaMalloc(ptr, size);
}
int hipFree(void* ptr) {
    return (int)cudaFree(ptr);
}
int hipMemcpy(void* dst, const void* src, size_t size, int kind) {
    return (int)cudaMemcpy(dst, src, size, to_cuda_kind(kind));
}
int hipMemcpyAsync(void* dst, const void* src, size_t size, int kind, void* stream) {
    return (int)cudaMemcpyAsync(dst, src, size, to_cuda_kind(kind), (cudaStream_t)stream);
}
int hipStreamCreate(void** s) {
    return (int)cudaStreamCreate((cudaStream_t*)s);
}
int hipStreamDestroy(void* s) {
    return (int)cudaStreamDestroy((cudaStream_t)s);
}
int hipStreamSynchronize(void* s) {
#if defined(__aarch64__) && defined(__linux__)
    (void)wfet_park_stream(s);
#endif
    return (int)cudaStreamSynchronize((cudaStream_t)s);
}
int hipEventCreateWithFlags(void** ev, unsigned int flags) {
    return (int)cudaEventCreateWithFlags((cudaEvent_t*)ev, flags);
}
int hipEventDestroy(void* ev) {
    return (int)cudaEventDestroy((cudaEvent_t)ev);
}
int hipEventRecord(void* ev, void* s) {
    return (int)cudaEventRecord((cudaEvent_t)ev, (cudaStream_t)s);
}
int hipStreamWaitEvent(void* s, void* ev, unsigned int flags) {
    return (int)cudaStreamWaitEvent((cudaStream_t)s, (cudaEvent_t)ev, flags);
}
int hipMemsetD32Async(void* dst, int value, size_t count, void* stream) {
    if (count == 0) return 0;
    if (value == 0) {
        return (int)cudaMemsetAsync(dst, 0, count * 4u, (cudaStream_t)stream);
    }
    size_t blk = (count + 255u) / 256u;
    rad_memset_d32_k<<<(unsigned int)blk, 256, 0, (cudaStream_t)stream>>>((uint32_t*)dst, (uint32_t)value, count);
    return 0;
}
extern "C" void rad_cu_invalidate_xi8(const void* xq);

int hipStreamBeginCapture(void* s, int mode) {
    rad_cu_invalidate_xi8(nullptr);
    return (int)cudaStreamBeginCapture((cudaStream_t)s, (cudaStreamCaptureMode)mode);
}
int hipStreamEndCapture(void* s, void** g) {
    rad_cu_invalidate_xi8(nullptr);
    return (int)cudaStreamEndCapture((cudaStream_t)s, (cudaGraph_t*)g);
}
int hipGraphInstantiate(void** e, void* g, uint64_t flags) {
    return (int)cudaGraphInstantiateWithFlags((cudaGraphExec_t*)e, (cudaGraph_t)g, flags);
}
int hipGraphLaunch(void* e, void* s) {
    return (int)cudaGraphLaunch((cudaGraphExec_t)e, (cudaStream_t)s);
}
int hipSetDevice(int d) {
    return (int)cudaSetDevice(d);
}
int hipSetDeviceFlags(unsigned int flags) {
#if defined(__aarch64__) && defined(__linux__)
    if (flags == 1 && wfet_api().ready) {
        return (int)cudaSetDeviceFlags(cudaDeviceScheduleYield | cudaDeviceMapHost);
    }
#endif
    return (int)cudaSetDeviceFlags(flags);
}
int hipGetDevice(int* d) {
    return (int)cudaGetDevice(d);
}
int hipGetDeviceCount(int* count) {
    return (int)cudaGetDeviceCount(count);
}
int hipDeviceCanAccessPeer(int* can_access, int dev, int peer) {
    return (int)cudaDeviceCanAccessPeer(can_access, dev, peer);
}
int hipDeviceEnablePeerAccess(int peer, unsigned int flags) {
    return (int)cudaDeviceEnablePeerAccess(peer, flags);
}
int hipMemcpyPeerAsync(void* dst, int dst_dev, const void* src, int src_dev, size_t size, void* stream) {
    return (int)cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, size, (cudaStream_t)stream);
}
int hipHostMalloc(void** ptr, size_t size, unsigned int flags) {
    return (int)cudaHostAlloc(ptr, size, flags);
}
int hipHostFree(void* ptr) {
    return (int)cudaFreeHost(ptr);
}
int hipMemGetInfo(size_t* free_b, size_t* total_b) {
    return (int)cudaMemGetInfo(free_b, total_b);
}

}

__global__ void cu_hc_f32_to_bf16_k(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = reinterpret_cast<const float4*>(src)[i];
    uint2 u;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
    b2[0] = __float22bfloat162_rn(make_float2(v.x, v.y));
    b2[1] = __float22bfloat162_rn(make_float2(v.z, v.w));
    reinterpret_cast<uint2*>(dst)[i] = u;
}

__global__ void cu_hc_bf16_to_f32_k(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    uint2 u = reinterpret_cast<const uint2*>(src)[i];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 a = __bfloat1622float2(b2[0]);
    float2 b = __bfloat1622float2(b2[1]);
    reinterpret_cast<float4*>(dst)[i] = make_float4(a.x, a.y, b.x, b.y);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
static __device__ __forceinline__ uint16_t rt_cvt_e4m3x2(float a, float b) {
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ uint32_t rt_e4m3x2_to_f16x2(uint16_t u) {
    uint32_t r;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(u));
    return r;
}

static __device__ __forceinline__ void rt_ue8m0_from_amax(float amax, uint8_t& sf, float& inv_sf) {
    float e_raw = amax * (1.0f / 448.0f);
    if (e_raw <= 1e-30f) { sf = 127u; inv_sf = 0.0f; return; }
    uint32_t bits = __float_as_uint(e_raw);
    int exp_u = (int)((bits >> 23) & 0xffu) - 127;
    if ((bits & 0x7fffffu) != 0u) exp_u += 1;
    int ue8 = exp_u + 127;
    if (ue8 < 1) ue8 = 1;
    if (ue8 > 254) ue8 = 254;
    sf = (uint8_t)ue8;
    inv_sf = __uint_as_float((uint32_t)(254 - ue8) << 23);
}
#endif

__global__ void cu_hc_f32_to_fp8_k(const float* __restrict__ src, uint8_t* __restrict__ dst, uint8_t* __restrict__ sf_out, size_t n4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = reinterpret_cast<const float4*>(src)[i];
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    uint8_t sf; float inv_sf;
    rt_ue8m0_from_amax(am, sf, inv_sf);
    if ((i & 7u) == 0u) sf_out[i >> 3] = sf;
    uint16_t p0 = rt_cvt_e4m3x2(v.x * inv_sf, v.y * inv_sf);
    uint16_t p1 = rt_cvt_e4m3x2(v.z * inv_sf, v.w * inv_sf);
    reinterpret_cast<uint32_t*>(dst)[i] = (uint32_t)p0 | ((uint32_t)p1 << 16);
#endif
}

__global__ void cu_hc_fp8_to_f32_k(const uint8_t* __restrict__ src, const uint8_t* __restrict__ sf_in, float* __restrict__ dst, size_t n4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    uint32_t u = reinterpret_cast<const uint32_t*>(src)[i];
    float sc = __uint_as_float((uint32_t)sf_in[i >> 3] << 23);
    uint32_t h0 = rt_e4m3x2_to_f16x2((uint16_t)(u & 0xffffu));
    uint32_t h1 = rt_e4m3x2_to_f16x2((uint16_t)(u >> 16));
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    reinterpret_cast<float4*>(dst)[i] = make_float4(a.x * sc, a.y * sc, b.x * sc, b.y * sc);
#endif
}

static const float* g_hc_bf16_src = nullptr;
static __nv_bfloat16* g_hc_bf16_buf = nullptr;
static size_t g_hc_bf16_cap = 0;
static const float* g_hc_fp8_src = nullptr;
static uint8_t* g_hc_fp8_buf = nullptr;
static uint8_t* g_hc_fp8_sf = nullptr;
static size_t g_hc_fp8_cap = 0;

static bool rt_hc_fp8_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_HC_STREAMS_FP8");
        if (ev && ev[0]) {
            cached = (ev[0] == '0') ? 0 : 1;
        } else {
            int dev = 0, maj = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                maj >= 12) {
                cached = 1;
            } else {
                cached = 0;
            }
        }
    }
    return cached != 0;
}

extern "C" {

void* rad_cu_get_hc_streams_bf16(const float* p) {
    return (p != nullptr && p == g_hc_bf16_src) ? (void*)g_hc_bf16_buf : nullptr;
}

uint8_t* rad_cu_get_hc_streams_fp8(const float* p, uint8_t** out_sf) {
    if (p != nullptr && p == g_hc_fp8_src && g_hc_fp8_buf != nullptr && g_hc_fp8_sf != nullptr) {
        if (out_sf) *out_sf = g_hc_fp8_sf;
        return g_hc_fp8_buf;
    }
    if (out_sf) *out_sf = nullptr;
    return nullptr;
}

int rad_llm_hc_streams_bf16(void* s_v, float* streams, int n_elems, int enable) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (!enable) {
        if (streams && streams == g_hc_fp8_src && g_hc_fp8_buf && g_hc_fp8_sf && n_elems > 0 && (n_elems & 31) == 0) {
            size_t n4 = (size_t)(n_elems >> 2);
            cu_hc_fp8_to_f32_k<<<(unsigned)((n4 + 255u) / 256u), 256, 0, s>>>(g_hc_fp8_buf, g_hc_fp8_sf, streams, n4);
        }
        if (streams && streams == g_hc_bf16_src && g_hc_bf16_buf && n_elems > 0 && (n_elems & 3) == 0) {
            size_t n4 = (size_t)(n_elems >> 2);
            cu_hc_bf16_to_f32_k<<<(unsigned)((n4 + 255u) / 256u), 256, 0, s>>>(g_hc_bf16_buf, streams, n4);
        }
        g_hc_bf16_src = nullptr;
        g_hc_fp8_src = nullptr;
        return 0;
    }
    if (!streams || n_elems <= 0 || (n_elems & 3) != 0) return 1;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return 1;
    if (rt_hc_fp8_enabled() && n_elems >= 128 * 8192 && (n_elems % 8192) == 0) {
        size_t need = (size_t)n_elems;
        if (need > g_hc_fp8_cap) {
            if (g_hc_fp8_buf) cudaFree(g_hc_fp8_buf);
            if (g_hc_fp8_sf) cudaFree(g_hc_fp8_sf);
            if (cudaMalloc(&g_hc_fp8_buf, need) != cudaSuccess || cudaMalloc(&g_hc_fp8_sf, need >> 5) != cudaSuccess) {
                if (g_hc_fp8_buf) cudaFree(g_hc_fp8_buf);
                if (g_hc_fp8_sf) cudaFree(g_hc_fp8_sf);
                g_hc_fp8_buf = nullptr; g_hc_fp8_sf = nullptr; g_hc_fp8_cap = 0;
                return 1;
            }
            g_hc_fp8_cap = need;
        }
        size_t n4 = need >> 2;
        cu_hc_f32_to_fp8_k<<<(unsigned)((n4 + 255u) / 256u), 256, 0, s>>>(streams, g_hc_fp8_buf, g_hc_fp8_sf, n4);
        g_hc_fp8_src = streams;
        g_hc_bf16_src = nullptr;
        return 0;
    }
    size_t need = (size_t)n_elems;
    if (need > g_hc_bf16_cap) {
        if (g_hc_bf16_buf) cudaFree(g_hc_bf16_buf);
        if (cudaMalloc(&g_hc_bf16_buf, need * sizeof(__nv_bfloat16)) != cudaSuccess) {
            g_hc_bf16_buf = nullptr; g_hc_bf16_cap = 0; return 1;
        }
        g_hc_bf16_cap = need;
    }
    size_t n4 = need >> 2;
    cu_hc_f32_to_bf16_k<<<(unsigned)((n4 + 255u) / 256u), 256, 0, s>>>(streams, g_hc_bf16_buf, n4);
    g_hc_bf16_src = streams;
    g_hc_fp8_src = nullptr;
    return 0;
}

int hipGetLastError(void) {
    return (int)cudaGetLastError();
}

}
