#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stddef.h>
#include <mutex>

static std::mutex g_cublas_mtx;
static cublasHandle_t g_cublas_handle = nullptr;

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
int hipStreamSynchronize(void* s) {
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

static const float* g_hc_bf16_src = nullptr;
static __nv_bfloat16* g_hc_bf16_buf = nullptr;
static size_t g_hc_bf16_cap = 0;

extern "C" {

void* rad_cu_get_hc_streams_bf16(const float* p) {
    return (p != nullptr && p == g_hc_bf16_src) ? (void*)g_hc_bf16_buf : nullptr;
}

int rad_llm_hc_streams_bf16(void* s_v, float* streams, int n_elems, int enable) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (!enable) {
        if (streams && streams == g_hc_bf16_src && g_hc_bf16_buf && n_elems > 0 && (n_elems & 3) == 0) {
            size_t n4 = (size_t)(n_elems >> 2);
            cu_hc_bf16_to_f32_k<<<(unsigned)((n4 + 255u) / 256u), 256, 0, s>>>(g_hc_bf16_buf, streams, n4);
        }
        g_hc_bf16_src = nullptr;
        return 0;
    }
    if (!streams || n_elems <= 0 || (n_elems & 3) != 0) return 1;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return 1;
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
    return 0;
}

int hipGetLastError(void) {
    return (int)cudaGetLastError();
}

}
