#include <cuda_runtime.h>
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
int hipStreamBeginCapture(void* s, int mode) {
    return (int)cudaStreamBeginCapture((cudaStream_t)s, (cudaStreamCaptureMode)mode);
}
int hipStreamEndCapture(void* s, void** g) {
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
int hipGetLastError(void) {
    return (int)cudaGetLastError();
}

}
