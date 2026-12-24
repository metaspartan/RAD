#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#endif

typedef void* hipStream_t;
typedef void* hipEvent_t;

#ifdef __cplusplus
extern "C" {
#endif

void rad_mtl_init(void);
void rad_mtl_sync(hipStream_t stream);
void rad_mtl_flush_async(hipStream_t stream);
void rad_mtl_concurrent_enter(hipStream_t stream);
void rad_mtl_concurrent_leave(hipStream_t stream);
void rad_mtl_next_no_barrier(hipStream_t stream);
void rad_mtl_dispatch(
    hipStream_t stream,
    const char* kernel_name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    const void* const* bufs,
    int n_bufs,
    const void* params,
    size_t params_size
);
void rad_mtl_dispatch_cache(
    hipStream_t stream,
    const char* kernel_name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    const void* const* bufs,
    int n_bufs,
    const void* params,
    size_t params_size
);
void rad_mtl_dispatch_tgmem(
    hipStream_t stream,
    const char* kernel_name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    const void* const* bufs,
    int n_bufs,
    const void* params,
    size_t params_size,
    size_t tg_mem_bytes
);
void rad_mtl_dispatch_indirect(
    hipStream_t stream,
    const char* kernel_name,
    const void* indirect_buf,
    size_t indirect_offset,
    uint32_t tx, uint32_t ty, uint32_t tz,
    const void* const* bufs,
    int n_bufs,
    const void* params,
    size_t params_size
);
void rad_mtl_fill_gpu_addrs(const void* const* ptrs, uint64_t* out_addrs, int count);
int rad_mtl_register_nocopy(const void* ptr, size_t len);
void rad_mtl_unregister_nocopy(const void* ptr);
void rad_mtl_dispatch_res(
    hipStream_t stream,
    const char* kernel_name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    const void* const* bufs,
    int n_bufs,
    const void* params,
    size_t params_size,
    const void* const* res_ptrs,
    int n_res,
    int res_write
);
void rad_mtl_blit_copy(hipStream_t stream, void* dst, const void* src, size_t bytes);
void rad_mtl_blit_zero(hipStream_t stream, void* dst, size_t bytes);
int rad_mtl_mps_f16_gemm(hipStream_t stream, const void* w_f16, const void* x_f16, float* y_f32, int n, int k, int b);
void* rad_mtl_scratch_arg(size_t bytes);
int rad_mtl_has_metal4(void);
int rad_mtl_metal4_minor(void);
int rad_mtl_has_nax(void);
int rad_mtl_apple_family(void);
int rad_mtl_gpu_cores(void);
size_t rad_mtl_max_working_set_bytes(void);
int rad_mtl_is_compact_nax(void);
int rad_mtl_stream_idle(hipStream_t stream);
uint64_t rad_mtl_get_gen(void);
void rad_mtl_force_barrier(hipStream_t stream);

#ifdef __cplusplus
}
#endif
