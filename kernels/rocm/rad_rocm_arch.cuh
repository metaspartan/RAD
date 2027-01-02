#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef int32_t wmma_i8_v __attribute__((ext_vector_type(8)));
typedef int32_t wmma_i4_v __attribute__((ext_vector_type(4)));
typedef int32_t wmma_i2_v __attribute__((ext_vector_type(2)));
typedef float wmma_f8_v __attribute__((ext_vector_type(8)));
typedef _Float16 wmma_h16_v __attribute__((ext_vector_type(16)));
typedef _Float16 wmma_h8_v __attribute__((ext_vector_type(8)));

#if defined(__gfx1200__) || defined(__gfx1201__)
#define RAD_ROCM_IS_GFX12 1
#else
#define RAD_ROCM_IS_GFX12 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define RAD_ROCM_IS_GFX11 1
#else
#define RAD_ROCM_IS_GFX11 0
#endif

#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || \
    defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)
#define RAD_ROCM_IS_GFX9_DOT 1
#else
#define RAD_ROCM_IS_GFX9_DOT 0
#endif

template <bool A_SIGNED, bool B_SIGNED>
__device__ __forceinline__ int32_t rad_sudot4_t(int32_t a, int32_t b, int32_t acc) {
#if RAD_ROCM_IS_GFX12 || RAD_ROCM_IS_GFX11
    return __builtin_amdgcn_sudot4(A_SIGNED, a, B_SIGNED, b, acc, false);
#elif RAD_ROCM_IS_GFX9_DOT
    if constexpr (!A_SIGNED && !B_SIGNED) {
        return (int32_t)__builtin_amdgcn_udot4((uint32_t)a, (uint32_t)b, (uint32_t)acc, false);
    } else if constexpr (A_SIGNED && B_SIGNED) {
        return __builtin_amdgcn_sdot4(a, b, acc, false);
    } else if constexpr (!A_SIGNED && B_SIGNED) {
        if ((((uint32_t)a & 0x80808080u) == 0u)) {
            return __builtin_amdgcn_sdot4(a, b, acc, false);
        }
    }
    int32_t s = acc;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t va = A_SIGNED ? (int32_t)(int8_t)((a >> (i * 8)) & 0xFF) : (int32_t)(uint8_t)((a >> (i * 8)) & 0xFF);
        int32_t vb = B_SIGNED ? (int32_t)(int8_t)((b >> (i * 8)) & 0xFF) : (int32_t)(uint8_t)((b >> (i * 8)) & 0xFF);
        s += va * vb;
    }
    return s;
#else
    int32_t s = acc;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t va = A_SIGNED ? (int32_t)(int8_t)((a >> (i * 8)) & 0xFF) : (int32_t)(uint8_t)((a >> (i * 8)) & 0xFF);
        int32_t vb = B_SIGNED ? (int32_t)(int8_t)((b >> (i * 8)) & 0xFF) : (int32_t)(uint8_t)((b >> (i * 8)) & 0xFF);
        s += va * vb;
    }
    return s;
#endif
}

#define rad_sudot4(as_, a_, bs_, b_, acc_, sat_) rad_sudot4_t<(as_), (bs_)>(a_, b_, acc_)

__device__ __forceinline__ wmma_f8_v rad_wmma_f32_16x16x16_f16(wmma_h8_v a, wmma_h8_v b, wmma_f8_v c) {
#if RAD_ROCM_IS_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif RAD_ROCM_IS_GFX11
    typedef _Float16 wmma_h16_v __attribute__((ext_vector_type(16)));
    int lane = threadIdx.x & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int src_a = ((col & 1) << 3) | (col >> 1);
    uint32_t a32[4], b32[4];
    __builtin_memcpy(a32, &a, 16);
    __builtin_memcpy(b32, &b, 16);
    uint32_t af[8], bf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        af[i] = (uint32_t)__shfl((int)a32[i], src_a, 32);
        af[i + 4] = (uint32_t)__shfl((int)a32[i], src_a + 16, 32);
        uint32_t bo = (uint32_t)__shfl_xor((int)b32[i], 16, 32);
        bf[i] = half ? bo : b32[i];
        bf[i + 4] = half ? b32[i] : bo;
    }
    wmma_h16_v a16, b16;
    __builtin_memcpy(&a16, af, 32);
    __builtin_memcpy(&b16, bf, 32);
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a16, b16, c);
#else
    int lane = threadIdx.x & 31;
    int half = lane >> 4;
    uint32_t a32[4], b32[4];
    __builtin_memcpy(a32, &a, 16);
    __builtin_memcpy(b32, &b, 16);
    float bfull[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t bo = (uint32_t)__shfl_xor((int)b32[i], 16, 32);
        uint32_t lo = half ? bo : b32[i];
        uint32_t hi = half ? b32[i] : bo;
        __half2 hlo = *reinterpret_cast<const __half2*>(&lo);
        __half2 hhi = *reinterpret_cast<const __half2*>(&hi);
        bfull[i * 2 + 0] = __low2float(hlo);
        bfull[i * 2 + 1] = __high2float(hlo);
        bfull[8 + i * 2 + 0] = __low2float(hhi);
        bfull[8 + i * 2 + 1] = __high2float(hhi);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int row = half * 8 + r;
        float acc = c[r];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t alo = (uint32_t)__shfl((int)a32[i], row, 32);
            uint32_t ahi = (uint32_t)__shfl((int)a32[i], row + 16, 32);
            __half2 hlo = *reinterpret_cast<const __half2*>(&alo);
            __half2 hhi = *reinterpret_cast<const __half2*>(&ahi);
            acc = fmaf(__low2float(hlo), bfull[i * 2 + 0], acc);
            acc = fmaf(__high2float(hlo), bfull[i * 2 + 1], acc);
            acc = fmaf(__low2float(hhi), bfull[8 + i * 2 + 0], acc);
            acc = fmaf(__high2float(hhi), bfull[8 + i * 2 + 1], acc);
        }
        c[r] = acc;
    }
    return c;
#endif
}

template <bool A_SIGNED, bool B_SIGNED>
__device__ __forceinline__ wmma_i8_v rad_wmma_i32_16x16x16_iu8_t(wmma_i2_v a, wmma_i2_v b, wmma_i8_v c) {
#if RAD_ROCM_IS_GFX12
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(A_SIGNED, a, B_SIGNED, b, c, false);
#elif RAD_ROCM_IS_GFX11
    typedef int32_t wmma_i4_v __attribute__((ext_vector_type(4)));
    int lane = threadIdx.x & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int src_a = ((col & 1) << 3) | (col >> 1);
    wmma_i4_v a4, b4;
    a4[0] = __shfl(a[0], src_a, 32);
    a4[1] = __shfl(a[1], src_a, 32);
    a4[2] = __shfl(a[0], src_a + 16, 32);
    a4[3] = __shfl(a[1], src_a + 16, 32);
    int32_t bo0 = __shfl_xor(b[0], 16, 32);
    int32_t bo1 = __shfl_xor(b[1], 16, 32);
    b4[0] = half ? bo0 : b[0];
    b4[1] = half ? bo1 : b[1];
    b4[2] = half ? b[0] : bo0;
    b4[3] = half ? b[1] : bo1;
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(A_SIGNED, a4, B_SIGNED, b4, c, false);
#else
    int lane = threadIdx.x & 31;
    int half = lane >> 4;
    int32_t bo0 = __shfl_xor(b[0], 16, 32);
    int32_t bo1 = __shfl_xor(b[1], 16, 32);
    int32_t b0 = half ? bo0 : b[0];
    int32_t b1 = half ? bo1 : b[1];
    int32_t b2 = half ? b[0] : bo0;
    int32_t b3 = half ? b[1] : bo1;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int row = half * 8 + r;
        int32_t a0 = __shfl(a[0], row, 32);
        int32_t a1 = __shfl(a[1], row, 32);
        int32_t a2 = __shfl(a[0], row + 16, 32);
        int32_t a3 = __shfl(a[1], row + 16, 32);
        int32_t s = c[r];
        s = rad_sudot4_t<A_SIGNED, B_SIGNED>(a0, b0, s);
        s = rad_sudot4_t<A_SIGNED, B_SIGNED>(a1, b1, s);
        s = rad_sudot4_t<A_SIGNED, B_SIGNED>(a2, b2, s);
        s = rad_sudot4_t<A_SIGNED, B_SIGNED>(a3, b3, s);
        c[r] = s;
    }
    return c;
#endif
}

#define rad_wmma_i32_16x16x16_iu8(as_, a_, bs_, b_, c_, sat_) rad_wmma_i32_16x16x16_iu8_t<(as_), (bs_)>(a_, b_, c_)

#if RAD_ROCM_IS_GFX11
__device__ __forceinline__ int rad_gfx11_src_a(int col) {
    return ((col & 1) << 3) | (col >> 1);
}

template <bool A_SIGNED, bool B_SIGNED>
__device__ __forceinline__ wmma_i8_v rad_wmma_i32_16x16x16_iu8_gfx11(wmma_i4_v a4, wmma_i4_v b4, wmma_i8_v c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(A_SIGNED, a4, B_SIGNED, b4, c, false);
}

__device__ __forceinline__ wmma_f8_v rad_wmma_f32_16x16x16_f16_gfx11(wmma_h16_v a16, wmma_h16_v b16, wmma_f8_v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a16, b16, c);
}

__device__ __forceinline__ wmma_h16_v rad_gfx11_pack_h16_from_half8(wmma_h8_v v, int half) {
    uint32_t v32[4], vf[8];
    __builtin_memcpy(v32, &v, 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t vo = (uint32_t)__shfl_xor((int)v32[i], 16, 32);
        vf[i] = half ? vo : v32[i];
        vf[i + 4] = half ? v32[i] : vo;
    }
    wmma_h16_v out;
    __builtin_memcpy(&out, vf, 32);
    return out;
}

__device__ __forceinline__ wmma_h16_v rad_gfx11_load_h16(const _Float16* p) {
    uint4 v0 = *reinterpret_cast<const uint4*>(p);
    uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
    uint4 arr[2] = {v0, v1};
    wmma_h16_v out;
    __builtin_memcpy(&out, arr, 32);
    return out;
}
#endif

#if RAD_ROCM_IS_GFX12
typedef float rad_f2_v __attribute__((ext_vector_type(2)));
typedef __bf16 wmma_bf8_v __attribute__((ext_vector_type(8)));
__device__ __forceinline__ int32_t rad_pack4_fp8(float a, float b, float c, float d) {
    uint32_t p = 0u;
    p = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, p, false);
    p = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, p, true);
    return (int32_t)p;
}

__device__ __forceinline__ float4 rad_unpack4_fp8(uint32_t p) {
    rad_f2_v lo = __builtin_amdgcn_cvt_pk_f32_fp8(p, false);
    rad_f2_v hi = __builtin_amdgcn_cvt_pk_f32_fp8(p, true);
    return make_float4(lo[0], lo[1], hi[0], hi[1]);
}

__device__ __forceinline__ wmma_f8_v rad_wmma_f32_16x16x16_fp8(wmma_i2_v a, wmma_i2_v b, wmma_f8_v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

__device__ __forceinline__ wmma_f8_v rad_wmma_f32_16x16x16_bf16(wmma_bf8_v a, wmma_bf8_v b, wmma_f8_v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ void rad_s_setprio(int p) {
    if (p == 0) __builtin_amdgcn_s_setprio(0);
    else if (p == 1) __builtin_amdgcn_s_setprio(1);
    else if (p == 2) __builtin_amdgcn_s_setprio(2);
    else __builtin_amdgcn_s_setprio(3);
}

__device__ __forceinline__ void rad_sched_barrier() {
    __builtin_amdgcn_sched_barrier(0);
}
#else
__device__ __forceinline__ int32_t rad_pack4_fp8(float, float, float, float) {
    return 0;
}

__device__ __forceinline__ float4 rad_unpack4_fp8(uint32_t) {
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

__device__ __forceinline__ wmma_f8_v rad_wmma_f32_16x16x16_fp8(wmma_i2_v, wmma_i2_v, wmma_f8_v c) {
    return c;
}

__device__ __forceinline__ void rad_s_setprio(int) {}

__device__ __forceinline__ void rad_sched_barrier() {}
#endif

static inline bool rad_rocm_device_is_gfx12() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            cached = (prop.gcnArchName[0] == 'g' && prop.gcnArchName[1] == 'f' &&
                      prop.gcnArchName[2] == 'x' && prop.gcnArchName[3] == '1' &&
                      prop.gcnArchName[4] == '2') ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached == 1;
}
