#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

__device__ __forceinline__ uint4 mma_ld_trel_u4(const uint4* p) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ void mma_cp_async_16(void* smem_ptr, const void* glob_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(glob_ptr);
#endif
}

__device__ __forceinline__ void mma_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mma_cp_async_wait0() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void mma_cp_async_wait_n() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ float mma_swiglu_f32(float g, float u, float lim) {
    float gc = fminf(g, lim);
    float uc = fminf(fmaxf(u, -lim), lim);
    return (gc / (1.0f + exp2f(-gc * 1.4426950408889634f))) * uc;
}

__device__ __forceinline__ void mma_store_z_row(
    float* z_f32, size_t row, int N, int col_base, int sk, int split_k, int slice_stride,
    float a0, float a1, float b0, float b1
) {
    if (slice_stride > 0) {
        float* z = z_f32 + ((size_t)sk * slice_stride + row) * N + col_base;
        z[0] = a0; z[1] = a1; z[8] = b0; z[9] = b1;
    } else {
        float* z = z_f32 + row * N + col_base;
        if (split_k == 1) {
            z[0] = a0; z[1] = a1; z[8] = b0; z[9] = b1;
        } else {
            atomicAdd(z + 0, a0); atomicAdd(z + 1, a1);
            atomicAdd(z + 8, b0); atomicAdd(z + 9, b1);
        }
    }
}

__device__ __forceinline__ uint32_t mma_fshift(uint32_t b, uint32_t a, int shift) {
    return (shift < 32) ? __funnelshift_r(b, a, shift) : (a >> (shift - 32));
}

__device__ __forceinline__ half2 mma_decode_mul1_2(uint32_t idx0, uint32_t idx1) {
    uint32_t x0 = idx0 * 0x83DCD12Du;
    uint32_t x1 = idx1 * 0x83DCD12Du;
    uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
    half2 k_inv = __half2half2(__ushort_as_half(0x1eee));
    half2 k_bias = __half2half2(__ushort_as_half(0xc931));
    uint32_t p = __byte_perm(sum0, sum1, 0x5410u);
    half2 h = *reinterpret_cast<const half2*>(&p);
    return __hfma2(h, k_inv, k_bias);
}

__device__ __forceinline__ half2 mma_decode_mcg_2(uint32_t idx0, uint32_t idx1) {
    uint32_t x0 = idx0 * 0xCBAC1FEDu;
    uint32_t x1 = idx1 * 0xCBAC1FEDu;
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
    half2 h0 = *reinterpret_cast<const half2*>(&x0);
    half2 h1 = *reinterpret_cast<const half2*>(&x1);
    return __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
}

__device__ __forceinline__ half2 mma_decode_mul1_2_sc64(uint32_t idx0, uint32_t idx1) {
    uint32_t x0 = idx0 * 0x83DCD12Du;
    uint32_t x1 = idx1 * 0x83DCD12Du;
    uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
    half2 k_inv = __half2half2(__ushort_as_half(0x36ee));
    half2 k_bias = __half2half2(__ushort_as_half(0xe131));
    uint32_t p = __byte_perm(sum0, sum1, 0x5410u);
    half2 h = *reinterpret_cast<const half2*>(&p);
    return __hfma2(h, k_inv, k_bias);
}

template <int CB>
__device__ __forceinline__ half2 mma_decode_2(uint32_t idx0, uint32_t idx1) {
    if constexpr (CB == 0) return mma_decode_mul1_2(idx0, idx1);
    else return mma_decode_mcg_2(idx0, idx1);
}

template <int CB>
__device__ __forceinline__ half2 mma_decode_2_sc64(uint32_t idx0, uint32_t idx1) {
    if constexpr (CB == 0) return mma_decode_mul1_2_sc64(idx0, idx1);
    else {
        half2 sc64 = __float2half2_rn(64.0f);
        return __hmul2(mma_decode_mcg_2(idx0, idx1), sc64);
    }
}

template <int BITS, int CB>
__device__ __forceinline__ void mma_dq4_mul1(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
    constexpr int WORDS = BITS * 8;
    int b0 = (t_offset + 257) * BITS - 16;
    int b2 = b0 + 3 * BITS + 16;
    int i0 = b0 >> 5;
    int i2 = (b2 - 1) >> 5;
    int s2 = ((i2 + 1) << 5) - b2;
    uint32_t a = ptr[(i0 >= WORDS) ? (i0 - WORDS) : i0];
    uint32_t b = ptr[(i2 >= WORDS) ? (i2 - WORDS) : i2];
    if constexpr (BITS <= 5) {
        uint32_t t = __funnelshift_r(b, a, s2);
        uint32_t w3 = t & 0xffffu;
        uint32_t w2 = (t >> BITS) & 0xffffu;
        uint32_t w1 = (t >> (BITS * 2)) & 0xffffu;
        uint32_t w0 = (t >> (BITS * 3)) & 0xffffu;
        out0 = mma_decode_2<CB>(w0, w1);
        out1 = mma_decode_2<CB>(w2, w3);
    } else {
        uint32_t w3 = mma_fshift(b, a, s2) & 0xffffu;
        uint32_t w2 = mma_fshift(b, a, s2 + BITS) & 0xffffu;
        uint32_t w1 = mma_fshift(b, a, s2 + BITS * 2) & 0xffffu;
        uint32_t w0 = mma_fshift(b, a, s2 + BITS * 3) & 0xffffu;
        out0 = mma_decode_2<CB>(w0, w1);
        out1 = mma_decode_2<CB>(w2, w3);
    }
}

template <int HALVES, int CB>
__device__ __forceinline__ void mma_dq4_e4m3_sc64(const uint32_t* ptr, int t_offset, uint32_t& packed_e4m3x4) {
    half2 f0, f1;
    if constexpr ((HALVES & 1) == 1) {
        constexpr int WORDS = HALVES * 4;
        constexpr int NBITS = HALVES * 128;
        constexpr int STEP0 = (HALVES + 1) >> 1;
        constexpr int STEP1 = HALVES >> 1;
        constexpr int GSPAN = 18 + 3 * STEP1;
        int e3 = NBITS + ((t_offset * HALVES) >> 1) + 2 * HALVES;
        int i0 = (e3 - GSPAN) >> 5;
        int i2 = (e3 - 1) >> 5;
        int s2 = (-e3) & 31;
        uint32_t a = ptr[(i0 >= WORDS) ? (i0 - WORDS) : i0];
        uint32_t b = ptr[(i2 >= WORDS) ? (i2 - WORDS) : i2];
        uint32_t t = __funnelshift_r(b, a, s2);
        f0 = mma_decode_2_sc64<CB>((t >> (HALVES + STEP0)) & 0xffffu, (t >> HALVES) & 0xffffu);
        f1 = mma_decode_2_sc64<CB>((t >> STEP0) & 0xffffu, t & 0xffffu);
    } else {
        constexpr int BITS = HALVES / 2;
        constexpr int WORDS = BITS * 8;
        int b0 = (t_offset + 257) * BITS - 16;
        int b2 = b0 + 3 * BITS + 16;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        int s2 = ((i2 + 1) << 5) - b2;
        uint32_t a = ptr[(i0 >= WORDS) ? (i0 - WORDS) : i0];
        uint32_t b = ptr[(i2 >= WORDS) ? (i2 - WORDS) : i2];
        uint32_t t = __funnelshift_r(b, a, s2);
        f0 = mma_decode_2_sc64<CB>((t >> (BITS * 3)) & 0xffffu, (t >> (BITS * 2)) & 0xffffu);
        f1 = mma_decode_2_sc64<CB>((t >> BITS) & 0xffffu, t & 0xffffu);
    }
    uint16_t lo = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&f0), __NV_SATFINITE, __NV_E4M3));
    uint16_t hi = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&f1), __NV_SATFINITE, __NV_E4M3));
    packed_e4m3x4 = (uint32_t)lo | ((uint32_t)hi << 16);
}

template <int HALVES, int CB>
__device__ __forceinline__ void mma_dq4_half(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
    constexpr int WORDS = HALVES * 4;
    constexpr int NBITS = HALVES * 128;
    constexpr int STEP0 = (HALVES + 1) >> 1;
    constexpr int STEP1 = HALVES >> 1;
    constexpr int GSPAN = 18 + 3 * STEP1;
    int e3 = NBITS + ((t_offset * HALVES) >> 1) + 2 * HALVES;
    int i0 = (e3 - GSPAN) >> 5;
    int i2 = (e3 - 1) >> 5;
    int s2 = (-e3) & 31;
    uint32_t a = ptr[(i0 >= WORDS) ? (i0 - WORDS) : i0];
    uint32_t b = ptr[(i2 >= WORDS) ? (i2 - WORDS) : i2];
    uint32_t t = __funnelshift_r(b, a, s2);
    uint32_t w3 = t & 0xffffu;
    uint32_t w2 = (t >> STEP0) & 0xffffu;
    uint32_t w1 = (t >> HALVES) & 0xffffu;
    uint32_t w0 = (t >> (HALVES + STEP0)) & 0xffffu;
    out0 = mma_decode_2<CB>(w0, w1);
    out1 = mma_decode_2<CB>(w2, w3);
}

template <int BITS, int CB>
__device__ __forceinline__ void mma_dq2x2_mul1(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
    constexpr int WORDS = BITS * 8;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int b0 = (t_offset + 2 * i + 257) * BITS - 16;
        int b2 = b0 + BITS + 16;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        int s2 = ((i2 + 1) << 5) - b2;
        uint32_t a = ptr[(i0 >= WORDS) ? (i0 - WORDS) : i0];
        uint32_t b = ptr[(i2 >= WORDS) ? (i2 - WORDS) : i2];
        uint32_t w1 = mma_fshift(b, a, s2) & 0xffffu;
        uint32_t w0 = mma_fshift(b, a, s2 + BITS) & 0xffffu;
        half2 d = mma_decode_2<CB>(w0, w1);
        if (i == 0) out0 = d; else out1 = d;
    }
}

template <int CB>
__device__ __forceinline__ void mma_dq4_6bit_mul1(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
    constexpr int WORDS = 48;
    int b0 = (t_offset + 257) * 6 - 16;
    int i0 = b0 >> 5;
    int sh = b0 & 31;
    int i1 = i0 + 1;
    int i2 = i0 + 2;
    if (i0 >= WORDS) i0 -= WORDS;
    if (i1 >= WORDS) i1 -= WORDS;
    if (i2 >= WORDS) i2 -= WORDS;
    uint32_t wA = ptr[i0];
    uint32_t wB = ptr[i1];
    uint32_t wC = ptr[i2];
    uint32_t hi = __funnelshift_l(wB, wA, sh);
    uint32_t lo = __funnelshift_l(wC, wB, sh);
    uint32_t w0 = hi >> 16;
    uint32_t w1 = (hi >> 10) & 0xffffu;
    uint32_t w2 = (hi >> 4) & 0xffffu;
    uint32_t w3 = __funnelshift_r(lo, hi, 30) & 0xffffu;
    out0 = mma_decode_2<CB>(w0, w1);
    out1 = mma_decode_2<CB>(w2, w3);
}

template <int HALVES, int CB>
__device__ __forceinline__ void mma_dq8_mul1(
    const uint32_t* ptr,
    int t_offset,
    uint32_t& b00,
    uint32_t& b01,
    uint32_t& b10,
    uint32_t& b11
) {
    half2 f0, f1, f2, f3;
    if constexpr ((HALVES & 1) == 1) {
        mma_dq4_half<HALVES, CB>(ptr, t_offset, f0, f1);
        mma_dq4_half<HALVES, CB>(ptr, t_offset + 4, f2, f3);
    } else if constexpr (HALVES <= 10) {
        mma_dq4_mul1<HALVES / 2, CB>(ptr, t_offset, f0, f1);
        mma_dq4_mul1<HALVES / 2, CB>(ptr, t_offset + 4, f2, f3);
    } else if constexpr (HALVES == 12) {
        mma_dq4_6bit_mul1<CB>(ptr, t_offset, f0, f1);
        mma_dq4_6bit_mul1<CB>(ptr, t_offset + 4, f2, f3);
    } else {
        mma_dq2x2_mul1<HALVES / 2, CB>(ptr, t_offset, f0, f1);
        mma_dq2x2_mul1<HALVES / 2, CB>(ptr, t_offset + 4, f2, f3);
    }
    b00 = *reinterpret_cast<const uint32_t*>(&f0);
    b01 = *reinterpret_cast<const uint32_t*>(&f1);
    b10 = *reinterpret_cast<const uint32_t*>(&f2);
    b11 = *reinterpret_cast<const uint32_t*>(&f3);
}

__device__ __forceinline__ void mma_m16n8k16_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint16_t mma_h2_to_e4m3x2(half2 h) {
    return static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t mma_pack_e4m3x4_sc64(uint32_t h0_u, uint32_t h1_u) {
    half2 sc64 = __float2half2_rn(64.0f);
    half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&h0_u), sc64);
    half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&h1_u), sc64);
    uint16_t lo = mma_h2_to_e4m3x2(h0);
    uint16_t hi = mma_h2_to_e4m3x2(h1);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)c0; (void)c1; (void)c2; (void)c3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_warp_wht128_f32(float& v0, float& v1, float& v2, float& v3, int lane, float scale) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        v0 = p0 + sign * v0;
        v1 = p1 + sign * v1;
        v2 = p2 + sign * v2;
        v3 = p3 + sign * v3;
    }
    v0 *= scale;
    v1 *= scale;
    v2 *= scale;
    v3 *= scale;
}

__device__ __forceinline__ void mma_finish_epilogue_f16(
    float v0, float v1, float v2, float v3, int lane, float wht_scale,
    float sv0, float sv1, float sv2, float sv3,
    const half* gate_in, const half* next_suh, half* y_out,
    size_t off, int col, float swiglu_limit, int add_to_y, float clamp_lim
) {
    if (wht_scale > 0.0f) mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
    v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
    if (gate_in) {
        uint2 gq = *reinterpret_cast<const uint2*>(gate_in + off);
        float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gq.x));
        float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gq.y));
        v0 = mma_swiglu_f32(g01.x, v0, swiglu_limit);
        v1 = mma_swiglu_f32(g01.y, v1, swiglu_limit);
        v2 = mma_swiglu_f32(g23.x, v2, swiglu_limit);
        v3 = mma_swiglu_f32(g23.y, v3, swiglu_limit);
    } else if (add_to_y) {
        uint2 yq = *reinterpret_cast<const uint2*>(y_out + off);
        float2 y01 = __half22float2(*reinterpret_cast<const half2*>(&yq.x));
        float2 y23 = __half22float2(*reinterpret_cast<const half2*>(&yq.y));
        v0 += y01.x; v1 += y01.y; v2 += y23.x; v3 += y23.y;
    }
    if (next_suh) {
        uint2 nq = __ldg(reinterpret_cast<const uint2*>(next_suh + col));
        float2 n01 = __half22float2(*reinterpret_cast<const half2*>(&nq.x));
        float2 n23 = __half22float2(*reinterpret_cast<const half2*>(&nq.y));
        v0 *= n01.x; v1 *= n01.y; v2 *= n23.x; v3 *= n23.y;
        mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
    }
    if (clamp_lim > 0.0f) {
        v0 = fmaxf(fminf(v0, clamp_lim), -clamp_lim);
        v1 = fmaxf(fminf(v1, clamp_lim), -clamp_lim);
        v2 = fmaxf(fminf(v2, clamp_lim), -clamp_lim);
        v3 = fmaxf(fminf(v3, clamp_lim), -clamp_lim);
    }
    half2 h01 = __float22half2_rn(make_float2(v0, v1));
    half2 h23 = __float22half2_rn(make_float2(v2, v3));
    *reinterpret_cast<uint2*>(y_out + off) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
}

__device__ __forceinline__ void mma_finish_epilogue_accum_f16(
    float v0, float v1, float v2, float v3,
    int lane,
    float wht_scale,
    float sv0, float sv1, float sv2, float sv3,
    float wt,
    half* y_out,
    size_t off
) {
    mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
    v0 *= sv0 * wt; v1 *= sv1 * wt; v2 *= sv2 * wt; v3 *= sv3 * wt;
    v0 = fmaxf(fminf(v0, 65000.0f), -65000.0f);
    v1 = fmaxf(fminf(v1, 65000.0f), -65000.0f);
    v2 = fmaxf(fminf(v2, 65000.0f), -65000.0f);
    v3 = fmaxf(fminf(v3, 65000.0f), -65000.0f);
    half2* dst = reinterpret_cast<half2*>(y_out + off);
    atomicAdd(dst, __float22half2_rn(make_float2(v0, v1)));
    atomicAdd(dst + 1, __float22half2_rn(make_float2(v2, v3)));
}

__global__ void mma_wht128_post_f32_to_f16_k(
    const float* __restrict__ z_f32,
    const half* __restrict__ svh,
    const half* __restrict__ gate_in,
    const half* __restrict__ next_suh,
    half* __restrict__ y,
    int N,
    float scale,
    float swiglu_limit,
    int add_to_y,
    int num_slices,
    int slice_stride
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 4 + warp;
    if (blk * 128 >= N) return;
    int row = blockIdx.y;
    int col = blk * 128 + lane * 4;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (num_slices > 1) {
        for (int sk = 0; sk < num_slices; ++sk) {
            float4 zv = *reinterpret_cast<const float4*>(z_f32 + ((size_t)sk * slice_stride + row) * N + col);
            v0 += zv.x; v1 += zv.y; v2 += zv.z; v3 += zv.w;
        }
    } else {
        float4 zv = *reinterpret_cast<const float4*>(z_f32 + (size_t)row * N + col);
        v0 = zv.x; v1 = zv.y; v2 = zv.z; v3 = zv.w;
    }
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(svh + col));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        sv0 = s01.x; sv1 = s01.y; sv2 = s23.x; sv3 = s23.y;
    }
    mma_finish_epilogue_f16(v0, v1, v2, v3, lane, scale, sv0, sv1, sv2, sv3, gate_in, gate_in ? next_suh : nullptr, y, (size_t)row * N + col, col, swiglu_limit, add_to_y, 65000.0f);
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_mma_m16_mul1_k(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    const half* __restrict__ gate_in,
    const half* __restrict__ next_suh,
    half* __restrict__ y_out,
    float* __restrict__ z_f32,
    int M,
    int K,
    int N,
    int split_k,
    float wht_scale,
    float swiglu_limit,
    int add_to_y,
    int slice_stride
) {
    constexpr int ROW_U4 = 8 * HALVES;
    constexpr int CHUNK_KT = (HALVES <= 10) ? 4 : 2;
    constexpr int TOTAL_U4 = CHUNK_KT * ROW_U4;
    constexpr int XK = CHUNK_KT * 16;
    constexpr int XU4_ROW = XK >> 3;
    constexpr int TOTAL_XU4 = 16 * XU4_ROW;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_blk = blockIdx.x;
    int m_block = blockIdx.y;
    if (gridDim.x > 4 && gridDim.y >= 2) {
        int full_strips = gridDim.x >> 2;
        int full_ctas = full_strips * 4 * gridDim.y;
        int lin = blockIdx.y * gridDim.x + blockIdx.x;
        if (lin < full_ctas) {
            int strip = lin / (4 * gridDim.y);
            int rem = lin - strip * (4 * gridDim.y);
            m_block = rem >> 2;
            n_blk = (strip << 2) + (rem & 3);
        } else {
            int rem = lin - full_ctas;
            int w_n = gridDim.x - (full_strips << 2);
            m_block = rem / w_n;
            n_blk = (full_strips << 2) + (rem - m_block * w_n);
        }
    }
    int n_tile = n_blk * 8 + warp;
    int sk = blockIdx.z;
    int m_base = m_block * 16;
    int K_tiles = K >> 4;
    int N_tiles = N >> 4;
    if (m_base >= M) return;

    int n_ch_tot = K_tiles / CHUNK_KT;
    int ch_start = (n_ch_tot * sk) / split_k;
    int ch_end = (n_ch_tot * (sk + 1)) / split_k;

    __shared__ alignas(16) union {
        struct {
            uint4 s_p[2][CHUNK_KT][ROW_U4];
            half s_x[2][16][XK + 8];
        } k;
        float s_z[16][128];
    } smem;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int m0 = m_base + group_id;
    int m1 = m_base + group_id + 8;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;

    const uint4* w_blk_base = reinterpret_cast<const uint4*>(trellis) + (size_t)n_blk * K_tiles * ROW_U4;

    auto load_chunk = [&](int kt0, int buf) {
        const uint4* wp = w_blk_base + (size_t)kt0 * ROW_U4;
        uint4* sp = &smem.k.s_p[buf][0][0];
        #pragma unroll
        for (int idx = t; idx < TOTAL_U4; idx += 256) {
            mma_cp_async_16(sp + idx, wp + idx);
        }
        if (t < TOTAL_XU4) {
            int xr = t / XU4_ROW;
            int xc = (t - xr * XU4_ROW) * 8;
            int mr = m_base + xr;
            if (mr < M) {
                mma_cp_async_16(&smem.k.s_x[buf][xr][xc], x_rot + (size_t)mr * K + kt0 * 16 + xc);
            } else {
                *reinterpret_cast<uint4*>(&smem.k.s_x[buf][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mma_cp_async_commit();
    };

    if (n_blk * 8 + 8 <= N_tiles && ch_start < ch_end) {
        load_chunk(ch_start * CHUNK_KT, 0);
        mma_cp_async_wait0();
        __syncthreads();
        for (int ch = ch_start; ch < ch_end; ++ch) {
            int cur = (ch - ch_start) & 1;
            int nxt = cur ^ 1;
            if (ch + 1 < ch_end) {
                load_chunk((ch + 1) * CHUNK_KT, nxt);
            }
            #pragma unroll
            for (int sub = 0; sub < CHUNK_KT; ++sub) {
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(&smem.k.s_p[cur][sub][warp * HALVES]);
                uint32_t b00, b01, b10, b11;
                mma_dq8_mul1<HALVES, CB>(wp, lane * 8, b00, b01, b10, b11);
                const half* r0 = &smem.k.s_x[cur][group_id][sub * 16];
                const half* r1 = &smem.k.s_x[cur][group_id + 8][sub * 16];
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(r0 + k_off0);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(r0 + k_off1);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(r1 + k_off0);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(r1 + k_off1);
                mma_m16n8k16_f32(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
            }
            if (ch + 1 < ch_end) {
                mma_cp_async_wait0();
                __syncthreads();
            }
        }
    }

    if (split_k == 1 && y_out != nullptr) {
        __syncthreads();
        int w_col = warp * 16 + tid_in_grp * 2;
        smem.s_z[group_id][w_col + 0] = c00; smem.s_z[group_id][w_col + 1] = c01;
        smem.s_z[group_id][w_col + 8] = c10; smem.s_z[group_id][w_col + 9] = c11;
        smem.s_z[group_id + 8][w_col + 0] = c02; smem.s_z[group_id + 8][w_col + 1] = c03;
        smem.s_z[group_id + 8][w_col + 8] = c12; smem.s_z[group_id + 8][w_col + 9] = c13;
        __syncthreads();
        int col = n_blk * 128 + lane * 4;
        float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
        if (svh) {
            uint2 sq = __ldg(reinterpret_cast<const uint2*>(svh + col));
            float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
            float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
            sv0 = s01.x; sv1 = s01.y; sv2 = s23.x; sv3 = s23.y;
        }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int lr = warp + sub * 8;
            int mr = m_base + lr;
            if (mr < M) {
                float4 zv = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
                mma_finish_epilogue_f16(zv.x, zv.y, zv.z, zv.w, lane, wht_scale, sv0, sv1, sv2, sv3, gate_in, gate_in ? next_suh : nullptr, y_out, (size_t)mr * N + col, col, swiglu_limit, add_to_y, 65000.0f);
            }
        }
        return;
    }

    if (n_tile >= N_tiles) return;
    int col_base = n_tile * 16 + tid_in_grp * 2;
    if (m0 < M) mma_store_z_row(z_f32, m0, N, col_base, sk, split_k, slice_stride, c00, c01, c10, c11);
    if (m1 < M) mma_store_z_row(z_f32, m1, N, col_base, sk, split_k, slice_stride, c02, c03, c12, c13);
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_mma_m64_mul1_k(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    const half* __restrict__ gate_in,
    const half* __restrict__ next_suh,
    half* __restrict__ y_out,
    float* __restrict__ z_f32,
    int M,
    int K,
    int N,
    int split_k,
    float wht_scale,
    float swiglu_limit,
    int add_to_y,
    int slice_stride
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_blk = blockIdx.x;
    int m_block = blockIdx.y;
    if (gridDim.x > 4 && gridDim.y >= 2) {
        int full_strips = gridDim.x >> 2;
        int full_ctas = full_strips * 4 * gridDim.y;
        int lin = blockIdx.y * gridDim.x + blockIdx.x;
        if (lin < full_ctas) {
            int strip = lin / (4 * gridDim.y);
            int rem = lin - strip * (4 * gridDim.y);
            m_block = rem >> 2;
            n_blk = (strip << 2) + (rem & 3);
        } else {
            int rem = lin - full_ctas;
            int w_n = gridDim.x - (full_strips << 2);
            m_block = rem / w_n;
            n_blk = (full_strips << 2) + (rem - m_block * w_n);
        }
    }
    int n_tile = n_blk * 8 + warp;
    int sk = blockIdx.z;
    int m_base = m_block * 64;
    int K_tiles = K >> 4;
    int N_tiles = N >> 4;
    if (m_base >= M) return;

    int kt_start = (K_tiles * sk) / split_k;
    int kt_end = (K_tiles * (sk + 1)) / split_k;

    __shared__ alignas(16) union {
        struct {
            uint32_t s_packed[2][8][PACKED_U32];
            half s_x[2][64][24];
        } k;
        float s_z[16][128];
    } smem;

    float c0[4][4];
    float c1[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            c0[r][j] = 0.0f;
            c1[r][j] = 0.0f;
        }
    }

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;
    int ld_row = t >> 2;
    int ld_col = (t & 3) * 4;
    int ld_m = m_base + ld_row;

    constexpr int PACKED_U4 = HALVES;
    if (kt_start < kt_end) {
        int kb0 = kt_start * 16;
        if (ld_m < M) {
            *reinterpret_cast<uint2*>(&smem.k.s_x[0][ld_row][ld_col]) = *reinterpret_cast<const uint2*>(x_rot + (size_t)ld_m * K + kb0 + ld_col);
        } else {
            *reinterpret_cast<uint2*>(&smem.k.s_x[0][ld_row][ld_col]) = make_uint2(0u, 0u);
        }
        if (n_tile < N_tiles && lane < PACKED_U4) {
            const uint4* g0 = reinterpret_cast<const uint4*>(trellis + (((size_t)n_blk * K_tiles + kt_start) * 8 + warp) * PACKED_U16);
            reinterpret_cast<uint4*>(smem.k.s_packed[0][warp])[lane] = mma_ld_trel_u4(g0 + lane);
        }
        __syncthreads();
        for (int kt = kt_start; kt < kt_end; ++kt) {
            int cur = (kt - kt_start) & 1;
            int nxt = cur ^ 1;
            uint2 next_x = make_uint2(0u, 0u);
            uint4 next_g;
            if (kt + 1 < kt_end) {
                int kbn = (kt + 1) * 16;
                if (ld_m < M) next_x = *reinterpret_cast<const uint2*>(x_rot + (size_t)ld_m * K + kbn + ld_col);
                if (n_tile < N_tiles && lane < PACKED_U4) {
                    const uint4* gn = reinterpret_cast<const uint4*>(trellis + (((size_t)n_blk * K_tiles + (kt + 1)) * 8 + warp) * PACKED_U16);
                    next_g = mma_ld_trel_u4(gn + lane);
                }
            }
            if (n_tile < N_tiles) {
                uint32_t b00, b01, b10, b11;
                mma_dq8_mul1<HALVES, CB>(smem.k.s_packed[cur][warp], lane * 8, b00, b01, b10, b11);

                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (m_base + r * 16 >= M) break;
                    int r0 = r * 16 + group_id;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][k_off0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][k_off1]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][k_off0]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][k_off1]);
                    mma_m16n8k16_f32(c0[r][0], c0[r][1], c0[r][2], c0[r][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32(c1[r][0], c1[r][1], c1[r][2], c1[r][3], a0, a1, a2, a3, b10, b11);
                }
            }
            if (kt + 1 < kt_end) {
                *reinterpret_cast<uint2*>(&smem.k.s_x[nxt][ld_row][ld_col]) = next_x;
                if (n_tile < N_tiles && lane < PACKED_U4) {
                    reinterpret_cast<uint4*>(smem.k.s_packed[nxt][warp])[lane] = next_g;
                }
            }
            __syncthreads();
        }
    }

    if (split_k == 1 && y_out != nullptr) {
        int col = n_blk * 128 + lane * 4;
        float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
        if (svh) {
            uint2 sq = __ldg(reinterpret_cast<const uint2*>(svh + col));
            float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
            float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
            sv0 = s01.x; sv1 = s01.y; sv2 = s23.x; sv3 = s23.y;
        }
        int w_col = warp * 16 + tid_in_grp * 2;
        for (int r = 0; r < 4; ++r) {
            if (m_base + r * 16 >= M) break;
            smem.s_z[group_id][w_col + 0] = c0[r][0]; smem.s_z[group_id][w_col + 1] = c0[r][1];
            smem.s_z[group_id][w_col + 8] = c1[r][0]; smem.s_z[group_id][w_col + 9] = c1[r][1];
            smem.s_z[group_id + 8][w_col + 0] = c0[r][2]; smem.s_z[group_id + 8][w_col + 1] = c0[r][3];
            smem.s_z[group_id + 8][w_col + 8] = c1[r][2]; smem.s_z[group_id + 8][w_col + 9] = c1[r][3];
            __syncthreads();
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int lr = warp + sub * 8;
                int mr = m_base + r * 16 + lr;
                if (mr < M) {
                    float4 zv = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
                    mma_finish_epilogue_f16(zv.x, zv.y, zv.z, zv.w, lane, wht_scale, sv0, sv1, sv2, sv3, gate_in, gate_in ? next_suh : nullptr, y_out, (size_t)mr * N + col, col, swiglu_limit, add_to_y, 65000.0f);
                }
            }
            __syncthreads();
        }
        return;
    }

    if (n_tile >= N_tiles) return;
    int col_base = n_tile * 16 + tid_in_grp * 2;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int m0 = m_base + r * 16 + group_id;
        int m1 = m0 + 8;
        if (m0 < M) mma_store_z_row(z_f32, m0, N, col_base, sk, split_k, slice_stride, c0[r][0], c0[r][1], c1[r][0], c1[r][1]);
        if (m1 < M) mma_store_z_row(z_f32, m1, N, col_base, sk, split_k, slice_stride, c0[r][2], c0[r][3], c1[r][2], c1[r][3]);
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_moe_mma_m16_mul1_k(
    const half* __restrict__ x_in,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const half* const* __restrict__ suh_ptrs,
    const half* const* __restrict__ svh_ptrs,
    const half* const* __restrict__ next_suh_ptrs,
    const half* __restrict__ gate_in,
    half* __restrict__ y_out,
    const int* __restrict__ expert_ids,
    float* __restrict__ z_f32,
    int top_k,
    int K,
    int N,
    int split_k,
    float wht_scale,
    float swiglu_limit,
    int x_per_expert,
    int expert_start,
    int n_local_experts,
    int slice_stride
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_tile = blockIdx.x * 8 + warp;
    int pair_idx = blockIdx.y;
    int sk = blockIdx.z;
    int eid = expert_ids[pair_idx];
    int local_eid = eid - expert_start;
    if (local_eid < 0 || local_eid >= n_local_experts) {
        if (split_k == 1 && y_out != nullptr && warp == 0) {
            int col = blockIdx.x * 128 + lane * 4;
            if (col < N) *reinterpret_cast<uint2*>(y_out + (size_t)pair_idx * N + col) = make_uint2(0u, 0u);
        }
        return;
    }
    const uint16_t* trellis = trellis_ptrs[local_eid];
    const half* suh = suh_ptrs ? suh_ptrs[local_eid] : nullptr;
    int mr = pair_idx / top_k;
    const half* x_src = x_per_expert ? (x_in + (size_t)pair_idx * K) : (x_in + (size_t)mr * K);

    int K_blocks128 = K >> 7;
    int kb_start = (K_blocks128 * sk) / split_k;
    int kb_end = (K_blocks128 * (sk + 1)) / split_k;
    int N_tiles = N >> 4;

    __shared__ alignas(16) union {
        struct {
            uint32_t s_packed[2][8][PACKED_U32];
            half s_x128[128];
        } k;
        float s_z[128];
    } smem;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;

    for (int kb_idx = kb_start; kb_idx < kb_end; ++kb_idx) {
        int kb = kb_idx * 128;
        if (warp == 0) {
            int base = kb + lane * 4;
            uint2 xq = *reinterpret_cast<const uint2*>(x_src + base);
            if (!suh) {
                *reinterpret_cast<uint2*>(&smem.k.s_x128[lane * 4]) = xq;
            } else {
                float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
                float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
                uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + base));
                float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
                float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
                float v0 = x01.x * s01.x, v1 = x01.y * s01.y, v2 = x23.x * s23.x, v3 = x23.y * s23.y;
                mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
                half2 h01 = __float22half2_rn(make_float2(v0, v1));
                half2 h23 = __float22half2_rn(make_float2(v2, v3));
                *reinterpret_cast<uint2*>(&smem.k.s_x128[lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
        }
        __syncthreads();

        if (n_tile < N_tiles) {
            int K_tiles = K >> 4;
            int kt0 = kb >> 4;
            constexpr int PACKED_U4 = HALVES;
            uint4* s_u4_0 = reinterpret_cast<uint4*>(smem.k.s_packed[0][warp]);
            uint4* s_u4_1 = reinterpret_cast<uint4*>(smem.k.s_packed[1][warp]);
            const uint4* g0 = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt0) * 8 + warp) * PACKED_U16);
            if (lane < PACKED_U4) {
                s_u4_0[lane] = mma_ld_trel_u4(g0 + lane);
            }
            __syncwarp();
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                int cur_buf = sub & 1;
                int nxt_buf = cur_buf ^ 1;
                uint4 next_g;
                bool has_nxt = (sub + 1 < 8 && lane < PACKED_U4);
                if (has_nxt) {
                    const uint4* gn = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + (kt0 + sub + 1)) * 8 + warp) * PACKED_U16);
                    next_g = mma_ld_trel_u4(gn + lane);
                }

                uint32_t b00, b01, b10, b11;
                mma_dq8_mul1<HALVES, CB>(smem.k.s_packed[cur_buf][warp], lane * 8, b00, b01, b10, b11);

                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if (group_id == 0) {
                    const half* r0 = &smem.k.s_x128[sub * 16];
                    a0 = *reinterpret_cast<const uint32_t*>(r0 + k_off0);
                    a2 = *reinterpret_cast<const uint32_t*>(r0 + k_off1);
                }
                mma_m16n8k16_f32(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
                if (has_nxt) {
                    (nxt_buf ? s_u4_1 : s_u4_0)[lane] = next_g;
                }
                if (sub + 1 < 8) {
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }

    if (split_k == 1 && y_out != nullptr) {
        if (group_id == 0) {
            int w_col = warp * 16 + tid_in_grp * 2;
            smem.s_z[w_col + 0] = c00; smem.s_z[w_col + 1] = c01;
            smem.s_z[w_col + 8] = c10; smem.s_z[w_col + 9] = c11;
        }
        __syncthreads();
        if (warp == 0) {
            int col = blockIdx.x * 128 + lane * 4;
            float4 zv = *reinterpret_cast<const float4*>(&smem.s_z[lane * 4]);
            float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
            const half* svh = svh_ptrs ? svh_ptrs[local_eid] : nullptr;
            if (svh) {
                uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
                float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                sv0 = s0.x; sv1 = s0.y; sv2 = s1.x; sv3 = s1.y;
            }
            const half* nsuh = next_suh_ptrs ? next_suh_ptrs[local_eid] : nullptr;
            mma_finish_epilogue_f16(zv.x, zv.y, zv.z, zv.w, lane, wht_scale, sv0, sv1, sv2, sv3, gate_in, nsuh, y_out, (size_t)pair_idx * N + col, col, swiglu_limit, 0, 0.0f);
        }
        return;
    }

    if (n_tile >= N_tiles) return;
    int col_base = n_tile * 16 + tid_in_grp * 2;
    if (group_id == 0) mma_store_z_row(z_f32, pair_idx, N, col_base, sk, split_k, slice_stride, c00, c01, c10, c11);
}

__global__ void moe_wht128_post_f32_to_f16_k(
    const float* __restrict__ z_f32,
    const half* const* __restrict__ svh_ptrs,
    const half* const* __restrict__ next_suh_ptrs,
    const int* __restrict__ expert_ids,
    const half* __restrict__ gate_in,
    half* __restrict__ y_out,
    int N,
    float scale,
    float swiglu_limit,
    int expert_start,
    int n_local_experts,
    int num_slices,
    int slice_stride
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 4 + warp;
    if (blk * 128 >= N) return;
    int pair_idx = blockIdx.y;
    int col = blk * 128 + lane * 4;
    size_t off = (size_t)pair_idx * N + col;
    int eid = expert_ids[pair_idx];
    int local_eid = eid - expert_start;
    if (local_eid < 0 || local_eid >= n_local_experts) {
        *reinterpret_cast<uint2*>(y_out + off) = make_uint2(0u, 0u);
        return;
    }
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (num_slices > 1) {
        for (int sk = 0; sk < num_slices; ++sk) {
            float4 zv = *reinterpret_cast<const float4*>(z_f32 + ((size_t)sk * slice_stride + pair_idx) * N + col);
            v0 += zv.x; v1 += zv.y; v2 += zv.z; v3 += zv.w;
        }
    } else {
        float4 zv = *reinterpret_cast<const float4*>(z_f32 + off);
        v0 = zv.x; v1 = zv.y; v2 = zv.z; v3 = zv.w;
    }
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    const half* svh = svh_ptrs ? svh_ptrs[local_eid] : nullptr;
    if (svh) {
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
        float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        sv0 = s0.x; sv1 = s0.y; sv2 = s1.x; sv3 = s1.y;
    }
    const half* nsuh = next_suh_ptrs ? next_suh_ptrs[local_eid] : nullptr;
    mma_finish_epilogue_f16(v0, v1, v2, v3, lane, scale, sv0, sv1, sv2, sv3, gate_in, nsuh, y_out, off, col, swiglu_limit, 0, 0.0f);
}

__global__ void moe_build_groups_k(
    const int* __restrict__ expert_ids,
    int pairs,
    int expert_start,
    int n_local_experts,
    int group_cap,
    int* __restrict__ sorted_pairs,
    int* __restrict__ grp_eids,
    int* __restrict__ grp_offs,
    int* __restrict__ grp_lens,
    int* __restrict__ num_groups
) {
    __shared__ int s_counts[512];
    __shared__ int s_heads[512];
    int t = threadIdx.x;
    for (int e = t; e < n_local_experts; e += blockDim.x) {
        s_counts[e] = 0;
    }
    __syncthreads();
    for (int p = t; p < pairs; p += blockDim.x) {
        int le = expert_ids[p] - expert_start;
        if (le >= 0 && le < n_local_experts) {
            atomicAdd(&s_counts[le], 1);
        }
    }
    __syncthreads();
    if (t == 0) {
        int cur = 0;
        int ng = 0;
        for (int e = 0; e < n_local_experts; ++e) {
            int c = s_counts[e];
            s_heads[e] = cur;
            if (c > 0) {
                int rem = c;
                int off = cur;
                while (rem > 0) {
                    int take = (rem > group_cap) ? group_cap : rem;
                    grp_eids[ng] = e;
                    grp_offs[ng] = off;
                    grp_lens[ng] = take;
                    ng += 1;
                    off += take;
                    rem -= take;
                }
                cur += c;
            }
        }
        num_groups[0] = ng;
        num_groups[1] = cur;
    }
    __syncthreads();
    for (int p = t; p < pairs; p += blockDim.x) {
        int le = expert_ids[p] - expert_start;
        if (le >= 0 && le < n_local_experts) {
            int pos = atomicAdd(&s_heads[le], 1);
            sorted_pairs[pos] = p;
        }
    }
}

__global__ void moe_wht128_pre_mul_sorted_f16_k(
    const half* __restrict__ x_in,
    const half* const* __restrict__ suh_ptrs,
    const int* __restrict__ expert_ids,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ num_groups,
    half* __restrict__ x_rot_out,
    int top_k,
    int K,
    float wht_scale,
    int x_per_expert,
    int expert_start
) {
    int pos = blockIdx.y;
    if (pos >= num_groups[1]) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kb = (blockIdx.x * 4 + warp) * 128;
    if (kb >= K) return;
    int pid = sorted_pairs[pos];
    int local_eid = expert_ids[pid] - expert_start;
    int mr = pid / top_k;
    const half* x_src = x_per_expert ? (x_in + (size_t)pid * K) : (x_in + (size_t)mr * K);
    const half* suh = suh_ptrs ? suh_ptrs[local_eid] : nullptr;
    int base = kb + lane * 4;
    uint2 xq = *reinterpret_cast<const uint2*>(x_src + base);
    float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
    float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
    float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
    if (suh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + base));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
    }
    mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
    half2 h01 = __float22half2_rn(make_float2(v0, v1));
    half2 h23 = __float22half2_rn(make_float2(v2, v3));
    uint2 oq;
    oq.x = *reinterpret_cast<const uint32_t*>(&h01);
    oq.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(x_rot_out + (size_t)pos * K + base) = oq;
}

__global__ __launch_bounds__(256)
void moe_wht128_pre_mul_sorted_fp8_k(
    const half* __restrict__ x_in,
    const half* const* __restrict__ suh_ptrs,
    const int* __restrict__ expert_ids,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ num_groups,
    uint8_t* __restrict__ x_fp8_out,
    float* __restrict__ x_scale_out,
    int top_k,
    int K,
    float wht_scale,
    int x_already_sorted,
    int expert_start
) {
    int pos = blockIdx.x;
    if (pos >= num_groups[1]) return;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    __shared__ float s_wmax[8];
    if (x_already_sorted) {
        const half* x_src = x_in + (size_t)pos * K;
        const uint4* src8 = reinterpret_cast<const uint4*>(x_src);
        int n_u4 = K >> 3;
        half2 hmx = __float2half2_rn(0.0f);
        for (int i = t; i < n_u4; i += 256) {
            uint4 v = src8[i];
            hmx = __hmax2(hmx, __habs2(*reinterpret_cast<const half2*>(&v.x)));
            hmx = __hmax2(hmx, __habs2(*reinterpret_cast<const half2*>(&v.y)));
            hmx = __hmax2(hmx, __habs2(*reinterpret_cast<const half2*>(&v.z)));
            hmx = __hmax2(hmx, __habs2(*reinterpret_cast<const half2*>(&v.w)));
        }
        float2 mf = __half22float2(hmx);
        float mx = fmaxf(mf.x, mf.y);
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
        if (lane == 0) s_wmax[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_wmax[lane] : 0.0f;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
            if (lane == 0) {
                s_wmax[0] = v;
                x_scale_out[pos] = (v > 1e-12f) ? (v * (1.0f / 448.0f)) : 0.0f;
            }
        }
        __syncthreads();
        float inv_s = (s_wmax[0] > 1e-12f) ? (448.0f / s_wmax[0]) : 0.0f;
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(x_fp8_out + (size_t)pos * K);
        int n_u32 = K >> 2;
        for (int idx = t; idx < n_u32; idx += 256) {
            int chunk = idx >> 2;
            int tid = idx & 3;
            int k0 = chunk * 16 + tid * 2;
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(x_src + k0));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(x_src + k0 + 8));
            half2 q0 = __float22half2_rn(make_float2(f0.x * inv_s, f0.y * inv_s));
            half2 q1 = __float22half2_rn(make_float2(f1.x * inv_s, f1.y * inv_s));
            uint16_t lo = mma_h2_to_e4m3x2(q0);
            uint16_t hi = mma_h2_to_e4m3x2(q1);
            dst32[idx] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        return;
    }
    int pid = sorted_pairs[pos];
    int local_eid = expert_ids[pid] - expert_start;
    const half* x_src = x_in + (size_t)(pid / top_k) * K;
    const half* suh = suh_ptrs ? suh_ptrs[local_eid] : nullptr;

    extern __shared__ half s_row[];
    float mx = 0.0f;
    int n_kb = K >> 7;
    for (int kb_i = warp; kb_i < n_kb; kb_i += 8) {
        int base = kb_i * 128 + lane * 4;
        uint2 xq = *reinterpret_cast<const uint2*>(x_src + base);
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
        if (suh) {
            uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + base));
            float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
            float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
            v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
        }
        mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        half2 h01 = __float22half2_rn(make_float2(v0, v1));
        half2 h23 = __float22half2_rn(make_float2(v2, v3));
        *reinterpret_cast<uint2*>(&s_row[base]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    if (lane == 0) s_wmax[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
        if (lane == 0) {
            s_wmax[0] = v;
            x_scale_out[pos] = (v > 1e-12f) ? (v * (1.0f / 448.0f)) : 0.0f;
        }
    }
    __syncthreads();
    float inv_s = (s_wmax[0] > 1e-12f) ? (448.0f / s_wmax[0]) : 0.0f;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(x_fp8_out + (size_t)pos * K);
    int n_u32 = K >> 2;
    for (int idx = t; idx < n_u32; idx += 256) {
        int chunk = idx >> 2;
        int tid = idx & 3;
        int k0 = chunk * 16 + tid * 2;
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&s_row[k0]));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&s_row[k0 + 8]));
        half2 q0 = __float22half2_rn(make_float2(f0.x * inv_s, f0.y * inv_s));
        half2 q1 = __float22half2_rn(make_float2(f1.x * inv_s, f1.y * inv_s));
        uint16_t lo = mma_h2_to_e4m3x2(q0);
        uint16_t hi = mma_h2_to_e4m3x2(q1);
        dst32[idx] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_moe_mma_grouped_m64_fp8_k(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const half* const* __restrict__ svh_ptrs,
    const half* const* __restrict__ next_suh_ptrs,
    const half* __restrict__ gate_in,
    half* __restrict__ y_out,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ grp_eids,
    const int* __restrict__ grp_offs,
    const int* __restrict__ grp_lens,
    const int* __restrict__ num_groups,
    int K,
    int N,
    float wht_scale,
    float swiglu_limit,
    int y_is_sorted,
    const float* __restrict__ topk_weights,
    int top_k
) {
    constexpr int ROW_U4 = 8 * HALVES;
    constexpr int CHUNK_KT = 4;
    constexpr int STAGES = 2;
    constexpr int TOTAL_U4 = CHUNK_KT * ROW_U4;
    constexpr int XK_BYTES = CHUNK_KT * 16;
    constexpr int X_STRIDE = XK_BYTES + 16;
    constexpr int XU4_ROW = XK_BYTES >> 4;
    constexpr int TOTAL_XU4 = 64 * XU4_ROW;
    int g = blockIdx.y;
    if (g >= num_groups[0]) return;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_blk = blockIdx.x;
    int N_tiles = N >> 4;
    int K_tiles = K >> 4;

    int local_eid = grp_eids[g];
    int g_off = grp_offs[g];
    int g_len = grp_lens[g];
    const uint16_t* trellis = trellis_ptrs[local_eid];

    __shared__ alignas(16) union {
        struct {
            uint4 s_p[STAGES][CHUNK_KT][ROW_U4];
            uint8_t s_x[STAGES][64][X_STRIDE];
        } k;
        float s_z[16][128];
    } smem;
    __shared__ int s_pair_ids[64];
    __shared__ float s_scales[64];
    if (t < g_len) {
        s_pair_ids[t] = sorted_pairs[g_off + t];
        s_scales[t] = x_scale[g_off + t] * (1.0f / 64.0f);
    }
    if (t < TOTAL_XU4) {
        int xr = t / XU4_ROW;
        int xc = (t - xr * XU4_ROW) * 16;
        if (xr >= g_len) {
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) {
                *reinterpret_cast<uint4*>(&smem.k.s_x[st][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    float c0[4][4];
    float c1[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            c0[r][j] = 0.0f;
            c1[r][j] = 0.0f;
        }
    }

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int x_off = tid_in_grp * 4;
    int xr_ld = (t < TOTAL_XU4) ? (t / XU4_ROW) : 64;
    int xc_ld = (t < TOTAL_XU4) ? ((t - xr_ld * XU4_ROW) * 16) : 0;
    const uint8_t* x_row_ld = (xr_ld < g_len) ? (x_fp8 + (size_t)(g_off + xr_ld) * K + xc_ld) : nullptr;
    const uint4* w_blk_base = reinterpret_cast<const uint4*>(trellis) + (size_t)n_blk * K_tiles * ROW_U4;

    auto load_chunk = [&](int kt0, int buf) {
        const uint4* wp = w_blk_base + (size_t)kt0 * ROW_U4;
        uint4* sp = &smem.k.s_p[buf][0][0];
        #pragma unroll
        for (int idx = t; idx < TOTAL_U4; idx += 256) {
            mma_cp_async_16(sp + idx, wp + idx);
        }
        if (x_row_ld != nullptr) {
            mma_cp_async_16(&smem.k.s_x[buf][xr_ld][xc_ld], x_row_ld + kt0 * 16);
        }
        mma_cp_async_commit();
    };

    int n_chunks = K_tiles / CHUNK_KT;
    if (n_blk * 8 + 8 <= N_tiles && n_chunks > 0) {
        load_chunk(0, 0);
        for (int ch = 0; ch < n_chunks; ++ch) {
            mma_cp_async_wait0();
            __syncthreads();
            int cur = ch & 1;
            if (ch + 1 < n_chunks) {
                load_chunk((ch + 1) * CHUNK_KT, cur ^ 1);
            }
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(&smem.k.s_p[cur][sub * 2 + 0][warp * HALVES]);
                const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(&smem.k.s_p[cur][sub * 2 + 1][warp * HALVES]);
                uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                if constexpr (HALVES <= 10) {
                    mma_dq4_e4m3_sc64<HALVES, CB>(wp0, lane * 8, b0_lo);
                    mma_dq4_e4m3_sc64<HALVES, CB>(wp1, lane * 8, b0_hi);
                    mma_dq4_e4m3_sc64<HALVES, CB>(wp0, lane * 8 + 4, b1_lo);
                    mma_dq4_e4m3_sc64<HALVES, CB>(wp1, lane * 8 + 4, b1_hi);
                } else {
                    uint32_t b00, b01, b10, b11, d00, d01, d10, d11;
                    mma_dq8_mul1<HALVES, CB>(wp0, lane * 8, b00, b01, b10, b11);
                    mma_dq8_mul1<HALVES, CB>(wp1, lane * 8, d00, d01, d10, d11);
                    b0_lo = mma_pack_e4m3x4_sc64(b00, b01);
                    b0_hi = mma_pack_e4m3x4_sc64(d00, d01);
                    b1_lo = mma_pack_e4m3x4_sc64(b10, b11);
                    b1_hi = mma_pack_e4m3x4_sc64(d10, d11);
                }
                int xs = sub * 32 + x_off;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r * 16 >= g_len) break;
                    int r0 = r * 16 + group_id;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][xs]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][xs]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][xs + 16]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][xs + 16]);
                    mma_m16n8k32_e4m3_f32(c0[r][0], c0[r][1], c0[r][2], c0[r][3], a0, a1, a2, a3, b0_lo, b0_hi);
                    mma_m16n8k32_e4m3_f32(c1[r][0], c1[r][1], c1[r][2], c1[r][3], a0, a1, a2, a3, b1_lo, b1_hi);
                }
            }
        }
    }
    __syncthreads();

    int col = blockIdx.x * 128 + lane * 4;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh_ptrs && svh_ptrs[local_eid]) {
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh_ptrs[local_eid] + col));
        float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        sv0 = s0.x; sv1 = s0.y; sv2 = s1.x; sv3 = s1.y;
    }
    const half* nsuh = next_suh_ptrs ? next_suh_ptrs[local_eid] : nullptr;
    int w_col = warp * 16 + tid_in_grp * 2;
    for (int r = 0; r < 4; ++r) {
        if (r * 16 >= g_len) break;
        smem.s_z[group_id][w_col + 0] = c0[r][0]; smem.s_z[group_id][w_col + 1] = c0[r][1];
        smem.s_z[group_id][w_col + 8] = c1[r][0]; smem.s_z[group_id][w_col + 9] = c1[r][1];
        smem.s_z[group_id + 8][w_col + 0] = c0[r][2]; smem.s_z[group_id + 8][w_col + 1] = c0[r][3];
        smem.s_z[group_id + 8][w_col + 8] = c1[r][2]; smem.s_z[group_id + 8][w_col + 9] = c1[r][3];
        __syncthreads();
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int lr = warp + sub * 8;
            int row = r * 16 + lr;
            if (row < g_len) {
                float sc = s_scales[row];
                float4 zv = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
                if (topk_weights) {
                    int pid = s_pair_ids[row];
                    float wt = topk_weights[pid];
                    int tok = pid / top_k;
                    mma_finish_epilogue_accum_f16(zv.x * sc, zv.y * sc, zv.z * sc, zv.w * sc, lane, wht_scale, sv0, sv1, sv2, sv3, wt, y_out, (size_t)tok * N + col);
                } else {
                    int out_idx = y_is_sorted ? (g_off + row) : s_pair_ids[row];
                    mma_finish_epilogue_f16(zv.x * sc, zv.y * sc, zv.z * sc, zv.w * sc, lane, wht_scale, sv0, sv1, sv2, sv3, gate_in, nsuh, y_out, (size_t)out_idx * N + col, col, swiglu_limit, 0, 0.0f);
                }
            }
        }
        __syncthreads();
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_moe_mma_grouped_m96_fp8_k(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const half* const* __restrict__ svh_ptrs,
    const half* const* __restrict__ next_suh_ptrs,
    const half* __restrict__ gate_in,
    half* __restrict__ y_out,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ grp_eids,
    const int* __restrict__ grp_offs,
    const int* __restrict__ grp_lens,
    const int* __restrict__ num_groups,
    int K,
    int N,
    float wht_scale,
    float swiglu_limit,
    int y_is_sorted,
    const float* __restrict__ topk_weights,
    int top_k
) {
    constexpr int ROW_U4 = 8 * HALVES;
    constexpr int CHUNK_KT = 4;
    constexpr int STAGES = 2;
    constexpr int TOTAL_U4 = CHUNK_KT * ROW_U4;
    constexpr int XK_BYTES = CHUNK_KT * 16;
    constexpr int X_STRIDE = XK_BYTES + 16;
    constexpr int XU4_ROW = XK_BYTES >> 4;
    constexpr int TOTAL_XU4 = 96 * XU4_ROW;
    int g = blockIdx.y;
    if (g >= num_groups[0]) return;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_blk = blockIdx.x;
    int N_tiles = N >> 4;
    int K_tiles = K >> 4;

    int local_eid = grp_eids[g];
    int g_off = grp_offs[g];
    int g_len = grp_lens[g];
    const uint16_t* trellis = trellis_ptrs[local_eid];

    __shared__ alignas(16) union {
        struct {
            uint4 s_p[STAGES][CHUNK_KT][ROW_U4];
            uint8_t s_x[STAGES][96][X_STRIDE];
        } k;
        float s_z[16][128];
    } smem;
    __shared__ int s_pair_ids[96];
    __shared__ float s_scales[96];
    if (t < g_len) {
        s_pair_ids[t] = sorted_pairs[g_off + t];
        s_scales[t] = x_scale[g_off + t] * (1.0f / 64.0f);
    }
    for (int idx = t; idx < TOTAL_XU4; idx += 256) {
        int xr = idx / XU4_ROW;
        int xc = (idx - xr * XU4_ROW) * 16;
        if (xr >= g_len) {
            #pragma unroll
            for (int st = 0; st < STAGES; ++st) {
                *reinterpret_cast<uint4*>(&smem.k.s_x[st][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    float c0[6][4];
    float c1[6][4];
    #pragma unroll
    for (int r = 0; r < 6; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            c0[r][j] = 0.0f;
            c1[r][j] = 0.0f;
        }
    }

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int x_off = tid_in_grp * 4;
    int xr0 = t >> 2;
    int xc0 = (t & 3) * 16;
    const uint8_t* x_row0 = (xr0 < g_len) ? (x_fp8 + (size_t)(g_off + xr0) * K + xc0) : nullptr;
    int xr1 = (t + 256) >> 2;
    int xc1 = ((t + 256) & 3) * 16;
    const uint8_t* x_row1 = (xr1 < g_len && t < 128) ? (x_fp8 + (size_t)(g_off + xr1) * K + xc1) : nullptr;
    const uint4* w_blk_base = reinterpret_cast<const uint4*>(trellis) + (size_t)n_blk * K_tiles * ROW_U4;

    auto load_chunk = [&](int kt0, int buf) {
        const uint4* wp = w_blk_base + (size_t)kt0 * ROW_U4;
        uint4* sp = &smem.k.s_p[buf][0][0];
        #pragma unroll
        for (int idx = t; idx < TOTAL_U4; idx += 256) {
            mma_cp_async_16(sp + idx, wp + idx);
        }
        if (x_row0 != nullptr) {
            mma_cp_async_16(&smem.k.s_x[buf][xr0][xc0], x_row0 + kt0 * 16);
        }
        if (x_row1 != nullptr) {
            mma_cp_async_16(&smem.k.s_x[buf][xr1][xc1], x_row1 + kt0 * 16);
        }
        mma_cp_async_commit();
    };

    int n_chunks = K_tiles / CHUNK_KT;
    if (n_blk * 8 + 8 <= N_tiles && n_chunks > 0) {
        load_chunk(0, 0);
        for (int ch = 0; ch < n_chunks; ++ch) {
            mma_cp_async_wait0();
            __syncthreads();
            int cur = ch & 1;
            if (ch + 1 < n_chunks) {
                load_chunk((ch + 1) * CHUNK_KT, cur ^ 1);
            }
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(&smem.k.s_p[cur][sub * 2 + 0][warp * HALVES]);
                const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(&smem.k.s_p[cur][sub * 2 + 1][warp * HALVES]);
                uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                if constexpr (HALVES <= 10) {
                    mma_dq4_e4m3_sc64<HALVES, CB>(wp0, lane * 8, b0_lo);
                    mma_dq4_e4m3_sc64<HALVES, CB>(wp1, lane * 8, b0_hi);
                    mma_dq4_e4m3_sc64<HALVES, CB>(wp0, lane * 8 + 4, b1_lo);
                    mma_dq4_e4m3_sc64<HALVES, CB>(wp1, lane * 8 + 4, b1_hi);
                } else {
                    uint32_t b00, b01, b10, b11, d00, d01, d10, d11;
                    mma_dq8_mul1<HALVES, CB>(wp0, lane * 8, b00, b01, b10, b11);
                    mma_dq8_mul1<HALVES, CB>(wp1, lane * 8, d00, d01, d10, d11);
                    b0_lo = mma_pack_e4m3x4_sc64(b00, b01);
                    b0_hi = mma_pack_e4m3x4_sc64(d00, d01);
                    b1_lo = mma_pack_e4m3x4_sc64(b10, b11);
                    b1_hi = mma_pack_e4m3x4_sc64(d10, d11);
                }
                int xs = sub * 32 + x_off;
                #pragma unroll
                for (int r = 0; r < 6; ++r) {
                    if (r * 16 >= g_len) break;
                    int r0 = r * 16 + group_id;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][xs]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][xs]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][xs + 16]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][xs + 16]);
                    mma_m16n8k32_e4m3_f32(c0[r][0], c0[r][1], c0[r][2], c0[r][3], a0, a1, a2, a3, b0_lo, b0_hi);
                    mma_m16n8k32_e4m3_f32(c1[r][0], c1[r][1], c1[r][2], c1[r][3], a0, a1, a2, a3, b1_lo, b1_hi);
                }
            }
        }
    }
    __syncthreads();

    int col = blockIdx.x * 128 + lane * 4;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh_ptrs && svh_ptrs[local_eid]) {
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh_ptrs[local_eid] + col));
        float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        sv0 = s0.x; sv1 = s0.y; sv2 = s1.x; sv3 = s1.y;
    }
    const half* nsuh = next_suh_ptrs ? next_suh_ptrs[local_eid] : nullptr;
    int w_col = warp * 16 + tid_in_grp * 2;
    for (int r = 0; r < 6; ++r) {
        if (r * 16 >= g_len) break;
        smem.s_z[group_id][w_col + 0] = c0[r][0]; smem.s_z[group_id][w_col + 1] = c0[r][1];
        smem.s_z[group_id][w_col + 8] = c1[r][0]; smem.s_z[group_id][w_col + 9] = c1[r][1];
        smem.s_z[group_id + 8][w_col + 0] = c0[r][2]; smem.s_z[group_id + 8][w_col + 1] = c0[r][3];
        smem.s_z[group_id + 8][w_col + 8] = c1[r][2]; smem.s_z[group_id + 8][w_col + 9] = c1[r][3];
        __syncthreads();
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int lr = warp + sub * 8;
            int row = r * 16 + lr;
            if (row < g_len) {
                float sc = s_scales[row];
                float4 zv = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
                if (topk_weights) {
                    int pid = s_pair_ids[row];
                    float wt = topk_weights[pid];
                    int tok = pid / top_k;
                    mma_finish_epilogue_accum_f16(zv.x * sc, zv.y * sc, zv.z * sc, zv.w * sc, lane, wht_scale, sv0, sv1, sv2, sv3, wt, y_out, (size_t)tok * N + col);
                } else {
                    int out_idx = y_is_sorted ? (g_off + row) : s_pair_ids[row];
                    mma_finish_epilogue_f16(zv.x * sc, zv.y * sc, zv.z * sc, zv.w * sc, lane, wht_scale, sv0, sv1, sv2, sv3, gate_in, nsuh, y_out, (size_t)out_idx * N + col, col, swiglu_limit, 0, 0.0f);
                }
            }
        }
        __syncthreads();
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_moe_mma_grouped_m64_prerot_k(
    const half* __restrict__ x_rot,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const half* const* __restrict__ svh_ptrs,
    const half* const* __restrict__ next_suh_ptrs,
    const half* __restrict__ gate_in,
    half* __restrict__ y_out,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ grp_eids,
    const int* __restrict__ grp_offs,
    const int* __restrict__ grp_lens,
    const int* __restrict__ num_groups,
    float* __restrict__ z_f32,
    int K,
    int N,
    int split_k,
    float wht_scale,
    float swiglu_limit,
    int x_is_sorted,
    int y_is_sorted,
    int slice_stride
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int g = blockIdx.y;
    if (g >= num_groups[0]) return;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_tile = blockIdx.x * 8 + warp;
    int sk = blockIdx.z;
    int N_tiles = N >> 4;
    int K_tiles = K >> 4;

    int local_eid = grp_eids[g];
    int g_off = grp_offs[g];
    int g_len = grp_lens[g];
    const uint16_t* trellis = trellis_ptrs[local_eid];

    int kt_start = (K_tiles * sk) / split_k;
    int kt_end = (K_tiles * (sk + 1)) / split_k;

    __shared__ alignas(16) union {
        struct {
            uint32_t s_packed[2][8][PACKED_U32];
            half s_x[2][64][24];
        } k;
        float s_z[16][128];
    } smem;
    __shared__ int s_pair_ids[64];
    if (t < g_len) {
        s_pair_ids[t] = sorted_pairs[g_off + t];
    }
    __syncthreads();

    float c0[4][4];
    float c1[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            c0[r][j] = 0.0f;
            c1[r][j] = 0.0f;
        }
    }

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;
    int ld_row = t >> 2;
    int ld_col = (t & 3) * 4;
    int ld_idx = (ld_row < g_len) ? (x_is_sorted ? (g_off + ld_row) : s_pair_ids[ld_row]) : -1;

    if (kt_start < kt_end) {
        int kb0 = kt_start * 16;
        if (ld_idx >= 0) {
            *reinterpret_cast<uint2*>(&smem.k.s_x[0][ld_row][ld_col]) = *reinterpret_cast<const uint2*>(x_rot + (size_t)ld_idx * K + kb0 + ld_col);
        } else {
            *reinterpret_cast<uint2*>(&smem.k.s_x[0][ld_row][ld_col]) = make_uint2(0u, 0u);
        }
        if (n_tile < N_tiles && lane < PACKED_U4) {
            const uint4* g0 = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt_start) * 8 + warp) * PACKED_U16);
            reinterpret_cast<uint4*>(smem.k.s_packed[0][warp])[lane] = mma_ld_trel_u4(g0 + lane);
        }
        __syncthreads();
        for (int kt = kt_start; kt < kt_end; ++kt) {
            int cur = (kt - kt_start) & 1;
            int nxt = cur ^ 1;
            uint2 next_x = make_uint2(0u, 0u);
            uint4 next_g;
            if (kt + 1 < kt_end) {
                int kbn = (kt + 1) * 16;
                if (ld_idx >= 0) next_x = *reinterpret_cast<const uint2*>(x_rot + (size_t)ld_idx * K + kbn + ld_col);
                if (n_tile < N_tiles && lane < PACKED_U4) {
                    const uint4* gn = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + (kt + 1)) * 8 + warp) * PACKED_U16);
                    next_g = mma_ld_trel_u4(gn + lane);
                }
            }
            if (n_tile < N_tiles) {
                uint32_t b00, b01, b10, b11;
                mma_dq8_mul1<HALVES, CB>(smem.k.s_packed[cur][warp], lane * 8, b00, b01, b10, b11);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r * 16 >= g_len) break;
                    int r0 = r * 16 + group_id;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][k_off0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][k_off1]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][k_off0]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][k_off1]);
                    mma_m16n8k16_f32(c0[r][0], c0[r][1], c0[r][2], c0[r][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32(c1[r][0], c1[r][1], c1[r][2], c1[r][3], a0, a1, a2, a3, b10, b11);
                }
            }
            if (kt + 1 < kt_end) {
                *reinterpret_cast<uint2*>(&smem.k.s_x[nxt][ld_row][ld_col]) = next_x;
                if (n_tile < N_tiles && lane < PACKED_U4) {
                    reinterpret_cast<uint4*>(smem.k.s_packed[nxt][warp])[lane] = next_g;
                }
            }
            __syncthreads();
        }
    }

    if (split_k == 1 && y_out != nullptr) {
        int col = blockIdx.x * 128 + lane * 4;
        float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
        if (svh_ptrs && svh_ptrs[local_eid]) {
            uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh_ptrs[local_eid] + col));
            float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
            float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
            sv0 = s0.x; sv1 = s0.y; sv2 = s1.x; sv3 = s1.y;
        }
        const half* nsuh = next_suh_ptrs ? next_suh_ptrs[local_eid] : nullptr;
        int w_col = warp * 16 + tid_in_grp * 2;
        for (int r = 0; r < 4; ++r) {
            if (r * 16 >= g_len) break;
            smem.s_z[group_id][w_col + 0] = c0[r][0]; smem.s_z[group_id][w_col + 1] = c0[r][1];
            smem.s_z[group_id][w_col + 8] = c1[r][0]; smem.s_z[group_id][w_col + 9] = c1[r][1];
            smem.s_z[group_id + 8][w_col + 0] = c0[r][2]; smem.s_z[group_id + 8][w_col + 1] = c0[r][3];
            smem.s_z[group_id + 8][w_col + 8] = c1[r][2]; smem.s_z[group_id + 8][w_col + 9] = c1[r][3];
            __syncthreads();
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int lr = warp + sub * 8;
                int row = r * 16 + lr;
                if (row < g_len) {
                    int out_idx = y_is_sorted ? (g_off + row) : s_pair_ids[row];
                    float4 zv = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
                    mma_finish_epilogue_f16(zv.x, zv.y, zv.z, zv.w, lane, wht_scale, sv0, sv1, sv2, sv3, gate_in, nsuh, y_out, (size_t)out_idx * N + col, col, swiglu_limit, 0, 0.0f);
                }
            }
            __syncthreads();
        }
        return;
    }

    if (n_tile >= N_tiles) return;
    int col_base = n_tile * 16 + tid_in_grp * 2;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row0 = r * 16 + group_id;
        int row1 = row0 + 8;
        if (row0 < g_len) mma_store_z_row(z_f32, s_pair_ids[row0], N, col_base, sk, split_k, slice_stride, c0[r][0], c0[r][1], c1[r][0], c1[r][1]);
        if (row1 < g_len) mma_store_z_row(z_f32, s_pair_ids[row1], N, col_base, sk, split_k, slice_stride, c0[r][2], c0[r][3], c1[r][2], c1[r][3]);
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_moe_mma_grouped_m16_mul1_k(
    const half* __restrict__ x_in,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const half* const* __restrict__ suh_ptrs,
    const half* const* __restrict__ svh_ptrs,
    const half* const* __restrict__ next_suh_ptrs,
    const half* __restrict__ gate_in,
    half* __restrict__ y_out,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ grp_eids,
    const int* __restrict__ grp_offs,
    const int* __restrict__ grp_lens,
    const int* __restrict__ num_groups,
    float* __restrict__ z_f32,
    int top_k,
    int K,
    int N,
    int split_k,
    float wht_scale,
    float swiglu_limit,
    int x_per_expert,
    int slice_stride
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int S8_ROW = (HALVES <= 8) ? (8 * HALVES) : 1;
    int g = blockIdx.y;
    if (g >= num_groups[0]) return;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_blk = blockIdx.x;
    int n_tile = n_blk * 8 + warp;
    int sk = blockIdx.z;
    int N_tiles = N >> 4;

    int local_eid = grp_eids[g];
    int g_off = grp_offs[g];
    int g_len = grp_lens[g];
    const uint16_t* trellis = trellis_ptrs[local_eid];
    const half* suh = suh_ptrs ? suh_ptrs[local_eid] : nullptr;

    int K_blocks128 = K >> 7;
    int kb_start = (K_blocks128 * sk) / split_k;
    int kb_end = (K_blocks128 * (sk + 1)) / split_k;

    __shared__ alignas(16) union {
        struct {
            uint32_t s_packed[2][8][PACKED_U32];
            half s_x128[16][128];
        } k;
        struct {
            uint4 s_p4[2][4][S8_ROW];
            half s_x64[2][16][72];
        } f;
        float s_z[16][128];
    } smem;
    __shared__ int s_pair_ids[16];
    if (t < g_len) {
        s_pair_ids[t] = sorted_pairs[g_off + t];
    }
    __syncthreads();

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;
    int K_tiles = K >> 4;

    if (!suh) {
        if constexpr (HALVES <= 8) {
            if (n_blk * 8 + 8 <= N_tiles && kb_start < kb_end) {
                constexpr int ROW_U4 = 8 * HALVES;
                constexpr int TOTAL_U4 = 4 * ROW_U4;
                const uint4* tr_blk = reinterpret_cast<const uint4*>(trellis) + (size_t)n_blk * K_tiles * ROW_U4;
                int tx = t - 128;
                int xr_idx = tx >> 3;
                int xc_off = (tx & 7) * 8;
                int x_pid = (t >= 128 && xr_idx < g_len) ? s_pair_ids[xr_idx] : -1;
                const half* x_ld_row = (x_pid >= 0) ? (x_per_expert ? (x_in + (size_t)x_pid * K) : (x_in + (size_t)(x_pid / top_k) * K)) : nullptr;
                if (t >= 128 && x_ld_row == nullptr) {
                    *reinterpret_cast<uint4*>(&smem.f.s_x64[0][xr_idx][xc_off]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&smem.f.s_x64[1][xr_idx][xc_off]) = make_uint4(0u, 0u, 0u, 0u);
                }
                auto load_k4 = [&](int kt0, int buf) {
                    const uint4* src = tr_blk + (size_t)kt0 * ROW_U4;
                    uint4* dst = &smem.f.s_p4[buf][0][0];
                    if (t < TOTAL_U4) {
                        mma_cp_async_16(dst + t, src + t);
                    }
                    if constexpr (TOTAL_U4 > 256) {
                        if (t + 256 < TOTAL_U4) {
                            mma_cp_async_16(dst + t + 256, src + t + 256);
                        }
                    }
                    if (x_ld_row != nullptr) {
                        mma_cp_async_16(&smem.f.s_x64[buf][xr_idx][xc_off], x_ld_row + kt0 * 16 + xc_off);
                    }
                    mma_cp_async_commit();
                };
                int n_chunks = (kb_end - kb_start) * 2;
                int kt_base0 = kb_start * 8;
                load_k4(kt_base0, 0);
                mma_cp_async_wait0();
                __syncthreads();
                for (int ch = 0; ch < n_chunks; ++ch) {
                    int cur = ch & 1;
                    int nxt = cur ^ 1;
                    if (ch + 1 < n_chunks) {
                        load_k4(kt_base0 + (ch + 1) * 4, nxt);
                    }
                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const uint32_t* wp = reinterpret_cast<const uint32_t*>(&smem.f.s_p4[cur][sub][warp * HALVES]);
                        uint32_t b00, b01, b10, b11;
                        mma_dq8_mul1<HALVES, CB>(wp, lane * 8, b00, b01, b10, b11);
                        const half* r0 = &smem.f.s_x64[cur][group_id][sub * 16];
                        const half* r1 = &smem.f.s_x64[cur][group_id + 8][sub * 16];
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(r0 + k_off0);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(r0 + k_off1);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(r1 + k_off0);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(r1 + k_off1);
                        mma_m16n8k16_f32(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
                        mma_m16n8k16_f32(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
                    }
                    if (ch + 1 < n_chunks) {
                        mma_cp_async_wait0();
                        __syncthreads();
                    }
                }
            }
            __syncthreads();
        } else {
            if (n_tile < N_tiles) {
                int kt_s = kb_start * 8, kt_e = kb_end * 8;
                constexpr int PACKED_U4 = HALVES;
                uint4* s_u4_0 = reinterpret_cast<uint4*>(smem.k.s_packed[0][warp]);
                uint4* s_u4_1 = reinterpret_cast<uint4*>(smem.k.s_packed[1][warp]);
                int pid0 = (group_id < g_len) ? s_pair_ids[group_id] : 0;
                int pid1 = (group_id + 8 < g_len) ? s_pair_ids[group_id + 8] : 0;
                const half* xr0 = x_per_expert ? (x_in + (size_t)pid0 * K) : (x_in + (size_t)(pid0 / top_k) * K);
                const half* xr1 = x_per_expert ? (x_in + (size_t)pid1 * K) : (x_in + (size_t)(pid1 / top_k) * K);
                if (kt_s < kt_e) {
                    const uint4* g0 = reinterpret_cast<const uint4*>(trellis + (((size_t)n_blk * K_tiles + kt_s) * 8 + warp) * PACKED_U16);
                    if (lane < PACKED_U4) s_u4_0[lane] = mma_ld_trel_u4(g0 + lane);
                    __syncwarp();
                }
                for (int kt = kt_s; kt < kt_e; ++kt) {
                    int cur_buf = (kt - kt_s) & 1, nxt_buf = cur_buf ^ 1;
                    uint4 next_g;
                    if (kt + 1 < kt_e && lane < PACKED_U4) {
                        const uint4* gn = reinterpret_cast<const uint4*>(trellis + (((size_t)n_blk * K_tiles + (kt + 1)) * 8 + warp) * PACKED_U16);
                        next_g = mma_ld_trel_u4(gn + lane);
                    }
                    uint32_t b00, b01, b10, b11;
                    mma_dq8_mul1<HALVES, CB>(smem.k.s_packed[cur_buf][warp], lane * 8, b00, b01, b10, b11);
                    int kbase = kt * 16;
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    if (group_id < g_len) { a0 = __ldg(reinterpret_cast<const uint32_t*>(xr0 + kbase + k_off0)); a2 = __ldg(reinterpret_cast<const uint32_t*>(xr0 + kbase + k_off1)); }
                    if (group_id + 8 < g_len) { a1 = __ldg(reinterpret_cast<const uint32_t*>(xr1 + kbase + k_off0)); a3 = __ldg(reinterpret_cast<const uint32_t*>(xr1 + kbase + k_off1)); }
                    mma_m16n8k16_f32(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
                    if (kt + 1 < kt_e) { if (lane < PACKED_U4) (nxt_buf ? s_u4_1 : s_u4_0)[lane] = next_g; __syncwarp(); }
                }
            }
            __syncthreads();
        }
    } else {
        for (int kb_idx = kb_start; kb_idx < kb_end; ++kb_idx) {
            int kb = kb_idx * 128;
            int base = kb + lane * 4;
            uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + base));
            float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
            float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
            for (int r = warp; r < g_len; r += 8) {
                int pid = s_pair_ids[r];
                int mr = pid / top_k;
                const half* x_src = x_per_expert ? (x_in + (size_t)pid * K) : (x_in + (size_t)mr * K);
                uint2 xq = *reinterpret_cast<const uint2*>(x_src + base);
                float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
                float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
                float v0 = x01.x * s01.x, v1 = x01.y * s01.y, v2 = x23.x * s23.x, v3 = x23.y * s23.y;
                mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
                half2 h01 = __float22half2_rn(make_float2(v0, v1)), h23 = __float22half2_rn(make_float2(v2, v3));
                *reinterpret_cast<uint2*>(&smem.k.s_x128[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
            __syncthreads();
            if (n_tile < N_tiles) {
                int kt0 = kb >> 4;
                constexpr int PACKED_U4 = HALVES;
                uint4* s_u4_0 = reinterpret_cast<uint4*>(smem.k.s_packed[0][warp]);
                uint4* s_u4_1 = reinterpret_cast<uint4*>(smem.k.s_packed[1][warp]);
                const uint4* g0 = reinterpret_cast<const uint4*>(trellis + (((size_t)n_blk * K_tiles + kt0) * 8 + warp) * PACKED_U16);
                if (lane < PACKED_U4) s_u4_0[lane] = mma_ld_trel_u4(g0 + lane);
                __syncwarp();
                #pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                    int cur_buf = sub & 1, nxt_buf = cur_buf ^ 1;
                    uint4 next_g;
                    if (sub + 1 < 8 && lane < PACKED_U4) {
                        const uint4* gn = reinterpret_cast<const uint4*>(trellis + (((size_t)n_blk * K_tiles + (kt0 + sub + 1)) * 8 + warp) * PACKED_U16);
                        next_g = mma_ld_trel_u4(gn + lane);
                    }
                    uint32_t b00, b01, b10, b11;
                    mma_dq8_mul1<HALVES, CB>(smem.k.s_packed[cur_buf][warp], lane * 8, b00, b01, b10, b11);
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    if (group_id < g_len) { const half* r0 = &smem.k.s_x128[group_id][sub * 16]; a0 = *reinterpret_cast<const uint32_t*>(r0 + k_off0); a2 = *reinterpret_cast<const uint32_t*>(r0 + k_off1); }
                    if (group_id + 8 < g_len) { const half* r1 = &smem.k.s_x128[group_id + 8][sub * 16]; a1 = *reinterpret_cast<const uint32_t*>(r1 + k_off0); a3 = *reinterpret_cast<const uint32_t*>(r1 + k_off1); }
                    mma_m16n8k16_f32(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
                    if (sub + 1 < 8) { if (lane < PACKED_U4) (nxt_buf ? s_u4_1 : s_u4_0)[lane] = next_g; __syncwarp(); }
                }
            }
            __syncthreads();
        }
    }

    if (split_k == 1 && y_out != nullptr) {
        int w_col = warp * 16 + tid_in_grp * 2;
        smem.s_z[group_id][w_col + 0] = c00; smem.s_z[group_id][w_col + 1] = c01;
        smem.s_z[group_id][w_col + 8] = c10; smem.s_z[group_id][w_col + 9] = c11;
        smem.s_z[group_id + 8][w_col + 0] = c02; smem.s_z[group_id + 8][w_col + 1] = c03;
        smem.s_z[group_id + 8][w_col + 8] = c12; smem.s_z[group_id + 8][w_col + 9] = c13;
        __syncthreads();
        int col = blockIdx.x * 128 + lane * 4;
        float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
        if (svh_ptrs && svh_ptrs[local_eid]) {
            uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh_ptrs[local_eid] + col));
            float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
            float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
            sv0 = s0.x; sv1 = s0.y; sv2 = s1.x; sv3 = s1.y;
        }
        const half* nsuh = next_suh_ptrs ? next_suh_ptrs[local_eid] : nullptr;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int lr = warp + sub * 8;
            if (lr < g_len) {
                int pid = s_pair_ids[lr];
                float4 zv = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
                mma_finish_epilogue_f16(zv.x, zv.y, zv.z, zv.w, lane, wht_scale, sv0, sv1, sv2, sv3, gate_in, nsuh, y_out, (size_t)pid * N + col, col, swiglu_limit, 0, 0.0f);
            }
        }
        return;
    }

    if (n_tile >= N_tiles) return;
    int col_base = n_tile * 16 + tid_in_grp * 2;
    if (group_id < g_len) mma_store_z_row(z_f32, s_pair_ids[group_id], N, col_base, sk, split_k, slice_stride, c00, c01, c10, c11);
    if (group_id + 8 < g_len) mma_store_z_row(z_f32, s_pair_ids[group_id + 8], N, col_base, sk, split_k, slice_stride, c02, c03, c12, c13);
}

__global__ __launch_bounds__(128)
void moe_paired_wht128_w13_k(
    const half* __restrict__ x_in,
    const half* const* __restrict__ w1_suh_ptrs,
    const half* const* __restrict__ w3_suh_ptrs,
    const int* __restrict__ expert_ids,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ num_groups,
    half* __restrict__ x_rot1_out,
    half* __restrict__ x_rot3_out,
    int top_k,
    int K,
    float wht_scale,
    int expert_start
) {
    int pos = blockIdx.y;
    if (pos >= num_groups[1]) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kb = (blockIdx.x * 4 + warp) * 128;
    if (kb >= K) return;
    int pid = sorted_pairs[pos];
    int local_eid = expert_ids[pid] - expert_start;
    int mr = pid / top_k;
    int base = kb + lane * 4;
    uint2 xq = __ldg(reinterpret_cast<const uint2*>(x_in + (size_t)mr * K + base));
    float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
    float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
    uint2 sq1 = __ldg(reinterpret_cast<const uint2*>(w1_suh_ptrs[local_eid] + base));
    float2 s1_01 = __half22float2(*reinterpret_cast<const half2*>(&sq1.x));
    float2 s1_23 = __half22float2(*reinterpret_cast<const half2*>(&sq1.y));
    float v0 = x01.x * s1_01.x, v1 = x01.y * s1_01.y, v2 = x23.x * s1_23.x, v3 = x23.y * s1_23.y;
    mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
    half2 h01 = __float22half2_rn(make_float2(v0, v1));
    half2 h23 = __float22half2_rn(make_float2(v2, v3));
    *reinterpret_cast<uint2*>(x_rot1_out + (size_t)pos * K + base) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    uint2 sq3 = __ldg(reinterpret_cast<const uint2*>(w3_suh_ptrs[local_eid] + base));
    float2 s3_01 = __half22float2(*reinterpret_cast<const half2*>(&sq3.x));
    float2 s3_23 = __half22float2(*reinterpret_cast<const half2*>(&sq3.y));
    float w0 = x01.x * s3_01.x, w1 = x01.y * s3_01.y, w2 = x23.x * s3_23.x, w3 = x23.y * s3_23.y;
    mma_warp_wht128_f32(w0, w1, w2, w3, lane, wht_scale);
    half2 k01 = __float22half2_rn(make_float2(w0, w1));
    half2 k23 = __float22half2_rn(make_float2(w2, w3));
    *reinterpret_cast<uint2*>(x_rot3_out + (size_t)pos * K + base) = make_uint2(*reinterpret_cast<const uint32_t*>(&k01), *reinterpret_cast<const uint32_t*>(&k23));
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256, 3)
void exl3_moe_mma_w13_grouped_m16_prerot_k(
    const half* __restrict__ x_rot1,
    const half* __restrict__ x_rot3,
    const uint16_t* const* __restrict__ w1_trellis_ptrs,
    const half* const* __restrict__ w1_svh_ptrs,
    const uint16_t* const* __restrict__ w3_trellis_ptrs,
    const half* const* __restrict__ w3_svh_ptrs,
    const half* const* __restrict__ next_suh_ptrs,
    half* __restrict__ y_out,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ grp_eids,
    const int* __restrict__ grp_offs,
    const int* __restrict__ grp_lens,
    const int* __restrict__ num_groups,
    int K,
    int N,
    float wht_scale,
    float swiglu_limit
) {
    constexpr int ROW_U4 = 8 * HALVES;
    constexpr int TOTAL_U4 = 4 * ROW_U4;
    int g = blockIdx.y;
    if (g >= num_groups[0]) return;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_blk = blockIdx.x;
    int N_tiles = N >> 4;
    if (n_blk * 8 + 8 > N_tiles) return;

    int local_eid = grp_eids[g];
    int g_off = grp_offs[g];
    int g_len = grp_lens[g];
    int K_tiles = K >> 4;
    const uint4* trel1 = reinterpret_cast<const uint4*>(w1_trellis_ptrs[local_eid]) + (size_t)n_blk * K_tiles * ROW_U4;
    const uint4* trel3 = reinterpret_cast<const uint4*>(w3_trellis_ptrs[local_eid]) + (size_t)n_blk * K_tiles * ROW_U4;

    __shared__ alignas(16) union {
        struct {
            uint4 s_p[2][4][ROW_U4];
            half s_x1[2][16][72];
            half s_x3[2][16][72];
        } k;
        float s_z[16][128];
    } smem;
    __shared__ int s_pair_ids[16];
    if (t < g_len) {
        s_pair_ids[t] = sorted_pairs[g_off + t];
    }
    int is_x3 = (t >= 128) ? 1 : 0;
    int tx = t & 127;
    int xr = tx >> 3;
    int xc = (tx & 7) * 8;
    const half* x_ld_base = (xr < g_len) ? ((is_x3 ? x_rot3 : x_rot1) + (size_t)(g_off + xr) * K + xc) : nullptr;
    if (x_ld_base == nullptr) {
        if (is_x3) {
            *reinterpret_cast<uint4*>(&smem.k.s_x3[0][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.k.s_x3[1][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            *reinterpret_cast<uint4*>(&smem.k.s_x1[0][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&smem.k.s_x1[1][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
    float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
    float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;

    auto load_trel = [&](const uint4* tr, int kt0, int buf) {
        const uint4* src = tr + (size_t)kt0 * ROW_U4;
        uint4* dst = &smem.k.s_p[buf][0][0];
        if (t < TOTAL_U4) {
            mma_cp_async_16(dst + t, src + t);
        }
        if constexpr (TOTAL_U4 > 256) {
            if (t + 256 < TOTAL_U4) {
                mma_cp_async_16(dst + t + 256, src + t + 256);
            }
        }
    };

    auto load_x13 = [&](int kt0, int xbuf) {
        if (x_ld_base != nullptr) {
            if (is_x3) {
                mma_cp_async_16(&smem.k.s_x3[xbuf][xr][xc], x_ld_base + kt0 * 16);
            } else {
                mma_cp_async_16(&smem.k.s_x1[xbuf][xr][xc], x_ld_base + kt0 * 16);
            }
        }
    };

    int n_chunks = K_tiles >> 2;
    if (n_chunks > 0) {
        load_trel(trel1, 0, 0);
        load_x13(0, 0);
        mma_cp_async_commit();
        mma_cp_async_wait0();
        __syncthreads();

        for (int ch = 0; ch < n_chunks; ++ch) {
            int xbuf = ch & 1;
            int xnxt = xbuf ^ 1;
            load_trel(trel3, ch * 4, 1);
            if (ch + 1 < n_chunks) {
                load_x13((ch + 1) * 4, xnxt);
            }
            mma_cp_async_commit();

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(&smem.k.s_p[0][sub][warp * HALVES]);
                uint32_t b00, b01, b10, b11;
                mma_dq8_mul1<HALVES, CB>(wp, lane * 8, b00, b01, b10, b11);
                const half* r0 = &smem.k.s_x1[xbuf][group_id][sub * 16];
                const half* r1 = &smem.k.s_x1[xbuf][group_id + 8][sub * 16];
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(r0 + k_off0);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(r0 + k_off1);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(r1 + k_off0);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(r1 + k_off1);
                mma_m16n8k16_f32(g00, g01, g02, g03, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32(g10, g11, g12, g13, a0, a1, a2, a3, b10, b11);
            }
            mma_cp_async_wait0();
            __syncthreads();

            if (ch + 1 < n_chunks) {
                load_trel(trel1, (ch + 1) * 4, 0);
                mma_cp_async_commit();
            }
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(&smem.k.s_p[1][sub][warp * HALVES]);
                uint32_t b00, b01, b10, b11;
                mma_dq8_mul1<HALVES, CB>(wp, lane * 8, b00, b01, b10, b11);
                const half* r0 = &smem.k.s_x3[xbuf][group_id][sub * 16];
                const half* r1 = &smem.k.s_x3[xbuf][group_id + 8][sub * 16];
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(r0 + k_off0);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(r0 + k_off1);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(r1 + k_off0);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(r1 + k_off1);
                mma_m16n8k16_f32(u00, u01, u02, u03, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32(u10, u11, u12, u13, a0, a1, a2, a3, b10, b11);
            }
            if (ch + 1 < n_chunks) {
                mma_cp_async_wait0();
                __syncthreads();
            }
        }
    }

    __syncthreads();
    int w_col = warp * 16 + tid_in_grp * 2;
    smem.s_z[group_id][w_col + 0] = g00; smem.s_z[group_id][w_col + 1] = g01;
    smem.s_z[group_id][w_col + 8] = g10; smem.s_z[group_id][w_col + 9] = g11;
    smem.s_z[group_id + 8][w_col + 0] = g02; smem.s_z[group_id + 8][w_col + 1] = g03;
    smem.s_z[group_id + 8][w_col + 8] = g12; smem.s_z[group_id + 8][w_col + 9] = g13;
    __syncthreads();

    int col = n_blk * 128 + lane * 4;
    float sv1_0 = 1.0f, sv1_1 = 1.0f, sv1_2 = 1.0f, sv1_3 = 1.0f;
    if (w1_svh_ptrs && w1_svh_ptrs[local_eid]) {
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(w1_svh_ptrs[local_eid] + col));
        float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        sv1_0 = s0.x; sv1_1 = s0.y; sv1_2 = s1.x; sv1_3 = s1.y;
    }
    float gv[2][4];
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int lr = warp + sub * 8;
        if (lr < g_len) {
            float4 zv1 = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
            float g0 = zv1.x, g1 = zv1.y, g2 = zv1.z, g3 = zv1.w;
            if (wht_scale > 0.0f) mma_warp_wht128_f32(g0, g1, g2, g3, lane, wht_scale);
            gv[sub][0] = g0 * sv1_0;
            gv[sub][1] = g1 * sv1_1;
            gv[sub][2] = g2 * sv1_2;
            gv[sub][3] = g3 * sv1_3;
        }
    }
    __syncthreads();
    smem.s_z[group_id][w_col + 0] = u00; smem.s_z[group_id][w_col + 1] = u01;
    smem.s_z[group_id][w_col + 8] = u10; smem.s_z[group_id][w_col + 9] = u11;
    smem.s_z[group_id + 8][w_col + 0] = u02; smem.s_z[group_id + 8][w_col + 1] = u03;
    smem.s_z[group_id + 8][w_col + 8] = u12; smem.s_z[group_id + 8][w_col + 9] = u13;
    __syncthreads();

    float sv3_0 = 1.0f, sv3_1 = 1.0f, sv3_2 = 1.0f, sv3_3 = 1.0f;
    if (w3_svh_ptrs && w3_svh_ptrs[local_eid]) {
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(w3_svh_ptrs[local_eid] + col));
        float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        sv3_0 = s0.x; sv3_1 = s0.y; sv3_2 = s1.x; sv3_3 = s1.y;
    }
    const half* nsuh = next_suh_ptrs ? next_suh_ptrs[local_eid] : nullptr;
    float ns0 = 1.0f, ns1 = 1.0f, ns2 = 1.0f, ns3 = 1.0f;
    if (nsuh) {
        uint2 nq = __ldg(reinterpret_cast<const uint2*>(nsuh + col));
        float2 n01 = __half22float2(*reinterpret_cast<const half2*>(&nq.x));
        float2 n23 = __half22float2(*reinterpret_cast<const half2*>(&nq.y));
        ns0 = n01.x; ns1 = n01.y; ns2 = n23.x; ns3 = n23.y;
    }
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int lr = warp + sub * 8;
        if (lr < g_len) {
            int pid = s_pair_ids[lr];
            float4 zv3 = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
            float uv0 = zv3.x, uv1 = zv3.y, uv2 = zv3.z, uv3 = zv3.w;
            if (wht_scale > 0.0f) mma_warp_wht128_f32(uv0, uv1, uv2, uv3, lane, wht_scale);
            uv0 *= sv3_0; uv1 *= sv3_1; uv2 *= sv3_2; uv3 *= sv3_3;
            float v0 = mma_swiglu_f32(gv[sub][0], uv0, swiglu_limit);
            float v1 = mma_swiglu_f32(gv[sub][1], uv1, swiglu_limit);
            float v2 = mma_swiglu_f32(gv[sub][2], uv2, swiglu_limit);
            float v3 = mma_swiglu_f32(gv[sub][3], uv3, swiglu_limit);
            if (nsuh) {
                v0 *= ns0; v1 *= ns1; v2 *= ns2; v3 *= ns3;
                mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
            }
            half2 h01 = __float22half2_rn(make_float2(v0, v1));
            half2 h23 = __float22half2_rn(make_float2(v2, v3));
            *reinterpret_cast<uint2*>(y_out + (size_t)pid * N + col) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256, 3)
void exl3_moe_mma_w13_grouped_m16_k(
    const half* __restrict__ x_in,
    const uint16_t* const* __restrict__ w1_trellis_ptrs,
    const half* const* __restrict__ w1_suh_ptrs,
    const half* const* __restrict__ w1_svh_ptrs,
    const uint16_t* const* __restrict__ w3_trellis_ptrs,
    const half* const* __restrict__ w3_suh_ptrs,
    const half* const* __restrict__ w3_svh_ptrs,
    const half* const* __restrict__ next_suh_ptrs,
    half* __restrict__ y_out,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ grp_eids,
    const int* __restrict__ grp_offs,
    const int* __restrict__ grp_lens,
    const int* __restrict__ num_groups,
    int top_k,
    int K,
    int N,
    float wht_scale,
    float swiglu_limit
) {
    constexpr int ROW_U4 = 8 * HALVES;
    constexpr int TOTAL_U4 = 8 * ROW_U4;
    int g = blockIdx.y;
    if (g >= num_groups[0]) return;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_blk = blockIdx.x;
    int N_tiles = N >> 4;
    if (n_blk * 8 + 8 > N_tiles) return;

    int local_eid = grp_eids[g];
    int g_off = grp_offs[g];
    int g_len = grp_lens[g];
    int K_tiles = K >> 4;
    const uint4* trel1 = reinterpret_cast<const uint4*>(w1_trellis_ptrs[local_eid]) + (size_t)n_blk * K_tiles * ROW_U4;
    const half* suh1 = w1_suh_ptrs[local_eid];
    const uint4* trel3 = reinterpret_cast<const uint4*>(w3_trellis_ptrs[local_eid]) + (size_t)n_blk * K_tiles * ROW_U4;
    const half* suh3 = w3_suh_ptrs[local_eid];
    int K_blocks128 = K >> 7;

    __shared__ alignas(16) union {
        struct {
            uint4 s_packed[2][8][ROW_U4];
            half s_x1[16][136];
            half s_x3[16][136];
        } k;
        struct {
            float s_z1[16][128];
            float s_z3[16][128];
        } ep;
    } smem;
    __shared__ int s_pair_ids[16];
    __shared__ int s_mrs[16];
    if (t < g_len) {
        int pid = sorted_pairs[g_off + t];
        s_pair_ids[t] = pid;
        s_mrs[t] = pid / top_k;
    }
    __syncthreads();

    float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
    float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
    float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
    float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;

    auto load_trel = [&](const uint4* tr, int kt0, int buf) {
        const uint4* src = tr + (size_t)kt0 * ROW_U4;
        uint4* dst = &smem.k.s_packed[buf][0][0];
        if (t < TOTAL_U4) {
            mma_cp_async_16(dst + t, src + t);
        }
        if constexpr (TOTAL_U4 > 256) {
            if (t + 256 < TOTAL_U4) {
                mma_cp_async_16(dst + t + 256, src + t + 256);
            }
        }
        mma_cp_async_commit();
    };

    auto compute_x13_wht = [&](int kb_idx) {
        if (warp < g_len) {
            int kb = kb_idx * 128;
            int base = kb + lane * 4;
            uint2 sq1 = __ldg(reinterpret_cast<const uint2*>(suh1 + base));
            float2 s1_01 = __half22float2(*reinterpret_cast<const half2*>(&sq1.x));
            float2 s1_23 = __half22float2(*reinterpret_cast<const half2*>(&sq1.y));
            uint2 sq3 = __ldg(reinterpret_cast<const uint2*>(suh3 + base));
            float2 s3_01 = __half22float2(*reinterpret_cast<const half2*>(&sq3.x));
            float2 s3_23 = __half22float2(*reinterpret_cast<const half2*>(&sq3.y));
            for (int r = warp; r < g_len; r += 8) {
                int mr = s_mrs[r];
                uint2 xq = __ldg(reinterpret_cast<const uint2*>(x_in + (size_t)mr * K + base));
                float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
                float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
                float v0 = x01.x * s1_01.x, v1 = x01.y * s1_01.y, v2 = x23.x * s1_23.x, v3 = x23.y * s1_23.y;
                mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
                half2 h01 = __float22half2_rn(make_float2(v0, v1)), h23 = __float22half2_rn(make_float2(v2, v3));
                *reinterpret_cast<uint2*>(&smem.k.s_x1[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                float w0 = x01.x * s3_01.x, w1 = x01.y * s3_01.y, w2 = x23.x * s3_23.x, w3 = x23.y * s3_23.y;
                mma_warp_wht128_f32(w0, w1, w2, w3, lane, wht_scale);
                half2 k01 = __float22half2_rn(make_float2(w0, w1)), k23 = __float22half2_rn(make_float2(w2, w3));
                *reinterpret_cast<uint2*>(&smem.k.s_x3[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&k01), *reinterpret_cast<const uint32_t*>(&k23));
            }
        }
    };

    if (K_blocks128 > 0) {
        load_trel(trel1, 0, 0);
        compute_x13_wht(0);
        mma_cp_async_wait0();
        __syncthreads();
    }

    for (int kb_idx = 0; kb_idx < K_blocks128; ++kb_idx) {
        load_trel(trel3, kb_idx * 8, 1);
        #pragma unroll 2
        for (int sub = 0; sub < 8; ++sub) {
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(&smem.k.s_packed[0][sub][warp * HALVES]);
            uint32_t b00, b01, b10, b11;
            mma_dq8_mul1<HALVES, CB>(wp, lane * 8, b00, b01, b10, b11);
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (group_id < g_len) { const half* r0 = &smem.k.s_x1[group_id][sub * 16]; a0 = *reinterpret_cast<const uint32_t*>(r0 + k_off0); a2 = *reinterpret_cast<const uint32_t*>(r0 + k_off1); }
            if (group_id + 8 < g_len) { const half* r1 = &smem.k.s_x1[group_id + 8][sub * 16]; a1 = *reinterpret_cast<const uint32_t*>(r1 + k_off0); a3 = *reinterpret_cast<const uint32_t*>(r1 + k_off1); }
            mma_m16n8k16_f32(g00, g01, g02, g03, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32(g10, g11, g12, g13, a0, a1, a2, a3, b10, b11);
        }
        mma_cp_async_wait0();
        __syncthreads();

        if (kb_idx + 1 < K_blocks128) {
            load_trel(trel1, (kb_idx + 1) * 8, 0);
        }
        #pragma unroll 2
        for (int sub = 0; sub < 8; ++sub) {
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(&smem.k.s_packed[1][sub][warp * HALVES]);
            uint32_t b00, b01, b10, b11;
            mma_dq8_mul1<HALVES, CB>(wp, lane * 8, b00, b01, b10, b11);
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (group_id < g_len) { const half* r0 = &smem.k.s_x3[group_id][sub * 16]; a0 = *reinterpret_cast<const uint32_t*>(r0 + k_off0); a2 = *reinterpret_cast<const uint32_t*>(r0 + k_off1); }
            if (group_id + 8 < g_len) { const half* r1 = &smem.k.s_x3[group_id + 8][sub * 16]; a1 = *reinterpret_cast<const uint32_t*>(r1 + k_off0); a3 = *reinterpret_cast<const uint32_t*>(r1 + k_off1); }
            mma_m16n8k16_f32(u00, u01, u02, u03, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32(u10, u11, u12, u13, a0, a1, a2, a3, b10, b11);
        }
        if (kb_idx + 1 < K_blocks128) {
            __syncthreads();
            compute_x13_wht(kb_idx + 1);
            mma_cp_async_wait0();
            __syncthreads();
        }
    }

    __syncthreads();
    int w_col = warp * 16 + tid_in_grp * 2;
    smem.ep.s_z1[group_id][w_col + 0] = g00; smem.ep.s_z1[group_id][w_col + 1] = g01;
    smem.ep.s_z1[group_id][w_col + 8] = g10; smem.ep.s_z1[group_id][w_col + 9] = g11;
    smem.ep.s_z1[group_id + 8][w_col + 0] = g02; smem.ep.s_z1[group_id + 8][w_col + 1] = g03;
    smem.ep.s_z1[group_id + 8][w_col + 8] = g12; smem.ep.s_z1[group_id + 8][w_col + 9] = g13;
    smem.ep.s_z3[group_id][w_col + 0] = u00; smem.ep.s_z3[group_id][w_col + 1] = u01;
    smem.ep.s_z3[group_id][w_col + 8] = u10; smem.ep.s_z3[group_id][w_col + 9] = u11;
    smem.ep.s_z3[group_id + 8][w_col + 0] = u02; smem.ep.s_z3[group_id + 8][w_col + 1] = u03;
    smem.ep.s_z3[group_id + 8][w_col + 8] = u12; smem.ep.s_z3[group_id + 8][w_col + 9] = u13;
    __syncthreads();

    int col = n_blk * 128 + lane * 4;
    float sv1_0 = 1.0f, sv1_1 = 1.0f, sv1_2 = 1.0f, sv1_3 = 1.0f;
    if (w1_svh_ptrs && w1_svh_ptrs[local_eid]) {
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(w1_svh_ptrs[local_eid] + col));
        float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        sv1_0 = s0.x; sv1_1 = s0.y; sv1_2 = s1.x; sv1_3 = s1.y;
    }
    float sv3_0 = 1.0f, sv3_1 = 1.0f, sv3_2 = 1.0f, sv3_3 = 1.0f;
    if (w3_svh_ptrs && w3_svh_ptrs[local_eid]) {
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(w3_svh_ptrs[local_eid] + col));
        float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        sv3_0 = s0.x; sv3_1 = s0.y; sv3_2 = s1.x; sv3_3 = s1.y;
    }
    const half* nsuh = next_suh_ptrs ? next_suh_ptrs[local_eid] : nullptr;
    float ns0 = 1.0f, ns1 = 1.0f, ns2 = 1.0f, ns3 = 1.0f;
    if (nsuh) {
        uint2 nq = __ldg(reinterpret_cast<const uint2*>(nsuh + col));
        float2 n01 = __half22float2(*reinterpret_cast<const half2*>(&nq.x));
        float2 n23 = __half22float2(*reinterpret_cast<const half2*>(&nq.y));
        ns0 = n01.x; ns1 = n01.y; ns2 = n23.x; ns3 = n23.y;
    }

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int lr = warp + sub * 8;
        if (lr < g_len) {
            int pid = s_pair_ids[lr];
            float4 zv1 = *reinterpret_cast<const float4*>(&smem.ep.s_z1[lr][lane * 4]);
            float4 zv3 = *reinterpret_cast<const float4*>(&smem.ep.s_z3[lr][lane * 4]);
            float gv0 = zv1.x, gv1 = zv1.y, gv2 = zv1.z, gv3 = zv1.w;
            float uv0 = zv3.x, uv1 = zv3.y, uv2 = zv3.z, uv3 = zv3.w;
            if (wht_scale > 0.0f) {
                mma_warp_wht128_f32(gv0, gv1, gv2, gv3, lane, wht_scale);
                mma_warp_wht128_f32(uv0, uv1, uv2, uv3, lane, wht_scale);
            }
            gv0 *= sv1_0; gv1 *= sv1_1; gv2 *= sv1_2; gv3 *= sv1_3;
            uv0 *= sv3_0; uv1 *= sv3_1; uv2 *= sv3_2; uv3 *= sv3_3;
            float v0 = mma_swiglu_f32(gv0, uv0, swiglu_limit);
            float v1 = mma_swiglu_f32(gv1, uv1, swiglu_limit);
            float v2 = mma_swiglu_f32(gv2, uv2, swiglu_limit);
            float v3 = mma_swiglu_f32(gv3, uv3, swiglu_limit);
            if (nsuh) {
                v0 *= ns0; v1 *= ns1; v2 *= ns2; v3 *= ns3;
                mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
            }
            half2 h01 = __float22half2_rn(make_float2(v0, v1));
            half2 h23 = __float22half2_rn(make_float2(v2, v3));
            *reinterpret_cast<uint2*>(y_out + (size_t)pid * N + col) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_batched_group_mma_m16_mul1_k(
    const half* __restrict__ x_in,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const half* const* __restrict__ suh_ptrs,
    const half* const* __restrict__ svh_ptrs,
    const half* __restrict__ next_suh,
    half* __restrict__ y_out,
    float* __restrict__ z_f32,
    int M,
    int G,
    int K,
    int N,
    int split_k,
    float wht_scale,
    int slice_stride
) {
    constexpr int ROW_U4 = 8 * HALVES;
    constexpr int CHUNK_KT = (HALVES <= 10) ? 4 : 2;
    constexpr int TOTAL_U4 = CHUNK_KT * ROW_U4;
    constexpr int SUB_CHUNKS = 8 / CHUNK_KT;
    int g = blockIdx.y % G;
    int mb = blockIdx.y / G;
    int m0 = mb * 16;
    int m_len = M - m0;
    if (m_len <= 0) return;
    if (m_len > 16) m_len = 16;

    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_blk = blockIdx.x;
    int n_tile = n_blk * 8 + warp;
    int sk = blockIdx.z;
    int N_tiles = N >> 4;
    int K_tiles = K >> 4;

    const uint4* tr_blk = reinterpret_cast<const uint4*>(trellis_ptrs[g]) + (size_t)n_blk * K_tiles * ROW_U4;
    const half* suh = suh_ptrs[g];

    int K_blocks128 = K >> 7;
    int kb_start = (K_blocks128 * sk) / split_k;
    int kb_end = (K_blocks128 * (sk + 1)) / split_k;

    __shared__ alignas(16) union {
        struct {
            uint4 s_p[2][CHUNK_KT][ROW_U4];
            half s_x128[16][136];
        } k;
        float s_z[16][128];
    } smem;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;

    auto load_chunk = [&](int kt0, int buf) {
        const uint4* src = tr_blk + (size_t)kt0 * ROW_U4;
        uint4* dst = &smem.k.s_p[buf][0][0];
        #pragma unroll
        for (int idx = t; idx < TOTAL_U4; idx += 256) {
            mma_cp_async_16(dst + idx, src + idx);
        }
        mma_cp_async_commit();
    };

    if (n_blk * 8 + 8 <= N_tiles && kb_start < kb_end) {
        for (int kb_idx = kb_start; kb_idx < kb_end; ++kb_idx) {
            int kt0 = kb_idx * 8;
            load_chunk(kt0, 0);
            if (warp < m_len) {
                int kb = kb_idx * 128;
                int base = kb + lane * 4;
                uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + base));
                float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
                float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
                for (int r = warp; r < m_len; r += 8) {
                    const half* x_src = x_in + (size_t)((m0 + r) * G + g) * K;
                    uint2 xq = __ldg(reinterpret_cast<const uint2*>(x_src + base));
                    float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
                    float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
                    float v0 = x01.x * s01.x, v1 = x01.y * s01.y, v2 = x23.x * s23.x, v3 = x23.y * s23.y;
                    mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
                    half2 h01 = __float22half2_rn(make_float2(v0, v1));
                    half2 h23 = __float22half2_rn(make_float2(v2, v3));
                    *reinterpret_cast<uint2*>(&smem.k.s_x128[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                }
            }
            mma_cp_async_wait0();
            __syncthreads();
            #pragma unroll
            for (int sc_i = 0; sc_i < SUB_CHUNKS; ++sc_i) {
                int cur = sc_i & 1;
                int nxt = cur ^ 1;
                if (sc_i + 1 < SUB_CHUNKS) {
                    load_chunk(kt0 + (sc_i + 1) * CHUNK_KT, nxt);
                }
                #pragma unroll
                for (int sub = 0; sub < CHUNK_KT; ++sub) {
                    const uint32_t* wp = reinterpret_cast<const uint32_t*>(&smem.k.s_p[cur][sub][warp * HALVES]);
                    uint32_t b00, b01, b10, b11;
                    mma_dq8_mul1<HALVES, CB>(wp, lane * 8, b00, b01, b10, b11);
                    int xoff = (sc_i * CHUNK_KT + sub) * 16;
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    if (group_id < m_len) {
                        const half* r0 = &smem.k.s_x128[group_id][xoff];
                        a0 = *reinterpret_cast<const uint32_t*>(r0 + k_off0);
                        a2 = *reinterpret_cast<const uint32_t*>(r0 + k_off1);
                    }
                    if (group_id + 8 < m_len) {
                        const half* r1 = &smem.k.s_x128[group_id + 8][xoff];
                        a1 = *reinterpret_cast<const uint32_t*>(r1 + k_off0);
                        a3 = *reinterpret_cast<const uint32_t*>(r1 + k_off1);
                    }
                    mma_m16n8k16_f32(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
                }
                if (sc_i + 1 < SUB_CHUNKS) {
                    mma_cp_async_wait0();
                    __syncthreads();
                }
            }
            __syncthreads();
        }
    }

    if (split_k == 1 && y_out != nullptr) {
        int w_col = warp * 16 + tid_in_grp * 2;
        smem.s_z[group_id][w_col + 0] = c00; smem.s_z[group_id][w_col + 1] = c01;
        smem.s_z[group_id][w_col + 8] = c10; smem.s_z[group_id][w_col + 9] = c11;
        smem.s_z[group_id + 8][w_col + 0] = c02; smem.s_z[group_id + 8][w_col + 1] = c03;
        smem.s_z[group_id + 8][w_col + 8] = c12; smem.s_z[group_id + 8][w_col + 9] = c13;
        __syncthreads();
        int col = blockIdx.x * 128 + lane * 4;
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(svh_ptrs[g] + col));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        const half* nsuh = next_suh ? (next_suh + (size_t)g * N) : nullptr;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int lr = warp + sub * 8;
            if (lr < m_len) {
                float4 zv = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
                mma_finish_epilogue_f16(zv.x, zv.y, zv.z, zv.w, lane, wht_scale, s01.x, s01.y, s23.x, s23.y, nullptr, nsuh, y_out, (size_t)((m0 + lr) * G + g) * N + col, col, 0.0f, 0, 65504.0f);
            }
        }
        return;
    }

    if (n_tile >= N_tiles) return;
    int col_base = n_tile * 16 + tid_in_grp * 2;
    if (group_id < m_len) mma_store_z_row(z_f32, (size_t)((m0 + group_id) * G + g), N, col_base, sk, split_k, slice_stride, c00, c01, c10, c11);
    if (group_id + 8 < m_len) mma_store_z_row(z_f32, (size_t)((m0 + group_id + 8) * G + g), N, col_base, sk, split_k, slice_stride, c02, c03, c12, c13);
}

__global__ void batched_group_wht128_pre_mul_f16_k(
    const half* __restrict__ x_in,
    const half* const* __restrict__ suh_ptrs,
    half* __restrict__ x_rot_out,
    int G,
    int K,
    float wht_scale
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kb = (blockIdx.x * 4 + warp) * 128;
    if (kb >= K) return;
    int row_g = blockIdx.y;
    int g = row_g % G;
    int base = kb + lane * 4;
    const half* x_src = x_in + (size_t)row_g * K;
    const half* suh = suh_ptrs[g];
    uint2 xq = *reinterpret_cast<const uint2*>(x_src + base);
    float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
    float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
    uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + base));
    float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
    float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
    float v0 = x01.x * s01.x, v1 = x01.y * s01.y, v2 = x23.x * s23.x, v3 = x23.y * s23.y;
    mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
    half2 h01 = __float22half2_rn(make_float2(v0, v1));
    half2 h23 = __float22half2_rn(make_float2(v2, v3));
    uint2 oq;
    oq.x = *reinterpret_cast<const uint32_t*>(&h01);
    oq.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(x_rot_out + (size_t)row_g * K + base) = oq;
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_batched_group_mma_m64_prerot_k(
    const half* __restrict__ x_rot,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const half* const* __restrict__ svh_ptrs,
    const half* __restrict__ next_suh,
    half* __restrict__ y_out,
    float* __restrict__ z_f32,
    int M,
    int G,
    int K,
    int N,
    int split_k,
    float wht_scale,
    int slice_stride
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int g = blockIdx.y % G;
    int mb = blockIdx.y / G;
    int m0 = mb * 64;
    int m_len = M - m0;
    if (m_len <= 0) return;
    if (m_len > 64) m_len = 64;

    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_tile = blockIdx.x * 8 + warp;
    int sk = blockIdx.z;
    int N_tiles = N >> 4;
    int K_tiles = K >> 4;

    const uint16_t* trellis = trellis_ptrs[g];
    int kt_start = (K_tiles * sk) / split_k;
    int kt_end = (K_tiles * (sk + 1)) / split_k;

    __shared__ alignas(16) union {
        struct {
            uint32_t s_packed[2][8][PACKED_U32];
            half s_x[2][64][24];
        } k;
        float s_z[16][128];
    } smem;

    float c0[4][4];
    float c1[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            c0[r][j] = 0.0f;
            c1[r][j] = 0.0f;
        }
    }

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;
    int ld_row = t >> 2;
    int ld_col = (t & 3) * 4;

    if (kt_start < kt_end) {
        int kb0 = kt_start * 16;
        if (ld_row < m_len) {
            const half* x_src = x_rot + (size_t)((m0 + ld_row) * G + g) * K + kb0 + ld_col;
            *reinterpret_cast<uint2*>(&smem.k.s_x[0][ld_row][ld_col]) = *reinterpret_cast<const uint2*>(x_src);
        } else {
            *reinterpret_cast<uint2*>(&smem.k.s_x[0][ld_row][ld_col]) = make_uint2(0u, 0u);
        }
        if (n_tile < N_tiles && lane < PACKED_U4) {
            const uint4* g0 = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt_start) * 8 + warp) * PACKED_U16);
            reinterpret_cast<uint4*>(smem.k.s_packed[0][warp])[lane] = mma_ld_trel_u4(g0 + lane);
        }
        __syncthreads();
        for (int kt = kt_start; kt < kt_end; ++kt) {
            int cur = (kt - kt_start) & 1;
            int nxt = cur ^ 1;
            uint2 next_x = make_uint2(0u, 0u);
            uint4 next_g;
            if (kt + 1 < kt_end) {
                int kbn = (kt + 1) * 16;
                if (ld_row < m_len) {
                    const half* x_src = x_rot + (size_t)((m0 + ld_row) * G + g) * K + kbn + ld_col;
                    next_x = *reinterpret_cast<const uint2*>(x_src);
                }
                if (n_tile < N_tiles && lane < PACKED_U4) {
                    const uint4* gn = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + (kt + 1)) * 8 + warp) * PACKED_U16);
                    next_g = mma_ld_trel_u4(gn + lane);
                }
            }
            if (n_tile < N_tiles) {
                uint32_t b00, b01, b10, b11;
                mma_dq8_mul1<HALVES, CB>(smem.k.s_packed[cur][warp], lane * 8, b00, b01, b10, b11);

                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r * 16 >= m_len) break;
                    int r0 = r * 16 + group_id;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][k_off0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][k_off1]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][k_off0]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][k_off1]);
                    mma_m16n8k16_f32(c0[r][0], c0[r][1], c0[r][2], c0[r][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32(c1[r][0], c1[r][1], c1[r][2], c1[r][3], a0, a1, a2, a3, b10, b11);
                }
            }
            if (kt + 1 < kt_end) {
                *reinterpret_cast<uint2*>(&smem.k.s_x[nxt][ld_row][ld_col]) = next_x;
                if (n_tile < N_tiles && lane < PACKED_U4) {
                    reinterpret_cast<uint4*>(smem.k.s_packed[nxt][warp])[lane] = next_g;
                }
            }
            __syncthreads();
        }
    }

    if (split_k == 1 && y_out != nullptr) {
        int col = blockIdx.x * 128 + lane * 4;
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(svh_ptrs[g] + col));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        int w_col = warp * 16 + tid_in_grp * 2;
        for (int r = 0; r < 4; ++r) {
            if (r * 16 >= m_len) break;
            smem.s_z[group_id][w_col + 0] = c0[r][0]; smem.s_z[group_id][w_col + 1] = c0[r][1];
            smem.s_z[group_id][w_col + 8] = c1[r][0]; smem.s_z[group_id][w_col + 9] = c1[r][1];
            smem.s_z[group_id + 8][w_col + 0] = c0[r][2]; smem.s_z[group_id + 8][w_col + 1] = c0[r][3];
            smem.s_z[group_id + 8][w_col + 8] = c1[r][2]; smem.s_z[group_id + 8][w_col + 9] = c1[r][3];
            __syncthreads();
            const half* nsuh = next_suh ? (next_suh + (size_t)g * N) : nullptr;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int lr = warp + sub * 8;
                int row = r * 16 + lr;
                if (row < m_len) {
                    float4 zv = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
                    mma_finish_epilogue_f16(zv.x, zv.y, zv.z, zv.w, lane, wht_scale, s01.x, s01.y, s23.x, s23.y, nullptr, nsuh, y_out, (size_t)((m0 + row) * G + g) * N + col, col, 0.0f, 0, 65504.0f);
                }
            }
            __syncthreads();
        }
        return;
    }

    if (n_tile >= N_tiles) return;
    int col_base = n_tile * 16 + tid_in_grp * 2;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int r0 = r * 16 + group_id;
        int r1 = r0 + 8;
        if (r0 < m_len) mma_store_z_row(z_f32, (size_t)((m0 + r0) * G + g), N, col_base, sk, split_k, slice_stride, c0[r][0], c0[r][1], c1[r][0], c1[r][1]);
        if (r1 < m_len) mma_store_z_row(z_f32, (size_t)((m0 + r1) * G + g), N, col_base, sk, split_k, slice_stride, c0[r][2], c0[r][3], c1[r][2], c1[r][3]);
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_batched_group_mma_m64_mul1_k(
    const half* __restrict__ x_in,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const half* const* __restrict__ suh_ptrs,
    float* __restrict__ z_f32,
    int M,
    int G,
    int K,
    int N,
    int split_k,
    float wht_scale,
    int slice_stride
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    int g = blockIdx.y % G;
    int mb = blockIdx.y / G;
    int m0 = mb * 64;
    int m_len = M - m0;
    if (m_len <= 0) return;
    if (m_len > 64) m_len = 64;

    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_tile = blockIdx.x * 8 + warp;
    int sk = blockIdx.z;
    int N_tiles = N >> 4;

    const uint16_t* trellis = trellis_ptrs[g];
    const half* suh = suh_ptrs[g];

    int K_blocks128 = K >> 7;
    int kb_start = (K_blocks128 * sk) / split_k;
    int kb_end = (K_blocks128 * (sk + 1)) / split_k;

    __shared__ alignas(16) uint32_t s_packed[8][PACKED_U32];
    __shared__ alignas(16) half s_x128[64][128];

    float c0[4][4];
    float c1[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            c0[r][j] = 0.0f;
            c1[r][j] = 0.0f;
        }
    }

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;

    for (int kb_idx = kb_start; kb_idx < kb_end; ++kb_idx) {
        int kb = kb_idx * 128;
        int base = kb + lane * 4;
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + base));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        for (int r = warp; r < m_len; r += 8) {
            const half* x_src = x_in + (size_t)((m0 + r) * G + g) * K;
            uint2 xq = *reinterpret_cast<const uint2*>(x_src + base);
            float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            float v0 = x01.x * s01.x, v1 = x01.y * s01.y, v2 = x23.x * s23.x, v3 = x23.y * s23.y;
            mma_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
            half2 h01 = __float22half2_rn(make_float2(v0, v1));
            half2 h23 = __float22half2_rn(make_float2(v2, v3));
            *reinterpret_cast<uint2*>(&s_x128[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
        __syncthreads();

        if (n_tile < N_tiles) {
            int K_tiles = K >> 4;
            int kt0 = kb >> 4;
            constexpr int PACKED_U4 = HALVES;
            uint4* s_u4 = reinterpret_cast<uint4*>(s_packed[warp]);
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                int kt = kt0 + sub;
                const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt) * 8 + warp) * PACKED_U16);
                if (lane < PACKED_U4) s_u4[lane] = mma_ld_trel_u4(g_u4 + lane);
                __syncwarp();
                uint32_t b00, b01, b10, b11;
                mma_dq8_mul1<HALVES, CB>(s_packed[warp], lane * 8, b00, b01, b10, b11);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r * 16 >= m_len) break;
                    int r0 = r * 16 + group_id;
                    int r1 = r0 + 8;
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    if (r0 < m_len) {
                        const half* p0 = &s_x128[r0][sub * 16];
                        a0 = *reinterpret_cast<const uint32_t*>(p0 + k_off0);
                        a2 = *reinterpret_cast<const uint32_t*>(p0 + k_off1);
                    }
                    if (r1 < m_len) {
                        const half* p1 = &s_x128[r1][sub * 16];
                        a1 = *reinterpret_cast<const uint32_t*>(p1 + k_off0);
                        a3 = *reinterpret_cast<const uint32_t*>(p1 + k_off1);
                    }
                    mma_m16n8k16_f32(c0[r][0], c0[r][1], c0[r][2], c0[r][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32(c1[r][0], c1[r][1], c1[r][2], c1[r][3], a0, a1, a2, a3, b10, b11);
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    if (n_tile >= N_tiles) return;
    int col_base = n_tile * 16 + tid_in_grp * 2;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int r0 = r * 16 + group_id;
        int r1 = r0 + 8;
        if (r0 < m_len) mma_store_z_row(z_f32, (size_t)((m0 + r0) * G + g), N, col_base, sk, split_k, slice_stride, c0[r][0], c0[r][1], c1[r][0], c1[r][1]);
        if (r1 < m_len) mma_store_z_row(z_f32, (size_t)((m0 + r1) * G + g), N, col_base, sk, split_k, slice_stride, c0[r][2], c0[r][3], c1[r][2], c1[r][3]);
    }
}

__global__ void batched_group_wht128_post_f32_to_f16_k(
    const float* __restrict__ z_f32,
    const half* const* __restrict__ svh_ptrs,
    const half* __restrict__ next_suh,
    half* __restrict__ y_out,
    int G,
    int N,
    float wht_scale,
    int num_slices,
    int slice_stride
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int block_idx = blockIdx.x * 4 + warp;
    if (block_idx * 128 >= N) return;
    int row_g = blockIdx.y;
    int g = row_g % G;
    int base = block_idx * 128 + lane * 4;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (num_slices > 1) {
        for (int sk = 0; sk < num_slices; ++sk) {
            float4 zv = *reinterpret_cast<const float4*>(z_f32 + ((size_t)sk * slice_stride + row_g) * N + base);
            v0 += zv.x; v1 += zv.y; v2 += zv.z; v3 += zv.w;
        }
    } else {
        float4 zv = *reinterpret_cast<const float4*>(z_f32 + (size_t)row_g * N + base);
        v0 = zv.x; v1 = zv.y; v2 = zv.z; v3 = zv.w;
    }
    uint2 sq = __ldg(reinterpret_cast<const uint2*>(svh_ptrs[g] + base));
    float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
    float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
    const half* nsuh = next_suh ? (next_suh + (size_t)g * N) : nullptr;
    mma_finish_epilogue_f16(v0, v1, v2, v3, lane, wht_scale, s01.x, s01.y, s23.x, s23.y, nullptr, nsuh, y_out, (size_t)row_g * N + base, base, 0.0f, 0, 65504.0f);
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_mma_m16_sparse_nblks_k(
    const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    half* __restrict__ y_out,
    const int* __restrict__ active_nblks,
    const int* __restrict__ d_n_act,
    int M,
    int K,
    int N,
    float wht_scale
) {
    if ((int)blockIdx.x >= d_n_act[0]) return;
    constexpr int ROW_U4 = 8 * HALVES;
    constexpr int CHUNK_KT = (HALVES <= 10) ? 4 : 2;
    constexpr int TOTAL_U4 = CHUNK_KT * ROW_U4;
    constexpr int XK = CHUNK_KT * 16;
    constexpr int XU4_ROW = XK >> 3;
    constexpr int TOTAL_XU4 = 16 * XU4_ROW;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int n_blk = active_nblks[blockIdx.x];
    int m_base = blockIdx.y * 16;
    int K_tiles = K >> 4;
    int N_tiles = N >> 4;
    if (m_base >= M) return;

    __shared__ alignas(16) union {
        struct {
            uint4 s_p[2][CHUNK_KT][ROW_U4];
            half s_x[2][16][XK + 8];
        } k;
        float s_z[16][128];
    } smem;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;
    int m0 = m_base + group_id;
    int m1 = m_base + group_id + 8;
    int k_off0 = tid_in_grp * 2;
    int k_off1 = k_off0 + 8;

    const uint4* w_blk_base = reinterpret_cast<const uint4*>(trellis) + (size_t)n_blk * K_tiles * ROW_U4;
    auto load_chunk = [&](int kt0, int buf) {
        const uint4* wp = w_blk_base + (size_t)kt0 * ROW_U4;
        uint4* sp = &smem.k.s_p[buf][0][0];
        #pragma unroll
        for (int idx = t; idx < TOTAL_U4; idx += 256) {
            mma_cp_async_16(sp + idx, wp + idx);
        }
        if (t < TOTAL_XU4) {
            int xr = t / XU4_ROW;
            int xc = (t - xr * XU4_ROW) * 8;
            int mr = m_base + xr;
            if (mr < M) {
                mma_cp_async_16(&smem.k.s_x[buf][xr][xc], x_rot + (size_t)mr * K + kt0 * 16 + xc);
            } else {
                *reinterpret_cast<uint4*>(&smem.k.s_x[buf][xr][xc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        mma_cp_async_commit();
    };

    int n_chunks = K_tiles / CHUNK_KT;
    if (n_blk * 8 + 8 <= N_tiles && n_chunks > 0) {
        load_chunk(0, 0);
        mma_cp_async_wait0();
        __syncthreads();
        for (int ch = 0; ch < n_chunks; ++ch) {
            int cur = ch & 1;
            int nxt = cur ^ 1;
            if (ch + 1 < n_chunks) {
                load_chunk((ch + 1) * CHUNK_KT, nxt);
            }
            #pragma unroll
            for (int sub = 0; sub < CHUNK_KT; ++sub) {
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(&smem.k.s_p[cur][sub][warp * HALVES]);
                uint32_t b00, b01, b10, b11;
                mma_dq8_mul1<HALVES, CB>(wp, lane * 8, b00, b01, b10, b11);
                const half* r0 = &smem.k.s_x[cur][group_id][sub * 16];
                const half* r1 = &smem.k.s_x[cur][group_id + 8][sub * 16];
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(r0 + k_off0);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(r0 + k_off1);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(r1 + k_off0);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(r1 + k_off1);
                mma_m16n8k16_f32(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
            }
            if (ch + 1 < n_chunks) {
                mma_cp_async_wait0();
                __syncthreads();
            }
        }
    }
    __syncthreads();
    int wcol = warp * 16 + tid_in_grp * 2;
    if (m0 < M) {
        smem.s_z[group_id][wcol] = c00;
        smem.s_z[group_id][wcol + 1] = c01;
        smem.s_z[group_id][wcol + 8] = c10;
        smem.s_z[group_id][wcol + 9] = c11;
    }
    if (m1 < M) {
        smem.s_z[group_id + 8][wcol] = c02;
        smem.s_z[group_id + 8][wcol + 1] = c03;
        smem.s_z[group_id + 8][wcol + 8] = c12;
        smem.s_z[group_id + 8][wcol + 9] = c13;
    }
    __syncthreads();
    int col = n_blk * 128 + lane * 4;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(svh + col));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        sv0 = s01.x; sv1 = s01.y; sv2 = s23.x; sv3 = s23.y;
    }
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int lr = warp + sub * 8;
        int mr = m_base + lr;
        if (mr < M) {
            float4 zv = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
            mma_finish_epilogue_f16(zv.x, zv.y, zv.z, zv.w, lane, wht_scale, sv0, sv1, sv2, sv3, nullptr, nullptr, y_out, (size_t)mr * N + col, col, 0.0f, 0, 65000.0f);
        }
    }
}

static int* g_moe_meta = nullptr;
static constexpr size_t MMA_SLICE_CAP = 8388608;
static int g_moe_fp8_enabled = -1;

static int moe_fp8_enabled() {
    if (g_moe_fp8_enabled < 0) {
        const char* env = getenv("RAD_NO_FP8_PREFILL");
        const char* env2 = getenv("RAD_NO_MOE_FP8");
        g_moe_fp8_enabled = ((env && env[0] == '1') || (env2 && env2[0] == '1')) ? 0 : 1;
    }
    return g_moe_fp8_enabled;
}

extern "C" {

void rad_cuda_moe_init_meta(void) {
    if (!g_moe_meta) {
        cudaMalloc(&g_moe_meta, 262144 * sizeof(int));
    }
}

static void exl3_moe_mma_f16_impl(
    const half* x_in,
    const uint16_t* const* trellis_ptrs,
    const half* const* suh_ptrs,
    const half* const* svh_ptrs,
    const half* const* next_suh_ptrs,
    const int* expert_ids,
    float* z_scratch_f32,
    const half* gate_in,
    half* y_out,
    half* x_rot_scratch,
    const float* topk_weights,
    int top_k,
    int M,
    int K,
    int N,
    int bits,
    float wht_scale,
    float swiglu_limit,
    int x_per_expert,
    int expert_start,
    int n_local_experts,
    int reuse_groups,
    cudaStream_t stream
) {
    int n_blocks = N / 128;
    int pairs = M * top_k;
    if (M >= 1 && pairs <= 65536 && n_local_experts <= 512) {
        if (!g_moe_meta) {
            cudaMalloc(&g_moe_meta, 262144 * sizeof(int));
        }
        int local_pairs = (expert_start == 0 && (n_local_experts == 384 || n_local_experts == 128)) ? pairs : (pairs / 2);
        int est_active = (local_pairs < n_local_experts) ? local_pairs : n_local_experts;
        if (est_active < 1) est_active = 1;
        int split_k = (n_blocks * est_active < 64) ? 4 : ((n_blocks * est_active < 128) ? 2 : 1);
        if (K / 128 < split_k) split_k = K / 128;
        if (split_k < 1) split_k = 1;
        int use_m64 = (M >= 128 && x_rot_scratch != nullptr);
        int can_fp8 = use_m64 && moe_fp8_enabled() && split_k == 1 && (K % 128) == 0 && K <= 8192 && x_rot_scratch != x_in;
        int use_m96 = can_fp8 && M >= 3072;
        int gcap = use_m96 ? 96 : (use_m64 ? 64 : 16);
        int* d_sorted = g_moe_meta;
        int* d_eids = g_moe_meta + 65536;
        int* d_offs = g_moe_meta + 131072;
        int* d_lens = g_moe_meta + 196608;
        int* d_ng = g_moe_meta + 262142;
        if (!reuse_groups) {
            moe_build_groups_k<<<1, 256, 0, stream>>>(
                expert_ids, pairs, expert_start, n_local_experts, gcap,
                d_sorted, d_eids, d_offs, d_lens, d_ng
            );
        }
        int max_groups = (pairs < n_local_experts + (pairs / gcap) + 1) ? pairs : (n_local_experts + (pairs / gcap) + 1);
        int slice_stride = (split_k > 1 && (size_t)split_k * pairs * N <= MMA_SLICE_CAP) ? pairs : 0;
        if (split_k > 1 && slice_stride == 0) {
            cudaMemsetAsync(z_scratch_f32, 0, (size_t)pairs * N * sizeof(float), stream);
        }
#define EXL3_DISPATCH_BITS(FN, GRID, ...) \
    switch (bits) { \
        case 2: FN<4, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 3: FN<6, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 4: FN<8, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 5: FN<10, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 6: FN<12, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 8: FN<16, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 105: FN<5, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 107: FN<7, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 109: FN<9, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 204: FN<4, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 205: FN<5, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 206: FN<6, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 207: FN<7, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 208: FN<8, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 209: FN<9, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 212: FN<12, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 216: FN<16, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
    }

        dim3 grid(n_blocks, max_groups, split_k);
        half* fused_y = (split_k == 1) ? y_out : nullptr;
        if (use_m64) {
            if (can_fp8) {
                uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(x_rot_scratch);
                size_t fp8_bytes = ((size_t)pairs * K + 255u) & ~(size_t)255u;
                float* x_scale = reinterpret_cast<float*>(x_fp8 + fp8_bytes);
                int x_already_sorted = (suh_ptrs == nullptr && x_per_expert) ? 1 : 0;
                int y_is_sorted = (!x_per_expert) ? 1 : 0;
                size_t smem_row = x_already_sorted ? 0 : ((size_t)K * sizeof(half));
                moe_wht128_pre_mul_sorted_fp8_k<<<pairs, 256, smem_row, stream>>>(
                    x_in, suh_ptrs, expert_ids, d_sorted, d_ng, x_fp8, x_scale, top_k, K, wht_scale, x_already_sorted, expert_start
                );
                if (use_m96) {
                    EXL3_DISPATCH_BITS(exl3_moe_mma_grouped_m96_fp8_k, grid, x_fp8, x_scale, trellis_ptrs, svh_ptrs, next_suh_ptrs, gate_in, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit, y_is_sorted, topk_weights, top_k);
                } else {
                    EXL3_DISPATCH_BITS(exl3_moe_mma_grouped_m64_fp8_k, grid, x_fp8, x_scale, trellis_ptrs, svh_ptrs, next_suh_ptrs, gate_in, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit, y_is_sorted, topk_weights, top_k);
                }
                return;
            }
            int x_is_sorted = 0;
            const half* x_kern = x_in;
            if (suh_ptrs != nullptr) {
                dim3 pre_grid((K / 128 + 3) / 4, pairs);
                moe_wht128_pre_mul_sorted_f16_k<<<pre_grid, 128, 0, stream>>>(
                    x_in, suh_ptrs, expert_ids, d_sorted, d_ng, x_rot_scratch, top_k, K, wht_scale, x_per_expert, expert_start
                );
                x_is_sorted = 1;
                x_kern = x_rot_scratch;
            } else if (x_per_expert && split_k == 1) {
                x_is_sorted = 1;
            }
            int y_is_sorted = (split_k == 1 && !x_per_expert) ? 1 : 0;
            EXL3_DISPATCH_BITS(exl3_moe_mma_grouped_m64_prerot_k, grid, x_kern, trellis_ptrs, svh_ptrs, next_suh_ptrs, gate_in, fused_y, d_sorted, d_eids, d_offs, d_lens, d_ng, z_scratch_f32, K, N, split_k, wht_scale, swiglu_limit, x_is_sorted, y_is_sorted, slice_stride);
            if (split_k == 1) return;
        } else {
            EXL3_DISPATCH_BITS(exl3_moe_mma_grouped_m16_mul1_k, grid, x_in, trellis_ptrs, suh_ptrs, svh_ptrs, next_suh_ptrs, gate_in, fused_y, d_sorted, d_eids, d_offs, d_lens, d_ng, z_scratch_f32, top_k, K, N, split_k, wht_scale, swiglu_limit, x_per_expert, slice_stride);
            if (split_k == 1) return;
        }
        dim3 post_grid((n_blocks + 3) / 4, pairs);
        moe_wht128_post_f32_to_f16_k<<<post_grid, 128, 0, stream>>>(z_scratch_f32, svh_ptrs, next_suh_ptrs, expert_ids, gate_in, y_out, N, wht_scale, swiglu_limit, expert_start, n_local_experts, slice_stride ? split_k : 1, slice_stride);
        return;
    }
    int split_k = (n_blocks * pairs < 128) ? 4 : ((n_blocks * pairs < 256) ? 2 : 1);
    if (K / 128 < split_k) split_k = K / 128;
    if (split_k < 1) split_k = 1;
    int slice_stride = (split_k > 1 && (size_t)split_k * pairs * N <= MMA_SLICE_CAP) ? pairs : 0;
    if (split_k > 1 && slice_stride == 0) {
        cudaMemsetAsync(z_scratch_f32, 0, (size_t)pairs * N * sizeof(float), stream);
    }
    dim3 grid(n_blocks, pairs, split_k);
    half* fused_y = (split_k == 1) ? y_out : nullptr;
    EXL3_DISPATCH_BITS(exl3_moe_mma_m16_mul1_k, grid, x_in, trellis_ptrs, suh_ptrs, svh_ptrs, next_suh_ptrs, gate_in, fused_y, expert_ids, z_scratch_f32, top_k, K, N, split_k, wht_scale, swiglu_limit, x_per_expert, expert_start, n_local_experts, slice_stride);
    if (split_k == 1) return;
    dim3 post_grid((n_blocks + 3) / 4, pairs);
    moe_wht128_post_f32_to_f16_k<<<post_grid, 128, 0, stream>>>(z_scratch_f32, svh_ptrs, next_suh_ptrs, expert_ids, gate_in, y_out, N, wht_scale, swiglu_limit, expert_start, n_local_experts, slice_stride ? split_k : 1, slice_stride);
}

void rad_cuda_exl3_moe_mma_f16(
    const half* x_in,
    const uint16_t* const* trellis_ptrs,
    const half* const* suh_ptrs,
    const half* const* svh_ptrs,
    const half* const* next_suh_ptrs,
    const int* expert_ids,
    float* z_scratch_f32,
    const half* gate_in,
    half* y_out,
    half* x_rot_scratch,
    int top_k,
    int M,
    int K,
    int N,
    int bits,
    float wht_scale,
    float swiglu_limit,
    int x_per_expert,
    int expert_start,
    int n_local_experts,
    int reuse_groups,
    cudaStream_t stream
) {
    exl3_moe_mma_f16_impl(
        x_in, trellis_ptrs, suh_ptrs, svh_ptrs, next_suh_ptrs, expert_ids,
        z_scratch_f32, gate_in, y_out, x_rot_scratch, nullptr, top_k, M, K, N,
        bits, wht_scale, swiglu_limit, x_per_expert, expert_start, n_local_experts, reuse_groups, stream
    );
}

void rad_cuda_exl3_moe_mma_w2_accum_f16(
    const half* x_in,
    const uint16_t* const* trellis_ptrs,
    const half* const* svh_ptrs,
    const int* expert_ids,
    const float* topk_weights,
    float* z_scratch_f32,
    half* y_accum,
    half* x_rot_scratch,
    int top_k,
    int M,
    int K,
    int N,
    int bits,
    float wht_scale,
    int expert_start,
    int n_local_experts,
    int reuse_groups,
    cudaStream_t stream
) {
    exl3_moe_mma_f16_impl(
        x_in, trellis_ptrs, nullptr, svh_ptrs, nullptr, expert_ids,
        z_scratch_f32, nullptr, y_accum, x_rot_scratch, topk_weights, top_k, M, K, N,
        bits, wht_scale, 0.0f, 1, expert_start, n_local_experts, reuse_groups, stream
    );
}

void rad_cuda_exl3_moe_mma_w13_f16(
    const half* x_in,
    const uint16_t* const* w1_trellis_ptrs,
    const half* const* w1_suh_ptrs,
    const half* const* w1_svh_ptrs,
    const uint16_t* const* w3_trellis_ptrs,
    const half* const* w3_suh_ptrs,
    const half* const* w3_svh_ptrs,
    const half* const* next_suh_ptrs,
    const int* expert_ids,
    float* z_scratch_f32,
    half* gate_scratch,
    half* y_out,
    half* x_rot_scratch,
    int top_k,
    int M,
    int K,
    int N,
    int bits1,
    int bits3,
    float wht_scale,
    float swiglu_limit,
    int expert_start,
    int n_local_experts,
    cudaStream_t stream
) {
    int n_blocks = N / 128;
    int pairs = M * top_k;
    int fused_ok = (M >= 1 && M < 128 && pairs <= 65536 && n_local_experts <= 512 && bits1 == bits3 &&
        (bits1 == 2 || bits1 == 3 || bits1 == 4 || bits1 == 5 || bits1 == 105 || bits1 == 107 || bits1 == 109 || bits1 == 204 || bits1 == 205 || bits1 == 206 || bits1 == 207 || bits1 == 208 || bits1 == 209));
    if (fused_ok) {
        if (!g_moe_meta) {
            cudaMalloc(&g_moe_meta, 262144 * sizeof(int));
        }
        int gcap = 16;
        int* d_sorted = g_moe_meta;
        int* d_eids = g_moe_meta + 65536;
        int* d_offs = g_moe_meta + 131072;
        int* d_lens = g_moe_meta + 196608;
        int* d_ng = g_moe_meta + 262142;
        moe_build_groups_k<<<1, 256, 0, stream>>>(
            expert_ids, pairs, expert_start, n_local_experts, gcap,
            d_sorted, d_eids, d_offs, d_lens, d_ng
        );
        int max_groups = (pairs < n_local_experts + (pairs / gcap) + 1) ? pairs : (n_local_experts + (pairs / gcap) + 1);
        dim3 grid(n_blocks, max_groups, 1);
        int prerot_ok = (M >= 2 && x_rot_scratch != nullptr && w1_suh_ptrs != nullptr && w3_suh_ptrs != nullptr && (K % 128) == 0 && (size_t)2 * pairs * K <= (size_t)4352 * 6 * 5120 &&
            (bits1 == 2 || bits1 == 3 || bits1 == 4 || bits1 == 105 || bits1 == 107 || bits1 == 204 || bits1 == 205 || bits1 == 206 || bits1 == 207 || bits1 == 208));
        if (prerot_ok) {
            half* x_rot1 = x_rot_scratch;
            half* x_rot3 = x_rot_scratch + (size_t)pairs * K;
            dim3 pgrid((K / 128 + 3) / 4, pairs);
            moe_paired_wht128_w13_k<<<pgrid, 128, 0, stream>>>(
                x_in, w1_suh_ptrs, w3_suh_ptrs, expert_ids, d_sorted, d_ng, x_rot1, x_rot3, top_k, K, wht_scale, expert_start
            );
            switch (bits1) {
                case 2: exl3_moe_mma_w13_grouped_m16_prerot_k<4, 0><<<grid, 256, 0, stream>>>(x_rot1, x_rot3, w1_trellis_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit); return;
                case 3: exl3_moe_mma_w13_grouped_m16_prerot_k<6, 0><<<grid, 256, 0, stream>>>(x_rot1, x_rot3, w1_trellis_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit); return;
                case 4: exl3_moe_mma_w13_grouped_m16_prerot_k<8, 0><<<grid, 256, 0, stream>>>(x_rot1, x_rot3, w1_trellis_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit); return;
                case 105: exl3_moe_mma_w13_grouped_m16_prerot_k<5, 0><<<grid, 256, 0, stream>>>(x_rot1, x_rot3, w1_trellis_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit); return;
                case 107: exl3_moe_mma_w13_grouped_m16_prerot_k<7, 0><<<grid, 256, 0, stream>>>(x_rot1, x_rot3, w1_trellis_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit); return;
                case 204: exl3_moe_mma_w13_grouped_m16_prerot_k<4, 1><<<grid, 256, 0, stream>>>(x_rot1, x_rot3, w1_trellis_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit); return;
                case 205: exl3_moe_mma_w13_grouped_m16_prerot_k<5, 1><<<grid, 256, 0, stream>>>(x_rot1, x_rot3, w1_trellis_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit); return;
                case 206: exl3_moe_mma_w13_grouped_m16_prerot_k<6, 1><<<grid, 256, 0, stream>>>(x_rot1, x_rot3, w1_trellis_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit); return;
                case 207: exl3_moe_mma_w13_grouped_m16_prerot_k<7, 1><<<grid, 256, 0, stream>>>(x_rot1, x_rot3, w1_trellis_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit); return;
                case 208: exl3_moe_mma_w13_grouped_m16_prerot_k<8, 1><<<grid, 256, 0, stream>>>(x_rot1, x_rot3, w1_trellis_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, K, N, wht_scale, swiglu_limit); return;
            }
        }
        switch (bits1) {
            case 2: exl3_moe_mma_w13_grouped_m16_k<4, 0><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 3: exl3_moe_mma_w13_grouped_m16_k<6, 0><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 4: exl3_moe_mma_w13_grouped_m16_k<8, 0><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 5: exl3_moe_mma_w13_grouped_m16_k<10, 0><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 105: exl3_moe_mma_w13_grouped_m16_k<5, 0><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 107: exl3_moe_mma_w13_grouped_m16_k<7, 0><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 109: exl3_moe_mma_w13_grouped_m16_k<9, 0><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 204: exl3_moe_mma_w13_grouped_m16_k<4, 1><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 205: exl3_moe_mma_w13_grouped_m16_k<5, 1><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 206: exl3_moe_mma_w13_grouped_m16_k<6, 1><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 207: exl3_moe_mma_w13_grouped_m16_k<7, 1><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 208: exl3_moe_mma_w13_grouped_m16_k<8, 1><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
            case 209: exl3_moe_mma_w13_grouped_m16_k<9, 1><<<grid, 256, 0, stream>>>(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, y_out, d_sorted, d_eids, d_offs, d_lens, d_ng, top_k, K, N, wht_scale, swiglu_limit); return;
        }
    }
    rad_cuda_exl3_moe_mma_f16(x_in, w1_trellis_ptrs, w1_suh_ptrs, w1_svh_ptrs, nullptr, expert_ids, z_scratch_f32, nullptr, gate_scratch, x_rot_scratch, top_k, M, K, N, bits1, wht_scale, swiglu_limit, 0, expert_start, n_local_experts, 0, stream);
    rad_cuda_exl3_moe_mma_f16(x_in, w3_trellis_ptrs, w3_suh_ptrs, w3_svh_ptrs, next_suh_ptrs, expert_ids, z_scratch_f32, gate_scratch, y_out, x_rot_scratch, top_k, M, K, N, bits3, wht_scale, swiglu_limit, 0, expert_start, n_local_experts, 1, stream);
}

void rad_cuda_exl3_batched_group_mma_f16(
    const half* x_in,
    const uint16_t* const* trellis_ptrs,
    const half* const* suh_ptrs,
    const half* const* svh_ptrs,
    const half* next_suh,
    float* z_scratch_f32,
    half* y_out,
    half* x_rot_scratch,
    int M,
    int G,
    int K,
    int N,
    int bits,
    float wht_scale,
    cudaStream_t stream
) {
    int n_blocks = N / 128;
    int use_m64 = (M >= 33);
    int m_blocks = use_m64 ? ((M + 63) / 64) : ((M + 15) / 16);
    int total_blocks = n_blocks * m_blocks * G;
    int split_k = use_m64
        ? ((total_blocks >= 48) ? 1 : (48 / total_blocks))
        : ((total_blocks >= 48) ? 1 : (96 / total_blocks));
    int max_sk = K / 128;
    if (split_k > max_sk) split_k = max_sk;
    if (split_k < 1) split_k = 1;
    int rows = M * G;
    int slice_stride = (split_k > 1 && (size_t)split_k * rows * N <= MMA_SLICE_CAP) ? rows : 0;
    if (split_k > 1 && slice_stride == 0) {
        cudaMemsetAsync(z_scratch_f32, 0, (size_t)rows * N * sizeof(float), stream);
    }
    dim3 grid(n_blocks, m_blocks * G, split_k);
    half* fused_y = (split_k == 1) ? y_out : nullptr;
    if (use_m64 && M >= 256 && x_rot_scratch) {
        dim3 pre_grid((K / 128 + 3) / 4, rows);
        batched_group_wht128_pre_mul_f16_k<<<pre_grid, 128, 0, stream>>>(
            x_in, suh_ptrs, x_rot_scratch, G, K, wht_scale
        );
        EXL3_DISPATCH_BITS(exl3_batched_group_mma_m64_prerot_k, grid, x_rot_scratch, trellis_ptrs, svh_ptrs, next_suh, fused_y, z_scratch_f32, M, G, K, N, split_k, wht_scale, slice_stride);
        if (split_k == 1) return;
    } else if (use_m64) {
        EXL3_DISPATCH_BITS(exl3_batched_group_mma_m64_mul1_k, grid, x_in, trellis_ptrs, suh_ptrs, z_scratch_f32, M, G, K, N, split_k, wht_scale, slice_stride);
    } else {
        EXL3_DISPATCH_BITS(exl3_batched_group_mma_m16_mul1_k, grid, x_in, trellis_ptrs, suh_ptrs, svh_ptrs, next_suh, fused_y, z_scratch_f32, M, G, K, N, split_k, wht_scale, slice_stride);
        if (split_k == 1) return;
    }
    dim3 post_grid((n_blocks + 3) / 4, rows);
    batched_group_wht128_post_f32_to_f16_k<<<post_grid, 128, 0, stream>>>(z_scratch_f32, svh_ptrs, next_suh, y_out, G, N, wht_scale, slice_stride ? split_k : 1, slice_stride);
}

void rad_cuda_exl3_mma_f16(
    const half* x_rot,
    const uint16_t* trellis,
    const half* svh,
    float* z_scratch_f32,
    half* y,
    int M,
    int K,
    int N,
    int bits,
    float wht_scale,
    int add_to_y,
    cudaStream_t stream
) {
    int n_blocks = N / 128;
    int use_m64 = (M >= 33);
    int m_blocks = use_m64 ? ((M + 63) / 64) : ((M + 15) / 16);
    int total_mn = n_blocks * m_blocks;
    int split_k = use_m64
        ? ((total_mn >= 48) ? 1 : (48 / total_mn))
        : ((total_mn >= 48) ? 1 : (96 / total_mn));
    int max_sk = K / 128;
    int cap_sk = (n_blocks == 4 && M <= 16) ? 12 : 16;
    if (split_k > max_sk) split_k = max_sk;
    if (split_k > cap_sk) split_k = cap_sk;
    if (split_k < 1) split_k = 1;
    int slice_stride = (split_k > 1 && (size_t)split_k * M * N <= MMA_SLICE_CAP) ? M : 0;
    if (split_k > 1 && slice_stride == 0) {
        cudaMemsetAsync(z_scratch_f32, 0, (size_t)M * N * sizeof(float), stream);
    }
    dim3 grid(n_blocks, m_blocks, split_k);
    half* fused_y = (split_k == 1) ? y : nullptr;
    if (use_m64) {
        EXL3_DISPATCH_BITS(exl3_mma_m64_mul1_k, grid, x_rot, trellis, svh, nullptr, nullptr, fused_y, z_scratch_f32, M, K, N, split_k, wht_scale, 0.0f, add_to_y, slice_stride);
    } else {
        EXL3_DISPATCH_BITS(exl3_mma_m16_mul1_k, grid, x_rot, trellis, svh, nullptr, nullptr, fused_y, z_scratch_f32, M, K, N, split_k, wht_scale, 0.0f, add_to_y, slice_stride);
    }
    if (split_k == 1) return;
    dim3 post_grid((n_blocks + 3) / 4, M);
    mma_wht128_post_f32_to_f16_k<<<post_grid, 128, 0, stream>>>(z_scratch_f32, svh, nullptr, nullptr, y, N, wht_scale, 0.0f, add_to_y, slice_stride ? split_k : 1, slice_stride);
}

void rad_cuda_exl3_mma_swiglu_f16(
    const half* x_rot,
    const uint16_t* trellis,
    const half* svh,
    float* z_scratch_f32,
    const half* gate_in,
    const half* next_suh,
    half* y,
    int M,
    int K,
    int N,
    int bits,
    float wht_scale,
    float swiglu_limit,
    cudaStream_t stream
) {
    int n_blocks = N / 128;
    int use_m64 = (M >= 33);
    int m_blocks = use_m64 ? ((M + 63) / 64) : ((M + 15) / 16);
    int total_mn = n_blocks * m_blocks;
    int split_k = use_m64
        ? ((total_mn >= 48) ? 1 : (48 / total_mn))
        : ((total_mn >= 48) ? 1 : (96 / total_mn));
    int max_sk = K / 128;
    int cap_sk = (n_blocks == 4 && M <= 16) ? 12 : 16;
    if (split_k > max_sk) split_k = max_sk;
    if (split_k > cap_sk) split_k = cap_sk;
    if (split_k < 1) split_k = 1;
    int slice_stride = (split_k > 1 && (size_t)split_k * M * N <= MMA_SLICE_CAP) ? M : 0;
    if (split_k > 1 && slice_stride == 0) {
        cudaMemsetAsync(z_scratch_f32, 0, (size_t)M * N * sizeof(float), stream);
    }
    dim3 grid(n_blocks, m_blocks, split_k);
    half* fused_y = (split_k == 1) ? y : nullptr;
    if (use_m64) {
        EXL3_DISPATCH_BITS(exl3_mma_m64_mul1_k, grid, x_rot, trellis, svh, gate_in, next_suh, fused_y, z_scratch_f32, M, K, N, split_k, wht_scale, swiglu_limit, 0, slice_stride);
    } else {
        EXL3_DISPATCH_BITS(exl3_mma_m16_mul1_k, grid, x_rot, trellis, svh, gate_in, next_suh, fused_y, z_scratch_f32, M, K, N, split_k, wht_scale, swiglu_limit, 0, slice_stride);
    }
    if (split_k == 1) return;
    dim3 post_grid((n_blocks + 3) / 4, M);
    mma_wht128_post_f32_to_f16_k<<<post_grid, 128, 0, stream>>>(z_scratch_f32, svh, gate_in, next_suh, y, N, wht_scale, swiglu_limit, 0, slice_stride ? split_k : 1, slice_stride);
}

void rad_cuda_exl3_mma_sparse_nblks_f16(
    const half* x_rot,
    const uint16_t* trellis,
    const half* svh,
    half* y_out,
    const int* active_nblks,
    const int* d_n_act,
    int M,
    int K,
    int N,
    int bits,
    float wht_scale,
    int max_act,
    cudaStream_t stream
) {
    dim3 grid(max_act, (M + 15) / 16, 1);
    EXL3_DISPATCH_BITS(exl3_mma_m16_sparse_nblks_k, grid, x_rot, trellis, svh, y_out, active_nblks, d_n_act, M, K, N, wht_scale);
}

}
