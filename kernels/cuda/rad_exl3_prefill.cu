#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

__device__ __forceinline__ uint4 pf_ld_trel_u4(const uint4* p) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t pf_fshift(uint32_t b, uint32_t a, int shift) {
    return (shift < 32) ? __funnelshift_r(b, a, shift) : (a >> (shift - 32));
}

__device__ __forceinline__ half2 pf_decode_mul1_2(uint32_t idx0, uint32_t idx1) {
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

__device__ __forceinline__ half2 pf_decode_mcg_2(uint32_t idx0, uint32_t idx1) {
    uint32_t x0 = idx0 * 0xCBAC1FEDu;
    uint32_t x1 = idx1 * 0xCBAC1FEDu;
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
    half2 h0 = *reinterpret_cast<const half2*>(&x0);
    half2 h1 = *reinterpret_cast<const half2*>(&x1);
    return __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
}

template <int CB>
__device__ __forceinline__ half2 pf_decode_2(uint32_t idx0, uint32_t idx1) {
    if constexpr (CB == 0) return pf_decode_mul1_2(idx0, idx1);
    else return pf_decode_mcg_2(idx0, idx1);
}

template <int BITS, int CB>
__device__ __forceinline__ void pf_dq4(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
    constexpr int WORDS = BITS * 8;
    int b0 = (t_offset + 257) * BITS - 16;
    int b2 = b0 + 3 * BITS + 16;
    int i0 = b0 >> 5;
    int i2 = (b2 - 1) >> 5;
    int s2 = ((i2 + 1) << 5) - b2;
    uint32_t a = ptr[(i0 >= WORDS) ? (i0 - WORDS) : i0];
    uint32_t b = ptr[(i2 >= WORDS) ? (i2 - WORDS) : i2];
    uint32_t w3 = pf_fshift(b, a, s2) & 0xffffu;
    uint32_t w2 = pf_fshift(b, a, s2 + BITS) & 0xffffu;
    uint32_t w1 = pf_fshift(b, a, s2 + BITS * 2) & 0xffffu;
    uint32_t w0 = pf_fshift(b, a, s2 + BITS * 3) & 0xffffu;
    out0 = pf_decode_2<CB>(w0, w1);
    out1 = pf_decode_2<CB>(w2, w3);
}

template <int HALVES, int CB>
__device__ __forceinline__ void pf_dq4_half(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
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
    out0 = pf_decode_2<CB>(w0, w1);
    out1 = pf_decode_2<CB>(w2, w3);
}

template <int BITS, int CB>
__device__ __forceinline__ void pf_dq2x2(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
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
        uint32_t w1 = pf_fshift(b, a, s2) & 0xffffu;
        uint32_t w0 = pf_fshift(b, a, s2 + BITS) & 0xffffu;
        half2 d = pf_decode_2<CB>(w0, w1);
        if (i == 0) out0 = d; else out1 = d;
    }
}

template <int CB>
__device__ __forceinline__ void pf_dq4_6bit(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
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
    out0 = pf_decode_2<CB>(w0, w1);
    out1 = pf_decode_2<CB>(w2, w3);
}

template <int HALVES, int CB>
__device__ __forceinline__ void pf_dq8(
    const uint32_t* ptr,
    int t_offset,
    uint32_t& b00,
    uint32_t& b01,
    uint32_t& b10,
    uint32_t& b11
) {
    half2 f0, f1, f2, f3;
    if constexpr ((HALVES & 1) == 1) {
        pf_dq4_half<HALVES, CB>(ptr, t_offset, f0, f1);
        pf_dq4_half<HALVES, CB>(ptr, t_offset + 4, f2, f3);
    } else if constexpr (HALVES <= 10) {
        pf_dq4<HALVES / 2, CB>(ptr, t_offset, f0, f1);
        pf_dq4<HALVES / 2, CB>(ptr, t_offset + 4, f2, f3);
    } else if constexpr (HALVES == 12) {
        pf_dq4_6bit<CB>(ptr, t_offset, f0, f1);
        pf_dq4_6bit<CB>(ptr, t_offset + 4, f2, f3);
    } else {
        pf_dq2x2<HALVES / 2, CB>(ptr, t_offset, f0, f1);
        pf_dq2x2<HALVES / 2, CB>(ptr, t_offset + 4, f2, f3);
    }
    b00 = *reinterpret_cast<const uint32_t*>(&f0);
    b01 = *reinterpret_cast<const uint32_t*>(&f1);
    b10 = *reinterpret_cast<const uint32_t*>(&f2);
    b11 = *reinterpret_cast<const uint32_t*>(&f3);
}

__device__ __forceinline__ uint16_t pf_h2_to_e4m3x2(half2 h) {
    return static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ void pf_wht128_f32(float& v0, float& v1, float& v2, float& v3, int lane, float scale) {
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
        v0 = p0 + sign * v0; v1 = p1 + sign * v1;
        v2 = p2 + sign * v2; v3 = p3 + sign * v3;
    }
    v0 *= scale; v1 *= scale; v2 *= scale; v3 *= scale;
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_dequant_raw_fp8_k(
    const uint16_t* __restrict__ trellis,
    uint8_t* __restrict__ w_fp8,
    int K,
    int N
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int K_tiles = K >> 4;
    int kb0 = blockIdx.y * 8;

    __shared__ alignas(16) uint32_t s_p[8][PACKED_U32];
    __shared__ alignas(16) uint8_t s_w[128][136];

    int gid = lane >> 2;
    int tid = lane & 3;
    half2 sc64 = __float2half2_rn(64.0f);
    for (int ks = 0; ks < 8; ++ks) {
        int kt = kb0 + ks;
        const uint4* g = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt) * 8 + warp) * PACKED_U16);
        if (lane < PACKED_U4) reinterpret_cast<uint4*>(s_p[warp])[lane] = pf_ld_trel_u4(g + lane);
        __syncwarp();
        uint32_t b00, b01, b10, b11;
        pf_dq8<HALVES, CB>(s_p[warp], lane * 8, b00, b01, b10, b11);
        half2 h00 = __hmul2(*reinterpret_cast<const half2*>(&b00), sc64);
        half2 h01 = __hmul2(*reinterpret_cast<const half2*>(&b01), sc64);
        half2 h10 = __hmul2(*reinterpret_cast<const half2*>(&b10), sc64);
        half2 h11 = __hmul2(*reinterpret_cast<const half2*>(&b11), sc64);
        int lr0 = warp * 16 + gid;
        int lr1 = lr0 + 8;
        int lc0 = ks * 16 + tid * 2;
        *reinterpret_cast<uint16_t*>(&s_w[lr0][lc0]) = pf_h2_to_e4m3x2(h00);
        *reinterpret_cast<uint16_t*>(&s_w[lr0][lc0 + 8]) = pf_h2_to_e4m3x2(h01);
        *reinterpret_cast<uint16_t*>(&s_w[lr1][lc0]) = pf_h2_to_e4m3x2(h10);
        *reinterpret_cast<uint16_t*>(&s_w[lr1][lc0 + 8]) = pf_h2_to_e4m3x2(h11);
        __syncwarp();
    }
    __syncthreads();

    int n0 = blockIdx.x * 128;
    int k0 = blockIdx.y * 128;
    for (int r = warp; r < 128; r += 8) {
        *reinterpret_cast<uint32_t*>(w_fp8 + (size_t)(n0 + r) * K + k0 + lane * 4) =
            *reinterpret_cast<const uint32_t*>(&s_w[r][lane * 4]);
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_dequant_raw_batched_fp8_k(
    const uint16_t* const* __restrict__ trellis_ptrs,
    uint8_t* __restrict__ w_fp8,
    int K,
    int N
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int g = blockIdx.z;
    const uint16_t* trellis = trellis_ptrs[g];
    uint8_t* wg_out = w_fp8 + (size_t)g * N * K;

    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int K_tiles = K >> 4;
    int kb0 = blockIdx.y * 8;

    __shared__ alignas(16) uint32_t s_p[8][PACKED_U32];
    __shared__ alignas(16) uint8_t s_w[128][136];

    int gid = lane >> 2;
    int tid = lane & 3;
    half2 sc64 = __float2half2_rn(64.0f);
    for (int ks = 0; ks < 8; ++ks) {
        int kt = kb0 + ks;
        const uint4* gp = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt) * 8 + warp) * PACKED_U16);
        if (lane < PACKED_U4) reinterpret_cast<uint4*>(s_p[warp])[lane] = pf_ld_trel_u4(gp + lane);
        __syncwarp();
        uint32_t b00, b01, b10, b11;
        pf_dq8<HALVES, CB>(s_p[warp], lane * 8, b00, b01, b10, b11);
        half2 h00 = __hmul2(*reinterpret_cast<const half2*>(&b00), sc64);
        half2 h01 = __hmul2(*reinterpret_cast<const half2*>(&b01), sc64);
        half2 h10 = __hmul2(*reinterpret_cast<const half2*>(&b10), sc64);
        half2 h11 = __hmul2(*reinterpret_cast<const half2*>(&b11), sc64);
        int lr0 = warp * 16 + gid;
        int lr1 = lr0 + 8;
        int lc0 = ks * 16 + tid * 2;
        *reinterpret_cast<uint16_t*>(&s_w[lr0][lc0]) = pf_h2_to_e4m3x2(h00);
        *reinterpret_cast<uint16_t*>(&s_w[lr0][lc0 + 8]) = pf_h2_to_e4m3x2(h01);
        *reinterpret_cast<uint16_t*>(&s_w[lr1][lc0]) = pf_h2_to_e4m3x2(h10);
        *reinterpret_cast<uint16_t*>(&s_w[lr1][lc0 + 8]) = pf_h2_to_e4m3x2(h11);
        __syncwarp();
    }
    __syncthreads();

    int n0 = blockIdx.x * 128;
    int k0 = blockIdx.y * 128;
    for (int r = warp; r < 128; r += 8) {
        *reinterpret_cast<uint32_t*>(wg_out + (size_t)(n0 + r) * K + k0 + lane * 4) =
            *reinterpret_cast<const uint32_t*>(&s_w[r][lane * 4]);
    }
}

__global__ __launch_bounds__(256)
void pf_x_wht_amax_k(
    const half* __restrict__ x_in,
    const half* __restrict__ suh,
    half* __restrict__ x_rot,
    uint32_t* __restrict__ d_amax_u32,
    int K,
    float wht_scale,
    int apply_k_wht
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kb = (blockIdx.x * 8 + warp) * 128;
    int mr = blockIdx.y;
    float mx = 0.0f;
    if (kb < K) {
        int col = kb + lane * 4;
        uint2 xq = *reinterpret_cast<const uint2*>(x_in + (size_t)mr * K + col);
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
        if (apply_k_wht) {
            if (suh) {
                uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + col));
                float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
                float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
                v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
            }
            pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
            half2 h01 = __float22half2_rn(make_float2(v0, v1));
            half2 h23 = __float22half2_rn(make_float2(v2, v3));
            *reinterpret_cast<uint2*>(x_rot + (size_t)mr * K + col) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
        mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
        if (lane == 0 && v > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(v));
        }
    }
}

__global__ __launch_bounds__(256)
void pf_x_batched_wht_amax_k(
    const half* __restrict__ x_in,
    const half* const* __restrict__ suh_ptrs,
    half* __restrict__ x_rot,
    uint32_t* __restrict__ d_amax_u32,
    int G,
    int K,
    float wht_scale
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kb = (blockIdx.x * 8 + warp) * 128;
    int row_g = blockIdx.y;
    int g = row_g % G;
    float mx = 0.0f;
    if (kb < K) {
        int col = kb + lane * 4;
        uint2 xq = *reinterpret_cast<const uint2*>(x_in + (size_t)row_g * K + col);
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
        const half* suh = suh_ptrs[g];
        if (suh) {
            uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + col));
            float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
            float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
            v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
        }
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        half2 h01 = __float22half2_rn(make_float2(v0, v1));
        half2 h23 = __float22half2_rn(make_float2(v2, v3));
        *reinterpret_cast<uint2*>(x_rot + (size_t)row_g * K + col) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
        if (lane == 0 && v > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(v));
        }
    }
}

__global__ __launch_bounds__(256)
void pf_quant_f16_to_fp8_k(
    const half* __restrict__ x_src,
    uint8_t* __restrict__ x_fp8,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_scales,
    size_t n_elems
) {
    float amax = __uint_as_float(d_amax_u32[0]);
    if (amax < 1e-6f) amax = 1e-6f;
    float s_x = amax * (1.0f / 448.0f);
    float inv_s = 448.0f / amax;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        d_scales[0] = s_x;
        d_scales[1] = 1.0f / 64.0f;
    }
    size_t i4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = n_elems >> 2;
    if (i4 < n4) {
        uint2 xq = reinterpret_cast<const uint2*>(x_src)[i4];
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        half2 h01 = __float22half2_rn(make_float2(x01.x * inv_s, x01.y * inv_s));
        half2 h23 = __float22half2_rn(make_float2(x23.x * inv_s, x23.y * inv_s));
        uint16_t lo = pf_h2_to_e4m3x2(h01);
        uint16_t hi = pf_h2_to_e4m3x2(h23);
        reinterpret_cast<uint32_t*>(x_fp8)[i4] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

__global__ __launch_bounds__(256)
void pf_wht128_post_f16_k(
    const half* __restrict__ z_in,
    const half* __restrict__ svh,
    half* __restrict__ y_out,
    int N,
    float wht_scale,
    int add_to_y
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 8 + warp;
    if (blk * 128 >= N) return;
    int row = blockIdx.y;
    int col = blk * 128 + lane * 4;
    size_t off = (size_t)row * N + col;
    uint2 zq = *reinterpret_cast<const uint2*>(z_in + off);
    float2 z01 = __half22float2(*reinterpret_cast<const half2*>(&zq.x));
    float2 z23 = __half22float2(*reinterpret_cast<const half2*>(&zq.y));
    float v0 = z01.x, v1 = z01.y, v2 = z23.x, v3 = z23.y;
    pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
    if (svh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(svh + col));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
    }
    if (add_to_y) {
        uint2 yq = *reinterpret_cast<const uint2*>(y_out + off);
        float2 y01 = __half22float2(*reinterpret_cast<const half2*>(&yq.x));
        float2 y23 = __half22float2(*reinterpret_cast<const half2*>(&yq.y));
        v0 += y01.x; v1 += y01.y; v2 += y23.x; v3 += y23.y;
    }
    v0 = fmaxf(fminf(v0, 65000.0f), -65000.0f);
    v1 = fmaxf(fminf(v1, 65000.0f), -65000.0f);
    v2 = fmaxf(fminf(v2, 65000.0f), -65000.0f);
    v3 = fmaxf(fminf(v3, 65000.0f), -65000.0f);
    half2 h01 = __float22half2_rn(make_float2(v0, v1));
    half2 h23 = __float22half2_rn(make_float2(v2, v3));
    *reinterpret_cast<uint2*>(y_out + off) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
}

__global__ __launch_bounds__(256)
void pf_batched_wht128_post_f16_k(
    const half* __restrict__ z_in,
    const half* const* __restrict__ svh_ptrs,
    half* __restrict__ y_out,
    int G,
    int N,
    float wht_scale
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 8 + warp;
    if (blk * 128 >= N) return;
    int row_g = blockIdx.y;
    int g = row_g % G;
    int col = blk * 128 + lane * 4;
    size_t off = (size_t)row_g * N + col;
    uint2 zq = *reinterpret_cast<const uint2*>(z_in + off);
    float2 z01 = __half22float2(*reinterpret_cast<const half2*>(&zq.x));
    float2 z23 = __half22float2(*reinterpret_cast<const half2*>(&zq.y));
    float v0 = z01.x, v1 = z01.y, v2 = z23.x, v3 = z23.y;
    pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
    const half* svh = svh_ptrs[g];
    if (svh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(svh + col));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
    }
    v0 = fmaxf(fminf(v0, 65504.0f), -65504.0f);
    v1 = fmaxf(fminf(v1, 65504.0f), -65504.0f);
    v2 = fmaxf(fminf(v2, 65504.0f), -65504.0f);
    v3 = fmaxf(fminf(v3, 65504.0f), -65504.0f);
    half2 h01 = __float22half2_rn(make_float2(v0, v1));
    half2 h23 = __float22half2_rn(make_float2(v2, v3));
    *reinterpret_cast<uint2*>(y_out + off) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_dequant_eff_f16_k(
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    half* __restrict__ w_out,
    int K,
    int N,
    float wht_scale,
    int apply_k_wht
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int K_tiles = K >> 4;
    int kb0 = blockIdx.y * 8;

    __shared__ alignas(16) uint32_t s_p[8][PACKED_U32];
    __shared__ alignas(16) half s_w[128][132];

    int gid = lane >> 2;
    int tid = lane & 3;
    for (int ks = 0; ks < 8; ++ks) {
        int kt = kb0 + ks;
        const uint4* g = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt) * 8 + warp) * PACKED_U16);
        if (lane < PACKED_U4) reinterpret_cast<uint4*>(s_p[warp])[lane] = pf_ld_trel_u4(g + lane);
        __syncwarp();
        uint32_t b00, b01, b10, b11;
        pf_dq8<HALVES, CB>(s_p[warp], lane * 8, b00, b01, b10, b11);
        int lr0 = warp * 16 + gid;
        int lr1 = lr0 + 8;
        int lc0 = ks * 16 + tid * 2;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0]) = b00;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0 + 8]) = b01;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0]) = b10;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0 + 8]) = b11;
        __syncwarp();
    }
    __syncthreads();

    if (apply_k_wht) {
        int k_base = blockIdx.y * 128 + lane * 4;
        float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
        if (suh) {
            uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
            float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
            float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
            su0 = s01.x; su1 = s01.y; su2 = s23.x; su3 = s23.y;
        }
        for (int r = warp; r < 128; r += 8) {
            uint2 xq = *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
            float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
            pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
            v0 *= su0; v1 *= su1; v2 *= su2; v3 *= su3;
            half2 h01 = __float22half2_rn(make_float2(v0, v1));
            half2 h23 = __float22half2_rn(make_float2(v2, v3));
            *reinterpret_cast<uint2*>(&s_w[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
        __syncthreads();
    }

    int n0 = blockIdx.x * 128;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh) {
        sv0 = __half2float(__ldg(svh + n0 + lane));
        sv1 = __half2float(__ldg(svh + n0 + lane + 32));
        sv2 = __half2float(__ldg(svh + n0 + lane + 64));
        sv3 = __half2float(__ldg(svh + n0 + lane + 96));
    }
    for (int c = warp; c < 128; c += 8) {
        float v0 = __half2float(s_w[lane][c]);
        float v1 = __half2float(s_w[lane + 32][c]);
        float v2 = __half2float(s_w[lane + 64][c]);
        float v3 = __half2float(s_w[lane + 96][c]);
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
        s_w[lane][c] = __float2half(v0);
        s_w[lane + 32][c] = __float2half(v1);
        s_w[lane + 64][c] = __float2half(v2);
        s_w[lane + 96][c] = __float2half(v3);
    }
    __syncthreads();

    int k0 = blockIdx.y * 128;
    for (int r = warp; r < 128; r += 8) {
        *reinterpret_cast<uint2*>(w_out + (size_t)(n0 + r) * K + k0 + lane * 4) =
            *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_dequant_eff_batched_f16_k(
    const uint16_t* const* __restrict__ trellis_ptrs,
    const half* const* __restrict__ suh_ptrs,
    const half* const* __restrict__ svh_ptrs,
    half* __restrict__ w_out,
    int K,
    int N,
    float wht_scale
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int g = blockIdx.z;
    const uint16_t* trellis = trellis_ptrs[g];
    const half* suh = suh_ptrs[g];
    const half* svh = svh_ptrs[g];
    half* wg_out = w_out + (size_t)g * N * K;

    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int K_tiles = K >> 4;
    int kb0 = blockIdx.y * 8;

    __shared__ alignas(16) uint32_t s_p[8][PACKED_U32];
    __shared__ alignas(16) half s_w[128][132];

    int gid = lane >> 2;
    int tid = lane & 3;
    for (int ks = 0; ks < 8; ++ks) {
        int kt = kb0 + ks;
        const uint4* gp = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt) * 8 + warp) * PACKED_U16);
        if (lane < PACKED_U4) reinterpret_cast<uint4*>(s_p[warp])[lane] = pf_ld_trel_u4(gp + lane);
        __syncwarp();
        uint32_t b00, b01, b10, b11;
        pf_dq8<HALVES, CB>(s_p[warp], lane * 8, b00, b01, b10, b11);
        int lr0 = warp * 16 + gid;
        int lr1 = lr0 + 8;
        int lc0 = ks * 16 + tid * 2;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0]) = b00;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0 + 8]) = b01;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0]) = b10;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0 + 8]) = b11;
        __syncwarp();
    }
    __syncthreads();

    int k_base = blockIdx.y * 128 + lane * 4;
    float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
    if (suh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        su0 = s01.x; su1 = s01.y; su2 = s23.x; su3 = s23.y;
    }
    for (int r = warp; r < 128; r += 8) {
        uint2 xq = *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= su0; v1 *= su1; v2 *= su2; v3 *= su3;
        half2 h01 = __float22half2_rn(make_float2(v0, v1));
        half2 h23 = __float22half2_rn(make_float2(v2, v3));
        *reinterpret_cast<uint2*>(&s_w[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
    __syncthreads();

    int n0 = blockIdx.x * 128;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh) {
        sv0 = __half2float(__ldg(svh + n0 + lane));
        sv1 = __half2float(__ldg(svh + n0 + lane + 32));
        sv2 = __half2float(__ldg(svh + n0 + lane + 64));
        sv3 = __half2float(__ldg(svh + n0 + lane + 96));
    }
    for (int c = warp; c < 128; c += 8) {
        float v0 = __half2float(s_w[lane][c]);
        float v1 = __half2float(s_w[lane + 32][c]);
        float v2 = __half2float(s_w[lane + 64][c]);
        float v3 = __half2float(s_w[lane + 96][c]);
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
        s_w[lane][c] = __float2half(v0);
        s_w[lane + 32][c] = __float2half(v1);
        s_w[lane + 64][c] = __float2half(v2);
        s_w[lane + 96][c] = __float2half(v3);
    }
    __syncthreads();

    int k0 = blockIdx.y * 128;
    for (int r = warp; r < 128; r += 8) {
        *reinterpret_cast<uint2*>(wg_out + (size_t)(n0 + r) * K + k0 + lane * 4) =
            *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
    }
}

__device__ __forceinline__ void pf_cp_async_16(void* smem_ptr, const void* glob_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(glob_ptr);
#endif
}

__device__ __forceinline__ void pf_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pf_cp_async_wait0() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ half2 pf_decode_mul1_2_sc64(uint32_t idx0, uint32_t idx1) {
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
__device__ __forceinline__ half2 pf_decode_2_sc64(uint32_t idx0, uint32_t idx1) {
    if constexpr (CB == 0) return pf_decode_mul1_2_sc64(idx0, idx1);
    else {
        half2 sc64 = __float2half2_rn(64.0f);
        return __hmul2(pf_decode_mcg_2(idx0, idx1), sc64);
    }
}

template <int HALVES, int CB>
__device__ __forceinline__ void pf_dq4_e4m3_sc64(const uint32_t* ptr, int t_offset, uint32_t& packed_e4m3x4) {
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
        f0 = pf_decode_2_sc64<CB>((t >> (HALVES + STEP0)) & 0xffffu, (t >> HALVES) & 0xffffu);
        f1 = pf_decode_2_sc64<CB>((t >> STEP0) & 0xffffu, t & 0xffffu);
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
        f0 = pf_decode_2_sc64<CB>((t >> (BITS * 3)) & 0xffffu, (t >> (BITS * 2)) & 0xffffu);
        f1 = pf_decode_2_sc64<CB>((t >> BITS) & 0xffffu, t & 0xffffu);
    }
    uint16_t lo = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&f0), __NV_SATFINITE, __NV_E4M3));
    uint16_t hi = static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&f1), __NV_SATFINITE, __NV_E4M3));
    packed_e4m3x4 = (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ void pf_mma_m16n8k32_e4m3_f32(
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

__device__ __forceinline__ float pf_swiglu_f32(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    return (g / (1.0f + exp2f(-g * 1.4426950408889634f))) * u;
}

__global__ __launch_bounds__(256)
void pf_x_wht_to_fp8_rowwise_k(
    const half* __restrict__ x_in,
    const half* __restrict__ suh_single,
    const half* const* __restrict__ suh_ptrs,
    uint8_t* __restrict__ x_fp8_out,
    float* __restrict__ x_scale_out,
    int G,
    int K,
    float wht_scale,
    int apply_k_wht
) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    const half* x_src = x_in + (size_t)row * K;
    __shared__ float s_wmax[8];
    if (!apply_k_wht) {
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
                x_scale_out[row] = (v > 1e-12f) ? (v * (1.0f / 448.0f)) : 0.0f;
            }
        }
        __syncthreads();
        float inv_s = (s_wmax[0] > 1e-12f) ? (448.0f / s_wmax[0]) : 0.0f;
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(x_fp8_out + (size_t)row * K);
        int n_u32 = K >> 2;
        for (int idx = t; idx < n_u32; idx += 256) {
            int chunk = idx >> 2;
            int tid = idx & 3;
            int k0 = chunk * 16 + tid * 2;
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(x_src + k0));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(x_src + k0 + 8));
            half2 q0 = __float22half2_rn(make_float2(f0.x * inv_s, f0.y * inv_s));
            half2 q1 = __float22half2_rn(make_float2(f1.x * inv_s, f1.y * inv_s));
            uint16_t lo = pf_h2_to_e4m3x2(q0);
            uint16_t hi = pf_h2_to_e4m3x2(q1);
            dst32[idx] = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        return;
    }
    const half* suh = (G > 1 && suh_ptrs) ? suh_ptrs[row % G] : suh_single;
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
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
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
            x_scale_out[row] = (v > 1e-12f) ? (v * (1.0f / 448.0f)) : 0.0f;
        }
    }
    __syncthreads();
    float inv_s = (s_wmax[0] > 1e-12f) ? (448.0f / s_wmax[0]) : 0.0f;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(x_fp8_out + (size_t)row * K);
    int n_u32 = K >> 2;
    for (int idx = t; idx < n_u32; idx += 256) {
        int chunk = idx >> 2;
        int tid = idx & 3;
        int k0 = chunk * 16 + tid * 2;
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&s_row[k0]));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&s_row[k0 + 8]));
        half2 q0 = __float22half2_rn(make_float2(f0.x * inv_s, f0.y * inv_s));
        half2 q1 = __float22half2_rn(make_float2(f1.x * inv_s, f1.y * inv_s));
        uint16_t lo = pf_h2_to_e4m3x2(q0);
        uint16_t hi = pf_h2_to_e4m3x2(q1);
        dst32[idx] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_pfdense_fp8_k(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const uint16_t* __restrict__ trellis_single,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const half* __restrict__ svh_single,
    const half* const* __restrict__ svh_ptrs,
    const half* __restrict__ gate_in,
    const half* __restrict__ next_suh,
    half* __restrict__ y_out,
    int M,
    int G,
    int K,
    int N,
    float wht_scale,
    float swiglu_limit,
    int add_to_y
) {
    constexpr int ROW_U4 = 8 * HALVES;
    constexpr int CHUNK_KT = 4;
    constexpr int STAGES = 2;
    constexpr int TOTAL_U4 = CHUNK_KT * ROW_U4;
    constexpr int XK_BYTES = CHUNK_KT * 16;
    constexpr int X_STRIDE = XK_BYTES + 16;
    constexpr int XU4_ROW = XK_BYTES >> 4;
    int g = blockIdx.z;
    int grid_n = gridDim.x;
    int grid_m = gridDim.y;
    int linear_cta = blockIdx.y * grid_n + blockIdx.x;
    constexpr int GROUP_N = 4;
    int swz_sz = GROUP_N * grid_m;
    int swz_grp = linear_cta / swz_sz;
    int first_n = swz_grp * GROUP_N;
    int cur_gn = (grid_n - first_n < GROUP_N) ? (grid_n - first_n) : GROUP_N;
    int in_grp = linear_cta - swz_grp * swz_sz;
    int n_blk = first_n + (in_grp % cur_gn);
    int m0 = (in_grp / cur_gn) * 64;
    int m_len = M - m0;
    if (m_len <= 0) return;
    if (m_len > 64) m_len = 64;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int N_tiles = N >> 4;
    int K_tiles = K >> 4;
    const uint16_t* trellis = (G > 1 && trellis_ptrs) ? trellis_ptrs[g] : trellis_single;

    __shared__ alignas(16) union {
        struct {
            uint4 s_p[STAGES][CHUNK_KT][ROW_U4];
            uint8_t s_x[STAGES][64][X_STRIDE];
        } k;
        float s_z[16][128];
    } smem;
    __shared__ float s_scales[64];
    if (t < m_len) {
        s_scales[t] = x_scale[(size_t)(m0 + t) * G + g] * (1.0f / 64.0f);
    }
    int xr_ld = t / XU4_ROW;
    int xc_ld = (t - xr_ld * XU4_ROW) * 16;
    if (xr_ld >= m_len) {
        #pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            *reinterpret_cast<uint4*>(&smem.k.s_x[st][xr_ld][xc_ld]) = make_uint4(0u, 0u, 0u, 0u);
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
    const uint8_t* x_row_ld = (xr_ld < m_len) ? (x_fp8 + (size_t)((m0 + xr_ld) * G + g) * K + xc_ld) : nullptr;
    const uint4* w_blk_base = reinterpret_cast<const uint4*>(trellis) + (size_t)n_blk * K_tiles * ROW_U4;

    auto load_chunk = [&](int kt0, int buf) {
        const uint4* wp = w_blk_base + (size_t)kt0 * ROW_U4;
        uint4* sp = &smem.k.s_p[buf][0][0];
        #pragma unroll
        for (int idx = t; idx < TOTAL_U4; idx += 256) {
            pf_cp_async_16(sp + idx, wp + idx);
        }
        if (x_row_ld != nullptr) {
            pf_cp_async_16(&smem.k.s_x[buf][xr_ld][xc_ld], x_row_ld + kt0 * 16);
        }
        pf_cp_async_commit();
    };

    int n_chunks = K_tiles / CHUNK_KT;
    if (n_blk * 8 + 8 <= N_tiles && n_chunks > 0) {
        load_chunk(0, 0);
        for (int ch = 0; ch < n_chunks; ++ch) {
            pf_cp_async_wait0();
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
                pf_dq4_e4m3_sc64<HALVES, CB>(wp0, lane * 8, b0_lo);
                pf_dq4_e4m3_sc64<HALVES, CB>(wp1, lane * 8, b0_hi);
                pf_dq4_e4m3_sc64<HALVES, CB>(wp0, lane * 8 + 4, b1_lo);
                pf_dq4_e4m3_sc64<HALVES, CB>(wp1, lane * 8 + 4, b1_hi);
                int xs = sub * 32 + x_off;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r * 16 >= m_len) break;
                    int r0 = r * 16 + group_id;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][xs]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][xs]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r0][xs + 16]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.k.s_x[cur][r1][xs + 16]);
                    pf_mma_m16n8k32_e4m3_f32(c0[r][0], c0[r][1], c0[r][2], c0[r][3], a0, a1, a2, a3, b0_lo, b0_hi);
                    pf_mma_m16n8k32_e4m3_f32(c1[r][0], c1[r][1], c1[r][2], c1[r][3], a0, a1, a2, a3, b1_lo, b1_hi);
                }
            }
        }
    }
    __syncthreads();

    int col = n_blk * 128 + lane * 4;
    const half* svh = (G > 1 && svh_ptrs) ? svh_ptrs[g] : svh_single;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh) {
        uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh + col));
        float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        sv0 = s0.x; sv1 = s0.y; sv2 = s1.x; sv3 = s1.y;
    }
    float ns0 = 1.0f, ns1 = 1.0f, ns2 = 1.0f, ns3 = 1.0f;
    if (gate_in && next_suh) {
        uint2 nq = __ldg(reinterpret_cast<const uint2*>(next_suh + col));
        float2 n01 = __half22float2(*reinterpret_cast<const half2*>(&nq.x));
        float2 n23 = __half22float2(*reinterpret_cast<const half2*>(&nq.y));
        ns0 = n01.x; ns1 = n01.y; ns2 = n23.x; ns3 = n23.y;
    }
    int w_col = warp * 16 + tid_in_grp * 2;
    for (int r = 0; r < 4; ++r) {
        if (r * 16 >= m_len) break;
        smem.s_z[group_id][w_col + 0] = c0[r][0]; smem.s_z[group_id][w_col + 1] = c0[r][1];
        smem.s_z[group_id][w_col + 8] = c1[r][0]; smem.s_z[group_id][w_col + 9] = c1[r][1];
        smem.s_z[group_id + 8][w_col + 0] = c0[r][2]; smem.s_z[group_id + 8][w_col + 1] = c0[r][3];
        smem.s_z[group_id + 8][w_col + 8] = c1[r][2]; smem.s_z[group_id + 8][w_col + 9] = c1[r][3];
        __syncthreads();
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int lr = warp + sub * 8;
            int row = r * 16 + lr;
            if (row < m_len) {
                float sc = s_scales[row];
                float4 zv = *reinterpret_cast<const float4*>(&smem.s_z[lr][lane * 4]);
                float v0 = zv.x * sc, v1 = zv.y * sc, v2 = zv.z * sc, v3 = zv.w * sc;
                if (wht_scale > 0.0f) pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
                v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
                size_t out_row = (size_t)(m0 + row) * G + g;
                size_t off = out_row * N + col;
                if (gate_in) {
                    uint2 gq = *reinterpret_cast<const uint2*>(gate_in + off);
                    float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gq.x));
                    float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gq.y));
                    v0 = pf_swiglu_f32(g01.x, v0, swiglu_limit);
                    v1 = pf_swiglu_f32(g01.y, v1, swiglu_limit);
                    v2 = pf_swiglu_f32(g23.x, v2, swiglu_limit);
                    v3 = pf_swiglu_f32(g23.y, v3, swiglu_limit);
                    if (next_suh) {
                        v0 *= ns0; v1 *= ns1; v2 *= ns2; v3 *= ns3;
                        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
                    }
                } else if (add_to_y) {
                    uint2 yq = *reinterpret_cast<const uint2*>(y_out + off);
                    float2 y01 = __half22float2(*reinterpret_cast<const half2*>(&yq.x));
                    float2 y23 = __half22float2(*reinterpret_cast<const half2*>(&yq.y));
                    v0 += y01.x; v1 += y01.y; v2 += y23.x; v3 += y23.y;
                }
                v0 = fmaxf(fminf(v0, 65000.0f), -65000.0f);
                v1 = fmaxf(fminf(v1, 65000.0f), -65000.0f);
                v2 = fmaxf(fminf(v2, 65000.0f), -65000.0f);
                v3 = fmaxf(fminf(v3, 65000.0f), -65000.0f);
                half2 h01 = __float22half2_rn(make_float2(v0, v1));
                half2 h23 = __float22half2_rn(make_float2(v2, v3));
                *reinterpret_cast<uint2*>(y_out + off) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
        }
        __syncthreads();
    }
}

static inline int pf_qmma_bits_ok(int bits) {
    return bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
           bits == 105 || bits == 107 || bits == 109 ||
           bits == 204 || bits == 205 || bits == 206 || bits == 207 || bits == 208 || bits == 209;
}

#define PF_DISPATCH_QMMA_BITS(FN, GRID, ...) \
    switch (bits) { \
        case 2: FN<4, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 3: FN<6, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 4: FN<8, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 5: FN<10, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 6: FN<12, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 105: FN<5, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 107: FN<7, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 109: FN<9, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 204: FN<4, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 205: FN<5, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 206: FN<6, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 207: FN<7, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 208: FN<8, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 209: FN<9, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
    }

static cublasHandle_t g_cublas_main = nullptr;
static cublasHandle_t g_cublas_aux = nullptr;
static cublasLtHandle_t g_lt_main = nullptr;
static cublasLtHandle_t g_lt_aux = nullptr;
static void* g_cublas_ws_main = nullptr;
static void* g_cublas_ws_aux = nullptr;
static cudaStream_t g_exl3_aux_stream = nullptr;

struct Fp8StreamBufs {
    half* x_rot;
    size_t x_rot_cap;
    uint8_t* x_fp8;
    size_t x_fp8_cap;
    half* z_f16;
    size_t z_f16_cap;
    uint32_t* d_amax;
    float* d_scales;
    float* row_scales;
    size_t row_scales_cap;
};

static Fp8StreamBufs g_fp8_bufs[2] = {};
static int g_fp8_prefill_enabled = -1;

static int fp8_prefill_enabled() {
    if (g_fp8_prefill_enabled < 0) {
        const char* env = getenv("RAD_NO_FP8_PREFILL");
        g_fp8_prefill_enabled = (env && env[0] == '1') ? 0 : 1;
    }
    return g_fp8_prefill_enabled;
}

static Fp8StreamBufs* get_fp8_qmma_bufs(cudaStream_t stream, size_t x_elems, size_t n_rows) {
    Fp8StreamBufs* b = &g_fp8_bufs[(stream == nullptr) ? 0 : 1];
    if (x_elems > b->x_fp8_cap) {
        if (b->x_fp8) cudaFree(b->x_fp8);
        if (cudaMalloc(&b->x_fp8, x_elems) != cudaSuccess) {
            b->x_fp8 = nullptr;
            b->x_fp8_cap = 0;
            return nullptr;
        }
        b->x_fp8_cap = x_elems;
    }
    if (n_rows > b->row_scales_cap) {
        if (b->row_scales) cudaFree(b->row_scales);
        if (cudaMalloc(&b->row_scales, n_rows * sizeof(float)) != cudaSuccess) {
            b->row_scales = nullptr;
            b->row_scales_cap = 0;
            return nullptr;
        }
        b->row_scales_cap = n_rows;
    }
    return b;
}

static Fp8StreamBufs* get_fp8_bufs(cudaStream_t stream, size_t x_elems, size_t z_elems) {
    Fp8StreamBufs* b = &g_fp8_bufs[(stream == nullptr) ? 0 : 1];
    if (!b->d_amax) {
        if (cudaMalloc(&b->d_amax, 16) != cudaSuccess) return nullptr;
    }
    if (!b->d_scales) {
        if (cudaMalloc(&b->d_scales, 16) != cudaSuccess) return nullptr;
    }
    if (x_elems > b->x_rot_cap) {
        if (b->x_rot) cudaFree(b->x_rot);
        if (cudaMalloc(&b->x_rot, x_elems * sizeof(half)) != cudaSuccess) {
            b->x_rot = nullptr;
            b->x_rot_cap = 0;
            return nullptr;
        }
        b->x_rot_cap = x_elems;
    }
    if (x_elems > b->x_fp8_cap) {
        if (b->x_fp8) cudaFree(b->x_fp8);
        if (cudaMalloc(&b->x_fp8, x_elems) != cudaSuccess) {
            b->x_fp8 = nullptr;
            b->x_fp8_cap = 0;
            return nullptr;
        }
        b->x_fp8_cap = x_elems;
    }
    if (z_elems > b->z_f16_cap) {
        if (b->z_f16) cudaFree(b->z_f16);
        if (cudaMalloc(&b->z_f16, z_elems * sizeof(half)) != cudaSuccess) {
            b->z_f16 = nullptr;
            b->z_f16_cap = 0;
            return nullptr;
        }
        b->z_f16_cap = z_elems;
    }
    return b;
}

static cublasHandle_t get_cublas_handle(cudaStream_t stream) {
    bool is_aux = (g_exl3_aux_stream != nullptr && stream == g_exl3_aux_stream);
    cublasHandle_t* slot = is_aux ? &g_cublas_aux : &g_cublas_main;
    void** ws = is_aux ? &g_cublas_ws_aux : &g_cublas_ws_main;
    if (*slot == nullptr) {
        cublasCreate(slot);
        if (*ws == nullptr && cudaMalloc(ws, 32u * 1024u * 1024u) == cudaSuccess) {
            cublasSetWorkspace(*slot, *ws, 32u * 1024u * 1024u);
        } else if (*ws != nullptr) {
            cublasSetWorkspace(*slot, *ws, 32u * 1024u * 1024u);
        }
    }
    cublasSetStream(*slot, stream);
    return *slot;
}

static cublasLtHandle_t get_lt_handle(cudaStream_t stream, void** out_ws) {
    bool is_aux = (g_exl3_aux_stream != nullptr && stream == g_exl3_aux_stream);
    cublasLtHandle_t* slot = is_aux ? &g_lt_aux : &g_lt_main;
    void** ws = is_aux ? &g_cublas_ws_aux : &g_cublas_ws_main;
    if (*slot == nullptr) {
        cublasLtCreate(slot);
    }
    if (*ws == nullptr) {
        cudaMalloc(ws, 32u * 1024u * 1024u);
    }
    *out_ws = *ws;
    return *slot;
}

struct LtFp8CacheEntry {
    int M, N, K, G;
    cublasLtMatmulAlgo_t algo;
    int valid;
};

static LtFp8CacheEntry g_lt_cache[64] = {};
static int g_lt_cache_n = 0;

static int lt_fp8_gemm(
    cudaStream_t stream,
    const uint8_t* w_fp8,
    const uint8_t* x_fp8,
    half* z_f16,
    const float* d_scale_w,
    const float* d_scale_x,
    int M,
    int N,
    int K,
    int G,
    long long stride_w,
    long long stride_x,
    long long stride_z,
    int ld_x,
    int ld_z
) {
    void* ws = nullptr;
    cublasLtHandle_t lt = get_lt_handle(stream, &ws);
    if (!lt || !ws) return -1;

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return -2;

    cublasOperation_t transa = CUBLAS_OP_T;
    cublasOperation_t transb = CUBLAS_OP_N;
    int8_t fast_accum = 1;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_w, sizeof(d_scale_w));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_x, sizeof(d_scale_x));

    cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M, ld_x);
    cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16F, N, M, ld_z);

    if (G > 1) {
        cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &G, sizeof(G));
        cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_w, sizeof(stride_w));
        cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &G, sizeof(G));
        cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_x, sizeof(stride_x));
        cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &G, sizeof(G));
        cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_z, sizeof(stride_z));
    }

    cublasLtMatmulAlgo_t algo;
    int found = 0;
    for (int i = 0; i < g_lt_cache_n; ++i) {
        if (g_lt_cache[i].valid && g_lt_cache[i].M == M && g_lt_cache[i].N == N && g_lt_cache[i].K == K && g_lt_cache[i].G == G) {
            algo = g_lt_cache[i].algo;
            found = 1;
            break;
        }
    }
    if (!found) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_sz = 32u * 1024u * 1024u;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
        cublasLtMatmulHeuristicResult_t res;
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, op, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
            algo = res.algo;
            found = 1;
            if (g_lt_cache_n < 64) {
                g_lt_cache[g_lt_cache_n].M = M;
                g_lt_cache[g_lt_cache_n].N = N;
                g_lt_cache[g_lt_cache_n].K = K;
                g_lt_cache[g_lt_cache_n].G = G;
                g_lt_cache[g_lt_cache_n].algo = algo;
                g_lt_cache[g_lt_cache_n].valid = 1;
                g_lt_cache_n++;
            }
        }
    }

    float alpha = 1.0f;
    float beta = 0.0f;
    cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
    if (found) {
        st = cublasLtMatmul(
            lt, op, &alpha,
            w_fp8, a_desc,
            x_fp8, b_desc,
            &beta,
            z_f16, c_desc,
            z_f16, c_desc,
            &algo, ws, 32u * 1024u * 1024u, stream
        );
    }

    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatmulDescDestroy(op);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -3;
}

#define PF_DISPATCH_BITS(FN, GRID, ...) \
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

extern "C" {

void rad_cuda_exl3_set_aux_stream(cudaStream_t aux_stream) {
    g_exl3_aux_stream = aux_stream;
}

void rad_cuda_exl3_cublas_warmup(cudaStream_t stream) {
    cublasHandle_t h = get_cublas_handle(stream);
    if (g_cublas_aux == nullptr) {
        cublasCreate(&g_cublas_aux);
        if (cudaMalloc(&g_cublas_ws_aux, 32u * 1024u * 1024u) == cudaSuccess) {
            cublasSetWorkspace(g_cublas_aux, g_cublas_ws_aux, 32u * 1024u * 1024u);
        }
    }
    void* ws = nullptr;
    get_lt_handle(stream, &ws);
    half* tmp = nullptr;
    if (cudaMalloc(&tmp, 3 * 128 * 128 * sizeof(half)) == cudaSuccess) {
        cudaMemsetAsync(tmp, 0, 3 * 128 * 128 * sizeof(half), stream);
        float alpha = 1.0f;
        float beta = 0.0f;
        cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N, 128, 128, 128,
            &alpha, tmp, CUDA_R_16F, 128,
            tmp + 128 * 128, CUDA_R_16F, 128,
            &beta, tmp + 2 * 128 * 128, CUDA_R_16F, 128,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        cudaStreamSynchronize(stream);
        cudaFree(tmp);
    }
}

void rad_cuda_dense_gemm_f16(
    const half* x_in,
    const half* w_nk,
    half* y_out,
    int M,
    int K,
    int N,
    int add_to_y,
    cudaStream_t stream
) {
    cublasHandle_t h = get_cublas_handle(stream);
    float alpha = 1.0f;
    float beta = add_to_y ? 1.0f : 0.0f;
    cublasGemmEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        w_nk,
        CUDA_R_16F,
        K,
        x_in,
        CUDA_R_16F,
        K,
        &beta,
        y_out,
        CUDA_R_16F,
        N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

__global__ __launch_bounds__(256)
void pf_swiglu_wht128_f16_k(
    const half* __restrict__ gate_in,
    const half* __restrict__ up_in,
    const half* __restrict__ next_suh,
    half* __restrict__ y_out,
    int N,
    float wht_scale,
    float swiglu_limit
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb = (blockIdx.x * 8 + warp) * 128;
    int mr = blockIdx.y;
    if (nb >= N) return;
    int col = nb + lane * 4;
    size_t off = (size_t)mr * N + col;
    uint2 gq = *reinterpret_cast<const uint2*>(gate_in + off);
    uint2 uq = *reinterpret_cast<const uint2*>(up_in + off);
    float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gq.x));
    float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gq.y));
    float2 u01 = __half22float2(*reinterpret_cast<const half2*>(&uq.x));
    float2 u23 = __half22float2(*reinterpret_cast<const half2*>(&uq.y));
    auto sw = [&](float g, float u) {
        if (swiglu_limit > 0.0f) {
            if (g > swiglu_limit) g = swiglu_limit;
            if (u > swiglu_limit) u = swiglu_limit;
            else if (u < -swiglu_limit) u = -swiglu_limit;
        }
        return (g / (1.0f + expf(-g))) * u;
    };
    float v0 = sw(g01.x, u01.x);
    float v1 = sw(g01.y, u01.y);
    float v2 = sw(g23.x, u23.x);
    float v3 = sw(g23.y, u23.y);
    if (next_suh) {
        uint2 nq = __ldg(reinterpret_cast<const uint2*>(next_suh + col));
        float2 n01 = __half22float2(*reinterpret_cast<const half2*>(&nq.x));
        float2 n23 = __half22float2(*reinterpret_cast<const half2*>(&nq.y));
        v0 *= n01.x; v1 *= n01.y; v2 *= n23.x; v3 *= n23.y;
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
    }
    half2 h01 = __float22half2_rn(make_float2(v0, v1));
    half2 h23 = __float22half2_rn(make_float2(v2, v3));
    uint2 oq;
    oq.x = *reinterpret_cast<const uint32_t*>(&h01);
    oq.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(y_out + off) = oq;
}

void rad_cuda_dense_gemm_f16_to_f32(
    const half* x_in,
    const half* w_nk,
    float* y_out_f32,
    int M,
    int K,
    int N,
    cudaStream_t stream
) {
    cublasHandle_t h = get_cublas_handle(stream);
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        w_nk,
        CUDA_R_16F,
        K,
        x_in,
        CUDA_R_16F,
        K,
        &beta,
        y_out_f32,
        CUDA_R_32F,
        N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

void rad_cuda_exl3_cublas_swiglu_f16(
    const half* x_in,
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    half* w_scratch,
    const half* gate_in,
    const half* next_suh,
    half* up_scratch,
    half* y_out,
    int M,
    int K,
    int N,
    int bits,
    float wht_scale,
    float swiglu_limit,
    cudaStream_t stream
) {
    if (fp8_prefill_enabled() && M >= 256 && (K & 127) == 0 && (N & 127) == 0 && K <= 8192 && pf_qmma_bits_ok(bits)) {
        Fp8StreamBufs* fb = get_fp8_qmma_bufs(stream, (size_t)M * K, (size_t)M);
        if (fb) {
            size_t smem_row = (size_t)K * sizeof(half);
            pf_x_wht_to_fp8_rowwise_k<<<M, 256, smem_row, stream>>>(
                x_in, suh, nullptr, fb->x_fp8, fb->row_scales, 1, K, wht_scale, 1
            );
            dim3 qgrid(N / 128, (M + 63) / 64, 1);
            PF_DISPATCH_QMMA_BITS(
                exl3_pfdense_fp8_k, qgrid,
                fb->x_fp8, fb->row_scales, trellis, nullptr, svh, nullptr,
                gate_in, next_suh, y_out, M, 1, K, N, wht_scale, swiglu_limit, 0
            );
            return;
        }
    }
    dim3 dgrid(N / 128, K / 128);
    PF_DISPATCH_BITS(exl3_dequant_eff_f16_k, dgrid, trellis, suh, svh, w_scratch, K, N, wht_scale, 1);
    cublasHandle_t h = get_cublas_handle(stream);
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        w_scratch,
        CUDA_R_16F,
        K,
        x_in,
        CUDA_R_16F,
        K,
        &beta,
        up_scratch,
        CUDA_R_16F,
        N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    dim3 pgrid(((N / 128) + 7) / 8, M);
    pf_swiglu_wht128_f16_k<<<pgrid, 256, 0, stream>>>(gate_in, up_scratch, next_suh, y_out, N, wht_scale, swiglu_limit);
}

void rad_cuda_exl3_cublas_f16(
    const half* x_in,
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    half* w_scratch,
    half* y_out,
    int M,
    int K,
    int N,
    int bits,
    float wht_scale,
    int apply_k_wht,
    int add_to_y,
    cudaStream_t stream
) {
    if (fp8_prefill_enabled() && M >= 256 && (K & 127) == 0 && (N & 127) == 0 && K <= 8192 && pf_qmma_bits_ok(bits)) {
        Fp8StreamBufs* fb = get_fp8_qmma_bufs(stream, (size_t)M * K, (size_t)M);
        if (fb) {
            size_t smem_row = apply_k_wht ? ((size_t)K * sizeof(half)) : 0;
            pf_x_wht_to_fp8_rowwise_k<<<M, 256, smem_row, stream>>>(
                x_in, suh, nullptr, fb->x_fp8, fb->row_scales, 1, K, wht_scale, apply_k_wht
            );
            dim3 qgrid(N / 128, (M + 63) / 64, 1);
            PF_DISPATCH_QMMA_BITS(
                exl3_pfdense_fp8_k, qgrid,
                fb->x_fp8, fb->row_scales, trellis, nullptr, svh, nullptr,
                nullptr, nullptr, y_out, M, 1, K, N, wht_scale, 0.0f, add_to_y
            );
            return;
        }
    }
    if (fp8_prefill_enabled() && M >= 128 && (K & 127) == 0 && (N & 127) == 0 && (long long)K * (long long)N >= 16777216LL) {
        int M_pad = (M + 15) & ~15;
        size_t x_elems = (size_t)M * K;
        size_t x_pad = (size_t)M_pad * K;
        size_t z_pad = (size_t)M_pad * N;
        Fp8StreamBufs* fb = get_fp8_bufs(stream, x_pad, z_pad);
        if (fb) {
            cudaMemsetAsync(fb->d_amax, 0, sizeof(uint32_t), stream);
            dim3 xgrid(((K / 128) + 7) / 8, M);
            pf_x_wht_amax_k<<<xgrid, 256, 0, stream>>>(
                x_in, suh, fb->x_rot, fb->d_amax, K, wht_scale, apply_k_wht
            );
            const half* x_src = apply_k_wht ? fb->x_rot : x_in;
            size_t n4 = x_elems >> 2;
            pf_quant_f16_to_fp8_k<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(
                x_src, fb->x_fp8, fb->d_amax, fb->d_scales, x_elems
            );
            if (x_pad > x_elems) {
                cudaMemsetAsync(fb->x_fp8 + x_elems, 0, x_pad - x_elems, stream);
            }
            uint8_t* w_fp8 = reinterpret_cast<uint8_t*>(w_scratch);
            dim3 dgrid(N / 128, K / 128);
            PF_DISPATCH_BITS(exl3_dequant_raw_fp8_k, dgrid, trellis, w_fp8, K, N);
            if (lt_fp8_gemm(stream, w_fp8, fb->x_fp8, fb->z_f16, fb->d_scales + 1, fb->d_scales, M_pad, N, K, 1, 0, 0, 0, K, N) == 0) {
                dim3 pgrid(((N / 128) + 7) / 8, M);
                pf_wht128_post_f16_k<<<pgrid, 256, 0, stream>>>(fb->z_f16, svh, y_out, N, wht_scale, add_to_y);
                return;
            }
        }
    }
    dim3 dgrid(N / 128, K / 128);
    PF_DISPATCH_BITS(exl3_dequant_eff_f16_k, dgrid, trellis, suh, svh, w_scratch, K, N, wht_scale, apply_k_wht);
    cublasHandle_t h = get_cublas_handle(stream);
    float alpha = 1.0f;
    float beta = add_to_y ? 1.0f : 0.0f;
    cublasGemmEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        w_scratch,
        CUDA_R_16F,
        K,
        x_in,
        CUDA_R_16F,
        K,
        &beta,
        y_out,
        CUDA_R_16F,
        N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

void rad_cuda_exl3_batched_group_cublas_f16(
    const half* x_in,
    const uint16_t* const* trellis_ptrs,
    const half* const* suh_ptrs,
    const half* const* svh_ptrs,
    half* w_scratch,
    half* y_out,
    int M,
    int G,
    int K,
    int N,
    int bits,
    float wht_scale,
    cudaStream_t stream
) {
    if (fp8_prefill_enabled() && M >= 256 && (K & 127) == 0 && (N & 127) == 0 && K <= 8192 && pf_qmma_bits_ok(bits)) {
        size_t n_rows = (size_t)M * G;
        Fp8StreamBufs* fb = get_fp8_qmma_bufs(stream, n_rows * K, n_rows);
        if (fb) {
            size_t smem_row = (size_t)K * sizeof(half);
            pf_x_wht_to_fp8_rowwise_k<<<(int)n_rows, 256, smem_row, stream>>>(
                x_in, nullptr, suh_ptrs, fb->x_fp8, fb->row_scales, G, K, wht_scale, 1
            );
            dim3 qgrid(N / 128, (M + 63) / 64, G);
            PF_DISPATCH_QMMA_BITS(
                exl3_pfdense_fp8_k, qgrid,
                fb->x_fp8, fb->row_scales, nullptr, trellis_ptrs, nullptr, svh_ptrs,
                nullptr, nullptr, y_out, M, G, K, N, wht_scale, 0.0f, 0
            );
            return;
        }
    }
    if (fp8_prefill_enabled() && M >= 128 && (M & 15) == 0 && (K & 127) == 0 && (N & 127) == 0 && N >= 2048) {
        size_t x_elems = (size_t)M * G * K;
        size_t z_elems = (size_t)M * G * N;
        Fp8StreamBufs* fb = get_fp8_bufs(stream, x_elems, z_elems);
        if (fb) {
            cudaMemsetAsync(fb->d_amax, 0, sizeof(uint32_t), stream);
            dim3 xgrid(((K / 128) + 7) / 8, M * G);
            pf_x_batched_wht_amax_k<<<xgrid, 256, 0, stream>>>(
                x_in, suh_ptrs, fb->x_rot, fb->d_amax, G, K, wht_scale
            );
            size_t n4 = x_elems >> 2;
            pf_quant_f16_to_fp8_k<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(
                fb->x_rot, fb->x_fp8, fb->d_amax, fb->d_scales, x_elems
            );
            uint8_t* w_fp8 = reinterpret_cast<uint8_t*>(w_scratch);
            dim3 dgrid(N / 128, K / 128, G);
            PF_DISPATCH_BITS(exl3_dequant_raw_batched_fp8_k, dgrid, trellis_ptrs, w_fp8, K, N);
            if (lt_fp8_gemm(
                stream, w_fp8, fb->x_fp8, fb->z_f16, fb->d_scales + 1, fb->d_scales,
                M, N, K, G, (long long)K * N, (long long)K, (long long)N, G * K, G * N
            ) == 0) {
                dim3 pgrid(((N / 128) + 7) / 8, M * G);
                pf_batched_wht128_post_f16_k<<<pgrid, 256, 0, stream>>>(fb->z_f16, svh_ptrs, y_out, G, N, wht_scale);
                return;
            }
        }
    }
    dim3 dgrid(N / 128, K / 128, G);
    PF_DISPATCH_BITS(exl3_dequant_eff_batched_f16_k, dgrid, trellis_ptrs, suh_ptrs, svh_ptrs, w_scratch, K, N, wht_scale);
    cublasHandle_t h = get_cublas_handle(stream);
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmStridedBatchedEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        w_scratch,
        CUDA_R_16F,
        K,
        (long long)K * N,
        x_in,
        CUDA_R_16F,
        G * K,
        K,
        &beta,
        y_out,
        CUDA_R_16F,
        G * N,
        N,
        G,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

void rad_cuda_mhc_cublas_proj_f32(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* hc_fn,
    float* h_coeff,
    int M,
    int D4,
    cudaStream_t stream
) {
    cublasHandle_t h = get_cublas_handle(stream);
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        24,
        M,
        D4,
        &alpha,
        hc_fn,
        CUDA_R_16BF,
        D4,
        streams,
        CUDA_R_16BF,
        D4,
        &beta,
        h_coeff,
        CUDA_R_32F,
        24,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_to_int4_g32_k(
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    uint8_t* __restrict__ w_q4,
    half* __restrict__ s_q4,
    int K,
    int N,
    float wht_scale
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int K_tiles = K >> 4;
    int kb0 = blockIdx.y * 8;

    __shared__ alignas(16) uint32_t s_p[8][PACKED_U32];
    __shared__ alignas(16) half s_w[128][132];

    int gid = lane >> 2;
    int tid = lane & 3;
    for (int ks = 0; ks < 8; ++ks) {
        int kt = kb0 + ks;
        const uint4* g = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt) * 8 + warp) * PACKED_U16);
        if (lane < PACKED_U4) reinterpret_cast<uint4*>(s_p[warp])[lane] = pf_ld_trel_u4(g + lane);
        __syncwarp();
        uint32_t b00, b01, b10, b11;
        pf_dq8<HALVES, CB>(s_p[warp], lane * 8, b00, b01, b10, b11);
        int lr0 = warp * 16 + gid;
        int lr1 = lr0 + 8;
        int lc0 = ks * 16 + tid * 2;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0]) = b00;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0 + 8]) = b01;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0]) = b10;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0 + 8]) = b11;
        __syncwarp();
    }
    __syncthreads();

    int k_base = blockIdx.y * 128 + lane * 4;
    float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
    if (suh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        su0 = s01.x; su1 = s01.y; su2 = s23.x; su3 = s23.y;
    }
    for (int r = warp; r < 128; r += 8) {
        uint2 xq = *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= su0; v1 *= su1; v2 *= su2; v3 *= su3;
        half2 h01 = __float22half2_rn(make_float2(v0, v1));
        half2 h23 = __float22half2_rn(make_float2(v2, v3));
        *reinterpret_cast<uint2*>(&s_w[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
    __syncthreads();

    int n0 = blockIdx.x * 128;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh) {
        sv0 = __half2float(__ldg(svh + n0 + lane));
        sv1 = __half2float(__ldg(svh + n0 + lane + 32));
        sv2 = __half2float(__ldg(svh + n0 + lane + 64));
        sv3 = __half2float(__ldg(svh + n0 + lane + 96));
    }
    for (int c = warp; c < 128; c += 8) {
        float v0 = __half2float(s_w[lane][c]);
        float v1 = __half2float(s_w[lane + 32][c]);
        float v2 = __half2float(s_w[lane + 64][c]);
        float v3 = __half2float(s_w[lane + 96][c]);
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
        s_w[lane][c] = __float2half(v0);
        s_w[lane + 32][c] = __float2half(v1);
        s_w[lane + 64][c] = __float2half(v2);
        s_w[lane + 96][c] = __float2half(v3);
    }
    __syncthreads();

    int k_stages = K >> 6;
    int ks_base = blockIdx.y * 2;
    for (int r = warp; r < 128; r += 8) {
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            int ks = ks_base + (grp >> 1);
            int h = grp & 1;
            float v = __half2float(s_w[r][grp * 32 + lane]);
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int q = __float2int_rn(fminf(fmaxf(v * inv, -8.0f), 7.0f)) + 8;
            int q_odd = __shfl_xor_sync(0xFFFFFFFFu, q, 1);
            size_t tile_idx = (size_t)blockIdx.x * k_stages + ks;
            if ((lane & 1) == 0) {
                w_q4[tile_idx * 4096 + (size_t)r * 32 + h * 16 + (lane >> 1)] = (uint8_t)((q & 15) | ((q_odd & 15) << 4));
            }
            if (lane == 0) {
                s_q4[tile_idx * 256 + (size_t)r * 2 + h] = __float2half(sc);
            }
        }
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_to_int2_g64_k(
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    uint8_t* __restrict__ w_q2,
    half* __restrict__ s_q2,
    int K,
    int N,
    float wht_scale
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int K_tiles = K >> 4;
    int kb0 = blockIdx.y * 8;

    __shared__ alignas(16) uint32_t s_p[8][PACKED_U32];
    __shared__ alignas(16) half s_w[128][132];

    int gid = lane >> 2;
    int tid = lane & 3;
    for (int ks = 0; ks < 8; ++ks) {
        int kt = kb0 + ks;
        const uint4* g = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt) * 8 + warp) * PACKED_U16);
        if (lane < PACKED_U4) reinterpret_cast<uint4*>(s_p[warp])[lane] = pf_ld_trel_u4(g + lane);
        __syncwarp();
        uint32_t b00, b01, b10, b11;
        pf_dq8<HALVES, CB>(s_p[warp], lane * 8, b00, b01, b10, b11);
        int lr0 = warp * 16 + gid;
        int lr1 = lr0 + 8;
        int lc0 = ks * 16 + tid * 2;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0]) = b00;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0 + 8]) = b01;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0]) = b10;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0 + 8]) = b11;
        __syncwarp();
    }
    __syncthreads();

    int k_base = blockIdx.y * 128 + lane * 4;
    float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
    if (suh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        su0 = s01.x; su1 = s01.y; su2 = s23.x; su3 = s23.y;
    }
    for (int r = warp; r < 128; r += 8) {
        uint2 xq = *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= su0; v1 *= su1; v2 *= su2; v3 *= su3;
        half2 h01 = __float22half2_rn(make_float2(v0, v1));
        half2 h23 = __float22half2_rn(make_float2(v2, v3));
        *reinterpret_cast<uint2*>(&s_w[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
    __syncthreads();

    int n0 = blockIdx.x * 128;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh) {
        sv0 = __half2float(__ldg(svh + n0 + lane));
        sv1 = __half2float(__ldg(svh + n0 + lane + 32));
        sv2 = __half2float(__ldg(svh + n0 + lane + 64));
        sv3 = __half2float(__ldg(svh + n0 + lane + 96));
    }
    for (int c = warp; c < 128; c += 8) {
        float v0 = __half2float(s_w[lane][c]);
        float v1 = __half2float(s_w[lane + 32][c]);
        float v2 = __half2float(s_w[lane + 64][c]);
        float v3 = __half2float(s_w[lane + 96][c]);
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
        s_w[lane][c] = __float2half(v0);
        s_w[lane + 32][c] = __float2half(v1);
        s_w[lane + 64][c] = __float2half(v2);
        s_w[lane + 96][c] = __float2half(v3);
    }
    __syncthreads();

    int k_stages = K >> 6;
    int ks_base = blockIdx.y * 2;
    for (int r = warp; r < 128; r += 8) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int ks = ks_base + h;
            int c0 = h * 64 + lane * 2;
            float v0 = __half2float(s_w[r][c0]);
            float v1 = __half2float(s_w[r][c0 + 1]);
            float ss = v0 * v0 + v1 * v1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
            }
            float rms = sqrtf(ss * (1.0f / 64.0f));
            float inv = (rms > 1e-8f) ? (1.0f / rms) : 0.0f;
            float u0 = v0 * inv;
            float u1 = v1 * inv;
            int q0 = (u0 < -0.9816f) ? 0 : ((u0 < 0.0f) ? 1 : ((u0 < 0.9816f) ? 2 : 3));
            int q1 = (u1 < -0.9816f) ? 0 : ((u1 < 0.0f) ? 1 : ((u1 < 0.9816f) ? 2 : 3));
            int p2 = (q0 & 3) | ((q1 & 3) << 2);
            int p2_odd = __shfl_xor_sync(0xFFFFFFFFu, p2, 1);
            size_t tile_idx = (size_t)blockIdx.x * k_stages + ks;
            if ((lane & 1) == 0) {
                w_q2[tile_idx * 2048 + (size_t)r * 16 + (lane >> 1)] = (uint8_t)(p2 | (p2_odd << 4));
            }
            if (lane == 0) {
                s_q2[tile_idx * 128 + r] = __float2half(rms);
            }
        }
    }
}

extern "C" {

void rad_cuda_exl3_to_int4_g32(
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    uint8_t* w_q4,
    half* s_q4,
    int K,
    int N,
    int bits,
    float wht_scale,
    cudaStream_t stream
) {
    dim3 dgrid(N / 128, K / 128);
    PF_DISPATCH_BITS(exl3_to_int4_g32_k, dgrid, trellis, suh, svh, w_q4, s_q4, K, N, wht_scale);
}

void rad_cuda_exl3_to_int2_g64(
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    uint8_t* w_q2,
    half* s_q2,
    int K,
    int N,
    int bits,
    float wht_scale,
    cudaStream_t stream
) {
    dim3 dgrid(N / 128, K / 128);
    PF_DISPATCH_BITS(exl3_to_int2_g64_k, dgrid, trellis, suh, svh, w_q2, s_q2, K, N, wht_scale);
}

}
