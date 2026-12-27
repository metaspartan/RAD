#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <algorithm>
#include <mutex>
#include <unordered_map>

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt32 = 0.1767766952966369f;
constexpr float kFp8WeightScale = 32.0f;
constexpr float kInvFp8WeightScale = 1.0f / 32.0f;
constexpr uint32_t kJangtMask = 0x8fff8fffu;
constexpr uint32_t kJangtOrb = 0x30003000u;

struct JangtRateInfo {
    uint32_t bits_x2;
    uint32_t mult;
    uint32_t mu0_bits;
    uint32_t mu1_bits;
    uint32_t inv_sd0_bits;
    uint32_t inv_sd1_bits;
};

constexpr JangtRateInfo kJangtRates[5] = {
    {2u,  590428815u,  975997952u,  973625856u, 1066498029u, 1066470590u},
    {3u, 2124823417u, 3104522240u,  972209152u, 1066498020u, 1066437080u},
    {4u,  636231159u, 3137594880u, 3158043328u, 1066498050u, 1066506414u},
    {5u,  636231159u, 3137594880u, 3158043328u, 1066498050u, 1066506414u},
    {6u,  668265263u, 3089367040u,  983143936u, 1066498020u, 1066489146u},
};

struct JangtConsts {
    uint32_t mult;
    float mu0, mu1, isd0, isd1;
    half2 h_inv;
    half2 h_bias;
    half2 h_inv_s;
    half2 h_bias_s;
};

static inline JangtConsts get_jangt_consts(int bits_x2) {
    const auto& r = kJangtRates[bits_x2 - 2];
    JangtConsts c{};
    c.mult = r.mult;
    memcpy(&c.mu0, &r.mu0_bits, 4);
    memcpy(&c.mu1, &r.mu1_bits, 4);
    memcpy(&c.isd0, &r.inv_sd0_bits, 4);
    memcpy(&c.isd1, &r.inv_sd1_bits, 4);
    c.h_inv = __floats2half2_rn(c.isd0, c.isd1);
    c.h_bias = __floats2half2_rn(-c.mu0 * c.isd0, -c.mu1 * c.isd1);
    c.h_inv_s = __floats2half2_rn(c.isd0 * kFp8WeightScale, c.isd1 * kFp8WeightScale);
    c.h_bias_s = __floats2half2_rn(-c.mu0 * c.isd0 * kFp8WeightScale, -c.mu1 * c.isd1 * kFp8WeightScale);
    return c;
}

static inline int jangt_words_for_k_host(int k, int bits_x2) {
    uint32_t t_last = (uint32_t)(k / 2) - 1u;
    uint32_t b2 = (uint32_t)bits_x2;
    uint32_t off = t_last * b2 - ((b2 & 1u) ? (t_last & 1u) : 0u);
    return (int)(((off + 12u + 31u) / 32u) + 1u);
}

static inline int jangt_padded_words_for_k_host(int k, int bits_x2) {
    return (jangt_words_for_k_host(k, bits_x2) + 3) & ~3;
}

__device__ __forceinline__ uint32_t ld_s_u32(const uint32_t* p) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#else
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint4 ld_s_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint4 ld_s_u4_256(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    r = ld_s_u4(p);
#endif
    return r;
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t atom_inc_acq_rel_gpu(uint32_t* p) {
    uint32_t old;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
#else
    old = atomicAdd(p, 1u);
#endif
    return old;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ void warp_fwht128(float& v0, float& v1, float& v2, float& v3) {
    float t0 = v0 + v1, t1 = v0 - v1;
    float t2 = v2 + v3, t3 = v2 - v3;
    v0 = t0 + t2; v2 = t0 - t2;
    v1 = t1 + t3; v3 = t1 - t3;
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float b0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float b1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float b2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float b3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        if ((lane & mask) == 0) {
            v0 += b0; v1 += b1; v2 += b2; v3 += b3;
        } else {
            v0 = b0 - v0; v1 = b1 - v1; v2 = b2 - v2; v3 = b3 - v3;
        }
    }
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

__device__ __forceinline__ float warp_fwht32(float v) {
    int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float b = __shfl_xor_sync(0xffffffffu, v, mask);
        v = ((lane & mask) == 0) ? (v + b) : (b - v);
    }
    return v * kInvSqrt32;
}

__device__ __forceinline__ float ds_swiglu(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = fminf(g, lim);
        u = fminf(fmaxf(u, -lim), lim);
    }
    if (g < -80.0f) return 0.0f;
    return (g / (1.0f + __expf(-g))) * u;
}

__device__ __forceinline__ uint32_t cvt_h2_e4m3x2(uint32_t h2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f16x2 t, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "r"(h2));
    return r;
#else
    half2 hv = *reinterpret_cast<const half2*>(&h2);
    float2 fv = __half22float2(hv);
    __nv_fp8_e4m3 q0(fminf(fmaxf(fv.x, -448.0f), 448.0f));
    __nv_fp8_e4m3 q1(fminf(fmaxf(fv.y, -448.0f), 448.0f));
    return (uint32_t)(*reinterpret_cast<const uint8_t*>(&q0)) |
           ((uint32_t)(*reinterpret_cast<const uint8_t*>(&q1)) << 8);
#endif
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


__device__ __forceinline__ uint8_t ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 1u;
    uint32_t bits = __float_as_uint(val);
    int exp = (int)((bits >> 23) & 0xffu) - 127;
    int mant = (int)(bits & ((1u << 23) - 1u));
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return (uint8_t)biased;
}

__device__ __host__ __forceinline__ size_t swz128x4_off(int r, int kb, int kb_pad) {
    size_t bm = (size_t)(r >> 7);
    size_t bk = (size_t)(kb >> 2);
    size_t kb4 = (size_t)(kb_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           (size_t)(r & 31) * 16ULL +
           (size_t)((r >> 5) & 3) * 4ULL +
           (size_t)(kb & 3);
}

__device__ __forceinline__ float ue8m0_f32(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float((uint32_t)s << 23);
}

template <int BITS>
__global__ void __launch_bounds__(256, 4) k_affine_embed_to_mhc_bf16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ streams,
    int M,
    int D
) {
    int m = blockIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || k >= D) return;
    int tok = ids[m];
    int row_words = (D * BITS) >> 5;
    int groups = D >> 6;
    int g = k >> 6;
    float s = __bfloat162float(__ldg(sc + (size_t)tok * groups + g));
    float b = __bfloat162float(__ldg(bi + (size_t)tok * groups + g));
    const uint32_t* wr = w + (size_t)tok * row_words;
    uint32_t q = 0u;
    if constexpr (BITS == 8) {
        q = (__ldg(wr + (k >> 2)) >> ((k & 3) * 8)) & 0xffu;
    } else {
        int bit = k * 6;
        int wi = bit >> 5;
        int sh = bit & 31;
        uint32_t v = __ldg(wr + wi) >> sh;
        if (sh > 26) v |= __ldg(wr + wi + 1) << (32 - sh);
        q = v & 0x3fu;
    }
    __nv_bfloat16 out_v = __float2bfloat16(fmaf((float)q, s, b));
    __nv_bfloat16* sr = streams + (size_t)m * 4 * D;
    sr[0 * D + k] = out_v;
    sr[1 * D + k] = out_v;
    sr[2 * D + k] = out_v;
    sr[3 * D + k] = out_v;
}

template <int BITS>
__global__ void __launch_bounds__(256, 4) k_affine_dequant_bf16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * K;
    if (idx >= tot) return;
    int n = (int)(idx / K);
    int k = (int)(idx - (size_t)n * K);
    int row_words = (K * BITS) >> 5;
    int groups = K >> 6;
    int g = k >> 6;
    float s = __bfloat162float(__ldg(sc + (size_t)n * groups + g));
    float b = __bfloat162float(__ldg(bi + (size_t)n * groups + g));
    const uint32_t* wr = w + (size_t)n * row_words;
    uint32_t q = 0u;
    if constexpr (BITS == 8) {
        q = (__ldg(wr + (k >> 2)) >> ((k & 3) * 8)) & 0xffu;
    } else {
        int bit = k * 6;
        int wi = bit >> 5;
        int sh = bit & 31;
        uint32_t v = __ldg(wr + wi) >> sh;
        if (sh > 26) v |= __ldg(wr + wi + 1) << (32 - sh);
        q = v & 0x3fu;
    }
    out[idx] = __float2bfloat16(fmaf((float)q, s, b));
}

template <int BITS, int MAX_M>
__global__ void __launch_bounds__(256, MAX_M <= 16 ? 4 : 2) k_affine_lm_head_f16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const half* __restrict__ x,
    half* __restrict__ logits,
    int M,
    int N,
    int K
) {
    constexpr int K_TILE = 512;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp;
    int groups = K >> 6;
    int row_words = (K * BITS) >> 5;
    int safe_row = (row < N) ? row : (N - 1);
    const uint32_t* wr = w + (size_t)safe_row * row_words;
    const __nv_bfloat16* scr = sc + (size_t)safe_row * groups;
    const __nv_bfloat16* bir = bi + (size_t)safe_row * groups;

    __shared__ alignas(16) uint4 s_xh[MAX_M][2][32];
    __shared__ alignas(16) uint32_t s_w6[BITS == 6 ? 8 : 1][BITS == 6 ? 96 : 1];

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int g_in_tile = lane >> 2;
    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        int tot_u4 = M * 64;
        for (int idx = tid; idx < tot_u4; idx += 256) {
            int m = idx >> 6;
            int c8 = idx & 63;
            int lane_dst = c8 >> 1;
            int h_idx = c8 & 1;
            s_xh[m][h_idx][lane_dst] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K + k0 + c8 * 8));
        }
        __syncthreads();

        if (row < N) {
            int g_abs = (k0 >> 6) + g_in_tile;
            float s = __bfloat162float(__ldg(scr + g_abs));
            float b = __bfloat162float(__ldg(bir + g_abs));
            float qv[16];
            if constexpr (BITS == 8) {
                const uint4* wp4 = reinterpret_cast<const uint4*>(wr + (k0 >> 2));
                uint4 v = ld_s_u4_256(wp4 + lane);
                uint32_t uu[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qv[i * 4 + 0] = fmaf((float)( uu[i]        & 0xffu), s, b);
                    qv[i * 4 + 1] = fmaf((float)((uu[i] >>  8) & 0xffu), s, b);
                    qv[i * 4 + 2] = fmaf((float)((uu[i] >> 16) & 0xffu), s, b);
                    qv[i * 4 + 3] = fmaf((float)((uu[i] >> 24) & 0xffu), s, b);
                }
            } else {
                const uint32_t* wtile = wr + (k0 >> 6) * 12;
                if (lane < 24) {
                    reinterpret_cast<uint4*>(s_w6[warp])[lane] = ld_s_u4_256(reinterpret_cast<const uint4*>(wtile) + lane);
                }
                __syncwarp();
                uint32_t w0 = s_w6[warp][lane * 3 + 0];
                uint32_t w1 = s_w6[warp][lane * 3 + 1];
                uint32_t w2 = s_w6[warp][lane * 3 + 2];
                qv[ 0] = fmaf((float)( w0        & 63u), s, b);
                qv[ 1] = fmaf((float)((w0 >>  6) & 63u), s, b);
                qv[ 2] = fmaf((float)((w0 >> 12) & 63u), s, b);
                qv[ 3] = fmaf((float)((w0 >> 18) & 63u), s, b);
                qv[ 4] = fmaf((float)((w0 >> 24) & 63u), s, b);
                qv[ 5] = fmaf((float)(((w0 >> 30) | (w1 << 2)) & 63u), s, b);
                qv[ 6] = fmaf((float)((w1 >>  4) & 63u), s, b);
                qv[ 7] = fmaf((float)((w1 >> 10) & 63u), s, b);
                qv[ 8] = fmaf((float)((w1 >> 16) & 63u), s, b);
                qv[ 9] = fmaf((float)((w1 >> 22) & 63u), s, b);
                qv[10] = fmaf((float)(((w1 >> 28) | (w2 << 4)) & 63u), s, b);
                qv[11] = fmaf((float)((w2 >>  2) & 63u), s, b);
                qv[12] = fmaf((float)((w2 >>  8) & 63u), s, b);
                qv[13] = fmaf((float)((w2 >> 14) & 63u), s, b);
                qv[14] = fmaf((float)((w2 >> 20) & 63u), s, b);
                qv[15] = fmaf((float)((w2 >> 26) & 63u), s, b);
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float a = acc[m];
                    uint4 u0 = s_xh[m][0][lane];
                    uint4 u1 = s_xh[m][1][lane];
                    float2 h0 = __half22float2(*reinterpret_cast<const half2*>(&u0.x));
                    float2 h1 = __half22float2(*reinterpret_cast<const half2*>(&u0.y));
                    float2 h2 = __half22float2(*reinterpret_cast<const half2*>(&u0.z));
                    float2 h3 = __half22float2(*reinterpret_cast<const half2*>(&u0.w));
                    float2 h4 = __half22float2(*reinterpret_cast<const half2*>(&u1.x));
                    float2 h5 = __half22float2(*reinterpret_cast<const half2*>(&u1.y));
                    float2 h6 = __half22float2(*reinterpret_cast<const half2*>(&u1.z));
                    float2 h7 = __half22float2(*reinterpret_cast<const half2*>(&u1.w));
                    a = fmaf(h0.x, qv[ 0], a); a = fmaf(h0.y, qv[ 1], a);
                    a = fmaf(h1.x, qv[ 2], a); a = fmaf(h1.y, qv[ 3], a);
                    a = fmaf(h2.x, qv[ 4], a); a = fmaf(h2.y, qv[ 5], a);
                    a = fmaf(h3.x, qv[ 6], a); a = fmaf(h3.y, qv[ 7], a);
                    a = fmaf(h4.x, qv[ 8], a); a = fmaf(h4.y, qv[ 9], a);
                    a = fmaf(h5.x, qv[10], a); a = fmaf(h5.y, qv[11], a);
                    a = fmaf(h6.x, qv[12], a); a = fmaf(h6.y, qv[13], a);
                    a = fmaf(h7.x, qv[14], a); a = fmaf(h7.y, qv[15], a);
                    acc[m] = a;
                }
            }
        }
        __syncthreads();
    }
    if (row < N) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float v = warp_sum(acc[m]);
                if (lane == 0) logits[(size_t)m * N + row] = __float2half(v);
            }
        }
    }
}

template <int BITS>
__global__ void __launch_bounds__(256, 4) k_affine_to_int2_g64(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    uint8_t* __restrict__ w_q2,
    half* __restrict__ s_q2,
    int N,
    int K
) {
    int g_total = K >> 6;
    size_t blk_idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot_blks = (size_t)N * g_total;
    if (blk_idx >= tot_blks) return;
    int r = (int)(blk_idx / g_total);
    int g = (int)(blk_idx - (size_t)r * g_total);
    int nb = r >> 7;
    int r_loc = r & 127;
    size_t tile_idx = (size_t)nb * g_total + g;
    int row_words = (K * BITS) >> 5;
    float s = __bfloat162float(sc[(size_t)r * g_total + g]);
    float b = __bfloat162float(bi[(size_t)r * g_total + g]);
    const uint32_t* wr = w + (size_t)r * row_words;
    float vals[64];
    float ss = 0.0f;
    for (int i = 0; i < 64; ++i) {
        int c = (g << 6) + i;
        uint32_t q = 0u;
        if constexpr (BITS == 8) {
            q = (wr[c >> 2] >> ((c & 3) * 8)) & 0xffu;
        } else {
            int bit = c * 6;
            int wi = bit >> 5;
            int sh = bit & 31;
            uint32_t v = wr[wi] >> sh;
            if (sh > 26) v |= wr[wi + 1] << (32 - sh);
            q = v & 0x3fu;
        }
        float wf = fmaf((float)q, s, b);
        vals[i] = wf;
        ss = fmaf(wf, wf, ss);
    }
    float rms = sqrtf(ss * (1.0f / 64.0f));
    float inv2 = (rms > 1e-8f) ? (1.0f / rms) : 0.0f;
    s_q2[tile_idx * 128 + r_loc] = __float2half(rms);
    uint8_t* dst = w_q2 + tile_idx * 2048 + (size_t)r_loc * 16;
    for (int j = 0; j < 16; ++j) {
        uint8_t pk = 0u;
        for (int u = 0; u < 4; ++u) {
            float vn = vals[j * 4 + u] * inv2;
            uint8_t q2 = (vn < -0.9816f) ? 0u : ((vn < 0.0f) ? 1u : ((vn < 0.9816f) ? 2u : 3u));
            pk |= (q2 << (u * 2));
        }
        dst[j] = pk;
    }
}

__global__ void __launch_bounds__(64, 8) k_dspark_extract_top512_f16(
    const half* __restrict__ logits,
    int32_t* __restrict__ cand_ids,
    int M,
    int N
) {
    int m = blockIdx.x;
    int seg = blockIdx.y;
    if (m >= M) return;
    int tid = threadIdx.x;
    const half* row = logits + (size_t)m * N;
    float v0 = -1e30f, v1 = -1e30f;
    int i0 = 0, i1 = 0;
    auto push2 = [&](float val, int idx) {
        if (val > v1) {
            if (val > v0) {
                v1 = v0; i1 = i0; v0 = val; i0 = idx;
            } else {
                v1 = val; i1 = idx;
            }
        }
    };
    int n8 = N >> 3;
    int chunk = (n8 + 3) >> 2;
    int beg = seg * chunk;
    int end = min(n8, beg + chunk);
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (int u = beg + tid; u < end; u += 64) {
        uint4 q = __ldg(row8 + u);
        int base = u << 3;
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&q.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&q.w));
        push2(f0.x, base + 0);
        push2(f0.y, base + 1);
        push2(f1.x, base + 2);
        push2(f1.y, base + 3);
        push2(f2.x, base + 4);
        push2(f2.y, base + 5);
        push2(f3.x, base + 6);
        push2(f3.y, base + 7);
    }
    if (seg == 3) {
        for (int v = (n8 << 3) + tid; v < N; v += 64) {
            push2(__half2float(__ldg(row + v)), v);
        }
    }
    int32_t* dst = cand_ids + (size_t)m * 512 + seg * 128;
    dst[tid * 2 + 0] = i0;
    dst[tid * 2 + 1] = i1;
}

template <int BITS>
__global__ void __launch_bounds__(256, 4) k_build_dspark_head_i2_g64(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    uint32_t* __restrict__ out_w_i2,
    half* __restrict__ out_s_i2,
    int V_local,
    int K
) {
    int groups = K >> 6;
    int n_gt = groups >> 2;
    int row_words = (K * BITS) >> 5;
    int warp_g = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int tot_g = V_local * groups;
    if (warp_g >= tot_g) return;

    int row = warp_g / groups;
    int g = warp_g - row * groups;
    const uint32_t* wr = w + (size_t)row * row_words;
    int k0 = (g << 6) + (lane << 1);
    float s = __bfloat162float(__ldg(sc + (size_t)row * groups + g));
    float b = __bfloat162float(__ldg(bi + (size_t)row * groups + g));
    float w0, w1;
    if constexpr (BITS == 8) {
        uint32_t word = __ldg(wr + (k0 >> 2));
        int sh = (k0 & 2) * 8;
        w0 = fmaf((float)((word >> sh) & 0xFFu), s, b);
        w1 = fmaf((float)((word >> (sh + 8)) & 0xFFu), s, b);
    } else {
        auto get6 = [&](int k) -> uint32_t {
            int bit = k * 6;
            int wi = bit >> 5;
            int sh = bit & 31;
            uint32_t v = __ldg(wr + wi) >> sh;
            if (sh > 26) v |= __ldg(wr + wi + 1) << (32 - sh);
            return v & 63u;
        };
        w0 = fmaf((float)get6(k0), s, b);
        w1 = fmaf((float)get6(k0 + 1), s, b);
    }
    float sq = warp_sum(w0 * w0 + w1 * w1);
    float rms = sqrtf(sq * (1.0f / 64.0f));
    float qsc = (rms > 1e-8f) ? (0.503f * rms) : 0.0f;
    float thr = 2.0f * qsc;
    uint32_t c0 = (w0 >= 0.0f) ? ((w0 >= thr) ? 3u : 2u) : ((w0 <= -thr) ? 0u : 1u);
    uint32_t c1 = (w1 >= 0.0f) ? ((w1 >= thr) ? 3u : 2u) : ((w1 <= -thr) ? 0u : 1u);
    uint32_t pk = (c0 | (c1 << 2)) << ((lane & 7) * 4);
    pk |= __shfl_xor_sync(0xffffffffu, pk, 1);
    pk |= __shfl_xor_sync(0xffffffffu, pk, 2);
    pk |= __shfl_xor_sync(0xffffffffu, pk, 4);
    int tile = row >> 3;
    int swz_lane = ((row & 7) << 2) | (g & 3);
    size_t swz_idx = ((size_t)tile * n_gt + (g >> 2)) * 32ULL + swz_lane;
    if ((lane & 7) == 0) {
        out_w_i2[swz_idx * 4ULL + (lane >> 3)] = pk;
    }
    if (lane == 0) {
        out_s_i2[swz_idx] = __float2half(qsc);
    }
}

__global__ void __launch_bounds__(256, 4) k_dspark_quant_x_i8_g64_f16(
    const half* __restrict__ x,
    int8_t* __restrict__ out_xq,
    float* __restrict__ out_xsc,
    int M,
    int K
) {
    int groups = K >> 6;
    int warp_g = ((int)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_g >= M * groups) return;
    int m = warp_g / groups;
    int g = warp_g - m * groups;
    half2 h2 = *reinterpret_cast<const half2*>(x + (size_t)m * K + (g << 6) + (lane << 1));
    float2 f = __half22float2(h2);
    float am = warp_max(fmaxf(fabsf(f.x), fabsf(f.y)));
    float sc = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 1.0f;
    float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    int8_t q0 = (int8_t)max(-127, min(127, __float2int_rn(f.x * inv)));
    int8_t q1 = (int8_t)max(-127, min(127, __float2int_rn(f.y * inv)));
    uint16_t q2 = (uint16_t)(uint8_t)q0 | ((uint16_t)(uint8_t)q1 << 8);
    reinterpret_cast<uint16_t*>(out_xq + (size_t)m * K + (g << 6))[lane] = q2;
    if (lane == 0) out_xsc[warp_g] = sc;
}

template <int MAX_M>
__global__ void __launch_bounds__(256, 2) k_dspark_head_i2_dp4a_f16(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_sc,
    const uint32_t* __restrict__ w_i2,
    const half* __restrict__ s_i2,
    half* __restrict__ out_logits,
    int M,
    int V_local
) {
    __shared__ int32_t s_i2_lut[256];
    __shared__ alignas(16) uint4 s_xq[MAX_M][16][4];
    __shared__ float s_xsc[MAX_M][16];
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int lane16 = tid & 15;
    uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;

    {
        int8_t c0 = (int8_t)(((tid >> 0) & 3) * 2 - 3);
        int8_t c1 = (int8_t)(((tid >> 2) & 3) * 2 - 3);
        int8_t c2 = (int8_t)(((tid >> 4) & 3) * 2 - 3);
        int8_t c3 = (int8_t)(((tid >> 6) & 3) * 2 - 3);
        uint32_t p = (uint32_t)(uint8_t)c0 |
                     ((uint32_t)(uint8_t)c1 << 8) |
                     ((uint32_t)(uint8_t)c2 << 16) |
                     ((uint32_t)(uint8_t)c3 << 24);
        s_i2_lut[tid] = (int32_t)p;
    }

    int v = (int)blockIdx.x * 16 + hw;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint4* wv4 = (v < V_local) ? reinterpret_cast<const uint4*>(w_i2 + (size_t)v * 320ULL) : nullptr;
    const half* sv = (v < V_local) ? (s_i2 + (size_t)v * 80ULL) : nullptr;

    for (int gt = 0; gt < 5; ++gt) {
        int g0 = gt << 4;
        int tot_u4 = M * 64;
        for (int idx = tid; idx < tot_u4; idx += 256) {
            int m = idx >> 6;
            int g_in = (idx >> 2) & 15;
            int q = idx & 3;
            s_xq[m][g_in][q] = reinterpret_cast<const uint4*>(
                x_q + (size_t)m * 5120ULL + ((g0 + g_in) << 6))[q];
        }
        for (int idx = tid; idx < M * 16; idx += 256) {
            int m = idx >> 4;
            int g_in = idx & 15;
            s_xsc[m][g_in] = x_sc[(size_t)m * 80ULL + g0 + g_in];
        }
        __syncthreads();

        if (v < V_local) {
            int g = g0 + lane16;
            uint4 wq = ld_s_u4_256(wv4 + g);
            float wsc_f = __half2float(__ldg(sv + g));
            uint32_t wu[4] = {wq.x, wq.y, wq.z, wq.w};
            int32_t dacc[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) dacc[m] = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t u = wu[q];
                int32_t w0 = s_i2_lut[u & 255u];
                int32_t w1 = s_i2_lut[(u >> 8) & 255u];
                int32_t w2 = s_i2_lut[(u >> 16) & 255u];
                int32_t w3 = s_i2_lut[u >> 24];
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        uint4 x4 = s_xq[m][lane16][q];
                        int a = dacc[m];
                        a = __dp4a(w0, (int)x4.x, a);
                        a = __dp4a(w1, (int)x4.y, a);
                        a = __dp4a(w2, (int)x4.z, a);
                        a = __dp4a(w3, (int)x4.w, a);
                        dacc[m] = a;
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) acc[m] = fmaf((float)dacc[m], wsc_f * s_xsc[m][lane16], acc[m]);
            }
        }
        __syncthreads();
    }

    if (v >= V_local) return;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s = acc[m];
            s += __shfl_xor_sync(hw_mask, s, 8);
            s += __shfl_xor_sync(hw_mask, s, 4);
            s += __shfl_xor_sync(hw_mask, s, 2);
            s += __shfl_xor_sync(hw_mask, s, 1);
            if (lane16 == 0) out_logits[(size_t)m * V_local + v] = __float2half(s);
        }
    }
}

template <int MAX_M, bool HALF_M = false>
__global__ void __launch_bounds__(256, 3) k_dspark_head_i2_tc_f16(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ x_sc,
    const uint32_t* __restrict__ w_i2,
    const half* __restrict__ s_i2,
    half* __restrict__ out_logits,
    int M,
    int V_local
) {
    constexpr int M_TILES = HALF_M ? 1 : (MAX_M / 16);
    constexpr int SMEM_M = HALF_M ? 8 : MAX_M;
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    __shared__ int32_t s_i2_lut[256];
    __shared__ alignas(16) uint32_t s_xq[4][SMEM_M][16];
    __shared__ float s_xsc[4][SMEM_M];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    {
        int8_t c0 = (int8_t)(((tid >> 0) & 3) * 2 - 3);
        int8_t c1 = (int8_t)(((tid >> 2) & 3) * 2 - 3);
        int8_t c2 = (int8_t)(((tid >> 4) & 3) * 2 - 3);
        int8_t c3 = (int8_t)(((tid >> 6) & 3) * 2 - 3);
        uint32_t p = (uint32_t)(uint8_t)c0 |
                     ((uint32_t)(uint8_t)c1 << 8) |
                     ((uint32_t)(uint8_t)c2 << 16) |
                     ((uint32_t)(uint8_t)c3 << 24);
        s_i2_lut[tid] = (int32_t)p;
    }

    int v0 = (int)blockIdx.x * 64 + warp * 8;
    bool valid_row = (v0 + g < V_local);
    int tile = ((int)blockIdx.x << 3) + warp;
    const uint4* w_tile_base = reinterpret_cast<const uint4*>(w_i2) + (size_t)tile * 640ULL + lane;
    const half* s_tile_base = s_i2 + (size_t)tile * 640ULL + lane;

    float acc[M_TILES][ACC_LEN];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        acc[mi][0] = 0.0f; acc[mi][1] = 0.0f;
        if constexpr (!HALF_M) {
            acc[mi][2] = 0.0f; acc[mi][3] = 0.0f;
        }
    }

    int tot_u4 = M * 16;
    int tot_sc = M * 4;
    int sh_b = t << 3;

    uint4 pf_w = valid_row ? ld_s_u4_256(w_tile_base) : make_uint4(0u, 0u, 0u, 0u);
    float pf_s = valid_row ? __half2float(__ldg(s_tile_base)) : 0.0f;

#pragma unroll 1
    for (int gt = 0; gt < 20; ++gt) {
        int g0 = gt << 2;
        for (int idx = tid; idx < tot_u4; idx += 256) {
            int m = idx >> 4;
            int gi = (idx >> 2) & 3;
            int q = idx & 3;
            uint4 x4 = reinterpret_cast<const uint4*>(
                x_q + (size_t)m * 5120ULL + ((g0 + gi) << 6))[q];
            *reinterpret_cast<uint4*>(&s_xq[gi][m][q << 2]) = x4;
        }
        for (int idx = tid; idx < tot_sc; idx += 256) {
            int m = idx >> 2;
            int gi = idx & 3;
            s_xsc[gi][m] = x_sc[(size_t)m * 80ULL + g0 + gi];
        }
        __syncthreads();

        uint4 wq_t = pf_w;
        float wsc_t = pf_s;
        if (gt + 1 < 20 && valid_row) {
            pf_w = ld_s_u4_256(w_tile_base + (size_t)(gt + 1) * 32ULL);
            pf_s = __half2float(__ldg(s_tile_base + (size_t)(gt + 1) * 32ULL));
        }

#pragma unroll
        for (int gi = 0; gi < 4; ++gi) {
            int src_lane = (g << 2) | gi;
            uint32_t wx = __shfl_sync(0xffffffffu, wq_t.x, src_lane);
            uint32_t wy = __shfl_sync(0xffffffffu, wq_t.y, src_lane);
            uint32_t wz = __shfl_sync(0xffffffffu, wq_t.z, src_lane);
            uint32_t ww = __shfl_sync(0xffffffffu, wq_t.w, src_lane);
            uint32_t b0 = (uint32_t)s_i2_lut[(wx >> sh_b) & 255u];
            uint32_t b1 = (uint32_t)s_i2_lut[(wy >> sh_b) & 255u];
            uint32_t b2 = (uint32_t)s_i2_lut[(wz >> sh_b) & 255u];
            uint32_t b3 = (uint32_t)s_i2_lut[(ww >> sh_b) & 255u];
            float wsc0 = __shfl_sync(0xffffffffu, wsc_t, ((t * 2 + 0) << 2) | gi);
            float wsc1 = __shfl_sync(0xffffffffu, wsc_t, ((t * 2 + 1) << 2) | gi);

#pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int r0 = mi * 16 + g;
                int r1 = r0 + 8;
                const uint32_t* xr0 = (r0 < M) ? s_xq[gi][r0] : nullptr;
                const uint32_t* xr1 = (!HALF_M && r1 < M) ? s_xq[gi][r1] : nullptr;
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                uint32_t a0 = xr0 ? xr0[t] : 0u;
                uint32_t a1 = xr1 ? xr1[t] : 0u;
                uint32_t a2 = xr0 ? xr0[4 + t] : 0u;
                uint32_t a3 = xr1 ? xr1[4 + t] : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                      "r"(c0), "r"(c1), "r"(c2), "r"(c3));
                uint32_t d0 = xr0 ? xr0[8 + t] : 0u;
                uint32_t d1 = xr1 ? xr1[8 + t] : 0u;
                uint32_t d2 = xr0 ? xr0[12 + t] : 0u;
                uint32_t d3 = xr1 ? xr1[12 + t] : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(d0), "r"(d1), "r"(d2), "r"(d3), "r"(b2), "r"(b3),
                      "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#endif
                float xsc0 = (r0 < M) ? s_xsc[gi][r0] : 0.0f;
                acc[mi][0] = fmaf((float)c0, xsc0 * wsc0, acc[mi][0]);
                acc[mi][1] = fmaf((float)c1, xsc0 * wsc1, acc[mi][1]);
                if constexpr (!HALF_M) {
                    float xsc1 = (r1 < M) ? s_xsc[gi][r1] : 0.0f;
                    acc[mi][2] = fmaf((float)c2, xsc1 * wsc0, acc[mi][2]);
                    acc[mi][3] = fmaf((float)c3, xsc1 * wsc1, acc[mi][3]);
                }
            }
        }
        __syncthreads();
    }

    int col0 = v0 + t * 2;
    int col1 = col0 + 1;
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int r0 = mi * 16 + g;
        int r1 = r0 + 8;
        if (r0 < M) {
            if (col0 < V_local) out_logits[(size_t)r0 * V_local + col0] = __float2half(acc[mi][0]);
            if (col1 < V_local) out_logits[(size_t)r0 * V_local + col1] = __float2half(acc[mi][1]);
        }
        if constexpr (!HALF_M) {
            if (r1 < M) {
                if (col0 < V_local) out_logits[(size_t)r1 * V_local + col0] = __float2half(acc[mi][2]);
                if (col1 < V_local) out_logits[(size_t)r1 * V_local + col1] = __float2half(acc[mi][3]);
            }
        }
    }
}

template <int BITS, bool SCATTER_LOGITS = false>
__global__ void __launch_bounds__(128, 8) k_dspark_rescore_affine_f16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const half* __restrict__ x,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_scores,
    half* __restrict__ logits_out,
    int M,
    int N,
    int K
) {
    int m = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int ci = blockIdx.x * 4 + warp;
    if (m >= M || ci >= 512) return;
    int row = __ldg(cand_ids + (size_t)m * 512 + ci);
    if (row < 0 || row >= N) {
        if constexpr (!SCATTER_LOGITS) {
            if (lane == 0) cand_scores[(size_t)m * 512 + ci] = -1e30f;
        }
        return;
    }
    int groups = K >> 6;
    int row_words = (K * BITS) >> 5;
    const uint32_t* wr = w + (size_t)row * row_words;
    const __nv_bfloat16* scr = sc + (size_t)row * groups;
    const __nv_bfloat16* bir = bi + (size_t)row * groups;
    const half* xm = x + (size_t)m * K;
    __shared__ alignas(16) uint32_t s_w6[BITS == 6 ? 4 : 1][BITS == 6 ? 96 : 1];
    float acc = 0.0f;
    int g_in_tile = lane >> 2;
    uint4 v_cur = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (BITS == 8) {
        if (0 < K) v_cur = ld_s_u4_256(reinterpret_cast<const uint4*>(wr) + lane);
    }
    for (int k0 = 0; k0 < K; k0 += 512) {
        int g_abs = (k0 >> 6) + g_in_tile;
        float s = __bfloat162float(__ldg(scr + g_abs));
        float b = __bfloat162float(__ldg(bir + g_abs));
        uint4 v_nxt = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (BITS == 8) {
            if (k0 + 512 < K) v_nxt = ld_s_u4_256(reinterpret_cast<const uint4*>(wr + ((k0 + 512) >> 2)) + lane);
        }
        const uint4* x4 = reinterpret_cast<const uint4*>(xm + k0);
        uint4 xa = __ldg(x4 + (lane << 1));
        uint4 xb = __ldg(x4 + (lane << 1) + 1);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xa.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xa.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xa.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xa.w));
        float2 f4 = __half22float2(*reinterpret_cast<const half2*>(&xb.x));
        float2 f5 = __half22float2(*reinterpret_cast<const half2*>(&xb.y));
        float2 f6 = __half22float2(*reinterpret_cast<const half2*>(&xb.z));
        float2 f7 = __half22float2(*reinterpret_cast<const half2*>(&xb.w));
        float qv[16];
        if constexpr (BITS == 8) {
            uint32_t uu[4] = {v_cur.x, v_cur.y, v_cur.z, v_cur.w};
            v_cur = v_nxt;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i * 4 + 0] = fmaf((float)( uu[i]        & 0xffu), s, b);
                qv[i * 4 + 1] = fmaf((float)((uu[i] >>  8) & 0xffu), s, b);
                qv[i * 4 + 2] = fmaf((float)((uu[i] >> 16) & 0xffu), s, b);
                qv[i * 4 + 3] = fmaf((float)((uu[i] >> 24) & 0xffu), s, b);
            }
        } else {
            const uint32_t* wtile = wr + (k0 >> 6) * 12;
            if (lane < 24) {
                reinterpret_cast<uint4*>(s_w6[warp])[lane] = ld_s_u4_256(reinterpret_cast<const uint4*>(wtile) + lane);
            }
            __syncwarp();
            uint32_t w0 = s_w6[warp][lane * 3 + 0];
            uint32_t w1 = s_w6[warp][lane * 3 + 1];
            uint32_t w2 = s_w6[warp][lane * 3 + 2];
            qv[ 0] = fmaf((float)( w0        & 63u), s, b);
            qv[ 1] = fmaf((float)((w0 >>  6) & 63u), s, b);
            qv[ 2] = fmaf((float)((w0 >> 12) & 63u), s, b);
            qv[ 3] = fmaf((float)((w0 >> 18) & 63u), s, b);
            qv[ 4] = fmaf((float)((w0 >> 24) & 63u), s, b);
            qv[ 5] = fmaf((float)(((w0 >> 30) | (w1 << 2)) & 63u), s, b);
            qv[ 6] = fmaf((float)((w1 >>  4) & 63u), s, b);
            qv[ 7] = fmaf((float)((w1 >> 10) & 63u), s, b);
            qv[ 8] = fmaf((float)((w1 >> 16) & 63u), s, b);
            qv[ 9] = fmaf((float)((w1 >> 22) & 63u), s, b);
            qv[10] = fmaf((float)(((w1 >> 28) | (w2 << 4)) & 63u), s, b);
            qv[11] = fmaf((float)((w2 >>  2) & 63u), s, b);
            qv[12] = fmaf((float)((w2 >>  8) & 63u), s, b);
            qv[13] = fmaf((float)((w2 >> 14) & 63u), s, b);
            qv[14] = fmaf((float)((w2 >> 20) & 63u), s, b);
            qv[15] = fmaf((float)((w2 >> 26) & 63u), s, b);
        }
        acc = fmaf(f0.x, qv[ 0], acc); acc = fmaf(f0.y, qv[ 1], acc);
        acc = fmaf(f1.x, qv[ 2], acc); acc = fmaf(f1.y, qv[ 3], acc);
        acc = fmaf(f2.x, qv[ 4], acc); acc = fmaf(f2.y, qv[ 5], acc);
        acc = fmaf(f3.x, qv[ 6], acc); acc = fmaf(f3.y, qv[ 7], acc);
        acc = fmaf(f4.x, qv[ 8], acc); acc = fmaf(f4.y, qv[ 9], acc);
        acc = fmaf(f5.x, qv[10], acc); acc = fmaf(f5.y, qv[11], acc);
        acc = fmaf(f6.x, qv[12], acc); acc = fmaf(f6.y, qv[13], acc);
        acc = fmaf(f7.x, qv[14], acc); acc = fmaf(f7.y, qv[15], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (SCATTER_LOGITS) {
            logits_out[(size_t)m * N + row] = __float2half(acc);
        } else {
            cand_scores[(size_t)m * 512 + ci] = acc;
        }
    }
}

template <int BITS, int MAX_M>
__global__ void __launch_bounds__(256, 4) k_affine_sparse_nblks_f16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const half* __restrict__ x,
    half* __restrict__ logits,
    const int32_t* __restrict__ active_nblks,
    const int32_t* __restrict__ d_n_act,
    int M,
    int N,
    int K
) {
    int slot = blockIdx.x;
    if (slot >= *d_n_act) return;
    int nb = active_nblks[slot];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row_base = nb * 128 + blockIdx.y * 8;
    int row = row_base + warp;
    if (row >= N) return;
    int groups = K >> 6;
    int row_words = (K * BITS) >> 5;
    const uint32_t* wr = w + (size_t)row * row_words;
    const __nv_bfloat16* scr = sc + (size_t)row * groups;
    const __nv_bfloat16* bir = bi + (size_t)row * groups;

    __shared__ alignas(16) float4 s_xf[MAX_M][4][32];
    __shared__ alignas(16) uint32_t s_w6[BITS == 6 ? 8 : 1][BITS == 6 ? 96 : 1];

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int g_in_tile = lane >> 2;
    for (int k0 = 0; k0 < K; k0 += 512) {
        int tot_u4 = M * 64;
        for (int idx = tid; idx < tot_u4; idx += 256) {
            int m = idx >> 6;
            int c8 = idx & 63;
            int lane_dst = c8 >> 1;
            int h_idx = c8 & 1;
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K + k0 + c8 * 8));
            float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
            float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
            s_xf[m][h_idx * 2 + 0][lane_dst] = make_float4(a0.x, a0.y, a1.x, a1.y);
            s_xf[m][h_idx * 2 + 1][lane_dst] = make_float4(a2.x, a2.y, a3.x, a3.y);
        }
        __syncthreads();

        int g_abs = (k0 >> 6) + g_in_tile;
        float s = __bfloat162float(__ldg(scr + g_abs));
        float b = __bfloat162float(__ldg(bir + g_abs));
        float qv[16];
        if constexpr (BITS == 8) {
            uint4 v = ld_s_u4(reinterpret_cast<const uint4*>(wr + (k0 >> 2)) + lane);
            uint32_t uu[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i * 4 + 0] = fmaf((float)( uu[i]        & 0xffu), s, b);
                qv[i * 4 + 1] = fmaf((float)((uu[i] >>  8) & 0xffu), s, b);
                qv[i * 4 + 2] = fmaf((float)((uu[i] >> 16) & 0xffu), s, b);
                qv[i * 4 + 3] = fmaf((float)((uu[i] >> 24) & 0xffu), s, b);
            }
        } else {
            const uint32_t* wtile = wr + (k0 >> 6) * 12;
            if (lane < 24) {
                reinterpret_cast<uint4*>(s_w6[warp])[lane] = ld_s_u4(reinterpret_cast<const uint4*>(wtile) + lane);
            }
            __syncwarp();
            uint32_t w0 = s_w6[warp][lane * 3 + 0];
            uint32_t w1 = s_w6[warp][lane * 3 + 1];
            uint32_t w2 = s_w6[warp][lane * 3 + 2];
            qv[ 0] = fmaf((float)( w0        & 63u), s, b);
            qv[ 1] = fmaf((float)((w0 >>  6) & 63u), s, b);
            qv[ 2] = fmaf((float)((w0 >> 12) & 63u), s, b);
            qv[ 3] = fmaf((float)((w0 >> 18) & 63u), s, b);
            qv[ 4] = fmaf((float)((w0 >> 24) & 63u), s, b);
            qv[ 5] = fmaf((float)(((w0 >> 30) | (w1 << 2)) & 63u), s, b);
            qv[ 6] = fmaf((float)((w1 >>  4) & 63u), s, b);
            qv[ 7] = fmaf((float)((w1 >> 10) & 63u), s, b);
            qv[ 8] = fmaf((float)((w1 >> 16) & 63u), s, b);
            qv[ 9] = fmaf((float)((w1 >> 22) & 63u), s, b);
            qv[10] = fmaf((float)(((w1 >> 28) | (w2 << 4)) & 63u), s, b);
            qv[11] = fmaf((float)((w2 >>  2) & 63u), s, b);
            qv[12] = fmaf((float)((w2 >>  8) & 63u), s, b);
            qv[13] = fmaf((float)((w2 >> 14) & 63u), s, b);
            qv[14] = fmaf((float)((w2 >> 20) & 63u), s, b);
            qv[15] = fmaf((float)((w2 >> 26) & 63u), s, b);
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float a = acc[m];
                float4 x0 = s_xf[m][0][lane];
                float4 x1 = s_xf[m][1][lane];
                float4 x2 = s_xf[m][2][lane];
                float4 x3 = s_xf[m][3][lane];
                a = fmaf(x0.x, qv[ 0], a); a = fmaf(x0.y, qv[ 1], a);
                a = fmaf(x0.z, qv[ 2], a); a = fmaf(x0.w, qv[ 3], a);
                a = fmaf(x1.x, qv[ 4], a); a = fmaf(x1.y, qv[ 5], a);
                a = fmaf(x1.z, qv[ 6], a); a = fmaf(x1.w, qv[ 7], a);
                a = fmaf(x2.x, qv[ 8], a); a = fmaf(x2.y, qv[ 9], a);
                a = fmaf(x2.z, qv[10], a); a = fmaf(x2.w, qv[11], a);
                a = fmaf(x3.x, qv[12], a); a = fmaf(x3.y, qv[13], a);
                a = fmaf(x3.z, qv[14], a); a = fmaf(x3.w, qv[15], a);
                acc[m] = a;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]);
            if (lane == 0) logits[(size_t)m * N + row] = __float2half(v);
        }
    }
}

template <int BITS>
__global__ void __launch_bounds__(256, 4) k_affine_to_int4_g32(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    uint8_t* __restrict__ w_q4,
    half* __restrict__ s_q4,
    int N,
    int K
) {
    int kb_tot = K >> 5;
    int k_stages = K >> 6;
    size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * kb_tot;
    if (blk >= tot) return;
    int r = (int)(blk / kb_tot);
    int kb = (int)(blk - (size_t)r * kb_tot);
    int nb = r >> 7;
    int r_loc = r & 127;
    int g = kb >> 1;
    int h = kb & 1;
    size_t tile_idx = (size_t)nb * k_stages + g;
    int groups = K >> 6;
    int row_words = (K * BITS) >> 5;
    float s = __bfloat162float(sc[(size_t)r * groups + g]);
    float b = __bfloat162float(bi[(size_t)r * groups + g]);
    const uint32_t* wr = w + (size_t)r * row_words;
    float vals[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        int c = (kb << 5) + i;
        uint32_t q = 0u;
        if constexpr (BITS == 8) {
            q = (wr[c >> 2] >> ((c & 3) * 8)) & 0xffu;
        } else {
            int bit = c * 6;
            int wi = bit >> 5;
            int sh = bit & 31;
            uint32_t v = wr[wi] >> sh;
            if (sh > 26) v |= wr[wi + 1] << (32 - sh);
            q = v & 0x3fu;
        }
        float wf = fmaf((float)q, s, b);
        vals[i] = wf;
        amax = fmaxf(amax, fabsf(wf));
    }
    float sc4 = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
    float inv4 = (sc4 > 0.0f) ? (1.0f / sc4) : 0.0f;
    s_q4[tile_idx * 256 + (size_t)r_loc * 2 + h] = __float2half(sc4);
    uint8_t* dst = w_q4 + tile_idx * 4096 + (size_t)r_loc * 32 + h * 16;
    for (int i = 0; i < 16; ++i) {
        int q0 = __float2int_rn(fminf(fmaxf(vals[i * 2 + 0] * inv4, -8.0f), 7.0f)) + 8;
        int q1 = __float2int_rn(fminf(fmaxf(vals[i * 2 + 1] * inv4, -8.0f), 7.0f)) + 8;
        dst[i] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
    }
}

__global__ void __launch_bounds__(256, 4) k_swizzle_mxfp8_scales_128x4(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ swz,
    int N,
    int K_blk,
    int N_pad,
    int K_blk_pad
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N_pad * K_blk_pad;
    if (idx >= tot) return;
    int r = (int)(idx / K_blk_pad);
    int kb = (int)(idx - (size_t)r * K_blk_pad);
    uint8_t v = (r < N && kb < K_blk) ? raw[(size_t)r * K_blk + kb] : 127u;
    swz[swz128x4_off(r, kb, K_blk_pad)] = v;
}

__global__ void __launch_bounds__(256, 4) k_quant_f16_to_mxfp8_128x4(
    const half* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_swz,
    int M,
    int K,
    int M_pad,
    int K_blk,
    int K_blk_pad
) {
    int blk_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 2;
    int sub = threadIdx.x & 3;
    if (blk_id >= M_pad * K_blk_pad) return;
    int r = blk_id / K_blk_pad;
    int kb = blk_id - r * K_blk_pad;
    if (r >= M || kb >= K_blk) {
        if (sub == 0) out_sc_swz[swz128x4_off(r, kb, K_blk_pad)] = 127u;
        return;
    }
    size_t off = (size_t)r * K + (size_t)kb * 32 + (size_t)sub * 8;
    uint4 v4 = __ldg(reinterpret_cast<const uint4*>(x + off));
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v4.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v4.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v4.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v4.w));
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))
    );
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    float inv_sc = __uint_as_float((uint32_t)(254u - sc_u8) << 23);
    __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(f0.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f0.y * inv_sc, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(f1.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f1.y * inv_sc, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p2(make_float2(fminf(fmaxf(f2.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f2.y * inv_sc, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p3(make_float2(fminf(fmaxf(f3.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f3.y * inv_sc, -448.0f), 448.0f)));
    uint2 q2 = make_uint2((uint32_t)p0.__x | ((uint32_t)p1.__x << 16), (uint32_t)p2.__x | ((uint32_t)p3.__x << 16));
    *reinterpret_cast<uint2*>(out_fp8 + off) = q2;
    if (sub == 0) out_sc_swz[swz128x4_off(r, kb, K_blk_pad)] = sc_u8;
}

__global__ void __launch_bounds__(256, 4) k_quant_f16_to_mxfp8_row(
    const half* __restrict__ x,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_sc,
    int M,
    int K
) {
    int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 2;
    int sub = threadIdx.x & 3;
    int K_blk = K >> 5;
    if (blk >= M * K_blk) return;
    int m = blk / K_blk;
    int kb = blk - m * K_blk;
    size_t off = (size_t)m * K + (size_t)kb * 32 + (size_t)sub * 8;
    uint4 v4 = __ldg(reinterpret_cast<const uint4*>(x + off));
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v4.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v4.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v4.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v4.w));
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))
    );
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    float inv_sc = __uint_as_float((uint32_t)(254u - sc_u8) << 23);
    __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(f0.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f0.y * inv_sc, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(f1.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f1.y * inv_sc, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p2(make_float2(fminf(fmaxf(f2.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f2.y * inv_sc, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p3(make_float2(fminf(fmaxf(f3.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f3.y * inv_sc, -448.0f), 448.0f)));
    uint2 q2 = make_uint2((uint32_t)p0.__x | ((uint32_t)p1.__x << 16), (uint32_t)p2.__x | ((uint32_t)p3.__x << 16));
    *reinterpret_cast<uint2*>(x_fp8 + off) = q2;
    if (sub == 0) x_sc[(size_t)m * K_blk + kb] = ue8m0_f32(sc_u8);
}

template <int M_TILES, int WARPS_CTA>
__global__ void __launch_bounds__(WARPS_CTA * 32, (M_TILES == 1) ? 4 : 2)
k_mxfp8_tc_m16n8k32_f16(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_sc,
    const half* __restrict__ gate_in,
    half* __restrict__ y,
    int M,
    int N,
    int K,
    int add_to_y,
    float swiglu_lim
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = (blockIdx.x * WARPS_CTA + warp) * 8;
    if (row_base >= N) return;
    int K_blk = K >> 5;
    int r_w = row_base + g;
    bool r_ok = (r_w < N);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8);
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_fp8 + (size_t)(r_ok ? r_w : (N - 1)) * K);
    const uint8_t* wsc_r = w_sc + (size_t)(r_ok ? r_w : (N - 1)) * K_blk;

    float facc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        facc[mt][0] = 0.0f; facc[mt][1] = 0.0f; facc[mt][2] = 0.0f; facc[mt][3] = 0.0f;
    }

    for (int kb = 0; kb < K_blk; ++kb) {
        uint32_t b0 = r_ok ? ld_s_u32(w_u32 + kb * 8 + t) : 0u;
        uint32_t b1 = r_ok ? ld_s_u32(w_u32 + kb * 8 + 4 + t) : 0u;
        float wsc_lane = r_ok ? ue8m0_f32(__ldg(wsc_r + kb)) : 0.0f;
        float wsc0 = __shfl_sync(0xffffffffu, wsc_lane, (2 * t) * 4);
        float wsc1 = __shfl_sync(0xffffffffu, wsc_lane, (2 * t + 1) * 4);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float xsc0 = 0.0f, xsc1 = 0.0f;
            if (m0 < M) {
                size_t mb0 = (size_t)m0 * K_blk + kb;
                a0 = __ldg(x_u32 + mb0 * 8 + t);
                a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
            }
            if (m1 < M) {
                size_t mb1 = (size_t)m1 * K_blk + kb;
                a1 = __ldg(x_u32 + mb1 * 8 + t);
                a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                xsc1 = __ldg(x_sc + mb1);
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            if (m0 < M) {
                facc[mt][0] = fmaf(wsc0 * xsc0, d0, facc[mt][0]);
                facc[mt][1] = fmaf(wsc1 * xsc0, d1, facc[mt][1]);
            }
            if (m1 < M) {
                facc[mt][2] = fmaf(wsc0 * xsc1, d2, facc[mt][2]);
                facc[mt][3] = fmaf(wsc1 * xsc1, d3, facc[mt][3]);
            }
        }
    }

    auto store_val = [&](int m, int col, float v) {
        size_t oi = (size_t)m * N + col;
        if (gate_in) {
            v = ds_swiglu(__half2float(gate_in[oi]), v, swiglu_lim);
        } else if (add_to_y) {
            v += __half2float(y[oi]);
        }
        y[oi] = __float2half(v);
    };

    int c0 = row_base + 2 * t;
    int c1 = c0 + 1;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        if (m0 < M) {
            if (c0 < N) store_val(m0, c0, facc[mt][0]);
            if (c1 < N) store_val(m0, c1, facc[mt][1]);
        }
        if (m1 < M) {
            if (c0 < N) store_val(m1, c0, facc[mt][2]);
            if (c1 < N) store_val(m1, c1, facc[mt][3]);
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 6 : 4)
k_mxfp8_tc_sk4_f16(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_sc,
    const half* __restrict__ gate_in,
    half* __restrict__ y,
    int M,
    int N,
    int K,
    int add_to_y,
    float swiglu_lim
) {
    int sk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = blockIdx.x * 8;
    if (row_base >= N) return;
    int K_blk = K >> 5;
    int r_w = row_base + g;
    bool r_ok = (r_w < N);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8);
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_fp8 + (size_t)(r_ok ? r_w : (N - 1)) * K);
    const uint8_t* wsc_r = w_sc + (size_t)(r_ok ? r_w : (N - 1)) * K_blk;

    float facc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        facc[mt][0] = 0.0f; facc[mt][1] = 0.0f; facc[mt][2] = 0.0f; facc[mt][3] = 0.0f;
    }

    for (int kb = sk; kb < K_blk; kb += 4) {
        uint32_t b0 = r_ok ? ld_s_u32(w_u32 + kb * 8 + t) : 0u;
        uint32_t b1 = r_ok ? ld_s_u32(w_u32 + kb * 8 + 4 + t) : 0u;
        float wsc_lane = r_ok ? ue8m0_f32(__ldg(wsc_r + kb)) : 0.0f;
        float wsc0 = __shfl_sync(0xffffffffu, wsc_lane, (2 * t) * 4);
        float wsc1 = __shfl_sync(0xffffffffu, wsc_lane, (2 * t + 1) * 4);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float xsc0 = 0.0f, xsc1 = 0.0f;
            if (m0 < M) {
                size_t mb0 = (size_t)m0 * K_blk + kb;
                a0 = __ldg(x_u32 + mb0 * 8 + t);
                a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
            }
            if (m1 < M) {
                size_t mb1 = (size_t)m1 * K_blk + kb;
                a1 = __ldg(x_u32 + mb1 * 8 + t);
                a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                xsc1 = __ldg(x_sc + mb1);
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            if (m0 < M) {
                facc[mt][0] = fmaf(wsc0 * xsc0, d0, facc[mt][0]);
                facc[mt][1] = fmaf(wsc1 * xsc0, d1, facc[mt][1]);
            }
            if (m1 < M) {
                facc[mt][2] = fmaf(wsc0 * xsc1, d2, facc[mt][2]);
                facc[mt][3] = fmaf(wsc1 * xsc1, d3, facc[mt][3]);
            }
        }
    }

    __shared__ float s_red[4][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        s_red[sk][m0][2 * t + 0] = facc[mt][0];
        s_red[sk][m0][2 * t + 1] = facc[mt][1];
        s_red[sk][m1][2 * t + 0] = facc[mt][2];
        s_red[sk][m1][2 * t + 1] = facc[mt][3];
    }
    __syncthreads();

    if (sk == 0) {
        auto store_val = [&](int m, int col, float v) {
            size_t oi = (size_t)m * N + col;
            if (gate_in) {
                v = ds_swiglu(__half2float(gate_in[oi]), v, swiglu_lim);
            } else if (add_to_y) {
                v += __half2float(y[oi]);
            }
            y[oi] = __float2half(v);
        };
        int c0 = row_base + 2 * t;
        int c1 = c0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            if (m0 < M) {
                float v0 = s_red[0][m0][2 * t + 0] + s_red[1][m0][2 * t + 0] + s_red[2][m0][2 * t + 0] + s_red[3][m0][2 * t + 0];
                float v1 = s_red[0][m0][2 * t + 1] + s_red[1][m0][2 * t + 1] + s_red[2][m0][2 * t + 1] + s_red[3][m0][2 * t + 1];
                if (c0 < N) store_val(m0, c0, v0);
                if (c1 < N) store_val(m0, c1, v1);
            }
            if (m1 < M) {
                float v2 = s_red[0][m1][2 * t + 0] + s_red[1][m1][2 * t + 0] + s_red[2][m1][2 * t + 0] + s_red[3][m1][2 * t + 0];
                float v3 = s_red[0][m1][2 * t + 1] + s_red[1][m1][2 * t + 1] + s_red[2][m1][2 * t + 1] + s_red[3][m1][2 * t + 1];
                if (c0 < N) store_val(m1, c0, v2);
                if (c1 < N) store_val(m1, c1, v3);
            }
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 6 : 4)
k_mxfp8_tc_fused_gu_swiglu_f16(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    const uint8_t* __restrict__ wg_fp8,
    const uint8_t* __restrict__ sg_raw,
    const uint8_t* __restrict__ wu_fp8,
    const uint8_t* __restrict__ su_raw,
    half* __restrict__ y_out,
    int M,
    int N,
    int K,
    float swiglu_lim
) {
    int sk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = blockIdx.x * 8;
    if (row_base >= N) return;
    int K_blk = K >> 5;
    int r_w = row_base + g;
    bool r_ok = (r_w < N);
    size_t r_off = (size_t)(r_ok ? r_w : (N - 1));
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8);
    const uint32_t* wg_u32 = reinterpret_cast<const uint32_t*>(wg_fp8 + r_off * K);
    const uint32_t* wu_u32 = reinterpret_cast<const uint32_t*>(wu_fp8 + r_off * K);
    const uint8_t* sgr = sg_raw + r_off * K_blk;
    const uint8_t* sur = su_raw + r_off * K_blk;

    float gacc[M_TILES][4], uacc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        gacc[mt][0] = gacc[mt][1] = gacc[mt][2] = gacc[mt][3] = 0.0f;
        uacc[mt][0] = uacc[mt][1] = uacc[mt][2] = uacc[mt][3] = 0.0f;
    }

    for (int kb = sk; kb < K_blk; kb += 4) {
        uint32_t bg0 = r_ok ? ld_s_u32(wg_u32 + kb * 8 + t) : 0u;
        uint32_t bg1 = r_ok ? ld_s_u32(wg_u32 + kb * 8 + 4 + t) : 0u;
        uint32_t bu0 = r_ok ? ld_s_u32(wu_u32 + kb * 8 + t) : 0u;
        uint32_t bu1 = r_ok ? ld_s_u32(wu_u32 + kb * 8 + 4 + t) : 0u;
        float wsg_l = r_ok ? ue8m0_f32(__ldg(sgr + kb)) : 0.0f;
        float wsu_l = r_ok ? ue8m0_f32(__ldg(sur + kb)) : 0.0f;
        float wsg0 = __shfl_sync(0xffffffffu, wsg_l, (2 * t) * 4);
        float wsg1 = __shfl_sync(0xffffffffu, wsg_l, (2 * t + 1) * 4);
        float wsu0 = __shfl_sync(0xffffffffu, wsu_l, (2 * t) * 4);
        float wsu1 = __shfl_sync(0xffffffffu, wsu_l, (2 * t + 1) * 4);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float xsc0 = 0.0f, xsc1 = 0.0f;
            if (m0 < M) {
                size_t mb0 = (size_t)m0 * K_blk + kb;
                a0 = __ldg(x_u32 + mb0 * 8 + t);
                a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
            }
            if (m1 < M) {
                size_t mb1 = (size_t)m1 * K_blk + kb;
                a1 = __ldg(x_u32 + mb1 * 8 + t);
                a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                xsc1 = __ldg(x_sc + mb1);
            }
            float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
            float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
            mma_m16n8k32_e4m3(dg0, dg1, dg2, dg3, a0, a1, a2, a3, bg0, bg1);
            mma_m16n8k32_e4m3(du0, du1, du2, du3, a0, a1, a2, a3, bu0, bu1);
            if (m0 < M) {
                gacc[mt][0] = fmaf(wsg0 * xsc0, dg0, gacc[mt][0]);
                gacc[mt][1] = fmaf(wsg1 * xsc0, dg1, gacc[mt][1]);
                uacc[mt][0] = fmaf(wsu0 * xsc0, du0, uacc[mt][0]);
                uacc[mt][1] = fmaf(wsu1 * xsc0, du1, uacc[mt][1]);
            }
            if (m1 < M) {
                gacc[mt][2] = fmaf(wsg0 * xsc1, dg2, gacc[mt][2]);
                gacc[mt][3] = fmaf(wsg1 * xsc1, dg3, gacc[mt][3]);
                uacc[mt][2] = fmaf(wsu0 * xsc1, du2, uacc[mt][2]);
                uacc[mt][3] = fmaf(wsu1 * xsc1, du3, uacc[mt][3]);
            }
        }
    }

    __shared__ float s_g[4][16 * M_TILES][8];
    __shared__ float s_u[4][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        s_g[sk][m0][2 * t + 0] = gacc[mt][0]; s_g[sk][m0][2 * t + 1] = gacc[mt][1];
        s_g[sk][m1][2 * t + 0] = gacc[mt][2]; s_g[sk][m1][2 * t + 1] = gacc[mt][3];
        s_u[sk][m0][2 * t + 0] = uacc[mt][0]; s_u[sk][m0][2 * t + 1] = uacc[mt][1];
        s_u[sk][m1][2 * t + 0] = uacc[mt][2]; s_u[sk][m1][2 * t + 1] = uacc[mt][3];
    }
    __syncthreads();

    if (sk == 0) {
        int c0 = row_base + 2 * t;
        int c1 = c0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            if (m0 < M) {
                float gv0 = s_g[0][m0][2 * t + 0] + s_g[1][m0][2 * t + 0] + s_g[2][m0][2 * t + 0] + s_g[3][m0][2 * t + 0];
                float gv1 = s_g[0][m0][2 * t + 1] + s_g[1][m0][2 * t + 1] + s_g[2][m0][2 * t + 1] + s_g[3][m0][2 * t + 1];
                float uv0 = s_u[0][m0][2 * t + 0] + s_u[1][m0][2 * t + 0] + s_u[2][m0][2 * t + 0] + s_u[3][m0][2 * t + 0];
                float uv1 = s_u[0][m0][2 * t + 1] + s_u[1][m0][2 * t + 1] + s_u[2][m0][2 * t + 1] + s_u[3][m0][2 * t + 1];
                if (c0 < N) y_out[(size_t)m0 * N + c0] = __float2half(ds_swiglu(gv0, uv0, swiglu_lim));
                if (c1 < N) y_out[(size_t)m0 * N + c1] = __float2half(ds_swiglu(gv1, uv1, swiglu_lim));
            }
            if (m1 < M) {
                float gv2 = s_g[0][m1][2 * t + 0] + s_g[1][m1][2 * t + 0] + s_g[2][m1][2 * t + 0] + s_g[3][m1][2 * t + 0];
                float gv3 = s_g[0][m1][2 * t + 1] + s_g[1][m1][2 * t + 1] + s_g[2][m1][2 * t + 1] + s_g[3][m1][2 * t + 1];
                float uv2 = s_u[0][m1][2 * t + 0] + s_u[1][m1][2 * t + 0] + s_u[2][m1][2 * t + 0] + s_u[3][m1][2 * t + 0];
                float uv3 = s_u[0][m1][2 * t + 1] + s_u[1][m1][2 * t + 1] + s_u[2][m1][2 * t + 1] + s_u[3][m1][2 * t + 1];
                if (c0 < N) y_out[(size_t)m1 * N + c0] = __float2half(ds_swiglu(gv2, uv2, swiglu_lim));
                if (c1 < N) y_out[(size_t)m1 * N + c1] = __float2half(ds_swiglu(gv3, uv3, swiglu_lim));
            }
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 6 : 4)
k_mxfp8_tc_dual_f16(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    const uint8_t* __restrict__ w1_fp8,
    const uint8_t* __restrict__ s1_raw,
    half* __restrict__ y1,
    int N1,
    const uint8_t* __restrict__ w2_fp8,
    const uint8_t* __restrict__ s2_raw,
    half* __restrict__ y2,
    int N2,
    int M,
    int K
) {
    int n1_tiles = N1 >> 3;
    bool is_second = (blockIdx.x >= n1_tiles);
    int row_base = (is_second ? (blockIdx.x - n1_tiles) : blockIdx.x) * 8;
    int N = is_second ? N2 : N1;
    if (row_base >= N) return;
    const uint8_t* w_fp8 = is_second ? w2_fp8 : w1_fp8;
    const uint8_t* w_sc = is_second ? s2_raw : s1_raw;
    half* y = is_second ? y2 : y1;

    int sk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int K_blk = K >> 5;
    int r_w = row_base + g;
    bool r_ok = (r_w < N);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8);
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_fp8 + (size_t)(r_ok ? r_w : (N - 1)) * K);
    const uint8_t* wsc_r = w_sc + (size_t)(r_ok ? r_w : (N - 1)) * K_blk;

    float facc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        facc[mt][0] = 0.0f; facc[mt][1] = 0.0f; facc[mt][2] = 0.0f; facc[mt][3] = 0.0f;
    }

    for (int kb = sk; kb < K_blk; kb += 4) {
        uint32_t b0 = r_ok ? ld_s_u32(w_u32 + kb * 8 + t) : 0u;
        uint32_t b1 = r_ok ? ld_s_u32(w_u32 + kb * 8 + 4 + t) : 0u;
        float wsc_lane = r_ok ? ue8m0_f32(__ldg(wsc_r + kb)) : 0.0f;
        float wsc0 = __shfl_sync(0xffffffffu, wsc_lane, (2 * t) * 4);
        float wsc1 = __shfl_sync(0xffffffffu, wsc_lane, (2 * t + 1) * 4);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float xsc0 = 0.0f, xsc1 = 0.0f;
            if (m0 < M) {
                size_t mb0 = (size_t)m0 * K_blk + kb;
                a0 = __ldg(x_u32 + mb0 * 8 + t);
                a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
            }
            if (m1 < M) {
                size_t mb1 = (size_t)m1 * K_blk + kb;
                a1 = __ldg(x_u32 + mb1 * 8 + t);
                a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                xsc1 = __ldg(x_sc + mb1);
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            if (m0 < M) {
                facc[mt][0] = fmaf(wsc0 * xsc0, d0, facc[mt][0]);
                facc[mt][1] = fmaf(wsc1 * xsc0, d1, facc[mt][1]);
            }
            if (m1 < M) {
                facc[mt][2] = fmaf(wsc0 * xsc1, d2, facc[mt][2]);
                facc[mt][3] = fmaf(wsc1 * xsc1, d3, facc[mt][3]);
            }
        }
    }

    __shared__ float s_red[4][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        s_red[sk][m0][2 * t + 0] = facc[mt][0]; s_red[sk][m0][2 * t + 1] = facc[mt][1];
        s_red[sk][m1][2 * t + 0] = facc[mt][2]; s_red[sk][m1][2 * t + 1] = facc[mt][3];
    }
    __syncthreads();

    if (sk == 0) {
        int c0 = row_base + 2 * t;
        int c1 = c0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            if (m0 < M) {
                float v0 = s_red[0][m0][2 * t + 0] + s_red[1][m0][2 * t + 0] + s_red[2][m0][2 * t + 0] + s_red[3][m0][2 * t + 0];
                float v1 = s_red[0][m0][2 * t + 1] + s_red[1][m0][2 * t + 1] + s_red[2][m0][2 * t + 1] + s_red[3][m0][2 * t + 1];
                if (c0 < N) y[(size_t)m0 * N + c0] = __float2half(v0);
                if (c1 < N) y[(size_t)m0 * N + c1] = __float2half(v1);
            }
            if (m1 < M) {
                float v2 = s_red[0][m1][2 * t + 0] + s_red[1][m1][2 * t + 0] + s_red[2][m1][2 * t + 0] + s_red[3][m1][2 * t + 0];
                float v3 = s_red[0][m1][2 * t + 1] + s_red[1][m1][2 * t + 1] + s_red[2][m1][2 * t + 1] + s_red[3][m1][2 * t + 1];
                if (c0 < N) y[(size_t)m1 * N + c0] = __float2half(v2);
                if (c1 < N) y[(size_t)m1 * N + c1] = __float2half(v3);
            }
        }
    }
}

struct PtrArr8 {
    const void* w[8];
    const void* s[8];
    const void* r[8];
};

template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 6 : 4)
k_mxfp8_tc_group_sk4_f16(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    PtrArr8 ptrs,
    half* __restrict__ y,
    int M,
    int G,
    int N,
    int K
) {
    int grp = blockIdx.y;
    if (grp >= G) return;
    int sk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = blockIdx.x * 8;
    if (row_base >= N) return;
    int K_blk = K >> 5;
    int r_w = row_base + g;
    bool r_ok = (r_w < N);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8);
    const uint8_t* w_fp8 = reinterpret_cast<const uint8_t*>(ptrs.w[grp]);
    const uint8_t* w_sc = reinterpret_cast<const uint8_t*>(ptrs.s[grp]);
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_fp8 + (size_t)(r_ok ? r_w : (N - 1)) * K);
    const uint8_t* wsc_r = w_sc + (size_t)(r_ok ? r_w : (N - 1)) * K_blk;

    float facc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        facc[mt][0] = 0.0f; facc[mt][1] = 0.0f; facc[mt][2] = 0.0f; facc[mt][3] = 0.0f;
    }

    for (int kb = sk; kb < K_blk; kb += 4) {
        uint32_t b0 = r_ok ? ld_s_u32(w_u32 + kb * 8 + t) : 0u;
        uint32_t b1 = r_ok ? ld_s_u32(w_u32 + kb * 8 + 4 + t) : 0u;
        float wsc_lane = r_ok ? ue8m0_f32(__ldg(wsc_r + kb)) : 0.0f;
        float wsc0 = __shfl_sync(0xffffffffu, wsc_lane, (2 * t) * 4);
        float wsc1 = __shfl_sync(0xffffffffu, wsc_lane, (2 * t + 1) * 4);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float xsc0 = 0.0f, xsc1 = 0.0f;
            if (m0 < M) {
                size_t mb0 = (size_t)(m0 * G + grp) * K_blk + kb;
                a0 = __ldg(x_u32 + mb0 * 8 + t);
                a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
            }
            if (m1 < M) {
                size_t mb1 = (size_t)(m1 * G + grp) * K_blk + kb;
                a1 = __ldg(x_u32 + mb1 * 8 + t);
                a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                xsc1 = __ldg(x_sc + mb1);
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            if (m0 < M) {
                facc[mt][0] = fmaf(wsc0 * xsc0, d0, facc[mt][0]);
                facc[mt][1] = fmaf(wsc1 * xsc0, d1, facc[mt][1]);
            }
            if (m1 < M) {
                facc[mt][2] = fmaf(wsc0 * xsc1, d2, facc[mt][2]);
                facc[mt][3] = fmaf(wsc1 * xsc1, d3, facc[mt][3]);
            }
        }
    }

    __shared__ float s_red[4][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        s_red[sk][m0][2 * t + 0] = facc[mt][0]; s_red[sk][m0][2 * t + 1] = facc[mt][1];
        s_red[sk][m1][2 * t + 0] = facc[mt][2]; s_red[sk][m1][2 * t + 1] = facc[mt][3];
    }
    __syncthreads();

    if (sk == 0) {
        int c0 = row_base + 2 * t;
        int c1 = c0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            if (m0 < M) {
                size_t base0 = (size_t)(m0 * G + grp) * N;
                float v0 = s_red[0][m0][2 * t + 0] + s_red[1][m0][2 * t + 0] + s_red[2][m0][2 * t + 0] + s_red[3][m0][2 * t + 0];
                float v1 = s_red[0][m0][2 * t + 1] + s_red[1][m0][2 * t + 1] + s_red[2][m0][2 * t + 1] + s_red[3][m0][2 * t + 1];
                if (c0 < N) y[base0 + c0] = __float2half(v0);
                if (c1 < N) y[base0 + c1] = __float2half(v1);
            }
            if (m1 < M) {
                size_t base1 = (size_t)(m1 * G + grp) * N;
                float v2 = s_red[0][m1][2 * t + 0] + s_red[1][m1][2 * t + 0] + s_red[2][m1][2 * t + 0] + s_red[3][m1][2 * t + 0];
                float v3 = s_red[0][m1][2 * t + 1] + s_red[1][m1][2 * t + 1] + s_red[2][m1][2 * t + 1] + s_red[3][m1][2 * t + 1];
                if (c0 < N) y[base1 + c0] = __float2half(v2);
                if (c1 < N) y[base1 + c1] = __float2half(v3);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_mxfp8_swz_n8k64_repack(
    const uint8_t* __restrict__ w_raw,
    const uint8_t* __restrict__ s_raw,
    uint8_t* __restrict__ w_swz,
    uint8_t* __restrict__ s_swz,
    int N,
    int K
) {
    int tidx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int K_blk = K >> 5;
    int K_tile = K >> 6;
    int n_tiles = N >> 3;
    if (tidx >= n_tiles * K_tile) return;
    int nt = tidx / K_tile;
    int kt = tidx - nt * K_tile;
    int g = lane >> 2;
    int t = lane & 3;
    int row = nt * 8 + g;
    int kb0 = kt * 2;
    int kb1 = kb0 + 1;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(w_raw + (size_t)row * K);
    uint4 v;
    v.x = __ldg(wr + kb0 * 8 + t);
    v.y = __ldg(wr + kb0 * 8 + 4 + t);
    v.z = __ldg(wr + kb1 * 8 + t);
    v.w = __ldg(wr + kb1 * 8 + 4 + t);
    reinterpret_cast<uint4*>(w_swz)[(size_t)tidx * 32 + lane] = v;
    if (g == 0) {
        int r0 = nt * 8 + 2 * t;
        int r1 = r0 + 1;
        uint32_t b0 = (uint32_t)__ldg(s_raw + (size_t)r0 * K_blk + kb0);
        uint32_t b1 = (uint32_t)__ldg(s_raw + (size_t)r1 * K_blk + kb0);
        uint32_t b2 = (uint32_t)__ldg(s_raw + (size_t)r0 * K_blk + kb1);
        uint32_t b3 = (uint32_t)__ldg(s_raw + (size_t)r1 * K_blk + kb1);
        reinterpret_cast<uint32_t*>(s_swz)[(size_t)tidx * 4 + t] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

template <int M_TILES, bool HALF_M, int SPLIT_K>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? (HALF_M ? 8 : 6) : 4)
k_mxfp8_swz_tc_dense_f16(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    const uint8_t* __restrict__ w_swz,
    const uint8_t* __restrict__ s_swz,
    const half* __restrict__ gate_in,
    half* __restrict__ y,
    int M,
    int N,
    int K,
    int add_to_y,
    float swiglu_lim
) {
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int sk = (SPLIT_K == 4) ? warp : 0;
    int row_base = (SPLIT_K == 4) ? (blockIdx.x * 8) : ((blockIdx.x * 4 + warp) * 8);
    if (row_base >= N) return;
    int nt = row_base >> 3;
    int K_blk = K >> 5;
    int K_tile = K >> 6;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_swz);
    const uint32_t* s_u32 = reinterpret_cast<const uint32_t*>(s_swz);

    float facc[M_TILES][ACC_LEN];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        facc[mt][0] = 0.0f;
        facc[mt][1] = 0.0f;
        if constexpr (!HALF_M) {
            facc[mt][2] = 0.0f;
            facc[mt][3] = 0.0f;
        }
    }

    int kt_init = sk;
    int kt_step = SPLIT_K;
    uint4 pf_w = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pf_s = 0u;
    if (kt_init < K_tile) {
        size_t ti0 = (size_t)nt * K_tile + kt_init;
        pf_w = ld_s_u4_256(w_u4 + ti0 * 32 + lane);
        pf_s = __ldg(s_u32 + ti0 * 4 + t);
    }

    for (int kt = kt_init; kt < K_tile; kt += kt_step) {
        int kt_nxt = kt + kt_step;
        uint4 nw = make_uint4(0u, 0u, 0u, 0u);
        uint32_t ns = 0u;
        if (kt_nxt < K_tile) {
            size_t tin = (size_t)nt * K_tile + kt_nxt;
            nw = ld_s_u4_256(w_u4 + tin * 32 + lane);
            ns = __ldg(s_u32 + tin * 4 + t);
        }
        uint4 wv = pf_w;
        uint32_t sv = pf_s;
        pf_w = nw;
        pf_s = ns;

        float wsc0_0 = ue8m0_f32((uint8_t)(sv & 0xffu));
        float wsc1_0 = ue8m0_f32((uint8_t)((sv >> 8) & 0xffu));
        float wsc0_1 = ue8m0_f32((uint8_t)((sv >> 16) & 0xffu));
        float wsc1_1 = ue8m0_f32((uint8_t)(sv >> 24));
        int kb0 = kt * 2;
        int kb1 = kb0 + 1;

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float xsc0 = 0.0f, xsc1 = 0.0f;
            if (m0 < M) {
                size_t mb0 = (size_t)m0 * K_blk + kb0;
                a0 = __ldg(x_u32 + mb0 * 8 + t);
                a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    size_t mb1 = (size_t)m1 * K_blk + kb0;
                    a1 = __ldg(x_u32 + mb1 * 8 + t);
                    a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                }
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, wv.x, wv.y);
            if (m0 < M) {
                facc[mt][0] = fmaf(wsc0_0 * xsc0, d0, facc[mt][0]);
                facc[mt][1] = fmaf(wsc1_0 * xsc0, d1, facc[mt][1]);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    facc[mt][2] = fmaf(wsc0_0 * xsc1, d2, facc[mt][2]);
                    facc[mt][3] = fmaf(wsc1_0 * xsc1, d3, facc[mt][3]);
                }
            }

            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            xsc0 = 0.0f; xsc1 = 0.0f;
            if (m0 < M) {
                size_t mb0 = (size_t)m0 * K_blk + kb1;
                a0 = __ldg(x_u32 + mb0 * 8 + t);
                a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    size_t mb1 = (size_t)m1 * K_blk + kb1;
                    a1 = __ldg(x_u32 + mb1 * 8 + t);
                    a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                }
            }
            d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, wv.z, wv.w);
            if (m0 < M) {
                facc[mt][0] = fmaf(wsc0_1 * xsc0, d0, facc[mt][0]);
                facc[mt][1] = fmaf(wsc1_1 * xsc0, d1, facc[mt][1]);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    facc[mt][2] = fmaf(wsc0_1 * xsc1, d2, facc[mt][2]);
                    facc[mt][3] = fmaf(wsc1_1 * xsc1, d3, facc[mt][3]);
                }
            }
        }
    }

    auto store_pair = [&](int m, int c0, float v0, float v1) {
        size_t oi = (size_t)m * N + c0;
        if (gate_in) {
            if (c0 < N) y[oi] = __float2half(ds_swiglu(__half2float(gate_in[oi]), v0, swiglu_lim));
            if (c0 + 1 < N) y[oi + 1] = __float2half(ds_swiglu(__half2float(gate_in[oi + 1]), v1, swiglu_lim));
        } else if (add_to_y) {
            if (c0 < N) y[oi] = __float2half(v0 + __half2float(y[oi]));
            if (c0 + 1 < N) y[oi + 1] = __float2half(v1 + __half2float(y[oi + 1]));
        } else {
            if (c0 + 1 < N) {
                *reinterpret_cast<half2*>(y + oi) = __floats2half2_rn(v0, v1);
            } else if (c0 < N) {
                y[oi] = __float2half(v0);
            }
        }
    };

    int c0 = row_base + 2 * t;
    if constexpr (SPLIT_K == 1) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            if (m0 < M) store_pair(m0, c0, facc[mt][0], facc[mt][1]);
            if constexpr (!HALF_M) {
                if (m1 < M) store_pair(m1, c0, facc[mt][2], facc[mt][3]);
            }
        }
    } else {
        __shared__ float s_red[4][HALF_M ? 8 : 16][8];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            s_red[sk][g][2 * t + 0] = facc[mt][0];
            s_red[sk][g][2 * t + 1] = facc[mt][1];
            if constexpr (!HALF_M) {
                s_red[sk][g + 8][2 * t + 0] = facc[mt][2];
                s_red[sk][g + 8][2 * t + 1] = facc[mt][3];
            }
            __syncthreads();
            if (sk == 0) {
                int m0 = mt * 16 + g;
                int m1 = mt * 16 + g + 8;
                if (m0 < M) {
                    float v0 = (s_red[0][g][2 * t + 0] + s_red[1][g][2 * t + 0]) + (s_red[2][g][2 * t + 0] + s_red[3][g][2 * t + 0]);
                    float v1 = (s_red[0][g][2 * t + 1] + s_red[1][g][2 * t + 1]) + (s_red[2][g][2 * t + 1] + s_red[3][g][2 * t + 1]);
                    store_pair(m0, c0, v0, v1);
                }
                if constexpr (!HALF_M) {
                    if (m1 < M) {
                        float v2 = (s_red[0][g + 8][2 * t + 0] + s_red[1][g + 8][2 * t + 0]) + (s_red[2][g + 8][2 * t + 0] + s_red[3][g + 8][2 * t + 0]);
                        float v3 = (s_red[0][g + 8][2 * t + 1] + s_red[1][g + 8][2 * t + 1]) + (s_red[2][g + 8][2 * t + 1] + s_red[3][g + 8][2 * t + 1]);
                        store_pair(m1, c0, v2, v3);
                    }
                }
            }
            if (mt + 1 < M_TILES) __syncthreads();
        }
    }
}

template <int M_TILES, bool HALF_M>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? (HALF_M ? 8 : 6) : 3)
k_mxfp8_swz_tc_fused_gu_swiglu_f16(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    const uint8_t* __restrict__ wg_swz,
    const uint8_t* __restrict__ sg_swz,
    const uint8_t* __restrict__ wu_swz,
    const uint8_t* __restrict__ su_swz,
    half* __restrict__ y_out,
    int M,
    int N,
    int K,
    float swiglu_lim
) {
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    int sk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = blockIdx.x * 8;
    if (row_base >= N) return;
    int nt = row_base >> 3;
    int K_blk = K >> 5;
    int K_tile = K >> 6;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8);
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg_swz);
    const uint32_t* sg_u32 = reinterpret_cast<const uint32_t*>(sg_swz);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu_swz);
    const uint32_t* su_u32 = reinterpret_cast<const uint32_t*>(su_swz);

    float gacc[M_TILES][ACC_LEN];
    float uacc[M_TILES][ACC_LEN];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        gacc[mt][0] = 0.0f; gacc[mt][1] = 0.0f;
        uacc[mt][0] = 0.0f; uacc[mt][1] = 0.0f;
        if constexpr (!HALF_M) {
            gacc[mt][2] = 0.0f; gacc[mt][3] = 0.0f;
            uacc[mt][2] = 0.0f; uacc[mt][3] = 0.0f;
        }
    }

    uint4 pf_wg = make_uint4(0u, 0u, 0u, 0u);
    uint4 pf_wu = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pf_sg = 0u, pf_su = 0u;
    if (sk < K_tile) {
        size_t ti0 = (size_t)nt * K_tile + sk;
        pf_wg = ld_s_u4_256(wg_u4 + ti0 * 32 + lane);
        pf_wu = ld_s_u4_256(wu_u4 + ti0 * 32 + lane);
        pf_sg = __ldg(sg_u32 + ti0 * 4 + t);
        pf_su = __ldg(su_u32 + ti0 * 4 + t);
    }

    for (int kt = sk; kt < K_tile; kt += 4) {
        int kt_nxt = kt + 4;
        uint4 nwg = make_uint4(0u, 0u, 0u, 0u);
        uint4 nwu = make_uint4(0u, 0u, 0u, 0u);
        uint32_t nsg = 0u, nsu = 0u;
        if (kt_nxt < K_tile) {
            size_t tin = (size_t)nt * K_tile + kt_nxt;
            nwg = ld_s_u4_256(wg_u4 + tin * 32 + lane);
            nwu = ld_s_u4_256(wu_u4 + tin * 32 + lane);
            nsg = __ldg(sg_u32 + tin * 4 + t);
            nsu = __ldg(su_u32 + tin * 4 + t);
        }
        uint4 wg = pf_wg, wu = pf_wu;
        uint32_t sg = pf_sg, su = pf_su;
        pf_wg = nwg; pf_wu = nwu; pf_sg = nsg; pf_su = nsu;

        float wsg0_0 = ue8m0_f32((uint8_t)(sg & 0xffu));
        float wsg1_0 = ue8m0_f32((uint8_t)((sg >> 8) & 0xffu));
        float wsg0_1 = ue8m0_f32((uint8_t)((sg >> 16) & 0xffu));
        float wsg1_1 = ue8m0_f32((uint8_t)(sg >> 24));
        float wsu0_0 = ue8m0_f32((uint8_t)(su & 0xffu));
        float wsu1_0 = ue8m0_f32((uint8_t)((su >> 8) & 0xffu));
        float wsu0_1 = ue8m0_f32((uint8_t)((su >> 16) & 0xffu));
        float wsu1_1 = ue8m0_f32((uint8_t)(su >> 24));
        int kb0 = kt * 2;
        int kb1 = kb0 + 1;

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float xsc0 = 0.0f, xsc1 = 0.0f;
            if (m0 < M) {
                size_t mb0 = (size_t)m0 * K_blk + kb0;
                a0 = __ldg(x_u32 + mb0 * 8 + t);
                a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    size_t mb1 = (size_t)m1 * K_blk + kb0;
                    a1 = __ldg(x_u32 + mb1 * 8 + t);
                    a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                }
            }
            float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
            float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
            mma_m16n8k32_e4m3(dg0, dg1, dg2, dg3, a0, a1, a2, a3, wg.x, wg.y);
            mma_m16n8k32_e4m3(du0, du1, du2, du3, a0, a1, a2, a3, wu.x, wu.y);
            if (m0 < M) {
                gacc[mt][0] = fmaf(wsg0_0 * xsc0, dg0, gacc[mt][0]);
                gacc[mt][1] = fmaf(wsg1_0 * xsc0, dg1, gacc[mt][1]);
                uacc[mt][0] = fmaf(wsu0_0 * xsc0, du0, uacc[mt][0]);
                uacc[mt][1] = fmaf(wsu1_0 * xsc0, du1, uacc[mt][1]);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    gacc[mt][2] = fmaf(wsg0_0 * xsc1, dg2, gacc[mt][2]);
                    gacc[mt][3] = fmaf(wsg1_0 * xsc1, dg3, gacc[mt][3]);
                    uacc[mt][2] = fmaf(wsu0_0 * xsc1, du2, uacc[mt][2]);
                    uacc[mt][3] = fmaf(wsu1_0 * xsc1, du3, uacc[mt][3]);
                }
            }

            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            xsc0 = 0.0f; xsc1 = 0.0f;
            if (m0 < M) {
                size_t mb0 = (size_t)m0 * K_blk + kb1;
                a0 = __ldg(x_u32 + mb0 * 8 + t);
                a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    size_t mb1 = (size_t)m1 * K_blk + kb1;
                    a1 = __ldg(x_u32 + mb1 * 8 + t);
                    a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                }
            }
            dg0 = 0.0f; dg1 = 0.0f; dg2 = 0.0f; dg3 = 0.0f;
            du0 = 0.0f; du1 = 0.0f; du2 = 0.0f; du3 = 0.0f;
            mma_m16n8k32_e4m3(dg0, dg1, dg2, dg3, a0, a1, a2, a3, wg.z, wg.w);
            mma_m16n8k32_e4m3(du0, du1, du2, du3, a0, a1, a2, a3, wu.z, wu.w);
            if (m0 < M) {
                gacc[mt][0] = fmaf(wsg0_1 * xsc0, dg0, gacc[mt][0]);
                gacc[mt][1] = fmaf(wsg1_1 * xsc0, dg1, gacc[mt][1]);
                uacc[mt][0] = fmaf(wsu0_1 * xsc0, du0, uacc[mt][0]);
                uacc[mt][1] = fmaf(wsu1_1 * xsc0, du1, uacc[mt][1]);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    gacc[mt][2] = fmaf(wsg0_1 * xsc1, dg2, gacc[mt][2]);
                    gacc[mt][3] = fmaf(wsg1_1 * xsc1, dg3, gacc[mt][3]);
                    uacc[mt][2] = fmaf(wsu0_1 * xsc1, du2, uacc[mt][2]);
                    uacc[mt][3] = fmaf(wsu1_1 * xsc1, du3, uacc[mt][3]);
                }
            }
        }
    }

    __shared__ float s_g[4][HALF_M ? 8 : 16][8];
    __shared__ float s_u[4][HALF_M ? 8 : 16][8];
    int c0 = row_base + 2 * t;
    int c1 = c0 + 1;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        s_g[sk][g][2 * t + 0] = gacc[mt][0];
        s_g[sk][g][2 * t + 1] = gacc[mt][1];
        s_u[sk][g][2 * t + 0] = uacc[mt][0];
        s_u[sk][g][2 * t + 1] = uacc[mt][1];
        if constexpr (!HALF_M) {
            s_g[sk][g + 8][2 * t + 0] = gacc[mt][2];
            s_g[sk][g + 8][2 * t + 1] = gacc[mt][3];
            s_u[sk][g + 8][2 * t + 0] = uacc[mt][2];
            s_u[sk][g + 8][2 * t + 1] = uacc[mt][3];
        }
        __syncthreads();
        if (sk == 0) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            if (m0 < M) {
                float gv0 = (s_g[0][g][2 * t + 0] + s_g[1][g][2 * t + 0]) + (s_g[2][g][2 * t + 0] + s_g[3][g][2 * t + 0]);
                float uv0 = (s_u[0][g][2 * t + 0] + s_u[1][g][2 * t + 0]) + (s_u[2][g][2 * t + 0] + s_u[3][g][2 * t + 0]);
                float gv1 = (s_g[0][g][2 * t + 1] + s_g[1][g][2 * t + 1]) + (s_g[2][g][2 * t + 1] + s_g[3][g][2 * t + 1]);
                float uv1 = (s_u[0][g][2 * t + 1] + s_u[1][g][2 * t + 1]) + (s_u[2][g][2 * t + 1] + s_u[3][g][2 * t + 1]);
                if (c1 < N) {
                    *reinterpret_cast<half2*>(y_out + (size_t)m0 * N + c0) =
                        __floats2half2_rn(ds_swiglu(gv0, uv0, swiglu_lim), ds_swiglu(gv1, uv1, swiglu_lim));
                } else if (c0 < N) {
                    y_out[(size_t)m0 * N + c0] = __float2half(ds_swiglu(gv0, uv0, swiglu_lim));
                }
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    float gv2 = (s_g[0][g + 8][2 * t + 0] + s_g[1][g + 8][2 * t + 0]) + (s_g[2][g + 8][2 * t + 0] + s_g[3][g + 8][2 * t + 0]);
                    float uv2 = (s_u[0][g + 8][2 * t + 0] + s_u[1][g + 8][2 * t + 0]) + (s_u[2][g + 8][2 * t + 0] + s_u[3][g + 8][2 * t + 0]);
                    float gv3 = (s_g[0][g + 8][2 * t + 1] + s_g[1][g + 8][2 * t + 1]) + (s_g[2][g + 8][2 * t + 1] + s_g[3][g + 8][2 * t + 1]);
                    float uv3 = (s_u[0][g + 8][2 * t + 1] + s_u[1][g + 8][2 * t + 1]) + (s_u[2][g + 8][2 * t + 1] + s_u[3][g + 8][2 * t + 1]);
                    if (c1 < N) {
                        *reinterpret_cast<half2*>(y_out + (size_t)m1 * N + c0) =
                            __floats2half2_rn(ds_swiglu(gv2, uv2, swiglu_lim), ds_swiglu(gv3, uv3, swiglu_lim));
                    } else if (c0 < N) {
                        y_out[(size_t)m1 * N + c0] = __float2half(ds_swiglu(gv2, uv2, swiglu_lim));
                    }
                }
            }
        }
        if (mt + 1 < M_TILES) __syncthreads();
    }
}

template <int M_TILES, bool HALF_M>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 8 : 4)
k_mxfp8_swz_tc_group_to_fp8(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    PtrArr8 ptrs,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int M,
    int G,
    int N,
    int K
) {
    int grp = blockIdx.y;
    if (grp >= G) return;
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = (blockIdx.x * 4 + warp) * 8;
    if (row_base >= N) return;
    int nt = row_base >> 3;
    int K_blk = K >> 5;
    int K_tile = K >> 6;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_fp8);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(ptrs.w[grp]);
    const uint32_t* s_u32 = reinterpret_cast<const uint32_t*>(ptrs.s[grp]);

    float facc[M_TILES][ACC_LEN];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        facc[mt][0] = 0.0f;
        facc[mt][1] = 0.0f;
        if constexpr (!HALF_M) {
            facc[mt][2] = 0.0f;
            facc[mt][3] = 0.0f;
        }
    }

    uint4 pf_w = make_uint4(0u, 0u, 0u, 0u);
    uint32_t pf_s = 0u;
    if (K_tile > 0) {
        size_t ti0 = (size_t)nt * K_tile;
        pf_w = ld_s_u4_256(w_u4 + ti0 * 32 + lane);
        pf_s = __ldg(s_u32 + ti0 * 4 + t);
    }

    for (int kt = 0; kt < K_tile; ++kt) {
        int kt_nxt = kt + 1;
        uint4 nw = make_uint4(0u, 0u, 0u, 0u);
        uint32_t ns = 0u;
        if (kt_nxt < K_tile) {
            size_t tin = (size_t)nt * K_tile + kt_nxt;
            nw = ld_s_u4_256(w_u4 + tin * 32 + lane);
            ns = __ldg(s_u32 + tin * 4 + t);
        }
        uint4 wv = pf_w;
        uint32_t sv = pf_s;
        pf_w = nw;
        pf_s = ns;

        float wsc0_0 = ue8m0_f32((uint8_t)(sv & 0xffu));
        float wsc1_0 = ue8m0_f32((uint8_t)((sv >> 8) & 0xffu));
        float wsc0_1 = ue8m0_f32((uint8_t)((sv >> 16) & 0xffu));
        float wsc1_1 = ue8m0_f32((uint8_t)(sv >> 24));
        int kb0 = kt * 2;
        int kb1 = kb0 + 1;

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float xsc0 = 0.0f, xsc1 = 0.0f;
            if (m0 < M) {
                size_t mb0 = (size_t)(m0 * G + grp) * K_blk + kb0;
                a0 = __ldg(x_u32 + mb0 * 8 + t);
                a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    size_t mb1 = (size_t)(m1 * G + grp) * K_blk + kb0;
                    a1 = __ldg(x_u32 + mb1 * 8 + t);
                    a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                }
            }
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, wv.x, wv.y);
            if (m0 < M) {
                facc[mt][0] = fmaf(wsc0_0 * xsc0, d0, facc[mt][0]);
                facc[mt][1] = fmaf(wsc1_0 * xsc0, d1, facc[mt][1]);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    facc[mt][2] = fmaf(wsc0_0 * xsc1, d2, facc[mt][2]);
                    facc[mt][3] = fmaf(wsc1_0 * xsc1, d3, facc[mt][3]);
                }
            }

            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            xsc0 = 0.0f; xsc1 = 0.0f;
            if (m0 < M) {
                size_t mb0 = (size_t)(m0 * G + grp) * K_blk + kb1;
                a0 = __ldg(x_u32 + mb0 * 8 + t);
                a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    size_t mb1 = (size_t)(m1 * G + grp) * K_blk + kb1;
                    a1 = __ldg(x_u32 + mb1 * 8 + t);
                    a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                }
            }
            d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
            mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, wv.z, wv.w);
            if (m0 < M) {
                facc[mt][0] = fmaf(wsc0_1 * xsc0, d0, facc[mt][0]);
                facc[mt][1] = fmaf(wsc1_1 * xsc0, d1, facc[mt][1]);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    facc[mt][2] = fmaf(wsc0_1 * xsc1, d2, facc[mt][2]);
                    facc[mt][3] = fmaf(wsc1_1 * xsc1, d3, facc[mt][3]);
                }
            }
        }
    }

    __shared__ float s_out[HALF_M ? 8 : 16][32];
    int n_blk = N >> 5;
    int out_K_blk = G * n_blk;
    int out_kb = grp * n_blk + blockIdx.x;
    int lc0 = warp * 8 + 2 * t;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_base = mt * 16;
        if (m_base >= M) break;
        int m0 = m_base + g;
        int m1 = m_base + g + 8;
        if (m0 < M) {
            s_out[g][lc0 + 0] = __half2float(__float2half(facc[mt][0]));
            s_out[g][lc0 + 1] = __half2float(__float2half(facc[mt][1]));
        }
        if constexpr (!HALF_M) {
            if (m1 < M) {
                s_out[g + 8][lc0 + 0] = __half2float(__float2half(facc[mt][2]));
                s_out[g + 8][lc0 + 1] = __half2float(__float2half(facc[mt][3]));
            }
        }
        __syncthreads();
        int rows_in = min(HALF_M ? 8 : 16, M - m_base);
        for (int r = warp; r < rows_in; r += 4) {
            float v = s_out[r][lane];
            float amax = warp_max(fabsf(v));
            uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            float inv_sc = __uint_as_float((uint32_t)(254u - sc_u8) << 23);
            __nv_fp8_e4m3 q(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
            uint8_t qb = *reinterpret_cast<const uint8_t*>(&q);
            size_t mb = (size_t)(m_base + r) * out_K_blk + out_kb;
            out_fp8[mb * 32 + lane] = qb;
            if (lane == 0) out_sc[mb] = ue8m0_f32(sc_u8);
        }
        if (mt + 1 < M_TILES) __syncthreads();
    }
}

static inline void dispatch_mxfp8_swz_tc_dense(
    const uint8_t* x_fp8,
    const float* x_sc,
    const uint8_t* w_swz,
    const uint8_t* s_swz,
    const half* gate_in,
    half* y_f16,
    int M,
    int K,
    int N,
    int add_to_y,
    float swiglu_lim,
    cudaStream_t stream
) {
    bool use_sk4 = (N <= 2304 && K >= 1024);
    int grid = use_sk4 ? ((N + 7) / 8) : ((N + 31) / 32);
    if (use_sk4) {
        if (M <= 8) k_mxfp8_swz_tc_dense_f16<1, true, 4><<<grid, 128, 0, stream>>>(x_fp8, x_sc, w_swz, s_swz, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim);
        else if (M <= 16) k_mxfp8_swz_tc_dense_f16<1, false, 4><<<grid, 128, 0, stream>>>(x_fp8, x_sc, w_swz, s_swz, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim);
        else k_mxfp8_swz_tc_dense_f16<2, false, 4><<<grid, 128, 0, stream>>>(x_fp8, x_sc, w_swz, s_swz, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim);
    } else {
        if (M <= 8) k_mxfp8_swz_tc_dense_f16<1, true, 1><<<grid, 128, 0, stream>>>(x_fp8, x_sc, w_swz, s_swz, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim);
        else if (M <= 16) k_mxfp8_swz_tc_dense_f16<1, false, 1><<<grid, 128, 0, stream>>>(x_fp8, x_sc, w_swz, s_swz, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim);
        else k_mxfp8_swz_tc_dense_f16<2, false, 1><<<grid, 128, 0, stream>>>(x_fp8, x_sc, w_swz, s_swz, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim);
    }
}

__global__ void __launch_bounds__(256, 4) k_mxfp8_to_int4_g32_swz(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_sc,
    uint32_t* __restrict__ w_i4,
    uint8_t* __restrict__ s_i4,
    float* __restrict__ r_i4,
    int N,
    int K
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int K_blk = K >> 5;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const uint8_t* wr = w_fp8 + (size_t)row * K;
    const uint8_t* sr = w_sc + (size_t)row * K_blk;

    float row_am = 0.0f;
    for (int kb = warp; kb < K_blk; kb += 8) {
        float wsc_in = ue8m0_f32(sr[kb]);
        __nv_fp8_e4m3 f8;
        uint8_t raw_b = wr[(kb << 5) + lane];
        memcpy(&f8, &raw_b, 1);
        row_am = fmaxf(row_am, fabsf((float)f8 * wsc_in));
    }
    row_am = warp_max(row_am);
    __shared__ float s_wm[8];
    if (lane == 0) s_wm[warp] = row_am;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_max((lane < 8) ? s_wm[lane] : 0.0f);
        if (lane == 0) {
            float r_sc = (tot > 1e-8f) ? (tot * (1.0f / (7.0f * 255.0f))) : 0.0f;
            r_i4[row] = r_sc;
            s_wm[0] = r_sc;
            s_wm[1] = (tot > 1e-8f) ? (255.0f / tot) : 0.0f;
        }
    }
    __syncthreads();
    float r_sc = s_wm[0];
    float inv_row_am = s_wm[1];
    bool swz = ((N & 7) == 0 && (K & 127) == 0);
    int K_tile = K_blk >> 2;
    int nt = row >> 3;
    int g8 = row & 7;
    int t_sc = g8 >> 1;
    int p_sc = g8 & 1;

    for (int kb = warp; kb < K_blk; kb += 8) {
        float wsc_in = ue8m0_f32(sr[kb]);
        __nv_fp8_e4m3 f8;
        uint8_t raw_b = wr[(kb << 5) + lane];
        memcpy(&f8, &raw_b, 1);
        float v = (float)f8 * wsc_in;
        float am = warp_max(fabsf(v));
        int q_sc = (r_sc > 0.0f) ? max(0, min(255, __float2int_rn(am * inv_row_am))) : 0;
        float eff_sc = (float)q_sc * r_sc;
        float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
        int q = (eff_sc > 0.0f) ? max(-7, min(7, __float2int_rn(v * inv_sc))) : 0;
        uint32_t packed = (uint32_t)(q + 8) << ((lane & 7) * 4);
        packed |= __shfl_xor_sync(0xffffffffu, packed, 1);
        packed |= __shfl_xor_sync(0xffffffffu, packed, 2);
        packed |= __shfl_xor_sync(0xffffffffu, packed, 4);

        if (swz) {
            int kt = kb >> 2;
            int s = kb & 3;
            size_t tidx = (size_t)nt * K_tile + kt;
            if ((lane & 7) == 0) {
                int wi = lane >> 3;
                w_i4[(tidx * 32 + g8 * 4 + wi) * 4 + s] = packed;
            }
            if (lane == 0) {
                s_i4[tidx * 32 + t_sc * 8 + s * 2 + p_sc] = (uint8_t)q_sc;
            }
        } else {
            if ((lane & 7) == 0) {
                w_i4[((size_t)row * K_blk + kb) * 4 + (lane >> 3)] = packed;
            }
            if (lane == 0) {
                s_i4[(size_t)row * K_blk + kb] = (uint8_t)q_sc;
            }
        }
    }
}

__global__ void __launch_bounds__(32, 16) k_precompute_yarn_rope_cs(
    int M,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    const int* __restrict__ d_pos,
    int rope_dim,
    float theta,
    int orig_len,
    float sign,
    float2* __restrict__ out_cs
) {
    int mr = blockIdx.x;
    int i = threadIdx.x;
    int half_r = rope_dim >> 1;
    if (mr >= M || i >= half_r) return;
    int pos = d_pos ? d_pos[mr] : ((d_start_pos ? *d_start_pos : start_pos_val) + mr);
    float freq = exp2f(-((float)(2 * i) / (float)rope_dim) * log2f(theta));
    if (orig_len > 0) {
        float factor = 16.0f;
        float orig_ctx = (float)orig_len;
        float inv_2logt = 0.5f / logf(theta);
        float low = floorf((float)rope_dim * logf(orig_ctx / (32.0f * 6.2831853f)) * inv_2logt);
        float high = ceilf((float)rope_dim * logf(orig_ctx / 6.2831853f) * inv_2logt);
        low = fmaxf(low, 0.0f);
        high = fminf(high, (float)(rope_dim - 1));
        float ramp = fminf(fmaxf(((float)i - low) / fmaxf(high - low, 0.001f), 0.0f), 1.0f);
        freq = (freq / factor) * ramp + freq * (1.0f - ramp);
    }
    float ang = (float)pos * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    sn *= sign;
    out_cs[(size_t)mr * 32 + i] = make_float2(cs, sn);
}

__global__ void __launch_bounds__(256, 4) k_quant_f16_to_i8_eo_g32(
    const half* __restrict__ x,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_sc,
    int32_t* __restrict__ x_sum8,
    int M,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int K_blk = K >> 5;
    if (warp_id >= M * K_blk) return;
    int m = warp_id / K_blk;
    int kb = warp_id - m * K_blk;
    int col = (lane < 16) ? (lane * 2) : ((lane - 16) * 2 + 1);
    float v = __half2float(x[(size_t)m * K + (size_t)kb * 32 + col]);
    float amax = warp_max(fabsf(v));
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int q = (int)rintf(fminf(fmaxf(v * inv, -127.0f), 127.0f));
    x_i8[(size_t)m * K + (size_t)kb * 32 + lane] = (int8_t)q;
    int sum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) {
        x_sc[(size_t)m * K_blk + kb] = sc;
        x_sum8[(size_t)m * K_blk + kb] = sum * 8;
    }
}

template <int MAX_M, int NW>
__global__ void __launch_bounds__(NW * 32, 4) k_int4_g32_dp4a_f16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ w_i4,
    const uint8_t* __restrict__ s_i4,
    const float* __restrict__ r_i4,
    const half* __restrict__ gate_in,
    half* __restrict__ y,
    int M,
    int N,
    int K,
    int add_to_y,
    float swiglu_lim
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * NW + warp;
    if (row >= N) return;
    int K_blk = K >> 5;
    const uint32_t* wr = w_i4 + (size_t)row * (K >> 3);
    const uint8_t* sr = s_i4 + (size_t)row * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        uint4 wv = ld_s_u4(wr + kb * 4);
        float ws = (float)__ldg(sr + kb);
        uint32_t e0 = wv.x & 0x0f0f0f0fu;
        uint32_t e1 = wv.y & 0x0f0f0f0fu;
        uint32_t e2 = wv.z & 0x0f0f0f0fu;
        uint32_t e3 = wv.w & 0x0f0f0f0fu;
        uint32_t o0 = (wv.x >> 4) & 0x0f0f0f0fu;
        uint32_t o1 = (wv.y >> 4) & 0x0f0f0f0fu;
        uint32_t o2 = (wv.z >> 4) & 0x0f0f0f0fu;
        uint32_t o3 = (wv.w >> 4) & 0x0f0f0f0fu;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_i8 + (size_t)m * K + kb * 32);
                uint4 xe = __ldg(xp);
                uint4 xo = __ldg(xp + 1);
                int32_t dp = 0;
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e0), "r"(xe.x));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e1), "r"(xe.y));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e2), "r"(xe.z));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e3), "r"(xe.w));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o0), "r"(xo.x));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o1), "r"(xo.y));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o2), "r"(xo.z));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o3), "r"(xo.w));
                dp -= __ldg(x_sum8 + (size_t)m * K_blk + kb);
                float xs = __ldg(x_sc + (size_t)m * K_blk + kb);
                acc[m] = fmaf((float)dp, ws * xs, acc[m]);
            }
        }
    }
    float rsc = __ldg(r_i4 + row);
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]) * rsc;
            if (lane == 0) {
                size_t oi = (size_t)m * N + row;
                if (gate_in) {
                    v = ds_swiglu(__half2float(gate_in[oi]), v, swiglu_lim);
                } else if (add_to_y) {
                    v += __half2float(y[oi]);
                }
                y[oi] = __float2half(v);
            }
        }
    }
}

template <int MAX_M, int NW>
__global__ void __launch_bounds__(NW * 32, 4) k_mxfp8_vec32_gemv_f16(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sc,
    const half* __restrict__ gate_in,
    half* __restrict__ y,
    int M,
    int N,
    int K,
    int add_to_y,
    float swiglu_lim
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * NW + warp;
    if (row >= N) return;
    int K_blk = K >> 5;
    const uint8_t* wr = w + (size_t)row * K;
    const uint8_t* sr = sc + (size_t)row * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        float ws = ue8m0_f32(__ldg(sr + kb));
        const uint4* wp4 = reinterpret_cast<const uint4*>(wr + (size_t)kb * 32);
        uint4 w0 = ld_s_u4(wp4);
        uint4 w1 = ld_s_u4(wp4 + 1);
        uint32_t wu[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float wf[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t u = wu[i];
            __nv_fp8_e4m3 q0, q1, q2, q3;
            uint8_t b0 = u & 0xffu, b1 = (u >> 8) & 0xffu, b2 = (u >> 16) & 0xffu, b3 = (u >> 24) & 0xffu;
            memcpy(&q0, &b0, 1); memcpy(&q1, &b1, 1); memcpy(&q2, &b2, 1); memcpy(&q3, &b3, 1);
            wf[i * 4 + 0] = (float)q0 * ws;
            wf[i * 4 + 1] = (float)q1 * ws;
            wf[i * 4 + 2] = (float)q2 * ws;
            wf[i * 4 + 3] = (float)q3 * ws;
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K + (size_t)kb * 32);
                float a = acc[m];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint4 xv = __ldg(xp + q);
                    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
                    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xv.z));
                    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xv.w));
                    a = fmaf(f0.x, wf[q * 8 + 0], a);
                    a = fmaf(f0.y, wf[q * 8 + 1], a);
                    a = fmaf(f1.x, wf[q * 8 + 2], a);
                    a = fmaf(f1.y, wf[q * 8 + 3], a);
                    a = fmaf(f2.x, wf[q * 8 + 4], a);
                    a = fmaf(f2.y, wf[q * 8 + 5], a);
                    a = fmaf(f3.x, wf[q * 8 + 6], a);
                    a = fmaf(f3.y, wf[q * 8 + 7], a);
                }
                acc[m] = a;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]);
            if (lane == 0) {
                size_t oi = (size_t)m * N + row;
                if (gate_in) {
                    v = ds_swiglu(__half2float(gate_in[oi]), v, swiglu_lim);
                } else if (add_to_y) {
                    v += __half2float(y[oi]);
                }
                y[oi] = __float2half(v);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_apply_swiglu_inplace_f16(
    const half* __restrict__ gate,
    half* __restrict__ up_io,
    int tot,
    float lim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tot) {
        up_io[i] = __float2half(ds_swiglu(__half2float(gate[i]), __half2float(up_io[i]), lim));
    }
}

__global__ void __launch_bounds__(256, 4) k_apply_swiglu_out_f16(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    int tot,
    float lim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tot) {
        out[i] = __float2half(ds_swiglu(__half2float(gate[i]), __half2float(up[i]), lim));
    }
}

__global__ void __launch_bounds__(256, 4) k_pack_group_slice_f16(
    const half* __restrict__ src,
    half* __restrict__ dst,
    int M,
    int G,
    int g,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)M * D;
    if (idx < tot) {
        int m = (int)(idx / D);
        int c = (int)(idx - (size_t)m * D);
        dst[idx] = src[((size_t)m * G + g) * D + c];
    }
}

__global__ void __launch_bounds__(256, 4) k_unpack_group_slice_f16(
    const half* __restrict__ src,
    half* __restrict__ dst,
    int M,
    int G,
    int g,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)M * D;
    if (idx < tot) {
        int m = (int)(idx / D);
        int c = (int)(idx - (size_t)m * D);
        dst[((size_t)m * G + g) * D + c] = src[idx];
    }
}

struct CublasLtStreamBuf {
    cudaStream_t stream = nullptr;
    bool initialized = false;
    void* workspace = nullptr;
    size_t ws_bytes = 32ULL * 1024ULL * 1024ULL;
    uint8_t* d_x_fp8 = nullptr;
    uint8_t* d_x_sc = nullptr;
    int8_t* d_x_i8 = nullptr;
    float* d_x_i8_sc = nullptr;
    int32_t* d_x_sum8 = nullptr;
    int8_t* d_x_i8_b = nullptr;
    float* d_x_i8_sc_b = nullptr;
    int32_t* d_x_sum8_b = nullptr;
    float2* d_rope_cs = nullptr;
    half* d_swiglu_tmp = nullptr;
    uint32_t* d_router_done = nullptr;
    size_t x_cap = 0;
    size_t swiglu_cap = 0;
};

struct LtAlgoKey {
    int m;
    int k;
    int n;
    int ldc;
    int add;
    bool operator==(const LtAlgoKey& o) const {
        return m == o.m && k == o.k && n == o.n && ldc == o.ldc && add == o.add;
    }
};

struct LtAlgoKeyHash {
    size_t operator()(const LtAlgoKey& k) const {
        uint64_t h = (uint64_t)(uint32_t)k.m * 0x9e3779b97f4a7c15ULL;
        h ^= (uint64_t)(uint32_t)k.k * 0xbf58476d1ce4e5b9ULL + (h << 6) + (h >> 2);
        h ^= (uint64_t)(uint32_t)k.n * 0x94d049bb133111ebULL + (h << 6) + (h >> 2);
        h ^= (uint64_t)(uint32_t)k.ldc * 0x517cc1b727220a95ULL + (h << 6) + (h >> 2);
        h ^= (uint64_t)(uint32_t)k.add;
        return (size_t)h;
    }
};

struct CublasLtCtx {
    cublasLtHandle_t handle = nullptr;
    cudaStream_t aux_stream = nullptr;
    CublasLtStreamBuf slots[2];
    std::unordered_map<LtAlgoKey, cublasLtMatmulAlgo_t, LtAlgoKeyHash> algo_cache;
    std::mutex mu;
};

static CublasLtCtx g_lt[8];

static void init_lt_slot(CublasLtStreamBuf& s, cudaStream_t stream) {
    s.stream = stream;
    cudaMalloc(&s.workspace, s.ws_bytes);
    size_t cap = 8192ULL * 5120ULL;
    cudaMalloc(&s.d_x_fp8, cap);
    cudaMalloc(&s.d_x_sc, 8192ULL * 520ULL);
    cudaMalloc(&s.d_x_i8, 256ULL * 16384ULL);
    cudaMalloc(&s.d_x_i8_sc, 256ULL * 512ULL * 4ULL);
    cudaMalloc(&s.d_x_sum8, 256ULL * 512ULL * 4ULL);
    cudaMalloc(&s.d_x_i8_b, 256ULL * 16384ULL);
    cudaMalloc(&s.d_x_i8_sc_b, 256ULL * 512ULL * 4ULL);
    cudaMalloc(&s.d_x_sum8_b, 256ULL * 512ULL * 4ULL);
    cudaMalloc(&s.d_rope_cs, 64ULL * 32ULL * sizeof(float2));
    size_t scap = 4096ULL * 2304ULL;
    cudaMalloc(&s.d_swiglu_tmp, scap * sizeof(half));
    cudaMalloc(&s.d_router_done, sizeof(uint32_t));
    cudaMemset(s.d_router_done, 0, sizeof(uint32_t));
    s.x_cap = cap;
    s.swiglu_cap = scap;
    s.initialized = true;
}

static std::pair<CublasLtCtx*, CublasLtStreamBuf*> get_lt_slot(cudaStream_t stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    CublasLtCtx& c = g_lt[dev];
    if (!c.handle) {
        std::lock_guard<std::mutex> lk(c.mu);
        if (!c.handle) {
            cublasLtCreate(&c.handle);
            init_lt_slot(c.slots[0], nullptr);
            init_lt_slot(c.slots[1], c.aux_stream);
        }
    }
    int idx = (c.aux_stream != nullptr && stream == c.aux_stream) ? 1 : 0;
    return {&c, &c.slots[idx]};
}

#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8))
static bool cublaslt_select_algo(
    CublasLtCtx& ctx,
    CublasLtStreamBuf& sb,
    const LtAlgoKey& akey,
    cublasLtMatmulDesc_t op,
    cublasLtMatrixLayout_t a_desc,
    cublasLtMatrixLayout_t b_desc,
    cublasLtMatrixLayout_t c_desc,
    const uint8_t* w_fp8,
    const uint8_t* x_fp8,
    half* y,
    int M,
    int add_to_y,
    cudaStream_t stream,
    cublasLtMatmulAlgo_t& out_algo
) {
    {
        std::lock_guard<std::mutex> lk(ctx.mu);
        auto it = ctx.algo_cache.find(akey);
        if (it != ctx.algo_cache.end()) {
            out_algo = it->second;
            return true;
        }
    }
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &sb.ws_bytes, sizeof(sb.ws_bytes));
    cublasLtMatmulHeuristicResult_t results[32]{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        ctx.handle, op, a_desc, b_desc, c_desc, c_desc, pref, 32, results, &returned
    );
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS || returned == 0) return false;

    int best_idx = 0;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap_st);
    if (returned > 1 && M >= 256 && add_to_y == 0 && cap_st == cudaStreamCaptureStatusNone) {
        int n_try = (returned < 8) ? returned : 8;
        float alpha = 1.0f;
        float beta = 0.0f;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
            float best_ms = 1e30f;
            for (int i = 0; i < n_try; ++i) {
                if (cublasLtMatmul(
                        ctx.handle, op, &alpha, w_fp8, a_desc, x_fp8, b_desc,
                        &beta, y, c_desc, y, c_desc, &results[i].algo, sb.workspace, sb.ws_bytes, stream
                    ) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                cudaEventRecord(ev0, stream);
                if (cublasLtMatmul(
                        ctx.handle, op, &alpha, w_fp8, a_desc, x_fp8, b_desc,
                        &beta, y, c_desc, y, c_desc, &results[i].algo, sb.workspace, sb.ws_bytes, stream
                    ) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float ms = 1e30f;
                if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < best_ms) {
                    best_ms = ms;
                    best_idx = i;
                }
            }
        }
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
    }
    out_algo = results[best_idx].algo;
    std::lock_guard<std::mutex> lk(ctx.mu);
    ctx.algo_cache[akey] = out_algo;
    return true;
}
#endif

static bool cublaslt_mxfp8_gemm_f16(
    const half* x,
    const uint8_t* w_fp8,
    const uint8_t* w_sc_swz,
    half* y,
    int M,
    int K,
    int N,
    int add_to_y,
    cudaStream_t stream
) {
#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8))
    if (!w_sc_swz || (M < 1) || (K & 31) != 0 || (N & 31) != 0) return false;
    auto pair = get_lt_slot(stream);
    CublasLtCtx& ctx = *pair.first;
    CublasLtStreamBuf& sb = *pair.second;
    if ((size_t)M * K > sb.x_cap) return false;
    int K_blk = K >> 5;
    int M_pad = ((M + 127) / 128) * 128;
    int K_blk_pad = ((K_blk + 3) / 4) * 4;
    int tot_blks = M_pad * K_blk_pad;
    k_quant_f16_to_mxfp8_128x4<<<(tot_blks + 63) / 64, 256, 0, stream>>>(
        x, sb.d_x_fp8, sb.d_x_sc, M, K, M_pad, K_blk, K_blk_pad
    );

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    bool ok = false;
    do {
        if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        const void* pa = w_sc_swz;
        const void* pb = sb.d_x_sc;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa, sizeof(pa));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb, sizeof(pb));

        if (cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16F, N, M, N) != CUBLAS_STATUS_SUCCESS) break;

        LtAlgoKey akey{M, K, N, N, add_to_y ? 1 : 0};
        cublasLtMatmulAlgo_t algo{};
        if (!cublaslt_select_algo(ctx, sb, akey, op, a_desc, b_desc, c_desc, w_fp8, sb.d_x_fp8, y, M, add_to_y, stream, algo)) {
            break;
        }
        float alpha = 1.0f;
        float beta = add_to_y ? 1.0f : 0.0f;
        if (cublasLtMatmul(
                ctx.handle, op, &alpha, w_fp8, a_desc, sb.d_x_fp8, b_desc,
                &beta, y, c_desc, y, c_desc, &algo, sb.workspace, sb.ws_bytes, stream
            ) == CUBLAS_STATUS_SUCCESS) {
            ok = true;
        }
    } while (false);
    if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
    if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
    if (op) cublasLtMatmulDescDestroy(op);
    return ok;
#else
    (void)x; (void)w_fp8; (void)w_sc_swz; (void)y; (void)M; (void)K; (void)N; (void)add_to_y; (void)stream;
    return false;
#endif
}

template <bool Cond, typename T, typename F>
struct CondType { using type = T; };
template <typename T, typename F>
struct CondType<false, T, F> { using type = F; };

template <int MAX_M, int NW, bool KEEP_L2>
__global__ void __launch_bounds__(NW * 32, 4) k_int4_g32_dp4a_f16_l2(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ w_i4,
    const uint8_t* __restrict__ s_i4,
    const float* __restrict__ r_i4,
    const half* __restrict__ gate_in,
    half* __restrict__ y,
    int M,
    int N,
    int K,
    int add_to_y,
    float swiglu_lim
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * NW + warp;
    if (row >= N) return;
    int K_blk = K >> 5;
    const uint32_t* wr = w_i4 + (size_t)row * (K >> 3);
    const uint8_t* sr = s_i4 + (size_t)row * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        uint4 wv = KEEP_L2 ? __ldg(reinterpret_cast<const uint4*>(wr + kb * 4)) : ld_s_u4(wr + kb * 4);
        float ws = (float)__ldg(sr + kb);
        uint32_t e0 = wv.x & 0x0f0f0f0fu;
        uint32_t e1 = wv.y & 0x0f0f0f0fu;
        uint32_t e2 = wv.z & 0x0f0f0f0fu;
        uint32_t e3 = wv.w & 0x0f0f0f0fu;
        uint32_t o0 = (wv.x >> 4) & 0x0f0f0f0fu;
        uint32_t o1 = (wv.y >> 4) & 0x0f0f0f0fu;
        uint32_t o2 = (wv.z >> 4) & 0x0f0f0f0fu;
        uint32_t o3 = (wv.w >> 4) & 0x0f0f0f0fu;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_i8 + (size_t)m * K + kb * 32);
                uint4 xe = __ldg(xp);
                uint4 xo = __ldg(xp + 1);
                int32_t dp = 0;
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e0), "r"(xe.x));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e1), "r"(xe.y));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e2), "r"(xe.z));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e3), "r"(xe.w));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o0), "r"(xo.x));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o1), "r"(xo.y));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o2), "r"(xo.z));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o3), "r"(xo.w));
                dp -= __ldg(x_sum8 + (size_t)m * K_blk + kb);
                float xs = __ldg(x_sc + (size_t)m * K_blk + kb);
                acc[m] = fmaf((float)dp, ws * xs, acc[m]);
            }
        }
    }
    float rsc = __ldg(r_i4 + row);
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum(acc[m]) * rsc;
            if (lane == 0) {
                size_t oi = (size_t)m * N + row;
                if (gate_in) {
                    v = ds_swiglu(__half2float(gate_in[oi]), v, swiglu_lim);
                } else if (add_to_y) {
                    v += __half2float(y[oi]);
                }
                y[oi] = __float2half(v);
            }
        }
    }
}

__device__ __forceinline__ void mma_m16n8k32_s8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <int M_TILES, int SPLIT_K, bool IS_HEAD, int N_WARPS, int N_TILES, bool USE_SMEM_X, bool HALF_M, bool APPLY_ROPE, bool OUT_F32 = false>
__global__ void __launch_bounds__(N_WARPS * 32, (M_TILES == 1) ? ((N_WARPS == 2) ? 12 : (IS_HEAD ? 4 : ((HALF_M && N_TILES == 1) ? 8 : 6))) : ((N_WARPS == 2) ? 8 : 4))
k_int4_g32_tc_m16n8k32_f16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ w_i4,
    const typename CondType<IS_HEAD, half, uint8_t>::type* __restrict__ s_i4,
    const float* __restrict__ r_i4,
    const half* __restrict__ gate_in,
    half* __restrict__ y,
    int M,
    int N,
    int K,
    int add_to_y,
    float swiglu_lim,
    const float2* __restrict__ d_rope_cs
) {
    using ScVecT = typename CondType<IS_HEAD, uint4, uint2>::type;
    constexpr int N_SUB = (SPLIT_K == 2) ? 2 : 1;
    constexpr int ROWS_P1 = N_WARPS * N_TILES * 8;
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int sub_n = (SPLIT_K == 2) ? (warp >> 1) : 0;
    int sk = (SPLIT_K == 2) ? (warp & 1) : ((SPLIT_K == 4) ? warp : 0);

    int row_base = (SPLIT_K == 1) ? (blockIdx.x * ROWS_P1 + warp * (N_TILES * 8))
                 : ((SPLIT_K == 2) ? (blockIdx.x * (16 * N_TILES) + sub_n * (8 * N_TILES))
                                   : (blockIdx.x * (8 * N_TILES)));
    if (row_base >= N) return;

    int K_blk = K >> 5;
    int K_tile = K_blk >> 2;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint4* w_tile4 = reinterpret_cast<const uint4*>(w_i4);

    int tile_n[N_TILES];
    bool row_valid[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tile_n[nt] = (row_base >> 3) + nt;
        row_valid[nt] = (tile_n[nt] * 8 < N);
    }

    float facc[N_TILES][M_TILES][ACC_LEN];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            facc[nt][mt][0] = 0.0f;
            facc[nt][mt][1] = 0.0f;
            if constexpr (!HALF_M) {
                facc[nt][mt][2] = 0.0f;
                facc[nt][mt][3] = 0.0f;
            }
        }
    }

    int kb_init = sk * 4;
    int kb_step = SPLIT_K * 4;
    constexpr bool DO_PREFETCH = !USE_SMEM_X && (M_TILES == 1 || (M_TILES == 2 && SPLIT_K == 1));
    __shared__ uint32_t s_x[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 32 : 1];
    __shared__ float s_xsc[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 4 : 1];
    __shared__ int32_t s_xs8[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 4 : 1];

    uint4 pf_w[DO_PREFETCH ? N_TILES : 1];
    ScVecT pf_s[DO_PREFETCH ? N_TILES : 1];
    if constexpr (DO_PREFETCH) {
        if (kb_init < K_blk) {
            int kt0 = kb_init >> 2;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                size_t tidx = (size_t)tile_n[nt] * K_tile + kt0;
                pf_w[nt] = row_valid[nt] ? ld_s_u4_256(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                if constexpr (IS_HEAD) {
                    pf_s[nt] = row_valid[nt] ? __ldg(reinterpret_cast<const uint4*>(s_i4 + tidx * 32) + t) : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    pf_s[nt] = row_valid[nt] ? __ldg(reinterpret_cast<const uint2*>(s_i4 + tidx * 32) + t) : make_uint2(0u, 0u);
                }
            }
        }
    }

    for (int kb = kb_init; kb < K_blk; kb += kb_step) {
        int kt = kb >> 2;
        uint4 wv_pre[USE_SMEM_X ? N_TILES : 1];
        ScVecT sv_pre[USE_SMEM_X ? N_TILES : 1];
        if constexpr (USE_SMEM_X) {
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                size_t tidx = (size_t)tile_n[nt] * K_tile + kt;
                wv_pre[nt] = row_valid[nt] ? ld_s_u4_256(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                if constexpr (IS_HEAD) {
                    sv_pre[nt] = row_valid[nt] ? __ldg(reinterpret_cast<const uint4*>(s_i4 + tidx * 32) + t) : make_uint4(0u, 0u, 0u, 0u);
                } else {
                    sv_pre[nt] = row_valid[nt] ? __ldg(reinterpret_cast<const uint2*>(s_i4 + tidx * 32) + t) : make_uint2(0u, 0u);
                }
            }
            int tid = threadIdx.x;
            constexpr int n_th = N_WARPS * 32;
            int tot_u2 = M * 16;
            for (int idx = tid; idx < tot_u2; idx += n_th) {
                int mr = idx >> 4;
                int c2 = idx & 15;
                int s_b = c2 >> 2;
                int u_in = (c2 & 3) << 1;
                size_t mb = (size_t)mr * K_blk + (kb + s_b);
                uint2 v2 = __ldg(reinterpret_cast<const uint2*>(x_u32 + mb * 8 + u_in));
                *reinterpret_cast<uint2*>(&s_x[mr][c2 << 1]) = v2;
            }
            int tot_sc = M * 4;
            for (int idx = tid; idx < tot_sc; idx += n_th) {
                int mr = idx >> 2;
                int s_b = idx & 3;
                size_t mb = (size_t)mr * K_blk + (kb + s_b);
                s_xsc[mr][s_b] = __ldg(x_sc + mb);
                s_xs8[mr][s_b] = __ldg(x_sum8 + mb);
            }
            __syncthreads();
        }

        uint32_t bw[N_TILES][4];
        float swz_sc0[N_TILES][4];
        float swz_sc1[N_TILES][4];
        uint4 nxt_w[DO_PREFETCH ? N_TILES : 1];
        ScVecT nxt_s[DO_PREFETCH ? N_TILES : 1];
        if constexpr (DO_PREFETCH) {
            int kb_nxt = kb + kb_step;
            if (kb_nxt < K_blk) {
                int ktn = kb_nxt >> 2;
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    size_t tidx = (size_t)tile_n[nt] * K_tile + ktn;
                    nxt_w[nt] = row_valid[nt] ? ld_s_u4_256(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (IS_HEAD) {
                        nxt_s[nt] = row_valid[nt] ? __ldg(reinterpret_cast<const uint4*>(s_i4 + tidx * 32) + t) : make_uint4(0u, 0u, 0u, 0u);
                    } else {
                        nxt_s[nt] = row_valid[nt] ? __ldg(reinterpret_cast<const uint2*>(s_i4 + tidx * 32) + t) : make_uint2(0u, 0u);
                    }
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            uint4 wv;
            if constexpr (DO_PREFETCH) {
                wv = pf_w[nt];
                pf_w[nt] = nxt_w[nt];
            } else if constexpr (USE_SMEM_X) {
                wv = wv_pre[nt];
            } else {
                size_t tidx = (size_t)tile_n[nt] * K_tile + kt;
                wv = row_valid[nt] ? ld_s_u4_256(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
            }
            bw[nt][0] = wv.x; bw[nt][1] = wv.y; bw[nt][2] = wv.z; bw[nt][3] = wv.w;
            if constexpr (IS_HEAD) {
                uint4 sv;
                if constexpr (DO_PREFETCH) {
                    sv = pf_s[nt];
                    pf_s[nt] = nxt_s[nt];
                } else if constexpr (USE_SMEM_X) {
                    sv = sv_pre[nt];
                } else {
                    size_t tidx = (size_t)tile_n[nt] * K_tile + kt;
                    sv = row_valid[nt] ? __ldg(reinterpret_cast<const uint4*>(s_i4 + tidx * 32) + t) : make_uint4(0u, 0u, 0u, 0u);
                }
                float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
                float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
                float2 sf2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
                float2 sf3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
                swz_sc0[nt][0] = sf0.x; swz_sc1[nt][0] = sf0.y;
                swz_sc0[nt][1] = sf1.x; swz_sc1[nt][1] = sf1.y;
                swz_sc0[nt][2] = sf2.x; swz_sc1[nt][2] = sf2.y;
                swz_sc0[nt][3] = sf3.x; swz_sc1[nt][3] = sf3.y;
            } else {
                uint2 sv;
                if constexpr (DO_PREFETCH) {
                    sv = pf_s[nt];
                    pf_s[nt] = nxt_s[nt];
                } else if constexpr (USE_SMEM_X) {
                    sv = sv_pre[nt];
                } else {
                    size_t tidx = (size_t)tile_n[nt] * K_tile + kt;
                    sv = row_valid[nt] ? __ldg(reinterpret_cast<const uint2*>(s_i4 + tidx * 32) + t) : make_uint2(0u, 0u);
                }
                swz_sc0[nt][0] = (float)(sv.x & 0xffu);
                swz_sc1[nt][0] = (float)((sv.x >> 8) & 0xffu);
                swz_sc0[nt][1] = (float)((sv.x >> 16) & 0xffu);
                swz_sc1[nt][1] = (float)(sv.x >> 24);
                swz_sc0[nt][2] = (float)(sv.y & 0xffu);
                swz_sc1[nt][2] = (float)((sv.y >> 8) & 0xffu);
                swz_sc0[nt][3] = (float)((sv.y >> 16) & 0xffu);
                swz_sc1[nt][3] = (float)(sv.y >> 24);
            }
        }

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int kbs = kb + s;
            uint32_t b0[N_TILES], b1[N_TILES];
            float wsc0[N_TILES], wsc1[N_TILES];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                b0[nt] = bw[nt][s] & 0x0f0f0f0fu;
                b1[nt] = (bw[nt][s] >> 4) & 0x0f0f0f0fu;
                wsc0[nt] = swz_sc0[nt][s];
                wsc1[nt] = swz_sc1[nt][s];
            }

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 16 + g;
                int m1 = mt * 16 + g + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float xsc0 = 0.0f, xsc1 = 0.0f;
                int32_t s80 = 0, s81 = 0;
                if constexpr (USE_SMEM_X) {
                    if (m0 < M) {
                        a0 = s_x[m0][s * 8 + t];
                        a2 = s_x[m0][s * 8 + 4 + t];
                        xsc0 = s_xsc[m0][s];
                        s80 = s_xs8[m0][s];
                    }
                    if constexpr (!HALF_M) {
                        if (m1 < M) {
                            a1 = s_x[m1][s * 8 + t];
                            a3 = s_x[m1][s * 8 + 4 + t];
                            xsc1 = s_xsc[m1][s];
                            s81 = s_xs8[m1][s];
                        }
                    }
                } else {
                    if (m0 < M) {
                        size_t mb0 = (size_t)m0 * K_blk + kbs;
                        a0 = __ldg(x_u32 + mb0 * 8 + t);
                        a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                        xsc0 = __ldg(x_sc + mb0);
                        s80 = __ldg(x_sum8 + mb0);
                    }
                    if constexpr (!HALF_M) {
                        if (m1 < M) {
                            size_t mb1 = (size_t)m1 * K_blk + kbs;
                            a1 = __ldg(x_u32 + mb1 * 8 + t);
                            a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                            xsc1 = __ldg(x_sc + mb1);
                            s81 = __ldg(x_sum8 + mb1);
                        }
                    }
                }
                int32_t dm0[N_TILES], dm1[N_TILES], dm2[N_TILES], dm3[N_TILES];
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    dm0[nt] = 0; dm1[nt] = 0; dm2[nt] = 0; dm3[nt] = 0;
                    mma_m16n8k32_s8_s8(dm0[nt], dm1[nt], dm2[nt], dm3[nt], a0, a1, a2, a3, b0[nt], b1[nt]);
                }
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    if (m0 < M) {
                        facc[nt][mt][0] = fmaf(wsc0[nt] * xsc0, (float)(dm0[nt] - s80), facc[nt][mt][0]);
                        facc[nt][mt][1] = fmaf(wsc1[nt] * xsc0, (float)(dm1[nt] - s80), facc[nt][mt][1]);
                    }
                    if constexpr (!HALF_M) {
                        if (m1 < M) {
                            facc[nt][mt][2] = fmaf(wsc0[nt] * xsc1, (float)(dm2[nt] - s81), facc[nt][mt][2]);
                            facc[nt][mt][3] = fmaf(wsc1[nt] * xsc1, (float)(dm3[nt] - s81), facc[nt][mt][3]);
                        }
                    }
                }
            }
        }
        if constexpr (USE_SMEM_X) __syncthreads();
    }

    auto store_pair = [&](int m, int c0, float v0, float v1) {
        if constexpr (APPLY_ROPE) {
            float2 hv = __half22float2(__floats2half2_rn(v0, v1));
            int head_col = c0 & 511;
            if (head_col >= 448 && d_rope_cs != nullptr) {
                int pair_idx = (head_col - 448) >> 1;
                float2 cs = __ldg(d_rope_cs + (size_t)m * 32 + pair_idx);
                float rx = hv.x * cs.x - hv.y * cs.y;
                float ry = hv.x * cs.y + hv.y * cs.x;
                hv.x = rx;
                hv.y = ry;
            }
            if (c0 + 1 < N) {
                *reinterpret_cast<half2*>(y + (size_t)m * N + c0) = __float22half2_rn(hv);
            } else if (c0 < N) {
                y[(size_t)m * N + c0] = __float2half(hv.x);
            }
        } else if constexpr (OUT_F32) {
            size_t oi = (size_t)m * N + c0;
            float* yf = reinterpret_cast<float*>(y);
            if (c0 + 1 < N) {
                *reinterpret_cast<float2*>(yf + oi) = make_float2(v0, v1);
            } else if (c0 < N) {
                yf[oi] = v0;
            }
        } else {
            size_t oi = (size_t)m * N + c0;
            if (gate_in) {
                if (c0 < N) y[oi] = __float2half(ds_swiglu(__half2float(gate_in[oi]), v0, swiglu_lim));
                if (c0 + 1 < N) y[oi + 1] = __float2half(ds_swiglu(__half2float(gate_in[oi + 1]), v1, swiglu_lim));
            } else if (add_to_y) {
                if (c0 < N) y[oi] = __float2half(v0 + __half2float(y[oi]));
                if (c0 + 1 < N) y[oi + 1] = __float2half(v1 + __half2float(y[oi + 1]));
            } else {
                if (c0 + 1 < N) {
                    *reinterpret_cast<half2*>(y + oi) = __floats2half2_rn(v0, v1);
                } else if (c0 < N) {
                    y[oi] = __float2half(v0);
                }
            }
        }
    };

    if constexpr (SPLIT_K == 1) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int c0 = row_base + nt * 8 + 2 * t;
            float rs0 = IS_HEAD ? 1.0f : ((c0 < N) ? __ldg(r_i4 + c0) : 0.0f);
            float rs1 = IS_HEAD ? 1.0f : ((c0 + 1 < N) ? __ldg(r_i4 + c0 + 1) : 0.0f);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 16 + g;
                int m1 = mt * 16 + g + 8;
                if (m0 < M) store_pair(m0, c0, facc[nt][mt][0] * rs0, facc[nt][mt][1] * rs1);
                if constexpr (!HALF_M) {
                    if (m1 < M) store_pair(m1, c0, facc[nt][mt][2] * rs0, facc[nt][mt][3] * rs1);
                }
            }
        }
    } else {
        __shared__ float s_red[N_SUB][SPLIT_K][HALF_M ? 8 : 16][8];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int c0 = row_base + nt * 8 + 2 * t;
            float rs0 = IS_HEAD ? 1.0f : ((c0 < N) ? __ldg(r_i4 + c0) : 0.0f);
            float rs1 = IS_HEAD ? 1.0f : ((c0 + 1 < N) ? __ldg(r_i4 + c0 + 1) : 0.0f);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                s_red[sub_n][sk][g][2 * t + 0] = facc[nt][mt][0];
                s_red[sub_n][sk][g][2 * t + 1] = facc[nt][mt][1];
                if constexpr (!HALF_M) {
                    s_red[sub_n][sk][g + 8][2 * t + 0] = facc[nt][mt][2];
                    s_red[sub_n][sk][g + 8][2 * t + 1] = facc[nt][mt][3];
                }
                __syncthreads();
                if (sk == 0) {
                    int m0 = mt * 16 + g;
                    int m1 = mt * 16 + g + 8;
                    if (m0 < M) {
                        float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
                        for (int w = 0; w < SPLIT_K; ++w) {
                            v0 += s_red[sub_n][w][g][2 * t + 0];
                            v1 += s_red[sub_n][w][g][2 * t + 1];
                        }
                        store_pair(m0, c0, v0 * rs0, v1 * rs1);
                    }
                    if constexpr (!HALF_M) {
                        if (m1 < M) {
                            float v2 = 0.0f, v3 = 0.0f;
#pragma unroll
                            for (int w = 0; w < SPLIT_K; ++w) {
                                v2 += s_red[sub_n][w][g + 8][2 * t + 0];
                                v3 += s_red[sub_n][w][g + 8][2 * t + 1];
                            }
                            store_pair(m1, c0, v2 * rs0, v3 * rs1);
                        }
                    }
                }
                if (mt + 1 < M_TILES || nt + 1 < N_TILES) __syncthreads();
            }
        }
    }
}

template <int M_TILES, bool HALF_M, int N_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? (HALF_M ? 8 : 4) : 2)
k_int4_g32_tc_fused_gu_swiglu_f16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ wg_i4,
    const uint8_t* __restrict__ sg_i4,
    const float* __restrict__ rg_i4,
    const uint32_t* __restrict__ wu_i4,
    const uint8_t* __restrict__ su_i4,
    const float* __restrict__ ru_i4,
    half* __restrict__ y_out,
    int M,
    int N,
    int K,
    float swiglu_lim
) {
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    int sk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = blockIdx.x * (N_TILES * 8);
    if (row_base >= N) return;

    int K_blk = K >> 5;
    int K_tile = K_blk >> 2;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint4* wg_tile4 = reinterpret_cast<const uint4*>(wg_i4);
    const uint4* wu_tile4 = reinterpret_cast<const uint4*>(wu_i4);

    int tile_n[N_TILES];
    bool r_ok[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int rb = row_base + nt * 8;
        tile_n[nt] = rb >> 3;
        r_ok[nt] = (rb < N);
    }

    float fg[M_TILES][N_TILES][ACC_LEN];
    float fu[M_TILES][N_TILES][ACC_LEN];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            fg[mt][nt][0] = 0.0f; fg[mt][nt][1] = 0.0f;
            fu[mt][nt][0] = 0.0f; fu[mt][nt][1] = 0.0f;
            if constexpr (!HALF_M) {
                fg[mt][nt][2] = 0.0f; fg[mt][nt][3] = 0.0f;
                fu[mt][nt][2] = 0.0f; fu[mt][nt][3] = 0.0f;
            }
        }
    }

    constexpr bool DO_PF = (M_TILES <= 1);
    uint4 pf_wg[N_TILES]{}, pf_wu[N_TILES]{};
    uint2 pf_sg[N_TILES]{}, pf_su[N_TILES]{};
    if constexpr (DO_PF) {
        if (sk < K_tile) {
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                size_t tidx0 = (size_t)tile_n[nt] * K_tile + sk;
                pf_wg[nt] = r_ok[nt] ? ld_s_u4_256(wg_tile4 + tidx0 * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                pf_wu[nt] = r_ok[nt] ? ld_s_u4_256(wu_tile4 + tidx0 * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                pf_sg[nt] = r_ok[nt] ? __ldg(reinterpret_cast<const uint2*>(sg_i4 + tidx0 * 32) + t) : make_uint2(0u, 0u);
                pf_su[nt] = r_ok[nt] ? __ldg(reinterpret_cast<const uint2*>(su_i4 + tidx0 * 32) + t) : make_uint2(0u, 0u);
            }
        }
    }

    for (int kt = sk; kt < K_tile; kt += 4) {
        int kb = kt << 2;
        uint32_t bwg[N_TILES][4], bwu[N_TILES][4];
        float swg0[N_TILES][4], swg1[N_TILES][4], swu0[N_TILES][4], swu1[N_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            uint4 wvg, wvu;
            uint2 svg, svu;
            if constexpr (DO_PF) {
                int kt_n = kt + 4;
                uint4 n_wg{}, n_wu{};
                uint2 n_sg{}, n_su{};
                if (kt_n < K_tile) {
                    size_t tidxn = (size_t)tile_n[nt] * K_tile + kt_n;
                    n_wg = r_ok[nt] ? ld_s_u4_256(wg_tile4 + tidxn * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    n_wu = r_ok[nt] ? ld_s_u4_256(wu_tile4 + tidxn * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    n_sg = r_ok[nt] ? __ldg(reinterpret_cast<const uint2*>(sg_i4 + tidxn * 32) + t) : make_uint2(0u, 0u);
                    n_su = r_ok[nt] ? __ldg(reinterpret_cast<const uint2*>(su_i4 + tidxn * 32) + t) : make_uint2(0u, 0u);
                }
                wvg = pf_wg[nt]; wvu = pf_wu[nt]; svg = pf_sg[nt]; svu = pf_su[nt];
                pf_wg[nt] = n_wg; pf_wu[nt] = n_wu; pf_sg[nt] = n_sg; pf_su[nt] = n_su;
            } else {
                size_t tidx = (size_t)tile_n[nt] * K_tile + kt;
                wvg = r_ok[nt] ? ld_s_u4_256(wg_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                wvu = r_ok[nt] ? ld_s_u4_256(wu_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                svg = r_ok[nt] ? __ldg(reinterpret_cast<const uint2*>(sg_i4 + tidx * 32) + t) : make_uint2(0u, 0u);
                svu = r_ok[nt] ? __ldg(reinterpret_cast<const uint2*>(su_i4 + tidx * 32) + t) : make_uint2(0u, 0u);
            }
            bwg[nt][0] = wvg.x; bwg[nt][1] = wvg.y; bwg[nt][2] = wvg.z; bwg[nt][3] = wvg.w;
            bwu[nt][0] = wvu.x; bwu[nt][1] = wvu.y; bwu[nt][2] = wvu.z; bwu[nt][3] = wvu.w;
            swg0[nt][0] = (float)(svg.x & 0xffu); swg1[nt][0] = (float)((svg.x >> 8) & 0xffu);
            swg0[nt][1] = (float)((svg.x >> 16) & 0xffu); swg1[nt][1] = (float)(svg.x >> 24);
            swg0[nt][2] = (float)(svg.y & 0xffu); swg1[nt][2] = (float)((svg.y >> 8) & 0xffu);
            swg0[nt][3] = (float)((svg.y >> 16) & 0xffu); swg1[nt][3] = (float)(svg.y >> 24);
            swu0[nt][0] = (float)(svu.x & 0xffu); swu1[nt][0] = (float)((svu.x >> 8) & 0xffu);
            swu0[nt][1] = (float)((svu.x >> 16) & 0xffu); swu1[nt][1] = (float)(svu.x >> 24);
            swu0[nt][2] = (float)(svu.y & 0xffu); swu1[nt][2] = (float)((svu.y >> 8) & 0xffu);
            swu0[nt][3] = (float)((svu.y >> 16) & 0xffu); swu1[nt][3] = (float)(svu.y >> 24);
        }

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int kbs = kb + s;
            uint32_t bg0[N_TILES], bg1[N_TILES], bu0[N_TILES], bu1[N_TILES];
            float wg0[N_TILES], wg1[N_TILES], wu0[N_TILES], wu1[N_TILES];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                bg0[nt] = bwg[nt][s] & 0x0f0f0f0fu;
                bg1[nt] = (bwg[nt][s] >> 4) & 0x0f0f0f0fu;
                bu0[nt] = bwu[nt][s] & 0x0f0f0f0fu;
                bu1[nt] = (bwu[nt][s] >> 4) & 0x0f0f0f0fu;
                wg0[nt] = swg0[nt][s]; wg1[nt] = swg1[nt][s];
                wu0[nt] = swu0[nt][s]; wu1[nt] = swu1[nt][s];
            }
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 16 + g;
                int m1 = mt * 16 + g + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float xsc0 = 0.0f, xsc1 = 0.0f;
                int32_t s80 = 0, s81 = 0;
                if (m0 < M) {
                    size_t mb0 = (size_t)m0 * K_blk + kbs;
                    a0 = __ldg(x_u32 + mb0 * 8 + t);
                    a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                    xsc0 = __ldg(x_sc + mb0);
                    s80 = __ldg(x_sum8 + mb0);
                }
                if constexpr (!HALF_M) {
                    if (m1 < M) {
                        size_t mb1 = (size_t)m1 * K_blk + kbs;
                        a1 = __ldg(x_u32 + mb1 * 8 + t);
                        a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                        xsc1 = __ldg(x_sc + mb1);
                        s81 = __ldg(x_sum8 + mb1);
                    }
                }
                int32_t dg[N_TILES][4], du[N_TILES][4];
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    dg[nt][0] = 0; dg[nt][1] = 0; dg[nt][2] = 0; dg[nt][3] = 0;
                    du[nt][0] = 0; du[nt][1] = 0; du[nt][2] = 0; du[nt][3] = 0;
                    mma_m16n8k32_s8_s8(dg[nt][0], dg[nt][1], dg[nt][2], dg[nt][3], a0, a1, a2, a3, bg0[nt], bg1[nt]);
                    mma_m16n8k32_s8_s8(du[nt][0], du[nt][1], du[nt][2], du[nt][3], a0, a1, a2, a3, bu0[nt], bu1[nt]);
                }
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    if (m0 < M) {
                        fg[mt][nt][0] = fmaf(wg0[nt] * xsc0, (float)(dg[nt][0] - s80), fg[mt][nt][0]);
                        fg[mt][nt][1] = fmaf(wg1[nt] * xsc0, (float)(dg[nt][1] - s80), fg[mt][nt][1]);
                        fu[mt][nt][0] = fmaf(wu0[nt] * xsc0, (float)(du[nt][0] - s80), fu[mt][nt][0]);
                        fu[mt][nt][1] = fmaf(wu1[nt] * xsc0, (float)(du[nt][1] - s80), fu[mt][nt][1]);
                    }
                    if constexpr (!HALF_M) {
                        if (m1 < M) {
                            fg[mt][nt][2] = fmaf(wg0[nt] * xsc1, (float)(dg[nt][2] - s81), fg[mt][nt][2]);
                            fg[mt][nt][3] = fmaf(wg1[nt] * xsc1, (float)(dg[nt][3] - s81), fg[mt][nt][3]);
                            fu[mt][nt][2] = fmaf(wu0[nt] * xsc1, (float)(du[nt][2] - s81), fu[mt][nt][2]);
                            fu[mt][nt][3] = fmaf(wu1[nt] * xsc1, (float)(du[nt][3] - s81), fu[mt][nt][3]);
                        }
                    }
                }
            }
        }
    }

    __shared__ float s_g[4][HALF_M ? 8 : 16][N_TILES * 8];
    __shared__ float s_u[4][HALF_M ? 8 : 16][N_TILES * 8];
    float rg0[N_TILES], rg1[N_TILES], ru0[N_TILES], ru1[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int c0 = row_base + nt * 8 + 2 * t;
        int c1 = c0 + 1;
        rg0[nt] = (c0 < N) ? __ldg(rg_i4 + c0) : 0.0f;
        rg1[nt] = (c1 < N) ? __ldg(rg_i4 + c1) : 0.0f;
        ru0[nt] = (c0 < N) ? __ldg(ru_i4 + c0) : 0.0f;
        ru1[nt] = (c1 < N) ? __ldg(ru_i4 + c1) : 0.0f;
    }
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            s_g[sk][g][nt * 8 + 2 * t + 0] = fg[mt][nt][0];
            s_g[sk][g][nt * 8 + 2 * t + 1] = fg[mt][nt][1];
            s_u[sk][g][nt * 8 + 2 * t + 0] = fu[mt][nt][0];
            s_u[sk][g][nt * 8 + 2 * t + 1] = fu[mt][nt][1];
            if constexpr (!HALF_M) {
                s_g[sk][g + 8][nt * 8 + 2 * t + 0] = fg[mt][nt][2];
                s_g[sk][g + 8][nt * 8 + 2 * t + 1] = fg[mt][nt][3];
                s_u[sk][g + 8][nt * 8 + 2 * t + 0] = fu[mt][nt][2];
                s_u[sk][g + 8][nt * 8 + 2 * t + 1] = fu[mt][nt][3];
            }
        }
        __syncthreads();
        if (sk == 0) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int c0 = row_base + nt * 8 + 2 * t;
                int c1 = c0 + 1;
                if (m0 < M) {
                    float gv0 = (s_g[0][g][nt * 8 + 2 * t + 0] + s_g[1][g][nt * 8 + 2 * t + 0]) + (s_g[2][g][nt * 8 + 2 * t + 0] + s_g[3][g][nt * 8 + 2 * t + 0]);
                    float uv0 = (s_u[0][g][nt * 8 + 2 * t + 0] + s_u[1][g][nt * 8 + 2 * t + 0]) + (s_u[2][g][nt * 8 + 2 * t + 0] + s_u[3][g][nt * 8 + 2 * t + 0]);
                    float gv1 = (s_g[0][g][nt * 8 + 2 * t + 1] + s_g[1][g][nt * 8 + 2 * t + 1]) + (s_g[2][g][nt * 8 + 2 * t + 1] + s_g[3][g][nt * 8 + 2 * t + 1]);
                    float uv1 = (s_u[0][g][nt * 8 + 2 * t + 1] + s_u[1][g][nt * 8 + 2 * t + 1]) + (s_u[2][g][nt * 8 + 2 * t + 1] + s_u[3][g][nt * 8 + 2 * t + 1]);
                    if (c1 < N) {
                        *reinterpret_cast<half2*>(y_out + (size_t)m0 * N + c0) =
                            __floats2half2_rn(ds_swiglu(gv0 * rg0[nt], uv0 * ru0[nt], swiglu_lim),
                                              ds_swiglu(gv1 * rg1[nt], uv1 * ru1[nt], swiglu_lim));
                    } else if (c0 < N) {
                        y_out[(size_t)m0 * N + c0] = __float2half(ds_swiglu(gv0 * rg0[nt], uv0 * ru0[nt], swiglu_lim));
                    }
                }
                if constexpr (!HALF_M) {
                    if (m1 < M) {
                        float gv2 = (s_g[0][g + 8][nt * 8 + 2 * t + 0] + s_g[1][g + 8][nt * 8 + 2 * t + 0]) + (s_g[2][g + 8][nt * 8 + 2 * t + 0] + s_g[3][g + 8][nt * 8 + 2 * t + 0]);
                        float uv2 = (s_u[0][g + 8][nt * 8 + 2 * t + 0] + s_u[1][g + 8][nt * 8 + 2 * t + 0]) + (s_u[2][g + 8][nt * 8 + 2 * t + 0] + s_u[3][g + 8][nt * 8 + 2 * t + 0]);
                        float gv3 = (s_g[0][g + 8][nt * 8 + 2 * t + 1] + s_g[1][g + 8][nt * 8 + 2 * t + 1]) + (s_g[2][g + 8][nt * 8 + 2 * t + 1] + s_g[3][g + 8][nt * 8 + 2 * t + 1]);
                        float uv3 = (s_u[0][g + 8][nt * 8 + 2 * t + 1] + s_u[1][g + 8][nt * 8 + 2 * t + 1]) + (s_u[2][g + 8][nt * 8 + 2 * t + 1] + s_u[3][g + 8][nt * 8 + 2 * t + 1]);
                        if (c1 < N) {
                            *reinterpret_cast<half2*>(y_out + (size_t)m1 * N + c0) =
                                __floats2half2_rn(ds_swiglu(gv2 * rg0[nt], uv2 * ru0[nt], swiglu_lim),
                                                  ds_swiglu(gv3 * rg1[nt], uv3 * ru1[nt], swiglu_lim));
                        } else if (c0 < N) {
                            y_out[(size_t)m1 * N + c0] = __float2half(ds_swiglu(gv2 * rg0[nt], uv2 * ru0[nt], swiglu_lim));
                        }
                    }
                }
            }
        }
        if (mt + 1 < M_TILES) __syncthreads();
    }
}

template <int M_TILES, bool HALF_M, int N_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? (HALF_M ? 8 : 6) : ((N_TILES >= 2) ? 3 : 4))
k_int4_g32_tc_dual_f16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ w1_i4,
    const uint8_t* __restrict__ s1_i4,
    const float* __restrict__ r1_i4,
    half* __restrict__ y1,
    int N1,
    const uint32_t* __restrict__ w2_i4,
    const uint8_t* __restrict__ s2_i4,
    const float* __restrict__ r2_i4,
    half* __restrict__ y2,
    int N2,
    int M,
    int K
) {
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    int gb_row = blockIdx.x * (N_TILES * 8);
    if (gb_row >= N1 + N2) return;
    bool is_first = (gb_row < N1);
    int loc_base = is_first ? gb_row : (gb_row - N1);
    int N = is_first ? N1 : N2;

    const uint4* w_tile4 = reinterpret_cast<const uint4*>(is_first ? w1_i4 : w2_i4);
    const uint8_t* s_i4 = is_first ? s1_i4 : s2_i4;
    const float* r_i4 = is_first ? r1_i4 : r2_i4;
    half* y = is_first ? y1 : y2;

    int sk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int K_blk = K >> 5;
    int K_tile = K_blk >> 2;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);

    int tile_n[N_TILES];
    bool r_ok[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int lb = loc_base + nt * 8;
        tile_n[nt] = lb >> 3;
        r_ok[nt] = (lb < N);
    }

    float facc[M_TILES][N_TILES][ACC_LEN];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            facc[mt][nt][0] = 0.0f; facc[mt][nt][1] = 0.0f;
            if constexpr (!HALF_M) { facc[mt][nt][2] = 0.0f; facc[mt][nt][3] = 0.0f; }
        }
    }

    constexpr bool DO_PF = (M_TILES <= 1);
    uint4 pf_w[N_TILES]{};
    uint2 pf_s[N_TILES]{};
    if constexpr (DO_PF) {
        if (sk < K_tile) {
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                size_t tidx0 = (size_t)tile_n[nt] * K_tile + sk;
                pf_w[nt] = r_ok[nt] ? ld_s_u4_256(w_tile4 + tidx0 * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                pf_s[nt] = r_ok[nt] ? __ldg(reinterpret_cast<const uint2*>(s_i4 + tidx0 * 32) + t) : make_uint2(0u, 0u);
            }
        }
    }

    for (int kt = sk; kt < K_tile; kt += 4) {
        int kb = kt << 2;
        uint32_t bw[N_TILES][4];
        float swz_sc0[N_TILES][4], swz_sc1[N_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            uint4 wv;
            uint2 sv;
            if constexpr (DO_PF) {
                int kt_n = kt + 4;
                uint4 nw{}; uint2 ns{};
                if (kt_n < K_tile) {
                    size_t tidxn = (size_t)tile_n[nt] * K_tile + kt_n;
                    nw = r_ok[nt] ? ld_s_u4_256(w_tile4 + tidxn * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    ns = r_ok[nt] ? __ldg(reinterpret_cast<const uint2*>(s_i4 + tidxn * 32) + t) : make_uint2(0u, 0u);
                }
                wv = pf_w[nt]; sv = pf_s[nt];
                pf_w[nt] = nw; pf_s[nt] = ns;
            } else {
                size_t tidx = (size_t)tile_n[nt] * K_tile + kt;
                wv = r_ok[nt] ? ld_s_u4_256(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                sv = r_ok[nt] ? __ldg(reinterpret_cast<const uint2*>(s_i4 + tidx * 32) + t) : make_uint2(0u, 0u);
            }
            bw[nt][0] = wv.x; bw[nt][1] = wv.y; bw[nt][2] = wv.z; bw[nt][3] = wv.w;
            swz_sc0[nt][0] = (float)(sv.x & 0xffu); swz_sc1[nt][0] = (float)((sv.x >> 8) & 0xffu);
            swz_sc0[nt][1] = (float)((sv.x >> 16) & 0xffu); swz_sc1[nt][1] = (float)(sv.x >> 24);
            swz_sc0[nt][2] = (float)(sv.y & 0xffu); swz_sc1[nt][2] = (float)((sv.y >> 8) & 0xffu);
            swz_sc0[nt][3] = (float)((sv.y >> 16) & 0xffu); swz_sc1[nt][3] = (float)(sv.y >> 24);
        }

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int kbs = kb + s;
            uint32_t b0[N_TILES], b1[N_TILES];
            float wsc0[N_TILES], wsc1[N_TILES];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                b0[nt] = bw[nt][s] & 0x0f0f0f0fu;
                b1[nt] = (bw[nt][s] >> 4) & 0x0f0f0f0fu;
                wsc0[nt] = swz_sc0[nt][s];
                wsc1[nt] = swz_sc1[nt][s];
            }
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 16 + g;
                int m1 = mt * 16 + g + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float xsc0 = 0.0f, xsc1 = 0.0f;
                int32_t s80 = 0, s81 = 0;
                if (m0 < M) {
                    size_t mb0 = (size_t)m0 * K_blk + kbs;
                    a0 = __ldg(x_u32 + mb0 * 8 + t);
                    a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                    xsc0 = __ldg(x_sc + mb0);
                    s80 = __ldg(x_sum8 + mb0);
                }
                if constexpr (!HALF_M) {
                    if (m1 < M) {
                        size_t mb1 = (size_t)m1 * K_blk + kbs;
                        a1 = __ldg(x_u32 + mb1 * 8 + t);
                        a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                        xsc1 = __ldg(x_sc + mb1);
                        s81 = __ldg(x_sum8 + mb1);
                    }
                }
                int32_t dm[N_TILES][4];
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    dm[nt][0] = 0; dm[nt][1] = 0; dm[nt][2] = 0; dm[nt][3] = 0;
                    mma_m16n8k32_s8_s8(dm[nt][0], dm[nt][1], dm[nt][2], dm[nt][3], a0, a1, a2, a3, b0[nt], b1[nt]);
                }
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    if (m0 < M) {
                        facc[mt][nt][0] = fmaf(wsc0[nt] * xsc0, (float)(dm[nt][0] - s80), facc[mt][nt][0]);
                        facc[mt][nt][1] = fmaf(wsc1[nt] * xsc0, (float)(dm[nt][1] - s80), facc[mt][nt][1]);
                    }
                    if constexpr (!HALF_M) {
                        if (m1 < M) {
                            facc[mt][nt][2] = fmaf(wsc0[nt] * xsc1, (float)(dm[nt][2] - s81), facc[mt][nt][2]);
                            facc[mt][nt][3] = fmaf(wsc1[nt] * xsc1, (float)(dm[nt][3] - s81), facc[mt][nt][3]);
                        }
                    }
                }
            }
        }
    }

    __shared__ float s_acc[4][HALF_M ? 8 : 16][N_TILES * 8];
    float rs0[N_TILES], rs1[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int c0 = loc_base + nt * 8 + 2 * t;
        int c1 = c0 + 1;
        rs0[nt] = (c0 < N) ? __ldg(r_i4 + c0) : 0.0f;
        rs1[nt] = (c1 < N) ? __ldg(r_i4 + c1) : 0.0f;
    }
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            s_acc[sk][g][nt * 8 + 2 * t + 0] = facc[mt][nt][0];
            s_acc[sk][g][nt * 8 + 2 * t + 1] = facc[mt][nt][1];
            if constexpr (!HALF_M) {
                s_acc[sk][g + 8][nt * 8 + 2 * t + 0] = facc[mt][nt][2];
                s_acc[sk][g + 8][nt * 8 + 2 * t + 1] = facc[mt][nt][3];
            }
        }
        __syncthreads();
        if (sk == 0) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int c0 = loc_base + nt * 8 + 2 * t;
                int c1 = c0 + 1;
                if (m0 < M) {
                    float v0 = ((s_acc[0][g][nt * 8 + 2 * t + 0] + s_acc[1][g][nt * 8 + 2 * t + 0]) + (s_acc[2][g][nt * 8 + 2 * t + 0] + s_acc[3][g][nt * 8 + 2 * t + 0])) * rs0[nt];
                    float v1 = ((s_acc[0][g][nt * 8 + 2 * t + 1] + s_acc[1][g][nt * 8 + 2 * t + 1]) + (s_acc[2][g][nt * 8 + 2 * t + 1] + s_acc[3][g][nt * 8 + 2 * t + 1])) * rs1[nt];
                    if (c1 < N) *reinterpret_cast<half2*>(y + (size_t)m0 * N + c0) = __floats2half2_rn(v0, v1);
                    else if (c0 < N) y[(size_t)m0 * N + c0] = __float2half(v0);
                }
                if constexpr (!HALF_M) {
                    if (m1 < M) {
                        float v2 = ((s_acc[0][g + 8][nt * 8 + 2 * t + 0] + s_acc[1][g + 8][nt * 8 + 2 * t + 0]) + (s_acc[2][g + 8][nt * 8 + 2 * t + 0] + s_acc[3][g + 8][nt * 8 + 2 * t + 0])) * rs0[nt];
                        float v3 = ((s_acc[0][g + 8][nt * 8 + 2 * t + 1] + s_acc[1][g + 8][nt * 8 + 2 * t + 1]) + (s_acc[2][g + 8][nt * 8 + 2 * t + 1] + s_acc[3][g + 8][nt * 8 + 2 * t + 1])) * rs1[nt];
                        if (c1 < N) *reinterpret_cast<half2*>(y + (size_t)m1 * N + c0) = __floats2half2_rn(v2, v3);
                        else if (c0 < N) y[(size_t)m1 * N + c0] = __float2half(v2);
                    }
                }
            }
        }
        if (mt + 1 < M_TILES) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_build_router_i8_swz_f16(
    const half* __restrict__ w_f16,
    int8_t* __restrict__ w_i8,
    float* __restrict__ s_i8,
    int E,
    int K
) {
    int e = blockIdx.x;
    if (e >= E) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const half* wr = w_f16 + (size_t)e * K;

    float am = 0.0f;
    for (int i = tid * 8; i < K; i += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(wr + i);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
    am = warp_max(am);
    __shared__ float s_wm[8];
    if (lane == 0) s_wm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_max((lane < 8) ? s_wm[lane] : 0.0f);
        if (lane == 0) {
            s_wm[0] = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
            s_i8[e] = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    float inv_sc = s_wm[0];
    int et = e >> 3;
    int g = e & 7;
    int K_t64 = K >> 6;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(w_i8);
    for (int i = tid * 8; i < K; i += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(wr + i);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        int8_t q[8];
        q[0] = (int8_t)max(-127, min(127, __float2int_rn(f0.x * inv_sc)));
        q[1] = (int8_t)max(-127, min(127, __float2int_rn(f0.y * inv_sc)));
        q[2] = (int8_t)max(-127, min(127, __float2int_rn(f1.x * inv_sc)));
        q[3] = (int8_t)max(-127, min(127, __float2int_rn(f1.y * inv_sc)));
        q[4] = (int8_t)max(-127, min(127, __float2int_rn(f2.x * inv_sc)));
        q[5] = (int8_t)max(-127, min(127, __float2int_rn(f2.y * inv_sc)));
        q[6] = (int8_t)max(-127, min(127, __float2int_rn(f3.x * inv_sc)));
        q[7] = (int8_t)max(-127, min(127, __float2int_rn(f3.y * inv_sc)));
        uint2 q2 = *reinterpret_cast<const uint2*>(q);
        int wi0 = i >> 2;
        int kt = wi0 >> 4;
        int w16 = wi0 & 15;
        int t_dst = w16 & 3;
        int comp = w16 >> 2;
        size_t tbase = ((size_t)et * K_t64 + kt) * 32;
        dst_u32[(tbase + g * 4 + t_dst + 0) * 4 + comp] = q2.x;
        dst_u32[(tbase + g * 4 + t_dst + 1) * 4 + comp] = q2.y;
    }
}

__global__ void __launch_bounds__(256, 4) k_quant_f16_row_i8(
    const half* __restrict__ x,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_s,
    int M,
    int K
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const half* xr = x + (size_t)m * K;

    float am = 0.0f;
    for (int i = tid * 8; i < K; i += 256 * 8) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(xr + i));
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
    am = warp_max(am);
    __shared__ float s_wm[8];
    if (lane == 0) s_wm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_max((lane < 8) ? s_wm[lane] : 0.0f);
        if (lane == 0) {
            s_wm[0] = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
            x_s[m] = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    float inv_sc = s_wm[0];
    int8_t* dst = x_i8 + (size_t)m * K;
    for (int i = tid * 8; i < K; i += 256 * 8) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(xr + i));
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        int8_t q[8];
        q[0] = (int8_t)max(-127, min(127, __float2int_rn(f0.x * inv_sc)));
        q[1] = (int8_t)max(-127, min(127, __float2int_rn(f0.y * inv_sc)));
        q[2] = (int8_t)max(-127, min(127, __float2int_rn(f1.x * inv_sc)));
        q[3] = (int8_t)max(-127, min(127, __float2int_rn(f1.y * inv_sc)));
        q[4] = (int8_t)max(-127, min(127, __float2int_rn(f2.x * inv_sc)));
        q[5] = (int8_t)max(-127, min(127, __float2int_rn(f2.y * inv_sc)));
        q[6] = (int8_t)max(-127, min(127, __float2int_rn(f3.x * inv_sc)));
        q[7] = (int8_t)max(-127, min(127, __float2int_rn(f3.y * inv_sc)));
        *reinterpret_cast<uint2*>(dst + i) = *reinterpret_cast<const uint2*>(q);
    }
}

template <int M_TILES, bool HALF_M = false>
__global__ void __launch_bounds__(512, (M_TILES == 1) ? 2 : 1) k_moe_router_tc_i8_scores(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_s,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_s,
    const float* __restrict__ gate_bias,
    float* __restrict__ raw_scores,
    float* __restrict__ sel_scores,
    int M,
    int E,
    int K
) {
    constexpr int N_WARPS = 16;
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int et = blockIdx.x;
    int e_base = et * 8;
    if (e_base >= E) return;

    const uint4* w_tile4 = reinterpret_cast<const uint4*>(w_i8);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    int K_t64 = K >> 6;
    int K_u32 = K >> 2;

    int32_t d[M_TILES][ACC_LEN];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0; d[mt][1] = 0;
        if constexpr (!HALF_M) {
            d[mt][2] = 0; d[mt][3] = 0;
        }
    }

    uint4 bw_cur = (warp < K_t64) ? ld_s_u4_256(w_tile4 + ((size_t)et * K_t64 + warp) * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
    for (int kt = warp; kt < K_t64; kt += N_WARPS) {
        int kt_nxt = kt + N_WARPS;
        uint4 bw_nxt = (kt_nxt < K_t64) ? ld_s_u4_256(w_tile4 + ((size_t)et * K_t64 + kt_nxt) * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
        uint4 bw = bw_cur;
        bw_cur = bw_nxt;
        int off0 = kt * 16;
        int off1 = off0 + 8;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            bool m0_ok = (m0 < M);
            bool m1_ok = (!HALF_M) && (m1 < M);
            const uint32_t* x0_u32 = x_u32 + (size_t)(m0_ok ? m0 : 0) * K_u32;
            const uint32_t* x1_u32 = x_u32 + (size_t)(m1_ok ? m1 : 0) * K_u32;
            uint32_t a0 = m0_ok ? __ldg(x0_u32 + off0 + t) : 0u;
            uint32_t a2 = m0_ok ? __ldg(x0_u32 + off0 + 4 + t) : 0u;
            uint32_t a1 = m1_ok ? __ldg(x1_u32 + off0 + t) : 0u;
            uint32_t a3 = m1_ok ? __ldg(x1_u32 + off0 + 4 + t) : 0u;
            int32_t t2 = 0, t3 = 0;
            if constexpr (HALF_M) {
                mma_m16n8k32_s8_s8(d[mt][0], d[mt][1], t2, t3, a0, a1, a2, a3, bw.x, bw.y);
            } else {
                mma_m16n8k32_s8_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, bw.x, bw.y);
            }

            a0 = m0_ok ? __ldg(x0_u32 + off1 + t) : 0u;
            a2 = m0_ok ? __ldg(x0_u32 + off1 + 4 + t) : 0u;
            a1 = m1_ok ? __ldg(x1_u32 + off1 + t) : 0u;
            a3 = m1_ok ? __ldg(x1_u32 + off1 + 4 + t) : 0u;
            if constexpr (HALF_M) {
                mma_m16n8k32_s8_s8(d[mt][0], d[mt][1], t2, t3, a0, a1, a2, a3, bw.z, bw.w);
            } else {
                mma_m16n8k32_s8_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, bw.z, bw.w);
            }
        }
    }

    __shared__ int32_t s_red[N_WARPS][HALF_M ? 8 : (16 * M_TILES)][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        s_red[warp][m0][2 * t + 0] = d[mt][0];
        s_red[warp][m0][2 * t + 1] = d[mt][1];
        if constexpr (!HALF_M) {
            s_red[warp][m1][2 * t + 0] = d[mt][2];
            s_red[warp][m1][2 * t + 1] = d[mt][3];
        }
    }
    __syncthreads();

    if (warp == 0) {
        int c0 = e_base + 2 * t;
        int c1 = c0 + 1;
        float ws0 = (c0 < E) ? __ldg(w_s + c0) : 0.0f;
        float ws1 = (c1 < E) ? __ldg(w_s + c1) : 0.0f;
        float b0 = (gate_bias && c0 < E) ? __ldg(gate_bias + c0) : 0.0f;
        float b1 = (gate_bias && c1 < E) ? __ldg(gate_bias + c1) : 0.0f;
        auto write_sc = [&](int m, int c, int32_t s_acc, float ws, float xs, float bias) {
            float v = (float)s_acc * (ws * xs);
            float sp = (v > 20.0f) ? v : log1pf(expf(v));
            float sc = sqrtf(fmaxf(sp, 0.0f));
            size_t oi = (size_t)m * E + c;
            raw_scores[oi] = sc;
            sel_scores[oi] = sc + bias;
        };
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            if (m0 < M) {
                float xs0 = __ldg(x_s + m0);
                int32_t s0 = 0, s1 = 0;
#pragma unroll
                for (int w = 0; w < N_WARPS; ++w) {
                    s0 += s_red[w][m0][2 * t + 0];
                    s1 += s_red[w][m0][2 * t + 1];
                }
                if (c0 < E) write_sc(m0, c0, s0, ws0, xs0, b0);
                if (c1 < E) write_sc(m0, c1, s1, ws1, xs0, b1);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    float xs1 = __ldg(x_s + m1);
                    int32_t s2 = 0, s3 = 0;
#pragma unroll
                    for (int w = 0; w < N_WARPS; ++w) {
                        s2 += s_red[w][m1][2 * t + 0];
                        s3 += s_red[w][m1][2 * t + 1];
                    }
                    if (c0 < E) write_sc(m1, c0, s2, ws0, xs1, b0);
                    if (c1 < E) write_sc(m1, c1, s3, ws1, xs1, b1);
                }
            }
        }
    }
}

template <int M_TILES, bool HALF_M, int MAX_PER_LANE>
__global__ void __launch_bounds__(256, 3) k_moe_router_tc_i8_fused_topk(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_s,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_s,
    const float* __restrict__ gate_bias,
    float* __restrict__ raw_scores,
    float* __restrict__ sel_scores,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t* __restrict__ d_done,
    int M,
    int E,
    int K,
    int top_k,
    float scaling_factor
) {
    constexpr int N_WARPS = 8;
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int et = blockIdx.x;
    int e_base = et * 8;

    const uint4* w_tile4 = reinterpret_cast<const uint4*>(w_i8);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    int K_t64 = K >> 6;
    int K_u32 = K >> 2;

    int32_t d[M_TILES][ACC_LEN];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0; d[mt][1] = 0;
        if constexpr (!HALF_M) {
            d[mt][2] = 0; d[mt][3] = 0;
        }
    }

    uint4 bw_cur = (e_base < E && warp < K_t64) ? ld_s_u4_256(w_tile4 + ((size_t)et * K_t64 + warp) * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
    for (int kt = warp; kt < K_t64; kt += N_WARPS) {
        int kt_nxt = kt + N_WARPS;
        uint4 bw_nxt = (e_base < E && kt_nxt < K_t64) ? ld_s_u4_256(w_tile4 + ((size_t)et * K_t64 + kt_nxt) * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
        uint4 bw = bw_cur;
        bw_cur = bw_nxt;
        int off0 = kt * 16;
        int off1 = off0 + 8;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            bool m0_ok = (m0 < M);
            bool m1_ok = (!HALF_M) && (m1 < M);
            const uint32_t* x0_u32 = x_u32 + (size_t)(m0_ok ? m0 : 0) * K_u32;
            const uint32_t* x1_u32 = x_u32 + (size_t)(m1_ok ? m1 : 0) * K_u32;
            uint32_t a0 = m0_ok ? __ldg(x0_u32 + off0 + t) : 0u;
            uint32_t a2 = m0_ok ? __ldg(x0_u32 + off0 + 4 + t) : 0u;
            uint32_t a1 = m1_ok ? __ldg(x1_u32 + off0 + t) : 0u;
            uint32_t a3 = m1_ok ? __ldg(x1_u32 + off0 + 4 + t) : 0u;
            int32_t t2 = 0, t3 = 0;
            if constexpr (HALF_M) {
                mma_m16n8k32_s8_s8(d[mt][0], d[mt][1], t2, t3, a0, a1, a2, a3, bw.x, bw.y);
            } else {
                mma_m16n8k32_s8_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, bw.x, bw.y);
            }
            a0 = m0_ok ? __ldg(x0_u32 + off1 + t) : 0u;
            a2 = m0_ok ? __ldg(x0_u32 + off1 + 4 + t) : 0u;
            a1 = m1_ok ? __ldg(x1_u32 + off1 + t) : 0u;
            a3 = m1_ok ? __ldg(x1_u32 + off1 + 4 + t) : 0u;
            if constexpr (HALF_M) {
                mma_m16n8k32_s8_s8(d[mt][0], d[mt][1], t2, t3, a0, a1, a2, a3, bw.z, bw.w);
            } else {
                mma_m16n8k32_s8_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, bw.z, bw.w);
            }
        }
    }

    __shared__ int32_t s_red[N_WARPS][HALF_M ? 8 : (16 * M_TILES)][8];
    __shared__ int s_ch[8][8];
    __shared__ float s_wt[8][8];
    __shared__ int s_last;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        s_red[warp][m0][2 * t + 0] = d[mt][0];
        s_red[warp][m0][2 * t + 1] = d[mt][1];
        if constexpr (!HALF_M) {
            s_red[warp][m1][2 * t + 0] = d[mt][2];
            s_red[warp][m1][2 * t + 1] = d[mt][3];
        }
    }
    __syncthreads();

    if (warp == 0 && e_base < E) {
        int c0 = e_base + 2 * t;
        int c1 = c0 + 1;
        float ws0 = (c0 < E) ? __ldg(w_s + c0) : 0.0f;
        float ws1 = (c1 < E) ? __ldg(w_s + c1) : 0.0f;
        float b0 = (gate_bias && c0 < E) ? __ldg(gate_bias + c0) : 0.0f;
        float b1 = (gate_bias && c1 < E) ? __ldg(gate_bias + c1) : 0.0f;
        auto write_sc = [&](int m, int c, int32_t s_acc, float ws, float xs, float bias) {
            float v = (float)s_acc * (ws * xs);
            float sp = (v > 20.0f) ? v : log1pf(expf(v));
            float sc = sqrtf(fmaxf(sp, 0.0f));
            size_t oi = (size_t)m * E + c;
            raw_scores[oi] = sc;
            sel_scores[oi] = sc + bias;
        };
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            if (m0 < M) {
                float xs0 = __ldg(x_s + m0);
                int32_t s0 = 0, s1 = 0;
#pragma unroll
                for (int w = 0; w < N_WARPS; ++w) {
                    s0 += s_red[w][m0][2 * t + 0];
                    s1 += s_red[w][m0][2 * t + 1];
                }
                if (c0 < E) write_sc(m0, c0, s0, ws0, xs0, b0);
                if (c1 < E) write_sc(m0, c1, s1, ws1, xs0, b1);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    float xs1 = __ldg(x_s + m1);
                    int32_t s2 = 0, s3 = 0;
#pragma unroll
                    for (int w = 0; w < N_WARPS; ++w) {
                        s2 += s_red[w][m1][2 * t + 0];
                        s3 += s_red[w][m1][2 * t + 1];
                    }
                    if (c0 < E) write_sc(m1, c0, s2, ws0, xs1, b0);
                    if (c1 < E) write_sc(m1, c1, s3, ws1, xs1, b1);
                }
            }
        }
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t done = atom_inc_acq_rel_gpu(d_done) + 1u;
        s_last = (done == (uint32_t)gridDim.x) ? 1 : 0;
        if (s_last) *d_done = 0u;
    }
    __syncthreads();
    if (!s_last) return;

    for (int mr = warp; mr < M; mr += N_WARPS) {
        const float* rs = raw_scores + (size_t)mr * E;
        const float* ss = sel_scores + (size_t)mr * E;
        float v[MAX_PER_LANE];
#pragma unroll
        for (int j = 0; j < MAX_PER_LANE; ++j) {
            int e = j * 32 + lane;
            v[j] = (e < E) ? ld_cg_f32(ss + e) : -1e30f;
        }
        for (int k = 0; k < top_k; ++k) {
            float bv = -1e30f;
            int bi = 0;
#pragma unroll
            for (int j = 0; j < MAX_PER_LANE; ++j) {
                int e = j * 32 + lane;
                if (v[j] > bv) {
                    bv = v[j];
                    bi = e;
                }
            }
#pragma unroll
            for (int st = 16; st > 0; st >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, st);
                int oi = __shfl_xor_sync(0xffffffffu, bi, st);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            int win_e = __shfl_sync(0xffffffffu, bi, 0);
#pragma unroll
            for (int j = 0; j < MAX_PER_LANE; ++j) {
                if (j * 32 + lane == win_e) v[j] = -1e30f;
            }
            if (lane == 0) {
                s_ch[warp][k] = win_e;
                s_wt[warp][k] = ld_cg_f32(rs + win_e);
            }
        }
        if (lane == 0) {
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) wsum += s_wt[warp][k];
            float inv = scaling_factor / fmaxf(wsum, 1e-20f);
            int* ids_out = topk_ids + (size_t)mr * top_k;
            float* w_out = topk_weights + (size_t)mr * top_k;
            for (int k = 0; k < top_k; ++k) {
                ids_out[k] = s_ch[warp][k];
                w_out[k] = s_wt[warp][k] * inv;
            }
        }
    }
}

template <int M_TILES, int SPLIT_K, int N_WARPS, int N_TILES, bool USE_SMEM_X, bool FUSE_I8_OUT, bool HALF_M>
__global__ void __launch_bounds__(N_WARPS * 32, (M_TILES == 1) ? ((N_WARPS == 2) ? 16 : 8) : ((N_WARPS == 2) ? 8 : 4))
k_int4_g32_tc_group_f16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    PtrArr8 ptrs,
    half* __restrict__ y,
    int M,
    int G,
    int N,
    int K,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int32_t* __restrict__ out_sum8
) {
    int grp = blockIdx.y;
    if (grp >= G) return;
    constexpr int N_SUB = (SPLIT_K == 2) ? 2 : 1;
    constexpr int ROWS_P1 = N_WARPS * N_TILES * 8;
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int sub_n = (SPLIT_K == 2) ? (warp >> 1) : 0;
    int sk = (SPLIT_K == 2) ? (warp & 1) : ((SPLIT_K == 4) ? warp : 0);
    int row_base = (SPLIT_K == 1) ? (blockIdx.x * ROWS_P1 + warp * (N_TILES * 8))
                 : ((SPLIT_K == 2) ? (blockIdx.x * (16 * N_TILES) + sub_n * (8 * N_TILES))
                                   : (blockIdx.x * (8 * N_TILES)));
    if (row_base >= N) return;

    int K_blk = K >> 5;
    int K_tile = K_blk >> 2;
    int tot_k_blk = G * K_blk;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint4* w_tile4 = reinterpret_cast<const uint4*>(ptrs.w[grp]);
    const uint8_t* s_i4 = reinterpret_cast<const uint8_t*>(ptrs.s[grp]);
    const float* r_i4 = reinterpret_cast<const float*>(ptrs.r[grp]);

    int tile_n[N_TILES];
    bool row_valid[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tile_n[nt] = (row_base >> 3) + nt;
        row_valid[nt] = (tile_n[nt] * 8 < N);
    }

    float facc[N_TILES][M_TILES][ACC_LEN];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            facc[nt][mt][0] = 0.0f; facc[nt][mt][1] = 0.0f;
            if constexpr (!HALF_M) { facc[nt][mt][2] = 0.0f; facc[nt][mt][3] = 0.0f; }
        }
    }

    int kb_init = sk * 4;
    int kb_step = SPLIT_K * 4;
    constexpr bool DO_PREFETCH = !USE_SMEM_X && (M_TILES == 1 || (M_TILES == 2 && SPLIT_K == 1));

    __shared__ union {
        struct {
            uint32_t x[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 32 : 1];
            float xsc[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 4 : 1];
            int32_t xs8[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 4 : 1];
        } in;
        float out[(SPLIT_K == 1 && FUSE_I8_OUT && N_WARPS == 4) ? N_TILES : 1][HALF_M ? 8 : 16][32];
    } s_u;

    uint4 pf_w[DO_PREFETCH ? N_TILES : 1];
    uint2 pf_s[DO_PREFETCH ? N_TILES : 1];
    if constexpr (DO_PREFETCH) {
        if (kb_init < K_blk) {
            int kt0 = kb_init >> 2;
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                size_t tidx = (size_t)tile_n[nt] * K_tile + kt0;
                pf_w[nt] = row_valid[nt] ? ld_s_u4_256(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                pf_s[nt] = row_valid[nt] ? __ldg(reinterpret_cast<const uint2*>(s_i4 + tidx * 32) + t) : make_uint2(0u, 0u);
            }
        }
    }

    for (int kb = kb_init; kb < K_blk; kb += kb_step) {
        int kt = kb >> 2;
        uint4 wv_pre[USE_SMEM_X ? N_TILES : 1];
        uint2 sv_pre[USE_SMEM_X ? N_TILES : 1];
        if constexpr (USE_SMEM_X) {
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                size_t tidx = (size_t)tile_n[nt] * K_tile + kt;
                wv_pre[nt] = row_valid[nt] ? ld_s_u4_256(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                sv_pre[nt] = row_valid[nt] ? __ldg(reinterpret_cast<const uint2*>(s_i4 + tidx * 32) + t) : make_uint2(0u, 0u);
            }
            int tid = threadIdx.x;
            constexpr int n_th = N_WARPS * 32;
            int tot_u2 = M * 16;
            size_t g_base = (size_t)grp * K_blk + kb;
            for (int idx = tid; idx < tot_u2; idx += n_th) {
                int mr = idx >> 4;
                int c2 = idx & 15;
                int s_b = c2 >> 2;
                int u_in = (c2 & 3) << 1;
                size_t mb = (size_t)mr * tot_k_blk + g_base + s_b;
                uint2 v2 = __ldg(reinterpret_cast<const uint2*>(x_u32 + mb * 8 + u_in));
                *reinterpret_cast<uint2*>(&s_u.in.x[mr][c2 << 1]) = v2;
            }
            int tot_sc = M * 4;
            for (int idx = tid; idx < tot_sc; idx += n_th) {
                int mr = idx >> 2;
                int s_b = idx & 3;
                size_t mb = (size_t)mr * tot_k_blk + g_base + s_b;
                s_u.in.xsc[mr][s_b] = __ldg(x_sc + mb);
                s_u.in.xs8[mr][s_b] = __ldg(x_sum8 + mb);
            }
            __syncthreads();
        }

        uint32_t bw[N_TILES][4];
        float swz_sc0[N_TILES][4], swz_sc1[N_TILES][4];
        uint4 nxt_w[DO_PREFETCH ? N_TILES : 1];
        uint2 nxt_s[DO_PREFETCH ? N_TILES : 1];
        if constexpr (DO_PREFETCH) {
            int kb_nxt = kb + kb_step;
            if (kb_nxt < K_blk) {
                int ktn = kb_nxt >> 2;
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    size_t tidx = (size_t)tile_n[nt] * K_tile + ktn;
                    nxt_w[nt] = row_valid[nt] ? ld_s_u4_256(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    nxt_s[nt] = row_valid[nt] ? __ldg(reinterpret_cast<const uint2*>(s_i4 + tidx * 32) + t) : make_uint2(0u, 0u);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            uint4 wv; uint2 sv;
            if constexpr (DO_PREFETCH) {
                wv = pf_w[nt]; sv = pf_s[nt];
                pf_w[nt] = nxt_w[nt]; pf_s[nt] = nxt_s[nt];
            } else if constexpr (USE_SMEM_X) {
                wv = wv_pre[nt]; sv = sv_pre[nt];
            } else {
                size_t tidx = (size_t)tile_n[nt] * K_tile + kt;
                wv = row_valid[nt] ? ld_s_u4_256(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                sv = row_valid[nt] ? __ldg(reinterpret_cast<const uint2*>(s_i4 + tidx * 32) + t) : make_uint2(0u, 0u);
            }
            bw[nt][0] = wv.x; bw[nt][1] = wv.y; bw[nt][2] = wv.z; bw[nt][3] = wv.w;
            swz_sc0[nt][0] = (float)(sv.x & 0xffu); swz_sc1[nt][0] = (float)((sv.x >> 8) & 0xffu);
            swz_sc0[nt][1] = (float)((sv.x >> 16) & 0xffu); swz_sc1[nt][1] = (float)(sv.x >> 24);
            swz_sc0[nt][2] = (float)(sv.y & 0xffu); swz_sc1[nt][2] = (float)((sv.y >> 8) & 0xffu);
            swz_sc0[nt][3] = (float)((sv.y >> 16) & 0xffu); swz_sc1[nt][3] = (float)(sv.y >> 24);
        }

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int kbs = kb + s;
            uint32_t b0[N_TILES], b1[N_TILES];
            float wsc0[N_TILES], wsc1[N_TILES];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                b0[nt] = bw[nt][s] & 0x0f0f0f0fu;
                b1[nt] = (bw[nt][s] >> 4) & 0x0f0f0f0fu;
                wsc0[nt] = swz_sc0[nt][s];
                wsc1[nt] = swz_sc1[nt][s];
            }
            size_t g_kbs = (size_t)grp * K_blk + kbs;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 16 + g;
                int m1 = mt * 16 + g + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float xsc0 = 0.0f, xsc1 = 0.0f;
                int32_t s80 = 0, s81 = 0;
                if constexpr (USE_SMEM_X) {
                    if (m0 < M) {
                        a0 = s_u.in.x[m0][s * 8 + t]; a2 = s_u.in.x[m0][s * 8 + 4 + t];
                        xsc0 = s_u.in.xsc[m0][s]; s80 = s_u.in.xs8[m0][s];
                    }
                    if constexpr (!HALF_M) {
                        if (m1 < M) {
                            a1 = s_u.in.x[m1][s * 8 + t]; a3 = s_u.in.x[m1][s * 8 + 4 + t];
                            xsc1 = s_u.in.xsc[m1][s]; s81 = s_u.in.xs8[m1][s];
                        }
                    }
                } else {
                    if (m0 < M) {
                        size_t mb0 = (size_t)m0 * tot_k_blk + g_kbs;
                        a0 = __ldg(x_u32 + mb0 * 8 + t); a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                        xsc0 = __ldg(x_sc + mb0); s80 = __ldg(x_sum8 + mb0);
                    }
                    if constexpr (!HALF_M) {
                        if (m1 < M) {
                            size_t mb1 = (size_t)m1 * tot_k_blk + g_kbs;
                            a1 = __ldg(x_u32 + mb1 * 8 + t); a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                            xsc1 = __ldg(x_sc + mb1); s81 = __ldg(x_sum8 + mb1);
                        }
                    }
                }
                int32_t dm0[N_TILES], dm1[N_TILES], dm2[N_TILES], dm3[N_TILES];
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    dm0[nt] = 0; dm1[nt] = 0; dm2[nt] = 0; dm3[nt] = 0;
                    mma_m16n8k32_s8_s8(dm0[nt], dm1[nt], dm2[nt], dm3[nt], a0, a1, a2, a3, b0[nt], b1[nt]);
                }
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    if (m0 < M) {
                        facc[nt][mt][0] = fmaf(wsc0[nt] * xsc0, (float)(dm0[nt] - s80), facc[nt][mt][0]);
                        facc[nt][mt][1] = fmaf(wsc1[nt] * xsc0, (float)(dm1[nt] - s80), facc[nt][mt][1]);
                    }
                    if constexpr (!HALF_M) {
                        if (m1 < M) {
                            facc[nt][mt][2] = fmaf(wsc0[nt] * xsc1, (float)(dm2[nt] - s81), facc[nt][mt][2]);
                            facc[nt][mt][3] = fmaf(wsc1[nt] * xsc1, (float)(dm3[nt] - s81), facc[nt][mt][3]);
                        }
                    }
                }
            }
        }
        if constexpr (USE_SMEM_X) __syncthreads();
    }

    if constexpr (SPLIT_K == 1 && FUSE_I8_OUT && N_WARPS == 4 && (N_TILES == 1 || N_TILES == 2)) {
        int n_blk = N >> 5;
        int out_K_blk = G * n_blk;
        float rs0_v[N_TILES], rs1_v[N_TILES];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int c0 = row_base + nt * 8 + 2 * t;
            rs0_v[nt] = __ldg(r_i4 + c0);
            rs1_v[nt] = __ldg(r_i4 + c0 + 1);
        }
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m_base = mt * 16;
            if (m_base >= M) break;
            int m0 = m_base + g;
            int m1 = m_base + g + 8;
            if constexpr (N_TILES == 1) {
                int lc0 = warp * 8 + 2 * t;
                if (m0 < M) {
                    s_u.out[0][g][lc0 + 0] = __half2float(__float2half(facc[0][mt][0] * rs0_v[0]));
                    s_u.out[0][g][lc0 + 1] = __half2float(__float2half(facc[0][mt][1] * rs1_v[0]));
                }
                if constexpr (!HALF_M) {
                    if (m1 < M) {
                        s_u.out[0][g + 8][lc0 + 0] = __half2float(__float2half(facc[0][mt][2] * rs0_v[0]));
                        s_u.out[0][g + 8][lc0 + 1] = __half2float(__float2half(facc[0][mt][3] * rs1_v[0]));
                    }
                }
            } else {
                int blk = warp >> 1;
                int lc_base = (warp & 1) * 16 + 2 * t;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    if (m0 < M) {
                        s_u.out[blk][g][lc_base + nt * 8 + 0] = __half2float(__float2half(facc[nt][mt][0] * rs0_v[nt]));
                        s_u.out[blk][g][lc_base + nt * 8 + 1] = __half2float(__float2half(facc[nt][mt][1] * rs1_v[nt]));
                    }
                    if constexpr (!HALF_M) {
                        if (m1 < M) {
                            s_u.out[blk][g + 8][lc_base + nt * 8 + 0] = __half2float(__float2half(facc[nt][mt][2] * rs0_v[nt]));
                            s_u.out[blk][g + 8][lc_base + nt * 8 + 1] = __half2float(__float2half(facc[nt][mt][3] * rs1_v[nt]));
                        }
                    }
                }
            }
            __syncthreads();
            int rows_in = min(HALF_M ? 8 : 16, M - m_base);
            if constexpr (N_TILES == 1) {
                int out_kb = grp * n_blk + blockIdx.x;
                for (int r = warp; r < rows_in; r += 4) {
                    float v = s_u.out[0][r][lane];
                    float am = warp_max(fabsf(v));
                    float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    int q = (sc > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv_sc))) : 0;
                    int sq = q;
#pragma unroll
                    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
                    uint32_t qb = (uint32_t)(uint8_t)(int8_t)q;
                    int bshift = ((lane & 7) >> 1) * 8;
                    uint32_t pe = ((lane & 1) == 0) ? (qb << bshift) : 0u;
                    uint32_t po = ((lane & 1) == 1) ? (qb << bshift) : 0u;
                    pe |= __shfl_xor_sync(0xffffffffu, pe, 1); pe |= __shfl_xor_sync(0xffffffffu, pe, 2); pe |= __shfl_xor_sync(0xffffffffu, pe, 4);
                    po |= __shfl_xor_sync(0xffffffffu, po, 1); po |= __shfl_xor_sync(0xffffffffu, po, 2); po |= __shfl_xor_sync(0xffffffffu, po, 4);
                    size_t mb = (size_t)(m_base + r) * out_K_blk + out_kb;
                    if ((lane & 7) == 0) {
                        int wi = lane >> 3;
                        uint32_t* dst = reinterpret_cast<uint32_t*>(out_i8 + mb * 32);
                        dst[wi] = pe; dst[4 + wi] = po;
                    }
                    if (lane == 0) { out_sc[mb] = sc; out_sum8[mb] = sq * 8; }
                }
            } else {
                int blk = warp >> 1;
                int out_kb = grp * n_blk + blockIdx.x * 2 + blk;
                for (int r = (warp & 1); r < rows_in; r += 2) {
                    float v = s_u.out[blk][r][lane];
                    float am = warp_max(fabsf(v));
                    float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    int q = (sc > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv_sc))) : 0;
                    int sq = q;
#pragma unroll
                    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
                    uint32_t qb = (uint32_t)(uint8_t)(int8_t)q;
                    int bshift = ((lane & 7) >> 1) * 8;
                    uint32_t pe = ((lane & 1) == 0) ? (qb << bshift) : 0u;
                    uint32_t po = ((lane & 1) == 1) ? (qb << bshift) : 0u;
                    pe |= __shfl_xor_sync(0xffffffffu, pe, 1); pe |= __shfl_xor_sync(0xffffffffu, pe, 2); pe |= __shfl_xor_sync(0xffffffffu, pe, 4);
                    po |= __shfl_xor_sync(0xffffffffu, po, 1); po |= __shfl_xor_sync(0xffffffffu, po, 2); po |= __shfl_xor_sync(0xffffffffu, po, 4);
                    size_t mb = (size_t)(m_base + r) * out_K_blk + out_kb;
                    if ((lane & 7) == 0) {
                        int wi = lane >> 3;
                        uint32_t* dst = reinterpret_cast<uint32_t*>(out_i8 + mb * 32);
                        dst[wi] = pe; dst[4 + wi] = po;
                    }
                    if (lane == 0) { out_sc[mb] = sc; out_sum8[mb] = sq * 8; }
                }
            }
            if (mt + 1 < M_TILES) __syncthreads();
        }
    } else if constexpr (SPLIT_K == 1) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int c0 = row_base + nt * 8 + 2 * t;
            int c1 = c0 + 1;
            float rs0 = (c0 < N) ? __ldg(r_i4 + c0) : 0.0f;
            float rs1 = (c1 < N) ? __ldg(r_i4 + c1) : 0.0f;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 16 + g;
                int m1 = mt * 16 + g + 8;
                if (m0 < M) {
                    size_t base0 = (size_t)(m0 * G + grp) * N;
                    if (c1 < N) *reinterpret_cast<half2*>(y + base0 + c0) = __floats2half2_rn(facc[nt][mt][0] * rs0, facc[nt][mt][1] * rs1);
                    else if (c0 < N) y[base0 + c0] = __float2half(facc[nt][mt][0] * rs0);
                }
                if constexpr (!HALF_M) {
                    if (m1 < M) {
                        size_t base1 = (size_t)(m1 * G + grp) * N;
                        if (c1 < N) *reinterpret_cast<half2*>(y + base1 + c0) = __floats2half2_rn(facc[nt][mt][2] * rs0, facc[nt][mt][3] * rs1);
                        else if (c0 < N) y[base1 + c0] = __float2half(facc[nt][mt][2] * rs0);
                    }
                }
            }
        }
    } else {
        __shared__ float s_red[N_SUB][SPLIT_K][HALF_M ? 8 : 16][8];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int c0 = row_base + nt * 8 + 2 * t;
            int c1 = c0 + 1;
            float rs0 = (c0 < N) ? __ldg(r_i4 + c0) : 0.0f;
            float rs1 = (c1 < N) ? __ldg(r_i4 + c1) : 0.0f;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                s_red[sub_n][sk][g][2 * t + 0] = facc[nt][mt][0];
                s_red[sub_n][sk][g][2 * t + 1] = facc[nt][mt][1];
                if constexpr (!HALF_M) {
                    s_red[sub_n][sk][g + 8][2 * t + 0] = facc[nt][mt][2];
                    s_red[sub_n][sk][g + 8][2 * t + 1] = facc[nt][mt][3];
                }
                __syncthreads();
                if (sk == 0) {
                    int m0 = mt * 16 + g;
                    int m1 = mt * 16 + g + 8;
                    if (m0 < M) {
                        float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
                        for (int w = 0; w < SPLIT_K; ++w) { v0 += s_red[sub_n][w][g][2 * t + 0]; v1 += s_red[sub_n][w][g][2 * t + 1]; }
                        size_t base0 = (size_t)(m0 * G + grp) * N;
                        if (c1 < N) *reinterpret_cast<half2*>(y + base0 + c0) = __floats2half2_rn(v0 * rs0, v1 * rs1);
                        else if (c0 < N) y[base0 + c0] = __float2half(v0 * rs0);
                    }
                    if constexpr (!HALF_M) {
                        if (m1 < M) {
                            float v2 = 0.0f, v3 = 0.0f;
#pragma unroll
                            for (int w = 0; w < SPLIT_K; ++w) { v2 += s_red[sub_n][w][g + 8][2 * t + 0]; v3 += s_red[sub_n][w][g + 8][2 * t + 1]; }
                            size_t base1 = (size_t)(m1 * G + grp) * N;
                            if (c1 < N) *reinterpret_cast<half2*>(y + base1 + c0) = __floats2half2_rn(v2 * rs0, v3 * rs1);
                            else if (c0 < N) y[base1 + c0] = __float2half(v2 * rs0);
                        }
                    }
                }
                if (mt + 1 < M_TILES || nt + 1 < N_TILES) __syncthreads();
            }
        }
    }
}

template <int MAX_M, int NW, bool KEEP_L2>
__global__ void __launch_bounds__(NW * 32, 4) k_int4_g32_dp4a_group_f16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    PtrArr8 ptrs,
    half* __restrict__ y,
    int m_off,
    int M_sub,
    int G,
    int N,
    int K
) {
    int g = blockIdx.y;
    if (g >= G) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * NW + warp;
    if (row >= N) return;
    int K_blk = K >> 5;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(ptrs.w[g]) + (size_t)row * (K >> 3);
    const uint8_t* sr = reinterpret_cast<const uint8_t*>(ptrs.s[g]) + (size_t)row * K_blk;
    const float* rr = reinterpret_cast<const float*>(ptrs.r[g]);

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        uint4 wv = KEEP_L2 ? __ldg(reinterpret_cast<const uint4*>(wr + kb * 4)) : ld_s_u4(wr + kb * 4);
        float ws = (float)__ldg(sr + kb);
        uint32_t e0 = wv.x & 0x0f0f0f0fu;
        uint32_t e1 = wv.y & 0x0f0f0f0fu;
        uint32_t e2 = wv.z & 0x0f0f0f0fu;
        uint32_t e3 = wv.w & 0x0f0f0f0fu;
        uint32_t o0 = (wv.x >> 4) & 0x0f0f0f0fu;
        uint32_t o1 = (wv.y >> 4) & 0x0f0f0f0fu;
        uint32_t o2 = (wv.z >> 4) & 0x0f0f0f0fu;
        uint32_t o3 = (wv.w >> 4) & 0x0f0f0f0fu;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M_sub) {
                int mg = (m_off + m) * G + g;
                const uint4* xp = reinterpret_cast<const uint4*>(x_i8 + (size_t)mg * K + kb * 32);
                uint4 xe = __ldg(xp);
                uint4 xo = __ldg(xp + 1);
                int32_t dp = 0;
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e0), "r"(xe.x));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e1), "r"(xe.y));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e2), "r"(xe.z));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(e3), "r"(xe.w));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o0), "r"(xo.x));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o1), "r"(xo.y));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o2), "r"(xo.z));
                asm("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(dp) : "r"(o3), "r"(xo.w));
                dp -= __ldg(x_sum8 + (size_t)mg * K_blk + kb);
                float xs = __ldg(x_sc + (size_t)mg * K_blk + kb);
                acc[m] = fmaf((float)dp, ws * xs, acc[m]);
            }
        }
    }
    float rsc = __ldg(rr + row);
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M_sub) {
            float v = warp_sum(acc[m]) * rsc;
            if (lane == 0) {
                int mg = (m_off + m) * G + g;
                y[(size_t)mg * N + row] = __float2half(v);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_quant_f16_group_to_mxfp8_128x4(
    const half* __restrict__ x,
    uint8_t* __restrict__ x_fp8,
    uint8_t* __restrict__ x_sc_swz,
    int M,
    int G,
    int g,
    int K,
    int M_pad,
    int K_blk,
    int K_blk_pad
) {
    int blk_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 2;
    int sub = threadIdx.x & 3;
    int total_blks = M_pad * K_blk_pad;
    if (blk_id >= total_blks) return;
    int r = blk_id / K_blk_pad;
    int kb = blk_id - r * K_blk_pad;
    if (r >= M || kb >= K_blk) {
        if (sub == 0) {
            x_sc_swz[swz128x4_off(r, kb, K_blk_pad)] = 127u;
        }
        return;
    }
    int col = (kb << 5) + (sub << 3);
    uint4 v4 = __ldg(reinterpret_cast<const uint4*>(x + ((size_t)r * G + g) * K + col));
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v4.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v4.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v4.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v4.w));
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))
    );
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    uint8_t sc_u8 = ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
    float inv_sc = (sc_u8 == 0u) ? 0.0f : __uint_as_float((uint32_t)(254u - sc_u8) << 23);
    __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(f0.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f0.y * inv_sc, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(f1.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f1.y * inv_sc, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p2(make_float2(fminf(fmaxf(f2.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f2.y * inv_sc, -448.0f), 448.0f)));
    __nv_fp8x2_e4m3 p3(make_float2(fminf(fmaxf(f3.x * inv_sc, -448.0f), 448.0f), fminf(fmaxf(f3.y * inv_sc, -448.0f), 448.0f)));
    uint2 q2 = make_uint2((uint32_t)p0.__x | ((uint32_t)p1.__x << 16), (uint32_t)p2.__x | ((uint32_t)p3.__x << 16));
    *reinterpret_cast<uint2*>(x_fp8 + (size_t)r * K + col) = q2;
    if (sub == 0) {
        x_sc_swz[swz128x4_off(r, kb, K_blk_pad)] = sc_u8;
    }
}

static bool cublaslt_mxfp8_gemm_f16_ext_ldc(
    const uint8_t* x_fp8,
    const uint8_t* x_sc_swz,
    const uint8_t* w_fp8,
    const uint8_t* w_sc_swz,
    half* y,
    int M,
    int K,
    int N,
    int ldc,
    int add_to_y,
    cudaStream_t stream
) {
#if defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8))
    if (!w_sc_swz || !x_fp8 || !x_sc_swz || (M < 1) || (K & 31) != 0 || (N & 31) != 0) return false;
    auto pair = get_lt_slot(stream);
    CublasLtCtx& ctx = *pair.first;
    CublasLtStreamBuf& sb = *pair.second;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    bool ok = false;
    do {
        if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        const void* pa = w_sc_swz;
        const void* pb = x_sc_swz;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa, sizeof(pa));
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb, sizeof(pb));

        if (cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS) break;
        if (cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16F, N, M, ldc) != CUBLAS_STATUS_SUCCESS) break;

        LtAlgoKey akey{M, K, N, ldc, add_to_y ? 1 : 0};
        cublasLtMatmulAlgo_t algo{};
        if (!cublaslt_select_algo(ctx, sb, akey, op, a_desc, b_desc, c_desc, w_fp8, x_fp8, y, M, add_to_y, stream, algo)) {
            break;
        }
        float alpha = 1.0f;
        float beta = add_to_y ? 1.0f : 0.0f;
        if (cublasLtMatmul(
                ctx.handle, op, &alpha, w_fp8, a_desc, x_fp8, b_desc,
                &beta, y, c_desc, y, c_desc, &algo, sb.workspace, sb.ws_bytes, stream
            ) == CUBLAS_STATUS_SUCCESS) {
            ok = true;
        }
    } while (false);
    if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
    if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
    if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
    if (op) cublasLtMatmulDescDestroy(op);
    return ok;
#else
    (void)x_fp8; (void)x_sc_swz; (void)w_fp8; (void)w_sc_swz; (void)y; (void)M; (void)K; (void)N; (void)ldc; (void)add_to_y; (void)stream;
    return false;
#endif
}

static bool cublaslt_mxfp8_gemm_f16_prequant_ldc(
    const uint8_t* w_fp8,
    const uint8_t* w_sc_swz,
    half* y,
    int M,
    int K,
    int N,
    int ldc,
    int add_to_y,
    cudaStream_t stream
) {
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    return cublaslt_mxfp8_gemm_f16_ext_ldc(sb.d_x_fp8, sb.d_x_sc, w_fp8, w_sc_swz, y, M, K, N, ldc, add_to_y, stream);
}

__device__ __forceinline__ uint2 ld_s_u2(const void* p) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
#else
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#else
    if (valid) {
        *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}

__device__ __forceinline__ void cp_async_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0u;
    (void)smem_ptr;
#endif
}

__device__ __forceinline__ int swz_dec_a(int r, int c16) {
    return (c16 ^ (r & 7)) << 2;
}

__device__ __forceinline__ int swz64_u4(int r, int c16) {
    return c16 ^ ((r >> 1) & 3);
}

__device__ __forceinline__ uint8_t f32_to_fp8_u8(float v) {
    __nv_fp8_e4m3 q(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
}

template <int BITS>
__device__ __forceinline__ uint16_t jangh_level_h16(int idx) {
    if constexpr (BITS == 2) {
        constexpr uint16_t kLv2[4] = {0xbe0bu, 0xb73fu, 0x373fu, 0x3e0bu};
        return kLv2[idx];
    } else if constexpr (BITS == 3) {
        constexpr uint16_t kLv3[8] = {0xc04bu, 0xbd70u, 0xb9f8u, 0xb396u, 0x3396u, 0x39f8u, 0x3d70u, 0x404bu};
        return kLv3[idx];
    } else {
        constexpr uint16_t kLv4[16] = {
            0xc161u, 0xc048u, 0xbeb0u, 0xbd18u, 0xbb74u, 0xb913u, 0xb5e3u, 0xafb6u,
            0x2fb6u, 0x35e3u, 0x3913u, 0x3b74u, 0x3d18u, 0x3eb0u, 0x4048u, 0x4161u
        };
        return kLv4[idx];
    }
}

template <uint32_t MULT>
__device__ __forceinline__ half2 decode_trellis_raw_h2(uint32_t st12) {
    uint32_t p = ((st12 * MULT) & kJangtMask) | kJangtOrb;
    return *reinterpret_cast<const half2*>(&p);
}

constexpr float kJangtFp4Scale = 2.0f;
constexpr float kInvJangtFp4Scale = 0.5f;

__device__ __forceinline__ uint32_t fshr_u32(uint32_t lo, uint32_t hi, uint32_t sh) {
    return __funnelshift_r(lo, hi, sh);
}

__device__ __forceinline__ uint8_t mxfp4_ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 1u;
    uint32_t bits = __float_as_uint(val);
    int exp = (int)((bits >> 23) & 0xFFu) - 127;
    int mant = (int)(bits & ((1u << 23) - 1u));
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return (uint8_t)biased;
}

__device__ __forceinline__ void cp_async16_l2_last(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#else
    if (valid) *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    else *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async8_l2_first(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 8 : 0;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#else
    if (valid) *reinterpret_cast<uint2*>(smem_dst) = *reinterpret_cast<const uint2*>(gmem_src);
    else *reinterpret_cast<uint2*>(smem_dst) = make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async8_l2_last(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 8 : 0;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#else
    if (valid) *reinterpret_cast<uint2*>(smem_dst) = *reinterpret_cast<const uint2*>(gmem_src);
    else *reinterpret_cast<uint2*>(smem_dst) = make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async4_l2_first(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 4 : 0;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#else
    if (valid) *reinterpret_cast<uint32_t*>(smem_dst) = *reinterpret_cast<const uint32_t*>(gmem_src);
    else *reinterpret_cast<uint32_t*>(smem_dst) = 0u;
#endif
}

__device__ __forceinline__ void cp_async4_l2_last(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 4 : 0;
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#else
    if (valid) *reinterpret_cast<uint32_t*>(smem_dst) = *reinterpret_cast<const uint32_t*>(gmem_src);
    else *reinterpret_cast<uint32_t*>(smem_dst) = 0u;
#endif
}

template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void qmma_sf_16864_e2m1(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ uint32_t cvt_f32x2_e2m1x2_moe(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r;
    asm("{.reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t;}"
        : "=r"(r) : "f"(v_lo), "f"(v_hi));
    return r;
#else
    auto q1 = [](float x) -> uint32_t {
        uint32_t s = (x < 0.0f) ? 8u : 0u;
        float a = fabsf(x);
        uint32_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                     (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :
                     (a < 5.00f) ? 6u : 7u;
        return s | m;
    };
    return q1(v_lo) | (q1(v_hi) << 4);
#endif
}

__device__ __forceinline__ uint32_t cvt_h2_e2m1x2_moe(half2 h) {
    float2 f = __half22float2(h);
    return cvt_f32x2_e2m1x2_moe(f.x, f.y);
}

struct MoeWs {
    half2* x_h2 = nullptr;
    float* x_sc = nullptr;
    float* x_bias = nullptr;
    half2* mid_h2 = nullptr;
    float* mid_sc = nullptr;
    float* mid_bias = nullptr;
    uint8_t* x_fp8 = nullptr;
    float* x_row_sc = nullptr;
    int32_t* grp_exp = nullptr;
    int32_t* grp_cnt = nullptr;
    int32_t* grp_slots = nullptr;
    int32_t* grp_tc_exp = nullptr;
    int32_t* grp_tc_cnt = nullptr;
    int32_t* grp_tc_slots = nullptr;
    int32_t* grp1_exp = nullptr;
    int32_t* grp1_slot = nullptr;
    int32_t* d_num_grps = nullptr;
    int32_t* exp_offs = nullptr;
    int32_t* sorted_slots = nullptr;
    int32_t* inv_sorted_pos = nullptr;
    int32_t* tile_meta = nullptr;
    int32_t* d_num_tiles = nullptr;
    int32_t* d_tile_ctr = nullptr;
    float* xout_g = nullptr;
    float* xout_u = nullptr;
    float* xout_dn = nullptr;
    size_t cap_routes = 0;
    size_t cap_tiles = 0;
    int sm_count = 48;
    int cc_major = 0;
    std::mutex mu;
};

static MoeWs g_moe_ws[8];

static MoeWs& get_moe_ws(size_t routes) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    MoeWs& ws = g_moe_ws[dev];
    size_t need_r = routes < 4096 ? 4096 : routes;
    size_t need_t = ((need_r / 32) + 512) * 96;
    if (ws.cap_routes >= need_r && ws.cap_tiles >= need_t) return ws;
    std::lock_guard<std::mutex> lk(ws.mu);
    if (ws.cap_routes >= need_r && ws.cap_tiles >= need_t) return ws;
    cudaDeviceGetAttribute(&ws.sm_count, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&ws.cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    if (ws.sm_count <= 0) ws.sm_count = 48;
    if (ws.x_h2) cudaFree(ws.x_h2);
    if (ws.x_sc) cudaFree(ws.x_sc);
    if (ws.x_bias) cudaFree(ws.x_bias);
    if (ws.mid_h2) cudaFree(ws.mid_h2);
    if (ws.mid_sc) cudaFree(ws.mid_sc);
    if (ws.mid_bias) cudaFree(ws.mid_bias);
    if (ws.x_fp8) cudaFree(ws.x_fp8);
    if (ws.x_row_sc) cudaFree(ws.x_row_sc);
    if (ws.grp_exp) cudaFree(ws.grp_exp);
    if (ws.grp_cnt) cudaFree(ws.grp_cnt);
    if (ws.grp_slots) cudaFree(ws.grp_slots);
    if (ws.grp_tc_exp) cudaFree(ws.grp_tc_exp);
    if (ws.grp_tc_cnt) cudaFree(ws.grp_tc_cnt);
    if (ws.grp_tc_slots) cudaFree(ws.grp_tc_slots);
    if (ws.grp1_exp) cudaFree(ws.grp1_exp);
    if (ws.grp1_slot) cudaFree(ws.grp1_slot);
    if (ws.d_num_grps) cudaFree(ws.d_num_grps);
    if (ws.exp_offs) cudaFree(ws.exp_offs);
    if (ws.sorted_slots) cudaFree(ws.sorted_slots);
    if (ws.inv_sorted_pos) cudaFree(ws.inv_sorted_pos);
    if (ws.tile_meta) cudaFree(ws.tile_meta);
    if (ws.d_num_tiles) cudaFree(ws.d_num_tiles);
    if (ws.d_tile_ctr) cudaFree(ws.d_tile_ctr);
    if (ws.xout_g) cudaFree(ws.xout_g);
    if (ws.xout_u) cudaFree(ws.xout_u);
    if (ws.xout_dn) cudaFree(ws.xout_dn);

    size_t cap_r = ((need_r + 1023) / 1024) * 1024;
    size_t cap_dec = 1024;
    cudaMalloc(&ws.x_h2, cap_dec * 2560 * sizeof(half2));
    cudaMalloc(&ws.x_sc, cap_dec * sizeof(float));
    cudaMalloc(&ws.x_bias, cap_dec * sizeof(float));
    cudaMalloc(&ws.mid_h2, cap_dec * 1152 * sizeof(half2));
    cudaMalloc(&ws.mid_sc, cap_dec * sizeof(float));
    cudaMalloc(&ws.mid_bias, cap_dec * sizeof(float));
    cudaMalloc(&ws.x_fp8, cap_r * 5120);
    cudaMalloc(&ws.x_row_sc, cap_r * sizeof(float));
    cudaMalloc(&ws.grp_exp, cap_dec * sizeof(int32_t));
    cudaMalloc(&ws.grp_cnt, cap_dec * sizeof(int32_t));
    cudaMalloc(&ws.grp_slots, cap_dec * 16 * sizeof(int32_t));
    cudaMalloc(&ws.grp_tc_exp, cap_dec * sizeof(int32_t));
    cudaMalloc(&ws.grp_tc_cnt, cap_dec * sizeof(int32_t));
    cudaMalloc(&ws.grp_tc_slots, cap_dec * 16 * sizeof(int32_t));
    cudaMalloc(&ws.grp1_exp, cap_dec * sizeof(int32_t));
    cudaMalloc(&ws.grp1_slot, cap_dec * sizeof(int32_t));
    cudaMalloc(&ws.d_num_grps, 4 * sizeof(int32_t));
    cudaMalloc(&ws.exp_offs, 512 * sizeof(int32_t));
    cudaMalloc(&ws.sorted_slots, cap_r * sizeof(int32_t));
    cudaMalloc(&ws.inv_sorted_pos, cap_r * sizeof(int32_t));
    cudaMalloc(&ws.tile_meta, need_t * 4 * sizeof(int32_t));
    cudaMalloc(&ws.d_num_tiles, 8 * sizeof(int32_t));
    cudaMalloc(&ws.d_tile_ctr, 8 * sizeof(int32_t));
    cudaMalloc(&ws.xout_g, cap_dec * 8 * sizeof(float));
    cudaMalloc(&ws.xout_u, cap_dec * 8 * sizeof(float));
    cudaMalloc(&ws.xout_dn, cap_dec * 8 * sizeof(float));
    ws.cap_routes = cap_r;
    ws.cap_tiles = need_t;
    return ws;
}

__global__ void __launch_bounds__(256, 4) k_jangt_prep_x_h2(
    const half* __restrict__ x,
    const float* __restrict__ su,
    const float* __restrict__ cs,
    const int32_t* __restrict__ ocol,
    const int32_t* __restrict__ u_ocol,
    const int32_t* __restrict__ topk_ids,
    half2* __restrict__ out_h2,
    float* __restrict__ out_sc,
    float* __restrict__ out_bias,
    float* __restrict__ out_xout_g,
    float* __restrict__ out_xout_u,
    float mu0, float mu1, float inv_sd0, float inv_sd1,
    int K, int out_rows, int topk, int n_out, bool per_route, bool x_is_per_route
) {
    int row = blockIdx.x;
    if (row >= out_rows) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int e = (per_route && topk_ids) ? topk_ids[row] : 0;
    int x_row = (per_route && !x_is_per_route) ? (row / topk) : row;
    int n_blk128 = K >> 7;

    __shared__ int32_t s_oc[16];
    __shared__ float s_meta[24];

    const half* xr = x + (size_t)x_row * K;
    if (n_out > 0 && tid < 16) {
        int c = (ocol && tid < n_out) ? ocol[(size_t)e * n_out + tid] : -1;
        s_oc[tid] = c;
        if (out_xout_g && tid < 8) {
            out_xout_g[(size_t)row * 8 + tid] = (c >= 0) ? __half2float(__ldg(xr + c)) : 0.0f;
        }
        if (out_xout_u && tid < 8) {
            int cu = (u_ocol && tid < n_out) ? u_ocol[(size_t)e * n_out + tid] : -1;
            out_xout_u[(size_t)row * 8 + tid] = (cu >= 0) ? __half2float(__ldg(xr + cu)) : 0.0f;
        }
    }
    if (n_out > 0) __syncthreads();

    float c0 = -mu0 * inv_sd0;
    float c1 = -mu1 * inv_sd1;
    const float* csr = (cs != nullptr) ? (cs + (size_t)e * K) : nullptr;

    float r0[5], r1[5], r2[5], r3[5];
    float local_max = 1e-6f;
    float local_bias = 0.0f;

#pragma unroll
    for (int il = 0; il < 5; ++il) {
        int blk = warp + il * 8;
        if (blk < n_blk128) {
            int i0 = (blk << 7) + (lane << 2);
            uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;

            float4 s4 = *reinterpret_cast<const float4*>(su + i0);
            if (csr) {
                float4 c4 = *reinterpret_cast<const float4*>(csr + i0);
                s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
            }
            if (n_out > 0) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (j >= n_out) break;
                    int c = s_oc[j];
                    if (c >= i0 && c < i0 + 4) {
                        int off = c - i0;
                        if (off == 0) s4.x = 0.0f;
                        else if (off == 1) s4.y = 0.0f;
                        else if (off == 2) s4.z = 0.0f;
                        else s4.w = 0.0f;
                    }
                }
            }
            v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
            warp_fwht128(v0, v1, v2, v3);
            local_bias += c0 * (v0 + v2) + c1 * (v1 + v3);
            v0 *= inv_sd0; v1 *= inv_sd1; v2 *= inv_sd0; v3 *= inv_sd1;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            r0[il] = v0; r1[il] = v1; r2[il] = v2; r3[il] = v3;
        }
    }

    local_max = warp_max(local_max);
    local_bias = warp_sum(local_bias);
    if (lane == 0) {
        s_meta[warp] = local_max;
        s_meta[8 + warp] = local_bias;
    }
    __syncthreads();

    if (warp == 0) {
        float ga = warp_max((lane < 8) ? s_meta[lane] : 1e-6f);
        float gb = warp_sum((lane < 8) ? s_meta[8 + lane] : 0.0f);
        if (lane == 0) {
            float sc = fmaxf(ga, 1e-6f) * (1.0f / 16.0f);
            s_meta[16] = 1.0f / sc;
            out_sc[row] = sc;
            out_bias[row] = gb;
        }
    }
    __syncthreads();

    float inv_sc = s_meta[16];
    uint2* dst2 = reinterpret_cast<uint2*>(out_h2 + (size_t)row * (K >> 1));
#pragma unroll
    for (int il = 0; il < 5; ++il) {
        int blk = warp + il * 8;
        if (blk < n_blk128) {
            half2 h0 = __floats2half2_rn(r0[il] * inv_sc, r1[il] * inv_sc);
            half2 h1 = __floats2half2_rn(r2[il] * inv_sc, r3[il] * inv_sc);
            dst2[(blk << 5) + lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                 *reinterpret_cast<const uint32_t*>(&h1));
        }
    }
}

template <int N_WARPS, int MAX_BLKS_PER_WARP>
__global__ void __launch_bounds__(N_WARPS * 32, 4) k_jangt_prep_x_h2_spark(
    const half* __restrict__ x,
    const float* __restrict__ su,
    const float* __restrict__ cs,
    const int32_t* __restrict__ ocol,
    const int32_t* __restrict__ u_ocol,
    const int32_t* __restrict__ topk_ids,
    half2* __restrict__ out_h2,
    float* __restrict__ out_sc,
    float* __restrict__ out_bias,
    float* __restrict__ out_xout_g,
    float* __restrict__ out_xout_u,
    float inv_sd0, float inv_sd1,
    float bias0, float bias1,
    int K, int out_rows, int topk, int n_out, bool per_route, bool x_is_per_route
) {
    int row = blockIdx.x;
    if (row >= out_rows) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int e = (per_route && topk_ids) ? topk_ids[row] : 0;
    if (per_route && e < 0) return;
    int x_row = (per_route && !x_is_per_route) ? (row / topk) : row;
    int n_blk128 = K >> 7;

    __shared__ int32_t s_oc[16];
    __shared__ float s_wmax[N_WARPS];
    __shared__ float s_wsum[N_WARPS];
    __shared__ float s_inv_sc;

    const half* xr = x + (size_t)x_row * K;
    if (n_out > 0 && tid < 16) {
        int cg = (ocol && tid < n_out) ? ocol[(size_t)e * n_out + tid] : -1;
        s_oc[tid] = cg;
        if (tid < 8 && out_xout_g != nullptr) {
            out_xout_g[(size_t)row * 8 + tid] = (cg >= 0) ? __half2float(__ldg(xr + cg)) : 0.0f;
        }
        if (tid < 8 && out_xout_u != nullptr) {
            int cu = (u_ocol && tid < n_out) ? u_ocol[(size_t)e * n_out + tid] : -1;
            out_xout_u[(size_t)row * 8 + tid] = (cu >= 0) ? __half2float(__ldg(xr + cu)) : 0.0f;
        }
    }
    if (n_out > 0) __syncthreads();

    float local_max = 1e-6f;
    float local_bias = 0.0f;
    const float* csr = (cs != nullptr) ? (cs + (size_t)e * K) : nullptr;
    float r0[MAX_BLKS_PER_WARP], r1[MAX_BLKS_PER_WARP], r2[MAX_BLKS_PER_WARP], r3[MAX_BLKS_PER_WARP];

#pragma unroll
    for (int il = 0; il < MAX_BLKS_PER_WARP; ++il) {
        int blk = warp + il * N_WARPS;
        if (blk < n_blk128) {
            int i0 = (blk << 7) + (lane << 2);
            uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;

            float4 s4 = *reinterpret_cast<const float4*>(su + i0);
            if (csr) {
                float4 c4 = *reinterpret_cast<const float4*>(csr + i0);
                s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
            }
            if (n_out > 0) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    if (j >= n_out) break;
                    int c = s_oc[j];
                    if (c >= i0 && c < i0 + 4) {
                        int off = c - i0;
                        if (off == 0) s4.x = 0.0f;
                        else if (off == 1) s4.y = 0.0f;
                        else if (off == 2) s4.z = 0.0f;
                        else s4.w = 0.0f;
                    }
                }
            }
            v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
            warp_fwht128(v0, v1, v2, v3);
            local_bias = fmaf(bias0, v0 + v2, fmaf(bias1, v1 + v3, local_bias));
            v0 *= inv_sd0; v1 *= inv_sd1; v2 *= inv_sd0; v3 *= inv_sd1;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            r0[il] = v0; r1[il] = v1; r2[il] = v2; r3[il] = v3;
        }
    }

    local_max = warp_max(local_max);
    local_bias = warp_sum(local_bias);
    if (lane == 0) {
        s_wmax[warp] = local_max;
        s_wsum[warp] = local_bias;
    }
    __syncthreads();

    if (warp == 0) {
        float amax = warp_max((lane < N_WARPS) ? s_wmax[lane] : 1e-6f);
        float btot = warp_sum((lane < N_WARPS) ? s_wsum[lane] : 0.0f);
        if (lane == 0) {
            float sc = fmaxf(amax, 1e-6f) * (1.0f / 16.0f);
            s_inv_sc = 1.0f / sc;
            out_sc[row] = sc;
            out_bias[row] = btot;
        }
    }
    __syncthreads();

    float inv_sc = s_inv_sc;
    uint2* dst2 = reinterpret_cast<uint2*>(out_h2 + (size_t)row * (K >> 1));
#pragma unroll
    for (int il = 0; il < MAX_BLKS_PER_WARP; ++il) {
        int blk = warp + il * N_WARPS;
        if (blk < n_blk128) {
            half2 h0 = __floats2half2_rn(r0[il] * inv_sc, r1[il] * inv_sc);
            half2 h1 = __floats2half2_rn(r2[il] * inv_sc, r3[il] * inv_sc);
            dst2[(blk << 5) + lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                                                 *reinterpret_cast<const uint32_t*>(&h1));
        }
    }
}

static inline void launch_jangt_prep_x_h2_spark(
    const half* x, const float* su, const float* cs, const int32_t* ocol, const int32_t* u_ocol,
    const int32_t* topk_ids, half2* out_h2, float* out_sc, float* out_bias,
    float* out_xout_g, float* out_xout_u,
    float mu0, float mu1, float inv_sd0, float inv_sd1,
    int K, int out_rows, int topk, int n_out, bool per_route, bool x_is_per_route, cudaStream_t s
) {
    float bias0 = -mu0 * inv_sd0;
    float bias1 = -mu1 * inv_sd1;
    if (K <= 1152) {
        k_jangt_prep_x_h2_spark<9, 1><<<out_rows, 288, 0, s>>>(
            x, su, cs, ocol, u_ocol, topk_ids, out_h2, out_sc, out_bias, out_xout_g, out_xout_u,
            inv_sd0, inv_sd1, bias0, bias1, K, out_rows, topk, n_out, per_route, x_is_per_route);
    } else if (K <= 2304) {
        k_jangt_prep_x_h2_spark<9, 2><<<out_rows, 288, 0, s>>>(
            x, su, cs, ocol, u_ocol, topk_ids, out_h2, out_sc, out_bias, out_xout_g, out_xout_u,
            inv_sd0, inv_sd1, bias0, bias1, K, out_rows, topk, n_out, per_route, x_is_per_route);
    } else {
        k_jangt_prep_x_h2_spark<8, 5><<<out_rows, 256, 0, s>>>(
            x, su, cs, ocol, u_ocol, topk_ids, out_h2, out_sc, out_bias, out_xout_g, out_xout_u,
            inv_sd0, inv_sd1, bias0, bias1, K, out_rows, topk, n_out, per_route, x_is_per_route);
    }
}

template <int MAX_BLKS>
__global__ void __launch_bounds__(288, 4) k_jangh_prep_x_h2_spark(
    const half* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    half2* __restrict__ out_h2,
    float* __restrict__ out_sc,
    int K, int routes
) {
    int row = blockIdx.x;
    if (row >= routes) return;
    if (topk_ids && topk_ids[row] < 0) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_blk32 = K >> 5;

    __shared__ float s_wmax[9];
    __shared__ float s_inv_sc;
    const half* xr = x + (size_t)row * K;
    float rv[MAX_BLKS];
    float local_max = 1e-6f;

#pragma unroll
    for (int il = 0; il < MAX_BLKS; ++il) {
        int blk = warp + il * 9;
        if (blk < n_blk32) {
            float v = warp_fwht32(__half2float(xr[(blk << 5) + lane]));
            rv[il] = v;
            local_max = fmaxf(local_max, fabsf(v));
        }
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float amax = warp_max((lane < 9) ? s_wmax[lane] : 1e-6f);
        if (lane == 0) {
            float sc = fmaxf(amax, 1e-6f) * (1.0f / 16.0f);
            s_inv_sc = 1.0f / sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    float inv_sc = s_inv_sc;
    half2* dst = out_h2 + (size_t)row * (K >> 1);
#pragma unroll
    for (int il = 0; il < MAX_BLKS; ++il) {
        int blk = warp + il * 9;
        if (blk < n_blk32) {
            float v0 = rv[il] * inv_sc;
            float v1 = __shfl_down_sync(0xffffffffu, v0, 1);
            if ((lane & 1) == 0) {
                dst[(blk << 4) + (lane >> 1)] = __floats2half2_rn(v0, v1);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 6) k_jangh_prep_x_h2(
    const half* __restrict__ x,
    half2* __restrict__ out_h2,
    float* __restrict__ out_sc,
    int K, int routes
) {
    int row = blockIdx.x;
    if (row >= routes) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_blk32 = K >> 5;

    __shared__ float s_wmax[10];
    const half* xr = x + (size_t)row * K;
    float r[9];
    float local_max = 1e-6f;

#pragma unroll
    for (int il = 0; il < 9; ++il) {
        int blk = warp + il * 8;
        if (blk < n_blk32) {
            int idx = (blk << 5) + lane;
            float v = warp_fwht32(__half2float(xr[idx]));
            r[il] = v;
            local_max = fmaxf(local_max, fabsf(v));
        }
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float ga = warp_max((lane < 8) ? s_wmax[lane] : 1e-6f);
        if (lane == 0) {
            float sc = fmaxf(ga, 1e-6f) * (1.0f / 16.0f);
            s_wmax[8] = 1.0f / sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    float inv_sc = s_wmax[8];
    half2* dst = out_h2 + (size_t)row * (K >> 1);
#pragma unroll
    for (int il = 0; il < 9; ++il) {
        int blk = warp + il * 8;
        if (blk < n_blk32) {
            float v0 = r[il] * inv_sc;
            float v1 = __shfl_down_sync(0xffffffffu, v0, 1);
            if ((lane & 1) == 0) {
                dst[(blk << 4) + (lane >> 1)] = __floats2half2_rn(v0, v1);
            }
        }
    }
}


template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(64, (STEP_BITS <= 8) ? 9 : ((STEP_BITS <= 12) ? 6 : 4)) k_jangt_pair_swiglu_tc_s1(
    const half2* __restrict__ x_h2,
    const float* __restrict__ x_sc,
    const float* __restrict__ x_bias,
    const half* __restrict__ x_raw,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ g_packed,
    const float* __restrict__ g_scale,
    const int32_t* __restrict__ g_ocol,
    const half* __restrict__ g_wout,
    const uint32_t* __restrict__ u_packed,
    const float* __restrict__ u_scale,
    const int32_t* __restrict__ u_ocol,
    const half* __restrict__ u_wout,
    half* __restrict__ mid_out,
    int N, int K, int W, int routes, int n_out, float swiglu_limit, bool x_per_route
) {
    int rb = (int)blockIdx.x;
    int grp = (int)blockIdx.y;
    int n_rb = N >> 3;
    if (rb >= n_rb || grp >= routes) return;

    extern __shared__ uint32_t s_w_dyn[];
    __shared__ float s_gate[8];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int sh_t = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    int kh2 = K >> 1;
    int n_kt = K >> 7;

    const uint32_t* w_packed = (warp == 0) ? g_packed : u_packed;
    const float* w_scale = (warp == 0) ? g_scale : u_scale;
    const int32_t* w_ocol = (warp == 0) ? g_ocol : u_ocol;
    const half* w_wout = (warp == 0) ? g_wout : u_wout;

    int row0 = rb * 8;
    int e = topk_ids[grp];
    int x_idx = x_per_route ? grp : 0;
    size_t eo = (size_t)e * N;
    const uint32_t* wp_raw = w_packed + (eo + row0) * W;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_h2 + (size_t)x_idx * kh2);

    bool aligned_u4 = ((W & 1) == 0) && ((reinterpret_cast<uintptr_t>(wp_raw) & 15u) == 0u);
    if (aligned_u4) {
        int tot_u4 = W * 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(wp_raw);
        uint4* dst4 = reinterpret_cast<uint4*>(s_w_dyn) + warp * tot_u4;
        int idx = lane;
        for (; idx + 96 < tot_u4; idx += 128) {
            uint4 v0 = ld_s_u4(src4 + idx);
            uint4 v1 = ld_s_u4(src4 + idx + 32);
            uint4 v2 = ld_s_u4(src4 + idx + 64);
            uint4 v3 = ld_s_u4(src4 + idx + 96);
            dst4[idx] = v0;
            dst4[idx + 32] = v1;
            dst4[idx + 64] = v2;
            dst4[idx + 96] = v3;
        }
#pragma unroll 1
        for (; idx < tot_u4; idx += 32) {
            dst4[idx] = ld_s_u4(src4 + idx);
        }
    } else {
        int tot_w = 8 * W;
        uint32_t* dst = s_w_dyn + warp * tot_w;
        for (int idx = lane; idx < tot_w; idx += 32) dst[idx] = ld_s_u32(wp_raw + idx);
    }
    __syncwarp();

    const uint32_t* sw_row = s_w_dyn + (warp * 8 + g) * W;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    constexpr int KT_WORDS = STEP_BITS >> 1;
    constexpr int RW_N = KT_WORDS + 1;
    for (int kt = 0; kt < n_kt; ++kt) {
        uint32_t rw[RW_N];
        const uint32_t* sw_kt = sw_row + kt * KT_WORDS;
#pragma unroll
        for (int wi = 0; wi < RW_N; ++wi) rw[wi] = sw_kt[wi];

#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int kp = kt * 64 + ks * 8;
            uint32_t a0 = (g == 0) ? __ldg(x_u32 + kp + t) : 0u;
            uint32_t a2 = (g == 0) ? __ldg(x_u32 + kp + 4 + t) : 0u;

            int bit0 = (ks << 1) * STEP_BITS;
            int wi0 = bit0 >> 5, sh0 = bit0 & 31;
            uint32_t kr0 = (sh0 == 0) ? rw[wi0] : __funnelshift_r(rw[wi0], rw[wi0 + 1], sh0);
            uint32_t b0 = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);

            int bit1 = ((ks << 1) + 1) * STEP_BITS;
            int wi1 = bit1 >> 5, sh1 = bit1 & 31;
            uint32_t kr1 = (sh1 == 0) ? rw[wi1] : __funnelshift_r(rw[wi1], rw[wi1 + 1], sh1);
            uint32_t b1 = (((((kr1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);

            mma_m16n8k16_f16(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
    }

    float y0 = 0.0f, y1 = 0.0f;
    int col0 = row0 + t * 2;
    if (g == 0) {
        float xsc = x_sc[x_idx];
        float xb = x_bias[x_idx];
        float wsc0 = w_scale[eo + col0];
        float wsc1 = w_scale[eo + col0 + 1];
        y0 = fmaf(d0 * xsc, wsc0, xb * wsc0);
        y1 = fmaf(d1 * xsc, wsc1, xb * wsc1);
        if constexpr (HAS_OUTLIERS) {
            if (w_ocol != nullptr && n_out > 0) {
                const int32_t* oc_e = w_ocol + (size_t)e * n_out;
                const half* wo0 = w_wout + (eo + col0) * n_out;
                const half* wo1 = w_wout + (eo + col0 + 1) * n_out;
                for (int oj = 0; oj < n_out; ++oj) {
                    int oc = oc_e[oj];
                    if (oc >= 0) {
                        float xv = __half2float(x_raw[oc]);
                        y0 = fmaf(xv, __half2float(wo0[oj]), y0);
                        y1 = fmaf(xv, __half2float(wo1[oj]), y1);
                    }
                }
            }
        }
        if (warp == 0) {
            s_gate[t * 2 + 0] = y0;
            s_gate[t * 2 + 1] = y1;
        }
    }
    __syncthreads();
    if (warp == 1 && g == 0) {
        float g0 = s_gate[t * 2 + 0];
        float g1 = s_gate[t * 2 + 1];
        *reinterpret_cast<half2*>(mid_out + (size_t)grp * N + col0) =
            __floats2half2_rn(ds_swiglu(g0, y0, swiglu_limit), ds_swiglu(g1, y1, swiglu_limit));
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(64, 5) k_jangt_pair_swiglu_tc(
    const half2* __restrict__ x_h2,
    const float* __restrict__ x_sc,
    const float* __restrict__ x_bias,
    const half* __restrict__ x_raw,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ g_packed,
    const float* __restrict__ g_scale,
    const int32_t* __restrict__ g_ocol,
    const half* __restrict__ g_wout,
    const uint32_t* __restrict__ u_packed,
    const float* __restrict__ u_scale,
    const int32_t* __restrict__ u_ocol,
    const half* __restrict__ u_wout,
    half* __restrict__ mid_out,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_per_route
) {
    constexpr int NWARPS = 2;
    constexpr int BN = NWARPS * 8;
    constexpr int KT_WORDS = STEP_BITS >> 1;
    constexpr int RW_N = KT_WORDS + 1;
    int n_grp = d_num_grps[0];
    if (n_grp <= 0) return;
    int n_rb = N >> 4;
    int total_tiles = n_grp * n_rb;

    alignas(16) __shared__ uint32_t sA[2][16][64];
    alignas(16) __shared__ uint32_t s_wg[NWARPS][8][68];
    alignas(16) __shared__ uint32_t s_wu[NWARPS][8][68];
    __shared__ int32_t s_slots[16];
    __shared__ int32_t s_xidxs[16];
    __shared__ float s_xsc[16];
    __shared__ float s_xbias[16];
    __shared__ float s_xout_g[HAS_OUTLIERS ? 16 : 1][8];
    __shared__ float s_xout_u[HAS_OUTLIERS ? 16 : 1][8];
    __shared__ int s_tidx;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int la_row = lane & 15;
    int la_half = lane >> 4;
    int rm_a = tid >> 4;
    int c16_a = tid & 15;
    int r_grp = lane >> 3;
    int u8 = lane & 7;
    int u16 = lane & 15;
    int r_lo = lane >> 4;
    int sh_t = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    int W2 = W >> 1;
    int kh2 = K >> 1;
    int n_kt = K >> 7;

    int tidx = 0;
    if (d_tile_ctr != nullptr) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        tidx = s_tidx;
    } else {
        tidx = (int)blockIdx.x;
    }

    while (tidx < total_tiles) {
        int grp = tidx / n_rb;
        int rb = tidx - grp * n_rb;
        int row0_w = rb * BN + warp * 8;

        int e = grp_exp[grp];
        int cnt = grp_cnt[grp];
        size_t eo = (size_t)e * N;

        if (tid < 16) {
            int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            int xi = x_per_route ? sl : (sl / topk);
            s_slots[tid] = sl;
            s_xidxs[tid] = xi;
            s_xsc[tid] = (tid < cnt) ? x_sc[xi] : 0.0f;
            s_xbias[tid] = (tid < cnt) ? x_bias[xi] : 0.0f;
        }
        __syncthreads();

        if constexpr (HAS_OUTLIERS) {
            for (int idx = tid; idx < cnt * n_out; idx += 64) {
                int om = idx / n_out;
                int oj = idx - om * n_out;
                int tok = s_slots[om] / topk;
                int cg = g_ocol ? g_ocol[(size_t)e * n_out + oj] : -1;
                int cu = u_ocol ? u_ocol[(size_t)e * n_out + oj] : -1;
                s_xout_g[om][oj] = (cg >= 0) ? __half2float(x_raw[(size_t)tok * K + cg]) : 0.0f;
                s_xout_u[om][oj] = (cu >= 0) ? __half2float(x_raw[(size_t)tok * K + cu]) : 0.0f;
            }
            __syncthreads();
        }

        auto load_sa = [&](int kt_idx, int stg) {
            cp_async16(&sA[stg][rm_a][swz_dec_a(rm_a, c16_a)],
                       reinterpret_cast<const uint4*>(x_h2 + (size_t)s_xidxs[rm_a] * kh2) + kt_idx * 16 + c16_a,
                       rm_a < cnt);
            if (cnt > 4) {
                int rb1 = rm_a + 4;
                cp_async16(&sA[stg][rb1][swz_dec_a(rb1, c16_a)],
                           reinterpret_cast<const uint4*>(x_h2 + (size_t)s_xidxs[rb1] * kh2) + kt_idx * 16 + c16_a,
                           rb1 < cnt);
            }
            if (cnt > 8) {
                int rb2 = rm_a + 8;
                cp_async16(&sA[stg][rb2][swz_dec_a(rb2, c16_a)],
                           reinterpret_cast<const uint4*>(x_h2 + (size_t)s_xidxs[rb2] * kh2) + kt_idx * 16 + c16_a,
                           rb2 < cnt);
            }
            if (cnt > 12) {
                int rb3 = rm_a + 12;
                cp_async16(&sA[stg][rb3][swz_dec_a(rb3, c16_a)],
                           reinterpret_cast<const uint4*>(x_h2 + (size_t)s_xidxs[rb3] * kh2) + kt_idx * 16 + c16_a,
                           rb3 < cnt);
            }
            cp_async_commit();
        };

        load_sa(0, 0);

        const uint32_t* gp_raw = g_packed + (eo + row0_w) * W;
        const uint32_t* up_raw = u_packed + (eo + row0_w) * W;
        bool aligned_u4 = ((W & 1) == 0) &&
                          ((reinterpret_cast<uintptr_t>(gp_raw) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(up_raw) & 15u) == 0u);
        int row_shift = aligned_u4 ? (((W & 3) == 2) ? 2 : 0) : 0;
        int W4_lim = (W + row_shift + 3) >> 2;
        int r_off = (g & 1) ? row_shift : 0;

        union { uint4 u4[2]; uint2 u2[4]; } nxt_g, nxt_u;
        if (aligned_u4) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int r = r_grp + i * 4;
                size_t off_w = (size_t)r * W - ((r & 1) ? row_shift : 0);
                const uint4* rpg4 = reinterpret_cast<const uint4*>(gp_raw + off_w);
                const uint4* rpu4 = reinterpret_cast<const uint4*>(up_raw + off_w);
                uint4 g0 = (u8 < W4_lim) ? ld_s_u4(rpg4 + u8) : make_uint4(0u, 0u, 0u, 0u);
                uint4 g1 = (8 + u8 < W4_lim) ? ld_s_u4(rpg4 + 8 + u8) : make_uint4(0u, 0u, 0u, 0u);
                nxt_g.u4[i] = (16 + u8 < W4_lim) ? ld_s_u4(rpg4 + 16 + u8) : make_uint4(0u, 0u, 0u, 0u);
                uint4 u0 = (u8 < W4_lim) ? ld_s_u4(rpu4 + u8) : make_uint4(0u, 0u, 0u, 0u);
                uint4 u1 = (8 + u8 < W4_lim) ? ld_s_u4(rpu4 + 8 + u8) : make_uint4(0u, 0u, 0u, 0u);
                nxt_u.u4[i] = (16 + u8 < W4_lim) ? ld_s_u4(rpu4 + 16 + u8) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_wg[warp][r][u8 * 4]) = g0;
                *reinterpret_cast<uint4*>(&s_wg[warp][r][32 + u8 * 4]) = g1;
                *reinterpret_cast<uint4*>(&s_wu[warp][r][u8 * 4]) = u0;
                *reinterpret_cast<uint4*>(&s_wu[warp][r][32 + u8 * 4]) = u1;
            }
        } else {
            const uint2* gp_base2 = reinterpret_cast<const uint2*>(gp_raw);
            const uint2* up_base2 = reinterpret_cast<const uint2*>(up_raw);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = r_lo + i * 2;
                const uint2* rpg = gp_base2 + (size_t)r * W2;
                const uint2* rpu = up_base2 + (size_t)r * W2;
                uint2 g0 = (u16 < W2) ? ld_s_u2(rpg + u16) : make_uint2(0u, 0u);
                uint2 g1 = (16 + u16 < W2) ? ld_s_u2(rpg + 16 + u16) : make_uint2(0u, 0u);
                nxt_g.u2[i] = (32 + u16 < W2) ? ld_s_u2(rpg + 32 + u16) : make_uint2(0u, 0u);
                uint2 u0 = (u16 < W2) ? ld_s_u2(rpu + u16) : make_uint2(0u, 0u);
                uint2 u1 = (16 + u16 < W2) ? ld_s_u2(rpu + 16 + u16) : make_uint2(0u, 0u);
                nxt_u.u2[i] = (32 + u16 < W2) ? ld_s_u2(rpu + 32 + u16) : make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_wg[warp][r][u16 * 2]) = g0;
                *reinterpret_cast<uint2*>(&s_wg[warp][r][32 + u16 * 2]) = g1;
                *reinterpret_cast<uint2*>(&s_wu[warp][r][u16 * 2]) = u0;
                *reinterpret_cast<uint2*>(&s_wu[warp][r][32 + u16 * 2]) = u1;
            }
        }
        cp_async_wait0();
        __syncthreads();
        int loaded_half = 2;

        float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
        float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

        for (int kt = 0; kt < n_kt; ++kt) {
            int cur = kt & 1;
            int nxt = cur ^ 1;
            if (kt + 1 < n_kt) load_sa(kt + 1, nxt);

            int w_max_plus1 = (((kt * 16 + 15) * STEP_BITS) >> 5) + 1 + row_shift;
            int need_half = (w_max_plus1 >> 5) + 1;
            if (need_half > loaded_half) {
                __syncwarp();
                int h = loaded_half;
                int dst_off = (h & 1) ? 32 : 0;
                if (aligned_u4) {
                    int pf_u4 = (h + 1) * 8 + u8;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int r = r_grp + i * 4;
                        size_t off_w = (size_t)r * W - ((r & 1) ? row_shift : 0);
                        *reinterpret_cast<uint4*>(&s_wg[warp][r][dst_off + u8 * 4]) = nxt_g.u4[i];
                        *reinterpret_cast<uint4*>(&s_wu[warp][r][dst_off + u8 * 4]) = nxt_u.u4[i];
                        nxt_g.u4[i] = (pf_u4 < W4_lim) ? ld_s_u4(reinterpret_cast<const uint4*>(gp_raw + off_w) + pf_u4) : make_uint4(0u, 0u, 0u, 0u);
                        nxt_u.u4[i] = (pf_u4 < W4_lim) ? ld_s_u4(reinterpret_cast<const uint4*>(up_raw + off_w) + pf_u4) : make_uint4(0u, 0u, 0u, 0u);
                    }
                } else {
                    const uint2* gp_base2 = reinterpret_cast<const uint2*>(gp_raw);
                    const uint2* up_base2 = reinterpret_cast<const uint2*>(up_raw);
                    int pf_u2 = (h + 1) * 16 + u16;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int r = r_lo + i * 2;
                        *reinterpret_cast<uint2*>(&s_wg[warp][r][dst_off + u16 * 2]) = nxt_g.u2[i];
                        *reinterpret_cast<uint2*>(&s_wu[warp][r][dst_off + u16 * 2]) = nxt_u.u2[i];
                        nxt_g.u2[i] = (pf_u2 < W2) ? ld_s_u2(gp_base2 + (size_t)r * W2 + pf_u2) : make_uint2(0u, 0u);
                        nxt_u.u2[i] = (pf_u2 < W2) ? ld_s_u2(up_base2 + (size_t)r * W2 + pf_u2) : make_uint2(0u, 0u);
                    }
                }
                __syncwarp();
                ++loaded_half;
            }

            if constexpr (STEP_BITS <= 8) {
                int w0 = kt * KT_WORDS + r_off;
                uint32_t rwg[RW_N], rwu[RW_N];
#pragma unroll
                for (int wi = 0; wi < RW_N; ++wi) {
                    int idx64 = (w0 + wi) & 63;
                    rwg[wi] = s_wg[warp][g][idx64];
                    rwu[wi] = s_wu[warp][g][idx64];
                }
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);
                    int bit0 = (ks << 1) * STEP_BITS;
                    int wi0 = bit0 >> 5, sh0 = bit0 & 31;
                    int bit1 = ((ks << 1) + 1) * STEP_BITS;
                    int wi1 = bit1 >> 5, sh1 = bit1 & 31;

                    uint32_t kg0 = (sh0 == 0) ? rwg[wi0] : __funnelshift_r(rwg[wi0], rwg[wi0 + 1], sh0);
                    uint32_t kg1 = (sh1 == 0) ? rwg[wi1] : __funnelshift_r(rwg[wi1], rwg[wi1 + 1], sh1);
                    uint32_t bg0 = (((((kg0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    uint32_t bg1 = (((((kg1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(dg0, dg1, dg2, dg3, a0, a1, a2, a3, bg0, bg1);

                    uint32_t ku0 = (sh0 == 0) ? rwu[wi0] : __funnelshift_r(rwu[wi0], rwu[wi0 + 1], sh0);
                    uint32_t ku1 = (sh1 == 0) ? rwu[wi1] : __funnelshift_r(rwu[wi1], rwu[wi1 + 1], sh1);
                    uint32_t bu0 = (((((ku0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    uint32_t bu1 = (((((ku1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(du0, du1, du2, du3, a0, a1, a2, a3, bu0, bu1);
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);
                    int q0 = (kt << 4) + (ks << 1);
                    int bit0 = q0 * STEP_BITS;
                    int wi0 = (bit0 >> 5) + r_off, sh0 = bit0 & 31;
                    int bit1 = (q0 + 1) * STEP_BITS;
                    int wi1 = (bit1 >> 5) + r_off, sh1 = bit1 & 31;
                    int i0a = wi0 & 63, i0b = (wi0 + 1) & 63;
                    int i1a = wi1 & 63, i1b = (wi1 + 1) & 63;

                    uint32_t kg0 = (sh0 == 0) ? s_wg[warp][g][i0a] : __funnelshift_r(s_wg[warp][g][i0a], s_wg[warp][g][i0b], sh0);
                    uint32_t kg1 = (sh1 == 0) ? s_wg[warp][g][i1a] : __funnelshift_r(s_wg[warp][g][i1a], s_wg[warp][g][i1b], sh1);
                    uint32_t bg0 = (((((kg0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    uint32_t bg1 = (((((kg1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(dg0, dg1, dg2, dg3, a0, a1, a2, a3, bg0, bg1);

                    uint32_t ku0 = (sh0 == 0) ? s_wu[warp][g][i0a] : __funnelshift_r(s_wu[warp][g][i0a], s_wu[warp][g][i0b], sh0);
                    uint32_t ku1 = (sh1 == 0) ? s_wu[warp][g][i1a] : __funnelshift_r(s_wu[warp][g][i1a], s_wu[warp][g][i1b], sh1);
                    uint32_t bu0 = (((((ku0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    uint32_t bu1 = (((((ku1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(du0, du1, du2, du3, a0, a1, a2, a3, bu0, bu1);
                }
            }
            if (kt + 1 < n_kt) {
                cp_async_wait0();
                __syncthreads();
            }
        }

        int col0 = row0_w + t * 2;
        float gs0 = g_scale[eo + col0], gs1 = g_scale[eo + col0 + 1];
        float us0 = u_scale[eo + col0], us1 = u_scale[eo + col0 + 1];
        const half* gwo0 = HAS_OUTLIERS ? (g_wout + (eo + col0) * n_out) : nullptr;
        const half* gwo1 = HAS_OUTLIERS ? (g_wout + (eo + col0 + 1) * n_out) : nullptr;
        const half* uwo0 = HAS_OUTLIERS ? (u_wout + (eo + col0) * n_out) : nullptr;
        const half* uwo1 = HAS_OUTLIERS ? (u_wout + (eo + col0 + 1) * n_out) : nullptr;

        auto emit_pair = [&](int m_idx, float vg0, float vg1, float vu0, float vu1) {
            if (m_idx >= cnt) return;
            float xs = s_xsc[m_idx], xb = s_xbias[m_idx];
            float yg0 = fmaf(vg0 * xs, gs0, xb * gs0);
            float yg1 = fmaf(vg1 * xs, gs1, xb * gs1);
            float yu0 = fmaf(vu0 * xs, us0, xb * us0);
            float yu1 = fmaf(vu1 * xs, us1, xb * us1);
            if constexpr (HAS_OUTLIERS) {
                for (int oj = 0; oj < n_out; ++oj) {
                    float xog = s_xout_g[m_idx][oj];
                    float xou = s_xout_u[m_idx][oj];
                    yg0 = fmaf(xog, __half2float(gwo0[oj]), yg0);
                    yg1 = fmaf(xog, __half2float(gwo1[oj]), yg1);
                    yu0 = fmaf(xou, __half2float(uwo0[oj]), yu0);
                    yu1 = fmaf(xou, __half2float(uwo1[oj]), yu1);
                }
            }
            half2 out2 = __floats2half2_rn(
                ds_swiglu(yg0, yu0, swiglu_limit), ds_swiglu(yg1, yu1, swiglu_limit));
            *reinterpret_cast<half2*>(mid_out + (size_t)s_slots[m_idx] * N + col0) = out2;
        };

        emit_pair(g, dg0, dg1, du0, du1);
        emit_pair(g + 8, dg2, dg3, du2, du3);
        __syncthreads();
        if (d_tile_ctr != nullptr) {
            if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
            __syncthreads();
            tidx = s_tidx;
        } else {
            tidx += (int)gridDim.x;
        }
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS, int Mode>
__global__ void __launch_bounds__((Mode == 1) ? 64 : 128, (Mode == 1) ? 10 : ((Mode == 2) ? 5 : 4)) k_jangt_down_tc(
    const half2* __restrict__ mid_h2,
    const float* __restrict__ mid_sc,
    const float* __restrict__ mid_bias,
    const half* __restrict__ mid_raw,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ d_packed,
    const float* __restrict__ d_scale,
    const int32_t* __restrict__ d_ocol,
    const half* __restrict__ d_wout,
    half* __restrict__ down_slot_out,
    int N, int K, int W, int routes, int n_out
) {
    constexpr bool IsSingle = (Mode != 0);
    constexpr int NWARPS = (Mode == 1) ? 2 : 4;
    constexpr int BN = NWARPS * 8;
    int n_grp = (Mode == 1) ? routes : ((Mode == 2) ? d_num_grps[1] : d_num_grps[0]);
    if (n_grp <= 0) return;
    int n_rb = (Mode == 1) ? (N >> 4) : (N >> 5);
    int total_tiles = n_grp * n_rb;

    extern __shared__ uint32_t s_w_dyn[];
    alignas(16) __shared__ uint32_t sA[IsSingle ? 1 : 2][IsSingle ? 1 : 16][IsSingle ? 1 : 64];
    __shared__ int32_t s_slots[IsSingle ? 1 : 16];
    __shared__ float s_xsc[IsSingle ? 1 : 16];
    __shared__ float s_xbias[IsSingle ? 1 : 16];
    __shared__ float s_xout[HAS_OUTLIERS ? (IsSingle ? 1 : 16) : 1][8];
    __shared__ int s_tidx;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int la_row = lane & 15;
    int la_half = lane >> 4;
    int rm_a = tid >> 4;
    int c16_a = tid & 15;
    int sh_t = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    int kh2 = K >> 1;
    int n_kt = K >> 7;
    int tot_u4 = W * 2;

    int tidx = 0;
    if constexpr (Mode == 1) {
        if ((int)blockIdx.x >= n_rb || (int)blockIdx.y >= routes) return;
        tidx = (int)blockIdx.y * n_rb + (int)blockIdx.x;
    } else if (!IsSingle && d_tile_ctr != nullptr) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        tidx = s_tidx;
    } else {
        tidx = (int)blockIdx.x;
    }

    while (tidx < total_tiles) {
        int grp = (Mode == 1) ? (int)blockIdx.y : (tidx / n_rb);
        int rb = (Mode == 1) ? (int)blockIdx.x : (tidx - grp * n_rb);
        int row0_w = rb * BN + warp * 8;

        int e = (Mode == 0) ? grp_exp[grp] : topk_ids[grp];
        int sl1 = (Mode == 1) ? grp : ((Mode == 2) ? grp_exp[grp] : 0);
        int cnt = IsSingle ? 1 : grp_cnt[grp];
        size_t eo = (size_t)e * N;

        if constexpr (!IsSingle) {
            if (tid < 16) {
                int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
                s_slots[tid] = sl;
                s_xsc[tid] = (tid < cnt) ? mid_sc[sl] : 0.0f;
                s_xbias[tid] = (tid < cnt) ? mid_bias[sl] : 0.0f;
            }
            __syncthreads();
        }

        if constexpr (HAS_OUTLIERS && !IsSingle) {
            for (int idx = tid; idx < cnt * n_out; idx += 128) {
                int om = idx / n_out;
                int oj = idx - om * n_out;
                int sl = s_slots[om];
                int c = d_ocol ? d_ocol[(size_t)e * n_out + oj] : -1;
                s_xout[om][oj] = (c >= 0) ? __half2float(mid_raw[(size_t)sl * K + c]) : 0.0f;
            }
        }

        auto load_sa = [&](int kt_idx, int stg) {
            if constexpr (!IsSingle) {
                cp_async16(&sA[stg][rm_a][swz_dec_a(rm_a, c16_a)],
                           reinterpret_cast<const uint4*>(mid_h2 + (size_t)s_slots[rm_a] * kh2) + kt_idx * 16 + c16_a,
                           rm_a < cnt);
                if (cnt > 8) {
                    int rb1 = rm_a + 8;
                    cp_async16(&sA[stg][rb1][swz_dec_a(rb1, c16_a)],
                               reinterpret_cast<const uint4*>(mid_h2 + (size_t)s_slots[rb1] * kh2) + kt_idx * 16 + c16_a,
                               rb1 < cnt);
                }
                cp_async_commit();
            }
        };

        if constexpr (!IsSingle) load_sa(0, 0);
        const uint4* src4 = reinterpret_cast<const uint4*>(d_packed + (eo + row0_w) * W);
        uint4* dst4 = reinterpret_cast<uint4*>(s_w_dyn) + warp * tot_u4;
        int idx = lane;
        for (; idx + 96 < tot_u4; idx += 128) {
            uint4 v0 = ld_s_u4(src4 + idx);
            uint4 v1 = ld_s_u4(src4 + idx + 32);
            uint4 v2 = ld_s_u4(src4 + idx + 64);
            uint4 v3 = ld_s_u4(src4 + idx + 96);
            dst4[idx] = v0;
            dst4[idx + 32] = v1;
            dst4[idx + 64] = v2;
            dst4[idx + 96] = v3;
        }
#pragma unroll 1
        for (; idx < tot_u4; idx += 32) {
            dst4[idx] = ld_s_u4(src4 + idx);
        }
        if constexpr (!IsSingle) {
            cp_async_wait0();
            __syncthreads();
        } else {
            __syncwarp();
        }

        const uint32_t* x_u32 = IsSingle ? reinterpret_cast<const uint32_t*>(mid_h2 + (size_t)sl1 * kh2) : nullptr;
        const uint32_t* sw_row = s_w_dyn + (warp * 8 + g) * W;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        constexpr int KT_WORDS = STEP_BITS >> 1;
        constexpr int RW_N = KT_WORDS + 1;
        for (int kt = 0; kt < n_kt; ++kt) {
            int cur = kt & 1;
            int nxt = cur ^ 1;
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) load_sa(kt + 1, nxt);
            }

            uint32_t rw[RW_N];
            const uint32_t* sw_kt = sw_row + kt * KT_WORDS;
#pragma unroll
            for (int wi = 0; wi < RW_N; ++wi) rw[wi] = sw_kt[wi];

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0, a1, a2, a3;
                if constexpr (IsSingle) {
                    int kp = kt * 64 + ks * 8;
                    a0 = (g == 0) ? __ldg(x_u32 + kp + t) : 0u;
                    a2 = (g == 0) ? __ldg(x_u32 + kp + 4 + t) : 0u;
                    a1 = 0u;
                    a3 = 0u;
                } else {
                    ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);
                }
                int bit0 = (ks << 1) * STEP_BITS;
                int wi0 = bit0 >> 5, sh0 = bit0 & 31;
                uint32_t kr0 = (sh0 == 0) ? rw[wi0] : __funnelshift_r(rw[wi0], rw[wi0 + 1], sh0);
                uint32_t b0 = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);

                int bit1 = ((ks << 1) + 1) * STEP_BITS;
                int wi1 = bit1 >> 5, sh1 = bit1 & 31;
                uint32_t kr1 = (sh1 == 0) ? rw[wi1] : __funnelshift_r(rw[wi1], rw[wi1 + 1], sh1);
                uint32_t b1 = (((((kr1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);

                mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) {
                    cp_async_wait0();
                    __syncthreads();
                }
            }
        }

        int col0 = row0_w + t * 2;
        float wsc0 = d_scale[eo + col0];
        float wsc1 = d_scale[eo + col0 + 1];
        const half* wop0 = HAS_OUTLIERS ? (d_wout + (eo + col0) * n_out) : nullptr;
        const half* wop1 = HAS_OUTLIERS ? (d_wout + (eo + col0 + 1) * n_out) : nullptr;

        auto emit_pair = [&](int m_idx, float v0, float v1) {
            if (m_idx >= cnt) return;
            int sl = IsSingle ? sl1 : s_slots[m_idx];
            float xs = IsSingle ? mid_sc[sl1] : s_xsc[m_idx];
            float xb = IsSingle ? mid_bias[sl1] : s_xbias[m_idx];
            float y0 = fmaf(v0 * xs, wsc0, xb * wsc0);
            float y1 = fmaf(v1 * xs, wsc1, xb * wsc1);
            if constexpr (HAS_OUTLIERS) {
                if constexpr (IsSingle) {
                    if (d_ocol != nullptr && n_out > 0) {
                        const int32_t* oc_e = d_ocol + (size_t)e * n_out;
                        const half* mr = mid_raw + (size_t)sl1 * K;
                        for (int oj = 0; oj < n_out; ++oj) {
                            int c = oc_e[oj];
                            float xo = (c >= 0) ? __half2float(mr[c]) : 0.0f;
                            y0 = fmaf(xo, __half2float(wop0[oj]), y0);
                            y1 = fmaf(xo, __half2float(wop1[oj]), y1);
                        }
                    }
                } else {
                    for (int oj = 0; oj < n_out; ++oj) {
                        float xo = s_xout[m_idx][oj];
                        y0 = fmaf(xo, __half2float(wop0[oj]), y0);
                        y1 = fmaf(xo, __half2float(wop1[oj]), y1);
                    }
                }
            }
            *reinterpret_cast<half2*>(down_slot_out + (size_t)sl * N + col0) = __floats2half2_rn(y0, y1);
        };

        emit_pair(g, d0, d1);
        if constexpr (Mode == 1) {
            break;
        } else if constexpr (!IsSingle) {
            emit_pair(g + 8, d2, d3);
            __syncthreads();
            if (d_tile_ctr != nullptr) {
                if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
                __syncthreads();
                tidx = s_tidx;
            } else {
                tidx += (int)gridDim.x;
            }
        } else {
            __syncwarp();
            tidx += (int)gridDim.x;
        }
    }
}

template <int BITS, int Mode>
__global__ void __launch_bounds__((Mode == 1) ? 64 : 128, (Mode == 1) ? 10 : ((Mode == 2) ? 5 : 4)) k_jangh_down_tc(
    const half2* __restrict__ mid_h2,
    const float* __restrict__ mid_sc,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ tq2_packed,
    const half* __restrict__ tq2_scales,
    half* __restrict__ down_slot_out,
    int N, int K, int routes
) {
    constexpr bool IsSingle = (Mode != 0);
    constexpr int NWARPS = (Mode == 1) ? 2 : 4;
    constexpr int NTH = NWARPS * 32;
    constexpr int BN = NWARPS * 8;
    int n_grp = (Mode == 1) ? routes : ((Mode == 2) ? d_num_grps[1] : d_num_grps[0]);
    if (n_grp <= 0) return;
    int n_rb = (Mode == 1) ? (N >> 4) : (N >> 5);
    int total_tiles = n_grp * n_rb;

    extern __shared__ uint32_t s_w_dyn[];
    alignas(16) __shared__ uint32_t sA[IsSingle ? 1 : 2][IsSingle ? 1 : 16][IsSingle ? 1 : 64];
    __shared__ uint32_t s_lut_u32[1 << (BITS * 2)];
    __shared__ int32_t s_slots[IsSingle ? 1 : 16];
    __shared__ float s_xsc[IsSingle ? 1 : 16];
    __shared__ int s_tidx;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int la_row = lane & 15;
    int la_half = lane >> 4;
    int rm_a = tid >> 4;
    int c16_a = tid & 15;
    int kh2 = K >> 1;
    int n_kt = K >> 7;
    int row_words = (K >> 5) * BITS;
    int pad = ((row_words & 7) == 0) ? 4 : 0;
    int row_stride = row_words + pad;
    int rw_u4 = row_words >> 2;
    int rs_u4 = row_stride >> 2;
    int tot_u4 = 8 * rw_u4;

    {
        constexpr int kLutSz = 1 << (BITS * 2);
        constexpr int kMask = (1 << BITS) - 1;
        for (int b = tid; b < kLutSz; b += NTH) {
            uint32_t lo = (uint32_t)jangh_level_h16<BITS>(b & kMask);
            uint32_t hi = (uint32_t)jangh_level_h16<BITS>(b >> BITS);
            s_lut_u32[b] = lo | (hi << 16);
        }
    }
    __syncthreads();

    int tidx = 0;
    if constexpr (Mode == 1) {
        if ((int)blockIdx.x >= n_rb || (int)blockIdx.y >= routes) return;
        tidx = (int)blockIdx.y * n_rb + (int)blockIdx.x;
    } else if (!IsSingle && d_tile_ctr != nullptr) {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        tidx = s_tidx;
    } else {
        tidx = (int)blockIdx.x;
    }

    while (tidx < total_tiles) {
        int grp = (Mode == 1) ? (int)blockIdx.y : (tidx / n_rb);
        int rb = (Mode == 1) ? (int)blockIdx.x : (tidx - grp * n_rb);
        int row0_w = rb * BN + warp * 8;

        int e = (Mode == 0) ? grp_exp[grp] : topk_ids[grp];
        int sl1 = (Mode == 1) ? grp : ((Mode == 2) ? grp_exp[grp] : 0);
        int cnt = IsSingle ? 1 : grp_cnt[grp];
        size_t eo = (size_t)e * N;

        if constexpr (!IsSingle) {
            if (tid < 16) {
                int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
                s_slots[tid] = sl;
                s_xsc[tid] = (tid < cnt) ? mid_sc[sl] : 0.0f;
            }
            __syncthreads();
        }

        auto load_sa = [&](int kt_idx, int stg) {
            if constexpr (!IsSingle) {
                cp_async16(&sA[stg][rm_a][swz_dec_a(rm_a, c16_a)],
                           reinterpret_cast<const uint4*>(mid_h2 + (size_t)s_slots[rm_a] * kh2) + kt_idx * 16 + c16_a,
                           rm_a < cnt);
                if (cnt > 8) {
                    int rb1 = rm_a + 8;
                    cp_async16(&sA[stg][rb1][swz_dec_a(rb1, c16_a)],
                               reinterpret_cast<const uint4*>(mid_h2 + (size_t)s_slots[rb1] * kh2) + kt_idx * 16 + c16_a,
                               rb1 < cnt);
                }
                cp_async_commit();
            }
        };

        if constexpr (!IsSingle) load_sa(0, 0);
        const uint4* src4 = reinterpret_cast<const uint4*>(tq2_packed + (eo + row0_w) * row_words);
        uint4* dst4 = reinterpret_cast<uint4*>(s_w_dyn) + warp * (8 * rs_u4);
        if (pad == 0) {
            int idx = lane;
            for (; idx + 96 < tot_u4; idx += 128) {
                uint4 v0 = ld_s_u4(src4 + idx);
                uint4 v1 = ld_s_u4(src4 + idx + 32);
                uint4 v2 = ld_s_u4(src4 + idx + 64);
                uint4 v3 = ld_s_u4(src4 + idx + 96);
                dst4[idx] = v0;
                dst4[idx + 32] = v1;
                dst4[idx + 64] = v2;
                dst4[idx + 96] = v3;
            }
#pragma unroll 1
            for (; idx < tot_u4; idx += 32) {
                dst4[idx] = ld_s_u4(src4 + idx);
            }
        } else {
            int idx = lane;
            for (; idx + 96 < tot_u4; idx += 128) {
                uint4 v0 = ld_s_u4(src4 + idx);
                uint4 v1 = ld_s_u4(src4 + idx + 32);
                uint4 v2 = ld_s_u4(src4 + idx + 64);
                uint4 v3 = ld_s_u4(src4 + idx + 96);
                int r0 = idx / rw_u4, c0 = idx - r0 * rw_u4;
                int r1 = (idx + 32) / rw_u4, c1 = (idx + 32) - r1 * rw_u4;
                int r2 = (idx + 64) / rw_u4, c2 = (idx + 64) - r2 * rw_u4;
                int r3 = (idx + 96) / rw_u4, c3 = (idx + 96) - r3 * rw_u4;
                dst4[r0 * rs_u4 + c0] = v0;
                dst4[r1 * rs_u4 + c1] = v1;
                dst4[r2 * rs_u4 + c2] = v2;
                dst4[r3 * rs_u4 + c3] = v3;
            }
#pragma unroll 1
            for (; idx < tot_u4; idx += 32) {
                int r = idx / rw_u4;
                int c = idx - r * rw_u4;
                dst4[r * rs_u4 + c] = ld_s_u4(src4 + idx);
            }
        }
        if constexpr (!IsSingle) {
            cp_async_wait0();
            __syncthreads();
        } else {
            __syncwarp();
        }

        const uint32_t* x_u32 = IsSingle ? reinterpret_cast<const uint32_t*>(mid_h2 + (size_t)sl1 * kh2) : nullptr;
        const uint32_t* sw_row = s_w_dyn + (warp * 8 + g) * row_stride;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int kt = 0; kt < n_kt; ++kt) {
            int cur = kt & 1;
            int nxt = cur ^ 1;
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) load_sa(kt + 1, nxt);
            }

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0, a1, a2, a3;
                if constexpr (IsSingle) {
                    int kp = kt * 64 + ks * 8;
                    a0 = (g == 0) ? __ldg(x_u32 + kp + t) : 0u;
                    a2 = (g == 0) ? __ldg(x_u32 + kp + 4 + t) : 0u;
                    a1 = 0u;
                    a3 = 0u;
                } else {
                    ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);
                }
                uint32_t b0, b1;
                if constexpr (BITS == 2) {
                    uint32_t w = sw_row[kt * 8 + ks];
                    b0 = s_lut_u32[(w >> (t * 4)) & 0xFu];
                    b1 = s_lut_u32[(w >> (16 + t * 4)) & 0xFu];
                } else if constexpr (BITS == 3) {
                    int bit0 = ((kt << 7) + (ks << 4) + (t << 1)) * 3;
                    int wi0 = bit0 >> 5, sh0 = bit0 & 31;
                    uint32_t q0 = (sh0 <= 26)
                        ? ((sw_row[wi0] >> sh0) & 63u)
                        : (__funnelshift_r(sw_row[wi0], sw_row[wi0 + 1], sh0) & 63u);
                    int bit1 = bit0 + 24;
                    int wi1 = bit1 >> 5, sh1 = bit1 & 31;
                    uint32_t q1 = (sh1 <= 26)
                        ? ((sw_row[wi1] >> sh1) & 63u)
                        : (__funnelshift_r(sw_row[wi1], sw_row[wi1 + 1], sh1) & 63u);
                    b0 = s_lut_u32[q0];
                    b1 = s_lut_u32[q1];
                } else {
                    int wi = (kt * 8 + ks) * 2;
                    b0 = s_lut_u32[(sw_row[wi + 0] >> (t * 8)) & 0xFFu];
                    b1 = s_lut_u32[(sw_row[wi + 1] >> (t * 8)) & 0xFFu];
                }
                mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if constexpr (!IsSingle) {
                if (kt + 1 < n_kt) {
                    cp_async_wait0();
                    __syncthreads();
                }
            }
        }

        int col0 = row0_w + t * 2;
        float wsc0 = __half2float(__ldg(tq2_scales + eo + col0));
        float wsc1 = __half2float(__ldg(tq2_scales + eo + col0 + 1));

        auto emit_pair = [&](int m_idx, float v0, float v1) {
            if (m_idx >= cnt) return;
            int sl = IsSingle ? sl1 : s_slots[m_idx];
            float xs = IsSingle ? mid_sc[sl1] : s_xsc[m_idx];
            *reinterpret_cast<half2*>(down_slot_out + (size_t)sl * N + col0) =
                __floats2half2_rn(v0 * xs * wsc0, v1 * xs * wsc1);
        };

        emit_pair(g, d0, d1);
        if constexpr (Mode == 1) {
            break;
        } else if constexpr (!IsSingle) {
            emit_pair(g + 8, d2, d3);
            __syncthreads();
            if (d_tile_ctr != nullptr) {
                if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
                __syncthreads();
                tidx = s_tidx;
            } else {
                tidx += (int)gridDim.x;
            }
        } else {
            __syncwarp();
            tidx += (int)gridDim.x;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_moe_combine_f16(
    const half* __restrict__ slot_out,
    const int32_t* __restrict__ inv_sorted_pos,
    const float* __restrict__ topk_wts,
    const half* __restrict__ shared_out,
    half* __restrict__ y_out,
    int M, int H, int topk
) {
    int m = blockIdx.y;
    int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    int H8 = H >> 3;
    if (m >= M || d8 >= H8) return;
    int d = d8 << 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if (shared_out) {
        uint4 yv = __ldg(reinterpret_cast<const uint4*>(shared_out + (size_t)m * H + d));
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&yv.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&yv.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&yv.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&yv.w));
        a0 = f0.x; a1 = f0.y; a2 = f1.x; a3 = f1.y;
        a4 = f2.x; a5 = f2.y; a6 = f3.x; a7 = f3.y;
    }
    for (int k = 0; k < topk; ++k) {
        float w = topk_wts[m * topk + k];
        int r = m * topk + k;
        int sp = inv_sorted_pos ? inv_sorted_pos[r] : r;
        uint4 sv = __ldg(reinterpret_cast<const uint4*>(slot_out + (size_t)sp * H + d));
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
        a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
        a2 = fmaf(w, f1.x, a2); a3 = fmaf(w, f1.y, a3);
        a4 = fmaf(w, f2.x, a4); a5 = fmaf(w, f2.y, a5);
        a6 = fmaf(w, f3.x, a6); a7 = fmaf(w, f3.y, a7);
    }
    half2 b0 = __floats2half2_rn(a0, a1);
    half2 b1 = __floats2half2_rn(a2, a3);
    half2 b2 = __floats2half2_rn(a4, a5);
    half2 b3 = __floats2half2_rn(a6, a7);
    uint4 out4;
    out4.x = *reinterpret_cast<const uint32_t*>(&b0);
    out4.y = *reinterpret_cast<const uint32_t*>(&b1);
    out4.z = *reinterpret_cast<const uint32_t*>(&b2);
    out4.w = *reinterpret_cast<const uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(y_out + (size_t)m * H + d) = out4;
}

__global__ void __launch_bounds__(256, 1) k_pf_sort_and_tile(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ exp_offs,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ inv_sorted_pos,
    int32_t* __restrict__ tile_meta,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    int routes, int E, int BM, int BN_blocks
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_off[385];
    __shared__ int32_t s_toff[385];

    for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        int e = topk_ids[r];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        int nt = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            s_off[e] = sum;
            exp_offs[e] = sum;
            s_cnt[e] = sum;
            s_toff[e] = nt;
            sum += c;
            if (c > 0) nt += ((c + BM - 1) / BM) * BN_blocks;
        }
        s_off[E] = sum;
        exp_offs[E] = sum;
        s_toff[E] = nt;
        d_num_tiles[0] = nt;
        d_tile_ctr[0] = 0;
    }
    __syncthreads();

    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    for (int e = warp; e < E; e += 8) {
        int st = s_off[e];
        int cnt = s_off[e + 1] - st;
        if (cnt <= 0) continue;
        int tbase = s_toff[e];
        for (int off = 0; off < cnt; off += BM) {
            int c = min(BM, cnt - off);
            for (int nb = lane; nb < BN_blocks; nb += 32) {
                tm4[tbase + nb] = make_int4(e, st + off, c, nb);
            }
            tbase += BN_blocks;
        }
    }

    for (int r = tid; r < routes; r += 256) {
        int e = topk_ids[r];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&s_cnt[e], 1);
            sorted_slots[pos] = r;
            inv_sorted_pos[r] = pos;
        }
    }
}

__global__ void __launch_bounds__(256, 1) k_pf_build_tiles_down(
    const int32_t* __restrict__ exp_offs,
    int32_t* __restrict__ tile_meta,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    int E, int BM, int BN_blocks
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    __shared__ int32_t s_off[385];
    __shared__ int32_t s_toff[385];

    for (int i = tid; i <= E; i += 256) s_off[i] = exp_offs[i];
    __syncthreads();

    if (tid == 0) {
        int nt = 0;
        for (int i = 0; i < E; ++i) {
            s_toff[i] = nt;
            int c = s_off[i + 1] - s_off[i];
            if (c > 0) nt += ((c + BM - 1) / BM) * BN_blocks;
        }
        s_toff[E] = nt;
        d_num_tiles[0] = nt;
        d_tile_ctr[0] = 0;
    }
    __syncthreads();

    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    for (int e = warp; e < E; e += 8) {
        int st = s_off[e];
        int cnt = s_off[e + 1] - st;
        if (cnt <= 0) continue;
        int tbase = s_toff[e];
        for (int off = 0; off < cnt; off += BM) {
            int c = min(BM, cnt - off);
            for (int nb = lane; nb < BN_blocks; nb += 32) {
                tm4[tbase + nb] = make_int4(e, st + off, c, nb);
            }
            tbase += BN_blocks;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_pf_prep_jangt_fp8(
    const half* __restrict__ x,
    const float* __restrict__ su,
    const float* __restrict__ cs,
    const int32_t* __restrict__ ocol,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ sorted_slots,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int K, int out_rows, int n_out, int topk, bool per_sorted_route, bool x_is_sorted_in
) {
    int row = blockIdx.x;
    if (row >= out_rows) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_blk128 = K >> 7;

    int sl = per_sorted_route ? sorted_slots[row] : row;
    int e = (per_sorted_route && topk_ids) ? topk_ids[sl] : 0;

    __shared__ alignas(16) float s_rot[5120];
    __shared__ int32_t s_oc[16];
    __shared__ float s_wmax[8];
    if (tid < 16) {
        s_oc[tid] = (n_out > 0 && ocol && tid < n_out) ? ocol[(size_t)e * n_out + tid] : -1;
    }
    __syncthreads();

    int src_row = x_is_sorted_in ? row : (per_sorted_route ? (sl / topk) : sl);
    const half* xr = x + (size_t)src_row * K;
    const float* csr = (cs != nullptr) ? (cs + (size_t)e * K) : nullptr;
    float local_max = 0.0f;

    for (int blk = warp; blk < n_blk128; blk += 8) {
        int i0 = (blk << 7) + (lane << 2);
        uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
        float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
        float4 s4 = *reinterpret_cast<const float4*>(su + i0);
        if (csr) {
            float4 c4 = *reinterpret_cast<const float4*>(csr + i0);
            s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
        }
        if (n_out > 0) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j >= n_out) break;
                int c = s_oc[j];
                if (c >= i0 && c < i0 + 4) {
                    int off = c - i0;
                    if (off == 0) s4.x = 0.0f;
                    else if (off == 1) s4.y = 0.0f;
                    else if (off == 2) s4.z = 0.0f;
                    else s4.w = 0.0f;
                }
            }
        }
        v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
        warp_fwht128(v0, v1, v2, v3);
        s_rot[i0 + 0] = v0; s_rot[i0 + 1] = v1; s_rot[i0 + 2] = v2; s_rot[i0 + 3] = v3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
            s_wmax[0] = sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    float inv_sc = 1.0f / s_wmax[0];
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + (size_t)row * K);
    int k4 = K >> 2;
    for (int i = tid; i < k4; i += 256) {
        float4 sv = *reinterpret_cast<const float4*>(&s_rot[i << 2]);
        __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(sv.x * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.y * inv_sc, -448.0f), 448.0f)));
        __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(sv.z * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.w * inv_sc, -448.0f), 448.0f)));
        dst4[i] = (uint32_t)p0.__x | ((uint32_t)p1.__x << 16);
    }
}

template <int MAX_BLK>
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangt_fp8_fast(
    const half* __restrict__ mid_sorted,
    const float* __restrict__ su,
    const float* __restrict__ cs,
    const int32_t* __restrict__ ocol,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ sorted_slots,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int K, int routes, int n_out
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = (int)blockIdx.x * 8 + warp;
    if (row >= routes) return;

    int n_blk128 = K >> 7;
    int e = (cs || (n_out > 0 && ocol)) ? topk_ids[sorted_slots[row]] : 0;
    const half* xr = mid_sorted + (size_t)row * K;
    const float* csr = cs ? (cs + (size_t)e * K) : nullptr;

    int32_t oc_reg[8];
    if (n_out > 0 && ocol) {
        const int32_t* ocp = ocol + (size_t)e * n_out;
#pragma unroll
        for (int j = 0; j < 8; ++j) oc_reg[j] = (j < n_out) ? __ldg(ocp + j) : -1;
    }

    float r0[MAX_BLK], r1[MAX_BLK], r2[MAX_BLK], r3[MAX_BLK];
    float amax = 0.0f;
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk128) {
            int i0 = (blk << 7) + (lane << 2);
            uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
            float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
            if (csr) {
                float4 c4 = __ldg(reinterpret_cast<const float4*>(csr + i0));
                s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
            }
            if (n_out > 0 && ocol) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j >= n_out) break;
                    int c = oc_reg[j];
                    if (c >= i0 && c < i0 + 4) {
                        int off = c - i0;
                        if (off == 0) s4.x = 0.0f;
                        else if (off == 1) s4.y = 0.0f;
                        else if (off == 2) s4.z = 0.0f;
                        else s4.w = 0.0f;
                    }
                }
            }
            v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
            warp_fwht128(v0, v1, v2, v3);
            r0[blk] = v0; r1[blk] = v1; r2[blk] = v2; r3[blk] = v3;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        }
    }
    amax = warp_max(amax);
    float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
    if (lane == 0) out_sc[row] = sc;
    float inv_sc = 1.0f / sc;

    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + (size_t)row * K);
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk128) {
            __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(r0[blk] * inv_sc, -448.0f), 448.0f),
                                           fminf(fmaxf(r1[blk] * inv_sc, -448.0f), 448.0f)));
            __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(r2[blk] * inv_sc, -448.0f), 448.0f),
                                           fminf(fmaxf(r3[blk] * inv_sc, -448.0f), 448.0f)));
            dst4[(blk << 5) + lane] = (uint32_t)p0.__x | ((uint32_t)p1.__x << 16);
        }
    }
}

template <int MAX_BLK>
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangh_fp8_fast(
    const half* __restrict__ mid_sorted,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int K, int routes
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = (int)blockIdx.x * 8 + warp;
    if (row >= routes) return;

    int n_blk32 = K >> 5;
    const half* xr = mid_sorted + (size_t)row * K;
    float rv[MAX_BLK];
    float amax = 0.0f;
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk32) {
            float v = warp_fwht32(__half2float(__ldg(xr + (blk << 5) + lane)));
            rv[blk] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }
    amax = warp_max(amax);
    float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
    if (lane == 0) out_sc[row] = sc;
    float inv_sc = 1.0f / sc;

    uint8_t* dst = out_fp8 + (size_t)row * K;
#pragma unroll
    for (int blk = 0; blk < MAX_BLK; ++blk) {
        if (blk < n_blk32) {
            __nv_fp8_e4m3 q(fminf(fmaxf(rv[blk] * inv_sc, -448.0f), 448.0f));
            dst[(blk << 5) + lane] = q.__x;
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_pf_prep_jangh_fp8(
    const half* __restrict__ mid_sorted,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int K, int routes
) {
    int row = blockIdx.x;
    if (row >= routes) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_blk32 = K >> 5;

    __shared__ alignas(16) float s_rot[2304];
    __shared__ float s_wmax[8];
    const half* xr = mid_sorted + (size_t)row * K;
    float local_max = 0.0f;
    for (int blk = warp; blk < n_blk32; blk += 8) {
        int idx = (blk << 5) + lane;
        float v = warp_fwht32(__half2float(xr[idx]));
        s_rot[idx] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
            s_wmax[0] = sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();
    float inv_sc = 1.0f / s_wmax[0];
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + (size_t)row * K);
    int k4 = K >> 2;
    for (int i = tid; i < k4; i += 256) {
        float4 sv = *reinterpret_cast<const float4*>(&s_rot[i << 2]);
        __nv_fp8x2_e4m3 p0(make_float2(fminf(fmaxf(sv.x * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.y * inv_sc, -448.0f), 448.0f)));
        __nv_fp8x2_e4m3 p1(make_float2(fminf(fmaxf(sv.z * inv_sc, -448.0f), 448.0f),
                                       fminf(fmaxf(sv.w * inv_sc, -448.0f), 448.0f)));
        dst4[i] = (uint32_t)p0.__x | ((uint32_t)p1.__x << 16);
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode, int BM>
__global__ void __launch_bounds__(256, 2) k_jangt_pf_e4m3_tc(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    const half* __restrict__ x_raw,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ w0_packed,
    const float* __restrict__ w0_scale,
    const int32_t* __restrict__ w0_ocol,
    const half* __restrict__ w0_wout,
    const uint32_t* __restrict__ w1_packed,
    const float* __restrict__ w1_scale,
    const int32_t* __restrict__ w1_ocol,
    const half* __restrict__ w1_wout,
    half* __restrict__ out_f16,
    half2 h_inv_sc,
    half2 h_bias_sc,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_is_sorted_route
) {
    constexpr int BN = PairMode ? 64 : 128;
    constexpr int BK = 64;
    constexpr int RH_ITERS = BM / 64;
    constexpr int M_ITERS = BM / 64;
    constexpr int WN_COLS = PairMode ? 32 : 64;
    constexpr int WN_N8 = PairMode ? 4 : 8;
    constexpr int QW_ROWS = PairMode ? 2 : 4;
    constexpr int NW = (STEP_BITS >> 2) + 1;

    __shared__ alignas(16) uint8_t s_x[2][BM][BK];
    __shared__ alignas(16) uint8_t s_w[2][BN][BK];
    __shared__ int32_t s_slot[BM];
    __shared__ int32_t s_xrow[BM];
    __shared__ float s_xsc[BM];
    __shared__ int32_t s_oc0[16];
    __shared__ int32_t s_oc1[16];
    __shared__ int s_has_oc0;
    __shared__ int s_has_oc1;
    __shared__ int4 s_meta;

    int ntiles = *d_num_tiles;
    if (ntiles == 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = warp >> 1;
    int wn = warp & 1;
    int g = lane >> 2;
    int t = lane & 3;
    int la_row = lane & 15;
    int la_half = lane >> 4;
    int lb_row = lane & 7;
    int lb_half = (lane >> 3) & 1;
    int lb_pair = lane >> 4;

    int qw = tid >> 3;
    int ql = tid & 7;
    int qw_base = (qw & 3) << 3;
    int rel_bit = ql * STEP_BITS;
    int rel_wi = rel_bit >> 5;
    int sh = rel_bit & 31;
    int c16_ql = ql >> 1;
    int sub_ql = ql & 1;

    auto load_x_tile = [&](int stage, int k0, int cnt) {
        int r0 = tid >> 2;
        int c16 = tid & 3;
#pragma unroll
        for (int rh = 0; rh < RH_ITERS; ++rh) {
            int r = r0 + rh * 64;
            bool valid = (r < cnt);
            int xr = valid ? s_xrow[r] : 0;
            const void* src = x_fp8 + (size_t)xr * K + k0 + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        cp_async_commit();
    };

    auto prefetch_w_tile = [&](const uint32_t* w_packed, int e, int col0, int k0, uint32_t pw[QW_ROWS]) {
        int w0_idx = ((k0 >> 3) * STEP_BITS) >> 5;
        bool ld = (ql < NW && w0_idx + ql < W);
        int r0 = qw * QW_ROWS;
        size_t er0 = (size_t)e * N + col0 + r0;
#pragma unroll
        for (int j = 0; j < QW_ROWS; ++j) {
            pw[j] = (col0 + r0 + j < N && ld) ? ld_s_u32(w_packed + (er0 + j) * W + w0_idx + ql) : 0u;
        }
    };

    auto finish_w_row = [&](int wstage, int col0, int j, uint32_t mw_j) {
        int rr = qw * QW_ROWS + j;
        uint32_t p0 = __shfl_sync(0xffffffffu, mw_j, qw_base + rel_wi);
        uint32_t p1 = __shfl_sync(0xffffffffu, mw_j, qw_base + ((rel_wi + 1) & 7));
        if (col0 + rr < N) {
            uint32_t bits = (sh == 0) ? p0 : __funnelshift_r(p0, p1, sh);
            half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>(bits & 0xFFFu), h_inv_sc, h_bias_sc);
            half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH1) & 0xFFFu), h_inv_sc, h_bias_sc);
            half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH2) & 0xFFFu), h_inv_sc, h_bias_sc);
            half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH3) & 0xFFFu), h_inv_sc, h_bias_sc);
            uint32_t qa = cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v0)) |
                          (cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v1)) << 16);
            uint32_t qb = cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v2)) |
                          (cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v3)) << 16);
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(qa, qb);
        } else {
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(0u, 0u);
        }
    };

    auto mma_ks = [&](int xstage, int wstage, int ks, int cnt, float acc[M_ITERS][WN_N8][4]) {
        uint32_t a0_0, a0_1, a0_2, a0_3;
        int ar0 = wm * 16 + la_row;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[xstage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
        bool do_m1 = false;
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        if constexpr (M_ITERS > 1) {
            do_m1 = (64 + wm * 16 < cnt);
            if (do_m1) {
                int ar1 = ar0 + 64;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[xstage][ar1][swz64_u4(ar1, ks * 2 + la_half) * 16]);
            }
        }
        constexpr int N_PAIRS = WN_N8 / 2;
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[wstage][br][swz64_u4(br, ks * 2 + lb_half) * 16]);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                              a0_0, a0_1, a0_2, a0_3, b0, b1);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                              a0_0, a0_1, a0_2, a0_3, b2, b3);
            if constexpr (M_ITERS > 1) {
                if (do_m1) {
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                      a1_0, a1_1, a1_2, a1_3, b0, b1);
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                      a1_0, a1_1, a1_2, a1_3, b2, b3);
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(d_tile_ctr, 1);
            if (ti < ntiles) {
                s_meta = reinterpret_cast<const int4*>(tile_meta)[ti];
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        int e = s_meta.x;
        if (e < 0) break;
        int start = s_meta.y;
        int cnt = s_meta.z;
        int col0 = s_meta.w * BN;

        if (tid < BM) {
            int sl = (tid < cnt) ? sorted_slots[start + tid] : 0;
            s_slot[tid] = sl;
            int xr = x_is_sorted_route ? (start + tid) : (sl / topk);
            s_xrow[tid] = xr;
            s_xsc[tid] = (tid < cnt) ? x_sc[xr] : 0.0f;
        }
        if (tid == 0) {
            int h0 = 0, h1 = 0;
            if (n_out > 0 && w0_ocol) {
                const int32_t* p0 = w0_ocol + (size_t)e * n_out;
                for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                    int v = p0[oj];
                    s_oc0[oj] = v;
                    if (v >= 0) h0 = 1;
                }
            }
            if constexpr (PairMode) {
                if (n_out > 0 && w1_ocol) {
                    const int32_t* p1 = w1_ocol + (size_t)e * n_out;
                    for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                        int v = p1[oj];
                        s_oc1[oj] = v;
                        if (v >= 0) h1 = 1;
                    }
                }
            }
            s_has_oc0 = h0;
            s_has_oc1 = h1;
        }
        __syncthreads();

        float acc0[M_ITERS][WN_N8][4];
        float acc1[M_ITERS][WN_N8][4];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc0[mi][ni][q] = 0.0f;
                    if constexpr (PairMode) acc1[mi][ni][q] = 0.0f;
                }
            }
        }

        load_x_tile(0, 0, cnt);
        uint32_t pw[QW_ROWS];
        prefetch_w_tile(w0_packed, e, col0, 0, pw);
#pragma unroll
        for (int j = 0; j < QW_ROWS; ++j) finish_w_row(0, col0, j, pw[j]);
        cp_async_wait0();
        __syncthreads();

        bool do_wm = (wm * 16 < cnt);
        if constexpr (PairMode) {
            int xstage = 0;
            for (int k0 = 0; k0 < K; k0 += BK) {
                bool has_next = (k0 + BK < K);
                if (has_next) load_x_tile(xstage ^ 1, k0 + BK, cnt);
                prefetch_w_tile(w1_packed, e, col0, k0, pw);
                if (do_wm) mma_ks(xstage, 0, 0, cnt, acc0);
                finish_w_row(1, col0, 0, pw[0]);
                if (do_wm) mma_ks(xstage, 0, 1, cnt, acc0);
                finish_w_row(1, col0, 1, pw[1]);
                __syncthreads();

                if (has_next) prefetch_w_tile(w0_packed, e, col0, k0 + BK, pw);
                if (do_wm) mma_ks(xstage, 1, 0, cnt, acc1);
                if (has_next) finish_w_row(0, col0, 0, pw[0]);
                if (do_wm) mma_ks(xstage, 1, 1, cnt, acc1);
                if (has_next) {
                    finish_w_row(0, col0, 1, pw[1]);
                    cp_async_wait0();
                    __syncthreads();
                    xstage ^= 1;
                }
            }
        } else {
            int stage = 0;
            for (int k0 = 0; k0 < K; k0 += BK) {
                bool has_next = (k0 + BK < K);
                if (has_next) {
                    load_x_tile(stage ^ 1, k0 + BK, cnt);
                    prefetch_w_tile(w0_packed, e, col0, k0 + BK, pw);
                }
                if (do_wm) mma_ks(stage, stage, 0, cnt, acc0);
                if (has_next) {
                    finish_w_row(stage ^ 1, col0, 0, pw[0]);
                    finish_w_row(stage ^ 1, col0, 1, pw[1]);
                }
                if (do_wm) mma_ks(stage, stage, 1, cnt, acc0);
                if (has_next) {
                    finish_w_row(stage ^ 1, col0, 2, pw[2]);
                    finish_w_row(stage ^ 1, col0, 3, pw[3]);
                    cp_async_wait0();
                    __syncthreads();
                    stage ^= 1;
                }
            }
        }

        const float* sc0_e = w0_scale + (size_t)e * N;
        const float* sc1_e = PairMode ? (w1_scale + (size_t)e * N) : nullptr;
        bool has_oc0 = (s_has_oc0 != 0);
        bool has_oc1 = PairMode && (s_has_oc1 != 0);

#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            int r_base = mi * 64 + wm * 16;
            if (r_base >= cnt) continue;
            int r0 = r_base + g;
            int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
                int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                if (c_base + 1 >= N) continue;
                auto finalize_pair = [&](int rm, float a00, float a01, float a10, float a11) {
                    if (rm >= cnt) return;
                    float xscale = s_xsc[rm] * kInvFp8WeightScale;
                    float g0 = a00 * sc0_e[c_base + 0] * xscale;
                    float g1 = a01 * sc0_e[c_base + 1] * xscale;
                    if (has_oc0) {
                        int raw_r = PairMode ? (s_slot[rm] / topk) : (start + rm);
                        size_t er0 = (size_t)e * N + c_base;
                        for (int oj = 0; oj < n_out; ++oj) {
                            int oc = s_oc0[oj];
                            if (oc >= 0) {
                                float xv = __half2float(x_raw[(size_t)raw_r * K + oc]);
                                g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), g0);
                                g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), g1);
                            }
                        }
                    }
                    half2 out2;
                    if constexpr (PairMode) {
                        float u0 = a10 * sc1_e[c_base + 0] * xscale;
                        float u1 = a11 * sc1_e[c_base + 1] * xscale;
                        if (has_oc1) {
                            int raw_r = s_slot[rm] / topk;
                            size_t er0 = (size_t)e * N + c_base;
                            for (int oj = 0; oj < n_out; ++oj) {
                                int oc = s_oc1[oj];
                                if (oc >= 0) {
                                    float xv = __half2float(x_raw[(size_t)raw_r * K + oc]);
                                    u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * n_out + oj]), u0);
                                    u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * n_out + oj]), u1);
                                }
                            }
                        }
                        out2 = __floats2half2_rn(ds_swiglu(g0, u0, swiglu_limit), ds_swiglu(g1, u1, swiglu_limit));
                    } else {
                        out2 = __floats2half2_rn(g0, g1);
                    }
                    *reinterpret_cast<half2*>(&out_f16[(size_t)(start + rm) * N + c_base]) = out2;
                };
                finalize_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1],
                              PairMode ? acc1[mi][ni][0] : 0.0f, PairMode ? acc1[mi][ni][1] : 0.0f);
                finalize_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3],
                              PairMode ? acc1[mi][ni][2] : 0.0f, PairMode ? acc1[mi][ni][3] : 0.0f);
            }
        }
        __syncthreads();
    }
}

template <int BITS, int BM>
__global__ void __launch_bounds__(256, 2) k_jangh_pf_e4m3_tc(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ tq2_packed,
    const half* __restrict__ tq2_scales,
    half* __restrict__ out_f16,
    int N, int K
) {
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int RH_ITERS = BM / 64;
    constexpr int M_ITERS = BM / 64;
    constexpr int NW = 2 * BITS;

    __shared__ alignas(16) uint8_t s_x[2][BM][BK];
    __shared__ alignas(16) uint8_t s_w[2][BN][BK];
    __shared__ float s_xsc[BM];
    __shared__ int4 s_meta;

    int ntiles = *d_num_tiles;
    if (ntiles == 0) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = warp >> 1;
    int wn = warp & 1;
    int g = lane >> 2;
    int t = lane & 3;
    int la_row = lane & 15;
    int la_half = lane >> 4;
    int lb_row = lane & 7;
    int lb_half = (lane >> 3) & 1;
    int lb_pair = lane >> 4;

    int qw = tid >> 3;
    int ql = tid & 7;
    int qw_base = (qw & 3) << 3;
    int c16_ql = ql >> 1;
    int sub_ql = ql & 1;
    int row_words = (K >> 5) * BITS;

    uint32_t lut_u8 = 0u;
    if (lane < (1 << BITS)) {
        double half_v = 0.5 * (double)((1 << BITS) - 1);
        double u = (double)lane - half_v;
        double a = (BITS == 2) ? 0.8929999999999999 : ((BITS == 3) ? 0.47124999999999995 : 0.2405);
        double b = (BITS == 2) ? 0.05065 : ((BITS == 3) ? 0.011599999999999997 : 0.002100000000000002);
        lut_u8 = (uint32_t)f32_to_fp8_u8((float)(u * (a + b * u * u)) * kFp8WeightScale);
    }
    auto b_at = [&](int idx) -> uint32_t { return __shfl_sync(0xffffffffu, lut_u8, idx); };
    uint32_t lut0 = b_at(0) | (b_at(1) << 8) | (b_at(2) << 16) | (b_at(3) << 24);
    uint32_t lut1 = (BITS >= 3) ? (b_at(4) | (b_at(5) << 8) | (b_at(6) << 16) | (b_at(7) << 24)) : 0u;
    uint32_t lut2 = (BITS == 4) ? (b_at(8) | (b_at(9) << 8) | (b_at(10) << 16) | (b_at(11) << 24)) : 0u;
    uint32_t lut3 = (BITS == 4) ? (b_at(12) | (b_at(13) << 8) | (b_at(14) << 16) | (b_at(15) << 24)) : 0u;

    auto decode4_fp8 = [&](uint32_t c) -> uint32_t {
        if constexpr (BITS == 2) {
            uint32_t sel = (c & 3u) | ((c & 12u) << 2) | ((c & 48u) << 4) | ((c & 192u) << 6);
            return prmt_b32(lut0, 0u, sel);
        } else if constexpr (BITS == 3) {
            uint32_t sel = (c & 7u) | ((c & 56u) << 1) | ((c & 448u) << 2) | ((c & 3584u) << 3);
            return prmt_b32(lut0, lut1, sel);
        } else {
            uint32_t sel7 = c & 0x7777u;
            uint32_t lo = prmt_b32(lut0, lut1, sel7);
            uint32_t hi = prmt_b32(lut2, lut3, sel7);
            uint32_t s = c & 0x8888u;
            uint32_t m = (((s & 0x0008u) >> 3) | ((s & 0x0080u) << 1) |
                          ((s & 0x0800u) << 5) | ((s & 0x8000u) << 9)) * 255u;
            return (lo & ~m) | (hi & m);
        }
    };

    auto load_x_tile = [&](int stage, int start, int k0, int cnt) {
        int r0 = tid >> 2;
        int c16 = tid & 3;
#pragma unroll
        for (int rh = 0; rh < RH_ITERS; ++rh) {
            int r = r0 + rh * 64;
            bool valid = (r < cnt);
            const void* src = x_fp8 + (size_t)(start + (valid ? r : 0)) * K + k0 + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        cp_async_commit();
    };

    int rel_bit = ql * (8 * BITS);
    int rel_wi = rel_bit >> 5;
    int sh = rel_bit & 31;

    auto prefetch_w_tile = [&](int e, int col0, int k0, uint32_t pw[4]) {
        int w0_idx = (k0 >> 5) * BITS;
        int r0 = qw * 4;
        size_t er0 = (size_t)e * N + col0 + r0;
        if constexpr (BITS == 4) {
            int ld_j = ql >> 1;
            int ld_h = ql & 1;
            uint4 u = (col0 + r0 + ld_j < N)
                ? ld_s_u4(tq2_packed + (er0 + ld_j) * row_words + w0_idx + ld_h * 4)
                : make_uint4(0u, 0u, 0u, 0u);
            pw[0] = u.x;
            pw[1] = u.y;
            pw[2] = u.z;
            pw[3] = u.w;
        } else {
            bool ld = (ql < NW);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pw[j] = (col0 + r0 + j < N && ld) ? ld_s_u32(tq2_packed + (er0 + j) * row_words + w0_idx + ql) : 0u;
            }
        }
    };

    auto finish_w_row = [&](int wstage, int col0, int j, const uint32_t pw[4]) {
        int rr = qw * 4 + j;
        uint32_t bits;
        if constexpr (BITS == 4) {
            int src = qw_base + j * 2 + (ql >> 2);
            uint32_t v0 = __shfl_sync(0xffffffffu, pw[0], src);
            uint32_t v1 = __shfl_sync(0xffffffffu, pw[1], src);
            uint32_t v2 = __shfl_sync(0xffffffffu, pw[2], src);
            uint32_t v3 = __shfl_sync(0xffffffffu, pw[3], src);
            bits = ((ql & 2) == 0) ? (((ql & 1) == 0) ? v0 : v1) : (((ql & 1) == 0) ? v2 : v3);
        } else {
            uint32_t mw_j = pw[j];
            uint32_t p0 = __shfl_sync(0xffffffffu, mw_j, qw_base + rel_wi);
            uint32_t p1 = (BITS == 3) ? __shfl_sync(0xffffffffu, mw_j, qw_base + ((rel_wi + 1) & 7)) : 0u;
            if constexpr (BITS == 2) bits = p0 >> sh;
            else bits = (sh == 0) ? p0 : __funnelshift_r(p0, p1, sh);
        }
        if (col0 + rr < N) {
            uint32_t qa = decode4_fp8(bits);
            uint32_t qb = decode4_fp8(bits >> (4 * BITS));
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(qa, qb);
        } else {
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(0u, 0u);
        }
    };

    auto mma_ks = [&](int stage, int ks, bool do_m1, float acc[M_ITERS][8][4]) {
        int ar0 = wm * 16 + la_row;
        uint32_t a0_0, a0_1, a0_2, a0_3;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[stage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        if constexpr (M_ITERS > 1) {
            if (do_m1) {
                int ar1 = ar0 + 64;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[stage][ar1][swz64_u4(ar1, ks * 2 + la_half) * 16]);
            }
        }
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            int br = wn * 64 + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[stage][br][swz64_u4(br, ks * 2 + lb_half) * 16]);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                              a0_0, a0_1, a0_2, a0_3, b0, b1);
            mma_m16n8k32_e4m3(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                              a0_0, a0_1, a0_2, a0_3, b2, b3);
            if constexpr (M_ITERS > 1) {
                if (do_m1) {
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                      a1_0, a1_1, a1_2, a1_3, b0, b1);
                    mma_m16n8k32_e4m3(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                      a1_0, a1_1, a1_2, a1_3, b2, b3);
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(d_tile_ctr, 1);
            if (ti < ntiles) {
                s_meta = reinterpret_cast<const int4*>(tile_meta)[ti];
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        int e = s_meta.x;
        if (e < 0) break;
        int start = s_meta.y;
        int cnt = s_meta.z;
        int col0 = s_meta.w * BN;

        if (tid < BM) {
            s_xsc[tid] = (tid < cnt) ? x_sc[start + tid] : 0.0f;
        }
        __syncthreads();

        float acc[M_ITERS][8][4];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
            for (int ni = 0; ni < 8; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

        load_x_tile(0, start, 0, cnt);
        uint32_t pw[4];
        prefetch_w_tile(e, col0, 0, pw);
#pragma unroll
        for (int j = 0; j < 4; ++j) finish_w_row(0, col0, j, pw);
        cp_async_wait0();
        __syncthreads();

        int stage = 0;
        bool do_wm = (wm * 16 < cnt);
        bool do_m1 = (M_ITERS > 1) && (64 + wm * 16 < cnt);
        for (int k0 = 0; k0 < K; k0 += BK) {
            bool has_next = (k0 + BK < K);
            if (has_next) {
                load_x_tile(stage ^ 1, start, k0 + BK, cnt);
                prefetch_w_tile(e, col0, k0 + BK, pw);
            }
            if (do_wm) mma_ks(stage, 0, do_m1, acc);
            if (has_next) {
                finish_w_row(stage ^ 1, col0, 0, pw);
                finish_w_row(stage ^ 1, col0, 1, pw);
            }
            if (do_wm) mma_ks(stage, 1, do_m1, acc);
            if (has_next) {
                finish_w_row(stage ^ 1, col0, 2, pw);
                finish_w_row(stage ^ 1, col0, 3, pw);
                cp_async_wait0();
                __syncthreads();
                stage ^= 1;
            }
        }

        const half* sc_e = tq2_scales + (size_t)e * N;
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            int r_base = mi * 64 + wm * 16;
            if (r_base >= cnt) continue;
            int r0 = r_base + g;
            int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int c_base = col0 + wn * 64 + ni * 8 + t * 2;
                if (c_base + 1 >= N) continue;
                float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvFp8WeightScale;
                float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvFp8WeightScale;
                if (r0 < cnt) {
                    float xs = s_xsc[r0];
                    *reinterpret_cast<half2*>(&out_f16[(size_t)(start + r0) * N + c_base]) =
                        __floats2half2_rn(acc[mi][ni][0] * s0 * xs, acc[mi][ni][1] * s1 * xs);
                }
                if (r1 < cnt) {
                    float xs = s_xsc[r1];
                    *reinterpret_cast<half2*>(&out_f16[(size_t)(start + r1) * N + c_base]) =
                        __floats2half2_rn(acc[mi][ni][2] * s0 * xs, acc[mi][ni][3] * s1 * xs);
                }
            }
        }
        __syncthreads();
    }
}

static void dispatch_jangt_gu_s1(
    int bits_x2, bool has_out,
    const half2* x_h2, const float* x_sc, const float* x_bias, const half* x_raw,
    const int32_t* topk_ids,
    const uint32_t* gp, const float* gs, const int32_t* goc, const half* gwo,
    const uint32_t* up, const float* us, const int32_t* uoc, const half* uwo,
    half* mid_out, int N, int K, int W, int routes, int n_out, float swiglu_lim,
    bool x_per_route, dim3 grid, size_t smem, cudaStream_t s
) {
    if (has_out) {
        switch (bits_x2) {
            case 2: k_jangt_pair_swiglu_tc_s1<8, 2, 4, 6, 590428815u, true><<<grid, 64, smem, s>>>(x_h2, x_sc, x_bias, x_raw, topk_ids, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, n_out, swiglu_lim, x_per_route); break;
            case 3: k_jangt_pair_swiglu_tc_s1<12, 2, 6, 8, 2124823417u, true><<<grid, 64, smem, s>>>(x_h2, x_sc, x_bias, x_raw, topk_ids, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, n_out, swiglu_lim, x_per_route); break;
            case 4: k_jangt_pair_swiglu_tc_s1<16, 4, 8, 12, 636231159u, true><<<grid, 64, smem, s>>>(x_h2, x_sc, x_bias, x_raw, topk_ids, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, n_out, swiglu_lim, x_per_route); break;
            case 5: k_jangt_pair_swiglu_tc_s1<20, 4, 10, 14, 636231159u, true><<<grid, 64, smem, s>>>(x_h2, x_sc, x_bias, x_raw, topk_ids, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, n_out, swiglu_lim, x_per_route); break;
            default: k_jangt_pair_swiglu_tc_s1<24, 6, 12, 18, 668265263u, true><<<grid, 64, smem, s>>>(x_h2, x_sc, x_bias, x_raw, topk_ids, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, n_out, swiglu_lim, x_per_route); break;
        }
    } else {
        switch (bits_x2) {
            case 2: k_jangt_pair_swiglu_tc_s1<8, 2, 4, 6, 590428815u, false><<<grid, 64, smem, s>>>(x_h2, x_sc, x_bias, x_raw, topk_ids, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, n_out, swiglu_lim, x_per_route); break;
            case 3: k_jangt_pair_swiglu_tc_s1<12, 2, 6, 8, 2124823417u, false><<<grid, 64, smem, s>>>(x_h2, x_sc, x_bias, x_raw, topk_ids, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, n_out, swiglu_lim, x_per_route); break;
            case 4: k_jangt_pair_swiglu_tc_s1<16, 4, 8, 12, 636231159u, false><<<grid, 64, smem, s>>>(x_h2, x_sc, x_bias, x_raw, topk_ids, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, n_out, swiglu_lim, x_per_route); break;
            case 5: k_jangt_pair_swiglu_tc_s1<20, 4, 10, 14, 636231159u, false><<<grid, 64, smem, s>>>(x_h2, x_sc, x_bias, x_raw, topk_ids, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, n_out, swiglu_lim, x_per_route); break;
            default: k_jangt_pair_swiglu_tc_s1<24, 6, 12, 18, 668265263u, false><<<grid, 64, smem, s>>>(x_h2, x_sc, x_bias, x_raw, topk_ids, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, n_out, swiglu_lim, x_per_route); break;
        }
    }
}

static void dispatch_jangt_gu_grp(
    int bits_x2, bool has_out,
    const half2* x_h2, const float* x_sc, const float* x_bias, const half* x_raw,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots,
    const int32_t* d_num_grps, int32_t* d_tile_ctr,
    const uint32_t* gp, const float* gs, const int32_t* goc, const half* gwo,
    const uint32_t* up, const float* us, const int32_t* uoc, const half* uwo,
    half* mid_out, int N, int K, int W, int topk, int n_out, float swiglu_lim,
    bool x_per_route, int grid, cudaStream_t s
) {
    if (has_out) {
        switch (bits_x2) {
            case 2: k_jangt_pair_swiglu_tc<8, 2, 4, 6, 590428815u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 3: k_jangt_pair_swiglu_tc<12, 2, 6, 8, 2124823417u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 4: k_jangt_pair_swiglu_tc<16, 4, 8, 12, 636231159u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 5: k_jangt_pair_swiglu_tc<20, 4, 10, 14, 636231159u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            default: k_jangt_pair_swiglu_tc<24, 6, 12, 18, 668265263u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
        }
    } else {
        switch (bits_x2) {
            case 2: k_jangt_pair_swiglu_tc<8, 2, 4, 6, 590428815u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 3: k_jangt_pair_swiglu_tc<12, 2, 6, 8, 2124823417u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 4: k_jangt_pair_swiglu_tc<16, 4, 8, 12, 636231159u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 5: k_jangt_pair_swiglu_tc<20, 4, 10, 14, 636231159u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            default: k_jangt_pair_swiglu_tc<24, 6, 12, 18, 668265263u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
        }
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS, int Mode>
static void launch_jangt_down_tc_one(
    const half2* mid_h2, const float* mid_sc, const float* mid_bias, const half* mid_raw,
    const int32_t* topk_or_g1e, const int32_t* ge_or_g1s, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    int32_t* d_tile_ctr,
    const uint32_t* dp, const float* ds, const int32_t* doc, const half* dwo,
    half* out, int N, int K, int W, int routes, int n_out, dim3 grid, size_t smem, cudaStream_t s
) {
    constexpr int kBlk = (Mode == 1) ? 64 : 128;
    k_jangt_down_tc<STEP_BITS, SH1, SH2, SH3, MULT, HAS_OUTLIERS, Mode><<<grid, kBlk, smem, s>>>(
        mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr,
        dp, ds, doc, dwo, out, N, K, W, routes, n_out);
}

template <int Mode>
static void dispatch_jangt_down_tc(
    int bits_x2, bool has_out,
    const half2* mid_h2, const float* mid_sc, const float* mid_bias, const half* mid_raw,
    const int32_t* topk_or_g1e, const int32_t* ge_or_g1s, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    int32_t* d_tile_ctr,
    const uint32_t* dp, const float* ds, const int32_t* doc, const half* dwo,
    half* out, int N, int K, int W, int routes, int n_out, dim3 grid, size_t smem, cudaStream_t s
) {
    if (has_out) {
        switch (bits_x2) {
            case 2: launch_jangt_down_tc_one<8, 2, 4, 6, 590428815u, true, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 3: launch_jangt_down_tc_one<12, 2, 6, 8, 2124823417u, true, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 4: launch_jangt_down_tc_one<16, 4, 8, 12, 636231159u, true, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 5: launch_jangt_down_tc_one<20, 4, 10, 14, 636231159u, true, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            default: launch_jangt_down_tc_one<24, 6, 12, 18, 668265263u, true, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
        }
    } else {
        switch (bits_x2) {
            case 2: launch_jangt_down_tc_one<8, 2, 4, 6, 590428815u, false, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 3: launch_jangt_down_tc_one<12, 2, 6, 8, 2124823417u, false, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 4: launch_jangt_down_tc_one<16, 4, 8, 12, 636231159u, false, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 5: launch_jangt_down_tc_one<20, 4, 10, 14, 636231159u, false, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            default: launch_jangt_down_tc_one<24, 6, 12, 18, 668265263u, false, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
        }
    }
}

template <int Mode>
static void dispatch_jangh_down_tc(
    int bits,
    const half2* mid_h2, const float* mid_sc,
    const int32_t* topk_or_g1e, const int32_t* ge_or_g1s, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    int32_t* d_tile_ctr,
    const uint32_t* dp, const half* ds, half* out, int N, int K, int routes, dim3 grid, size_t smem, cudaStream_t s
) {
    constexpr int kBlk = (Mode == 1) ? 64 : 128;
    if (bits == 2) k_jangh_down_tc<2, Mode><<<grid, kBlk, smem, s>>>(mid_h2, mid_sc, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, out, N, K, routes);
    else if (bits == 3) k_jangh_down_tc<3, Mode><<<grid, kBlk, smem, s>>>(mid_h2, mid_sc, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, out, N, K, routes);
    else k_jangh_down_tc<4, Mode><<<grid, kBlk, smem, s>>>(mid_h2, mid_sc, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, d_tile_ctr, dp, ds, out, N, K, routes);
}

template <bool PairMode, int BM>
static void dispatch_jangt_pf_tc(
    int bits_x2,
    const uint8_t* x_fp8, const float* x_sc, const half* x_raw,
    const MoeWs& ws,
    const uint32_t* w0p, const float* w0s, const int32_t* w0oc, const half* w0wo,
    const uint32_t* w1p, const float* w1s, const int32_t* w1oc, const half* w1wo,
    half* out_f16, int N, int K, int W, int topk, int n_out, float swiglu_lim, bool x_is_sorted,
    int grid, cudaStream_t s
) {
    JangtConsts jc = get_jangt_consts(bits_x2);
    switch (bits_x2) {
        case 2: k_jangt_pf_e4m3_tc<8, 2, 4, 6, 590428815u, PairMode, BM><<<grid, 256, 0, s>>>(x_fp8, x_sc, x_raw, ws.sorted_slots, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.h_inv_s, jc.h_bias_s, N, K, W, topk, n_out, swiglu_lim, x_is_sorted); break;
        case 3: k_jangt_pf_e4m3_tc<12, 2, 6, 8, 2124823417u, PairMode, BM><<<grid, 256, 0, s>>>(x_fp8, x_sc, x_raw, ws.sorted_slots, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.h_inv_s, jc.h_bias_s, N, K, W, topk, n_out, swiglu_lim, x_is_sorted); break;
        case 4: k_jangt_pf_e4m3_tc<16, 4, 8, 12, 636231159u, PairMode, BM><<<grid, 256, 0, s>>>(x_fp8, x_sc, x_raw, ws.sorted_slots, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.h_inv_s, jc.h_bias_s, N, K, W, topk, n_out, swiglu_lim, x_is_sorted); break;
        case 5: k_jangt_pf_e4m3_tc<20, 4, 10, 14, 636231159u, PairMode, BM><<<grid, 256, 0, s>>>(x_fp8, x_sc, x_raw, ws.sorted_slots, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.h_inv_s, jc.h_bias_s, N, K, W, topk, n_out, swiglu_lim, x_is_sorted); break;
        default: k_jangt_pf_e4m3_tc<24, 6, 12, 18, 668265263u, PairMode, BM><<<grid, 256, 0, s>>>(x_fp8, x_sc, x_raw, ws.sorted_slots, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.h_inv_s, jc.h_bias_s, N, K, W, topk, n_out, swiglu_lim, x_is_sorted); break;
    }
}

__global__ void __launch_bounds__(256, 1) k_pf_sort_and_tile_bucketed(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ exp_offs,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ inv_sorted_pos,
    int32_t* __restrict__ tile_meta,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    int routes, int E, int nb_b0, int nb_b1, int nb_b2,
    int b1_bm, int b2_bm, int max_b2_chunk
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int chunk_cap = (max_b2_chunk > 0) ? max_b2_chunk : b2_bm;

    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_off[385];
    __shared__ int32_t s_toff0[385];
    __shared__ int32_t s_toff1[385];
    __shared__ int32_t s_toff2[385];
    __shared__ int32_t s_bbase[3];

    for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        int e = topk_ids[r];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        int n0 = 0, n1 = 0, n2 = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            s_off[e] = sum;
            exp_offs[e] = sum;
            s_cnt[e] = sum;
            s_toff0[e] = n0;
            s_toff1[e] = n1;
            s_toff2[e] = n2;
            sum += c;
            if (c <= 0) continue;
            if (max_b2_chunk > 0) {
                if (c > b1_bm) {
                    int k = (c + chunk_cap - 1) / chunk_cap;
                    n2 += k * nb_b2;
                } else if (c > 32) {
                    n1 += nb_b1;
                } else {
                    n0 += nb_b0;
                }
            } else {
                int rem = c;
                while (rem > b1_bm) {
                    n2 += nb_b2;
                    rem -= min(b2_bm, rem);
                }
                if (rem > 32) n1 += nb_b1;
                else if (rem > 0) n0 += nb_b0;
            }
        }
        s_off[E] = sum;
        exp_offs[E] = sum;
        s_bbase[0] = 0;
        s_bbase[1] = n0;
        s_bbase[2] = n0 + n1;
        d_num_tiles[0] = n0;
        d_num_tiles[1] = n1;
        d_num_tiles[2] = n2;
        d_num_tiles[3] = 0;
        d_num_tiles[4] = n0;
        d_num_tiles[5] = n0 + n1;
        d_tile_ctr[0] = 0;
        d_tile_ctr[1] = 0;
        d_tile_ctr[2] = 0;
    }
    __syncthreads();

    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    int base0 = s_bbase[0], base1 = s_bbase[1], base2 = s_bbase[2];
    for (int e = warp; e < E; e += 8) {
        int st = s_off[e];
        int cnt = s_off[e + 1] - st;
        if (cnt <= 0) continue;
        if (max_b2_chunk > 0) {
            if (cnt > b1_bm) {
                int k = (cnt + chunk_cap - 1) / chunk_cap;
                int bsz = cnt / k;
                int xtra = cnt - bsz * k;
                int off = 0;
                int tb2 = base2 + s_toff2[e];
                for (int ci = 0; ci < k; ++ci) {
                    int cur = bsz + ((ci < xtra) ? 1 : 0);
                    for (int nb = lane; nb < nb_b2; nb += 32) tm4[tb2 + nb] = make_int4(e, st + off, cur, nb);
                    tb2 += nb_b2;
                    off += cur;
                }
            } else if (cnt > 32) {
                int tb1 = base1 + s_toff1[e];
                for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(e, st, cnt, nb);
            } else {
                int tb0 = base0 + s_toff0[e];
                for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(e, st, cnt, nb);
            }
        } else {
            int off = 0;
            int rem = cnt;
            int tb2 = base2 + s_toff2[e];
            while (rem > b1_bm) {
                int cur = min(b2_bm, rem);
                for (int nb = lane; nb < nb_b2; nb += 32) tm4[tb2 + nb] = make_int4(e, st + off, cur, nb);
                tb2 += nb_b2;
                off += cur;
                rem -= cur;
            }
            if (rem > 32) {
                int tb1 = base1 + s_toff1[e];
                for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(e, st + off, rem, nb);
            } else if (rem > 0) {
                int tb0 = base0 + s_toff0[e];
                for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(e, st + off, rem, nb);
            }
        }
    }

    for (int r = tid; r < routes; r += 256) {
        int e = topk_ids[r];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&s_cnt[e], 1);
            sorted_slots[pos] = r;
            inv_sorted_pos[r] = pos;
        }
    }
}

__global__ void __launch_bounds__(256, 1) k_pf_build_tiles_bucketed(
    const int32_t* __restrict__ exp_offs,
    int32_t* __restrict__ tile_meta,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    int E, int nb_b0, int nb_b1, int nb_b2,
    int b1_bm, int b2_bm, int max_b2_chunk
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int chunk_cap = (max_b2_chunk > 0) ? max_b2_chunk : b2_bm;

    __shared__ int32_t s_off[385];
    __shared__ int32_t s_toff0[385];
    __shared__ int32_t s_toff1[385];
    __shared__ int32_t s_toff2[385];
    __shared__ int32_t s_bbase[3];

    for (int i = tid; i <= E; i += 256) s_off[i] = exp_offs[i];
    __syncthreads();

    if (tid == 0) {
        int n0 = 0, n1 = 0, n2 = 0;
        for (int i = 0; i < E; ++i) {
            s_toff0[i] = n0;
            s_toff1[i] = n1;
            s_toff2[i] = n2;
            int c = s_off[i + 1] - s_off[i];
            if (c <= 0) continue;
            if (max_b2_chunk > 0) {
                if (c > b1_bm) {
                    int k = (c + chunk_cap - 1) / chunk_cap;
                    n2 += k * nb_b2;
                } else if (c > 32) {
                    n1 += nb_b1;
                } else {
                    n0 += nb_b0;
                }
            } else {
                int rem = c;
                while (rem > b1_bm) {
                    n2 += nb_b2;
                    rem -= min(b2_bm, rem);
                }
                if (rem > 32) n1 += nb_b1;
                else if (rem > 0) n0 += nb_b0;
            }
        }
        s_bbase[0] = 0;
        s_bbase[1] = n0;
        s_bbase[2] = n0 + n1;
        d_num_tiles[0] = n0;
        d_num_tiles[1] = n1;
        d_num_tiles[2] = n2;
        d_num_tiles[3] = 0;
        d_num_tiles[4] = n0;
        d_num_tiles[5] = n0 + n1;
        d_tile_ctr[0] = 0;
        d_tile_ctr[1] = 0;
        d_tile_ctr[2] = 0;
    }
    __syncthreads();

    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    int base0 = s_bbase[0], base1 = s_bbase[1], base2 = s_bbase[2];
    for (int i = warp; i < E; i += 8) {
        int st = s_off[i];
        int cnt = s_off[i + 1] - st;
        if (cnt <= 0) continue;
        if (max_b2_chunk > 0) {
            if (cnt > b1_bm) {
                int k = (cnt + chunk_cap - 1) / chunk_cap;
                int bsz = cnt / k;
                int xtra = cnt - bsz * k;
                int off = 0;
                int tb2 = base2 + s_toff2[i];
                for (int ci = 0; ci < k; ++ci) {
                    int cur = bsz + ((ci < xtra) ? 1 : 0);
                    for (int nb = lane; nb < nb_b2; nb += 32) tm4[tb2 + nb] = make_int4(i, st + off, cur, nb);
                    tb2 += nb_b2;
                    off += cur;
                }
            } else if (cnt > 32) {
                int tb1 = base1 + s_toff1[i];
                for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(i, st, cnt, nb);
            } else {
                int tb0 = base0 + s_toff0[i];
                for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(i, st, cnt, nb);
            }
        } else {
            int off = 0;
            int rem = cnt;
            int tb2 = base2 + s_toff2[i];
            while (rem > b1_bm) {
                int cur = min(b2_bm, rem);
                for (int nb = lane; nb < nb_b2; nb += 32) tm4[tb2 + nb] = make_int4(i, st + off, cur, nb);
                tb2 += nb_b2;
                off += cur;
                rem -= cur;
            }
            if (rem > 32) {
                int tb1 = base1 + s_toff1[i];
                for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(i, st + off, rem, nb);
            } else if (rem > 0) {
                int tb0 = base0 + s_toff0[i];
                for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(i, st + off, rem, nb);
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_pf_prep_jangt_fp4(
    const half* __restrict__ x,
    const float* __restrict__ su,
    const float* __restrict__ cs,
    const int32_t* __restrict__ ocol,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ sorted_slots,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    int K, int out_rows, int n_out, int x_row_div, bool per_sorted_route, bool x_is_sorted_in
) {
    size_t warp_g = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n_blk128 = K >> 7;
    size_t tot_blks = (size_t)out_rows * (size_t)n_blk128;
    if (warp_g >= tot_blks) return;

    int row = (int)(warp_g / (size_t)n_blk128);
    int blk = (int)(warp_g - (size_t)row * (size_t)n_blk128);

    int sl = per_sorted_route ? __ldg(sorted_slots + row) : row;
    int e = (per_sorted_route && topk_ids) ? __ldg(topk_ids + sl) : 0;
    int src_row = x_is_sorted_in ? row : ((x_row_div > 1) ? (sl / x_row_div) : sl);

    int i0 = (blk << 7) + (lane << 2);
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + (size_t)src_row * K + i0));
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;

    float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
    if (cs != nullptr) {
        float4 c4 = __ldg(reinterpret_cast<const float4*>(cs + (size_t)e * K + i0));
        s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
    }
    if (n_out > 0 && ocol != nullptr) {
        const int32_t* ocp = ocol + (size_t)e * n_out;
        for (int j = 0; j < n_out; ++j) {
            int c = __ldg(ocp + j);
            if (c >= i0 && c < i0 + 4) {
                int off = c - i0;
                if (off == 0) s4.x = 0.0f;
                else if (off == 1) s4.y = 0.0f;
                else if (off == 2) s4.z = 0.0f;
                else s4.w = 0.0f;
            }
        }
    }
    v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
    warp_fwht128(v0, v1, v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

    uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
    float inv_sc = __uint_as_float((uint32_t)(254u - sc_u8) << 23);
    uint16_t pk16 = (uint16_t)(
        cvt_f32x2_e2m1x2_moe(v0 * inv_sc, v1 * inv_sc) |
        (cvt_f32x2_e2m1x2_moe(v2 * inv_sc, v3 * inv_sc) << 8));

    *reinterpret_cast<uint16_t*>(out_fp4 + (size_t)row * (K >> 1) + (i0 >> 1)) = pk16;
    if ((lane & 7) == 0) {
        out_sc[(size_t)row * (K >> 5) + (blk << 2) + (lane >> 3)] = sc_u8;
    }
}

__device__ __forceinline__ void emit_4lane_h32_mxfp4(
    float v[8], int g, int t, int row_abs, int col_blk, int N_half, int N_blk,
    bool valid_row, uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sc
) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = v[j * 2 + 0], b = v[j * 2 + 1];
        v[j * 2 + 0] = a + b;
        v[j * 2 + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float b = __shfl_xor_sync(0xffffffffu, v[i], 1);
        v[i] = ((t & 1) == 0) ? (v[i] + b) : (b - v[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float b = __shfl_xor_sync(0xffffffffu, v[i], 2);
        v[i] = ((t & 2) == 0) ? (v[i] + b) : (b - v[i]);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        float a0 = v[0 + p], b0 = v[2 + p]; v[0 + p] = a0 + b0; v[2 + p] = a0 - b0;
        float a1 = v[4 + p], b1 = v[6 + p]; v[4 + p] = a1 + b1; v[6 + p] = a1 - b1;
    }
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = v[k], b = v[k + 4];
        float r0 = (a + b) * kInvSqrt32;
        float r1 = (a - b) * kInvSqrt32;
        v[k] = r0;
        v[k + 4] = r1;
        amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
    float inv_sc = __uint_as_float((uint32_t)(254u - sc_u8) << 23);
    uint32_t pack =
        cvt_f32x2_e2m1x2_moe(v[0] * inv_sc, v[1] * inv_sc) |
        (cvt_f32x2_e2m1x2_moe(v[2] * inv_sc, v[3] * inv_sc) << 8) |
        (cvt_f32x2_e2m1x2_moe(v[4] * inv_sc, v[5] * inv_sc) << 16) |
        (cvt_f32x2_e2m1x2_moe(v[6] * inv_sc, v[7] * inv_sc) << 24);
    uint32_t p0 = __shfl_sync(0xffffffffu, pack, (g << 2) | 0);
    uint32_t p1 = __shfl_sync(0xffffffffu, pack, (g << 2) | 1);
    uint32_t p2 = __shfl_sync(0xffffffffu, pack, (g << 2) | 2);
    uint32_t p3 = __shfl_sync(0xffffffffu, pack, (g << 2) | 3);
    if (valid_row) {
        int sh = t << 3;
        uint32_t out4 =
            ((p0 >> sh) & 0xFFu) |
            (((p1 >> sh) & 0xFFu) << 8) |
            (((p2 >> sh) & 0xFFu) << 16) |
            (((p3 >> sh) & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(out_fp4 + (size_t)row_abs * N_half + (col_blk >> 1) + t * 4) = out4;
        if (t == 0) out_sc[(size_t)row_abs * N_blk + (col_blk >> 5)] = sc_u8;
    }
}

__global__ void __launch_bounds__(256, 4) k_pf_prep_jangh_fp4(
    const half* __restrict__ mid_sorted,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc,
    int K, int routes
) {
    size_t warp_g = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n_blk32 = K >> 5;
    size_t tot_blks = (size_t)routes * (size_t)n_blk32;
    if (warp_g >= tot_blks) return;

    int row = (int)(warp_g / (size_t)n_blk32);
    int blk = (int)(warp_g - (size_t)row * (size_t)n_blk32);
    float v = warp_fwht32(__half2float(__ldg(mid_sorted + (size_t)row * K + (blk << 5) + lane)));

    float amax = warp_max(fabsf(v));
    uint8_t sc_u8 = mxfp4_ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 6.0f));
    float inv_sc = __uint_as_float((uint32_t)(254u - sc_u8) << 23);
    float vs = v * inv_sc;
    float v_hi = __shfl_down_sync(0xffffffffu, vs, 1);

    if ((lane & 1) == 0) {
        out_fp4[(size_t)row * (K >> 1) + (blk << 4) + (lane >> 1)] =
            (uint8_t)cvt_f32x2_e2m1x2_moe(vs, v_hi);
    }
    if (lane == 0) {
        out_sc[(size_t)row * n_blk32 + blk] = sc_u8;
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode, int BM, int BN>
__global__ void __launch_bounds__(256, (BM == 32 && BN == 64) ? ((STEP_BITS <= 12) ? 4 : 3) : 2) k_jangt_pf_fp4_tc(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const half* __restrict__ x_raw,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ w0_packed,
    const float* __restrict__ w0_scale,
    const int32_t* __restrict__ w0_ocol,
    const half* __restrict__ w0_wout,
    const uint32_t* __restrict__ w1_packed,
    const float* __restrict__ w1_scale,
    const int32_t* __restrict__ w1_ocol,
    const half* __restrict__ w1_wout,
    half* __restrict__ out_f16,
    float inv_sd0, float inv_sd1, float neg_mu_inv0, float neg_mu_inv1,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_is_sorted_route,
    int bucket,
    uint8_t* __restrict__ out_mid_fp4,
    uint8_t* __restrict__ out_mid_sc
) {
    constexpr int BK_BYTES = 64;
    constexpr int WM_WARPS = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS = 8 / WM_WARPS;
    constexpr int WM_ROWS = BM / WM_WARPS;
    constexpr int M_ITERS = WM_ROWS / 16;
    constexpr int WN_COLS = BN / WN_WARPS;
    constexpr int WN_N8 = WN_COLS / 8;
    constexpr int W_ROWS = BN / 16;
    constexpr int RAW_WORDS = STEP_BITS + 1;
    constexpr int RAW_U2 = (RAW_WORDS + 1) >> 1;
    constexpr int RAW_STRIDE = RAW_U2 * 2;
    constexpr int SUB_W_STEP = STEP_BITS >> 1;
    constexpr int TP_ROW2 = (RAW_U2 <= 8) ? 8 : 16;
    constexpr int TP_ROW4 = (RAW_WORDS <= 16) ? 16 : 32;
    constexpr size_t BASE_SMEM = 2ULL * (size_t)(BM + BN) * (size_t)BK_BYTES;
    constexpr size_t WRAW_BYTES = (size_t)BN * (size_t)RAW_STRIDE * 4ULL;
    constexpr size_t SMEM_BUDGET = (BM == 32 && BN == 64) ? 19968ULL : 44032ULL;
    constexpr bool RING3_PAIR = PairMode && ((BASE_SMEM + 3ULL * WRAW_BYTES) <= SMEM_BUDGET);
    constexpr bool DB_WRAW = !PairMode && ((BASE_SMEM + 2ULL * WRAW_BYTES) <= SMEM_BUDGET);

    extern __shared__ uint8_t smem_pf[];
    uint8_t (*s_x)[BM][BK_BYTES] = reinterpret_cast<uint8_t (*)[BM][BK_BYTES]>(smem_pf);
    uint8_t (*s_w)[BN][BK_BYTES] = reinterpret_cast<uint8_t (*)[BN][BK_BYTES]>(smem_pf + 2 * BM * BK_BYTES);
    uint32_t (*s_wraw)[BN][RAW_STRIDE] = reinterpret_cast<uint32_t (*)[BN][RAW_STRIDE]>(smem_pf + BASE_SMEM);

    __shared__ uint32_t sA_sc[2][BM];
    __shared__ int32_t s_xrow[BM];
    __shared__ int32_t s_oc0[16];
    __shared__ int32_t s_oc1[16];
    __shared__ int s_has_oc0;
    __shared__ int s_has_oc1;
    __shared__ int4 s_meta;

    int ntiles = d_num_tiles[bucket];
    if (ntiles == 0) return;
    int tile_off = d_num_tiles[3 + bucket];
    int32_t* ctr_ptr = d_tile_ctr + bucket;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
    int wn = (WM_WARPS == 2) ? (warp & 3) : (warp & 1);
    int g = lane >> 2;
    int t = lane & 3;
    int la_row = lane & 15;
    int la_half = lane >> 4;
    int lb_row = lane & 7;
    int lb_half = (lane >> 3) & 1;
    int lb_pair = lane >> 4;

    half2 h_inv_sc = __floats2half2_rn(inv_sd0 * kJangtFp4Scale, inv_sd1 * kJangtFp4Scale);
    half2 h_bias_sc = __floats2half2_rn(neg_mu_inv0 * kJangtFp4Scale, neg_mu_inv1 * kJangtFp4Scale);

    int wg = tid >> 4;
    int gl = tid & 15;
    int rel_bit = gl * STEP_BITS;
    int rel_wi = rel_bit >> 5;
    int sh = rel_bit & 31;
    int c16_gl = gl >> 2;
    int u32_gl = gl & 3;
    int K_half = K >> 1;
    int K_blk = K >> 5;

    auto load_x_tile = [&](int stage, int k0, int cnt) {
        constexpr int TOT_U4 = BM * 4;
#pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 256) {
            int r = idx >> 2;
            int c16 = idx & 3;
            bool valid = (r < cnt);
            int xr = valid ? s_xrow[r] : 0;
            const void* src = x_fp4 + (size_t)xr * K_half + (k0 >> 1) + c16 * 16;
            cp_async16_l2_last(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        cp_async_commit();
        if (tid < BM) {
            sA_sc[stage][tid] = (tid < cnt)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_sc + (size_t)s_xrow[tid] * K_blk + (k0 >> 5)))
                : 0x7F7F7F7Fu;
        }
    };

    bool even_w = ((W & 1) == 0);
    bool pin_w = false;
    auto issue_wraw_256 = [&](int slot, const uint32_t* w_packed, int e_local, int col0, int k0_super) {
        int w0_super = ((k0_super >> 3) * STEP_BITS) >> 5;
        size_t e_off = (size_t)e_local * N;
        if (even_w) {
            int r_grp = (TP_ROW2 == 8) ? (tid >> 3) : (tid >> 4);
            int wi2 = tid & (TP_ROW2 - 1);
            constexpr int R_STEP = 256 / TP_ROW2;
            if (wi2 < RAW_U2) {
                int w_idx = w0_super + (wi2 << 1);
                bool wi_ok = (w_idx + 1 < W);
#pragma unroll 1
                for (int r = r_grp; r < BN; r += R_STEP) {
                    int gr = col0 + r;
                    bool ok = (gr < N && wi_ok);
                    const void* src = w_packed + (e_off + (ok ? gr : 0)) * W + (ok ? w_idx : 0);
                    if (pin_w) cp_async8_l2_last(&s_wraw[slot][r][wi2 << 1], src, ok);
                    else cp_async8_l2_first(&s_wraw[slot][r][wi2 << 1], src, ok);
                }
            }
        } else {
            int r_grp = (TP_ROW4 == 16) ? (tid >> 4) : (tid >> 5);
            int wi = tid & (TP_ROW4 - 1);
            constexpr int R_STEP = 256 / TP_ROW4;
            if (wi < RAW_WORDS) {
                int w_idx = w0_super + wi;
                bool wi_ok = (w_idx < W);
#pragma unroll 1
                for (int r = r_grp; r < BN; r += R_STEP) {
                    int gr = col0 + r;
                    bool ok = (gr < N && wi_ok);
                    const void* src = w_packed + (e_off + (ok ? gr : 0)) * W + (ok ? w_idx : 0);
                    if (pin_w) cp_async4_l2_last(&s_wraw[slot][r][wi], src, ok);
                    else cp_async4_l2_first(&s_wraw[slot][r][wi], src, ok);
                }
            }
        }
    };

    auto decode_w_sub = [&](int wstage, int slot, int col0, int sub_idx, int j_lo, int j_hi) {
        int sw_base = sub_idx * SUB_W_STEP + rel_wi;
        bool need_hi = (sh + SH3 + 12 > 32);
#pragma unroll 1
        for (int j = j_lo; j < j_hi; ++j) {
            int rr = wg * W_ROWS + j;
            uint32_t pack4 = 0u;
            if (col0 + rr < N) {
                uint32_t p0 = s_wraw[slot][rr][sw_base];
                uint32_t p1 = need_hi ? s_wraw[slot][rr][sw_base + 1] : 0u;
                uint32_t bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
                half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>(bits & 0xFFFu), h_inv_sc, h_bias_sc);
                half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH1) & 0xFFFu), h_inv_sc, h_bias_sc);
                half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH2) & 0xFFFu), h_inv_sc, h_bias_sc);
                half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH3) & 0xFFFu), h_inv_sc, h_bias_sc);
                pack4 = cvt_h2_e2m1x2_moe(v0) |
                        (cvt_h2_e2m1x2_moe(v1) << 8) |
                        (cvt_h2_e2m1x2_moe(v2) << 16) |
                        (cvt_h2_e2m1x2_moe(v3) << 24);
            }
            *reinterpret_cast<uint32_t*>(&s_w[wstage][rr][swz64_u4(rr, c16_gl) * 16 + u32_gl * 4]) = pack4;
        }
    };

    auto mma_ks = [&](int ks_idx, int xstage, int wstage, int cnt, float acc[M_ITERS][WN_N8][4]) {
        uint32_t sa0 = (t < 2) ? sA_sc[xstage][wm * WM_ROWS + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
        uint32_t a0_0, a0_1, a0_2, a0_3;
        int ar0 = wm * WM_ROWS + la_row;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[xstage][ar0][swz64_u4(ar0, ks_idx * 2 + la_half) * 16]);
        bool do_m1 = false;
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        uint32_t sa1 = 0x7F7F7F7Fu;
        if constexpr (M_ITERS > 1) {
            do_m1 = (wm * WM_ROWS + 16 < cnt);
            if (do_m1) {
                sa1 = (t < 2) ? sA_sc[xstage][wm * WM_ROWS + 16 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                int ar1 = ar0 + 16;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[xstage][ar1][swz64_u4(ar1, ks_idx * 2 + la_half) * 16]);
            }
        }
        constexpr int N_PAIRS = WN_N8 / 2;
        constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[wstage][br][swz64_u4(br, ks_idx * 2 + lb_half) * 16]);
            if (ks_idx == 0) {
                qmma_sf_16864_e2m1<0, 0, 0, 0>(
                    acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                    a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16864_e2m1<0, 0, 0, 0>(
                    acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                    a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                            a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                            a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            } else {
                qmma_sf_16864_e2m1<2, 0, 2, 0>(
                    acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                    a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16864_e2m1<2, 0, 2, 0>(
                    acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                    a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                            a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                            a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(ctr_ptr, 1);
            if (ti < ntiles) {
                int idx4 = (tile_off + ti) * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        int e = s_meta.x;
        if (e < 0) break;
        int start0 = s_meta.y;
        int tot_cnt = s_meta.z;
        int col0 = s_meta.w * BN;
        pin_w = (tot_cnt > BM);

        if (tid == 0) {
            int h0 = 0, h1 = 0;
            if (n_out > 0 && w0_ocol) {
                const int32_t* p0 = w0_ocol + (size_t)e * n_out;
                for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                    int v = p0[oj];
                    s_oc0[oj] = v;
                    if (v >= 0) h0 = 1;
                }
            }
            if constexpr (PairMode) {
                if (n_out > 0 && w1_ocol) {
                    const int32_t* p1 = w1_ocol + (size_t)e * n_out;
                    for (int oj = 0; oj < n_out && oj < 16; ++oj) {
                        int v = p1[oj];
                        s_oc1[oj] = v;
                        if (v >= 0) h1 = 1;
                    }
                }
            }
            s_has_oc0 = h0;
            s_has_oc1 = h1;
        }
        for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
            int start = start0 + m_off;
            int cnt = min(BM, tot_cnt - m_off);

            if (tid < BM) {
                int sl = (tid < cnt) ? sorted_slots[start + tid] : 0;
                s_xrow[tid] = x_is_sorted_route ? (start + tid) : (sl / topk);
            }
            __syncthreads();

            float acc0[M_ITERS][WN_N8][4];
            float acc1[M_ITERS][WN_N8][4];
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        acc0[mi][ni][q] = 0.0f;
                        if constexpr (PairMode) acc1[mi][ni][q] = 0.0f;
                    }

            load_x_tile(0, 0, cnt);
            issue_wraw_256(0, w0_packed, e, col0, 0);
            if constexpr (PairMode) issue_wraw_256(1, w1_packed, e, col0, 0);
            cp_async_commit();
            cp_async_wait0();
            __syncthreads();
            decode_w_sub(0, 0, col0, 0, 0, W_ROWS);
            __syncthreads();

            bool do_wm = (wm * WM_ROWS < cnt);
            constexpr int HALF_W = W_ROWS >> 1;

            if constexpr (RING3_PAIR) {
                int xstage = 0;
                int s0 = 0, s1 = 1, s2 = 2;
                for (int k0_super = 0; k0_super < K; k0_super += 256) {
                    int n_subs = min(2, (K - k0_super) >> 7);
                    bool has_next_super = (k0_super + 256 < K);
                    for (int sub = 0; sub < n_subs; ++sub) {
                        int k0 = k0_super + sub * 128;
                        bool has_next_k = (k0 + 128 < K);
                        bool has_next_sub = (sub + 1 < n_subs);
                        if (has_next_k) load_x_tile(xstage ^ 1, k0 + 128, cnt);
                        if (sub == 0 && has_next_super) {
                            issue_wraw_256(s2, w0_packed, e, col0, k0_super + 256);
                            cp_async_commit();
                        } else if (!has_next_sub && has_next_super) {
                            issue_wraw_256(s0, w1_packed, e, col0, k0_super + 256);
                            cp_async_commit();
                        }

                        if (do_wm) mma_ks(0, xstage, 0, cnt, acc0);
                        decode_w_sub(1, s1, col0, sub, 0, HALF_W);
                        if (do_wm) mma_ks(1, xstage, 0, cnt, acc0);
                        decode_w_sub(1, s1, col0, sub, HALF_W, W_ROWS);
                        if (!has_next_sub && has_next_super) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            asm volatile("cp.async.wait_group 2;\n");
#endif
                        }
                        __syncthreads();

                        if (do_wm) mma_ks(0, xstage, 1, cnt, acc1);
                        if (has_next_sub) {
                            decode_w_sub(0, s0, col0, sub + 1, 0, HALF_W);
                        } else if (has_next_super) {
                            decode_w_sub(0, s2, col0, 0, 0, HALF_W);
                        }
                        if (do_wm) mma_ks(1, xstage, 1, cnt, acc1);
                        if (has_next_sub) {
                            decode_w_sub(0, s0, col0, sub + 1, HALF_W, W_ROWS);
                            if (sub == 0 && has_next_super) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                                asm volatile("cp.async.wait_group 1;\n");
#endif
                            } else {
                                cp_async_wait0();
                            }
                            __syncthreads();
                            xstage ^= 1;
                        } else if (has_next_super) {
                            decode_w_sub(0, s2, col0, 0, HALF_W, W_ROWS);
                            cp_async_wait0();
                            __syncthreads();
                            xstage ^= 1;
                            int old_s0 = s0;
                            s0 = s2;
                            s2 = s1;
                            s1 = old_s0;
                        }
                    }
                }
            } else if constexpr (PairMode) {
                int xstage = 0;
                for (int k0_super = 0; k0_super < K; k0_super += 256) {
                    int n_subs = min(2, (K - k0_super) >> 7);
                    for (int sub = 0; sub < n_subs; ++sub) {
                        int k0 = k0_super + sub * 128;
                        bool has_next_k = (k0 + 128 < K);
                        bool has_next_sub = (sub + 1 < n_subs);
                        if (!has_next_sub && has_next_k) {
                            issue_wraw_256(0, w0_packed, e, col0, k0_super + 256);
                            cp_async_commit();
                        }
                        if (has_next_k) load_x_tile(xstage ^ 1, k0 + 128, cnt);

                        if (do_wm) mma_ks(0, xstage, 0, cnt, acc0);
                        decode_w_sub(1, 1, col0, sub, 0, HALF_W);
                        if (do_wm) mma_ks(1, xstage, 0, cnt, acc0);
                        decode_w_sub(1, 1, col0, sub, HALF_W, W_ROWS);
                        if (!has_next_sub && has_next_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            asm volatile("cp.async.wait_group 1;\n");
#endif
                        }
                        __syncthreads();

                        if (!has_next_sub && has_next_k) {
                            issue_wraw_256(1, w1_packed, e, col0, k0_super + 256);
                            cp_async_commit();
                        }
                        if (do_wm) mma_ks(0, xstage, 1, cnt, acc1);
                        if (has_next_sub) {
                            decode_w_sub(0, 0, col0, sub + 1, 0, HALF_W);
                        } else if (has_next_k) {
                            decode_w_sub(0, 0, col0, 0, 0, HALF_W);
                        }
                        if (do_wm) mma_ks(1, xstage, 1, cnt, acc1);
                        if (has_next_sub) {
                            decode_w_sub(0, 0, col0, sub + 1, HALF_W, W_ROWS);
                            cp_async_wait0();
                            __syncthreads();
                            xstage ^= 1;
                        } else if (has_next_k) {
                            decode_w_sub(0, 0, col0, 0, HALF_W, W_ROWS);
                            cp_async_wait0();
                            __syncthreads();
                            xstage ^= 1;
                        }
                    }
                }
            } else if constexpr (DB_WRAW) {
                int stage = 0;
                int wraw_st = 0;
                for (int k0_super = 0; k0_super < K; k0_super += 256) {
                    int n_subs = min(2, (K - k0_super) >> 7);
                    bool has_next_super = (k0_super + 256 < K);
                    for (int sub = 0; sub < n_subs; ++sub) {
                        int k0 = k0_super + sub * 128;
                        bool has_next_k = (k0 + 128 < K);
                        bool has_next_sub = (sub + 1 < n_subs);
                        if (has_next_k) load_x_tile(stage ^ 1, k0 + 128, cnt);
                        if (sub == 0 && has_next_super) {
                            issue_wraw_256(wraw_st ^ 1, w0_packed, e, col0, k0_super + 256);
                            cp_async_commit();
                        }

                        if (do_wm) mma_ks(0, stage, stage, cnt, acc0);
                        if (has_next_sub) {
                            decode_w_sub(stage ^ 1, wraw_st, col0, sub + 1, 0, HALF_W);
                        } else if (has_next_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            asm volatile("cp.async.wait_group 1;\n");
#endif
                            __syncthreads();
                            decode_w_sub(stage ^ 1, wraw_st ^ 1, col0, 0, 0, HALF_W);
                        }
                        if (do_wm) mma_ks(1, stage, stage, cnt, acc0);
                        if (has_next_sub) {
                            decode_w_sub(stage ^ 1, wraw_st, col0, sub + 1, HALF_W, W_ROWS);
                            if (sub == 0 && has_next_super) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                                asm volatile("cp.async.wait_group 1;\n");
#endif
                            } else {
                                cp_async_wait0();
                            }
                            __syncthreads();
                            stage ^= 1;
                        } else if (has_next_k) {
                            decode_w_sub(stage ^ 1, wraw_st ^ 1, col0, 0, HALF_W, W_ROWS);
                            cp_async_wait0();
                            __syncthreads();
                            stage ^= 1;
                            wraw_st ^= 1;
                        }
                    }
                }
            } else {
                int stage = 0;
                for (int k0_super = 0; k0_super < K; k0_super += 256) {
                    int n_subs = min(2, (K - k0_super) >> 7);
                    for (int sub = 0; sub < n_subs; ++sub) {
                        int k0 = k0_super + sub * 128;
                        bool has_next_k = (k0 + 128 < K);
                        bool has_next_sub = (sub + 1 < n_subs);
                        if (has_next_k) load_x_tile(stage ^ 1, k0 + 128, cnt);
                        if (!has_next_sub && has_next_k) {
                            issue_wraw_256(0, w0_packed, e, col0, k0_super + 256);
                            cp_async_commit();
                        }

                        if (do_wm) mma_ks(0, stage, stage, cnt, acc0);
                        if (has_next_sub) decode_w_sub(stage ^ 1, 0, col0, sub + 1, 0, HALF_W);
                        if (do_wm) mma_ks(1, stage, stage, cnt, acc0);
                        if (has_next_sub) {
                            decode_w_sub(stage ^ 1, 0, col0, sub + 1, HALF_W, W_ROWS);
                            cp_async_wait0();
                            __syncthreads();
                            stage ^= 1;
                        } else if (has_next_k) {
                            cp_async_wait0();
                            __syncthreads();
                            decode_w_sub(stage ^ 1, 0, col0, 0, 0, W_ROWS);
                            __syncthreads();
                            stage ^= 1;
                        }
                    }
                }
            }

            const float* sc0_e = w0_scale + (size_t)e * N;
            const float* sc1_e = PairMode ? (w1_scale + (size_t)e * N) : nullptr;
            bool has_oc0 = (s_has_oc0 != 0);
            bool has_oc1 = PairMode && (s_has_oc1 != 0);

            if constexpr (PairMode && (WN_COLS % 32 == 0)) {
                if (out_mid_fp4 != nullptr && out_mid_sc != nullptr && ((N & 31) == 0)) {
                    constexpr int N_BLK32 = WN_COLS / 32;
                    int N_half = N >> 1;
                    int N_blk = N >> 5;
#pragma unroll
                    for (int mi = 0; mi < M_ITERS; ++mi) {
                        if (wm * WM_ROWS + mi * 16 >= cnt) continue;
                        int r_base = wm * WM_ROWS + mi * 16 + g;
#pragma unroll
                        for (int nb32 = 0; nb32 < N_BLK32; ++nb32) {
                            int col_blk = col0 + wn * WN_COLS + nb32 * 32;
                            if (col_blk + 31 >= N) continue;
#pragma unroll
                            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                                int rm = r_base + r_sub * 8;
                                float v[8];
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    int ni = nb32 * 4 + j;
                                    int c_base = col_blk + j * 8 + t * 2;
                                    float g0 = ((r_sub == 0) ? acc0[mi][ni][0] : acc0[mi][ni][2]) * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                                    float g1 = ((r_sub == 0) ? acc0[mi][ni][1] : acc0[mi][ni][3]) * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                                    float u0 = ((r_sub == 0) ? acc1[mi][ni][0] : acc1[mi][ni][2]) * (sc1_e[c_base + 0] * kInvJangtFp4Scale);
                                    float u1 = ((r_sub == 0) ? acc1[mi][ni][1] : acc1[mi][ni][3]) * (sc1_e[c_base + 1] * kInvJangtFp4Scale);
                                    if ((has_oc0 || has_oc1) && rm < cnt) {
                                        int raw_r = sorted_slots[start + rm] / topk;
                                        size_t er0 = (size_t)e * N + c_base;
                                        if (has_oc0) {
#pragma unroll 1
                                            for (int oj = 0; oj < n_out; ++oj) {
                                                int oc = s_oc0[oj];
                                                if (oc >= 0) {
                                                    float xv = __half2float(x_raw[(size_t)raw_r * K + oc]);
                                                    g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), g0);
                                                    g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), g1);
                                                }
                                            }
                                        }
                                        if (has_oc1) {
#pragma unroll 1
                                            for (int oj = 0; oj < n_out; ++oj) {
                                                int oc = s_oc1[oj];
                                                if (oc >= 0) {
                                                    float xv = __half2float(x_raw[(size_t)raw_r * K + oc]);
                                                    u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * n_out + oj]), u0);
                                                    u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * n_out + oj]), u1);
                                                }
                                            }
                                        }
                                    }
                                    half2 h2 = __floats2half2_rn(ds_swiglu(g0, u0, swiglu_limit), ds_swiglu(g1, u1, swiglu_limit));
                                    float2 hf = __half22float2(h2);
                                    v[j * 2 + 0] = hf.x;
                                    v[j * 2 + 1] = hf.y;
                                }
                                emit_4lane_h32_mxfp4(v, g, t, start + rm, col_blk, N_half, N_blk, rm < cnt, out_mid_fp4, out_mid_sc);
                            }
                        }
                    }
                    __syncthreads();
                    continue;
                }
            }

#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                int r0 = wm * WM_ROWS + mi * 16 + g;
                int r1 = r0 + 8;
                if (wm * WM_ROWS + mi * 16 >= cnt) continue;
#pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni) {
                    int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                    if (c_base + 1 >= N) continue;
                    auto finalize_pair = [&](int rm, float a00, float a01, float a10, float a11) {
                        if (rm >= cnt) return;
                        float g0 = a00 * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                        float g1 = a01 * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                        if (has_oc0) {
                            int raw_r = PairMode ? (sorted_slots[start + rm] / topk) : (start + rm);
                            size_t er0 = (size_t)e * N + c_base;
                            for (int oj = 0; oj < n_out; ++oj) {
                                int oc = s_oc0[oj];
                                if (oc >= 0) {
                                    float xv = __half2float(x_raw[(size_t)raw_r * K + oc]);
                                    g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), g0);
                                    g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), g1);
                                }
                            }
                        }
                        half2 out2;
                        if constexpr (PairMode) {
                            float u0 = a10 * (sc1_e[c_base + 0] * kInvJangtFp4Scale);
                            float u1 = a11 * (sc1_e[c_base + 1] * kInvJangtFp4Scale);
                            if (has_oc1) {
                                int raw_r = sorted_slots[start + rm] / topk;
                                size_t er0 = (size_t)e * N + c_base;
                                for (int oj = 0; oj < n_out; ++oj) {
                                    int oc = s_oc1[oj];
                                    if (oc >= 0) {
                                        float xv = __half2float(x_raw[(size_t)raw_r * K + oc]);
                                        u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * n_out + oj]), u0);
                                        u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * n_out + oj]), u1);
                                    }
                                }
                            }
                            out2 = __floats2half2_rn(ds_swiglu(g0, u0, swiglu_limit), ds_swiglu(g1, u1, swiglu_limit));
                        } else {
                            out2 = __floats2half2_rn(g0, g1);
                        }
                        *reinterpret_cast<half2*>(&out_f16[(size_t)(start + rm) * N + c_base]) = out2;
                    };
                    finalize_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1],
                                  PairMode ? acc1[mi][ni][0] : 0.0f, PairMode ? acc1[mi][ni][1] : 0.0f);
                    finalize_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3],
                                  PairMode ? acc1[mi][ni][2] : 0.0f, PairMode ? acc1[mi][ni][3] : 0.0f);
                }
            }
            __syncthreads();
        }
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode, int BN>
__global__ void __launch_bounds__(512, 1) k_jangt_pf_fp4_bm256_tc(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const half* __restrict__ x_raw,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ w0_packed,
    const float* __restrict__ w0_scale,
    const int32_t* __restrict__ w0_ocol,
    const half* __restrict__ w0_wout,
    const uint32_t* __restrict__ w1_packed,
    const float* __restrict__ w1_scale,
    const int32_t* __restrict__ w1_ocol,
    const half* __restrict__ w1_wout,
    half* __restrict__ out_f16,
    float inv_sd0, float inv_sd1, float neg_mu_inv0, float neg_mu_inv1,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_is_sorted_route,
    int bucket,
    uint8_t* __restrict__ out_mid_fp4,
    uint8_t* __restrict__ out_mid_sc
) {
    constexpr int BM = 256;
    constexpr int BK_BYTES = 64;
    constexpr int M_ITERS = 4;
    constexpr int WN_COLS = 32;
    constexpr int WN_N8 = 4;
    constexpr int W_ROWS = BN / 32;
    constexpr int RAW_WORDS = STEP_BITS + 1;
    constexpr int RAW_U2 = (RAW_WORDS + 1) >> 1;
    constexpr int RAW_STRIDE = RAW_U2 * 2;
    constexpr int SUB_W_STEP = STEP_BITS >> 1;
    constexpr int TP_ROW2 = (RAW_U2 <= 8) ? 8 : 16;
    constexpr int TP_ROW4 = (RAW_WORDS <= 16) ? 16 : 32;
    constexpr size_t SX_BYTES = 2ULL * (size_t)BM * BK_BYTES;
    constexpr size_t SW_BYTES = (PairMode ? 4ULL : 2ULL) * (size_t)BN * BK_BYTES;
    constexpr size_t BASE_SMEM = SX_BYTES + SW_BYTES;

    extern __shared__ uint8_t smem_pf[];
    uint8_t (*s_x)[BM][BK_BYTES] = reinterpret_cast<uint8_t (*)[BM][BK_BYTES]>(smem_pf);
    uint8_t (*s_w0)[BN][BK_BYTES] = reinterpret_cast<uint8_t (*)[BN][BK_BYTES]>(smem_pf + SX_BYTES);
    uint8_t (*s_w1)[BN][BK_BYTES] = PairMode ? reinterpret_cast<uint8_t (*)[BN][BK_BYTES]>(smem_pf + SX_BYTES + 2ULL * BN * BK_BYTES) : nullptr;
    uint32_t (*s_wraw)[BN][RAW_STRIDE] = reinterpret_cast<uint32_t (*)[BN][RAW_STRIDE]>(smem_pf + BASE_SMEM);
    float (*s_ep)[72] = reinterpret_cast<float (*)[72]>(smem_pf);

    __shared__ uint32_t sA_sc[2][BM];
    __shared__ int32_t s_xrow[BM];
    __shared__ int32_t s_oc0[16];
    __shared__ int32_t s_oc1[16];
    __shared__ int s_has_oc0;
    __shared__ int s_has_oc1;
    __shared__ int4 s_meta;

    int ntiles = d_num_tiles[bucket];
    if (ntiles == 0) return;
    int tile_off = d_num_tiles[3 + bucket];
    int32_t* ctr_ptr = d_tile_ctr + bucket;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    bool is_up = PairMode && (warp >= 8);
    int wm = PairMode ? ((warp & 7) >> 1) : (warp >> 2);
    int wn = PairMode ? (warp & 1) : (warp & 3);
    int g = lane >> 2;
    int t = lane & 3;
    int la_row = lane & 15;
    int la_half = lane >> 4;
    int lb_row = lane & 7;
    int lb_half = (lane >> 3) & 1;
    int lb_pair = lane >> 4;

    half2 h_inv_sc = __floats2half2_rn(inv_sd0 * kJangtFp4Scale, inv_sd1 * kJangtFp4Scale);
    half2 h_bias_sc = __floats2half2_rn(neg_mu_inv0 * kJangtFp4Scale, neg_mu_inv1 * kJangtFp4Scale);

    int wg = tid >> 4;
    int gl = tid & 15;
    int rel_bit = gl * STEP_BITS;
    int rel_wi = rel_bit >> 5;
    int sh = rel_bit & 31;
    int c16_gl = gl >> 2;
    int u32_gl = gl & 3;
    int K_half = K >> 1;
    int K_blk = K >> 5;

    auto load_x_tile = [&](int stage, int k0, int cnt) {
        constexpr int TOT_U4 = BM * 4;
#pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 512) {
            int r = idx >> 2;
            int c16 = idx & 3;
            bool valid = (r < cnt);
            int xr = valid ? s_xrow[r] : 0;
            const void* src = x_fp4 + (size_t)xr * K_half + (k0 >> 1) + c16 * 16;
            cp_async16_l2_last(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        cp_async_commit();
        if (tid < BM) {
            sA_sc[stage][tid] = (tid < cnt)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_sc + (size_t)s_xrow[tid] * K_blk + (k0 >> 5)))
                : 0x7F7F7F7Fu;
        }
    };

    bool even_w = ((W & 1) == 0);
    bool pin_w = false;
    auto issue_wraw_256 = [&](int slot, const uint32_t* w_packed, int e_local, int col0, int k0_super) {
        int w0_super = ((k0_super >> 3) * STEP_BITS) >> 5;
        size_t e_off = (size_t)e_local * N;
        if (even_w) {
            int r_grp = (TP_ROW2 == 8) ? (tid >> 3) : (tid >> 4);
            int wi2 = tid & (TP_ROW2 - 1);
            constexpr int R_STEP = 512 / TP_ROW2;
            if (wi2 < RAW_U2) {
                int w_idx = w0_super + (wi2 << 1);
                bool wi_ok = (w_idx + 1 < W);
#pragma unroll 1
                for (int r = r_grp; r < BN; r += R_STEP) {
                    int gr = col0 + r;
                    bool ok = (gr < N && wi_ok);
                    const void* src = w_packed + (e_off + (ok ? gr : 0)) * W + (ok ? w_idx : 0);
                    if (pin_w) cp_async8_l2_last(&s_wraw[slot][r][wi2 << 1], src, ok);
                    else cp_async8_l2_first(&s_wraw[slot][r][wi2 << 1], src, ok);
                }
            }
        } else {
            int r_grp = (TP_ROW4 == 16) ? (tid >> 4) : (tid >> 5);
            int wi = tid & (TP_ROW4 - 1);
            constexpr int R_STEP = 512 / TP_ROW4;
            if (wi < RAW_WORDS) {
                int w_idx = w0_super + wi;
                bool wi_ok = (w_idx < W);
#pragma unroll 1
                for (int r = r_grp; r < BN; r += R_STEP) {
                    int gr = col0 + r;
                    bool ok = (gr < N && wi_ok);
                    const void* src = w_packed + (e_off + (ok ? gr : 0)) * W + (ok ? w_idx : 0);
                    if (pin_w) cp_async4_l2_last(&s_wraw[slot][r][wi], src, ok);
                    else cp_async4_l2_first(&s_wraw[slot][r][wi], src, ok);
                }
            }
        }
    };

    auto decode_w_sub = [&](uint8_t (*dst_w)[BK_BYTES], int slot, int col0, int sub_idx, int j_lo, int j_hi) {
        int sw_base = sub_idx * SUB_W_STEP + rel_wi;
        bool need_hi = (sh + SH3 + 12 > 32);
#pragma unroll 1
        for (int j = j_lo; j < j_hi; ++j) {
            int rr = wg * W_ROWS + j;
            uint32_t pack4 = 0u;
            if (col0 + rr < N) {
                uint32_t p0 = s_wraw[slot][rr][sw_base];
                uint32_t p1 = need_hi ? s_wraw[slot][rr][sw_base + 1] : 0u;
                uint32_t bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
                half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>(bits & 0xFFFu), h_inv_sc, h_bias_sc);
                half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH1) & 0xFFFu), h_inv_sc, h_bias_sc);
                half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH2) & 0xFFFu), h_inv_sc, h_bias_sc);
                half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH3) & 0xFFFu), h_inv_sc, h_bias_sc);
                pack4 = cvt_h2_e2m1x2_moe(v0) |
                        (cvt_h2_e2m1x2_moe(v1) << 8) |
                        (cvt_h2_e2m1x2_moe(v2) << 16) |
                        (cvt_h2_e2m1x2_moe(v3) << 24);
            }
            *reinterpret_cast<uint32_t*>(&dst_w[rr][swz64_u4(rr, c16_gl) * 16 + u32_gl * 4]) = pack4;
        }
    };

    auto mma_ks = [&](int ks_idx, int stage, int cnt, float acc[M_ITERS][WN_N8][4]) {
        const uint8_t (*cur_w)[BK_BYTES] = (PairMode && is_up) ? s_w1[stage] : s_w0[stage];
        uint32_t a0_r[M_ITERS], a1_r[M_ITERS], a2_r[M_ITERS], a3_r[M_ITERS], sa_r[M_ITERS];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            int m0 = wm * 64 + mi * 16;
            if (m0 < cnt) {
                sa_r[mi] = (t < 2) ? sA_sc[stage][m0 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                int ar = m0 + la_row;
                ldmatrix_x4(a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi],
                            &s_x[stage][ar][swz64_u4(ar, ks_idx * 2 + la_half) * 16]);
            } else {
                a0_r[mi] = 0u; a1_r[mi] = 0u; a2_r[mi] = 0u; a3_r[mi] = 0u; sa_r[mi] = 0x7F7F7F7Fu;
            }
        }
        constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &cur_w[br][swz64_u4(br, ks_idx * 2 + lb_half) * 16]);
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * 64 + mi * 16 < cnt) {
                    if (ks_idx == 0) {
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b0, b1, sa_r[mi], kSbUnit);
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b2, b3, sa_r[mi], kSbUnit);
                    } else {
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b0, b1, sa_r[mi], kSbUnit);
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b2, b3, sa_r[mi], kSbUnit);
                    }
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(ctr_ptr, 1);
            if (ti < ntiles) {
                int idx4 = (tile_off + ti) * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        int e = s_meta.x;
        if (e < 0) break;
        int start0 = s_meta.y;
        int tot_cnt = s_meta.z;
        int col0 = s_meta.w * BN;
        pin_w = (tot_cnt > BM);

        if (tid == 0) {
            int h0 = 0, h1 = 0;
            if (n_out > 0 && w0_ocol) {
                const int32_t* p0 = w0_ocol + (size_t)e * n_out;
                for (int oj = 0; oj < n_out && oj < 16; ++oj) { int v = p0[oj]; s_oc0[oj] = v; if (v >= 0) h0 = 1; }
            }
            if constexpr (PairMode) {
                if (n_out > 0 && w1_ocol) {
                    const int32_t* p1 = w1_ocol + (size_t)e * n_out;
                    for (int oj = 0; oj < n_out && oj < 16; ++oj) { int v = p1[oj]; s_oc1[oj] = v; if (v >= 0) h1 = 1; }
                }
            }
            s_has_oc0 = h0;
            s_has_oc1 = h1;
        }
        for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
            int start = start0 + m_off;
            int cnt = min(BM, tot_cnt - m_off);

            if (tid < BM) {
                int sl = (tid < cnt) ? sorted_slots[start + tid] : 0;
                s_xrow[tid] = x_is_sorted_route ? (start + tid) : (sl / topk);
            }
            __syncthreads();

            float acc[M_ITERS][WN_N8][4];
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

            load_x_tile(0, 0, cnt);
            issue_wraw_256(0, w0_packed, e, col0, 0);
            if constexpr (PairMode) issue_wraw_256(1, w1_packed, e, col0, 0);
            cp_async_commit();
            cp_async_wait0();
            __syncthreads();
            decode_w_sub(s_w0[0], 0, col0, 0, 0, W_ROWS);
            if constexpr (PairMode) decode_w_sub(s_w1[0], 1, col0, 0, 0, W_ROWS);
            __syncthreads();

            bool do_wm = (wm * 64 < cnt);
            int stage = 0;
            int wraw_st = 0;
            for (int k0_super = 0; k0_super < K; k0_super += 256) {
                int n_subs = min(2, (K - k0_super) >> 7);
                bool has_next_super = (k0_super + 256 < K);
                for (int sub = 0; sub < n_subs; ++sub) {
                    int k0 = k0_super + sub * 128;
                    bool has_next_k = (k0 + 128 < K);
                    bool has_next_sub = (sub + 1 < n_subs);
                    if (has_next_k) load_x_tile(stage ^ 1, k0 + 128, cnt);
                    if constexpr (!PairMode) {
                        if (sub == 0 && has_next_super) {
                            issue_wraw_256(wraw_st ^ 1, w0_packed, e, col0, k0_super + 256);
                            cp_async_commit();
                        }
                        if (do_wm) mma_ks(0, stage, cnt, acc);
                        if (has_next_sub) {
                            decode_w_sub(s_w0[stage ^ 1], wraw_st, col0, sub + 1, 0, W_ROWS >> 1);
                        } else if (has_next_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            asm volatile("cp.async.wait_group 1;\n");
#endif
                            __syncthreads();
                            decode_w_sub(s_w0[stage ^ 1], wraw_st ^ 1, col0, 0, 0, W_ROWS >> 1);
                        }
                        if (do_wm) mma_ks(1, stage, cnt, acc);
                        if (has_next_sub) {
                            decode_w_sub(s_w0[stage ^ 1], wraw_st, col0, sub + 1, W_ROWS >> 1, W_ROWS);
                            if (sub == 0 && has_next_super) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                                asm volatile("cp.async.wait_group 1;\n");
#endif
                            } else {
                                cp_async_wait0();
                            }
                            __syncthreads();
                            stage ^= 1;
                        } else if (has_next_k) {
                            decode_w_sub(s_w0[stage ^ 1], wraw_st ^ 1, col0, 0, W_ROWS >> 1, W_ROWS);
                            cp_async_wait0();
                            __syncthreads();
                            stage ^= 1;
                            wraw_st ^= 1;
                        }
                    } else {
                        if (sub == 0 && has_next_super) {
                            int nw = (wraw_st ^ 1) * 2;
                            issue_wraw_256(nw + 0, w0_packed, e, col0, k0_super + 256);
                            issue_wraw_256(nw + 1, w1_packed, e, col0, k0_super + 256);
                            cp_async_commit();
                        }
                        if (do_wm) mma_ks(0, stage, cnt, acc);
                        if (has_next_sub) {
                            decode_w_sub(s_w0[stage ^ 1], wraw_st * 2 + 0, col0, sub + 1, 0, W_ROWS);
                        } else if (has_next_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            asm volatile("cp.async.wait_group 1;\n");
#endif
                            __syncthreads();
                            decode_w_sub(s_w0[stage ^ 1], (wraw_st ^ 1) * 2 + 0, col0, 0, 0, W_ROWS);
                        }
                        if (do_wm) mma_ks(1, stage, cnt, acc);
                        if (has_next_sub) {
                            decode_w_sub(s_w1[stage ^ 1], wraw_st * 2 + 1, col0, sub + 1, 0, W_ROWS);
                            if (sub == 0 && has_next_super) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                                asm volatile("cp.async.wait_group 1;\n");
#endif
                            } else {
                                cp_async_wait0();
                            }
                            __syncthreads();
                            stage ^= 1;
                        } else if (has_next_k) {
                            decode_w_sub(s_w1[stage ^ 1], (wraw_st ^ 1) * 2 + 1, col0, 0, 0, W_ROWS);
                            cp_async_wait0();
                            __syncthreads();
                            stage ^= 1;
                            wraw_st ^= 1;
                        }
                    }
                }
            }

            const float* sc0_e = w0_scale + (size_t)e * N;
            const float* sc1_e = PairMode ? (w1_scale + (size_t)e * N) : nullptr;
            bool has_oc0 = (s_has_oc0 != 0);
            bool has_oc1 = PairMode && (s_has_oc1 != 0);

            if constexpr (PairMode) {
                __syncthreads();
                bool fuse_h32_fp4 = (out_mid_fp4 != nullptr && out_mid_sc != nullptr && ((N & 31) == 0));
                int N_half = N >> 1;
                int N_blk = N >> 5;
#pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    if (!is_up) {
#pragma unroll
                        for (int ni = 0; ni < WN_N8; ++ni) {
                            int c_ep = wn * 32 + ni * 8 + t * 2;
                            *reinterpret_cast<float2*>(&s_ep[wm * 16 + g][c_ep]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                            *reinterpret_cast<float2*>(&s_ep[wm * 16 + g + 8][c_ep]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                        }
                    }
                    __syncthreads();
                    if (is_up && wm * 64 + mi * 16 < cnt) {
                        int r_base = wm * 64 + mi * 16 + g;
                        if (fuse_h32_fp4 && (col0 + wn * 32 + 31 < N)) {
                            int col_blk = col0 + wn * 32;
#pragma unroll
                            for (int r_sub = 0; r_sub < 2; ++r_sub) {
                                int rm = r_base + r_sub * 8;
                                int r_ep = wm * 16 + g + r_sub * 8;
                                float v[8];
#pragma unroll
                                for (int ni = 0; ni < WN_N8; ++ni) {
                                    int c_ep = wn * 32 + ni * 8 + t * 2;
                                    int c_base = col0 + c_ep;
                                    float2 gv = *reinterpret_cast<const float2*>(&s_ep[r_ep][c_ep]);
                                    float g0 = gv.x * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                                    float g1 = gv.y * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                                    float u0 = ((r_sub == 0) ? acc[mi][ni][0] : acc[mi][ni][2]) * (sc1_e[c_base + 0] * kInvJangtFp4Scale);
                                    float u1 = ((r_sub == 0) ? acc[mi][ni][1] : acc[mi][ni][3]) * (sc1_e[c_base + 1] * kInvJangtFp4Scale);
                                    if ((has_oc0 || has_oc1) && rm < cnt) {
                                        int raw_r = sorted_slots[start + rm] / topk;
                                        size_t er0 = (size_t)e * N + c_base;
                                        if (has_oc0) {
#pragma unroll 1
                                            for (int oj = 0; oj < n_out; ++oj) {
                                                int oc = s_oc0[oj];
                                                if (oc >= 0) {
                                                    float xv = __half2float(x_raw[(size_t)raw_r * K + oc]);
                                                    g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), g0);
                                                    g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), g1);
                                                }
                                            }
                                        }
                                        if (has_oc1) {
#pragma unroll 1
                                            for (int oj = 0; oj < n_out; ++oj) {
                                                int oc = s_oc1[oj];
                                                if (oc >= 0) {
                                                    float xv = __half2float(x_raw[(size_t)raw_r * K + oc]);
                                                    u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * n_out + oj]), u0);
                                                    u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * n_out + oj]), u1);
                                                }
                                            }
                                        }
                                    }
                                    half2 h2 = __floats2half2_rn(ds_swiglu(g0, u0, swiglu_limit), ds_swiglu(g1, u1, swiglu_limit));
                                    float2 hf = __half22float2(h2);
                                    v[ni * 2 + 0] = hf.x;
                                    v[ni * 2 + 1] = hf.y;
                                }
                                emit_4lane_h32_mxfp4(v, g, t, start + rm, col_blk, N_half, N_blk, rm < cnt, out_mid_fp4, out_mid_sc);
                            }
                        } else {
                            int r0 = r_base;
                            int r1 = r0 + 8;
#pragma unroll
                            for (int ni = 0; ni < WN_N8; ++ni) {
                                int c_ep = wn * 32 + ni * 8 + t * 2;
                                int c_base = col0 + c_ep;
                                if (c_base + 1 >= N) continue;
                                auto emit_pair = [&](int rm, int r_ep, float u0_raw, float u1_raw) {
                                    if (rm >= cnt) return;
                                    float2 gv = *reinterpret_cast<const float2*>(&s_ep[r_ep][c_ep]);
                                    float g0 = gv.x * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                                    float g1 = gv.y * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                                    float u0 = u0_raw * (sc1_e[c_base + 0] * kInvJangtFp4Scale);
                                    float u1 = u1_raw * (sc1_e[c_base + 1] * kInvJangtFp4Scale);
                                    if (has_oc0 || has_oc1) {
                                        int raw_r = sorted_slots[start + rm] / topk;
                                        size_t er0 = (size_t)e * N + c_base;
                                        if (has_oc0) {
#pragma unroll 1
                                            for (int oj = 0; oj < n_out; ++oj) {
                                                int oc = s_oc0[oj];
                                                if (oc >= 0) {
                                                    float xv = __half2float(x_raw[(size_t)raw_r * K + oc]);
                                                    g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), g0);
                                                    g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), g1);
                                                }
                                            }
                                        }
                                        if (has_oc1) {
#pragma unroll 1
                                            for (int oj = 0; oj < n_out; ++oj) {
                                                int oc = s_oc1[oj];
                                                if (oc >= 0) {
                                                    float xv = __half2float(x_raw[(size_t)raw_r * K + oc]);
                                                    u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * n_out + oj]), u0);
                                                    u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * n_out + oj]), u1);
                                                }
                                            }
                                        }
                                    }
                                    *reinterpret_cast<half2*>(&out_f16[(size_t)(start + rm) * N + c_base]) =
                                        __floats2half2_rn(ds_swiglu(g0, u0, swiglu_limit), ds_swiglu(g1, u1, swiglu_limit));
                                };
                                emit_pair(r0, wm * 16 + g, acc[mi][ni][0], acc[mi][ni][1]);
                                emit_pair(r1, wm * 16 + g + 8, acc[mi][ni][2], acc[mi][ni][3]);
                            }
                        }
                    }
                    __syncthreads();
                }
            } else {
#pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    if (wm * 64 + mi * 16 >= cnt) continue;
                    int r0 = wm * 64 + mi * 16 + g;
                    int r1 = r0 + 8;
#pragma unroll
                    for (int ni = 0; ni < WN_N8; ++ni) {
                        int c_base = col0 + wn * 32 + ni * 8 + t * 2;
                        if (c_base + 1 >= N) continue;
                        auto emit_dn = [&](int rm, float a00, float a01) {
                            if (rm >= cnt) return;
                            float v0 = a00 * (sc0_e[c_base + 0] * kInvJangtFp4Scale);
                            float v1 = a01 * (sc0_e[c_base + 1] * kInvJangtFp4Scale);
                            if (has_oc0) {
                                size_t er0 = (size_t)e * N + c_base;
                                for (int oj = 0; oj < n_out; ++oj) {
                                    int oc = s_oc0[oj];
                                    if (oc >= 0) {
                                        float xv = __half2float(x_raw[(size_t)(start + rm) * K + oc]);
                                        v0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * n_out + oj]), v0);
                                        v1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * n_out + oj]), v1);
                                    }
                                }
                            }
                            *reinterpret_cast<half2*>(&out_f16[(size_t)(start + rm) * N + c_base]) = __floats2half2_rn(v0, v1);
                        };
                        emit_dn(r0, acc[mi][ni][0], acc[mi][ni][1]);
                        emit_dn(r1, acc[mi][ni][2], acc[mi][ni][3]);
                    }
                }
                __syncthreads();
            }
        }
    }
}

template <int BITS, int BM>
__global__ void __launch_bounds__(256, 2) k_jangh_pf_fp4_tc(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ tq2_packed,
    const half* __restrict__ tq2_scales,
    half* __restrict__ out_f16,
    int N, int K, int bucket
) {
    constexpr int BN = 128;
    constexpr int BK_BYTES = 64;
    constexpr int WM_WARPS = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS = 8 / WM_WARPS;
    constexpr int WM_ROWS = BM / WM_WARPS;
    constexpr int M_ITERS = WM_ROWS / 16;
    constexpr int WN_COLS = BN / WN_WARPS;
    constexpr int WN_N8 = WN_COLS / 8;
    constexpr int NW = 4 * BITS;
    constexpr float kJhScale = (BITS == 2) ? 4.05f : ((BITS == 3) ? 2.80f : 2.07f);
    constexpr float kInvJhScale = 1.0f / kJhScale;

    __shared__ alignas(16) uint8_t s_x[2][BM][BK_BYTES];
    __shared__ alignas(16) uint8_t s_w[2][BN][BK_BYTES];
    __shared__ uint32_t sA_sc[2][BM];
    __shared__ uint16_t s_lut2[(BITS == 2) ? 256 : 1];
    __shared__ uint8_t s_lut34[(BITS == 2) ? 1 : (1 << (BITS * 2))];
    __shared__ int4 s_meta;

    int ntiles = d_num_tiles[bucket];
    if (ntiles == 0) return;
    int tile_off = d_num_tiles[3 + bucket];
    int32_t* ctr_ptr = d_tile_ctr + bucket;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
    int wn = (WM_WARPS == 2) ? (warp & 3) : (warp & 1);
    int g = lane >> 2;
    int t = lane & 3;
    int la_row = lane & 15;
    int la_half = lane >> 4;
    int lb_row = lane & 7;
    int lb_half = (lane >> 3) & 1;
    int lb_pair = lane >> 4;

    if constexpr (BITS == 2) {
        uint16_t h0 = jangh_level_h16<2>(tid & 3);
        uint16_t h1 = jangh_level_h16<2>((tid >> 2) & 3);
        uint16_t h2 = jangh_level_h16<2>((tid >> 4) & 3);
        uint16_t h3 = jangh_level_h16<2>((tid >> 6) & 3);
        float lv0 = __half2float(*reinterpret_cast<const half*>(&h0)) * kJhScale;
        float lv1 = __half2float(*reinterpret_cast<const half*>(&h1)) * kJhScale;
        float lv2 = __half2float(*reinterpret_cast<const half*>(&h2)) * kJhScale;
        float lv3 = __half2float(*reinterpret_cast<const half*>(&h3)) * kJhScale;
        s_lut2[tid] = (uint16_t)(cvt_f32x2_e2m1x2_moe(lv0, lv1) | (cvt_f32x2_e2m1x2_moe(lv2, lv3) << 8));
    } else {
        constexpr int kLutSz = 1 << (BITS * 2);
        constexpr int kMask = (1 << BITS) - 1;
        if (tid < kLutSz) {
            uint16_t h0 = jangh_level_h16<BITS>(tid & kMask);
            uint16_t h1 = jangh_level_h16<BITS>(tid >> BITS);
            float v0 = __half2float(*reinterpret_cast<const half*>(&h0)) * kJhScale;
            float v1 = __half2float(*reinterpret_cast<const half*>(&h1)) * kJhScale;
            s_lut34[tid] = (uint8_t)cvt_f32x2_e2m1x2_moe(v0, v1);
        }
    }
    __syncthreads();

    int qw = tid >> 4;
    int ql = tid & 15;
    int qw_base = (qw & 1) << 4;
    int c16_ql = ql >> 2;
    int u32_ql = ql & 3;
    int row_words = (K >> 5) * BITS;
    int K_half = K >> 1;
    int K_blk = K >> 5;
    int rel_bit = ql * (8 * BITS);
    int rel_wi = rel_bit >> 5;
    int sh = rel_bit & 31;

    auto load_x_tile = [&](int stage, int start, int k0, int cnt) {
        constexpr int TOT_U4 = BM * 4;
#pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 256) {
            int r = idx >> 2;
            int c16 = idx & 3;
            bool valid = (r < cnt);
            const void* src = x_fp4 + (size_t)(start + (valid ? r : 0)) * K_half + (k0 >> 1) + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        cp_async_commit();
        if (tid < BM) {
            sA_sc[stage][tid] = (tid < cnt)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_sc + (size_t)(start + tid) * K_blk + (k0 >> 5)))
                : 0x7F7F7F7Fu;
        }
    };

    auto prefetch_w_tile = [&](int e, int col0, int k0, uint32_t pw[8]) {
        int w0_idx = (k0 >> 5) * BITS;
        bool ld = (ql < NW);
        int r0 = qw * 8;
        size_t er0 = (size_t)e * N + col0 + r0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            pw[j] = (col0 + r0 + j < N && ld) ? __ldg(tq2_packed + (er0 + j) * row_words + w0_idx + ql) : 0u;
        }
    };

    auto finish_w_row = [&](int wstage, int col0, int j, uint32_t mw_j) {
        int rr = qw * 8 + j;
        uint32_t bits;
        if constexpr (BITS == 4) {
            bits = mw_j;
        } else {
            uint32_t p0 = __shfl_sync(0xffffffffu, mw_j, qw_base + rel_wi);
            uint32_t p1 = (BITS == 3) ? __shfl_sync(0xffffffffu, mw_j, qw_base + ((rel_wi + 1) & 15)) : 0u;
            if constexpr (BITS == 2) bits = p0 >> sh;
            else bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
        }
        uint32_t pk = 0u;
        if (col0 + rr < N) {
            if constexpr (BITS == 2) {
                pk = (uint32_t)s_lut2[bits & 0xFFu] | ((uint32_t)s_lut2[(bits >> 8) & 0xFFu] << 16);
            } else if constexpr (BITS == 3) {
                pk = (uint32_t)s_lut34[bits & 63u] |
                     ((uint32_t)s_lut34[(bits >> 6) & 63u] << 8) |
                     ((uint32_t)s_lut34[(bits >> 12) & 63u] << 16) |
                     ((uint32_t)s_lut34[(bits >> 18) & 63u] << 24);
            } else {
                pk = (uint32_t)s_lut34[bits & 0xFFu] |
                     ((uint32_t)s_lut34[(bits >> 8) & 0xFFu] << 8) |
                     ((uint32_t)s_lut34[(bits >> 16) & 0xFFu] << 16) |
                     ((uint32_t)s_lut34[(bits >> 24) & 0xFFu] << 24);
            }
        }
        *reinterpret_cast<uint32_t*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + u32_ql * 4]) = pk;
    };

    auto mma_ks = [&](int ks_idx, int stage, bool do_m1, float acc[M_ITERS][WN_N8][4]) {
        uint32_t sa0 = (t < 2) ? sA_sc[stage][wm * WM_ROWS + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
        int ar0 = wm * WM_ROWS + la_row;
        uint32_t a0_0, a0_1, a0_2, a0_3;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[stage][ar0][swz64_u4(ar0, ks_idx * 2 + la_half) * 16]);
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        uint32_t sa1 = 0x7F7F7F7Fu;
        if constexpr (M_ITERS > 1) {
            if (do_m1) {
                sa1 = (t < 2) ? sA_sc[stage][wm * WM_ROWS + 16 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                int ar1 = ar0 + 16;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[stage][ar1][swz64_u4(ar1, ks_idx * 2 + la_half) * 16]);
            }
        }
        constexpr int N_PAIRS = WN_N8 / 2;
        constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[stage][br][swz64_u4(br, ks_idx * 2 + lb_half) * 16]);
            if (ks_idx == 0) {
                qmma_sf_16864_e2m1<0, 0, 0, 0>(
                    acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                    a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16864_e2m1<0, 0, 0, 0>(
                    acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                    a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                            a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                            a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            } else {
                qmma_sf_16864_e2m1<2, 0, 2, 0>(
                    acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                    a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16864_e2m1<2, 0, 2, 0>(
                    acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                    a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                            a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                            a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(ctr_ptr, 1);
            if (ti < ntiles) {
                int idx4 = (tile_off + ti) * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        int e = s_meta.x;
        if (e < 0) break;
        int start0 = s_meta.y;
        int tot_cnt = s_meta.z;
        int col0 = s_meta.w * BN;
        for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
            int start = start0 + m_off;
            int cnt = min(BM, tot_cnt - m_off);

            float acc[M_ITERS][WN_N8][4];
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

            load_x_tile(0, start, 0, cnt);
            uint32_t pw[8];
            prefetch_w_tile(e, col0, 0, pw);
#pragma unroll
            for (int j = 0; j < 8; ++j) finish_w_row(0, col0, j, pw[j]);
            cp_async_wait0();
            __syncthreads();

            int stage = 0;
            bool do_wm = (wm * WM_ROWS < cnt);
            bool do_m1 = (M_ITERS > 1) && (wm * WM_ROWS + 16 < cnt);
            for (int k0 = 0; k0 < K; k0 += 128) {
                bool has_next = (k0 + 128 < K);
                if (has_next) {
                    load_x_tile(stage ^ 1, start, k0 + 128, cnt);
                    prefetch_w_tile(e, col0, k0 + 128, pw);
                }
                if (do_wm) mma_ks(0, stage, do_m1, acc);
                if (has_next) {
                    finish_w_row(stage ^ 1, col0, 0, pw[0]);
                    finish_w_row(stage ^ 1, col0, 1, pw[1]);
                    finish_w_row(stage ^ 1, col0, 2, pw[2]);
                    finish_w_row(stage ^ 1, col0, 3, pw[3]);
                }
                if (do_wm) mma_ks(1, stage, do_m1, acc);
                if (has_next) {
                    finish_w_row(stage ^ 1, col0, 4, pw[4]);
                    finish_w_row(stage ^ 1, col0, 5, pw[5]);
                    finish_w_row(stage ^ 1, col0, 6, pw[6]);
                    finish_w_row(stage ^ 1, col0, 7, pw[7]);
                    cp_async_wait0();
                    __syncthreads();
                    stage ^= 1;
                }
            }

            const half* sc_e = tq2_scales + (size_t)e * N;
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * WM_ROWS + mi * 16 >= cnt) continue;
                int r0 = wm * WM_ROWS + mi * 16 + g;
                int r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni) {
                    int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                    if (c_base + 1 >= N) continue;
                    float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvJhScale;
                    float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvJhScale;
                    if (r0 < cnt) {
                        *reinterpret_cast<half2*>(&out_f16[(size_t)(start + r0) * N + c_base]) =
                            __floats2half2_rn(acc[mi][ni][0] * s0, acc[mi][ni][1] * s1);
                    }
                    if (r1 < cnt) {
                        *reinterpret_cast<half2*>(&out_f16[(size_t)(start + r1) * N + c_base]) =
                            __floats2half2_rn(acc[mi][ni][2] * s0, acc[mi][ni][3] * s1);
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <int BITS>
__global__ void __launch_bounds__(512, 1) k_jangh_pf_fp4_bm256_tc(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sc,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ tq2_packed,
    const half* __restrict__ tq2_scales,
    half* __restrict__ out_f16,
    int N, int K, int bucket
) {
    constexpr int BM = 256;
    constexpr int BN = 128;
    constexpr int BK_BYTES = 64;
    constexpr int M_ITERS = 4;
    constexpr int WN_N8 = 4;
    constexpr int NW = 4 * BITS;
    constexpr float kJhScale = (BITS == 2) ? 4.05f : ((BITS == 3) ? 2.80f : 2.07f);
    constexpr float kInvJhScale = 1.0f / kJhScale;

    extern __shared__ uint8_t smem_jh[];
    uint8_t (*s_x)[BM][BK_BYTES] = reinterpret_cast<uint8_t (*)[BM][BK_BYTES]>(smem_jh);
    uint8_t (*s_w)[BN][BK_BYTES] = reinterpret_cast<uint8_t (*)[BN][BK_BYTES]>(smem_jh + 32768);
    __shared__ uint32_t sA_sc[2][BM];
    __shared__ uint16_t s_lut2[(BITS == 2) ? 256 : 1];
    __shared__ uint8_t s_lut34[(BITS == 2) ? 1 : (1 << (BITS * 2))];
    __shared__ int4 s_meta;

    int ntiles = d_num_tiles[bucket];
    if (ntiles == 0) return;
    int tile_off = d_num_tiles[3 + bucket];
    int32_t* ctr_ptr = d_tile_ctr + bucket;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm = warp >> 2;
    int wn = warp & 3;
    int g = lane >> 2;
    int t = lane & 3;
    int la_row = lane & 15;
    int la_half = lane >> 4;
    int lb_row = lane & 7;
    int lb_half = (lane >> 3) & 1;
    int lb_pair = lane >> 4;

    if constexpr (BITS == 2) {
        if (tid < 256) {
            uint16_t h0 = jangh_level_h16<2>(tid & 3);
            uint16_t h1 = jangh_level_h16<2>((tid >> 2) & 3);
            uint16_t h2 = jangh_level_h16<2>((tid >> 4) & 3);
            uint16_t h3 = jangh_level_h16<2>((tid >> 6) & 3);
            s_lut2[tid] = (uint16_t)(
                cvt_f32x2_e2m1x2_moe(__half2float(*reinterpret_cast<const half*>(&h0)) * kJhScale,
                                     __half2float(*reinterpret_cast<const half*>(&h1)) * kJhScale) |
                (cvt_f32x2_e2m1x2_moe(__half2float(*reinterpret_cast<const half*>(&h2)) * kJhScale,
                                      __half2float(*reinterpret_cast<const half*>(&h3)) * kJhScale) << 8));
        }
    } else {
        constexpr int kLutSz = 1 << (BITS * 2);
        constexpr int kMask = (1 << BITS) - 1;
        if (tid < kLutSz) {
            uint16_t h0 = jangh_level_h16<BITS>(tid & kMask);
            uint16_t h1 = jangh_level_h16<BITS>(tid >> BITS);
            s_lut34[tid] = (uint8_t)cvt_f32x2_e2m1x2_moe(
                __half2float(*reinterpret_cast<const half*>(&h0)) * kJhScale,
                __half2float(*reinterpret_cast<const half*>(&h1)) * kJhScale);
        }
    }
    __syncthreads();

    int qw = tid >> 4;
    int ql = tid & 15;
    int qw_base = (qw & 1) << 4;
    int c16_ql = ql >> 2;
    int u32_ql = ql & 3;
    int row_words = (K >> 5) * BITS;
    int K_half = K >> 1;
    int K_blk = K >> 5;
    int rel_bit = ql * (8 * BITS);
    int rel_wi = rel_bit >> 5;
    int sh = rel_bit & 31;

    auto load_x_tile = [&](int stage, int start, int k0, int cnt) {
        constexpr int TOT_U4 = BM * 4;
#pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 512) {
            int r = idx >> 2;
            int c16 = idx & 3;
            bool valid = (r < cnt);
            const void* src = x_fp4 + (size_t)(start + (valid ? r : 0)) * K_half + (k0 >> 1) + c16 * 16;
            cp_async16(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
        }
        cp_async_commit();
        if (tid < BM) {
            sA_sc[stage][tid] = (tid < cnt)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_sc + (size_t)(start + tid) * K_blk + (k0 >> 5)))
                : 0x7F7F7F7Fu;
        }
    };

    auto prefetch_w_tile = [&](int e, int col0, int k0, uint32_t pw[4]) {
        int w0_idx = (k0 >> 5) * BITS;
        bool ld = (ql < NW);
        int r0 = qw * 4;
        size_t er0 = (size_t)e * N + col0 + r0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pw[j] = (col0 + r0 + j < N && ld) ? __ldg(tq2_packed + (er0 + j) * row_words + w0_idx + ql) : 0u;
        }
    };

    auto finish_w_row = [&](int wstage, int col0, int j, uint32_t mw_j) {
        int rr = qw * 4 + j;
        uint32_t bits;
        if constexpr (BITS == 4) {
            bits = mw_j;
        } else {
            uint32_t p0 = __shfl_sync(0xffffffffu, mw_j, qw_base + rel_wi);
            uint32_t p1 = (BITS == 3) ? __shfl_sync(0xffffffffu, mw_j, qw_base + ((rel_wi + 1) & 15)) : 0u;
            if constexpr (BITS == 2) bits = p0 >> sh;
            else bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
        }
        uint32_t pk = 0u;
        if (col0 + rr < N) {
            if constexpr (BITS == 2) {
                pk = (uint32_t)s_lut2[bits & 0xFFu] | ((uint32_t)s_lut2[(bits >> 8) & 0xFFu] << 16);
            } else if constexpr (BITS == 3) {
                pk = (uint32_t)s_lut34[bits & 63u] |
                     ((uint32_t)s_lut34[(bits >> 6) & 63u] << 8) |
                     ((uint32_t)s_lut34[(bits >> 12) & 63u] << 16) |
                     ((uint32_t)s_lut34[(bits >> 18) & 63u] << 24);
            } else {
                pk = (uint32_t)s_lut34[bits & 0xFFu] |
                     ((uint32_t)s_lut34[(bits >> 8) & 0xFFu] << 8) |
                     ((uint32_t)s_lut34[(bits >> 16) & 0xFFu] << 16) |
                     ((uint32_t)s_lut34[(bits >> 24) & 0xFFu] << 24);
            }
        }
        *reinterpret_cast<uint32_t*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + u32_ql * 4]) = pk;
    };

    auto mma_ks = [&](int ks_idx, int stage, int cnt, float acc[M_ITERS][WN_N8][4]) {
        uint32_t a0_r[M_ITERS], a1_r[M_ITERS], a2_r[M_ITERS], a3_r[M_ITERS], sa_r[M_ITERS];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            int m0 = wm * 64 + mi * 16;
            if (m0 < cnt) {
                sa_r[mi] = (t < 2) ? sA_sc[stage][m0 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                int ar = m0 + la_row;
                ldmatrix_x4(a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi],
                            &s_x[stage][ar][swz64_u4(ar, ks_idx * 2 + la_half) * 16]);
            } else {
                a0_r[mi] = 0u; a1_r[mi] = 0u; a2_r[mi] = 0u; a3_r[mi] = 0u; sa_r[mi] = 0x7F7F7F7Fu;
            }
        }
        constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            int br = wn * 32 + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[stage][br][swz64_u4(br, ks_idx * 2 + lb_half) * 16]);
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * 64 + mi * 16 < cnt) {
                    if (ks_idx == 0) {
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b0, b1, sa_r[mi], kSbUnit);
                        qmma_sf_16864_e2m1<0, 0, 0, 0>(
                            acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b2, b3, sa_r[mi], kSbUnit);
                    } else {
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b0, b1, sa_r[mi], kSbUnit);
                        qmma_sf_16864_e2m1<2, 0, 2, 0>(
                            acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                            a0_r[mi], a1_r[mi], a2_r[mi], a3_r[mi], b2, b3, sa_r[mi], kSbUnit);
                    }
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(ctr_ptr, 1);
            if (ti < ntiles) {
                int idx4 = (tile_off + ti) * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        int e = s_meta.x;
        if (e < 0) break;
        int start0 = s_meta.y;
        int tot_cnt = s_meta.z;
        int col0 = s_meta.w * BN;
        for (int m_off = 0; m_off < tot_cnt; m_off += BM) {
            int start = start0 + m_off;
            int cnt = min(BM, tot_cnt - m_off);

            float acc[M_ITERS][WN_N8][4];
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

            load_x_tile(0, start, 0, cnt);
            uint32_t pw[4];
            prefetch_w_tile(e, col0, 0, pw);
#pragma unroll
            for (int j = 0; j < 4; ++j) finish_w_row(0, col0, j, pw[j]);
            cp_async_wait0();
            __syncthreads();

            int stage = 0;
            bool do_wm = (wm * 64 < cnt);
            for (int k0 = 0; k0 < K; k0 += 128) {
                bool has_next = (k0 + 128 < K);
                if (has_next) {
                    load_x_tile(stage ^ 1, start, k0 + 128, cnt);
                    prefetch_w_tile(e, col0, k0 + 128, pw);
                }
                if (do_wm) mma_ks(0, stage, cnt, acc);
                if (has_next) {
                    finish_w_row(stage ^ 1, col0, 0, pw[0]);
                    finish_w_row(stage ^ 1, col0, 1, pw[1]);
                }
                if (do_wm) mma_ks(1, stage, cnt, acc);
                if (has_next) {
                    finish_w_row(stage ^ 1, col0, 2, pw[2]);
                    finish_w_row(stage ^ 1, col0, 3, pw[3]);
                    cp_async_wait0();
                    __syncthreads();
                    stage ^= 1;
                }
            }

            const half* sc_e = tq2_scales + (size_t)e * N;
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * 64 + mi * 16 >= cnt) continue;
                int r0 = wm * 64 + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni) {
                    int c_base = col0 + wn * 32 + ni * 8 + t * 2;
                    if (c_base + 1 >= N) continue;
                    float s0 = __half2float(__ldg(sc_e + c_base + 0)) * kInvJhScale;
                    float s1 = __half2float(__ldg(sc_e + c_base + 1)) * kInvJhScale;
                    if (r0 < cnt) *reinterpret_cast<half2*>(&out_f16[(size_t)(start + r0) * N + c_base]) = __floats2half2_rn(acc[mi][ni][0] * s0, acc[mi][ni][1] * s1);
                    if (r1 < cnt) *reinterpret_cast<half2*>(&out_f16[(size_t)(start + r1) * N + c_base]) = __floats2half2_rn(acc[mi][ni][2] * s0, acc[mi][ni][3] * s1);
                }
            }
            __syncthreads();
        }
    }
}

template <int SB, int S1, int S2, int S3, uint32_t ML, bool PairMode, int BN>
static void launch_jangt_pf_fp4_bm256_rate(
    int sm_count, int bucket, cudaStream_t s,
    const uint8_t* x_fp4, const uint8_t* x_sc, const half* x_raw,
    const MoeWs& ws,
    const uint32_t* w0p, const float* w0s, const int32_t* w0oc, const half* w0wo,
    const uint32_t* w1p, const float* w1s, const int32_t* w1oc, const half* w1wo,
    half* out_f16, float inv_sd0, float inv_sd1, float neg_mu_inv0, float neg_mu_inv1,
    int N, int K, int W, int topk, int n_out, float swiglu_lim, bool x_is_sorted,
    uint8_t* out_mid_fp4, uint8_t* out_mid_sc
) {
    constexpr size_t kRawStride = ((size_t)SB + 2ULL) & ~1ULL;
    constexpr size_t kWrawSlots = PairMode ? 4ULL : 2ULL;
    constexpr size_t kDynSmem = 49152ULL + kWrawSlots * (size_t)BN * kRawStride * 4ULL;
    auto fn = k_jangt_pf_fp4_bm256_tc<SB, S1, S2, S3, ML, PairMode, BN>;
    static std::once_flag once[16];
    int dev = 0; cudaGetDevice(&dev);
    int dslot = (dev >= 0 && dev < 16) ? dev : 0;
    int smem_bytes = (int)kDynSmem;
    std::call_once(once[dslot], [fn, smem_bytes]() {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    });
    fn<<<sm_count, 512, kDynSmem, s>>>(
        x_fp4, x_sc, x_raw, ws.sorted_slots, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
        w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16,
        inv_sd0, inv_sd1, neg_mu_inv0, neg_mu_inv1,
        N, K, W, topk, n_out, swiglu_lim, x_is_sorted, bucket, out_mid_fp4, out_mid_sc
    );
}

template <int SB, int S1, int S2, int S3, uint32_t ML, bool PairMode, int BM, int BN>
static void launch_jangt_pf_fp4_rate(
    int grid, int bucket, cudaStream_t s,
    const uint8_t* x_fp4, const uint8_t* x_sc, const half* x_raw,
    const MoeWs& ws,
    const uint32_t* w0p, const float* w0s, const int32_t* w0oc, const half* w0wo,
    const uint32_t* w1p, const float* w1s, const int32_t* w1oc, const half* w1wo,
    half* out_f16, float inv_sd0, float inv_sd1, float neg_mu_inv0, float neg_mu_inv1,
    int N, int K, int W, int topk, int n_out, float swiglu_lim, bool x_is_sorted,
    uint8_t* out_mid_fp4, uint8_t* out_mid_sc
) {
    constexpr size_t kRawStride = ((size_t)SB + 2ULL) & ~1ULL;
    constexpr size_t kBaseSmem = 2ULL * (size_t)(BM + BN) * 64ULL;
    constexpr size_t kWrawBytes = (size_t)BN * kRawStride * 4ULL;
    constexpr size_t kSmemBudget = (BM == 32 && BN == 64) ? 19968ULL : 44032ULL;
    constexpr bool kRing3Pair = PairMode && ((kBaseSmem + 3ULL * kWrawBytes) <= kSmemBudget);
    constexpr bool kDbWraw = !PairMode && ((kBaseSmem + 2ULL * kWrawBytes) <= kSmemBudget);
    constexpr size_t kWrawSlots = kRing3Pair ? 3ULL : ((PairMode || kDbWraw) ? 2ULL : 1ULL);
    constexpr size_t kDynSmem = kBaseSmem + kWrawSlots * kWrawBytes;
    auto fn = k_jangt_pf_fp4_tc<SB, S1, S2, S3, ML, PairMode, BM, BN>;
    if constexpr (kDynSmem > 36864ULL) {
        static std::once_flag once[16];
        int dev = 0; cudaGetDevice(&dev);
        int dslot = (dev >= 0 && dev < 16) ? dev : 0;
        int smem_bytes = (int)kDynSmem;
        std::call_once(once[dslot], [fn, smem_bytes]() {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        });
    }
    fn<<<grid, 256, kDynSmem, s>>>(
        x_fp4, x_sc, x_raw, ws.sorted_slots, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
        w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16,
        inv_sd0, inv_sd1, neg_mu_inv0, neg_mu_inv1,
        N, K, W, topk, n_out, swiglu_lim, x_is_sorted, bucket, out_mid_fp4, out_mid_sc
    );
}

template <bool PairMode, int BM, int BN>
static void dispatch_jangt_pf_fp4_one(
    int bits_x2, int bucket, cudaStream_t s,
    const uint8_t* x_fp4, const uint8_t* x_sc, const half* x_raw,
    const MoeWs& ws,
    const uint32_t* w0p, const float* w0s, const int32_t* w0oc, const half* w0wo,
    const uint32_t* w1p, const float* w1s, const int32_t* w1oc, const half* w1wo,
    half* out_f16, int N, int K, int W, int topk, int n_out, float swiglu_lim, bool x_is_sorted,
    uint8_t* out_mid_fp4, uint8_t* out_mid_sc
) {
    JangtConsts jc = get_jangt_consts(bits_x2);
    float nmi0 = -jc.mu0 * jc.isd0;
    float nmi1 = -jc.mu1 * jc.isd1;
    if constexpr (BM == 256) {
        switch (bits_x2) {
            case 2: launch_jangt_pf_fp4_bm256_rate<8, 2, 4, 6, 590428815u, PairMode, BN>(ws.sm_count, bucket, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.isd0, jc.isd1, nmi0, nmi1, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc); break;
            case 3: launch_jangt_pf_fp4_bm256_rate<12, 2, 6, 8, 2124823417u, PairMode, BN>(ws.sm_count, bucket, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.isd0, jc.isd1, nmi0, nmi1, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc); break;
            case 4: launch_jangt_pf_fp4_bm256_rate<16, 4, 8, 12, 636231159u, PairMode, BN>(ws.sm_count, bucket, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.isd0, jc.isd1, nmi0, nmi1, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc); break;
            case 5: launch_jangt_pf_fp4_bm256_rate<20, 4, 10, 14, 636231159u, PairMode, BN>(ws.sm_count, bucket, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.isd0, jc.isd1, nmi0, nmi1, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc); break;
            default: launch_jangt_pf_fp4_bm256_rate<24, 6, 12, 18, 668265263u, PairMode, BN>(ws.sm_count, bucket, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.isd0, jc.isd1, nmi0, nmi1, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc); break;
        }
    } else {
        int grid = ws.sm_count * ((BM == 32 && BN == 64) ? ((bits_x2 <= 3) ? 4 : 3) : 2);
        switch (bits_x2) {
            case 2: launch_jangt_pf_fp4_rate<8, 2, 4, 6, 590428815u, PairMode, BM, BN>(grid, bucket, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.isd0, jc.isd1, nmi0, nmi1, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc); break;
            case 3: launch_jangt_pf_fp4_rate<12, 2, 6, 8, 2124823417u, PairMode, BM, BN>(grid, bucket, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.isd0, jc.isd1, nmi0, nmi1, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc); break;
            case 4: launch_jangt_pf_fp4_rate<16, 4, 8, 12, 636231159u, PairMode, BM, BN>(grid, bucket, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.isd0, jc.isd1, nmi0, nmi1, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc); break;
            case 5: launch_jangt_pf_fp4_rate<20, 4, 10, 14, 636231159u, PairMode, BM, BN>(grid, bucket, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.isd0, jc.isd1, nmi0, nmi1, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc); break;
            default: launch_jangt_pf_fp4_rate<24, 6, 12, 18, 668265263u, PairMode, BM, BN>(grid, bucket, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, jc.isd0, jc.isd1, nmi0, nmi1, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc); break;
        }
    }
}

template <bool PairMode>
static void dispatch_jangt_pf_fp4_bucketed(
    int bits_x2, int routes, cudaStream_t s,
    const uint8_t* x_fp4, const uint8_t* x_sc, const half* x_raw,
    const MoeWs& ws,
    const uint32_t* w0p, const float* w0s, const int32_t* w0oc, const half* w0wo,
    const uint32_t* w1p, const float* w1s, const int32_t* w1oc, const half* w1wo,
    half* out_f16, int N, int K, int W, int topk, int n_out, float swiglu_lim, bool x_is_sorted,
    bool use_bm256, bool use_b0_n64,
    uint8_t* out_mid_fp4, uint8_t* out_mid_sc
) {
    if (use_b0_n64) {
        dispatch_jangt_pf_fp4_one<PairMode, 32, 64>(bits_x2, 0, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc);
    } else {
        dispatch_jangt_pf_fp4_one<PairMode, 32, 128>(bits_x2, 0, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc);
    }
    if (routes > 32) {
        if (use_bm256) {
            if constexpr (PairMode) {
                dispatch_jangt_pf_fp4_one<true, 128, 64>(bits_x2, 1, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc);
            } else {
                dispatch_jangt_pf_fp4_one<false, 128, 128>(bits_x2, 1, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc);
            }
        } else if constexpr (PairMode) {
            if (bits_x2 <= 4) {
                dispatch_jangt_pf_fp4_one<true, 64, 128>(bits_x2, 1, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc);
            } else {
                dispatch_jangt_pf_fp4_one<true, 64, 64>(bits_x2, 1, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc);
            }
        } else {
            dispatch_jangt_pf_fp4_one<false, 64, 128>(bits_x2, 1, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc);
        }
    }
    if (routes > (use_bm256 ? 128 : 64)) {
        if (use_bm256) {
            if constexpr (PairMode) {
                dispatch_jangt_pf_fp4_one<true, 256, 64>(bits_x2, 2, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc);
            } else {
                dispatch_jangt_pf_fp4_one<false, 256, 128>(bits_x2, 2, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc);
            }
        } else if constexpr (PairMode) {
            dispatch_jangt_pf_fp4_one<true, 128, 64>(bits_x2, 2, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc);
        } else {
            dispatch_jangt_pf_fp4_one<false, 128, 128>(bits_x2, 2, s, x_fp4, x_sc, x_raw, ws, w0p, w0s, w0oc, w0wo, w1p, w1s, w1oc, w1wo, out_f16, N, K, W, topk, n_out, swiglu_lim, x_is_sorted, out_mid_fp4, out_mid_sc);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_group_decode_experts_spark_split(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ grp_sp_exp,
    int32_t* __restrict__ grp_sp_cnt,
    int32_t* __restrict__ grp_sp_slots,
    int32_t* __restrict__ grp_tc_exp,
    int32_t* __restrict__ grp_tc_cnt,
    int32_t* __restrict__ grp_tc_slots,
    int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    int routes,
    int E,
    int tc_min_cnt
) {
    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_exp_g0[384];
    __shared__ int32_t s_route_pos[576];
    __shared__ int32_t s_ng_sp;
    __shared__ int32_t s_ng_tc;

    int tid = threadIdx.x;
    for (int e = tid; e < 384; e += 256) s_cnt[e] = 0;
    if (tid == 0) {
        s_ng_sp = 0;
        s_ng_tc = 0;
        if (d_tile_ctr) {
            d_tile_ctr[0] = 0; d_tile_ctr[1] = 0;
            d_tile_ctr[2] = 0; d_tile_ctr[3] = 0;
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        int e = topk_ids[r];
        if (e >= 0 && e < E) {
            s_route_pos[r] = atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    for (int e = tid; e < E; e += 256) {
        int c = s_cnt[e];
        if (c > 0) {
            int n_g = (c + 15) >> 4;
            if (c < tc_min_cnt) {
                int g0 = atomicAdd(&s_ng_sp, n_g);
                s_exp_g0[e] = g0;
                for (int k = 0; k < n_g; ++k) {
                    grp_sp_exp[g0 + k] = e;
                    grp_sp_cnt[g0 + k] = min(16, c - k * 16);
                }
            } else {
                int g0 = atomicAdd(&s_ng_tc, n_g);
                s_exp_g0[e] = g0;
                for (int k = 0; k < n_g; ++k) {
                    grp_tc_exp[g0 + k] = e;
                    grp_tc_cnt[g0 + k] = min(16, c - k * 16);
                }
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        int e = topk_ids[r];
        if (e >= 0 && e < E) {
            int c = s_cnt[e];
            int p = s_route_pos[r];
            int g = s_exp_g0[e] + (p >> 4);
            if (c < tc_min_cnt) {
                grp_sp_slots[g * 16 + (p & 15)] = r;
            } else {
                grp_tc_slots[g * 16 + (p & 15)] = r;
            }
        }
    }
    if (tid == 0) {
        d_num_grps[0] = s_ng_sp;
        d_num_grps[1] = s_ng_tc;
    }
}

__global__ void __launch_bounds__(256, 4) k_group_decode_experts_spark(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ grp_exp,
    int32_t* __restrict__ grp_cnt,
    int32_t* __restrict__ grp_slots,
    int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    int routes,
    int E
) {
    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_exp_g0[384];
    __shared__ int32_t s_route_pos[576];
    __shared__ int32_t s_ng;

    int tid = threadIdx.x;
    for (int e = tid; e < 384; e += 256) s_cnt[e] = 0;
    if (tid == 0) {
        s_ng = 0;
        if (d_tile_ctr) { d_tile_ctr[0] = 0; d_tile_ctr[1] = 0; }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        int e = topk_ids[r];
        if (e >= 0 && e < E) {
            s_route_pos[r] = atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    for (int e = tid; e < E; e += 256) {
        int c = s_cnt[e];
        if (c >= 2) {
            int n_g = (c + 15) >> 4;
            int g0 = atomicAdd(&s_ng, n_g);
            s_exp_g0[e] = g0;
            for (int k = 0; k < n_g; ++k) {
                grp_exp[g0 + k] = e;
                grp_cnt[g0 + k] = min(16, c - k * 16);
            }
        }
    }
    __syncthreads();
    for (int e = tid; e < E; e += 256) {
        int c = s_cnt[e];
        if (c == 1) {
            int g0 = atomicAdd(&s_ng, 1);
            s_exp_g0[e] = g0;
            grp_exp[g0] = e;
            grp_cnt[g0] = 1;
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        int e = topk_ids[r];
        if (e >= 0 && e < E) {
            int p = s_route_pos[r];
            int g = s_exp_g0[e] + (p >> 4);
            grp_slots[g * 16 + (p & 15)] = r;
        }
    }
    if (tid == 0) d_num_grps[0] = s_ng;
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(64, (STEP_BITS <= 12) ? 10 : 8) k_jangt_pair_swiglu_grouped_spark(
    const half2* __restrict__ x_h2,
    const float* __restrict__ x_sc,
    const float* __restrict__ x_bias,
    const half* __restrict__ x_raw,
    const float* __restrict__ pre_xout_g,
    const float* __restrict__ pre_xout_u,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ g_packed,
    const float* __restrict__ g_scale,
    const int32_t* __restrict__ g_ocol,
    const half* __restrict__ g_wout,
    const uint32_t* __restrict__ u_packed,
    const float* __restrict__ u_scale,
    const int32_t* __restrict__ u_ocol,
    const half* __restrict__ u_wout,
    half* __restrict__ mid_out,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_per_route
) {
    int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    constexpr int CHUNK_WORDS = 4 * STEP_BITS + 1;
    constexpr int CHUNK_STRIDE = 4 * STEP_BITS + 4;
    constexpr int N_U4 = STEP_BITS;
    constexpr int N_LD = (CHUNK_WORDS + 31) >> 5;
    constexpr int MAX_TILE_W = 20 * STEP_BITS + 4;
    constexpr int WARP_WORDS = 2 * (MAX_TILE_W > CHUNK_STRIDE ? MAX_TILE_W : CHUNK_STRIDE);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wid = (int)blockIdx.x * 2 + warp;
    int n_warps_grid = (int)gridDim.x * 2;
    int n_tiles = (N + 1) >> 1;
    int total_tiles = n_grp * n_tiles;
    int n_groups8 = K >> 3;
    int lbit = lane * STEP_BITS;
    int lwi = lbit >> 5;
    int lsh = lbit & 31;
    bool aligned_u2 = ((W & 1) == 0);

    __shared__ alignas(16) uint32_t s_tile_g[2][WARP_WORDS];
    __shared__ alignas(16) uint32_t s_tile_u[2][WARP_WORDS];
    uint32_t* sg_w = s_tile_g[warp];
    uint32_t* su_w = s_tile_u[warp];

    bool whole = (K == 5120) && (W <= MAX_TILE_W) && ((W & 1) == 0) && ((N & 1) == 0) &&
                 (((uintptr_t)g_packed & 15u) == 0u) && (((uintptr_t)u_packed & 15u) == 0u);

    auto load_pair_chunk = [&](const uint32_t* gp, const uint32_t* up, int w_chunk, bool row_aligned16, bool keep_l2 = false) {
        if (aligned_u2) {
            if (row_aligned16) {
                if (lane < N_U4) {
                    int idx = w_chunk + (lane << 2);
                    uint4 vg = make_uint4(0u, 0u, 0u, 0u);
                    uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                    if (idx + 3 < W) {
                        vg = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(gp + idx)) : ld_s_u4(gp + idx);
                        vu = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(up + idx)) : ld_s_u4(up + idx);
                    } else if (idx < W) {
                        vg.x = gp[idx]; vu.x = up[idx];
                        if (idx + 1 < W) { vg.y = gp[idx + 1]; vu.y = up[idx + 1]; }
                        if (idx + 2 < W) { vg.z = gp[idx + 2]; vu.z = up[idx + 2]; }
                    }
                    *reinterpret_cast<uint4*>(&sg_w[lane << 2]) = vg;
                    *reinterpret_cast<uint4*>(&su_w[lane << 2]) = vu;
                }
                if (lane == 0) {
                    int tail = w_chunk + 4 * STEP_BITS;
                    sg_w[4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(gp + tail) : ld_s_u32(gp + tail)) : 0u;
                    su_w[4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(up + tail) : ld_s_u32(up + tail)) : 0u;
                }
            } else {
                if (lane == 0) {
                    uint2 lg = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(gp + w_chunk)) : ld_s_u2(gp + w_chunk)) : make_uint2(0u, 0u);
                    uint2 lu = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(up + w_chunk)) : ld_s_u2(up + w_chunk)) : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sg_w[0]) = lg;
                    *reinterpret_cast<uint2*>(&su_w[0]) = lu;
                }
                if (lane < N_U4) {
                    int idx = w_chunk + 2 + (lane << 2);
                    uint4 vg = make_uint4(0u, 0u, 0u, 0u);
                    uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                    if (idx + 3 < W) {
                        vg = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(gp + idx)) : ld_s_u4(gp + idx);
                        vu = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(up + idx)) : ld_s_u4(up + idx);
                    } else if (idx < W) {
                        vg.x = gp[idx]; vu.x = up[idx];
                        if (idx + 1 < W) { vg.y = gp[idx + 1]; vu.y = up[idx + 1]; }
                        if (idx + 2 < W) { vg.z = gp[idx + 2]; vu.z = up[idx + 2]; }
                    }
                    int sw = 2 + (lane << 2);
                    *reinterpret_cast<uint2*>(&sg_w[sw + 0]) = make_uint2(vg.x, vg.y);
                    *reinterpret_cast<uint2*>(&sg_w[sw + 2]) = make_uint2(vg.z, vg.w);
                    *reinterpret_cast<uint2*>(&su_w[sw + 0]) = make_uint2(vu.x, vu.y);
                    *reinterpret_cast<uint2*>(&su_w[sw + 2]) = make_uint2(vu.z, vu.w);
                }
            }
        } else {
#pragma unroll
            for (int it = 0; it < N_LD; ++it) {
                int wi = it * 32 + lane;
                if (wi < CHUNK_WORDS) {
                    int idx = w_chunk + wi;
                    sg_w[wi] = (idx < W) ? (keep_l2 ? __ldg(gp + idx) : ld_s_u32(gp + idx)) : 0u;
                    su_w[wi] = (idx < W) ? (keep_l2 ? __ldg(up + idx) : ld_s_u32(up + idx)) : 0u;
                }
            }
        }
        __syncwarp();
    };

    auto apply_outliers_lane0 = [&](int e, size_t er, int sl, float& vg, float& vu) {
        if constexpr (HAS_OUTLIERS) {
            if (pre_xout_g != nullptr && pre_xout_u != nullptr && n_out == 4) {
                float4 xg = __ldg(reinterpret_cast<const float4*>(pre_xout_g + (size_t)sl * 8));
                float4 xu = __ldg(reinterpret_cast<const float4*>(pre_xout_u + (size_t)sl * 8));
                uint2 gw2 = __ldg(reinterpret_cast<const uint2*>(g_wout + er * 4));
                uint2 uw2 = __ldg(reinterpret_cast<const uint2*>(u_wout + er * 4));
                float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gw2.x));
                float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gw2.y));
                float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uw2.x));
                float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uw2.y));
                vg = fmaf(xg.x, g0.x, fmaf(xg.y, g0.y, fmaf(xg.z, g1.x, fmaf(xg.w, g1.y, vg))));
                vu = fmaf(xu.x, u0.x, fmaf(xu.y, u0.y, fmaf(xu.z, u1.x, fmaf(xu.w, u1.y, vu))));
            } else if (pre_xout_g != nullptr && pre_xout_u != nullptr && n_out <= 8) {
                for (int oj = 0; oj < n_out; ++oj) {
                    vg = fmaf(__ldg(pre_xout_g + (size_t)sl * 8 + oj), __half2float(__ldg(g_wout + er * n_out + oj)), vg);
                    vu = fmaf(__ldg(pre_xout_u + (size_t)sl * 8 + oj), __half2float(__ldg(u_wout + er * n_out + oj)), vu);
                }
            } else {
                int tok = sl / topk;
                for (int oj = 0; oj < n_out; ++oj) {
                    int cg = g_ocol ? __ldg(g_ocol + (size_t)e * n_out + oj) : -1;
                    int cu = u_ocol ? __ldg(u_ocol + (size_t)e * n_out + oj) : -1;
                    if (cg >= 0) vg = fmaf(__half2float(__ldg(x_raw + (size_t)tok * K + cg)), __half2float(__ldg(g_wout + er * n_out + oj)), vg);
                    if (cu >= 0) vu = fmaf(__half2float(__ldg(x_raw + (size_t)tok * K + cu)), __half2float(__ldg(u_wout + er * n_out + oj)), vu);
                }
            }
        }
    };

    int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 2048) ? 4 : 2) : 1;
    int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
    if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
    int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

    while (tidx < total_tiles) {
        int grp = tidx / n_tiles;
        int nt = tidx - grp * n_tiles;
        int row0 = nt * 2;
        int e = __ldg(grp_exp + grp);
        int cnt = __ldg(grp_cnt + grp);

        if (whole) {
            size_t base_w = ((size_t)e * N + row0) * W;
            const uint4* g4 = reinterpret_cast<const uint4*>(g_packed + base_w);
            const uint4* u4 = reinterpret_cast<const uint4*>(u_packed + base_w);
            int total_u4 = W >> 1;
            int u = lane;
            for (; u + 96 < total_u4; u += 128) {
                uint4 ga = ld_s_u4_256(g4 + u), ua = ld_s_u4_256(u4 + u);
                uint4 gb = ld_s_u4_256(g4 + u + 32), ub = ld_s_u4_256(u4 + u + 32);
                uint4 gc = ld_s_u4_256(g4 + u + 64), uc = ld_s_u4_256(u4 + u + 64);
                uint4 gd = ld_s_u4_256(g4 + u + 96), ud = ld_s_u4_256(u4 + u + 96);
                reinterpret_cast<uint4*>(sg_w)[u] = ga; reinterpret_cast<uint4*>(su_w)[u] = ua;
                reinterpret_cast<uint4*>(sg_w)[u + 32] = gb; reinterpret_cast<uint4*>(su_w)[u + 32] = ub;
                reinterpret_cast<uint4*>(sg_w)[u + 64] = gc; reinterpret_cast<uint4*>(su_w)[u + 64] = uc;
                reinterpret_cast<uint4*>(sg_w)[u + 96] = gd; reinterpret_cast<uint4*>(su_w)[u + 96] = ud;
            }
            for (; u < total_u4; u += 32) {
                reinterpret_cast<uint4*>(sg_w)[u] = ld_s_u4_256(g4 + u);
                reinterpret_cast<uint4*>(su_w)[u] = ld_s_u4_256(u4 + u);
            }
            __syncwarp();
        }

        if (whole && cnt == 1) {
            int sl = __ldg(grp_slots + grp * 16);
            int xi = x_per_route ? sl : (sl / topk);
            float xsc = __ldg(x_sc + xi);
            float xb = __ldg(x_bias + xi);
            const half2* xh = x_h2 + (size_t)xi * (K >> 1);
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

            for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                half2 gh0 = __floats2half2_rn(0.0f, 0.0f), uh0 = __floats2half2_rn(0.0f, 0.0f);
                half2 gh1 = __floats2half2_rn(0.0f, 0.0f), uh1 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int g8 = g8_chunk + sub * 32 + lane;
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                    half2 x0 = *reinterpret_cast<const half2*>(&xv.x);
                    half2 x1 = *reinterpret_cast<const half2*>(&xv.y);
                    half2 x2 = *reinterpret_cast<const half2*>(&xv.z);
                    half2 x3 = *reinterpret_cast<const half2*>(&xv.w);

                    int sw0 = w_chunk + sub * STEP_BITS + lwi;
                    {
                        uint32_t gw0 = sg_w[sw0];
                        uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[sw0 + 1] : 0u;
                        uint32_t gb = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>(gb & 0xFFFu), x0, gh0);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu), x1, gh0);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu), x2, gh0);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu), x3, gh0);

                        uint32_t uw0 = su_w[sw0];
                        uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[sw0 + 1] : 0u;
                        uint32_t ub = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>(ub & 0xFFFu), x0, uh0);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu), x1, uh0);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu), x2, uh0);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu), x3, uh0);
                    }
                    {
                        uint32_t gw0 = sg_w[W + sw0];
                        uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[W + sw0 + 1] : 0u;
                        uint32_t gb = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>(gb & 0xFFFu), x0, gh1);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu), x1, gh1);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu), x2, gh1);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu), x3, gh1);

                        uint32_t uw0 = su_w[W + sw0];
                        uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[W + sw0 + 1] : 0u;
                        uint32_t ub = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>(ub & 0xFFFu), x0, uh1);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu), x1, uh1);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu), x2, uh1);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu), x3, uh1);
                    }
                }
                float2 fg0 = __half22float2(gh0), fu0 = __half22float2(uh0);
                float2 fg1 = __half22float2(gh1), fu1 = __half22float2(uh1);
                ag0 += fg0.x + fg0.y; au0 += fu0.x + fu0.y;
                ag1 += fg1.x + fg1.y; au1 += fu1.x + fu1.y;
            }
            size_t er0 = (size_t)e * N + row0;
            ag0 = (warp_sum(ag0) * xsc + xb) * __ldg(g_scale + er0);
            au0 = (warp_sum(au0) * xsc + xb) * __ldg(u_scale + er0);
            ag1 = (warp_sum(ag1) * xsc + xb) * __ldg(g_scale + er0 + 1);
            au1 = (warp_sum(au1) * xsc + xb) * __ldg(u_scale + er0 + 1);
            if (lane == 0) {
                apply_outliers_lane0(e, er0, sl, ag0, au0);
                apply_outliers_lane0(e, er0 + 1, sl, ag1, au1);
                *reinterpret_cast<half2*>(mid_out + (size_t)sl * N + row0) =
                    __floats2half2_rn(ds_swiglu(ag0, au0, swiglu_limit), ds_swiglu(ag1, au1, swiglu_limit));
            }
        } else if (whole && cnt == 2) {
            int sl0 = __ldg(grp_slots + grp * 16 + 0);
            int sl1 = __ldg(grp_slots + grp * 16 + 1);
            int xi0 = x_per_route ? sl0 : (sl0 / topk);
            int xi1 = x_per_route ? sl1 : (sl1 / topk);
            float ag00 = 0.0f, au00 = 0.0f, ag10 = 0.0f, au10 = 0.0f;
            float ag01 = 0.0f, au01 = 0.0f, ag11 = 0.0f, au11 = 0.0f;
            const half2* xh0 = x_h2 + (size_t)xi0 * (K >> 1);
            const half2* xh1 = x_h2 + (size_t)xi1 * (K >> 1);
            for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                half2 z0 = __floats2half2_rn(0.0f, 0.0f);
                half2 gh00 = z0, uh00 = z0, gh10 = z0, uh10 = z0;
                half2 gh01 = z0, uh01 = z0, gh11 = z0, uh11 = z0;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int g8 = g8_chunk + sub * 32 + lane;
                    int sw0 = w_chunk + sub * STEP_BITS + lwi;
                    uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(xh0 + g8 * 4));
                    uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(xh1 + g8 * 4));
                    half2 x00 = *reinterpret_cast<const half2*>(&xv0.x), x01 = *reinterpret_cast<const half2*>(&xv0.y);
                    half2 x02 = *reinterpret_cast<const half2*>(&xv0.z), x03 = *reinterpret_cast<const half2*>(&xv0.w);
                    half2 x10 = *reinterpret_cast<const half2*>(&xv1.x), x11 = *reinterpret_cast<const half2*>(&xv1.y);
                    half2 x12 = *reinterpret_cast<const half2*>(&xv1.z), x13 = *reinterpret_cast<const half2*>(&xv1.w);
                    {
                        uint32_t gw0 = sg_w[sw0], gw1 = (lsh + SH3 + 12 > 32) ? sg_w[sw0 + 1] : 0u;
                        uint32_t gb = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                        half2 d0 = decode_trellis_raw_h2<MULT>(gb & 0xFFFu);
                        half2 d1 = decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu);
                        half2 d2 = decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu);
                        half2 d3 = decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu);
                        gh00 = __hfma2(d0, x00, gh00); gh00 = __hfma2(d1, x01, gh00);
                        gh00 = __hfma2(d2, x02, gh00); gh00 = __hfma2(d3, x03, gh00);
                        gh01 = __hfma2(d0, x10, gh01); gh01 = __hfma2(d1, x11, gh01);
                        gh01 = __hfma2(d2, x12, gh01); gh01 = __hfma2(d3, x13, gh01);

                        uint32_t uw0 = su_w[sw0], uw1 = (lsh + SH3 + 12 > 32) ? su_w[sw0 + 1] : 0u;
                        uint32_t ub = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                        half2 e0 = decode_trellis_raw_h2<MULT>(ub & 0xFFFu);
                        half2 e1 = decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu);
                        half2 e2 = decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu);
                        half2 e3 = decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu);
                        uh00 = __hfma2(e0, x00, uh00); uh00 = __hfma2(e1, x01, uh00);
                        uh00 = __hfma2(e2, x02, uh00); uh00 = __hfma2(e3, x03, uh00);
                        uh01 = __hfma2(e0, x10, uh01); uh01 = __hfma2(e1, x11, uh01);
                        uh01 = __hfma2(e2, x12, uh01); uh01 = __hfma2(e3, x13, uh01);
                    }
                    {
                        uint32_t gw0 = sg_w[W + sw0], gw1 = (lsh + SH3 + 12 > 32) ? sg_w[W + sw0 + 1] : 0u;
                        uint32_t gb = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                        half2 d0 = decode_trellis_raw_h2<MULT>(gb & 0xFFFu);
                        half2 d1 = decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu);
                        half2 d2 = decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu);
                        half2 d3 = decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu);
                        gh10 = __hfma2(d0, x00, gh10); gh10 = __hfma2(d1, x01, gh10);
                        gh10 = __hfma2(d2, x02, gh10); gh10 = __hfma2(d3, x03, gh10);
                        gh11 = __hfma2(d0, x10, gh11); gh11 = __hfma2(d1, x11, gh11);
                        gh11 = __hfma2(d2, x12, gh11); gh11 = __hfma2(d3, x13, gh11);

                        uint32_t uw0 = su_w[W + sw0], uw1 = (lsh + SH3 + 12 > 32) ? su_w[W + sw0 + 1] : 0u;
                        uint32_t ub = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                        half2 e0 = decode_trellis_raw_h2<MULT>(ub & 0xFFFu);
                        half2 e1 = decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu);
                        half2 e2 = decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu);
                        half2 e3 = decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu);
                        uh10 = __hfma2(e0, x00, uh10); uh10 = __hfma2(e1, x01, uh10);
                        uh10 = __hfma2(e2, x02, uh10); uh10 = __hfma2(e3, x03, uh10);
                        uh11 = __hfma2(e0, x10, uh11); uh11 = __hfma2(e1, x11, uh11);
                        uh11 = __hfma2(e2, x12, uh11); uh11 = __hfma2(e3, x13, uh11);
                    }
                }
                float2 f00 = __half22float2(gh00), f01 = __half22float2(uh00);
                float2 f10 = __half22float2(gh10), f11 = __half22float2(uh10);
                float2 g00 = __half22float2(gh01), g01 = __half22float2(uh01);
                float2 g10 = __half22float2(gh11), g11 = __half22float2(uh11);
                ag00 += f00.x + f00.y; au00 += f01.x + f01.y;
                ag10 += f10.x + f10.y; au10 += f11.x + f11.y;
                ag01 += g00.x + g00.y; au01 += g01.x + g01.y;
                ag11 += g10.x + g10.y; au11 += g11.x + g11.y;
            }
            size_t er0 = (size_t)e * N + row0;
            float gs0 = __ldg(g_scale + er0), us0 = __ldg(u_scale + er0);
            float gs1 = __ldg(g_scale + er0 + 1), us1 = __ldg(u_scale + er0 + 1);
            float xsc0 = __ldg(x_sc + xi0), xb0 = __ldg(x_bias + xi0);
            float xsc1 = __ldg(x_sc + xi1), xb1 = __ldg(x_bias + xi1);
            float vg00 = (warp_sum(ag00) * xsc0 + xb0) * gs0, vu00 = (warp_sum(au00) * xsc0 + xb0) * us0;
            float vg10 = (warp_sum(ag10) * xsc0 + xb0) * gs1, vu10 = (warp_sum(au10) * xsc0 + xb0) * us1;
            float vg01 = (warp_sum(ag01) * xsc1 + xb1) * gs0, vu01 = (warp_sum(au01) * xsc1 + xb1) * us0;
            float vg11 = (warp_sum(ag11) * xsc1 + xb1) * gs1, vu11 = (warp_sum(au11) * xsc1 + xb1) * us1;
            if (lane == 0) {
                apply_outliers_lane0(e, er0, sl0, vg00, vu00);
                apply_outliers_lane0(e, er0 + 1, sl0, vg10, vu10);
                *reinterpret_cast<half2*>(mid_out + (size_t)sl0 * N + row0) =
                    __floats2half2_rn(ds_swiglu(vg00, vu00, swiglu_limit), ds_swiglu(vg10, vu10, swiglu_limit));
                apply_outliers_lane0(e, er0, sl1, vg01, vu01);
                apply_outliers_lane0(e, er0 + 1, sl1, vg11, vu11);
                *reinterpret_cast<half2*>(mid_out + (size_t)sl1 * N + row0) =
                    __floats2half2_rn(ds_swiglu(vg01, vu01, swiglu_limit), ds_swiglu(vg11, vu11, swiglu_limit));
            }
        } else {
            for (int rr = 0; rr < 2; ++rr) {
                int row = row0 + rr;
                if (row >= N) continue;
                size_t er = (size_t)e * N + row;
                const uint32_t* gp = g_packed + er * W;
                const uint32_t* up = u_packed + er * W;
                bool row_aligned16 = (((uintptr_t)gp & 15u) == 0u) && (((uintptr_t)up & 15u) == 0u);
                float gs = __ldg(g_scale + er), us = __ldg(u_scale + er);

                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    int c_rem = min(4, cnt - c_base);
                    bool keep_l2 = (c_base + 4 < cnt);
                    int sls[4], xis[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                        xis[c] = x_per_route ? sls[c] : (sls[c] / topk);
                    }
                    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                        int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                        if (!whole) load_pair_chunk(gp, up, w_chunk, row_aligned16, keep_l2);
                        int br = whole ? (rr * W + w_chunk) : 0;
                        half2 gh[4], uh[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            gh[c] = __floats2half2_rn(0.0f, 0.0f);
                            uh[c] = __floats2half2_rn(0.0f, 0.0f);
                        }
#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            if (g8_chunk + sub * 32 >= n_groups8) break;
                            int g8 = g8_chunk + sub * 32 + lane;
                            if (g8 < n_groups8) {
                                int sw0 = br + sub * STEP_BITS + lwi;
                                uint32_t gw0 = sg_w[sw0];
                                uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[sw0 + 1] : 0u;
                                uint32_t gb = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                                half2 g0 = decode_trellis_raw_h2<MULT>(gb & 0xFFFu);
                                half2 g1 = decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu);
                                half2 g2 = decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu);
                                half2 g3 = decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu);

                                uint32_t uw0 = su_w[sw0];
                                uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[sw0 + 1] : 0u;
                                uint32_t ub = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                                half2 u0 = decode_trellis_raw_h2<MULT>(ub & 0xFFFu);
                                half2 u1 = decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu);
                                half2 u2 = decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu);
                                half2 u3 = decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu);
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                            x_h2 + (size_t)xis[c] * (K >> 1) + g8 * 4));
                                        half2 x0 = *reinterpret_cast<const half2*>(&xv.x);
                                        half2 x1 = *reinterpret_cast<const half2*>(&xv.y);
                                        half2 x2 = *reinterpret_cast<const half2*>(&xv.z);
                                        half2 x3 = *reinterpret_cast<const half2*>(&xv.w);
                                        gh[c] = __hfma2(g0, x0, gh[c]); gh[c] = __hfma2(g1, x1, gh[c]);
                                        gh[c] = __hfma2(g2, x2, gh[c]); gh[c] = __hfma2(g3, x3, gh[c]);
                                        uh[c] = __hfma2(u0, x0, uh[c]); uh[c] = __hfma2(u1, x1, uh[c]);
                                        uh[c] = __hfma2(u2, x2, uh[c]); uh[c] = __hfma2(u3, x3, uh[c]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                float2 fg = __half22float2(gh[c]);
                                float2 fu = __half22float2(uh[c]);
                                ag[c] += fg.x + fg.y;
                                au[c] += fu.x + fu.y;
                            }
                        }
                        if (!whole) __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            float xsc = __ldg(x_sc + xis[c]);
                            float xb = __ldg(x_bias + xis[c]);
                            float vg = (warp_sum(ag[c]) * xsc + xb) * gs;
                            float vu = (warp_sum(au[c]) * xsc + xb) * us;
                            if (lane == 0) {
                                apply_outliers_lane0(e, er, sls[c], vg, vu);
                                mid_out[(size_t)sls[c] * N + row] = __float2half(ds_swiglu(vg, vu, swiglu_limit));
                            }
                        }
                    }
                }
            }
        }
        __syncwarp();
        ++tidx;
        if (tidx >= t_end) {
            if (d_tile_ctr != nullptr) {
                tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                tidx = __shfl_sync(0xffffffffu, tidx, 0);
                t_end = min(total_tiles, tidx + t_batch);
            } else {
                tidx = (tidx - 1) + n_warps_grid;
                t_end = tidx + 1;
            }
        }
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS, bool SMALL_K = false>
__global__ void __launch_bounds__(64, (STEP_BITS <= 12) ? (HAS_OUTLIERS ? 10 : 12) : ((STEP_BITS <= 16) ? (SMALL_K ? 12 : 8) : (SMALL_K ? 10 : 6))) k_jangt_down_grouped_spark(
    const half2* __restrict__ mid_h2,
    const float* __restrict__ mid_sc,
    const float* __restrict__ mid_bias,
    const half* __restrict__ mid_raw,
    const float* __restrict__ pre_xout_dn,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ d_packed,
    const float* __restrict__ d_scale,
    const int32_t* __restrict__ d_ocol,
    const half* __restrict__ d_wout,
    half* __restrict__ down_slot_out,
    int N, int K, int W, int n_out
) {
    int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    constexpr int CHUNK_WORDS = 2 * STEP_BITS + 1;
    constexpr int CHUNK_STRIDE = 2 * STEP_BITS + 4;
    constexpr int N_U2 = STEP_BITS;
    constexpr int N_LD2 = (N_U2 + 15) >> 4;
    constexpr int N_LD = (CHUNK_WORDS + 15) >> 4;
    constexpr int SUB_WORDS = STEP_BITS >> 1;
    constexpr int MAX_TILE_W = (STEP_BITS * (SMALL_K ? 144 : 288)) / 32 + 4;
    constexpr int WARP_WORDS = 8 * (MAX_TILE_W > CHUNK_STRIDE ? MAX_TILE_W : CHUNK_STRIDE);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int sub = lane >> 4;
    int slane = lane & 15;
    int wid = (int)blockIdx.x * 2 + warp;
    int n_warps_grid = (int)gridDim.x * 2;
    int n_tiles = (N + 7) >> 3;
    int total_tiles = n_grp * n_tiles;
    int n_groups8 = K >> 3;
    int lbit = slane * STEP_BITS;
    int lwi = lbit >> 5;
    int lsh = lbit & 31;
    bool aligned_u2 = ((W & 1) == 0);

    __shared__ alignas(16) uint32_t s_tile[2][WARP_WORDS];
    uint32_t* sw = s_tile[warp];
    uint32_t (*s_w_sub)[CHUNK_STRIDE] = reinterpret_cast<uint32_t (*)[CHUNK_STRIDE]>(sw);

    bool whole = (W <= MAX_TILE_W) && ((W & 1) == 0) && ((N & 7) == 0) &&
                 (((uintptr_t)d_packed & 15u) == 0u);

    auto load_chunk = [&](const uint32_t* dp, int g8_chunk, bool keep_l2 = false) {
        int w_chunk = (g8_chunk >> 5) * STEP_BITS;
        int rem_g8 = min(64, n_groups8 - g8_chunk);
        int rem_words = (rem_g8 * STEP_BITS) >> 5;
        int rem_u2 = rem_words >> 1;
        if (aligned_u2) {
#pragma unroll
            for (int it = 0; it < N_LD2; ++it) {
                int u2i = it * 16 + slane;
                if (u2i < rem_u2) {
                    int idx = w_chunk + (u2i << 1);
                    uint2 v = (idx + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(dp + idx)) : ld_s_u2(dp + idx)) : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&s_w_sub[sub][u2i << 1]) = v;
                }
            }
            if (slane == 0) {
                int tail = w_chunk + rem_words;
                s_w_sub[sub][rem_words] = (tail < W) ? (keep_l2 ? __ldg(dp + tail) : ld_s_u32(dp + tail)) : 0u;
            }
        } else {
            int lim_w = rem_words + 1;
#pragma unroll
            for (int it = 0; it < N_LD; ++it) {
                int wi = it * 16 + slane;
                if (wi < lim_w) {
                    int idx = w_chunk + wi;
                    s_w_sub[sub][wi] = (idx < W) ? (keep_l2 ? __ldg(dp + idx) : ld_s_u32(dp + idx)) : 0u;
                }
            }
        }
        __syncwarp();
    };

    auto apply_dn_outliers_slane0 = [&](int e, size_t er, int sl, float& val) {
        if constexpr (HAS_OUTLIERS) {
            if (pre_xout_dn != nullptr && n_out == 4) {
                float4 xd = __ldg(reinterpret_cast<const float4*>(pre_xout_dn + (size_t)sl * 8));
                uint2 dw2 = __ldg(reinterpret_cast<const uint2*>(d_wout + er * 4));
                float2 d0 = __half22float2(*reinterpret_cast<const half2*>(&dw2.x));
                float2 d1 = __half22float2(*reinterpret_cast<const half2*>(&dw2.y));
                val = fmaf(xd.x, d0.x, fmaf(xd.y, d0.y, fmaf(xd.z, d1.x, fmaf(xd.w, d1.y, val))));
            } else if (pre_xout_dn != nullptr && n_out <= 8) {
                for (int oj = 0; oj < n_out; ++oj) {
                    val = fmaf(__ldg(pre_xout_dn + (size_t)sl * 8 + oj), __half2float(__ldg(d_wout + er * n_out + oj)), val);
                }
            } else {
                for (int oj = 0; oj < n_out; ++oj) {
                    int col = d_ocol ? __ldg(d_ocol + (size_t)e * n_out + oj) : -1;
                    if (col >= 0) val = fmaf(__half2float(__ldg(mid_raw + (size_t)sl * K + col)), __half2float(__ldg(d_wout + er * n_out + oj)), val);
                }
            }
        }
    };

    int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 1024) ? 2 : 1) : 1;
    int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
    if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
    int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

    while (tidx < total_tiles) {
        int grp = tidx / n_tiles;
        int nt = tidx - grp * n_tiles;
        int row0 = nt * 8;
        int e = __ldg(grp_exp + grp);
        int cnt = __ldg(grp_cnt + grp);

        if (whole) {
            const uint4* t4 = reinterpret_cast<const uint4*>(d_packed + ((size_t)e * N + row0) * W);
            int total_u4 = 2 * W;
            int u = lane;
            for (; u + 96 < total_u4; u += 128) {
                uint4 v0 = ld_s_u4(t4 + u);
                uint4 v1 = ld_s_u4(t4 + u + 32);
                uint4 v2 = ld_s_u4(t4 + u + 64);
                uint4 v3 = ld_s_u4(t4 + u + 96);
                reinterpret_cast<uint4*>(sw)[u] = v0;
                reinterpret_cast<uint4*>(sw)[u + 32] = v1;
                reinterpret_cast<uint4*>(sw)[u + 64] = v2;
                reinterpret_cast<uint4*>(sw)[u + 96] = v3;
            }
            for (; u < total_u4; u += 32) reinterpret_cast<uint4*>(sw)[u] = ld_s_u4(t4 + u);
            __syncwarp();
        }

        if (whole && cnt == 1) {
            int sl = __ldg(grp_slots + grp * 16);
            float xsc = __ldg(mid_sc + sl);
            float xb = __ldg(mid_bias + sl);
            const half2* xh = mid_h2 + (size_t)sl * (K >> 1);
            int r_base = sub * 4;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

            for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                int br0 = (r_base + 0) * W + w_chunk;
                int br1 = (r_base + 1) * W + w_chunk;
                int br2 = (r_base + 2) * W + w_chunk;
                int br3 = (r_base + 3) * W + w_chunk;
                half2 ah0 = __floats2half2_rn(0.0f, 0.0f);
                half2 ah1 = __floats2half2_rn(0.0f, 0.0f);
                half2 ah2 = __floats2half2_rn(0.0f, 0.0f);
                half2 ah3 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int sk = 0; sk < 4; ++sk) {
                    if (g8_chunk + sk * 16 >= n_groups8) break;
                    int g8 = g8_chunk + sk * 16 + slane;
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                    half2 x0 = *reinterpret_cast<const half2*>(&xv.x);
                    half2 x1 = *reinterpret_cast<const half2*>(&xv.y);
                    half2 x2 = *reinterpret_cast<const half2*>(&xv.z);
                    half2 x3 = *reinterpret_cast<const half2*>(&xv.w);
                    int sw0 = sk * SUB_WORDS + lwi;
                    auto acc_row = [&](int br, half2& ah) {
                        uint32_t w0 = sw[br + sw0];
                        uint32_t w1 = (lsh + SH3 + 12 > 32) ? sw[br + sw0 + 1] : 0u;
                        uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>(b & 0xFFFu), x0, ah);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), x1, ah);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), x2, ah);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), x3, ah);
                    };
                    acc_row(br0, ah0);
                    acc_row(br1, ah1);
                    acc_row(br2, ah2);
                    acc_row(br3, ah3);
                }
                float2 f0 = __half22float2(ah0), f1 = __half22float2(ah1);
                float2 f2 = __half22float2(ah2), f3 = __half22float2(ah3);
                a0 += f0.x + f0.y; a1 += f1.x + f1.y;
                a2 += f2.x + f2.y; a3 += f3.x + f3.y;
            }
            auto red16 = [](float v) -> float {
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                return v;
            };
            int r_out = row0 + r_base;
            size_t er0 = (size_t)e * N + r_out;
            a0 = (red16(a0) * xsc + xb) * __ldg(d_scale + er0 + 0);
            a1 = (red16(a1) * xsc + xb) * __ldg(d_scale + er0 + 1);
            a2 = (red16(a2) * xsc + xb) * __ldg(d_scale + er0 + 2);
            a3 = (red16(a3) * xsc + xb) * __ldg(d_scale + er0 + 3);
            if (slane == 0) {
                apply_dn_outliers_slane0(e, er0 + 0, sl, a0);
                apply_dn_outliers_slane0(e, er0 + 1, sl, a1);
                apply_dn_outliers_slane0(e, er0 + 2, sl, a2);
                apply_dn_outliers_slane0(e, er0 + 3, sl, a3);
                half2 o01 = __floats2half2_rn(a0, a1);
                half2 o23 = __floats2half2_rn(a2, a3);
                *reinterpret_cast<uint2*>(down_slot_out + (size_t)sl * N + r_out) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23));
            }
        } else if (whole && cnt == 2) {
            int r_base = sub * 4;
            int sl0 = __ldg(grp_slots + grp * 16 + 0);
            int sl1 = __ldg(grp_slots + grp * 16 + 1);
            const half2* xh0 = mid_h2 + (size_t)sl0 * (K >> 1);
            const half2* xh1 = mid_h2 + (size_t)sl1 * (K >> 1);
            float xsc0 = __ldg(mid_sc + sl0), xb0 = __ldg(mid_bias + sl0);
            float xsc1 = __ldg(mid_sc + sl1), xb1 = __ldg(mid_bias + sl1);
            float a00 = 0.0f, a10 = 0.0f, a20 = 0.0f, a30 = 0.0f;
            float a01 = 0.0f, a11 = 0.0f, a21 = 0.0f, a31 = 0.0f;
            for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                int wbase = (g8_chunk >> 5) * STEP_BITS;
                int br0 = (r_base + 0) * W + wbase;
                int br1 = (r_base + 1) * W + wbase;
                int br2 = (r_base + 2) * W + wbase;
                int br3 = (r_base + 3) * W + wbase;
                half2 z0 = __floats2half2_rn(0.0f, 0.0f);
                half2 ah00 = z0, ah10 = z0, ah20 = z0, ah30 = z0;
                half2 ah01 = z0, ah11 = z0, ah21 = z0, ah31 = z0;
#pragma unroll
                for (int sk = 0; sk < 4; ++sk) {
                    int g8 = g8_chunk + sk * 16 + slane;
                    if (g8 >= n_groups8) break;
                    uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(xh0 + g8 * 4));
                    uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(xh1 + g8 * 4));
                    half2 x00 = *reinterpret_cast<const half2*>(&xv0.x);
                    half2 x01 = *reinterpret_cast<const half2*>(&xv0.y);
                    half2 x02 = *reinterpret_cast<const half2*>(&xv0.z);
                    half2 x03 = *reinterpret_cast<const half2*>(&xv0.w);
                    half2 x10 = *reinterpret_cast<const half2*>(&xv1.x);
                    half2 x11 = *reinterpret_cast<const half2*>(&xv1.y);
                    half2 x12 = *reinterpret_cast<const half2*>(&xv1.z);
                    half2 x13 = *reinterpret_cast<const half2*>(&xv1.w);
                    int sw0 = sk * SUB_WORDS + lwi;
                    auto acc_row2 = [&](int br, half2& h0, half2& h1) {
                        uint32_t w0 = sw[br + sw0];
                        uint32_t w1 = (lsh + SH3 + 12 > 32) ? sw[br + sw0 + 1] : 0u;
                        uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                        half2 v0 = decode_trellis_raw_h2<MULT>(b & 0xFFFu);
                        half2 v1 = decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu);
                        half2 v2 = decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu);
                        half2 v3 = decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu);
                        h0 = __hfma2(v0, x00, h0); h0 = __hfma2(v1, x01, h0);
                        h0 = __hfma2(v2, x02, h0); h0 = __hfma2(v3, x03, h0);
                        h1 = __hfma2(v0, x10, h1); h1 = __hfma2(v1, x11, h1);
                        h1 = __hfma2(v2, x12, h1); h1 = __hfma2(v3, x13, h1);
                    };
                    acc_row2(br0, ah00, ah01);
                    acc_row2(br1, ah10, ah11);
                    acc_row2(br2, ah20, ah21);
                    acc_row2(br3, ah30, ah31);
                }
                float2 f00 = __half22float2(ah00), f10 = __half22float2(ah10);
                float2 f20 = __half22float2(ah20), f30 = __half22float2(ah30);
                float2 f01 = __half22float2(ah01), f11 = __half22float2(ah11);
                float2 f21 = __half22float2(ah21), f31 = __half22float2(ah31);
                a00 += f00.x + f00.y; a10 += f10.x + f10.y; a20 += f20.x + f20.y; a30 += f30.x + f30.y;
                a01 += f01.x + f01.y; a11 += f11.x + f11.y; a21 += f21.x + f21.y; a31 += f31.x + f31.y;
            }
            auto red16 = [](float v) -> float {
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                return v;
            };
            int r_out = row0 + r_base;
            size_t er0 = (size_t)e * N + r_out;
            float ds0 = __ldg(d_scale + er0 + 0), ds1 = __ldg(d_scale + er0 + 1);
            float ds2 = __ldg(d_scale + er0 + 2), ds3 = __ldg(d_scale + er0 + 3);
            a00 = (red16(a00) * xsc0 + xb0) * ds0; a10 = (red16(a10) * xsc0 + xb0) * ds1;
            a20 = (red16(a20) * xsc0 + xb0) * ds2; a30 = (red16(a30) * xsc0 + xb0) * ds3;
            a01 = (red16(a01) * xsc1 + xb1) * ds0; a11 = (red16(a11) * xsc1 + xb1) * ds1;
            a21 = (red16(a21) * xsc1 + xb1) * ds2; a31 = (red16(a31) * xsc1 + xb1) * ds3;
            if (slane == 0) {
                apply_dn_outliers_slane0(e, er0 + 0, sl0, a00);
                apply_dn_outliers_slane0(e, er0 + 1, sl0, a10);
                apply_dn_outliers_slane0(e, er0 + 2, sl0, a20);
                apply_dn_outliers_slane0(e, er0 + 3, sl0, a30);
                half2 p01 = __floats2half2_rn(a00, a10), p23 = __floats2half2_rn(a20, a30);
                *reinterpret_cast<uint2*>(down_slot_out + (size_t)sl0 * N + r_out) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&p01), *reinterpret_cast<const uint32_t*>(&p23));
                apply_dn_outliers_slane0(e, er0 + 0, sl1, a01);
                apply_dn_outliers_slane0(e, er0 + 1, sl1, a11);
                apply_dn_outliers_slane0(e, er0 + 2, sl1, a21);
                apply_dn_outliers_slane0(e, er0 + 3, sl1, a31);
                half2 q01 = __floats2half2_rn(a01, a11), q23 = __floats2half2_rn(a21, a31);
                *reinterpret_cast<uint2*>(down_slot_out + (size_t)sl1 * N + r_out) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&q01), *reinterpret_cast<const uint32_t*>(&q23));
            }
        } else {
            int r_base = sub * 4;
#pragma unroll 1
            for (int rr = 0; rr < 4; ++rr) {
                int row = row0 + r_base + rr;
                if (row >= N) continue;
                size_t er = (size_t)e * N + row;
                const uint32_t* dp = d_packed + er * W;
                float ds = __ldg(d_scale + er);

                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    int c_rem = min(4, cnt - c_base);
                    bool keep_l2 = (c_base + 4 < cnt);
                    int sls[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                        if (!whole) load_chunk(dp, g8_chunk, keep_l2);
                        int br = whole ? ((r_base + rr) * W + (g8_chunk >> 5) * STEP_BITS) : (sub * CHUNK_STRIDE);
                        half2 ah[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) ah[c] = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                        for (int sk = 0; sk < 4; ++sk) {
                            if (g8_chunk + sk * 16 >= n_groups8) break;
                            int g8 = g8_chunk + sk * 16 + slane;
                            if (g8 < n_groups8) {
                                int sw0 = sk * SUB_WORDS + lwi;
                                uint32_t w0 = sw[br + sw0];
                                uint32_t w1 = (lsh + SH3 + 12 > 32) ? sw[br + sw0 + 1] : 0u;
                                uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                                half2 v0 = decode_trellis_raw_h2<MULT>(b & 0xFFFu);
                                half2 v1 = decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu);
                                half2 v2 = decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu);
                                half2 v3 = decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu);
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                            mid_h2 + (size_t)sls[c] * (K >> 1) + g8 * 4));
                                        ah[c] = __hfma2(v0, *reinterpret_cast<const half2*>(&xv.x), ah[c]);
                                        ah[c] = __hfma2(v1, *reinterpret_cast<const half2*>(&xv.y), ah[c]);
                                        ah[c] = __hfma2(v2, *reinterpret_cast<const half2*>(&xv.z), ah[c]);
                                        ah[c] = __hfma2(v3, *reinterpret_cast<const half2*>(&xv.w), ah[c]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                float2 f = __half22float2(ah[c]);
                                acc[c] += f.x + f.y;
                            }
                        }
                        if (!whole) __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            int sl = sls[c];
                            float v = acc[c];
                            v += __shfl_xor_sync(0xffffffffu, v, 8);
                            v += __shfl_xor_sync(0xffffffffu, v, 4);
                            v += __shfl_xor_sync(0xffffffffu, v, 2);
                            v += __shfl_xor_sync(0xffffffffu, v, 1);
                            v = (v * __ldg(mid_sc + sl) + __ldg(mid_bias + sl)) * ds;
                            if (slane == 0) {
                                apply_dn_outliers_slane0(e, er, sl, v);
                                down_slot_out[(size_t)sl * N + row] = __float2half(v);
                            }
                        }
                    }
                }
            }
        }
        __syncwarp();
        ++tidx;
        if (tidx >= t_end) {
            if (d_tile_ctr != nullptr) {
                tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                tidx = __shfl_sync(0xffffffffu, tidx, 0);
                t_end = min(total_tiles, tidx + t_batch);
            } else {
                tidx = (tidx - 1) + n_warps_grid;
                t_end = tidx + 1;
            }
        }
    }
}

template <int BITS>
__device__ __forceinline__ half2 decode_jangh_pair_h2(uint32_t pair_bits, half2 h_sub, half2 h_a, half2 h_b) {
    uint32_t raw;
    if constexpr (BITS == 4) {
        raw = ((pair_bits << 1) & 0x0000001Eu) | ((pair_bits << 13) & 0x001E0000u) | 0x60006000u;
    } else if constexpr (BITS == 3) {
        raw = ((pair_bits << 1) & 0x0000000Eu) | ((pair_bits << 14) & 0x000E0000u) | 0x60006000u;
    } else {
        raw = ((pair_bits << 1) & 0x00000006u) | ((pair_bits << 15) & 0x00060000u) | 0x60006000u;
    }
    half2 u = __hsub2(*reinterpret_cast<const half2*>(&raw), h_sub);
    return __hmul2(u, __hfma2(__hmul2(u, u), h_b, h_a));
}

template <int BITS>
__global__ void __launch_bounds__(64, (BITS == 2) ? 10 : 8) k_jangh_down_grouped_spark(
    const half2* __restrict__ mid_h2,
    const float* __restrict__ mid_sc,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ tq2_packed,
    const half* __restrict__ tq2_scales,
    half* __restrict__ down_slot_out,
    int N, int K
) {
    int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    constexpr int ROWS_WARP = 8;
    constexpr int STAGE_PCS = (BITS == 2) ? 72 : 36;
    constexpr int STAGE_W = STAGE_PCS * BITS;
    constexpr int STAGE_STRIDE = STAGE_W + (((STAGE_W & 7) == 0) ? 4 : 0);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int r_in_warp = lane >> 2;
    int slane = lane & 3;
    int wid = (int)blockIdx.x * 2 + warp;
    int n_warps_grid = (int)gridDim.x * 2;
    int n_tiles = (N + ROWS_WARP - 1) / ROWS_WARP;
    int total_tiles = n_grp * n_tiles;
    int pieces = K >> 5;
    int row_words = pieces * BITS;

    constexpr float kSubF = (BITS == 2) ? 513.5f : ((BITS == 3) ? 515.5f : 519.5f);
    constexpr float kAF = (BITS == 2) ? 0.8930000f : ((BITS == 3) ? 0.4712500f : 0.2405000f);
    constexpr float kBF = (BITS == 2) ? 0.0506500f : ((BITS == 3) ? 0.0116000f : 0.0021000f);
    half2 h_sub = __floats2half2_rn(kSubF, kSubF);
    half2 h_a = __floats2half2_rn(kAF, kAF);
    half2 h_b = __floats2half2_rn(kBF, kBF);

    __shared__ alignas(16) uint32_t s_w[2][ROWS_WARP * STAGE_STRIDE];
    __shared__ alignas(16) half2 s_lut[1 << (2 * BITS)];

    if constexpr (BITS == 2) {
        if (tid < 16) s_lut[tid] = decode_jangh_pair_h2<2>((uint32_t)tid, h_sub, h_a, h_b);
    } else if constexpr (BITS == 3) {
        s_lut[tid] = decode_jangh_pair_h2<3>((uint32_t)tid, h_sub, h_a, h_b);
    } else {
        s_lut[tid] = decode_jangh_pair_h2<4>((uint32_t)tid, h_sub, h_a, h_b);
        s_lut[tid + 64] = decode_jangh_pair_h2<4>((uint32_t)(tid + 64), h_sub, h_a, h_b);
        s_lut[tid + 128] = decode_jangh_pair_h2<4>((uint32_t)(tid + 128), h_sub, h_a, h_b);
        s_lut[tid + 192] = decode_jangh_pair_h2<4>((uint32_t)(tid + 192), h_sub, h_a, h_b);
    }
    __syncthreads();

    uint32_t* sw_w = s_w[warp];
    int t_batch = (d_tile_ctr != nullptr) ? ((total_tiles > 1024) ? 2 : 1) : 1;
    int tidx = (d_tile_ctr != nullptr) ? ((lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0) : wid;
    if (d_tile_ctr != nullptr) tidx = __shfl_sync(0xffffffffu, tidx, 0);
    int t_end = (d_tile_ctr != nullptr) ? min(total_tiles, tidx + t_batch) : (tidx + 1);

    while (tidx < total_tiles) {
        int grp = tidx / n_tiles;
        int nt = tidx - grp * n_tiles;
        int warp_row0 = nt * ROWS_WARP;
        int row = warp_row0 + r_in_warp;
        int safe_row = min(row, N - 1);
        int e = __ldg(grp_exp + grp);
        int cnt = __ldg(grp_cnt + grp);

        {
            size_t er = (size_t)e * N + safe_row;
            const uint32_t* wr = tq2_packed + er * row_words;
            float rsc = __half2float(__ldg(tq2_scales + er));
            bool full_row_smem = ((pieces == 36) || (BITS == 2 && pieces == 72)) &&
                                 (warp_row0 + ROWS_WARP - 1 < N) && ((row_words & 3) == 0);
            bool chunk36_smem = (BITS >= 3) && (pieces == 72) && (warp_row0 + ROWS_WARP - 1 < N);

            int smem_row_stride = full_row_smem ? (row_words + (((row_words & 7) == 0) ? 4 : 0)) : STAGE_STRIDE;
            bool skip_smem_c1 = (BITS == 4 && full_row_smem && cnt == 1);
            if (full_row_smem && !skip_smem_c1) {
                const uint4* wp4 = reinterpret_cast<const uint4*>(
                    tq2_packed + ((size_t)e * N + warp_row0) * row_words);
                uint4* sp4 = reinterpret_cast<uint4*>(sw_w);
                if (smem_row_stride == row_words) {
                    int total_u4 = (ROWS_WARP * row_words) >> 2;
                    int u = lane;
                    for (; u + 96 < total_u4; u += 128) {
                        uint4 v0 = ld_s_u4_256(wp4 + u);
                        uint4 v1 = ld_s_u4_256(wp4 + u + 32);
                        uint4 v2 = ld_s_u4_256(wp4 + u + 64);
                        uint4 v3 = ld_s_u4_256(wp4 + u + 96);
                        sp4[u] = v0; sp4[u + 32] = v1; sp4[u + 64] = v2; sp4[u + 96] = v3;
                    }
                    for (; u < total_u4; u += 32) sp4[u] = ld_s_u4_256(wp4 + u);
                } else if constexpr (BITS == 4) {
                    int str_u4 = smem_row_stride >> 2;
#pragma unroll
                    for (int idx = lane; idx < ROWS_WARP * 36; idx += 32) {
                        uint4 v = ld_s_u4_256(wp4 + idx);
                        int r = (idx * 911) >> 15;
                        int c = idx - r * 36;
                        sp4[r * str_u4 + c] = v;
                    }
                } else {
                    int row_u4 = row_words >> 2;
                    int str_u4 = smem_row_stride >> 2;
#pragma unroll
                    for (int r0 = 0; r0 < ROWS_WARP; r0 += 4) {
                        for (int u = lane; u < row_u4; u += 32) {
                            uint4 v0 = ld_s_u4_256(wp4 + (r0 + 0) * row_u4 + u);
                            uint4 v1 = ld_s_u4_256(wp4 + (r0 + 1) * row_u4 + u);
                            uint4 v2 = ld_s_u4_256(wp4 + (r0 + 2) * row_u4 + u);
                            uint4 v3 = ld_s_u4_256(wp4 + (r0 + 3) * row_u4 + u);
                            sp4[(r0 + 0) * str_u4 + u] = v0;
                            sp4[(r0 + 1) * str_u4 + u] = v1;
                            sp4[(r0 + 2) * str_u4 + u] = v2;
                            sp4[(r0 + 3) * str_u4 + u] = v3;
                        }
                    }
                }
                __syncwarp();
            }

            auto stage_chunk36 = [&](int pc_chunk, bool keep_l2) {
                if constexpr (BITS >= 3) {
                    if (chunk36_smem) {
                        constexpr int ROW_U4 = (36 * BITS) >> 2;
                        const uint32_t* base_e = tq2_packed + ((size_t)e * N + warp_row0) * row_words + pc_chunk * BITS;
#pragma unroll
                        for (int r0 = 0; r0 < ROWS_WARP; r0 += 4) {
                            const uint4* rp0 = reinterpret_cast<const uint4*>(base_e + (size_t)(r0 + 0) * row_words);
                            const uint4* rp1 = reinterpret_cast<const uint4*>(base_e + (size_t)(r0 + 1) * row_words);
                            const uint4* rp2 = reinterpret_cast<const uint4*>(base_e + (size_t)(r0 + 2) * row_words);
                            const uint4* rp3 = reinterpret_cast<const uint4*>(base_e + (size_t)(r0 + 3) * row_words);
                            uint4* dp0 = reinterpret_cast<uint4*>(sw_w + (r0 + 0) * STAGE_STRIDE);
                            uint4* dp1 = reinterpret_cast<uint4*>(sw_w + (r0 + 1) * STAGE_STRIDE);
                            uint4* dp2 = reinterpret_cast<uint4*>(sw_w + (r0 + 2) * STAGE_STRIDE);
                            uint4* dp3 = reinterpret_cast<uint4*>(sw_w + (r0 + 3) * STAGE_STRIDE);
#pragma unroll
                            for (int u = lane; u < ROW_U4; u += 32) {
                                uint4 v0 = keep_l2 ? __ldg(rp0 + u) : ld_s_u4(rp0 + u);
                                uint4 v1 = keep_l2 ? __ldg(rp1 + u) : ld_s_u4(rp1 + u);
                                uint4 v2 = keep_l2 ? __ldg(rp2 + u) : ld_s_u4(rp2 + u);
                                uint4 v3 = keep_l2 ? __ldg(rp3 + u) : ld_s_u4(rp3 + u);
                                dp0[u] = v0; dp1[u] = v1; dp2[u] = v2; dp3[u] = v3;
                            }
                        }
                        __syncwarp();
                    }
                }
            };
            auto load_w = [&](int pc, int pc_chunk, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
                if constexpr (BITS == 2) {
                    if (full_row_smem) {
                        uint2 wv = *reinterpret_cast<const uint2*>(sw_w + r_in_warp * smem_row_stride + pc * 2);
                        w0 = wv.x; w1 = wv.y; w2 = 0u; w3 = 0u;
                    } else {
                        uint2 wv = __ldg(reinterpret_cast<const uint2*>(wr + pc * 2));
                        w0 = wv.x; w1 = wv.y; w2 = 0u; w3 = 0u;
                    }
                } else if constexpr (BITS == 3) {
                    if (full_row_smem || chunk36_smem) {
                        const uint32_t* sp = sw_w + r_in_warp * smem_row_stride + (pc - pc_chunk) * 3;
                        w0 = sp[0]; w1 = sp[1]; w2 = sp[2]; w3 = 0u;
                    } else {
                        w0 = __ldg(wr + pc * 3 + 0);
                        w1 = __ldg(wr + pc * 3 + 1);
                        w2 = __ldg(wr + pc * 3 + 2);
                        w3 = 0u;
                    }
                } else {
                    uint4 wv;
                    if (full_row_smem || chunk36_smem) {
                        wv = *reinterpret_cast<const uint4*>(sw_w + r_in_warp * smem_row_stride + (pc - pc_chunk) * 4);
                    } else {
                        wv = __ldg(reinterpret_cast<const uint4*>(wr + pc * 4));
                    }
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                }
            };
            auto lut_q = [&](int q, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                             half2& p0, half2& p1, half2& p2, half2& p3) {
                if constexpr (BITS == 2) {
                    uint32_t ww = (q < 2) ? w0 : w1;
                    uint32_t hw = (q & 1) ? (ww >> 16) : ww;
                    p0 = s_lut[hw & 15u];
                    p1 = s_lut[(hw >> 4) & 15u];
                    p2 = s_lut[(hw >> 8) & 15u];
                    p3 = s_lut[(hw >> 12) & 15u];
                } else if constexpr (BITS == 3) {
                    if (q == 0) {
                        p0 = s_lut[w0 & 63u]; p1 = s_lut[(w0 >> 6) & 63u]; p2 = s_lut[(w0 >> 12) & 63u]; p3 = s_lut[(w0 >> 18) & 63u];
                    } else if (q == 1) {
                        p0 = s_lut[(w0 >> 24) & 63u]; p1 = s_lut[__funnelshift_r(w0, w1, 30) & 63u]; p2 = s_lut[(w1 >> 4) & 63u]; p3 = s_lut[(w1 >> 10) & 63u];
                    } else if (q == 2) {
                        p0 = s_lut[(w1 >> 16) & 63u]; p1 = s_lut[(w1 >> 22) & 63u]; p2 = s_lut[__funnelshift_r(w1, w2, 28) & 63u]; p3 = s_lut[(w2 >> 2) & 63u];
                    } else {
                        p0 = s_lut[(w2 >> 8) & 63u]; p1 = s_lut[(w2 >> 14) & 63u]; p2 = s_lut[(w2 >> 20) & 63u]; p3 = s_lut[(w2 >> 26) & 63u];
                    }
                } else {
                    uint32_t ww = (q == 0) ? w0 : ((q == 1) ? w1 : ((q == 2) ? w2 : w3));
                    p0 = s_lut[ww & 255u]; p1 = s_lut[(ww >> 8) & 255u]; p2 = s_lut[(ww >> 16) & 255u]; p3 = s_lut[ww >> 24];
                }
            };

            int chunk_step = (BITS == 2) ? 72 : 36;
            if (cnt == 1 && skip_smem_c1) {
                int sl0 = __ldg(grp_slots + grp * 16);
                float xsc0 = __ldg(mid_sc + sl0);
                const half2* xbase = mid_h2 + (size_t)sl0 * (K >> 1);
                const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
                float acc0 = 0.0f;
                uint4 w_cur = ld_s_u4_256(wr4 + slane);
                for (int pc0 = 0; pc0 < pieces; pc0 += 4) {
                    int pc = pc0 + slane;
                    uint4 w_nxt = (pc + 4 < pieces) ? ld_s_u4_256(wr4 + pc + 4) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4* xp = reinterpret_cast<const uint4*>(xbase + pc * 16);
                    half2 sum_h = __floats2half2_rn(0.0f, 0.0f);
                    uint32_t ws[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint32_t ww = ws[q];
                        uint4 xv = __ldg(xp + q);
                        sum_h = __hfma2(s_lut[ww & 255u], *reinterpret_cast<const half2*>(&xv.x), sum_h);
                        sum_h = __hfma2(s_lut[(ww >> 8) & 255u], *reinterpret_cast<const half2*>(&xv.y), sum_h);
                        sum_h = __hfma2(s_lut[(ww >> 16) & 255u], *reinterpret_cast<const half2*>(&xv.z), sum_h);
                        sum_h = __hfma2(s_lut[ww >> 24], *reinterpret_cast<const half2*>(&xv.w), sum_h);
                    }
                    float2 f = __half22float2(sum_h);
                    acc0 += f.x + f.y;
                    w_cur = w_nxt;
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                if (slane == 0 && row < N) down_slot_out[(size_t)sl0 * N + row] = __float2half(acc0 * rsc * xsc0);
            } else if (cnt == 1) {
                int sl0 = __ldg(grp_slots + grp * 16);
                float xsc0 = __ldg(mid_sc + sl0);
                const half2* xbase = mid_h2 + (size_t)sl0 * (K >> 1);
                float acc0 = 0.0f;
                for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += chunk_step) {
                    if (chunk36_smem) stage_chunk36(pc_chunk, false);
                    int chunk_end = min(pieces, pc_chunk + chunk_step);
                    for (int pc0 = pc_chunk; pc0 < chunk_end; pc0 += 4) {
                        int pc = pc0 + slane;
                        if (pc < chunk_end) {
                            uint32_t w0, w1, w2, w3;
                            load_w(pc, pc_chunk, w0, w1, w2, w3);
                            const uint4* xp = reinterpret_cast<const uint4*>(xbase + pc * 16);
                            half2 sum_h = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                half2 p0, p1, p2, p3;
                                lut_q(q, w0, w1, w2, w3, p0, p1, p2, p3);
                                uint4 xv = __ldg(xp + q);
                                sum_h = __hfma2(p0, *reinterpret_cast<const half2*>(&xv.x), sum_h);
                                sum_h = __hfma2(p1, *reinterpret_cast<const half2*>(&xv.y), sum_h);
                                sum_h = __hfma2(p2, *reinterpret_cast<const half2*>(&xv.z), sum_h);
                                sum_h = __hfma2(p3, *reinterpret_cast<const half2*>(&xv.w), sum_h);
                            }
                            float2 f = __half22float2(sum_h);
                            acc0 += f.x + f.y;
                        }
                    }
                    if (chunk36_smem) __syncwarp();
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                if (slane == 0 && row < N) down_slot_out[(size_t)sl0 * N + row] = __float2half(acc0 * rsc * xsc0);
            } else if (cnt == 2) {
                int sl0 = __ldg(grp_slots + grp * 16 + 0);
                int sl1 = __ldg(grp_slots + grp * 16 + 1);
                const half2* xb0 = mid_h2 + (size_t)sl0 * (K >> 1);
                const half2* xb1 = mid_h2 + (size_t)sl1 * (K >> 1);
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += chunk_step) {
                    if (chunk36_smem) stage_chunk36(pc_chunk, false);
                    int chunk_end = min(pieces, pc_chunk + chunk_step);
                    for (int pc0 = pc_chunk; pc0 < chunk_end; pc0 += 4) {
                        int pc = pc0 + slane;
                        if (pc < chunk_end) {
                            uint32_t w0, w1, w2, w3;
                            load_w(pc, pc_chunk, w0, w1, w2, w3);
                            const uint4* xp0 = reinterpret_cast<const uint4*>(xb0 + pc * 16);
                            const uint4* xp1 = reinterpret_cast<const uint4*>(xb1 + pc * 16);
                            half2 sh0 = __floats2half2_rn(0.0f, 0.0f);
                            half2 sh1 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                half2 p0, p1, p2, p3;
                                lut_q(q, w0, w1, w2, w3, p0, p1, p2, p3);
                                uint4 xv0 = __ldg(xp0 + q);
                                uint4 xv1 = __ldg(xp1 + q);
                                sh0 = __hfma2(p0, *reinterpret_cast<const half2*>(&xv0.x), sh0);
                                sh0 = __hfma2(p1, *reinterpret_cast<const half2*>(&xv0.y), sh0);
                                sh0 = __hfma2(p2, *reinterpret_cast<const half2*>(&xv0.z), sh0);
                                sh0 = __hfma2(p3, *reinterpret_cast<const half2*>(&xv0.w), sh0);
                                sh1 = __hfma2(p0, *reinterpret_cast<const half2*>(&xv1.x), sh1);
                                sh1 = __hfma2(p1, *reinterpret_cast<const half2*>(&xv1.y), sh1);
                                sh1 = __hfma2(p2, *reinterpret_cast<const half2*>(&xv1.z), sh1);
                                sh1 = __hfma2(p3, *reinterpret_cast<const half2*>(&xv1.w), sh1);
                            }
                            float2 f0 = __half22float2(sh0), f1 = __half22float2(sh1);
                            acc0 += f0.x + f0.y;
                            acc1 += f1.x + f1.y;
                        }
                    }
                    if (chunk36_smem) __syncwarp();
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
                if (slane == 0 && row < N) {
                    down_slot_out[(size_t)sl0 * N + row] = __float2half(acc0 * rsc * __ldg(mid_sc + sl0));
                    down_slot_out[(size_t)sl1 * N + row] = __float2half(acc1 * rsc * __ldg(mid_sc + sl1));
                }
            } else {
                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    int c_rem = min(4, cnt - c_base);
                    bool keep_l2 = (c_base + 4 < cnt);
                    int sls[4];
                    const half2* xb[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                        xb[c] = (c < c_rem) ? (mid_h2 + (size_t)sls[c] * (K >> 1)) : nullptr;
                    }
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += chunk_step) {
                        if (chunk36_smem) stage_chunk36(pc_chunk, keep_l2);
                        int chunk_end = min(pieces, pc_chunk + chunk_step);
                        for (int pc0 = pc_chunk; pc0 < chunk_end; pc0 += 4) {
                            int pc = pc0 + slane;
                            if (pc < chunk_end) {
                                uint32_t w0, w1, w2, w3;
                                load_w(pc, pc_chunk, w0, w1, w2, w3);
                                half2 sh[4] = {__floats2half2_rn(0.0f, 0.0f), __floats2half2_rn(0.0f, 0.0f),
                                               __floats2half2_rn(0.0f, 0.0f), __floats2half2_rn(0.0f, 0.0f)};
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    half2 p0, p1, p2, p3;
                                    lut_q(q, w0, w1, w2, w3, p0, p1, p2, p3);
#pragma unroll
                                    for (int c = 0; c < 4; ++c) {
                                        if (c < c_rem) {
                                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(xb[c] + pc * 16) + q);
                                            sh[c] = __hfma2(p0, *reinterpret_cast<const half2*>(&xv.x), sh[c]);
                                            sh[c] = __hfma2(p1, *reinterpret_cast<const half2*>(&xv.y), sh[c]);
                                            sh[c] = __hfma2(p2, *reinterpret_cast<const half2*>(&xv.z), sh[c]);
                                            sh[c] = __hfma2(p3, *reinterpret_cast<const half2*>(&xv.w), sh[c]);
                                        }
                                    }
                                }
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        float2 f = __half22float2(sh[c]);
                                        acc[c] += f.x + f.y;
                                    }
                                }
                            }
                        }
                        if (chunk36_smem) __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            float v = acc[c];
                            v += __shfl_xor_sync(0xffffffffu, v, 2);
                            v += __shfl_xor_sync(0xffffffffu, v, 1);
                            if (slane == 0 && row < N) down_slot_out[(size_t)sls[c] * N + row] = __float2half(v * rsc * __ldg(mid_sc + sls[c]));
                        }
                    }
                }
            }
        }
        __syncwarp();
        ++tidx;
        if (tidx >= t_end) {
            if (d_tile_ctr != nullptr) {
                tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
                tidx = __shfl_sync(0xffffffffu, tidx, 0);
                t_end = min(total_tiles, tidx + t_batch);
            } else {
                tidx = (tidx - 1) + n_warps_grid;
                t_end = tidx + 1;
            }
        }
    }
}

template <bool HAS_OUTLIERS>
__global__ void __launch_bounds__(128, 4) k_jangt_pair_swiglu_m1_20_spark(
    const half2* __restrict__ x_h2,
    const float* __restrict__ x_sc,
    const float* __restrict__ x_bias,
    const half* __restrict__ x_raw,
    const float* __restrict__ pre_xout_g,
    const float* __restrict__ pre_xout_u,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ g_packed,
    const float* __restrict__ g_scale,
    const int32_t* __restrict__ g_ocol,
    const half* __restrict__ g_wout,
    const uint32_t* __restrict__ u_packed,
    const float* __restrict__ u_scale,
    const int32_t* __restrict__ u_ocol,
    const half* __restrict__ u_wout,
    half* __restrict__ mid_out,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_per_route
) {
    constexpr int STEP_BITS = 20;
    constexpr int W4 = 101;
    constexpr int TOTAL_U4 = 4 * W4;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_tiles = N >> 2;
    int total_tiles = topk * n_tiles;

    __shared__ alignas(16) uint4 s_w[TOTAL_U4];

    int lbit = lane * STEP_BITS;
    int lwi = lbit >> 5;
    int lsh = lbit & 31;

    auto load4 = [&](int tidx, const uint32_t* base_p, uint4 nr[4]) {
        if (tidx < total_tiles) {
            int sl = tidx / n_tiles;
            int row0 = (tidx - sl * n_tiles) * 4;
            int e = __ldg(topk_ids + sl);
            const uint4* p4 = reinterpret_cast<const uint4*>(base_p + ((size_t)e * N + row0) * W);
            nr[0] = ld_s_u4_256(p4 + tid);
            nr[1] = ld_s_u4_256(p4 + 128 + tid);
            nr[2] = ld_s_u4_256(p4 + 256 + tid);
            if (tid < 20) nr[3] = ld_s_u4_256(p4 + 384 + tid);
        }
    };

    auto store4 = [&](const uint4 nr[4]) {
        s_w[tid] = nr[0];
        s_w[128 + tid] = nr[1];
        s_w[256 + tid] = nr[2];
        if (tid < 20) s_w[384 + tid] = nr[3];
    };

    uint4 nr[4];
    load4((int)blockIdx.x, g_packed, nr);
    const uint32_t* sr = reinterpret_cast<const uint32_t*>(s_w) + warp * W;

    for (int tidx = (int)blockIdx.x; tidx < total_tiles; tidx += (int)gridDim.x) {
        store4(nr);
        __syncthreads();
        load4(tidx, u_packed, nr);

        int sl = tidx / n_tiles;
        int row0 = (tidx - sl * n_tiles) * 4;
        int row = row0 + warp;
        int e = __ldg(topk_ids + sl);
        int xi = x_per_route ? sl : 0;
        float xsc = __ldg(x_sc + xi);
        float xb = __ldg(x_bias + xi);
        const half2* xh = x_h2 + (size_t)xi * (K >> 1);
        size_t er = (size_t)e * N + row;

        float ag = 0.0f;
        for (int ch = 0; ch < 5; ++ch) {
            half2 gh = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int g = ch * 4 + sub;
                int g8 = g * 32 + lane;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                int sw0 = g * STEP_BITS + lwi;
                uint32_t w0 = sr[sw0];
                uint32_t w1 = (lsh + 26 > 32) ? sr[sw0 + 1] : 0u;
                uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                gh = __hfma2(decode_trellis_raw_h2<636231159u>(b & 0xFFFu), *reinterpret_cast<const half2*>(&xv.x), gh);
                gh = __hfma2(decode_trellis_raw_h2<636231159u>((b >> 4) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.y), gh);
                gh = __hfma2(decode_trellis_raw_h2<636231159u>((b >> 10) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.z), gh);
                gh = __hfma2(decode_trellis_raw_h2<636231159u>((b >> 14) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.w), gh);
            }
            float2 fg = __half22float2(gh);
            ag += fg.x + fg.y;
        }
        ag = (warp_sum(ag) * xsc + xb) * __ldg(g_scale + er);

        __syncthreads();
        store4(nr);
        __syncthreads();
        load4(tidx + (int)gridDim.x, g_packed, nr);

        float au = 0.0f;
        for (int ch = 0; ch < 5; ++ch) {
            half2 uh = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int g = ch * 4 + sub;
                int g8 = g * 32 + lane;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                int sw0 = g * STEP_BITS + lwi;
                uint32_t w0 = sr[sw0];
                uint32_t w1 = (lsh + 26 > 32) ? sr[sw0 + 1] : 0u;
                uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                uh = __hfma2(decode_trellis_raw_h2<636231159u>(b & 0xFFFu), *reinterpret_cast<const half2*>(&xv.x), uh);
                uh = __hfma2(decode_trellis_raw_h2<636231159u>((b >> 4) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.y), uh);
                uh = __hfma2(decode_trellis_raw_h2<636231159u>((b >> 10) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.z), uh);
                uh = __hfma2(decode_trellis_raw_h2<636231159u>((b >> 14) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.w), uh);
            }
            float2 fu = __half22float2(uh);
            au += fu.x + fu.y;
        }
        au = (warp_sum(au) * xsc + xb) * __ldg(u_scale + er);
        if (lane == 0) {
            if constexpr (HAS_OUTLIERS) {
                if (pre_xout_g != nullptr && pre_xout_u != nullptr && n_out == 4) {
                    float4 xg = __ldg(reinterpret_cast<const float4*>(pre_xout_g + (size_t)sl * 8));
                    float4 xu = __ldg(reinterpret_cast<const float4*>(pre_xout_u + (size_t)sl * 8));
                    uint2 gw2 = __ldg(reinterpret_cast<const uint2*>(g_wout + er * 4));
                    uint2 uw2 = __ldg(reinterpret_cast<const uint2*>(u_wout + er * 4));
                    float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gw2.x));
                    float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gw2.y));
                    float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uw2.x));
                    float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uw2.y));
                    ag = fmaf(xg.x, g0.x, fmaf(xg.y, g0.y, fmaf(xg.z, g1.x, fmaf(xg.w, g1.y, ag))));
                    au = fmaf(xu.x, u0.x, fmaf(xu.y, u0.y, fmaf(xu.z, u1.x, fmaf(xu.w, u1.y, au))));
                } else if (pre_xout_g != nullptr && pre_xout_u != nullptr && n_out <= 8) {
                    for (int oj = 0; oj < n_out; ++oj) {
                        ag = fmaf(__ldg(pre_xout_g + (size_t)sl * 8 + oj), __half2float(__ldg(g_wout + er * n_out + oj)), ag);
                        au = fmaf(__ldg(pre_xout_u + (size_t)sl * 8 + oj), __half2float(__ldg(u_wout + er * n_out + oj)), au);
                    }
                } else {
                    for (int oj = 0; oj < n_out; ++oj) {
                        int cg = g_ocol ? __ldg(g_ocol + (size_t)e * n_out + oj) : -1;
                        int cu = u_ocol ? __ldg(u_ocol + (size_t)e * n_out + oj) : -1;
                        if (cg >= 0) ag = fmaf(__half2float(__ldg(x_raw + cg)), __half2float(__ldg(g_wout + er * n_out + oj)), ag);
                        if (cu >= 0) au = fmaf(__half2float(__ldg(x_raw + cu)), __half2float(__ldg(u_wout + er * n_out + oj)), au);
                    }
                }
            }
            mid_out[(size_t)sl * N + row] = __float2half(ds_swiglu(ag, au, swiglu_limit));
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(128, 5) k_jangh_down_m1_4_spark(
    const half2* __restrict__ mid_h2,
    const float* __restrict__ mid_sc,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ tq2_packed,
    const half* __restrict__ tq2_scales,
    half* __restrict__ down_slot_out,
    int N, int K, int topk
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int sl = blockIdx.y;
    int row0 = (blockIdx.x * 4 + warp) * 8;
    if (sl >= topk || row0 >= N) return;
    int e = __ldg(topk_ids + sl);
    float xsc0 = __ldg(mid_sc + sl);
    const half2* xbase = mid_h2 + (size_t)sl * (K >> 1);
    int pieces = K >> 5;
    int row_words = pieces * 4;
    const uint4* p4 = reinterpret_cast<const uint4*>(tq2_packed + ((size_t)e * N + row0) * row_words);

    __shared__ alignas(16) uint4 s_w[4][288];
    uint4* sw = s_w[warp];
#pragma unroll
    for (int c = 0; c < 9; ++c) sw[c * 32 + lane] = ld_s_u4_256(p4 + c * 32 + lane);
    __syncwarp();

    int r_loc = lane >> 2;
    int slane = lane & 3;
    int row = row0 + r_loc;
    size_t er = (size_t)e * N + row;
    float rsc = __half2float(__ldg(tq2_scales + er));
    const uint4* sr = sw + r_loc * 36;
    half2 h_sub = __floats2half2_rn(519.5f, 519.5f);
    half2 h_a = __floats2half2_rn(0.2405000f, 0.2405000f);
    half2 h_b = __floats2half2_rn(0.0021000f, 0.0021000f);

    float acc = 0.0f;
    for (int pc0 = 0; pc0 < 36; pc0 += 4) {
        int pc = pc0 + slane;
        uint4 wv = sr[pc];
        const uint4* xp = reinterpret_cast<const uint4*>(xbase + pc * 16);
        uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
        half2 sh = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t ww = ws[q];
            uint4 xv = __ldg(xp + q);
            sh = __hfma2(decode_jangh_pair_h2<4>(ww, h_sub, h_a, h_b), *reinterpret_cast<const half2*>(&xv.x), sh);
            sh = __hfma2(decode_jangh_pair_h2<4>(ww >> 8, h_sub, h_a, h_b), *reinterpret_cast<const half2*>(&xv.y), sh);
            sh = __hfma2(decode_jangh_pair_h2<4>(ww >> 16, h_sub, h_a, h_b), *reinterpret_cast<const half2*>(&xv.z), sh);
            sh = __hfma2(decode_jangh_pair_h2<4>(ww >> 24, h_sub, h_a, h_b), *reinterpret_cast<const half2*>(&xv.w), sh);
        }
        float2 f = __half22float2(sh);
        acc += f.x + f.y;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (slane == 0) down_slot_out[(size_t)sl * N + row] = __float2half(acc * rsc * xsc0);
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS, int W4>
__global__ void __launch_bounds__(128, 6) k_jangt_pair_swiglu_dbuf_w9_spark(
    const half2* __restrict__ x_h2,
    const float* __restrict__ x_sc,
    const float* __restrict__ x_bias,
    const half* __restrict__ x_raw,
    const float* __restrict__ pre_xout_g,
    const float* __restrict__ pre_xout_u,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ g_packed,
    const float* __restrict__ g_scale,
    const int32_t* __restrict__ g_ocol,
    const half* __restrict__ g_wout,
    const uint32_t* __restrict__ u_packed,
    const float* __restrict__ u_scale,
    const int32_t* __restrict__ u_ocol,
    const half* __restrict__ u_wout,
    half* __restrict__ mid_out,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_per_route
) {
    int n_grp = d_num_grps[0];
    if (n_grp == 0) return;
    constexpr int TOTAL_U4 = 4 * W4;
    constexpr int N_FULL = TOTAL_U4 / 128;
    constexpr int N_REM = TOTAL_U4 - N_FULL * 128;
    constexpr int N_REGS = N_FULL + (N_REM > 0 ? 1 : 0);

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_tiles = N >> 2;
    int total_tiles = n_grp * n_tiles;

    __shared__ alignas(16) uint4 s_w[TOTAL_U4];
    __shared__ float s_ag[4][16];
    __shared__ int s_tidx;

    int lbit = lane * STEP_BITS;
    int lwi = lbit >> 5;
    int lsh = lbit & 31;

    auto apply_outliers_lane0 = [&](int e, size_t er, int sl, float& vg, float& vu) {
        if constexpr (HAS_OUTLIERS) {
            if (pre_xout_g != nullptr && pre_xout_u != nullptr && n_out == 4) {
                float4 xg = __ldg(reinterpret_cast<const float4*>(pre_xout_g + (size_t)sl * 8));
                float4 xu = __ldg(reinterpret_cast<const float4*>(pre_xout_u + (size_t)sl * 8));
                uint2 gw2 = __ldg(reinterpret_cast<const uint2*>(g_wout + er * 4));
                uint2 uw2 = __ldg(reinterpret_cast<const uint2*>(u_wout + er * 4));
                float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gw2.x));
                float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gw2.y));
                float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uw2.x));
                float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uw2.y));
                vg = fmaf(xg.x, g0.x, fmaf(xg.y, g0.y, fmaf(xg.z, g1.x, fmaf(xg.w, g1.y, vg))));
                vu = fmaf(xu.x, u0.x, fmaf(xu.y, u0.y, fmaf(xu.z, u1.x, fmaf(xu.w, u1.y, vu))));
            } else if (pre_xout_g != nullptr && pre_xout_u != nullptr && n_out <= 8) {
                for (int oj = 0; oj < n_out; ++oj) {
                    vg = fmaf(__ldg(pre_xout_g + (size_t)sl * 8 + oj), __half2float(__ldg(g_wout + er * n_out + oj)), vg);
                    vu = fmaf(__ldg(pre_xout_u + (size_t)sl * 8 + oj), __half2float(__ldg(u_wout + er * n_out + oj)), vu);
                }
            } else {
                int tok = sl / topk;
                for (int oj = 0; oj < n_out; ++oj) {
                    int cg = g_ocol ? __ldg(g_ocol + (size_t)e * n_out + oj) : -1;
                    int cu = u_ocol ? __ldg(u_ocol + (size_t)e * n_out + oj) : -1;
                    if (cg >= 0) vg = fmaf(__half2float(__ldg(x_raw + (size_t)tok * K + cg)), __half2float(__ldg(g_wout + er * n_out + oj)), vg);
                    if (cu >= 0) vu = fmaf(__half2float(__ldg(x_raw + (size_t)tok * K + cu)), __half2float(__ldg(u_wout + er * n_out + oj)), vu);
                }
            }
        }
    };

    auto load4 = [&](int tidx, const uint32_t* base_p, uint4 nr[N_REGS]) {
        if (tidx < total_tiles) {
            int grp = tidx / n_tiles;
            int row0 = (tidx - grp * n_tiles) * 4;
            int e = __ldg(grp_exp + grp);
            const uint4* p4 = reinterpret_cast<const uint4*>(base_p + ((size_t)e * N + row0) * W);
#pragma unroll
            for (int c = 0; c < N_FULL; ++c) {
                nr[c] = ld_s_u4_256(p4 + c * 128 + tid);
            }
            if constexpr (N_REM > 0) {
                if (tid < N_REM) nr[N_FULL] = ld_s_u4_256(p4 + N_FULL * 128 + tid);
            }
        }
    };

    auto store4 = [&](const uint4 nr[N_REGS]) {
#pragma unroll
        for (int c = 0; c < N_FULL; ++c) {
            s_w[c * 128 + tid] = nr[c];
        }
        if constexpr (N_REM > 0) {
            if (tid < N_REM) s_w[N_FULL * 128 + tid] = nr[N_FULL];
        }
    };

    auto grab_tile = [&]() -> int {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        return s_tidx;
    };

    uint4 nr[N_REGS];
    int tidx = grab_tile();
    if (tidx >= total_tiles) return;
    load4(tidx, g_packed, nr);
    const uint32_t* sr = reinterpret_cast<const uint32_t*>(s_w) + warp * W;

    while (tidx < total_tiles) {
        store4(nr);
        __syncthreads();
        load4(tidx, u_packed, nr);

        int grp = tidx / n_tiles;
        int row0 = (tidx - grp * n_tiles) * 4;
        int row = row0 + warp;
        int e = __ldg(grp_exp + grp);
        int cnt = __ldg(grp_cnt + grp);
        size_t er = (size_t)e * N + row;
        float gs = __ldg(g_scale + er);
        float us = __ldg(u_scale + er);

        if (cnt == 1) {
            int sl = __ldg(grp_slots + grp * 16);
            int xi = x_per_route ? sl : (sl / topk);
            const half2* xh = x_h2 + (size_t)xi * (K >> 1);
            float ag = 0.0f;
            for (int ch = 0; ch < 5; ++ch) {
                half2 gh = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int g = ch * 4 + sub;
                    int g8 = g * 32 + lane;
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                    int sw0 = g * STEP_BITS + lwi;
                    uint32_t w0 = sr[sw0];
                    uint32_t w1 = (lsh + SH3 + 12 > 32) ? sr[sw0 + 1] : 0u;
                    uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                    gh = __hfma2(decode_trellis_raw_h2<MULT>(b & 0xFFFu), *reinterpret_cast<const half2*>(&xv.x), gh);
                    gh = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.y), gh);
                    gh = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.z), gh);
                    gh = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.w), gh);
                }
                float2 fg = __half22float2(gh);
                ag += fg.x + fg.y;
            }
            float xsc = __ldg(x_sc + xi), xb = __ldg(x_bias + xi);
            ag = (warp_sum(ag) * xsc + xb) * gs;

            __syncthreads();
            store4(nr);
            int next_tidx = grab_tile();
            load4(next_tidx, g_packed, nr);

            float au = 0.0f;
            for (int ch = 0; ch < 5; ++ch) {
                half2 uh = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int g = ch * 4 + sub;
                    int g8 = g * 32 + lane;
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                    int sw0 = g * STEP_BITS + lwi;
                    uint32_t w0 = sr[sw0];
                    uint32_t w1 = (lsh + SH3 + 12 > 32) ? sr[sw0 + 1] : 0u;
                    uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                    uh = __hfma2(decode_trellis_raw_h2<MULT>(b & 0xFFFu), *reinterpret_cast<const half2*>(&xv.x), uh);
                    uh = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.y), uh);
                    uh = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.z), uh);
                    uh = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.w), uh);
                }
                float2 fu = __half22float2(uh);
                au += fu.x + fu.y;
            }
            au = (warp_sum(au) * xsc + xb) * us;
            if (lane == 0) {
                apply_outliers_lane0(e, er, sl, ag, au);
                mid_out[(size_t)sl * N + row] = __float2half(ds_swiglu(ag, au, swiglu_limit));
            }
            tidx = next_tidx;
            __syncthreads();
        } else {
            for (int cb = 0; cb < cnt; cb += 4) {
                int crem = min(4, cnt - cb);
                int sl0 = __ldg(grp_slots + grp * 16 + cb + 0);
                int sl1 = (crem > 1) ? __ldg(grp_slots + grp * 16 + cb + 1) : 0;
                int sl2 = (crem > 2) ? __ldg(grp_slots + grp * 16 + cb + 2) : 0;
                int sl3 = (crem > 3) ? __ldg(grp_slots + grp * 16 + cb + 3) : 0;
                int xi0 = x_per_route ? sl0 : (sl0 / topk);
                int xi1 = x_per_route ? sl1 : (sl1 / topk);
                int xi2 = x_per_route ? sl2 : (sl2 / topk);
                int xi3 = x_per_route ? sl3 : (sl3 / topk);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int ch = 0; ch < 5; ++ch) {
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    half2 h0 = z, h1 = z, h2 = z, h3 = z;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        int g = ch * 4 + sub;
                        int g8 = g * 32 + lane;
                        int sw0 = g * STEP_BITS + lwi;
                        uint32_t w0 = sr[sw0];
                        uint32_t w1 = (lsh + SH3 + 12 > 32) ? sr[sw0 + 1] : 0u;
                        uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                        half2 d0 = decode_trellis_raw_h2<MULT>(b & 0xFFFu);
                        half2 d1 = decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu);
                        half2 d2 = decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu);
                        half2 d3 = decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu);
                        auto dot_x = [&](int xi, half2& acc) {
                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_h2 + (size_t)xi * (K >> 1) + g8 * 4));
                            acc = __hfma2(d0, *reinterpret_cast<const half2*>(&xv.x), acc);
                            acc = __hfma2(d1, *reinterpret_cast<const half2*>(&xv.y), acc);
                            acc = __hfma2(d2, *reinterpret_cast<const half2*>(&xv.z), acc);
                            acc = __hfma2(d3, *reinterpret_cast<const half2*>(&xv.w), acc);
                        };
                        dot_x(xi0, h0);
                        if (crem > 1) dot_x(xi1, h1);
                        if (crem > 2) dot_x(xi2, h2);
                        if (crem > 3) dot_x(xi3, h3);
                    }
                    { float2 f = __half22float2(h0); a0 += f.x + f.y; }
                    if (crem > 1) { float2 f = __half22float2(h1); a1 += f.x + f.y; }
                    if (crem > 2) { float2 f = __half22float2(h2); a2 += f.x + f.y; }
                    if (crem > 3) { float2 f = __half22float2(h3); a3 += f.x + f.y; }
                }
                auto st_g = [&](int idx, int xi, float a) {
                    float v = (warp_sum(a) * __ldg(x_sc + xi) + __ldg(x_bias + xi)) * gs;
                    if (lane == 0) s_ag[warp][idx] = v;
                };
                st_g(cb + 0, xi0, a0);
                if (crem > 1) st_g(cb + 1, xi1, a1);
                if (crem > 2) st_g(cb + 2, xi2, a2);
                if (crem > 3) st_g(cb + 3, xi3, a3);
            }
            __syncthreads();
            store4(nr);
            int next_tidx = grab_tile();
            load4(next_tidx, g_packed, nr);

            for (int cb = 0; cb < cnt; cb += 4) {
                int crem = min(4, cnt - cb);
                int sl0 = __ldg(grp_slots + grp * 16 + cb + 0);
                int sl1 = (crem > 1) ? __ldg(grp_slots + grp * 16 + cb + 1) : 0;
                int sl2 = (crem > 2) ? __ldg(grp_slots + grp * 16 + cb + 2) : 0;
                int sl3 = (crem > 3) ? __ldg(grp_slots + grp * 16 + cb + 3) : 0;
                int xi0 = x_per_route ? sl0 : (sl0 / topk);
                int xi1 = x_per_route ? sl1 : (sl1 / topk);
                int xi2 = x_per_route ? sl2 : (sl2 / topk);
                int xi3 = x_per_route ? sl3 : (sl3 / topk);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int ch = 0; ch < 5; ++ch) {
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    half2 h0 = z, h1 = z, h2 = z, h3 = z;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        int g = ch * 4 + sub;
                        int g8 = g * 32 + lane;
                        int sw0 = g * STEP_BITS + lwi;
                        uint32_t w0 = sr[sw0];
                        uint32_t w1 = (lsh + SH3 + 12 > 32) ? sr[sw0 + 1] : 0u;
                        uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                        half2 d0 = decode_trellis_raw_h2<MULT>(b & 0xFFFu);
                        half2 d1 = decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu);
                        half2 d2 = decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu);
                        half2 d3 = decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu);
                        auto dot_x = [&](int xi, half2& acc) {
                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_h2 + (size_t)xi * (K >> 1) + g8 * 4));
                            acc = __hfma2(d0, *reinterpret_cast<const half2*>(&xv.x), acc);
                            acc = __hfma2(d1, *reinterpret_cast<const half2*>(&xv.y), acc);
                            acc = __hfma2(d2, *reinterpret_cast<const half2*>(&xv.z), acc);
                            acc = __hfma2(d3, *reinterpret_cast<const half2*>(&xv.w), acc);
                        };
                        dot_x(xi0, h0);
                        if (crem > 1) dot_x(xi1, h1);
                        if (crem > 2) dot_x(xi2, h2);
                        if (crem > 3) dot_x(xi3, h3);
                    }
                    { float2 f = __half22float2(h0); a0 += f.x + f.y; }
                    if (crem > 1) { float2 f = __half22float2(h1); a1 += f.x + f.y; }
                    if (crem > 2) { float2 f = __half22float2(h2); a2 += f.x + f.y; }
                    if (crem > 3) { float2 f = __half22float2(h3); a3 += f.x + f.y; }
                }
                auto em_u = [&](int idx, int sl, int xi, float a) {
                    float vu = (warp_sum(a) * __ldg(x_sc + xi) + __ldg(x_bias + xi)) * us;
                    if (lane == 0) {
                        float vg = s_ag[warp][idx];
                        apply_outliers_lane0(e, er, sl, vg, vu);
                        mid_out[(size_t)sl * N + row] = __float2half(ds_swiglu(vg, vu, swiglu_limit));
                    }
                };
                em_u(cb + 0, sl0, xi0, a0);
                if (crem > 1) em_u(cb + 1, sl1, xi1, a1);
                if (crem > 2) em_u(cb + 2, sl2, xi2, a2);
                if (crem > 3) em_u(cb + 3, sl3, xi3, a3);
            }
            tidx = next_tidx;
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128, 6) k_jangh_down_reg_w9_spark(
    const half2* __restrict__ mid_h2,
    const float* __restrict__ mid_sc,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ tq2_packed,
    const half* __restrict__ tq2_scales,
    half* __restrict__ down_slot_out,
    int N, int K
) {
    int n_grp = d_num_grps[0];
    if (n_grp == 0) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int sub = lane >> 4;
    int slane = lane & 15;
    int r_loc = warp * 2 + sub;
    int n_tiles = N >> 3;
    int total_tiles = n_grp * n_tiles;
    int pieces = K >> 5;
    int row_words = pieces * 4;
    half2 h_sub = __floats2half2_rn(519.5f, 519.5f);
    half2 h_a = __floats2half2_rn(0.2405000f, 0.2405000f);
    half2 h_b = __floats2half2_rn(0.0021000f, 0.0021000f);

    __shared__ alignas(16) uint4 s_w[288];
    __shared__ int s_tidx;

    auto grab_tile = [&]() -> int {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        return s_tidx;
    };

    auto load_tile = [&](int tidx, uint4& r0, uint4& r1, uint4& r2) {
        if (tidx < total_tiles) {
            int grp = tidx / n_tiles;
            int row0 = (tidx - grp * n_tiles) * 8;
            int e = __ldg(grp_exp + grp);
            const uint4* p4 = reinterpret_cast<const uint4*>(tq2_packed + ((size_t)e * N + row0) * row_words);
            r0 = ld_s_u4_256(p4 + tid);
            r1 = ld_s_u4_256(p4 + tid + 128);
            if (tid < 32) r2 = ld_s_u4_256(p4 + tid + 256);
        }
    };

    int tidx = grab_tile();
    if (tidx >= total_tiles) return;
    uint4 nr0 = make_uint4(0u, 0u, 0u, 0u), nr1 = make_uint4(0u, 0u, 0u, 0u), nr2 = make_uint4(0u, 0u, 0u, 0u);
    load_tile(tidx, nr0, nr1, nr2);
    const uint4* sr = s_w + r_loc * 36;

    while (tidx < total_tiles) {
        s_w[tid] = nr0;
        s_w[tid + 128] = nr1;
        if (tid < 32) s_w[tid + 256] = nr2;
        int next_tidx = grab_tile();
        load_tile(next_tidx, nr0, nr1, nr2);

        int grp = tidx / n_tiles;
        int row0 = (tidx - grp * n_tiles) * 8;
        int e = __ldg(grp_exp + grp);
        int cnt = __ldg(grp_cnt + grp);
        int row = row0 + r_loc;
        size_t er = (size_t)e * N + row;
        float rsc = __half2float(__ldg(tq2_scales + er));

        if (cnt == 1) {
            int sl = __ldg(grp_slots + grp * 16);
            float xsc0 = __ldg(mid_sc + sl);
            const half2* xbase = mid_h2 + (size_t)sl * (K >> 1);
            float acc = 0.0f;
            for (int pc = slane; pc < 36; pc += 16) {
                uint4 wv = sr[pc];
                const uint4* xp = reinterpret_cast<const uint4*>(xbase + pc * 16);
                uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
                half2 sh = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t ww = ws[q];
                    uint4 xv = __ldg(xp + q);
                    sh = __hfma2(decode_jangh_pair_h2<4>(ww, h_sub, h_a, h_b), *reinterpret_cast<const half2*>(&xv.x), sh);
                    sh = __hfma2(decode_jangh_pair_h2<4>(ww >> 8, h_sub, h_a, h_b), *reinterpret_cast<const half2*>(&xv.y), sh);
                    sh = __hfma2(decode_jangh_pair_h2<4>(ww >> 16, h_sub, h_a, h_b), *reinterpret_cast<const half2*>(&xv.z), sh);
                    sh = __hfma2(decode_jangh_pair_h2<4>(ww >> 24, h_sub, h_a, h_b), *reinterpret_cast<const half2*>(&xv.w), sh);
                }
                float2 f = __half22float2(sh);
                acc += f.x + f.y;
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 8);
            acc += __shfl_xor_sync(0xffffffffu, acc, 4);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            if (slane == 0) down_slot_out[(size_t)sl * N + row] = __float2half(acc * rsc * xsc0);
        } else {
            for (int cb = 0; cb < cnt; cb += 4) {
                int crem = min(4, cnt - cb);
                int sl0 = __ldg(grp_slots + grp * 16 + cb + 0);
                int sl1 = (crem > 1) ? __ldg(grp_slots + grp * 16 + cb + 1) : 0;
                int sl2 = (crem > 2) ? __ldg(grp_slots + grp * 16 + cb + 2) : 0;
                int sl3 = (crem > 3) ? __ldg(grp_slots + grp * 16 + cb + 3) : 0;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int pc = slane; pc < 36; pc += 16) {
                    uint4 wv = sr[pc];
                    uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    half2 s0 = z, s1 = z, s2 = z, s3 = z;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint32_t ww = ws[q];
                        half2 l0 = decode_jangh_pair_h2<4>(ww, h_sub, h_a, h_b);
                        half2 l1 = decode_jangh_pair_h2<4>(ww >> 8, h_sub, h_a, h_b);
                        half2 l2 = decode_jangh_pair_h2<4>(ww >> 16, h_sub, h_a, h_b);
                        half2 l3 = decode_jangh_pair_h2<4>(ww >> 24, h_sub, h_a, h_b);
                        auto dot_s = [&](int sl, half2& sh) {
                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(mid_h2 + (size_t)sl * (K >> 1) + pc * 16) + q);
                            sh = __hfma2(l0, *reinterpret_cast<const half2*>(&xv.x), sh);
                            sh = __hfma2(l1, *reinterpret_cast<const half2*>(&xv.y), sh);
                            sh = __hfma2(l2, *reinterpret_cast<const half2*>(&xv.z), sh);
                            sh = __hfma2(l3, *reinterpret_cast<const half2*>(&xv.w), sh);
                        };
                        dot_s(sl0, s0);
                        if (crem > 1) dot_s(sl1, s1);
                        if (crem > 2) dot_s(sl2, s2);
                        if (crem > 3) dot_s(sl3, s3);
                    }
                    { float2 f = __half22float2(s0); a0 += f.x + f.y; }
                    if (crem > 1) { float2 f = __half22float2(s1); a1 += f.x + f.y; }
                    if (crem > 2) { float2 f = __half22float2(s2); a2 += f.x + f.y; }
                    if (crem > 3) { float2 f = __half22float2(s3); a3 += f.x + f.y; }
                }
                auto emit_s = [&](int sl, float a) {
                    a += __shfl_xor_sync(0xffffffffu, a, 8);
                    a += __shfl_xor_sync(0xffffffffu, a, 4);
                    a += __shfl_xor_sync(0xffffffffu, a, 2);
                    a += __shfl_xor_sync(0xffffffffu, a, 1);
                    if (slane == 0) down_slot_out[(size_t)sl * N + row] = __float2half(a * rsc * __ldg(mid_sc + sl));
                };
                emit_s(sl0, a0);
                if (crem > 1) emit_s(sl1, a1);
                if (crem > 2) emit_s(sl2, a2);
                if (crem > 3) emit_s(sl3, a3);
            }
        }
        tidx = next_tidx;
        __syncthreads();
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(128, 6) k_jangt_down_dbuf_w9_spark(
    const half2* __restrict__ mid_h2,
    const float* __restrict__ mid_sc,
    const float* __restrict__ mid_bias,
    const half* __restrict__ mid_raw,
    const float* __restrict__ pre_xout_dn,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ d_packed,
    const float* __restrict__ d_scale,
    const int32_t* __restrict__ d_ocol,
    const half* __restrict__ d_wout,
    half* __restrict__ down_slot_out,
    int N, int K, int W, int n_out
) {
    int n_grp = d_num_grps[0];
    if (n_grp == 0) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int sub = lane >> 4;
    int slane = lane & 15;
    int r_loc = warp * 2 + sub;
    int n_tiles = N >> 3;
    int total_tiles = n_grp * n_tiles;
    int n_groups8 = K >> 3;
    int lbit = slane * STEP_BITS;
    int lwi = lbit >> 5;
    int lsh = lbit & 31;
    constexpr int SUB_WORDS = STEP_BITS >> 1;
    int u4_8 = W << 1;

    __shared__ alignas(16) uint4 s_w[256];
    __shared__ int s_tidx;

    auto apply_dn_outliers_slane0 = [&](int e, size_t er, int sl, float& val) {
        if constexpr (HAS_OUTLIERS) {
            if (pre_xout_dn != nullptr && n_out == 4) {
                float4 xd = __ldg(reinterpret_cast<const float4*>(pre_xout_dn + (size_t)sl * 8));
                uint2 dw2 = __ldg(reinterpret_cast<const uint2*>(d_wout + er * 4));
                float2 d0 = __half22float2(*reinterpret_cast<const half2*>(&dw2.x));
                float2 d1 = __half22float2(*reinterpret_cast<const half2*>(&dw2.y));
                val = fmaf(xd.x, d0.x, fmaf(xd.y, d0.y, fmaf(xd.z, d1.x, fmaf(xd.w, d1.y, val))));
            } else if (pre_xout_dn != nullptr && n_out <= 8) {
                for (int oj = 0; oj < n_out; ++oj) {
                    val = fmaf(__ldg(pre_xout_dn + (size_t)sl * 8 + oj), __half2float(__ldg(d_wout + er * n_out + oj)), val);
                }
            } else {
                for (int oj = 0; oj < n_out; ++oj) {
                    int col = d_ocol ? __ldg(d_ocol + (size_t)e * n_out + oj) : -1;
                    if (col >= 0) val = fmaf(__half2float(__ldg(mid_raw + (size_t)sl * K + col)), __half2float(__ldg(d_wout + er * n_out + oj)), val);
                }
            }
        }
    };

    auto load_8rows = [&](int tidx, uint4& r0, uint4& r1) {
        if (tidx < total_tiles) {
            int grp = tidx / n_tiles;
            int row0 = (tidx - grp * n_tiles) * 8;
            int e = __ldg(grp_exp + grp);
            const uint4* p4 = reinterpret_cast<const uint4*>(d_packed + ((size_t)e * N + row0) * W);
            r0 = (tid < u4_8) ? ld_s_u4_256(p4 + tid) : make_uint4(0u, 0u, 0u, 0u);
            r1 = (tid + 128 < u4_8) ? ld_s_u4_256(p4 + tid + 128) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto grab_tile = [&]() -> int {
        if (tid == 0) s_tidx = atomicAdd(d_tile_ctr, 1);
        __syncthreads();
        return s_tidx;
    };

    int tidx = grab_tile();
    if (tidx >= total_tiles) return;
    uint4 nr0 = make_uint4(0u, 0u, 0u, 0u), nr1 = make_uint4(0u, 0u, 0u, 0u);
    load_8rows(tidx, nr0, nr1);
    const uint32_t* sr = reinterpret_cast<const uint32_t*>(s_w) + r_loc * W;

    while (tidx < total_tiles) {
        if (tid < u4_8) s_w[tid] = nr0;
        if (tid + 128 < u4_8) s_w[tid + 128] = nr1;
        int next_tidx = grab_tile();
        load_8rows(next_tidx, nr0, nr1);

        int grp = tidx / n_tiles;
        int row0 = (tidx - grp * n_tiles) * 8;
        int e = __ldg(grp_exp + grp);
        int cnt = __ldg(grp_cnt + grp);
        int row = row0 + r_loc;
        size_t er = (size_t)e * N + row;
        float ds = __ldg(d_scale + er);

        if (cnt == 1) {
            int sl = __ldg(grp_slots + grp * 16);
            const half2* xh = mid_h2 + (size_t)sl * (K >> 1);
            float acc = 0.0f;
            for (int g0 = 0; g0 < n_groups8; g0 += 64) {
                int wb = (g0 >> 5) * STEP_BITS;
                half2 ah = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int sk = 0; sk < 4; ++sk) {
                    int g8 = g0 + sk * 16 + slane;
                    if (g8 >= n_groups8) break;
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                    int sw0 = wb + sk * SUB_WORDS + lwi;
                    uint32_t w0 = sr[sw0], w1 = (lsh + SH3 + 12 > 32) ? sr[sw0 + 1] : 0u;
                    uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                    ah = __hfma2(decode_trellis_raw_h2<MULT>(b & 0xFFFu), *reinterpret_cast<const half2*>(&xv.x), ah);
                    ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.y), ah);
                    ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.z), ah);
                    ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.w), ah);
                }
                float2 f = __half22float2(ah);
                acc += f.x + f.y;
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 8);
            acc += __shfl_xor_sync(0xffffffffu, acc, 4);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            if (slane == 0) {
                float v = (acc * __ldg(mid_sc + sl) + __ldg(mid_bias + sl)) * ds;
                apply_dn_outliers_slane0(e, er, sl, v);
                down_slot_out[(size_t)sl * N + row] = __float2half(v);
            }
        } else {
            for (int cb = 0; cb < cnt; cb += 4) {
                int crem = min(4, cnt - cb);
                int sl0 = __ldg(grp_slots + grp * 16 + cb + 0);
                int sl1 = (crem > 1) ? __ldg(grp_slots + grp * 16 + cb + 1) : 0;
                int sl2 = (crem > 2) ? __ldg(grp_slots + grp * 16 + cb + 2) : 0;
                int sl3 = (crem > 3) ? __ldg(grp_slots + grp * 16 + cb + 3) : 0;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int g0 = 0; g0 < n_groups8; g0 += 64) {
                    int wb = (g0 >> 5) * STEP_BITS;
                    half2 z = __floats2half2_rn(0.0f, 0.0f);
                    half2 ah0 = z, ah1 = z, ah2 = z, ah3 = z;
                    for (int sk = 0; sk < 4; ++sk) {
                        int g8 = g0 + sk * 16 + slane;
                        if (g8 >= n_groups8) break;
                        int sw0 = wb + sk * SUB_WORDS + lwi;
                        uint32_t w0 = sr[sw0], w1 = (lsh + SH3 + 12 > 32) ? sr[sw0 + 1] : 0u;
                        uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                        half2 v0 = decode_trellis_raw_h2<MULT>(b & 0xFFFu);
                        half2 v1 = decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu);
                        half2 v2 = decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu);
                        half2 v3 = decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu);
                        auto dot_s = [&](int sl, half2& ah) {
                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(mid_h2 + (size_t)sl * (K >> 1) + g8 * 4));
                            ah = __hfma2(v0, *reinterpret_cast<const half2*>(&xv.x), ah);
                            ah = __hfma2(v1, *reinterpret_cast<const half2*>(&xv.y), ah);
                            ah = __hfma2(v2, *reinterpret_cast<const half2*>(&xv.z), ah);
                            ah = __hfma2(v3, *reinterpret_cast<const half2*>(&xv.w), ah);
                        };
                        dot_s(sl0, ah0);
                        if (crem > 1) dot_s(sl1, ah1);
                        if (crem > 2) dot_s(sl2, ah2);
                        if (crem > 3) dot_s(sl3, ah3);
                    }
                    { float2 f = __half22float2(ah0); a0 += f.x + f.y; }
                    if (crem > 1) { float2 f = __half22float2(ah1); a1 += f.x + f.y; }
                    if (crem > 2) { float2 f = __half22float2(ah2); a2 += f.x + f.y; }
                    if (crem > 3) { float2 f = __half22float2(ah3); a3 += f.x + f.y; }
                }
                auto emit_s = [&](int sl, float a) {
                    a += __shfl_xor_sync(0xffffffffu, a, 8);
                    a += __shfl_xor_sync(0xffffffffu, a, 4);
                    a += __shfl_xor_sync(0xffffffffu, a, 2);
                    a += __shfl_xor_sync(0xffffffffu, a, 1);
                    if (slane == 0) {
                        float v = (a * __ldg(mid_sc + sl) + __ldg(mid_bias + sl)) * ds;
                        apply_dn_outliers_slane0(e, er, sl, v);
                        down_slot_out[(size_t)sl * N + row] = __float2half(v);
                    }
                };
                emit_s(sl0, a0);
                if (crem > 1) emit_s(sl1, a1);
                if (crem > 2) emit_s(sl2, a2);
                if (crem > 3) emit_s(sl3, a3);
            }
        }
        tidx = next_tidx;
        __syncthreads();
    }
}

static void dispatch_jangt_gu_spark(
    int bits_x2, bool has_out,
    const half2* x_h2, const float* x_sc, const float* x_bias, const half* x_raw,
    const float* pre_xout_g, const float* pre_xout_u,
    const MoeWs& ws,
    const uint32_t* gp, const float* gs, const int32_t* goc, const half* gwo,
    const uint32_t* up, const float* us, const int32_t* uoc, const half* uwo,
    half* mid_out, int N, int K, int W, int topk, int n_out, float swiglu_lim,
    bool x_per_route, int grid, cudaStream_t s
) {
    if (K == 5120 && (N & 3) == 0 && (W & 3) == 0 && bits_x2 >= 2 && bits_x2 <= 6 &&
        W == (20 * bits_x2 + 1) * 4 &&
        (((uintptr_t)gp & 15u) == 0u) && (((uintptr_t)up & 15u) == 0u)) {
        int g9 = ws.sm_count * 6;
        if (has_out) {
            switch (bits_x2) {
                case 2: k_jangt_pair_swiglu_dbuf_w9_spark<8, 2, 4, 6, 590428815u, true, 41><<<g9, 128, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); return;
                case 3: k_jangt_pair_swiglu_dbuf_w9_spark<12, 2, 6, 8, 2124823417u, true, 61><<<g9, 128, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); return;
                case 4: k_jangt_pair_swiglu_dbuf_w9_spark<16, 4, 8, 12, 636231159u, true, 81><<<g9, 128, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); return;
                case 5: k_jangt_pair_swiglu_dbuf_w9_spark<20, 4, 10, 14, 636231159u, true, 101><<<g9, 128, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); return;
                default: k_jangt_pair_swiglu_dbuf_w9_spark<24, 6, 12, 18, 668265263u, true, 121><<<g9, 128, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); return;
            }
        } else {
            switch (bits_x2) {
                case 2: k_jangt_pair_swiglu_dbuf_w9_spark<8, 2, 4, 6, 590428815u, false, 41><<<g9, 128, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); return;
                case 3: k_jangt_pair_swiglu_dbuf_w9_spark<12, 2, 6, 8, 2124823417u, false, 61><<<g9, 128, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); return;
                case 4: k_jangt_pair_swiglu_dbuf_w9_spark<16, 4, 8, 12, 636231159u, false, 81><<<g9, 128, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); return;
                case 5: k_jangt_pair_swiglu_dbuf_w9_spark<20, 4, 10, 14, 636231159u, false, 101><<<g9, 128, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); return;
                default: k_jangt_pair_swiglu_dbuf_w9_spark<24, 6, 12, 18, 668265263u, false, 121><<<g9, 128, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); return;
            }
        }
    }
    if (has_out) {
        switch (bits_x2) {
            case 2: k_jangt_pair_swiglu_grouped_spark<8, 2, 4, 6, 590428815u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 3: k_jangt_pair_swiglu_grouped_spark<12, 2, 6, 8, 2124823417u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 4: k_jangt_pair_swiglu_grouped_spark<16, 4, 8, 12, 636231159u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 5: k_jangt_pair_swiglu_grouped_spark<20, 4, 10, 14, 636231159u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            default: k_jangt_pair_swiglu_grouped_spark<24, 6, 12, 18, 668265263u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
        }
    } else {
        switch (bits_x2) {
            case 2: k_jangt_pair_swiglu_grouped_spark<8, 2, 4, 6, 590428815u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 3: k_jangt_pair_swiglu_grouped_spark<12, 2, 6, 8, 2124823417u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 4: k_jangt_pair_swiglu_grouped_spark<16, 4, 8, 12, 636231159u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 5: k_jangt_pair_swiglu_grouped_spark<20, 4, 10, 14, 636231159u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            default: k_jangt_pair_swiglu_grouped_spark<24, 6, 12, 18, 668265263u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
        }
    }
}

static void dispatch_jangt_down_spark(
    int bits_x2, bool has_out,
    const half2* mid_h2, const float* mid_sc, const float* mid_bias, const half* mid_raw,
    const float* pre_xout_dn,
    const MoeWs& ws,
    const uint32_t* dp, const float* ds, const int32_t* doc, const half* dwo,
    half* out, int N, int K, int W, int n_out, int grid, cudaStream_t s
) {
    if (K == 1152 && (N & 7) == 0 && (W & 3) == 0 && bits_x2 >= 2 && bits_x2 <= 6 &&
        W <= 128 && (((uintptr_t)dp & 15u) == 0u)) {
        int g9 = ws.sm_count * 6;
        if (has_out) {
            switch (bits_x2) {
                case 2: k_jangt_down_dbuf_w9_spark<8, 2, 4, 6, 590428815u, true><<<g9, 128, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); return;
                case 3: k_jangt_down_dbuf_w9_spark<12, 2, 6, 8, 2124823417u, true><<<g9, 128, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); return;
                case 4: k_jangt_down_dbuf_w9_spark<16, 4, 8, 12, 636231159u, true><<<g9, 128, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); return;
                case 5: k_jangt_down_dbuf_w9_spark<20, 4, 10, 14, 636231159u, true><<<g9, 128, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); return;
                default: k_jangt_down_dbuf_w9_spark<24, 6, 12, 18, 668265263u, true><<<g9, 128, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); return;
            }
        } else {
            switch (bits_x2) {
                case 2: k_jangt_down_dbuf_w9_spark<8, 2, 4, 6, 590428815u, false><<<g9, 128, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); return;
                case 3: k_jangt_down_dbuf_w9_spark<12, 2, 6, 8, 2124823417u, false><<<g9, 128, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); return;
                case 4: k_jangt_down_dbuf_w9_spark<16, 4, 8, 12, 636231159u, false><<<g9, 128, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); return;
                case 5: k_jangt_down_dbuf_w9_spark<20, 4, 10, 14, 636231159u, false><<<g9, 128, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); return;
                default: k_jangt_down_dbuf_w9_spark<24, 6, 12, 18, 668265263u, false><<<g9, 128, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); return;
            }
        }
    }
    bool small_k = (K <= 1152);
    if (small_k) {
        if (has_out) {
            switch (bits_x2) {
                case 2: k_jangt_down_grouped_spark<8, 2, 4, 6, 590428815u, true, true><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
                case 3: k_jangt_down_grouped_spark<12, 2, 6, 8, 2124823417u, true, true><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
                case 4: k_jangt_down_grouped_spark<16, 4, 8, 12, 636231159u, true, true><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
                case 5: k_jangt_down_grouped_spark<20, 4, 10, 14, 636231159u, true, true><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
                default: k_jangt_down_grouped_spark<24, 6, 12, 18, 668265263u, true, true><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            }
        } else {
            switch (bits_x2) {
                case 2: k_jangt_down_grouped_spark<8, 2, 4, 6, 590428815u, false, true><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
                case 3: k_jangt_down_grouped_spark<12, 2, 6, 8, 2124823417u, false, true><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
                case 4: k_jangt_down_grouped_spark<16, 4, 8, 12, 636231159u, false, true><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
                case 5: k_jangt_down_grouped_spark<20, 4, 10, 14, 636231159u, false, true><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
                default: k_jangt_down_grouped_spark<24, 6, 12, 18, 668265263u, false, true><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            }
        }
        return;
    }
    if (has_out) {
        switch (bits_x2) {
            case 2: k_jangt_down_grouped_spark<8, 2, 4, 6, 590428815u, true, false><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 3: k_jangt_down_grouped_spark<12, 2, 6, 8, 2124823417u, true, false><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 4: k_jangt_down_grouped_spark<16, 4, 8, 12, 636231159u, true, false><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 5: k_jangt_down_grouped_spark<20, 4, 10, 14, 636231159u, true, false><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            default: k_jangt_down_grouped_spark<24, 6, 12, 18, 668265263u, true, false><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
        }
    } else {
        switch (bits_x2) {
            case 2: k_jangt_down_grouped_spark<8, 2, 4, 6, 590428815u, false, false><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 3: k_jangt_down_grouped_spark<12, 2, 6, 8, 2124823417u, false, false><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 4: k_jangt_down_grouped_spark<16, 4, 8, 12, 636231159u, false, false><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 5: k_jangt_down_grouped_spark<20, 4, 10, 14, 636231159u, false, false><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            default: k_jangt_down_grouped_spark<24, 6, 12, 18, 668265263u, false, false><<<grid, 64, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
        }
    }
}

constexpr int kRadCertHeadMaxCands = 4096;
constexpr int kRadCertHeadMaxUnion = 131072;

struct CertHeadScratch {
    int8_t* d_x_i8 = nullptr;
    float* d_x_i8_sc = nullptr;
    int32_t* d_x_i8_sum8 = nullptr;
    float* d_x_sq = nullptr;
    float* d_dx_sq = nullptr;
    float* d_x_l2 = nullptr;
    float* d_dx_l2 = nullptr;
    int32_t* d_seed_id = nullptr;
    int32_t* d_cand_cnt = nullptr;
    int32_t* d_cand_ids = nullptr;
    int32_t* d_union_cnt = nullptr;
    int32_t* d_union_ids = nullptr;
    uint32_t* d_union_mask = nullptr;
    float* d_part_v = nullptr;
    int32_t* d_part_i = nullptr;
    uint32_t* d_row_done = nullptr;
    float* d_logits_f32 = nullptr;
    size_t cap_logits = 0;
    bool ready = false;
    void ensure() {
        if (ready) return;
        cudaMalloc(&d_x_i8, 32ULL * 5120ULL);
        cudaMalloc(&d_x_i8_sc, 32ULL * 160ULL * sizeof(float));
        cudaMalloc(&d_x_i8_sum8, 32ULL * 160ULL * sizeof(int32_t));
        cudaMalloc(&d_x_sq, 32ULL * 16ULL * sizeof(float));
        cudaMalloc(&d_dx_sq, 32ULL * 16ULL * sizeof(float));
        cudaMalloc(&d_x_l2, 32ULL * 16ULL * sizeof(float));
        cudaMalloc(&d_dx_l2, 32ULL * 16ULL * sizeof(float));
        cudaMalloc(&d_seed_id, 32ULL * 4ULL * sizeof(int32_t));
        cudaMalloc(&d_cand_cnt, 32ULL * sizeof(int32_t));
        cudaMalloc(&d_cand_ids, 32ULL * kRadCertHeadMaxCands * sizeof(int32_t));
        cudaMalloc(&d_union_cnt, sizeof(int32_t));
        cudaMalloc(&d_union_ids, (size_t)kRadCertHeadMaxUnion * sizeof(int32_t));
        cudaMalloc(&d_union_mask, (size_t)kRadCertHeadMaxUnion * sizeof(uint32_t));
        cudaMalloc(&d_part_v, 32ULL * 32ULL * sizeof(float));
        cudaMalloc(&d_part_i, 32ULL * 32ULL * sizeof(int32_t));
        cudaMalloc(&d_row_done, 32ULL * sizeof(uint32_t));
        cudaMemset(d_row_done, 0, 32ULL * sizeof(uint32_t));
        ready = true;
    }
    void ensure_logits(size_t need) {
        if (cap_logits >= need && d_logits_f32) return;
        if (d_logits_f32) cudaFree(d_logits_f32);
        size_t alloc = need < (32ULL * 65536ULL) ? (32ULL * 65536ULL) : need;
        cudaMalloc(&d_logits_f32, alloc * sizeof(float));
        cap_logits = alloc;
    }
};

static CertHeadScratch g_cert_head[8];

static CertHeadScratch& get_cert_head_scratch() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    g_cert_head[dev].ensure();
    return g_cert_head[dev];
}

template <int BITS>
__global__ void __launch_bounds__(256, 4) k_affine_to_int4_g32_swz(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    uint32_t* __restrict__ w_i4,
    half* __restrict__ s_i4,
    half* __restrict__ d_row_err_l2_8,
    half* __restrict__ d_row_w_l2_8,
    int N,
    int K
) {
    int r = blockIdx.x;
    if (r >= N) return;
    int tid = threadIdx.x;
    int K_blk = K >> 5;
    int K_tile = K_blk >> 2;
    int groups = K >> 6;
    int row_words = (K * BITS) >> 5;
    int chunk_blks = max(1, K_blk >> 4);
    const uint32_t* wr = w + (size_t)r * row_words;
    int tile_n = r >> 3;
    int g = r & 7;

    __shared__ float s_err_sq[16];
    __shared__ float s_w_sq[16];
    if (tid < 16) {
        s_err_sq[tid] = 0.0f;
        s_w_sq[tid] = 0.0f;
    }
    __syncthreads();

    for (int kb = tid; kb < K_blk; kb += 256) {
        int g64 = kb >> 1;
        float s = __bfloat162float(sc[(size_t)r * groups + g64]);
        float b = __bfloat162float(bi[(size_t)r * groups + g64]);
        float vals[32];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int c = (kb << 5) + i;
            uint32_t q = 0u;
            if constexpr (BITS == 8) {
                q = (wr[c >> 2] >> ((c & 3) * 8)) & 0xffu;
            } else {
                int bit = c * 6;
                int wi = bit >> 5;
                int sh = bit & 31;
                uint32_t v = wr[wi] >> sh;
                if (sh > 26) v |= wr[wi + 1] << (32 - sh);
                q = v & 0x3fu;
            }
            float wf = fmaf((float)q, s, b);
            vals[i] = wf;
            amax = fmaxf(amax, fabsf(wf));
        }
        float sc4 = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
        float inv4 = (sc4 > 0.0f) ? (1.0f / sc4) : 0.0f;
        half sc4_h = __float2half(sc4);
        float sc4_f = __half2float(sc4_h);

        int kt = kb >> 2;
        int sb = kb & 3;
        size_t tidx = (size_t)tile_n * K_tile + kt;
        s_i4[tidx * 32 + (g >> 1) * 8 + sb * 2 + (g & 1)] = sc4_h;

        float e2 = 0.0f;
        float w2 = 0.0f;
#pragma unroll
        for (int wj = 0; wj < 4; ++wj) {
            uint32_t word = 0u;
#pragma unroll
            for (int bi_k = 0; bi_k < 4; ++bi_k) {
                int k_even = (wj * 4 + bi_k) * 2;
                int k_odd = k_even + 1;
                int qe_s = (int)rintf(fminf(fmaxf(vals[k_even] * inv4, -7.0f), 7.0f));
                int qo_s = (int)rintf(fminf(fmaxf(vals[k_odd] * inv4, -7.0f), 7.0f));
                float we = (float)qe_s * sc4_f;
                float wo = (float)qo_s * sc4_f;
                float de = vals[k_even] - we;
                float do_v = vals[k_odd] - wo;
                e2 = fmaf(de, de, fmaf(do_v, do_v, e2));
                w2 = fmaf(we, we, fmaf(wo, wo, w2));
                word |= ((uint32_t)((qe_s + 8) & 15) | ((uint32_t)((qo_s + 8) & 15) << 4)) << (bi_k * 8);
            }
            w_i4[(tidx * 32 + g * 4 + wj) * 4 + sb] = word;
        }
        if (d_row_err_l2_8 && d_row_w_l2_8) {
            int c = min(15, kb / chunk_blks);
            atomicAdd(&s_err_sq[c], e2);
            atomicAdd(&s_w_sq[c], w2);
        }
    }
    if (d_row_err_l2_8 && d_row_w_l2_8) {
        __syncthreads();
        if (tid < 16) {
            d_row_err_l2_8[(size_t)r * 16 + tid] = __float2half_ru(sqrtf(fmaxf(s_err_sq[tid], 0.0f)));
            d_row_w_l2_8[(size_t)r * 16 + tid] = __float2half_ru(sqrtf(fmaxf(s_w_sq[tid], 0.0f)));
        }
    }
}

__global__ void __launch_bounds__(256, 1) k_cert_head_zero_init(
    float* __restrict__ d_x_sq,
    float* __restrict__ d_dx_sq,
    int32_t* __restrict__ d_cand_cnt,
    int32_t* __restrict__ d_union_cnt,
    uint32_t* __restrict__ d_row_done,
    int M
) {
    int tid = threadIdx.x;
    for (int i = tid; i < M * 16; i += 256) {
        d_x_sq[i] = 0.0f;
        d_dx_sq[i] = 0.0f;
    }
    if (tid < M) {
        d_cand_cnt[tid] = 0;
        if (d_row_done) d_row_done[tid] = 0u;
    }
    if (tid == 0 && d_union_cnt) {
        d_union_cnt[0] = 0;
    }
}

__global__ void __launch_bounds__(256, 4) k_quant_f16_to_i8_eo_g32_norms(
    const half* __restrict__ x,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_sc,
    int32_t* __restrict__ x_sum8,
    float* __restrict__ d_x_sq,
    float* __restrict__ d_dx_sq,
    int M,
    int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int K_blk = K >> 5;
    if (warp_id >= M * K_blk) return;
    int m = warp_id / K_blk;
    int kb = warp_id - m * K_blk;
    int col = (lane < 16) ? (lane * 2) : ((lane - 16) * 2 + 1);
    float v = __half2float(x[(size_t)m * K + (size_t)kb * 32 + col]);
    float amax = warp_max(fabsf(v));
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int q = (int)rintf(fminf(fmaxf(v * inv, -127.0f), 127.0f));
    x_i8[(size_t)m * K + (size_t)kb * 32 + lane] = (int8_t)q;
    int sum = q;
    float x2 = v * v;
    float dv = v - (float)q * sc;
    float dx2 = dv * dv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
        x2 += __shfl_xor_sync(0xffffffffu, x2, off);
        dx2 += __shfl_xor_sync(0xffffffffu, dx2, off);
    }
    if (lane == 0) {
        x_sc[(size_t)m * K_blk + kb] = sc;
        x_sum8[(size_t)m * K_blk + kb] = sum * 8;
        int chunk_blks = max(1, K_blk >> 4);
        int c = min(15, kb / chunk_blks);
        atomicAdd(d_x_sq + m * 16 + c, x2);
        atomicAdd(d_dx_sq + m * 16 + c, dx2);
    }
}

template <int BITS>
__device__ __forceinline__ float affine_row_dot_exact_f16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const half* __restrict__ x_row,
    int row,
    int K,
    int lane
) {
    int groups = K >> 6;
    int row_words = (K * BITS) >> 5;
    const uint32_t* wr = w + (size_t)row * row_words;
    const __nv_bfloat16* scr = sc + (size_t)row * groups;
    const __nv_bfloat16* bir = bi + (size_t)row * groups;
    int g_in_tile = lane >> 2;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 512) {
        int g_abs = (k0 >> 6) + g_in_tile;
        float s = __bfloat162float(__ldg(scr + g_abs));
        float b = __bfloat162float(__ldg(bir + g_abs));
        float qv[16];
        if constexpr (BITS == 8) {
            uint4 v = ld_s_u4(reinterpret_cast<const uint4*>(wr + (k0 >> 2)) + lane);
            uint32_t uu[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i * 4 + 0] = fmaf((float)(uu[i] & 0xffu), s, b);
                qv[i * 4 + 1] = fmaf((float)((uu[i] >> 8) & 0xffu), s, b);
                qv[i * 4 + 2] = fmaf((float)((uu[i] >> 16) & 0xffu), s, b);
                qv[i * 4 + 3] = fmaf((float)((uu[i] >> 24) & 0xffu), s, b);
            }
        } else {
            const uint32_t* wtile = wr + (k0 >> 6) * 12;
            uint32_t w0 = __ldg(wtile + lane * 3 + 0);
            uint32_t w1 = __ldg(wtile + lane * 3 + 1);
            uint32_t w2 = __ldg(wtile + lane * 3 + 2);
            qv[0] = fmaf((float)(w0 & 63u), s, b);
            qv[1] = fmaf((float)((w0 >> 6) & 63u), s, b);
            qv[2] = fmaf((float)((w0 >> 12) & 63u), s, b);
            qv[3] = fmaf((float)((w0 >> 18) & 63u), s, b);
            qv[4] = fmaf((float)((w0 >> 24) & 63u), s, b);
            qv[5] = fmaf((float)(((w0 >> 30) | (w1 << 2)) & 63u), s, b);
            qv[6] = fmaf((float)((w1 >> 4) & 63u), s, b);
            qv[7] = fmaf((float)((w1 >> 10) & 63u), s, b);
            qv[8] = fmaf((float)((w1 >> 16) & 63u), s, b);
            qv[9] = fmaf((float)((w1 >> 22) & 63u), s, b);
            qv[10] = fmaf((float)(((w1 >> 28) | (w2 << 4)) & 63u), s, b);
            qv[11] = fmaf((float)((w2 >> 2) & 63u), s, b);
            qv[12] = fmaf((float)((w2 >> 8) & 63u), s, b);
            qv[13] = fmaf((float)((w2 >> 14) & 63u), s, b);
            qv[14] = fmaf((float)((w2 >> 20) & 63u), s, b);
            qv[15] = fmaf((float)((w2 >> 26) & 63u), s, b);
        }
        const uint4* xp = reinterpret_cast<const uint4*>(x_row + k0 + lane * 16);
        uint4 xa = __ldg(xp + 0);
        uint4 xb = __ldg(xp + 1);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xa.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xa.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xa.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xa.w));
        float2 f4 = __half22float2(*reinterpret_cast<const half2*>(&xb.x));
        float2 f5 = __half22float2(*reinterpret_cast<const half2*>(&xb.y));
        float2 f6 = __half22float2(*reinterpret_cast<const half2*>(&xb.z));
        float2 f7 = __half22float2(*reinterpret_cast<const half2*>(&xb.w));
        acc = fmaf(f0.x, qv[0], acc); acc = fmaf(f0.y, qv[1], acc);
        acc = fmaf(f1.x, qv[2], acc); acc = fmaf(f1.y, qv[3], acc);
        acc = fmaf(f2.x, qv[4], acc); acc = fmaf(f2.y, qv[5], acc);
        acc = fmaf(f3.x, qv[6], acc); acc = fmaf(f3.y, qv[7], acc);
        acc = fmaf(f4.x, qv[8], acc); acc = fmaf(f4.y, qv[9], acc);
        acc = fmaf(f5.x, qv[10], acc); acc = fmaf(f5.y, qv[11], acc);
        acc = fmaf(f6.x, qv[12], acc); acc = fmaf(f6.y, qv[13], acc);
        acc = fmaf(f7.x, qv[14], acc); acc = fmaf(f7.y, qv[15], acc);
    }
    return warp_sum(acc);
}

template <int BITS>
__global__ void __launch_bounds__(256, 4) k_cert_head_seed_lb_f32(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const half* __restrict__ x,
    float* __restrict__ logits,
    const float* __restrict__ d_x_sq,
    const float* __restrict__ d_dx_sq,
    float* __restrict__ d_x_l2,
    float* __restrict__ d_dx_l2,
    float* __restrict__ d_lb,
    int32_t* __restrict__ d_seed_id,
    float* __restrict__ d_part_v,
    int32_t* __restrict__ d_part_i,
    uint32_t* __restrict__ d_row_done,
    int M,
    int N,
    int K
) {
    int m = blockIdx.x;
    int p = blockIdx.y;
    int P = gridDim.y;
    if (m >= M) return;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)m * N;

    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t ti[4] = {0, 0, 0, 0};
    auto push4 = [&](float v, int32_t idx) {
        if (v > tv[3] || (v == tv[3] && idx < ti[3])) {
            tv[3] = v; ti[3] = idx;
            if (tv[3] > tv[2] || (tv[3] == tv[2] && ti[3] < ti[2])) { float fv = tv[2]; int32_t fi = ti[2]; tv[2] = tv[3]; ti[2] = ti[3]; tv[3] = fv; ti[3] = fi; }
            if (tv[2] > tv[1] || (tv[2] == tv[1] && ti[2] < ti[1])) { float fv = tv[1]; int32_t fi = ti[1]; tv[1] = tv[2]; ti[1] = ti[2]; tv[2] = fv; ti[2] = fi; }
            if (tv[1] > tv[0] || (tv[1] == tv[0] && ti[1] < ti[0])) { float fv = tv[0]; int32_t fi = ti[0]; tv[0] = tv[1]; ti[0] = ti[1]; tv[1] = fv; ti[1] = fi; }
        }
    };
    int n4 = N >> 2;
    int chunk4 = (n4 + P - 1) / P;
    int i_beg = p * chunk4;
    int i_end = min(n4, i_beg + chunk4);
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i = i_beg + tid; i < i_end; i += 256) {
        float4 f = __ldg(row4 + i);
        int32_t base = i << 2;
        push4(f.x, base + 0);
        push4(f.y, base + 1);
        push4(f.z, base + 2);
        push4(f.w, base + 3);
    }
    if (p == P - 1) {
        for (int i = (n4 << 2) + tid; i < N; i += 256) {
            push4(__ldg(row + i), i);
        }
    }

    __shared__ float s_v[1024];
    __shared__ int32_t s_i[1024];
    __shared__ float s_wv[8];
    __shared__ int32_t s_ws[8];
    __shared__ int32_t s_top4[4];
    __shared__ float s_top4_v[4];
    __shared__ float s_ex4[4];
    __shared__ int s_last;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s_v[tid * 4 + j] = tv[j];
        s_i[tid * 4 + j] = ti[j];
    }
    __syncthreads();

    int lane = tid & 31;
    int warp = tid >> 5;
    for (int k = 0; k < 4; ++k) {
        float bv = -1e30f;
        int bs = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int idx = tid + j * 256;
            float v = s_v[idx];
            if (v > bv || (v == bv && s_i[idx] < s_i[bs])) {
                bv = v;
                bs = idx;
            }
        }
#pragma unroll
        for (int st = 16; st > 0; st >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, st);
            int os = __shfl_xor_sync(0xffffffffu, bs, st);
            if (ov > bv || (ov == bv && s_i[os] < s_i[bs])) {
                bv = ov;
                bs = os;
            }
        }
        if (lane == 0) {
            s_wv[warp] = bv;
            s_ws[warp] = bs;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_wv[lane] : -1e30f;
            int s_idx = (lane < 8) ? s_ws[lane] : 0;
#pragma unroll
            for (int st = 4; st > 0; st >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, st);
                int os = __shfl_xor_sync(0xffffffffu, s_idx, st);
                if (ov > v || (ov == v && s_i[os] < s_i[s_idx])) {
                    v = ov;
                    s_idx = os;
                }
            }
            if (lane == 0) {
                s_top4[k] = s_i[s_idx];
                s_top4_v[k] = v;
                s_v[s_idx] = -1e30f;
            }
        }
        __syncthreads();
    }

    if (P > 1) {
        if (tid < 4) {
            d_part_v[(m * P + p) * 4 + tid] = s_top4_v[tid];
            d_part_i[(m * P + p) * 4 + tid] = s_top4[tid];
            __threadfence();
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t done = atom_inc_acq_rel_gpu(&d_row_done[m]) + 1u;
            s_last = (done == (uint32_t)P) ? 1 : 0;
            if (s_last) d_row_done[m] = 0u;
        }
        __syncthreads();
        if (!s_last) return;
        if (warp == 0) {
            float mv = (lane < P * 4) ? ld_cg_f32(d_part_v + m * P * 4 + lane) : -1e30f;
            int32_t mi = (lane < P * 4) ? ld_cg_i32(d_part_i + m * P * 4 + lane) : 0;
            for (int k = 0; k < 4; ++k) {
                float bv = mv;
                int32_t bi = mi;
                int bl = lane;
#pragma unroll
                for (int st = 16; st > 0; st >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, bv, st);
                    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, st);
                    int ol = __shfl_xor_sync(0xffffffffu, bl, st);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov; bi = oi; bl = ol;
                    }
                }
                int win_l = __shfl_sync(0xffffffffu, bl, 0);
                if (lane == 0) s_top4[k] = bi;
                if (lane == win_l) mv = -1e30f;
            }
        }
        __syncthreads();
    }

    if (warp < 4) {
        int32_t v_seed = s_top4[warp];
        float ex = affine_row_dot_exact_f16<BITS>(w, sc, bi, x + (size_t)m * K, v_seed, K, lane);
        if (lane == 0) {
            logits[(size_t)m * N + v_seed] = ex;
            d_seed_id[m * 4 + warp] = v_seed;
            s_ex4[warp] = ex;
        }
    } else if (warp == 4 && lane < 16) {
        d_x_l2[m * 16 + lane] = sqrtf(fmaxf(d_x_sq[m * 16 + lane], 0.0f));
        d_dx_l2[m * 16 + lane] = sqrtf(fmaxf(d_dx_sq[m * 16 + lane], 0.0f));
    }
    __syncthreads();
    if (tid == 0) {
        float best_ex = fmaxf(fmaxf(s_ex4[0], s_ex4[1]), fmaxf(s_ex4[2], s_ex4[3]));
        d_lb[m] = best_ex - 1e-4f;
    }
}

__global__ void __launch_bounds__(256, 4) k_cert_head_filter_union_f32(
    const float* __restrict__ logits,
    const uint4* __restrict__ row_err_l2_16,
    const uint4* __restrict__ row_w_l2_16,
    const float* __restrict__ d_x_l2,
    const float* __restrict__ d_dx_l2,
    const float* __restrict__ d_lb,
    const float* __restrict__ d_lb_peer,
    const int32_t* __restrict__ d_seed_id,
    int32_t* __restrict__ d_union_cnt,
    int32_t* __restrict__ d_union_ids,
    uint32_t* __restrict__ d_union_mask,
    int M,
    int N
) {
    __shared__ float s_xl2[32][16];
    __shared__ float s_dxl2[32][16];
    __shared__ float s_lb[32];
    __shared__ int32_t s_sid[32][4];
    int tid = threadIdx.x;
    for (int idx = tid; idx < M * 16; idx += 256) {
        s_xl2[idx >> 4][idx & 15] = d_x_l2[idx];
        s_dxl2[idx >> 4][idx & 15] = d_dx_l2[idx];
    }
    for (int idx = tid; idx < M * 4; idx += 256) {
        s_sid[idx >> 2][idx & 3] = d_seed_id[idx];
    }
    if (tid < M) {
        s_lb[tid] = (d_lb_peer != nullptr) ? fmaxf(d_lb[tid], d_lb_peer[tid]) : d_lb[tid];
    }
    __syncthreads();

    int lane = tid & 31;
    int stride = gridDim.x * 256;
    int n_lim = (N + 255) & ~255;
    for (int v = blockIdx.x * 256 + tid; v < n_lim; v += stride) {
        uint32_t mask = 0u;
        bool keep = false;
        if (v < N) {
            uint4 eh0 = __ldg(row_err_l2_16 + (size_t)v * 2 + 0);
            uint4 eh1 = __ldg(row_err_l2_16 + (size_t)v * 2 + 1);
            uint4 wh0 = __ldg(row_w_l2_16 + (size_t)v * 2 + 0);
            uint4 wh1 = __ldg(row_w_l2_16 + (size_t)v * 2 + 1);
            float2 e0 = __half22float2(*reinterpret_cast<const half2*>(&eh0.x));
            float2 e1 = __half22float2(*reinterpret_cast<const half2*>(&eh0.y));
            float2 e2 = __half22float2(*reinterpret_cast<const half2*>(&eh0.z));
            float2 e3 = __half22float2(*reinterpret_cast<const half2*>(&eh0.w));
            float2 e4 = __half22float2(*reinterpret_cast<const half2*>(&eh1.x));
            float2 e5 = __half22float2(*reinterpret_cast<const half2*>(&eh1.y));
            float2 e6 = __half22float2(*reinterpret_cast<const half2*>(&eh1.z));
            float2 e7 = __half22float2(*reinterpret_cast<const half2*>(&eh1.w));
            float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&wh0.x));
            float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&wh0.y));
            float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&wh0.z));
            float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&wh0.w));
            float2 w4 = __half22float2(*reinterpret_cast<const half2*>(&wh1.x));
            float2 w5 = __half22float2(*reinterpret_cast<const half2*>(&wh1.y));
            float2 w6 = __half22float2(*reinterpret_cast<const half2*>(&wh1.z));
            float2 w7 = __half22float2(*reinterpret_cast<const half2*>(&wh1.w));

            for (int m = 0; m < M; ++m) {
                if (v == s_sid[m][0] || v == s_sid[m][1] || v == s_sid[m][2] || v == s_sid[m][3]) continue;
                float approx = __ldg(logits + (size_t)m * N + v);
                const float* xl = s_xl2[m];
                const float* dl = s_dxl2[m];
                float s = fmaf(xl[0], e0.x, dl[0] * w0.x);
                s = fmaf(xl[1], e0.y, fmaf(dl[1], w0.y, s));
                s = fmaf(xl[2], e1.x, fmaf(dl[2], w1.x, s));
                s = fmaf(xl[3], e1.y, fmaf(dl[3], w1.y, s));
                s = fmaf(xl[4], e2.x, fmaf(dl[4], w2.x, s));
                s = fmaf(xl[5], e2.y, fmaf(dl[5], w2.y, s));
                s = fmaf(xl[6], e3.x, fmaf(dl[6], w3.x, s));
                s = fmaf(xl[7], e3.y, fmaf(dl[7], w3.y, s));
                s = fmaf(xl[8], e4.x, fmaf(dl[8], w4.x, s));
                s = fmaf(xl[9], e4.y, fmaf(dl[9], w4.y, s));
                s = fmaf(xl[10], e5.x, fmaf(dl[10], w5.x, s));
                s = fmaf(xl[11], e5.y, fmaf(dl[11], w5.y, s));
                s = fmaf(xl[12], e6.x, fmaf(dl[12], w6.x, s));
                s = fmaf(xl[13], e6.y, fmaf(dl[13], w6.y, s));
                s = fmaf(xl[14], e7.x, fmaf(dl[14], w7.x, s));
                s = fmaf(xl[15], e7.y, fmaf(dl[15], w7.y, s));
                float bound = 1.005f * s + 1e-3f;
                if (!(approx + bound < s_lb[m])) {
                    mask |= (1u << m);
                }
            }
            keep = (mask != 0u && v < kRadCertHeadMaxUnion);
        }
        uint32_t bm = __ballot_sync(0xffffffffu, keep);
        if (bm != 0u) {
            int cnt = __popc(bm);
            int rnk = __popc(bm & ((1u << lane) - 1u));
            int base_pos = 0;
            if (lane == 0) base_pos = atomicAdd(d_union_cnt, cnt);
            base_pos = __shfl_sync(0xffffffffu, base_pos, 0);
            if (keep) {
                d_union_mask[v] = mask;
                int pos = base_pos + rnk;
                if (pos < kRadCertHeadMaxUnion) {
                    d_union_ids[pos] = v;
                }
            }
        }
    }
}

template <int BITS>
__global__ void __launch_bounds__(128, 4) k_cert_head_rescore_union_f32(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const half* __restrict__ x,
    float* __restrict__ logits,
    const int32_t* __restrict__ d_union_cnt,
    const int32_t* __restrict__ d_union_ids,
    const uint32_t* __restrict__ d_union_mask,
    int M,
    int N,
    int K
) {
    constexpr int K_TILE = 512;
    int ucnt = d_union_cnt[0];
    if (ucnt <= 0) return;
    if (ucnt > kRadCertHeadMaxUnion) ucnt = kRadCertHeadMaxUnion;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wid = (int)blockIdx.x * 4 + warp;
    int n_warps = (int)gridDim.x * 4;
    int groups = K >> 6;
    int row_words = (K * BITS) >> 5;
    int g_in_tile = lane >> 2;
    uint32_t m_valid = (M >= 32) ? 0xffffffffu : ((1u << M) - 1u);

    __shared__ alignas(16) uint32_t s_w6[(BITS == 6) ? 4 : 1][(BITS == 6) ? 96 : 1];

    for (int idx_w = wid; idx_w < ucnt; idx_w += n_warps) {
        int row = __ldg(d_union_ids + idx_w);
        uint32_t rem = __ldg(d_union_mask + row) & m_valid;
        if (rem == 0u) continue;

        const uint32_t* wr = w + (size_t)row * row_words;
        const __nv_bfloat16* scr = sc + (size_t)row * groups;
        const __nv_bfloat16* bir = bi + (size_t)row * groups;

        while (rem != 0u) {
            int ms[8];
            int nm = 0;
            while (rem != 0u && nm < 8) {
                int m = __ffs(rem) - 1;
                rem &= rem - 1u;
                ms[nm++] = m;
            }

            if (nm == 1) {
                int m0 = ms[0];
                const half* xm = x + (size_t)m0 * K;
                float a0 = 0.0f;
                uint4 v_cur = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (BITS == 8) {
                    if (0 < K) v_cur = ld_s_u4_256(reinterpret_cast<const uint4*>(wr) + lane);
                }
                for (int k0 = 0; k0 < K; k0 += K_TILE) {
                    int g_abs = (k0 >> 6) + g_in_tile;
                    float s = __bfloat162float(__ldg(scr + g_abs));
                    float b = __bfloat162float(__ldg(bir + g_abs));
                    uint4 v_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (BITS == 8) {
                        if (k0 + K_TILE < K) v_nxt = ld_s_u4_256(reinterpret_cast<const uint4*>(wr + ((k0 + K_TILE) >> 2)) + lane);
                    }
                    const uint4* x4 = reinterpret_cast<const uint4*>(xm + k0);
                    uint4 xa = __ldg(x4 + (lane << 1));
                    uint4 xb = __ldg(x4 + (lane << 1) + 1);
                    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xa.x));
                    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xa.y));
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xa.z));
                    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xa.w));
                    float2 f4 = __half22float2(*reinterpret_cast<const half2*>(&xb.x));
                    float2 f5 = __half22float2(*reinterpret_cast<const half2*>(&xb.y));
                    float2 f6 = __half22float2(*reinterpret_cast<const half2*>(&xb.z));
                    float2 f7 = __half22float2(*reinterpret_cast<const half2*>(&xb.w));
                    float qv[16];
                    if constexpr (BITS == 8) {
                        uint32_t uu[4] = {v_cur.x, v_cur.y, v_cur.z, v_cur.w};
                        v_cur = v_nxt;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            qv[i * 4 + 0] = fmaf((float)(uu[i] & 0xFFu), s, b);
                            qv[i * 4 + 1] = fmaf((float)((uu[i] >> 8) & 0xFFu), s, b);
                            qv[i * 4 + 2] = fmaf((float)((uu[i] >> 16) & 0xFFu), s, b);
                            qv[i * 4 + 3] = fmaf((float)((uu[i] >> 24) & 0xFFu), s, b);
                        }
                    } else {
                        const uint32_t* wtile = wr + (k0 >> 6) * 12;
                        if (lane < 24) {
                            reinterpret_cast<uint4*>(s_w6[warp])[lane] = ld_s_u4_256(reinterpret_cast<const uint4*>(wtile) + lane);
                        }
                        __syncwarp();
                        uint32_t w0 = s_w6[warp][lane * 3 + 0];
                        uint32_t w1 = s_w6[warp][lane * 3 + 1];
                        uint32_t w2 = s_w6[warp][lane * 3 + 2];
                        qv[0] = fmaf((float)(w0 & 63u), s, b);
                        qv[1] = fmaf((float)((w0 >> 6) & 63u), s, b);
                        qv[2] = fmaf((float)((w0 >> 12) & 63u), s, b);
                        qv[3] = fmaf((float)((w0 >> 18) & 63u), s, b);
                        qv[4] = fmaf((float)((w0 >> 24) & 63u), s, b);
                        qv[5] = fmaf((float)(((w0 >> 30) | (w1 << 2)) & 63u), s, b);
                        qv[6] = fmaf((float)((w1 >> 4) & 63u), s, b);
                        qv[7] = fmaf((float)((w1 >> 10) & 63u), s, b);
                        qv[8] = fmaf((float)((w1 >> 16) & 63u), s, b);
                        qv[9] = fmaf((float)((w1 >> 22) & 63u), s, b);
                        qv[10] = fmaf((float)(((w1 >> 28) | (w2 << 4)) & 63u), s, b);
                        qv[11] = fmaf((float)((w2 >> 2) & 63u), s, b);
                        qv[12] = fmaf((float)((w2 >> 8) & 63u), s, b);
                        qv[13] = fmaf((float)((w2 >> 14) & 63u), s, b);
                        qv[14] = fmaf((float)((w2 >> 20) & 63u), s, b);
                        qv[15] = fmaf((float)((w2 >> 26) & 63u), s, b);
                    }
                    a0 = fmaf(f0.x, qv[0], a0); a0 = fmaf(f0.y, qv[1], a0);
                    a0 = fmaf(f1.x, qv[2], a0); a0 = fmaf(f1.y, qv[3], a0);
                    a0 = fmaf(f2.x, qv[4], a0); a0 = fmaf(f2.y, qv[5], a0);
                    a0 = fmaf(f3.x, qv[6], a0); a0 = fmaf(f3.y, qv[7], a0);
                    a0 = fmaf(f4.x, qv[8], a0); a0 = fmaf(f4.y, qv[9], a0);
                    a0 = fmaf(f5.x, qv[10], a0); a0 = fmaf(f5.y, qv[11], a0);
                    a0 = fmaf(f6.x, qv[12], a0); a0 = fmaf(f6.y, qv[13], a0);
                    a0 = fmaf(f7.x, qv[14], a0); a0 = fmaf(f7.y, qv[15], a0);
                }
                float v = warp_sum(a0);
                if (lane == 0) logits[(size_t)m0 * N + row] = v;
            } else {
                float acc[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
                uint4 v_cur = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (BITS == 8) {
                    if (0 < K) v_cur = ld_s_u4_256(reinterpret_cast<const uint4*>(wr) + lane);
                }
                for (int k0 = 0; k0 < K; k0 += K_TILE) {
                    int g_abs = (k0 >> 6) + g_in_tile;
                    float s = __bfloat162float(__ldg(scr + g_abs));
                    float b = __bfloat162float(__ldg(bir + g_abs));
                    uint4 v_nxt = make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (BITS == 8) {
                        if (k0 + K_TILE < K) v_nxt = ld_s_u4_256(reinterpret_cast<const uint4*>(wr + ((k0 + K_TILE) >> 2)) + lane);
                    }
                    float qv[16];
                    if constexpr (BITS == 8) {
                        uint32_t uu[4] = {v_cur.x, v_cur.y, v_cur.z, v_cur.w};
                        v_cur = v_nxt;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            qv[i * 4 + 0] = fmaf((float)(uu[i] & 0xFFu), s, b);
                            qv[i * 4 + 1] = fmaf((float)((uu[i] >> 8) & 0xFFu), s, b);
                            qv[i * 4 + 2] = fmaf((float)((uu[i] >> 16) & 0xFFu), s, b);
                            qv[i * 4 + 3] = fmaf((float)((uu[i] >> 24) & 0xFFu), s, b);
                        }
                    } else {
                        const uint32_t* wtile = wr + (k0 >> 6) * 12;
                        if (lane < 24) {
                            reinterpret_cast<uint4*>(s_w6[warp])[lane] = ld_s_u4_256(reinterpret_cast<const uint4*>(wtile) + lane);
                        }
                        __syncwarp();
                        uint32_t w0 = s_w6[warp][lane * 3 + 0];
                        uint32_t w1 = s_w6[warp][lane * 3 + 1];
                        uint32_t w2 = s_w6[warp][lane * 3 + 2];
                        qv[0] = fmaf((float)(w0 & 63u), s, b);
                        qv[1] = fmaf((float)((w0 >> 6) & 63u), s, b);
                        qv[2] = fmaf((float)((w0 >> 12) & 63u), s, b);
                        qv[3] = fmaf((float)((w0 >> 18) & 63u), s, b);
                        qv[4] = fmaf((float)((w0 >> 24) & 63u), s, b);
                        qv[5] = fmaf((float)(((w0 >> 30) | (w1 << 2)) & 63u), s, b);
                        qv[6] = fmaf((float)((w1 >> 4) & 63u), s, b);
                        qv[7] = fmaf((float)((w1 >> 10) & 63u), s, b);
                        qv[8] = fmaf((float)((w1 >> 16) & 63u), s, b);
                        qv[9] = fmaf((float)((w1 >> 22) & 63u), s, b);
                        qv[10] = fmaf((float)(((w1 >> 28) | (w2 << 4)) & 63u), s, b);
                        qv[11] = fmaf((float)((w2 >> 2) & 63u), s, b);
                        qv[12] = fmaf((float)((w2 >> 8) & 63u), s, b);
                        qv[13] = fmaf((float)((w2 >> 14) & 63u), s, b);
                        qv[14] = fmaf((float)((w2 >> 20) & 63u), s, b);
                        qv[15] = fmaf((float)((w2 >> 26) & 63u), s, b);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (i < nm) {
                            const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)ms[i] * K + k0);
                            uint4 xa = __ldg(x4 + (lane << 1));
                            uint4 xb = __ldg(x4 + (lane << 1) + 1);
                            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xa.x));
                            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xa.y));
                            float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&xa.z));
                            float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&xa.w));
                            float2 f4 = __half22float2(*reinterpret_cast<const half2*>(&xb.x));
                            float2 f5 = __half22float2(*reinterpret_cast<const half2*>(&xb.y));
                            float2 f6 = __half22float2(*reinterpret_cast<const half2*>(&xb.z));
                            float2 f7 = __half22float2(*reinterpret_cast<const half2*>(&xb.w));
                            float a = acc[i];
                            a = fmaf(f0.x, qv[0], a); a = fmaf(f0.y, qv[1], a);
                            a = fmaf(f1.x, qv[2], a); a = fmaf(f1.y, qv[3], a);
                            a = fmaf(f2.x, qv[4], a); a = fmaf(f2.y, qv[5], a);
                            a = fmaf(f3.x, qv[6], a); a = fmaf(f3.y, qv[7], a);
                            a = fmaf(f4.x, qv[8], a); a = fmaf(f4.y, qv[9], a);
                            a = fmaf(f5.x, qv[10], a); a = fmaf(f5.y, qv[11], a);
                            a = fmaf(f6.x, qv[12], a); a = fmaf(f6.y, qv[13], a);
                            a = fmaf(f7.x, qv[14], a); a = fmaf(f7.y, qv[15], a);
                            acc[i] = a;
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < nm) {
                        float v = warp_sum(acc[i]);
                        if (lane == 0) logits[(size_t)ms[i] * N + row] = v;
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_cert_head_argmax_f32(
    const float* __restrict__ logits,
    const int32_t* __restrict__ d_seed_id,
    const int32_t* __restrict__ d_union_cnt,
    const int32_t* __restrict__ d_union_ids,
    const uint32_t* __restrict__ d_union_mask,
    float* __restrict__ best_val,
    int32_t* __restrict__ best_id,
    int M,
    int N
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)m * N;
    int ucnt = d_union_cnt[0];
    float bv = -1e30f;
    int32_t bi = 0;

    if (ucnt < kRadCertHeadMaxUnion) {
        if (tid < 4) {
            int32_t sv = __ldg(d_seed_id + m * 4 + tid);
            if (sv >= 0 && sv < N) {
                bv = __ldg(row + sv);
                bi = sv;
            }
        }
        uint32_t bit = 1u << m;
        for (int idx = tid; idx < ucnt; idx += 256) {
            int32_t v = __ldg(d_union_ids + idx);
            if (v >= 0 && v < N && (__ldg(d_union_mask + v) & bit) != 0u) {
                float val = __ldg(row + v);
                if (val > bv || (val == bv && v < bi)) {
                    bv = val;
                    bi = v;
                }
            }
        }
    } else {
        int n4 = N >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i = tid; i < n4; i += 256) {
            float4 f = __ldg(row4 + i);
            int32_t base = i << 2;
            if (f.x > bv || (f.x == bv && base + 0 < bi)) { bv = f.x; bi = base + 0; }
            if (f.y > bv || (f.y == bv && base + 1 < bi)) { bv = f.y; bi = base + 1; }
            if (f.z > bv || (f.z == bv && base + 2 < bi)) { bv = f.z; bi = base + 2; }
            if (f.w > bv || (f.w == bv && base + 3 < bi)) { bv = f.w; bi = base + 3; }
        }
        for (int i = (n4 << 2) + tid; i < N; i += 256) {
            float v = __ldg(row + i);
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
    }

    int lane = tid & 31;
    int warp = tid >> 5;
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, st);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, st);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[warp] = bv;
        s_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float gv = (lane < 8) ? s_v[lane] : -1e30f;
        int32_t gi = (lane < 8) ? s_i[lane] : 0;
#pragma unroll
        for (int st = 4; st > 0; st >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, gv, st);
            int32_t oi = __shfl_xor_sync(0xffffffffu, gi, st);
            if (ov > gv || (ov == gv && oi < gi)) {
                gv = ov;
                gi = oi;
            }
        }
        if (lane == 0) {
            best_val[m] = gv;
            best_id[m] = gi;
        }
    }
}

__global__ void __launch_bounds__(256) k_rms_norm_bf16w_i8_f16(
    const half* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    half* __restrict__ y,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_sc,
    int32_t* __restrict__ x_sum8,
    int K,
    float eps
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    int k4 = K >> 2;
    const uint2* x2 = reinterpret_cast<const uint2*>(x + (size_t)mr * K);
    const uint2* w2 = reinterpret_cast<const uint2*>(w);
    uint2* y2 = reinterpret_cast<uint2*>(y + (size_t)mr * K);
    float ss = 0.0f;
    for (int i4 = t; i4 < k4; i4 += 256) {
        uint2 xq = x2[i4];
        float2 a = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 b = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, ss))));
    }
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0) sm[0] = rsqrtf(v / (float)K + eps);
    }
    __syncthreads();
    float inv = sm[0];
    int lane8 = t & 7;
    int K_blk = K >> 5;
    int n_iter = (k4 + 255) >> 8;
    for (int it = 0; it < n_iter; ++it) {
        int i4 = t + it * 256;
        if (i4 < k4) {
            uint2 xq = x2[i4];
            uint2 wq = __ldg(w2 + i4);
            float2 a = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 b = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            float2 wa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
            float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
            half2 h01 = __float22half2_rn(make_float2(a.x * inv * wa.x, a.y * inv * wa.y));
            half2 h23 = __float22half2_rn(make_float2(b.x * inv * wb.x, b.y * inv * wb.y));
            uint2 oq;
            oq.x = *reinterpret_cast<const uint32_t*>(&h01);
            oq.y = *reinterpret_cast<const uint32_t*>(&h23);
            y2[i4] = oq;
            float f0 = __half2float(__low2half(h01));
            float f1 = __half2float(__high2half(h01));
            float f2 = __half2float(__low2half(h23));
            float f3 = __half2float(__high2half(h23));
            float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            float inv_q = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int q0 = (int)rintf(fminf(fmaxf(f0 * inv_q, -127.0f), 127.0f));
            int q1 = (int)rintf(fminf(fmaxf(f1 * inv_q, -127.0f), 127.0f));
            int q2 = (int)rintf(fminf(fmaxf(f2 * inv_q, -127.0f), 127.0f));
            int q3 = (int)rintf(fminf(fmaxf(f3 * inv_q, -127.0f), 127.0f));
            int kb = i4 >> 3;
            int8_t* dst = x_i8 + (size_t)mr * K + (size_t)kb * 32;
            uint16_t eo_e = (uint16_t)(((uint32_t)(uint8_t)(int8_t)q0) | (((uint32_t)(uint8_t)(int8_t)q2) << 8));
            uint16_t eo_o = (uint16_t)(((uint32_t)(uint8_t)(int8_t)q1) | (((uint32_t)(uint8_t)(int8_t)q3) << 8));
            reinterpret_cast<uint16_t*>(dst)[lane8] = eo_e;
            reinterpret_cast<uint16_t*>(dst + 16)[lane8] = eo_o;
            int qsum = q0 + q1 + q2 + q3;
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 4);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
            qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
            if (lane8 == 0) {
                x_sc[(size_t)mr * K_blk + kb] = sc;
                x_sum8[(size_t)mr * K_blk + kb] = qsum * 8;
            }
        }
    }
}

static inline void launch_quant_i8_eo_f16(
    const half* x,
    int8_t* x_i8,
    float* x_sc,
    int32_t* x_sum8,
    int M,
    int K,
    cudaStream_t stream
) {
    int tot_warps = M * (K >> 5);
    if (tot_warps <= 256) {
        k_quant_f16_to_i8_eo_g32<<<tot_warps, 32, 0, stream>>>(x, x_i8, x_sc, x_sum8, M, K);
    } else {
        k_quant_f16_to_i8_eo_g32<<<(tot_warps + 7) / 8, 256, 0, stream>>>(x, x_i8, x_sc, x_sum8, M, K);
    }
}

static inline void dispatch_int4_g32_tc_dense(
    const int8_t* x_i8,
    const float* x_sc,
    const int32_t* x_sum8,
    const uint32_t* w_i4,
    const uint8_t* s_i4,
    const float* r_i4,
    const half* gate_in,
    half* y_f16,
    int M,
    int K,
    int N,
    int add_to_y,
    float swiglu_lim,
    bool apply_rope,
    const float2* d_rope_cs,
    cudaStream_t stream
) {
    int K_blk = K >> 5;
    if (apply_rope && d_rope_cs != nullptr) {
        if (M <= 8) {
            if ((N & 63) == 0) {
                k_int4_g32_tc_m16n8k32_f16<1, 1, false, 4, 2, false, true, true><<<N / 64, 128, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, d_rope_cs
                );
            } else {
                k_int4_g32_tc_m16n8k32_f16<1, 1, false, 2, 1, false, true, true><<<(N + 15) / 16, 64, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, d_rope_cs
                );
            }
        } else if (M <= 16) {
            if ((N & 31) == 0) {
                k_int4_g32_tc_m16n8k32_f16<1, 1, false, 4, 1, false, false, true><<<N / 32, 128, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, d_rope_cs
                );
            } else {
                k_int4_g32_tc_m16n8k32_f16<1, 1, false, 2, 1, false, false, true><<<(N + 15) / 16, 64, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, d_rope_cs
                );
            }
        } else if ((N & 63) == 0) {
            k_int4_g32_tc_m16n8k32_f16<2, 1, false, 4, 2, false, false, true><<<N / 64, 128, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, d_rope_cs
            );
        } else {
            k_int4_g32_tc_m16n8k32_f16<2, 1, false, 2, 1, false, false, true><<<(N + 15) / 16, 64, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, d_rope_cs
            );
        }
        return;
    }
    if (N <= 2304 && K_blk >= 16) {
        if (M <= 8) {
            k_int4_g32_tc_m16n8k32_f16<1, 4, false, 4, 1, false, true, false><<<(N + 7) / 8, 128, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
            );
        } else if (M <= 16) {
            k_int4_g32_tc_m16n8k32_f16<1, 4, false, 4, 1, false, false, false><<<(N + 7) / 8, 128, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
            );
        } else if ((N & 15) == 0) {
            k_int4_g32_tc_m16n8k32_f16<2, 4, false, 4, 2, false, false, false><<<(N + 15) / 16, 128, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
            );
        } else {
            k_int4_g32_tc_m16n8k32_f16<2, 4, false, 4, 1, false, false, false><<<(N + 7) / 8, 128, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
            );
        }
    } else if (N <= 5120 && K_blk <= 64 && K_blk >= 16) {
        if (M >= 2 && M <= 8 && (N & 31) == 0) {
            k_int4_g32_tc_m16n8k32_f16<1, 1, false, 4, 1, false, true, false><<<N / 32, 128, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
            );
        } else if (M <= 8) {
            k_int4_g32_tc_m16n8k32_f16<1, 2, false, 4, 1, false, true, false><<<(N + 15) / 16, 128, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
            );
        } else if (M <= 16 && (N & 15) == 0) {
            k_int4_g32_tc_m16n8k32_f16<1, 1, false, 2, 1, false, false, false><<<N / 16, 64, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
            );
        } else if (M <= 16) {
            k_int4_g32_tc_m16n8k32_f16<1, 2, false, 4, 1, false, false, false><<<(N + 15) / 16, 128, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
            );
        } else if ((N & 15) == 0) {
            k_int4_g32_tc_m16n8k32_f16<2, 1, false, 2, 1, false, false, false><<<N / 16, 64, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
            );
        } else {
            k_int4_g32_tc_m16n8k32_f16<2, 2, false, 4, 1, false, false, false><<<(N + 15) / 16, 128, 0, stream>>>(
                x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
            );
        }
    } else {
        if (M <= 8) {
            if ((N & 63) == 0) {
                k_int4_g32_tc_m16n8k32_f16<1, 1, false, 4, 2, false, true, false><<<N / 64, 128, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
                );
            } else if ((N & 31) == 0) {
                k_int4_g32_tc_m16n8k32_f16<1, 1, false, 4, 1, false, true, false><<<N / 32, 128, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
                );
            } else {
                k_int4_g32_tc_m16n8k32_f16<1, 1, false, 2, 1, false, true, false><<<(N + 15) / 16, 64, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
                );
            }
        } else if (M <= 16) {
            if (N <= 5120 && (N & 15) == 0) {
                k_int4_g32_tc_m16n8k32_f16<1, 1, false, 2, 1, false, false, false><<<N / 16, 64, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
                );
            } else if ((N & 63) == 0) {
                k_int4_g32_tc_m16n8k32_f16<1, 1, false, 4, 2, false, false, false><<<N / 64, 128, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
                );
            } else if ((N & 31) == 0) {
                k_int4_g32_tc_m16n8k32_f16<1, 1, false, 4, 1, false, false, false><<<N / 32, 128, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
                );
            } else {
                k_int4_g32_tc_m16n8k32_f16<1, 1, false, 2, 1, false, false, false><<<(N + 15) / 16, 64, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
                );
            }
        } else {
            if ((N & 63) == 0) {
                k_int4_g32_tc_m16n8k32_f16<2, 1, false, 4, 2, false, false, false><<<N / 64, 128, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
                );
            } else if ((N & 31) == 0) {
                k_int4_g32_tc_m16n8k32_f16<2, 1, false, 4, 1, false, false, false><<<N / 32, 128, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
                );
            } else {
                k_int4_g32_tc_m16n8k32_f16<2, 1, false, 2, 1, false, false, false><<<(N + 15) / 16, 64, 0, stream>>>(
                    x_i8, x_sc, x_sum8, w_i4, s_i4, r_i4, gate_in, y_f16, M, N, K, add_to_y, swiglu_lim, nullptr
                );
            }
        }
    }
}

}

extern "C" void rad_cuda_moe_topk_from_scores(
    const float* raw_scores,
    const float* sel_scores,
    int* topk_ids,
    float* topk_weights,
    int M,
    int n_experts,
    int top_k,
    float scaling_factor,
    float expert_top_p,
    int keep_first_full,
    cudaStream_t stream
);

extern "C" {

void rad_cuda_janght_mxfp8_gemm_f16(
    const void* x_f16,
    const void* w_fp8,
    const void* w_sc_raw,
    const void* w_sc_swz,
    const void* w_i4,
    const void* s_i4,
    const void* r_i4,
    const void* gate_in,
    void* y_f16,
    int M,
    int K,
    int N,
    int add_to_y,
    float swiglu_lim,
    cudaStream_t stream
);

void rad_cuda_build_router_i8_swz_f16(
    const void* w_f16,
    void* w_i8,
    void* s_i8,
    int E,
    int K,
    cudaStream_t stream
) {
    k_build_router_i8_swz_f16<<<E, 256, 0, stream>>>(
        (const half*)w_f16, (int8_t*)w_i8, (float*)s_i8, E, K
    );
}

void rad_cuda_moe_route_i8_tc_topp_prequant(
    const void* x_f16,
    const void* gate_w_i8,
    const void* gate_s_i8,
    const void* gate_bias,
    void* raw_scores,
    void* sel_scores,
    void* topk_ids,
    void* topk_weights,
    int M,
    int E,
    int K,
    int top_k,
    float scaling_factor,
    float expert_top_p,
    int keep_first_full,
    int prequant_row_i8,
    cudaStream_t stream
) {
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    if (!prequant_row_i8) {
        k_quant_f16_row_i8<<<M, 256, 0, stream>>>((const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, M, K);
    }
    int grid = (E + 7) / 8;
    if (M <= 32 && E <= 384 && top_k <= 8 && expert_top_p >= 0.999f && keep_first_full == 0 && sb.d_router_done != nullptr) {
        if (E <= 128) {
            if (M <= 8) {
                k_moe_router_tc_i8_fused_topk<1, true, 4><<<grid, 256, 0, stream>>>(
                    sb.d_x_i8, sb.d_x_i8_sc, (const int8_t*)gate_w_i8, (const float*)gate_s_i8,
                    (const float*)gate_bias, (float*)raw_scores, (float*)sel_scores,
                    (int*)topk_ids, (float*)topk_weights, sb.d_router_done, M, E, K, top_k, scaling_factor
                );
            } else if (M <= 16) {
                k_moe_router_tc_i8_fused_topk<1, false, 4><<<grid, 256, 0, stream>>>(
                    sb.d_x_i8, sb.d_x_i8_sc, (const int8_t*)gate_w_i8, (const float*)gate_s_i8,
                    (const float*)gate_bias, (float*)raw_scores, (float*)sel_scores,
                    (int*)topk_ids, (float*)topk_weights, sb.d_router_done, M, E, K, top_k, scaling_factor
                );
            } else {
                k_moe_router_tc_i8_fused_topk<2, false, 4><<<grid, 256, 0, stream>>>(
                    sb.d_x_i8, sb.d_x_i8_sc, (const int8_t*)gate_w_i8, (const float*)gate_s_i8,
                    (const float*)gate_bias, (float*)raw_scores, (float*)sel_scores,
                    (int*)topk_ids, (float*)topk_weights, sb.d_router_done, M, E, K, top_k, scaling_factor
                );
            }
        } else {
            if (M <= 8) {
                k_moe_router_tc_i8_fused_topk<1, true, 12><<<grid, 256, 0, stream>>>(
                    sb.d_x_i8, sb.d_x_i8_sc, (const int8_t*)gate_w_i8, (const float*)gate_s_i8,
                    (const float*)gate_bias, (float*)raw_scores, (float*)sel_scores,
                    (int*)topk_ids, (float*)topk_weights, sb.d_router_done, M, E, K, top_k, scaling_factor
                );
            } else if (M <= 16) {
                k_moe_router_tc_i8_fused_topk<1, false, 12><<<grid, 256, 0, stream>>>(
                    sb.d_x_i8, sb.d_x_i8_sc, (const int8_t*)gate_w_i8, (const float*)gate_s_i8,
                    (const float*)gate_bias, (float*)raw_scores, (float*)sel_scores,
                    (int*)topk_ids, (float*)topk_weights, sb.d_router_done, M, E, K, top_k, scaling_factor
                );
            } else {
                k_moe_router_tc_i8_fused_topk<2, false, 12><<<grid, 256, 0, stream>>>(
                    sb.d_x_i8, sb.d_x_i8_sc, (const int8_t*)gate_w_i8, (const float*)gate_s_i8,
                    (const float*)gate_bias, (float*)raw_scores, (float*)sel_scores,
                    (int*)topk_ids, (float*)topk_weights, sb.d_router_done, M, E, K, top_k, scaling_factor
                );
            }
        }
        return;
    }
    if (M <= 8) {
        k_moe_router_tc_i8_scores<1, true><<<grid, 512, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, (const int8_t*)gate_w_i8, (const float*)gate_s_i8,
            (const float*)gate_bias, (float*)raw_scores, (float*)sel_scores, M, E, K
        );
    } else if (M <= 16) {
        k_moe_router_tc_i8_scores<1, false><<<grid, 512, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, (const int8_t*)gate_w_i8, (const float*)gate_s_i8,
            (const float*)gate_bias, (float*)raw_scores, (float*)sel_scores, M, E, K
        );
    } else {
        k_moe_router_tc_i8_scores<2, false><<<grid, 512, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, (const int8_t*)gate_w_i8, (const float*)gate_s_i8,
            (const float*)gate_bias, (float*)raw_scores, (float*)sel_scores, M, E, K
        );
    }
    rad_cuda_moe_topk_from_scores(
        (const float*)raw_scores, (const float*)sel_scores,
        (int*)topk_ids, (float*)topk_weights,
        M, E, top_k, scaling_factor, expert_top_p, keep_first_full, stream
    );
}

void rad_cuda_moe_route_i8_tc_topp(
    const void* x_f16,
    const void* gate_w_i8,
    const void* gate_s_i8,
    const void* gate_bias,
    void* raw_scores,
    void* sel_scores,
    void* topk_ids,
    void* topk_weights,
    int M,
    int E,
    int K,
    int top_k,
    float scaling_factor,
    float expert_top_p,
    int keep_first_full,
    cudaStream_t stream
) {
    rad_cuda_moe_route_i8_tc_topp_prequant(
        x_f16, gate_w_i8, gate_s_i8, gate_bias, raw_scores, sel_scores, topk_ids, topk_weights,
        M, E, K, top_k, scaling_factor, expert_top_p, keep_first_full, 0, stream
    );
}

void rad_cuda_janght_mxfp8_dual_swiglu_f16(
    const void* x_f16,
    const void* wg_fp8,
    const void* sg_raw,
    const void* sg_swz,
    const void* wg_i4,
    const void* sg_i4,
    const void* rg_i4,
    const void* wu_fp8,
    const void* su_raw,
    const void* su_swz,
    const void* wu_i4,
    const void* su_i4,
    const void* ru_i4,
    void* y_out_f16,
    int M,
    int K,
    int N,
    float swiglu_lim,
    cudaStream_t stream
) {
    if (M <= 32 && wg_i4 && sg_i4 && rg_i4 && wu_i4 && su_i4 && ru_i4 && (K & 127) == 0 && (N & 7) == 0) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        launch_quant_i8_eo_f16((const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, M, K, stream);
        int grid8 = (N + 7) / 8;
        int grid16 = (N + 15) / 16;
        bool nt2_ok = ((N & 15) == 0) && (N >= 1152);
        if (M <= 8) {
            k_int4_g32_tc_fused_gu_swiglu_f16<1, true, 1><<<grid8, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)wg_i4, (const uint8_t*)sg_i4, (const float*)rg_i4,
                (const uint32_t*)wu_i4, (const uint8_t*)su_i4, (const float*)ru_i4,
                (half*)y_out_f16, M, N, K, swiglu_lim
            );
        } else if (M <= 16) {
            k_int4_g32_tc_fused_gu_swiglu_f16<1, false, 1><<<grid8, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)wg_i4, (const uint8_t*)sg_i4, (const float*)rg_i4,
                (const uint32_t*)wu_i4, (const uint8_t*)su_i4, (const float*)ru_i4,
                (half*)y_out_f16, M, N, K, swiglu_lim
            );
        } else if (nt2_ok) {
            k_int4_g32_tc_fused_gu_swiglu_f16<2, false, 2><<<grid16, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)wg_i4, (const uint8_t*)sg_i4, (const float*)rg_i4,
                (const uint32_t*)wu_i4, (const uint8_t*)su_i4, (const float*)ru_i4,
                (half*)y_out_f16, M, N, K, swiglu_lim
            );
        } else {
            k_int4_g32_tc_fused_gu_swiglu_f16<2, false, 1><<<grid8, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)wg_i4, (const uint8_t*)sg_i4, (const float*)rg_i4,
                (const uint32_t*)wu_i4, (const uint8_t*)su_i4, (const float*)ru_i4,
                (half*)y_out_f16, M, N, K, swiglu_lim
            );
        }
        return;
    }
    if (M <= 32 && sg_raw && su_raw && (K & 31) == 0 && (N & 7) == 0 && K <= 16384) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int K_blk = K >> 5;
        int tot_blks = M * K_blk;
        k_quant_f16_to_mxfp8_row<<<(tot_blks + 63) / 64, 256, 0, stream>>>(
            (const half*)x_f16, sb.d_x_fp8, sb.d_x_i8_sc, M, K
        );
        int grid = (N + 7) / 8;
        if (M <= 16) {
            k_mxfp8_tc_fused_gu_swiglu_f16<1><<<grid, 128, 0, stream>>>(
                sb.d_x_fp8, sb.d_x_i8_sc,
                (const uint8_t*)wg_fp8, (const uint8_t*)sg_raw,
                (const uint8_t*)wu_fp8, (const uint8_t*)su_raw,
                (half*)y_out_f16, M, N, K, swiglu_lim
            );
        } else {
            k_mxfp8_tc_fused_gu_swiglu_f16<2><<<grid, 128, 0, stream>>>(
                sb.d_x_fp8, sb.d_x_i8_sc,
                (const uint8_t*)wg_fp8, (const uint8_t*)sg_raw,
                (const uint8_t*)wu_fp8, (const uint8_t*)su_raw,
                (half*)y_out_f16, M, N, K, swiglu_lim
            );
        }
        return;
    }
    if (M > 32 && sg_swz && su_swz && (K & 31) == 0 && (N & 31) == 0) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int max_c = (int)((sb.x_cap / (size_t)K) & ~127ULL);
        int max_s = (int)((sb.swiglu_cap / (size_t)N) & ~127ULL);
        if (max_s < max_c) max_c = max_s;
        if (max_c > 8192) max_c = 8192;
        if (max_c < 128) max_c = 128;
        int chunk = (M > max_c) ? max_c : M;
        int K_blk = K >> 5;
        int K_blk_pad = ((K_blk + 3) / 4) * 4;
        bool ok_all = ((size_t)chunk * K <= sb.x_cap) && ((size_t)chunk * N <= sb.swiglu_cap);
        for (int m0 = 0; m0 < M && ok_all; m0 += chunk) {
            int sub = (M - m0 < chunk) ? (M - m0) : chunk;
            int M_pad = ((sub + 127) / 128) * 128;
            int tot_blks = M_pad * K_blk_pad;
            const half* xm = (const half*)x_f16 + (size_t)m0 * K;
            half* ym = (half*)y_out_f16 + (size_t)m0 * N;
            k_quant_f16_to_mxfp8_128x4<<<(tot_blks + 63) / 64, 256, 0, stream>>>(
                xm, sb.d_x_fp8, sb.d_x_sc, sub, K, M_pad, K_blk, K_blk_pad
            );
            if (!cublaslt_mxfp8_gemm_f16_prequant_ldc((const uint8_t*)wg_fp8, (const uint8_t*)sg_swz, ym, sub, K, N, N, 0, stream) ||
                !cublaslt_mxfp8_gemm_f16_prequant_ldc((const uint8_t*)wu_fp8, (const uint8_t*)su_swz, sb.d_swiglu_tmp, sub, K, N, N, 0, stream)) {
                ok_all = false;
                break;
            }
            int tot = sub * N;
            k_apply_swiglu_out_f16<<<(tot + 255) / 256, 256, 0, stream>>>(ym, sb.d_swiglu_tmp, ym, tot, swiglu_lim);
        }
        if (ok_all) return;
    }
    rad_cuda_janght_mxfp8_gemm_f16(x_f16, wg_fp8, sg_raw, sg_swz, wg_i4, sg_i4, rg_i4, nullptr, y_out_f16, M, K, N, 0, 0.0f, stream);
    rad_cuda_janght_mxfp8_gemm_f16(x_f16, wu_fp8, su_raw, su_swz, wu_i4, su_i4, ru_i4, y_out_f16, y_out_f16, M, K, N, 0, swiglu_lim, stream);
}

void rad_cuda_janght_mxfp8_dual_proj_f16(
    const void* x_f16,
    const void* w1_fp8,
    const void* s1_raw,
    const void* s1_swz,
    const void* w1_i4,
    const void* s1_i4,
    const void* r1_i4,
    void* y1_f16,
    int N1,
    const void* w2_fp8,
    const void* s2_raw,
    const void* s2_swz,
    const void* w2_i4,
    const void* s2_i4,
    const void* r2_i4,
    void* y2_f16,
    int N2,
    int M,
    int K,
    cudaStream_t stream
) {
    if (M <= 32 && w1_i4 && s1_i4 && r1_i4 && w2_i4 && s2_i4 && r2_i4 && (K & 127) == 0 && (N1 & 7) == 0 && (N2 & 7) == 0) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        launch_quant_i8_eo_f16((const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, M, K, stream);
        int grid8 = (N1 + N2) >> 3;
        int grid16 = (N1 + N2 + 15) >> 4;
        bool nt2_ok = ((N1 & 15) == 0) && ((N2 & 15) == 0);
        if (M <= 8) {
            k_int4_g32_tc_dual_f16<1, true, 1><<<grid8, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w1_i4, (const uint8_t*)s1_i4, (const float*)r1_i4, (half*)y1_f16, N1,
                (const uint32_t*)w2_i4, (const uint8_t*)s2_i4, (const float*)r2_i4, (half*)y2_f16, N2,
                M, K
            );
        } else if (M <= 16) {
            k_int4_g32_tc_dual_f16<1, false, 1><<<grid8, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w1_i4, (const uint8_t*)s1_i4, (const float*)r1_i4, (half*)y1_f16, N1,
                (const uint32_t*)w2_i4, (const uint8_t*)s2_i4, (const float*)r2_i4, (half*)y2_f16, N2,
                M, K
            );
        } else if (nt2_ok) {
            k_int4_g32_tc_dual_f16<2, false, 2><<<grid16, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w1_i4, (const uint8_t*)s1_i4, (const float*)r1_i4, (half*)y1_f16, N1,
                (const uint32_t*)w2_i4, (const uint8_t*)s2_i4, (const float*)r2_i4, (half*)y2_f16, N2,
                M, K
            );
        } else {
            k_int4_g32_tc_dual_f16<2, false, 1><<<grid8, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w1_i4, (const uint8_t*)s1_i4, (const float*)r1_i4, (half*)y1_f16, N1,
                (const uint32_t*)w2_i4, (const uint8_t*)s2_i4, (const float*)r2_i4, (half*)y2_f16, N2,
                M, K
            );
        }
        return;
    }
    if (M <= 32 && s1_raw && s2_raw && (K & 31) == 0 && (N1 & 7) == 0 && (N2 & 7) == 0 && K <= 16384) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int K_blk = K >> 5;
        int tot_blks = M * K_blk;
        k_quant_f16_to_mxfp8_row<<<(tot_blks + 63) / 64, 256, 0, stream>>>(
            (const half*)x_f16, sb.d_x_fp8, sb.d_x_i8_sc, M, K
        );
        int grid = (N1 + N2) >> 3;
        if (M <= 16) {
            k_mxfp8_tc_dual_f16<1><<<grid, 128, 0, stream>>>(
                sb.d_x_fp8, sb.d_x_i8_sc,
                (const uint8_t*)w1_fp8, (const uint8_t*)s1_raw, (half*)y1_f16, N1,
                (const uint8_t*)w2_fp8, (const uint8_t*)s2_raw, (half*)y2_f16, N2,
                M, K
            );
        } else {
            k_mxfp8_tc_dual_f16<2><<<grid, 128, 0, stream>>>(
                sb.d_x_fp8, sb.d_x_i8_sc,
                (const uint8_t*)w1_fp8, (const uint8_t*)s1_raw, (half*)y1_f16, N1,
                (const uint8_t*)w2_fp8, (const uint8_t*)s2_raw, (half*)y2_f16, N2,
                M, K
            );
        }
        return;
    }
    if (M > 32 && s1_swz && s2_swz && (K & 31) == 0 && (N1 & 31) == 0 && (N2 & 31) == 0) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int max_c = (int)((sb.x_cap / (size_t)K) & ~127ULL);
        if (max_c > 8192) max_c = 8192;
        if (max_c < 128) max_c = 128;
        int chunk = (M > max_c) ? max_c : M;
        int K_blk = K >> 5;
        int K_blk_pad = ((K_blk + 3) / 4) * 4;
        bool ok_all = ((size_t)chunk * K <= sb.x_cap);
        for (int m0 = 0; m0 < M && ok_all; m0 += chunk) {
            int sub = (M - m0 < chunk) ? (M - m0) : chunk;
            int M_pad = ((sub + 127) / 128) * 128;
            int tot_blks = M_pad * K_blk_pad;
            const half* xm = (const half*)x_f16 + (size_t)m0 * K;
            half* y1m = (half*)y1_f16 + (size_t)m0 * N1;
            half* y2m = (half*)y2_f16 + (size_t)m0 * N2;
            k_quant_f16_to_mxfp8_128x4<<<(tot_blks + 63) / 64, 256, 0, stream>>>(
                xm, sb.d_x_fp8, sb.d_x_sc, sub, K, M_pad, K_blk, K_blk_pad
            );
            if (!cublaslt_mxfp8_gemm_f16_prequant_ldc((const uint8_t*)w1_fp8, (const uint8_t*)s1_swz, y1m, sub, K, N1, N1, 0, stream) ||
                !cublaslt_mxfp8_gemm_f16_prequant_ldc((const uint8_t*)w2_fp8, (const uint8_t*)s2_swz, y2m, sub, K, N2, N2, 0, stream)) {
                ok_all = false;
                break;
            }
        }
        if (ok_all) return;
    }
    rad_cuda_janght_mxfp8_gemm_f16(x_f16, w1_fp8, s1_raw, s1_swz, w1_i4, s1_i4, r1_i4, nullptr, y1_f16, M, K, N1, 0, 0.0f, stream);
    rad_cuda_janght_mxfp8_gemm_f16(x_f16, w2_fp8, s2_raw, s2_swz, w2_i4, s2_i4, r2_i4, nullptr, y2_f16, M, K, N2, 0, 0.0f, stream);
}

void rad_cuda_janght_warmup(cudaStream_t aux_stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    CublasLtCtx& c = g_lt[dev];
    {
        std::lock_guard<std::mutex> lk(c.mu);
        c.aux_stream = aux_stream;
        if (!c.handle) {
            cublasLtCreate(&c.handle);
            init_lt_slot(c.slots[0], nullptr);
            init_lt_slot(c.slots[1], aux_stream);
        } else {
            c.slots[1].stream = aux_stream;
        }
    }
    (void)get_moe_ws(8192 * 6);
    (void)get_cert_head_scratch();
}

void rad_cuda_janght_affine_embed_to_mhc_bf16(
    const void* weight,
    const void* scales,
    const void* biases,
    const int32_t* tok_ids,
    void* streams_bf16,
    int M,
    int D,
    int bits,
    cudaStream_t stream
) {
    dim3 grid((D + 255) / 256, M);
    if (bits == 8) {
        k_affine_embed_to_mhc_bf16<8><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            tok_ids, (__nv_bfloat16*)streams_bf16, M, D
        );
    } else {
        k_affine_embed_to_mhc_bf16<6><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            tok_ids, (__nv_bfloat16*)streams_bf16, M, D
        );
    }
}

void rad_cuda_janght_affine_dequant_bf16(
    const void* weight,
    const void* scales,
    const void* biases,
    void* out_bf16,
    int N,
    int K,
    int bits,
    cudaStream_t stream
) {
    size_t tot = (size_t)N * K;
    int grid = (int)((tot + 255) / 256);
    if (bits == 8) {
        k_affine_dequant_bf16<8><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (__nv_bfloat16*)out_bf16, N, K
        );
    } else {
        k_affine_dequant_bf16<6><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (__nv_bfloat16*)out_bf16, N, K
        );
    }
}

void rad_cuda_janght_affine_lm_head_f16(
    const void* weight,
    const void* scales,
    const void* biases,
    const void* x_f16,
    void* logits_f16,
    int M,
    int N,
    int K,
    int bits,
    cudaStream_t stream
) {
    int grid = (N + 7) / 8;
    for (int m0 = 0; m0 < M; m0 += 32) {
        int sub = (M - m0 < 32) ? (M - m0) : 32;
        const half* xm = (const half*)x_f16 + (size_t)m0 * K;
        half* ym = (half*)logits_f16 + (size_t)m0 * N;
        if (bits == 8) {
            if (sub <= 1) k_affine_lm_head_f16<8, 1><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 4) k_affine_lm_head_f16<8, 4><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 8) k_affine_lm_head_f16<8, 8><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 16) k_affine_lm_head_f16<8, 16><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 24) k_affine_lm_head_f16<8, 24><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else k_affine_lm_head_f16<8, 32><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
        } else {
            if (sub <= 1) k_affine_lm_head_f16<6, 1><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 4) k_affine_lm_head_f16<6, 4><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 8) k_affine_lm_head_f16<6, 8><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 16) k_affine_lm_head_f16<6, 16><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 24) k_affine_lm_head_f16<6, 24><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else k_affine_lm_head_f16<6, 32><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
        }
    }
}

void rad_cuda_janght_affine_to_int2_g64(
    const void* weight,
    const void* scales,
    const void* biases,
    void* w_q2,
    void* s_q2,
    int N,
    int K,
    int bits,
    cudaStream_t stream
) {
    size_t tot = (size_t)N * (K >> 6);
    int grid = (int)((tot + 255) / 256);
    if (bits == 8) {
        k_affine_to_int2_g64<8><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (uint8_t*)w_q2, (half*)s_q2, N, K
        );
    } else {
        k_affine_to_int2_g64<6><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (uint8_t*)w_q2, (half*)s_q2, N, K
        );
    }
}

void rad_cuda_janght_affine_to_int4_g32(
    const void* weight,
    const void* scales,
    const void* biases,
    void* w_q4,
    void* s_q4,
    int N,
    int K,
    int bits,
    cudaStream_t stream
) {
    size_t tot = (size_t)N * (K >> 5);
    int grid = (int)((tot + 255) / 256);
    if (bits == 8) {
        k_affine_to_int4_g32<8><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (uint8_t*)w_q4, (half*)s_q4, N, K
        );
    } else {
        k_affine_to_int4_g32<6><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (uint8_t*)w_q4, (half*)s_q4, N, K
        );
    }
}

void rad_cuda_janght_dspark_shortlist512_f16(
    const void* weight,
    const void* scales,
    const void* biases,
    const void* x_f16,
    const void* screen_logits_f16,
    void* cand_ids,
    void* cand_scores,
    int M,
    int N,
    int K,
    int bits,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return;
    k_dspark_extract_top512_f16<<<dim3(M, 4), 64, 0, stream>>>(
        (const half*)screen_logits_f16, (int32_t*)cand_ids, M, N
    );
    dim3 rgrid(128, M);
    if (bits == 8) {
        k_dspark_rescore_affine_f16<8, false><<<rgrid, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, (const int32_t*)cand_ids, (float*)cand_scores, nullptr, M, N, K
        );
    } else {
        k_dspark_rescore_affine_f16<6, false><<<rgrid, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, (const int32_t*)cand_ids, (float*)cand_scores, nullptr, M, N, K
        );
    }
}

void rad_cuda_janght_build_dspark_head_i2_g64(
    const void* weight,
    const void* scales,
    const void* biases,
    void* out_w_i2,
    void* out_s_i2,
    int N,
    int K,
    int bits,
    cudaStream_t stream
) {
    int tot_g = N * (K >> 6);
    int grid = (tot_g + 7) / 8;
    if (bits == 8) {
        k_build_dspark_head_i2_g64<8><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (uint32_t*)out_w_i2, (half*)out_s_i2, N, K
        );
    } else {
        k_build_dspark_head_i2_g64<6><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (uint32_t*)out_w_i2, (half*)out_s_i2, N, K
        );
    }
}

void rad_cuda_janght_dspark_head_i2_shortlist512_f16(
    const void* weight,
    const void* scales,
    const void* biases,
    const void* w_i2,
    const void* s_i2,
    const void* x_f16,
    void* xq_buf,
    void* xsc_buf,
    void* logits_f16,
    void* cand_ids,
    void* cand_scores,
    int M,
    int N,
    int K,
    int bits,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K != 5120) return;
    int q_warps = M * (K >> 6);
    k_dspark_quant_x_i8_g64_f16<<<(q_warps + 7) / 8, 256, 0, stream>>>(
        (const half*)x_f16, (int8_t*)xq_buf, (float*)xsc_buf, M, K
    );
    int tc_grid = (N + 63) / 64;
    for (int off = 0; off < M; off += 64) {
        int cur = (M - off < 64) ? (M - off) : 64;
        const int8_t* xq_c = (const int8_t*)xq_buf + (size_t)off * K;
        const float* xsc_c = (const float*)xsc_buf + (size_t)off * (K >> 6);
        half* out_c = (half*)logits_f16 + (size_t)off * N;
        if (cur <= 8) k_dspark_head_i2_tc_f16<16, true><<<tc_grid, 256, 0, stream>>>(xq_c, xsc_c, (const uint32_t*)w_i2, (const half*)s_i2, out_c, cur, N);
        else if (cur <= 16) k_dspark_head_i2_tc_f16<16, false><<<tc_grid, 256, 0, stream>>>(xq_c, xsc_c, (const uint32_t*)w_i2, (const half*)s_i2, out_c, cur, N);
        else if (cur <= 32) k_dspark_head_i2_tc_f16<32, false><<<tc_grid, 256, 0, stream>>>(xq_c, xsc_c, (const uint32_t*)w_i2, (const half*)s_i2, out_c, cur, N);
        else k_dspark_head_i2_tc_f16<64, false><<<tc_grid, 256, 0, stream>>>(xq_c, xsc_c, (const uint32_t*)w_i2, (const half*)s_i2, out_c, cur, N);
    }
    k_dspark_extract_top512_f16<<<dim3(M, 4), 64, 0, stream>>>(
        (const half*)logits_f16, (int32_t*)cand_ids, M, N
    );
    dim3 rgrid(128, M);
    if (bits == 8) {
        k_dspark_rescore_affine_f16<8, false><<<rgrid, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, (const int32_t*)cand_ids, (float*)cand_scores, nullptr, M, N, K
        );
    } else {
        k_dspark_rescore_affine_f16<6, false><<<rgrid, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, (const int32_t*)cand_ids, (float*)cand_scores, nullptr, M, N, K
        );
    }
}

void rad_cuda_janght_dspark_head_i2_rescore_full_f16(
    const void* weight,
    const void* scales,
    const void* biases,
    const void* w_i2,
    const void* s_i2,
    const void* x_f16,
    void* xq_buf,
    void* xsc_buf,
    void* logits_f16,
    int M,
    int N,
    int K,
    int bits,
    cudaStream_t stream
) {
    if (M <= 0 || M > 64 || N <= 0 || K != 5120) return;
    CertHeadScratch& scr = get_cert_head_scratch();
    int q_warps = M * (K >> 6);
    k_dspark_quant_x_i8_g64_f16<<<(q_warps + 7) / 8, 256, 0, stream>>>(
        (const half*)x_f16, (int8_t*)xq_buf, (float*)xsc_buf, M, K
    );
    int tc_grid = (N + 63) / 64;
    if (M <= 8) k_dspark_head_i2_tc_f16<16, true><<<tc_grid, 256, 0, stream>>>((const int8_t*)xq_buf, (const float*)xsc_buf, (const uint32_t*)w_i2, (const half*)s_i2, (half*)logits_f16, M, N);
    else if (M <= 16) k_dspark_head_i2_tc_f16<16, false><<<tc_grid, 256, 0, stream>>>((const int8_t*)xq_buf, (const float*)xsc_buf, (const uint32_t*)w_i2, (const half*)s_i2, (half*)logits_f16, M, N);
    else if (M <= 32) k_dspark_head_i2_tc_f16<32, false><<<tc_grid, 256, 0, stream>>>((const int8_t*)xq_buf, (const float*)xsc_buf, (const uint32_t*)w_i2, (const half*)s_i2, (half*)logits_f16, M, N);
    else k_dspark_head_i2_tc_f16<64, false><<<tc_grid, 256, 0, stream>>>((const int8_t*)xq_buf, (const float*)xsc_buf, (const uint32_t*)w_i2, (const half*)s_i2, (half*)logits_f16, M, N);
    k_dspark_extract_top512_f16<<<dim3(M, 4), 64, 0, stream>>>(
        (const half*)logits_f16, scr.d_cand_ids, M, N
    );
    dim3 rgrid(128, M);
    if (bits == 8) {
        k_dspark_rescore_affine_f16<8, true><<<rgrid, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, scr.d_cand_ids, nullptr, (half*)logits_f16, M, N, K
        );
    } else {
        k_dspark_rescore_affine_f16<6, true><<<rgrid, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, scr.d_cand_ids, nullptr, (half*)logits_f16, M, N, K
        );
    }
}

void rad_cuda_janght_prewarm_prefill_lt(
    const void* w_fp8,
    const void* w_sc_swz,
    void* y_scratch,
    int M,
    int K,
    int N,
    int ldc,
    cudaStream_t stream
) {
    if (!w_fp8 || !w_sc_swz || !y_scratch || M < 256 || (K & 31) != 0 || (N & 31) != 0) return;
    auto pair = get_lt_slot(stream);
    CublasLtStreamBuf& sb = *pair.second;
    if ((size_t)M * (size_t)K > sb.x_cap) return;
    cudaMemsetAsync(sb.d_x_fp8, 0, (size_t)M * (size_t)K, stream);
    int M_pad = ((M + 127) / 128) * 128;
    int K_blk_pad = (((K >> 5) + 3) / 4) * 4;
    cudaMemsetAsync(sb.d_x_sc, 127, (size_t)M_pad * (size_t)K_blk_pad, stream);
    int eff_ldc = (ldc > 0) ? ldc : N;
    (void)cublaslt_mxfp8_gemm_f16_prequant_ldc(
        (const uint8_t*)w_fp8, (const uint8_t*)w_sc_swz, (half*)y_scratch, M, K, N, eff_ldc, 0, stream
    );
}

void rad_cuda_janght_moe_prep_ahead_f16(
    const void* x_f16,
    const void* g_su,
    const void* g_ocol,
    int M,
    int topk,
    int K_gu,
    int gu_bits_x2,
    int g_nout,
    cudaStream_t stream
) {
    bool g_ocol_uniform = (g_nout & (1 << 30)) != 0;
    g_nout &= ~((1 << 30) | (1 << 29));
    if (M <= 0 || M > 48) return;
    bool x_per_route = (g_ocol != nullptr && g_nout > 0 && !g_ocol_uniform);
    if (x_per_route) return;
    MoeWs& ws = get_moe_ws((size_t)(M * topk));
    JangtConsts jc_gu = get_jangt_consts(gu_bits_x2);
    if (ws.sm_count <= 64) {
        launch_jangt_prep_x_h2_spark(
            (const half*)x_f16, (const float*)g_su, nullptr,
            (const int32_t*)g_ocol, nullptr, nullptr,
            ws.x_h2, ws.x_sc, ws.x_bias,
            nullptr, nullptr,
            jc_gu.mu0, jc_gu.mu1, jc_gu.isd0, jc_gu.isd1,
            K_gu, M, topk, g_nout, false, false, stream
        );
    } else {
        k_jangt_prep_x_h2<<<M, 256, 0, stream>>>(
            (const half*)x_f16, (const float*)g_su, nullptr,
            (const int32_t*)g_ocol, nullptr, nullptr,
            ws.x_h2, ws.x_sc, ws.x_bias,
            nullptr, nullptr,
            jc_gu.mu0, jc_gu.mu1, jc_gu.isd0, jc_gu.isd1,
            K_gu, M, topk, g_nout, false, false
        );
    }
}

void rad_cuda_janght_affine_sparse_nblks_f16(
    const void* weight,
    const void* scales,
    const void* biases,
    const void* x_f16,
    void* logits_f16,
    const void* active_nblks,
    const void* d_n_act,
    int M,
    int N,
    int K,
    int bits,
    int max_act,
    cudaStream_t stream
) {
    dim3 grid(max_act, 16);
    if (bits == 8) {
        if (M <= 1) k_affine_sparse_nblks_f16<8, 1><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, (const half*)x_f16, (half*)logits_f16, (const int32_t*)active_nblks, (const int32_t*)d_n_act, M, N, K);
        else if (M <= 8) k_affine_sparse_nblks_f16<8, 8><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, (const half*)x_f16, (half*)logits_f16, (const int32_t*)active_nblks, (const int32_t*)d_n_act, M, N, K);
        else if (M <= 16) k_affine_sparse_nblks_f16<8, 16><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, (const half*)x_f16, (half*)logits_f16, (const int32_t*)active_nblks, (const int32_t*)d_n_act, M, N, K);
        else k_affine_sparse_nblks_f16<8, 32><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, (const half*)x_f16, (half*)logits_f16, (const int32_t*)active_nblks, (const int32_t*)d_n_act, M, N, K);
    } else {
        if (M <= 1) k_affine_sparse_nblks_f16<6, 1><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, (const half*)x_f16, (half*)logits_f16, (const int32_t*)active_nblks, (const int32_t*)d_n_act, M, N, K);
        else if (M <= 8) k_affine_sparse_nblks_f16<6, 8><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, (const half*)x_f16, (half*)logits_f16, (const int32_t*)active_nblks, (const int32_t*)d_n_act, M, N, K);
        else if (M <= 16) k_affine_sparse_nblks_f16<6, 16><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, (const half*)x_f16, (half*)logits_f16, (const int32_t*)active_nblks, (const int32_t*)d_n_act, M, N, K);
        else k_affine_sparse_nblks_f16<6, 32><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, (const half*)x_f16, (half*)logits_f16, (const int32_t*)active_nblks, (const int32_t*)d_n_act, M, N, K);
    }
}

size_t rad_cuda_janght_mxfp8_swz_bytes(int N, int K) {
    int N_pad = ((N + 127) / 128) * 128;
    int K_blk = K >> 5;
    int K_blk_pad = ((K_blk + 3) / 4) * 4;
    return (size_t)N_pad * K_blk_pad;
}

void rad_cuda_janght_mxfp8_swizzle_scales(
    const void* raw_sc,
    void* swz_sc,
    int N,
    int K,
    cudaStream_t stream
) {
    int N_pad = ((N + 127) / 128) * 128;
    int K_blk = K >> 5;
    int K_blk_pad = ((K_blk + 3) / 4) * 4;
    size_t tot = (size_t)N_pad * K_blk_pad;
    k_swizzle_mxfp8_scales_128x4<<<(int)((tot + 255) / 256), 256, 0, stream>>>(
        (const uint8_t*)raw_sc, (uint8_t*)swz_sc, N, K_blk, N_pad, K_blk_pad
    );
}

void rad_cuda_janght_mxfp8_to_int4_g32(
    const void* w_fp8,
    const void* w_sc,
    void* w_i4,
    void* s_i4,
    void* r_i4,
    int N,
    int K,
    cudaStream_t stream
) {
    k_mxfp8_to_int4_g32_swz<<<N, 256, 0, stream>>>(
        (const uint8_t*)w_fp8, (const uint8_t*)w_sc, (uint32_t*)w_i4, (uint8_t*)s_i4, (float*)r_i4, N, K
    );
}

void rad_cuda_janght_mxfp8_gemm_f16(
    const void* x_f16,
    const void* w_fp8,
    const void* w_sc_raw,
    const void* w_sc_swz,
    const void* w_i4,
    const void* s_i4,
    const void* r_i4,
    const void* gate_in,
    void* y_f16,
    int M,
    int K,
    int N,
    int add_to_y,
    float swiglu_lim,
    cudaStream_t stream
) {
    if (M <= 32 && w_i4 && s_i4 && r_i4) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int K_blk = K >> 5;
        launch_quant_i8_eo_f16((const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, M, K, stream);
        int grid = (N + 7) / 8;
        if ((K & 127) == 0 && (N & 7) == 0) {
            dispatch_int4_g32_tc_dense(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w_i4, (const uint8_t*)s_i4, (const float*)r_i4,
                (const half*)gate_in, (half*)y_f16, M, K, N, add_to_y, swiglu_lim, false, nullptr, stream
            );
        }
        else if (M <= 1) k_int4_g32_dp4a_f16<1, 8><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const uint8_t*)s_i4, (const float*)r_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        else if (M <= 4) k_int4_g32_dp4a_f16<4, 8><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const uint8_t*)s_i4, (const float*)r_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        else if (M <= 8) k_int4_g32_dp4a_f16<8, 8><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const uint8_t*)s_i4, (const float*)r_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        else if (M <= 12) k_int4_g32_dp4a_f16_l2<12, 8, false><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const uint8_t*)s_i4, (const float*)r_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        else {
            int m1 = M - 12;
            k_int4_g32_dp4a_f16_l2<12, 8, true><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const uint8_t*)s_i4, (const float*)r_i4, (const half*)gate_in, (half*)y_f16, 12, N, K, add_to_y, swiglu_lim);
            k_int4_g32_dp4a_f16_l2<12, 8, false><<<grid, 256, 0, stream>>>(
                sb.d_x_i8 + (size_t)12 * K, sb.d_x_i8_sc + (size_t)12 * K_blk, sb.d_x_sum8 + (size_t)12 * K_blk,
                (const uint32_t*)w_i4, (const uint8_t*)s_i4, (const float*)r_i4,
                gate_in ? ((const half*)gate_in + (size_t)12 * N) : nullptr,
                (half*)y_f16 + (size_t)12 * N, m1, N, K, add_to_y, swiglu_lim
            );
        }
        return;
    }
    if (M <= 32 && w_sc_raw && (K & 31) == 0 && (N & 7) == 0 && K <= 16384) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int K_blk = K >> 5;
        int tot_blks = M * K_blk;
        k_quant_f16_to_mxfp8_row<<<(tot_blks + 63) / 64, 256, 0, stream>>>(
            (const half*)x_f16, sb.d_x_fp8, sb.d_x_i8_sc, M, K
        );
        if (M <= 16) {
            if (N <= 2304 && K >= 1024) {
                k_mxfp8_tc_sk4_f16<1><<<(N + 7) / 8, 128, 0, stream>>>(sb.d_x_fp8, sb.d_x_i8_sc, (const uint8_t*)w_fp8, (const uint8_t*)w_sc_raw, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
            } else {
                k_mxfp8_tc_m16n8k32_f16<1, 4><<<(N + 31) / 32, 128, 0, stream>>>(sb.d_x_fp8, sb.d_x_i8_sc, (const uint8_t*)w_fp8, (const uint8_t*)w_sc_raw, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
            }
        } else {
            if (N <= 2304 && K >= 1024) {
                k_mxfp8_tc_sk4_f16<2><<<(N + 7) / 8, 128, 0, stream>>>(sb.d_x_fp8, sb.d_x_i8_sc, (const uint8_t*)w_fp8, (const uint8_t*)w_sc_raw, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
            } else {
                k_mxfp8_tc_m16n8k32_f16<2, 4><<<(N + 31) / 32, 128, 0, stream>>>(sb.d_x_fp8, sb.d_x_i8_sc, (const uint8_t*)w_fp8, (const uint8_t*)w_sc_raw, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
            }
        }
        return;
    }
    if (M > 32 && w_sc_swz) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        bool alias_gate = (gate_in != nullptr && gate_in == y_f16);
        int max_c = (int)((sb.x_cap / (size_t)K) & ~127ULL);
        if (max_c > 8192) max_c = 8192;
        if (alias_gate) {
            int max_s = (int)((sb.swiglu_cap / (size_t)N) & ~127ULL);
            if (max_s < max_c) max_c = max_s;
        }
        if (max_c < 128) max_c = 128;
        int chunk = (M > max_c) ? max_c : M;
        bool ok_all = true;
        for (int m0 = 0; m0 < M; m0 += chunk) {
            int sub = (M - m0 < chunk) ? (M - m0) : chunk;
            const half* xm = (const half*)x_f16 + (size_t)m0 * K;
            const half* gm = gate_in ? ((const half*)gate_in + (size_t)m0 * N) : nullptr;
            half* ym = (half*)y_f16 + (size_t)m0 * N;
            half* dst = alias_gate ? sb.d_swiglu_tmp : ym;
            if ((alias_gate && (size_t)sub * N > sb.swiglu_cap) ||
                !cublaslt_mxfp8_gemm_f16(xm, (const uint8_t*)w_fp8, (const uint8_t*)w_sc_swz, dst, sub, K, N, gate_in ? 0 : add_to_y, stream)) {
                ok_all = false;
                break;
            }
            if (gate_in) {
                int tot = sub * N;
                if (alias_gate) {
                    k_apply_swiglu_out_f16<<<(tot + 255) / 256, 256, 0, stream>>>(gm, dst, ym, tot, swiglu_lim);
                } else {
                    k_apply_swiglu_inplace_f16<<<(tot + 255) / 256, 256, 0, stream>>>(gm, ym, tot, swiglu_lim);
                }
            }
        }
        if (ok_all) return;
    }
    int grid = (N + 7) / 8;
    for (int m0 = 0; m0 < M; m0 += 16) {
        int sub = (M - m0 < 16) ? (M - m0) : 16;
        const half* xm = (const half*)x_f16 + (size_t)m0 * K;
        const half* gm = gate_in ? ((const half*)gate_in + (size_t)m0 * N) : nullptr;
        half* ym = (half*)y_f16 + (size_t)m0 * N;
        if (sub <= 1) k_mxfp8_vec32_gemv_f16<1, 8><<<grid, 256, 0, stream>>>(xm, (const uint8_t*)w_fp8, (const uint8_t*)w_sc_raw, gm, ym, sub, N, K, add_to_y, swiglu_lim);
        else if (sub <= 4) k_mxfp8_vec32_gemv_f16<4, 8><<<grid, 256, 0, stream>>>(xm, (const uint8_t*)w_fp8, (const uint8_t*)w_sc_raw, gm, ym, sub, N, K, add_to_y, swiglu_lim);
        else if (sub <= 8) k_mxfp8_vec32_gemv_f16<8, 8><<<grid, 256, 0, stream>>>(xm, (const uint8_t*)w_fp8, (const uint8_t*)w_sc_raw, gm, ym, sub, N, K, add_to_y, swiglu_lim);
        else k_mxfp8_vec32_gemv_f16<16, 8><<<grid, 256, 0, stream>>>(xm, (const uint8_t*)w_fp8, (const uint8_t*)w_sc_raw, gm, ym, sub, N, K, add_to_y, swiglu_lim);
    }
}

void rad_cuda_janght_moe_forward_ev_f16(
    const void* x_f16,
    const int32_t* topk_ids,
    const float* topk_wts,
    const void* shared_out_f16,
    void* moe_gate_f16,
    void* moe_act_f16,
    void* moe_outs_f16,
    void* y_out_f16,
    int M,
    int E,
    int topk,
    int K_gu,
    int I_rank,
    float swiglu_lim,
    int gu_bits_x2,
    const void* g_packed,
    const void* g_scale,
    const void* g_su,
    const void* g_ocol,
    const void* g_wout,
    int g_nout,
    const void* u_packed,
    const void* u_scale,
    const void* u_ocol,
    const void* u_wout,
    int u_nout,
    int dn_is_jangh,
    int dn_param,
    const void* d_packed,
    const void* d_scale,
    const void* d_su,
    const void* d_cs,
    const void* d_ocol,
    const void* d_wout,
    int d_nout,
    void* wait_ev,
    cudaStream_t stream
) {
    (void)moe_gate_f16;
    bool g_ocol_uniform = (g_nout & (1 << 30)) != 0;
    bool prep_done = (g_nout & (1 << 29)) != 0;
    g_nout &= ~((1 << 30) | (1 << 29));
    int W_gu = jangt_padded_words_for_k_host(K_gu, gu_bits_x2);
    int W_dn = dn_is_jangh ? ((I_rank * dn_param) / 32) : jangt_padded_words_for_k_host(I_rank, dn_param);
    int routes = M * topk;
    MoeWs& ws = get_moe_ws((size_t)routes);
    int gu_nout = (g_nout > u_nout) ? g_nout : u_nout;
    bool gu_has_out = (gu_nout > 0 && (g_ocol != nullptr || u_ocol != nullptr));
    bool dn_has_out = (!dn_is_jangh && d_nout > 0 && d_ocol != nullptr);

    if (M <= 48) {
        static const bool spark_grouped_en = []() {
            const char* e = std::getenv("RAD_SPARK_MOE_GROUPED");
            return (e == nullptr) || (std::atoi(e) != 0);
        }();
        static const bool use_dyn_moe = []() {
            const char* e = std::getenv("RAD_MOE_DYNAMIC");
            return (e == nullptr) || (std::atoi(e) != 0);
        }();
        static const bool hybrid_split_en = []() {
            const char* e = std::getenv("RAD_MOE_HYBRID_SPLIT");
            return (e != nullptr) && (std::atoi(e) != 0);
        }();
        static const int tc_min_cnt = []() {
            const char* e = std::getenv("RAD_MOE_TC_MIN_CNT");
            return (e && *e) ? std::atoi(e) : 99;
        }();
        JangtConsts jc_gu = get_jangt_consts(gu_bits_x2);
        bool x_per_route = (g_ocol != nullptr && g_nout > 0 && !g_ocol_uniform);
        int x_prep_rows = x_per_route ? routes : M;
        bool spark_uma_tc = (ws.sm_count <= 64);
        bool bypass_spark = (tc_min_cnt <= 0) || (M >= 2 && tc_min_cnt == 1);

        if (spark_grouped_en && spark_uma_tc && routes <= 576 && !bypass_spark) {
            bool use_hybrid = hybrid_split_en && (M >= 2) && (tc_min_cnt >= 2) && (tc_min_cnt < 17);
            bool pre_gu_out = gu_has_out && x_per_route && (gu_nout <= 8) && (ws.xout_g != nullptr) && (ws.xout_u != nullptr);
            if (!(prep_done && !x_per_route)) {
                launch_jangt_prep_x_h2_spark(
                    (const half*)x_f16, (const float*)g_su, nullptr,
                    (const int32_t*)g_ocol, pre_gu_out ? (const int32_t*)u_ocol : nullptr, topk_ids,
                    ws.x_h2, ws.x_sc, ws.x_bias,
                    pre_gu_out ? ws.xout_g : nullptr, pre_gu_out ? ws.xout_u : nullptr,
                    jc_gu.mu0, jc_gu.mu1, jc_gu.isd0, jc_gu.isd1,
                    K_gu, x_prep_rows, topk, g_nout, x_per_route, false, stream
                );
            }
            if (M == 1 && !use_hybrid && gu_bits_x2 == 5 && K_gu == 5120 && (I_rank & 3) == 0 && W_gu == 404 &&
                (((uintptr_t)g_packed & 15u) == 0u) && (((uintptr_t)u_packed & 15u) == 0u) &&
                dn_is_jangh && dn_param == 4 && I_rank == 1152 && (K_gu & 31) == 0) {
                int g_gu = ws.sm_count * 4;
                if (gu_has_out) {
                    k_jangt_pair_swiglu_m1_20_spark<true><<<g_gu, 128, 0, stream>>>(
                        ws.x_h2, ws.x_sc, ws.x_bias, (const half*)x_f16,
                        pre_gu_out ? ws.xout_g : nullptr, pre_gu_out ? ws.xout_u : nullptr,
                        topk_ids, (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
                        (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
                        (half*)moe_act_f16, I_rank, K_gu, W_gu, topk, gu_nout, swiglu_lim, x_per_route
                    );
                } else {
                    k_jangt_pair_swiglu_m1_20_spark<false><<<g_gu, 128, 0, stream>>>(
                        ws.x_h2, ws.x_sc, ws.x_bias, (const half*)x_f16,
                        nullptr, nullptr,
                        topk_ids, (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
                        (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
                        (half*)moe_act_f16, I_rank, K_gu, W_gu, topk, gu_nout, swiglu_lim, x_per_route
                    );
                }
                k_jangh_prep_x_h2_spark<4><<<routes, 288, 0, stream>>>(
                    (const half*)moe_act_f16, topk_ids, ws.mid_h2, ws.mid_sc, I_rank, routes
                );
                dim3 g_dn(K_gu / 32, topk);
                k_jangh_down_m1_4_spark<<<g_dn, 128, 0, stream>>>(
                    ws.mid_h2, ws.mid_sc, topk_ids, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, topk
                );
                if (wait_ev) cudaStreamWaitEvent(stream, (cudaEvent_t)wait_ev, 0);
                dim3 cg(((K_gu >> 3) + 255) / 256, 1);
                k_moe_combine_f16<<<cg, 256, 0, stream>>>(
                    (const half*)moe_outs_f16, nullptr, topk_wts, (const half*)shared_out_f16, (half*)y_out_f16, 1, K_gu, topk
                );
                return;
            }
            if (use_hybrid) {
                k_group_decode_experts_spark_split<<<1, 256, 0, stream>>>(
                    topk_ids, ws.grp_exp, ws.grp_cnt, ws.grp_slots,
                    ws.grp_tc_exp, ws.grp_tc_cnt, ws.grp_tc_slots,
                    ws.d_num_grps, ws.d_tile_ctr, routes, E, tc_min_cnt
                );
            } else {
                k_group_decode_experts_spark<<<1, 256, 0, stream>>>(
                    topk_ids, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr, routes, E
                );
            }
            int gu_cta_mult = (gu_bits_x2 <= 3) ? 10 : 8;
            int gu_grid = ws.sm_count * gu_cta_mult;
            dispatch_jangt_gu_spark(
                gu_bits_x2, gu_has_out,
                ws.x_h2, ws.x_sc, ws.x_bias, (const half*)x_f16,
                pre_gu_out ? ws.xout_g : nullptr, pre_gu_out ? ws.xout_u : nullptr, ws,
                (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
                (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
                (half*)moe_act_f16, I_rank, K_gu, W_gu, topk, gu_nout, swiglu_lim, x_per_route, gu_grid, stream
            );
            if (use_hybrid) {
                int max_tiles = routes * (I_rank >> 4);
                int tc_grid = (max_tiles < ws.sm_count * 5) ? max_tiles : (ws.sm_count * 5);
                if (tc_grid < 1) tc_grid = 1;
                dispatch_jangt_gu_grp(
                    gu_bits_x2, gu_has_out,
                    ws.x_h2, ws.x_sc, ws.x_bias, (const half*)x_f16,
                    ws.grp_tc_exp, ws.grp_tc_cnt, ws.grp_tc_slots, ws.d_num_grps + 1,
                    use_dyn_moe ? (ws.d_tile_ctr + 2) : nullptr,
                    (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
                    (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
                    (half*)moe_act_f16, I_rank, K_gu, W_gu, topk, gu_nout, swiglu_lim, x_per_route, tc_grid, stream
                );
            }
            if (dn_is_jangh) {
                int jh_cta_mult = (dn_param == 2) ? 10 : 8;
                int dn_grid = ws.sm_count * jh_cta_mult;
                if (I_rank <= 1152) {
                    k_jangh_prep_x_h2_spark<4><<<routes, 288, 0, stream>>>(
                        (const half*)moe_act_f16, topk_ids, ws.mid_h2, ws.mid_sc, I_rank, routes
                    );
                } else {
                    k_jangh_prep_x_h2_spark<8><<<routes, 288, 0, stream>>>(
                        (const half*)moe_act_f16, topk_ids, ws.mid_h2, ws.mid_sc, I_rank, routes
                    );
                }
                if (dn_param == 2) k_jangh_down_grouped_spark<2><<<dn_grid, 64, 0, stream>>>(ws.mid_h2, ws.mid_sc, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
                else if (dn_param == 3) k_jangh_down_grouped_spark<3><<<dn_grid, 64, 0, stream>>>(ws.mid_h2, ws.mid_sc, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
                else if (I_rank == 1152 && (K_gu & 7) == 0 && (((uintptr_t)d_packed & 15u) == 0u)) k_jangh_down_reg_w9_spark<<<ws.sm_count * 6, 128, 0, stream>>>(ws.mid_h2, ws.mid_sc, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
                else k_jangh_down_grouped_spark<4><<<dn_grid, 64, 0, stream>>>(ws.mid_h2, ws.mid_sc, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
                if (use_hybrid) {
                    int row_words = (I_rank >> 5) * dn_param;
                    int row_stride = row_words + (((row_words & 7) == 0) ? 4 : 0);
                    size_t dn_smem = 4ULL * 8ULL * (size_t)row_stride * sizeof(uint32_t);
                    int max_res = (int)(98304ULL / (dn_smem + 9216ULL));
                    if (max_res < 1) max_res = 1;
                    if (max_res > 4) max_res = 4;
                    int max_dn = routes * (K_gu >> 5);
                    int dn_n = (max_dn < ws.sm_count * max_res) ? max_dn : (ws.sm_count * max_res);
                    if (dn_n < 1) dn_n = 1;
                    dim3 tc_dn_grid((unsigned)dn_n, 1u, 1u);
                    dispatch_jangh_down_tc<0>(
                        dn_param, ws.mid_h2, ws.mid_sc,
                        nullptr, ws.grp_tc_exp, ws.grp_tc_cnt, ws.grp_tc_slots, ws.d_num_grps + 1,
                        use_dyn_moe ? (ws.d_tile_ctr + 3) : nullptr,
                        (const uint32_t*)d_packed, (const half*)d_scale,
                        (half*)moe_outs_f16, K_gu, I_rank, routes, tc_dn_grid, dn_smem, stream
                    );
                }
            } else {
                int dn_cta_mult = (dn_param <= 3) ? (dn_has_out ? 10 : 12) : ((dn_param <= 4) ? ((I_rank <= 1152) ? 12 : 8) : ((I_rank <= 1152) ? 10 : 6));
                int dn_grid = ws.sm_count * dn_cta_mult;
                JangtConsts jc_dn = get_jangt_consts(dn_param);
                bool dn_per_route = (d_cs != nullptr || (d_ocol != nullptr && d_nout > 0));
                bool pre_dn_out = dn_has_out && dn_per_route && (d_nout <= 8) && (ws.xout_dn != nullptr);
                launch_jangt_prep_x_h2_spark(
                    (const half*)moe_act_f16, (const float*)d_su, (const float*)d_cs,
                    (const int32_t*)d_ocol, nullptr, topk_ids,
                    ws.mid_h2, ws.mid_sc, ws.mid_bias,
                    pre_dn_out ? ws.xout_dn : nullptr, nullptr,
                    jc_dn.mu0, jc_dn.mu1, jc_dn.isd0, jc_dn.isd1,
                    I_rank, routes, topk, d_nout, dn_per_route, true, stream
                );
                dispatch_jangt_down_spark(
                    dn_param, dn_has_out, ws.mid_h2, ws.mid_sc, ws.mid_bias, (const half*)moe_act_f16,
                    pre_dn_out ? ws.xout_dn : nullptr, ws,
                    (const uint32_t*)d_packed, (const float*)d_scale, (const int32_t*)d_ocol, (const half*)d_wout,
                    (half*)moe_outs_f16, K_gu, I_rank, W_dn, d_nout, dn_grid, stream
                );
                if (use_hybrid) {
                    size_t dn_smem = 4ULL * 8ULL * (size_t)W_dn * sizeof(uint32_t);
                    int max_res = (int)(98304ULL / (dn_smem + 9216ULL));
                    if (max_res < 1) max_res = 1;
                    if (max_res > 4) max_res = 4;
                    int max_dn = routes * (K_gu >> 5);
                    int dn_n = (max_dn < ws.sm_count * max_res) ? max_dn : (ws.sm_count * max_res);
                    if (dn_n < 1) dn_n = 1;
                    dim3 tc_dn_grid((unsigned)dn_n, 1u, 1u);
                    dispatch_jangt_down_tc<0>(
                        dn_param, dn_has_out, ws.mid_h2, ws.mid_sc, ws.mid_bias, (const half*)moe_act_f16,
                        nullptr, ws.grp_tc_exp, ws.grp_tc_cnt, ws.grp_tc_slots, ws.d_num_grps + 1,
                        use_dyn_moe ? (ws.d_tile_ctr + 3) : nullptr,
                        (const uint32_t*)d_packed, (const float*)d_scale, (const int32_t*)d_ocol, (const half*)d_wout,
                        (half*)moe_outs_f16, K_gu, I_rank, W_dn, routes, d_nout, tc_dn_grid, dn_smem, stream
                    );
                }
            }
            if (wait_ev) cudaStreamWaitEvent(stream, (cudaEvent_t)wait_ev, 0);
            dim3 cg(((K_gu >> 3) + 255) / 256, M);
            k_moe_combine_f16<<<cg, 256, 0, stream>>>(
                (const half*)moe_outs_f16, nullptr, topk_wts, (const half*)shared_out_f16, (half*)y_out_f16, M, K_gu, topk
            );
            return;
        }

        bool direct_m1 = (M == 1);
        int32_t* tc_gu_ctr = (spark_uma_tc && use_dyn_moe && !direct_m1) ? (ws.d_tile_ctr + 0) : nullptr;
        int32_t* tc_dn_ctr = (spark_uma_tc && use_dyn_moe && !direct_m1) ? (ws.d_tile_ctr + 1) : nullptr;

        if (!direct_m1) {
            k_group_decode_experts_spark<<<1, 256, 0, stream>>>(
                topk_ids, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr, routes, E
            );
        }

        if (!(prep_done && !x_per_route)) {
            if (spark_uma_tc) {
                launch_jangt_prep_x_h2_spark(
                    (const half*)x_f16, (const float*)g_su, nullptr,
                    (const int32_t*)g_ocol, nullptr, topk_ids,
                    ws.x_h2, ws.x_sc, ws.x_bias,
                    nullptr, nullptr,
                    jc_gu.mu0, jc_gu.mu1, jc_gu.isd0, jc_gu.isd1,
                    K_gu, x_prep_rows, topk, g_nout, x_per_route, false, stream
                );
            } else {
                k_jangt_prep_x_h2<<<x_prep_rows, 256, 0, stream>>>(
                    (const half*)x_f16, (const float*)g_su, nullptr,
                    (const int32_t*)g_ocol, nullptr, topk_ids,
                    ws.x_h2, ws.x_sc, ws.x_bias,
                    nullptr, nullptr,
                    jc_gu.mu0, jc_gu.mu1, jc_gu.isd0, jc_gu.isd1,
                    K_gu, x_prep_rows, topk, g_nout, x_per_route, false
                );
            }
        }

        if (direct_m1) {
            size_t gu_smem = 2ULL * 8ULL * (size_t)W_gu * sizeof(uint32_t);
            dim3 s1_grid((unsigned)(I_rank >> 3), (unsigned)routes, 1u);
            dispatch_jangt_gu_s1(
                gu_bits_x2, gu_has_out,
                ws.x_h2, ws.x_sc, ws.x_bias, (const half*)x_f16,
                topk_ids,
                (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
                (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
                (half*)moe_act_f16, I_rank, K_gu, W_gu, routes, gu_nout, swiglu_lim,
                x_per_route, s1_grid, gu_smem, stream
            );
        } else {
            int max_tiles = routes * (I_rank >> 4);
            int tc_grid = (max_tiles < ws.sm_count * 5) ? max_tiles : (ws.sm_count * 5);
            if (tc_grid < 1) tc_grid = 1;
            dispatch_jangt_gu_grp(
                gu_bits_x2, gu_has_out,
                ws.x_h2, ws.x_sc, ws.x_bias, (const half*)x_f16,
                ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, tc_gu_ctr,
                (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
                (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
                (half*)moe_act_f16, I_rank, K_gu, W_gu, topk, gu_nout, swiglu_lim,
                x_per_route, tc_grid, stream
            );
        }

        if (dn_is_jangh) {
            int row_words = (I_rank >> 5) * dn_param;
            int row_stride = row_words + (((row_words & 7) == 0) ? 4 : 0);
            if (spark_uma_tc) {
                if (I_rank <= 1152) {
                    k_jangh_prep_x_h2_spark<4><<<routes, 288, 0, stream>>>(
                        (const half*)moe_act_f16, topk_ids, ws.mid_h2, ws.mid_sc, I_rank, routes
                    );
                } else {
                    k_jangh_prep_x_h2_spark<8><<<routes, 288, 0, stream>>>(
                        (const half*)moe_act_f16, topk_ids, ws.mid_h2, ws.mid_sc, I_rank, routes
                    );
                }
            } else {
                k_jangh_prep_x_h2<<<routes, 256, 0, stream>>>(
                    (const half*)moe_act_f16, ws.mid_h2, ws.mid_sc, I_rank, routes
                );
            }
            if (direct_m1) {
                size_t dn_smem = 2ULL * 8ULL * (size_t)row_stride * sizeof(uint32_t);
                dim3 dn_grid((unsigned)(K_gu >> 4), (unsigned)routes, 1u);
                dispatch_jangh_down_tc<1>(
                    dn_param, ws.mid_h2, ws.mid_sc,
                    topk_ids, nullptr, nullptr, nullptr, ws.d_num_grps, nullptr,
                    (const uint32_t*)d_packed, (const half*)d_scale,
                    (half*)moe_outs_f16, K_gu, I_rank, routes, dn_grid, dn_smem, stream
                );
            } else {
                size_t dn_smem = 4ULL * 8ULL * (size_t)row_stride * sizeof(uint32_t);
                int max_res = spark_uma_tc ? (int)(98304ULL / (dn_smem + 9216ULL)) : 4;
                if (max_res < 1) max_res = 1;
                if (max_res > 4) max_res = 4;
                int max_dn = routes * (K_gu >> 5);
                int dn_n = (max_dn < ws.sm_count * max_res) ? max_dn : (ws.sm_count * max_res);
                if (dn_n < 1) dn_n = 1;
                dim3 dn_grid((unsigned)dn_n, 1u, 1u);
                dispatch_jangh_down_tc<0>(
                    dn_param, ws.mid_h2, ws.mid_sc,
                    nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, tc_dn_ctr,
                    (const uint32_t*)d_packed, (const half*)d_scale,
                    (half*)moe_outs_f16, K_gu, I_rank, routes, dn_grid, dn_smem, stream
                );
            }
        } else {
            JangtConsts jc_dn = get_jangt_consts(dn_param);
            bool dn_per_route = (d_cs != nullptr || (d_ocol != nullptr && d_nout > 0));
            if (spark_uma_tc) {
                launch_jangt_prep_x_h2_spark(
                    (const half*)moe_act_f16, (const float*)d_su, (const float*)d_cs,
                    (const int32_t*)d_ocol, nullptr, topk_ids,
                    ws.mid_h2, ws.mid_sc, ws.mid_bias, nullptr, nullptr,
                    jc_dn.mu0, jc_dn.mu1, jc_dn.isd0, jc_dn.isd1,
                    I_rank, routes, topk, d_nout, dn_per_route, true, stream
                );
            } else {
                k_jangt_prep_x_h2<<<routes, 256, 0, stream>>>(
                    (const half*)moe_act_f16, (const float*)d_su, (const float*)d_cs,
                    (const int32_t*)d_ocol, nullptr, topk_ids,
                    ws.mid_h2, ws.mid_sc, ws.mid_bias, nullptr, nullptr,
                    jc_dn.mu0, jc_dn.mu1, jc_dn.isd0, jc_dn.isd1,
                    I_rank, routes, topk, d_nout, dn_per_route, true
                );
            }
            if (direct_m1) {
                size_t dn_smem = 2ULL * 8ULL * (size_t)W_dn * sizeof(uint32_t);
                dim3 dn_grid((unsigned)(K_gu >> 4), (unsigned)routes, 1u);
                dispatch_jangt_down_tc<1>(
                    dn_param, dn_has_out, ws.mid_h2, ws.mid_sc, ws.mid_bias, (const half*)moe_act_f16,
                    topk_ids, nullptr, nullptr, nullptr, ws.d_num_grps, nullptr,
                    (const uint32_t*)d_packed, (const float*)d_scale, (const int32_t*)d_ocol, (const half*)d_wout,
                    (half*)moe_outs_f16, K_gu, I_rank, W_dn, routes, d_nout, dn_grid, dn_smem, stream
                );
            } else {
                size_t dn_smem = 4ULL * 8ULL * (size_t)W_dn * sizeof(uint32_t);
                int max_res = spark_uma_tc ? (int)(98304ULL / (dn_smem + 9216ULL)) : 4;
                if (max_res < 1) max_res = 1;
                if (max_res > 4) max_res = 4;
                int max_dn = routes * (K_gu >> 5);
                int dn_n = (max_dn < ws.sm_count * max_res) ? max_dn : (ws.sm_count * max_res);
                if (dn_n < 1) dn_n = 1;
                dim3 dn_grid((unsigned)dn_n, 1u, 1u);
                dispatch_jangt_down_tc<0>(
                    dn_param, dn_has_out, ws.mid_h2, ws.mid_sc, ws.mid_bias, (const half*)moe_act_f16,
                    nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, tc_dn_ctr,
                    (const uint32_t*)d_packed, (const float*)d_scale, (const int32_t*)d_ocol, (const half*)d_wout,
                    (half*)moe_outs_f16, K_gu, I_rank, W_dn, routes, d_nout, dn_grid, dn_smem, stream
                );
            }
        }
        if (wait_ev) cudaStreamWaitEvent(stream, (cudaEvent_t)wait_ev, 0);
        dim3 cg(((K_gu >> 3) + 255) / 256, M);
        k_moe_combine_f16<<<cg, 256, 0, stream>>>(
            (const half*)moe_outs_f16, nullptr, topk_wts, (const half*)shared_out_f16, (half*)y_out_f16, M, K_gu, topk
        );
        return;
    }

    static const bool pf_fp4_en = []() {
        const char* e = std::getenv("RAD_PF_JANGHT_FP4");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    bool use_jt_fp4 = pf_fp4_en && (ws.cc_major >= 12) && ((K_gu & 127) == 0) && ((I_rank & 127) == 0);
    if (use_jt_fp4) {
        bool use_jt_bm256 = (routes >= 4096);
        int jt_b2_cap = use_jt_bm256 ? ((routes >= 32768) ? 2048 : ((routes >= 16384) ? 1024 : 512)) : 0;
        int jt_b1_bm = use_jt_bm256 ? 128 : 64;
        int jt_b2_bm = use_jt_bm256 ? 256 : 128;
        bool fuse_gu_h32_fp4 = (dn_is_jangh != 0) && ((I_rank & 31) == 0);
        bool gu_b0_n64 = !fuse_gu_h32_fp4 && (ws.sm_count <= 64);
        int gu_nb0 = gu_b0_n64 ? ((I_rank + 63) / 64) : ((I_rank + 127) / 128);
        int gu_nb1 = use_jt_bm256 ? ((I_rank + 63) / 64) : ((gu_bits_x2 <= 4) ? ((I_rank + 127) / 128) : ((I_rank + 63) / 64));
        int gu_nb2 = (I_rank + 63) / 64;

        k_pf_sort_and_tile_bucketed<<<1, 256, 0, stream>>>(
            topk_ids, ws.exp_offs, ws.sorted_slots, ws.inv_sorted_pos,
            ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, routes, E,
            gu_nb0, gu_nb1, gu_nb2, jt_b1_bm, jt_b2_bm, jt_b2_cap
        );

        bool x_is_sorted_route = (g_ocol != nullptr && g_nout > 0 && !g_ocol_uniform);
        int prep_rows = x_is_sorted_route ? routes : M;
        size_t x_fp4_bytes = (((size_t)prep_rows * (size_t)(K_gu >> 1)) + 255ULL) & ~255ULL;
        uint8_t* x_fp4_ptr = ws.x_fp8;
        uint8_t* x_sc_ptr = ws.x_fp8 + x_fp4_bytes;
        size_t tot_warps = (size_t)prep_rows * (size_t)(K_gu >> 7);
        int prep_grid = (int)((tot_warps + 7ULL) / 8ULL);
        k_pf_prep_jangt_fp4<<<prep_grid, 256, 0, stream>>>(
            (const half*)x_f16, (const float*)g_su, nullptr,
            x_is_sorted_route ? (const int32_t*)g_ocol : nullptr,
            x_is_sorted_route ? topk_ids : nullptr,
            x_is_sorted_route ? ws.sorted_slots : nullptr,
            x_fp4_ptr, x_sc_ptr, K_gu, prep_rows, x_is_sorted_route ? g_nout : 0,
            x_is_sorted_route ? topk : 1, x_is_sorted_route, false
        );

        size_t mid_fp4_bytes = (((size_t)routes * (size_t)(I_rank >> 1)) + 255ULL) & ~255ULL;
        uint8_t* fused_mid_fp4 = fuse_gu_h32_fp4 ? reinterpret_cast<uint8_t*>(moe_act_f16) : nullptr;
        uint8_t* fused_mid_sc = fuse_gu_h32_fp4 ? (fused_mid_fp4 + mid_fp4_bytes) : nullptr;

        dispatch_jangt_pf_fp4_bucketed<true>(
            gu_bits_x2, routes, stream, x_fp4_ptr, x_sc_ptr, (const half*)x_f16, ws,
            (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
            (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
            (half*)moe_act_f16, I_rank, K_gu, W_gu, topk, gu_nout, swiglu_lim, x_is_sorted_route,
            use_jt_bm256, gu_b0_n64, fused_mid_fp4, fused_mid_sc
        );

        int dn_nb = (K_gu + 127) / 128;
        bool dn_b0_n64 = (!dn_is_jangh) && (ws.sm_count <= 64);
        int dn_nb0 = dn_b0_n64 ? ((K_gu + 63) / 64) : dn_nb;
        k_pf_build_tiles_bucketed<<<1, 256, 0, stream>>>(
            ws.exp_offs, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
            E, dn_nb0, dn_nb, dn_nb, jt_b1_bm, jt_b2_bm, jt_b2_cap
        );

        if (dn_is_jangh) {
            uint8_t* jh_fp4 = fuse_gu_h32_fp4 ? fused_mid_fp4 : ws.x_fp8;
            uint8_t* jh_sc = fuse_gu_h32_fp4 ? fused_mid_sc : (ws.x_fp8 + mid_fp4_bytes);
            if (!fuse_gu_h32_fp4) {
                size_t jw = (size_t)routes * (size_t)(I_rank >> 5);
                k_pf_prep_jangh_fp4<<<(int)((jw + 7ULL) / 8ULL), 256, 0, stream>>>(
                    (const half*)moe_act_f16, jh_fp4, jh_sc, I_rank, routes
                );
            }
            int pf_grid = ws.sm_count * 2;
            auto launch_jh_b = [&](int bm, int bucket) {
                if (bm == 256) {
                    constexpr int kJhSmem = 49152;
                    static std::once_flag jh256_once[16];
                    int dev = 0; cudaGetDevice(&dev);
                    int dslot = (dev >= 0 && dev < 16) ? dev : 0;
                    std::call_once(jh256_once[dslot], [] {
                        cudaFuncSetAttribute(k_jangh_pf_fp4_bm256_tc<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kJhSmem);
                        cudaFuncSetAttribute(k_jangh_pf_fp4_bm256_tc<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, kJhSmem);
                        cudaFuncSetAttribute(k_jangh_pf_fp4_bm256_tc<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, kJhSmem);
                    });
                    if (dn_param == 2) k_jangh_pf_fp4_bm256_tc<2><<<ws.sm_count, 512, kJhSmem, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                    else if (dn_param == 3) k_jangh_pf_fp4_bm256_tc<3><<<ws.sm_count, 512, kJhSmem, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                    else k_jangh_pf_fp4_bm256_tc<4><<<ws.sm_count, 512, kJhSmem, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                } else if (bm == 32) {
                    if (dn_param == 2) k_jangh_pf_fp4_tc<2, 32><<<pf_grid, 256, 0, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                    else if (dn_param == 3) k_jangh_pf_fp4_tc<3, 32><<<pf_grid, 256, 0, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                    else k_jangh_pf_fp4_tc<4, 32><<<pf_grid, 256, 0, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                } else if (bm == 64) {
                    if (dn_param == 2) k_jangh_pf_fp4_tc<2, 64><<<pf_grid, 256, 0, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                    else if (dn_param == 3) k_jangh_pf_fp4_tc<3, 64><<<pf_grid, 256, 0, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                    else k_jangh_pf_fp4_tc<4, 64><<<pf_grid, 256, 0, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                } else {
                    if (dn_param == 2) k_jangh_pf_fp4_tc<2, 128><<<pf_grid, 256, 0, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                    else if (dn_param == 3) k_jangh_pf_fp4_tc<3, 128><<<pf_grid, 256, 0, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                    else k_jangh_pf_fp4_tc<4, 128><<<pf_grid, 256, 0, stream>>>(jh_fp4, jh_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank, bucket);
                }
            };
            launch_jh_b(32, 0);
            if (routes > 32) launch_jh_b(jt_b1_bm, 1);
            if (routes > jt_b1_bm) launch_jh_b(jt_b2_bm, 2);
        } else {
            uint8_t* mid_fp4_ptr = ws.x_fp8;
            uint8_t* mid_sc_ptr = ws.x_fp8 + mid_fp4_bytes;
            size_t dw = (size_t)routes * (size_t)(I_rank >> 7);
            k_pf_prep_jangt_fp4<<<(int)((dw + 7ULL) / 8ULL), 256, 0, stream>>>(
                (const half*)moe_act_f16, (const float*)d_su, (const float*)d_cs,
                (const int32_t*)d_ocol, topk_ids, ws.sorted_slots,
                mid_fp4_ptr, mid_sc_ptr, I_rank, routes, d_nout, 1, true, true
            );
            dispatch_jangt_pf_fp4_bucketed<false>(
                dn_param, routes, stream, mid_fp4_ptr, mid_sc_ptr, (const half*)moe_act_f16, ws,
                (const uint32_t*)d_packed, (const float*)d_scale, (const int32_t*)d_ocol, (const half*)d_wout,
                nullptr, nullptr, nullptr, nullptr,
                (half*)moe_outs_f16, K_gu, I_rank, W_dn, topk, d_nout, 0.0f, true,
                use_jt_bm256, dn_b0_n64, nullptr, nullptr
            );
        }

        if (wait_ev) cudaStreamWaitEvent(stream, (cudaEvent_t)wait_ev, 0);
        dim3 cg(((K_gu >> 3) + 255) / 256, M);
        k_moe_combine_f16<<<cg, 256, 0, stream>>>(
            (const half*)moe_outs_f16, ws.inv_sorted_pos, topk_wts, (const half*)shared_out_f16, (half*)y_out_f16, M, K_gu, topk
        );
        return;
    }

    bool use_bm128 = (M >= 2048);
    int BM = use_bm128 ? 128 : 64;
    int bn_gu = (I_rank + 63) / 64;
    int bn_dn = (K_gu + 127) / 128;
    int pf_grid = ws.sm_count * 2;

    k_pf_sort_and_tile<<<1, 256, 0, stream>>>(
        topk_ids, ws.exp_offs, ws.sorted_slots, ws.inv_sorted_pos,
        ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, routes, E, BM, bn_gu
    );

    bool x_is_sorted_route = (g_ocol != nullptr && g_nout > 0 && !g_ocol_uniform);
    int x_prep_rows = x_is_sorted_route ? routes : M;
    k_pf_prep_jangt_fp8<<<x_prep_rows, 256, 0, stream>>>(
        (const half*)x_f16, (const float*)g_su, nullptr, (const int32_t*)g_ocol, topk_ids, ws.sorted_slots,
        ws.x_fp8, ws.x_row_sc, K_gu, x_prep_rows, g_nout, topk, x_is_sorted_route, false
    );

    if (use_bm128) {
        dispatch_jangt_pf_tc<true, 128>(
            gu_bits_x2, ws.x_fp8, ws.x_row_sc, (const half*)x_f16, ws,
            (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
            (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
            (half*)moe_act_f16, I_rank, K_gu, W_gu, topk, gu_nout, swiglu_lim, x_is_sorted_route, pf_grid, stream
        );
    } else {
        dispatch_jangt_pf_tc<true, 64>(
            gu_bits_x2, ws.x_fp8, ws.x_row_sc, (const half*)x_f16, ws,
            (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
            (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
            (half*)moe_act_f16, I_rank, K_gu, W_gu, topk, gu_nout, swiglu_lim, x_is_sorted_route, pf_grid, stream
        );
    }

    k_pf_build_tiles_down<<<1, 256, 0, stream>>>(
        ws.exp_offs, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, E, BM, bn_dn
    );

    if (dn_is_jangh) {
        if (I_rank <= 1152) {
            k_pf_prep_jangh_fp8_fast<36><<<(routes + 7) / 8, 256, 0, stream>>>(
                (const half*)moe_act_f16, ws.x_fp8, ws.x_row_sc, I_rank, routes
            );
        } else {
            k_pf_prep_jangh_fp8<<<routes, 256, 0, stream>>>(
                (const half*)moe_act_f16, ws.x_fp8, ws.x_row_sc, I_rank, routes
            );
        }
        if (use_bm128) {
            if (dn_param == 2) k_jangh_pf_e4m3_tc<2, 128><<<pf_grid, 256, 0, stream>>>(ws.x_fp8, ws.x_row_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
            else if (dn_param == 3) k_jangh_pf_e4m3_tc<3, 128><<<pf_grid, 256, 0, stream>>>(ws.x_fp8, ws.x_row_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
            else k_jangh_pf_e4m3_tc<4, 128><<<pf_grid, 256, 0, stream>>>(ws.x_fp8, ws.x_row_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
        } else {
            if (dn_param == 2) k_jangh_pf_e4m3_tc<2, 64><<<pf_grid, 256, 0, stream>>>(ws.x_fp8, ws.x_row_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
            else if (dn_param == 3) k_jangh_pf_e4m3_tc<3, 64><<<pf_grid, 256, 0, stream>>>(ws.x_fp8, ws.x_row_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
            else k_jangh_pf_e4m3_tc<4, 64><<<pf_grid, 256, 0, stream>>>(ws.x_fp8, ws.x_row_sc, ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
        }
    } else {
        if (I_rank <= 1152) {
            k_pf_prep_jangt_fp8_fast<9><<<(routes + 7) / 8, 256, 0, stream>>>(
                (const half*)moe_act_f16, (const float*)d_su, (const float*)d_cs, (const int32_t*)d_ocol, topk_ids, ws.sorted_slots,
                ws.x_fp8, ws.x_row_sc, I_rank, routes, d_nout
            );
        } else {
            k_pf_prep_jangt_fp8<<<routes, 256, 0, stream>>>(
                (const half*)moe_act_f16, (const float*)d_su, (const float*)d_cs, (const int32_t*)d_ocol, topk_ids, ws.sorted_slots,
                ws.x_fp8, ws.x_row_sc, I_rank, routes, d_nout, topk, true, true
            );
        }
        if (use_bm128) {
            dispatch_jangt_pf_tc<false, 128>(
                dn_param, ws.x_fp8, ws.x_row_sc, (const half*)moe_act_f16, ws,
                (const uint32_t*)d_packed, (const float*)d_scale, (const int32_t*)d_ocol, (const half*)d_wout,
                nullptr, nullptr, nullptr, nullptr,
                (half*)moe_outs_f16, K_gu, I_rank, W_dn, topk, d_nout, 0.0f, true, pf_grid, stream
            );
        } else {
            dispatch_jangt_pf_tc<false, 64>(
                dn_param, ws.x_fp8, ws.x_row_sc, (const half*)moe_act_f16, ws,
                (const uint32_t*)d_packed, (const float*)d_scale, (const int32_t*)d_ocol, (const half*)d_wout,
                nullptr, nullptr, nullptr, nullptr,
                (half*)moe_outs_f16, K_gu, I_rank, W_dn, topk, d_nout, 0.0f, true, pf_grid, stream
            );
        }
    }

    if (wait_ev) cudaStreamWaitEvent(stream, (cudaEvent_t)wait_ev, 0);
    dim3 cg(((K_gu >> 3) + 255) / 256, M);
    k_moe_combine_f16<<<cg, 256, 0, stream>>>(
        (const half*)moe_outs_f16, ws.inv_sorted_pos, topk_wts, (const half*)shared_out_f16, (half*)y_out_f16, M, K_gu, topk
    );
}

void rad_cuda_janght_moe_forward_f16(
    const void* x_f16,
    const int32_t* topk_ids,
    const float* topk_wts,
    const void* shared_out_f16,
    void* moe_gate_f16,
    void* moe_act_f16,
    void* moe_outs_f16,
    void* y_out_f16,
    int M,
    int E,
    int topk,
    int K_gu,
    int I_rank,
    float swiglu_lim,
    int gu_bits_x2,
    const void* g_packed,
    const void* g_scale,
    const void* g_su,
    const void* g_ocol,
    const void* g_wout,
    int g_nout,
    const void* u_packed,
    const void* u_scale,
    const void* u_ocol,
    const void* u_wout,
    int u_nout,
    int dn_is_jangh,
    int dn_param,
    const void* d_packed,
    const void* d_scale,
    const void* d_su,
    const void* d_cs,
    const void* d_ocol,
    const void* d_wout,
    int d_nout,
    cudaStream_t stream
) {
    rad_cuda_janght_moe_forward_ev_f16(
        x_f16, topk_ids, topk_wts, shared_out_f16, moe_gate_f16, moe_act_f16, moe_outs_f16, y_out_f16,
        M, E, topk, K_gu, I_rank, swiglu_lim, gu_bits_x2,
        g_packed, g_scale, g_su, g_ocol, g_wout, g_nout,
        u_packed, u_scale, u_ocol, u_wout, u_nout,
        dn_is_jangh, dn_param, d_packed, d_scale, d_su, d_cs, d_ocol, d_wout, d_nout,
        nullptr, stream
    );
}

void rad_cuda_janght_mxfp8_batched_group_f16(
    const void* x_f16,
    const void* const* w_fp8_arr,
    const void* const* w_sc_raw_arr,
    const void* const* w_sc_swz_arr,
    const void* const* w_i4_arr,
    const void* const* s_i4_arr,
    const void* const* r_i4_arr,
    void* scratch_f16,
    void* y_f16,
    int M,
    int G,
    int K,
    int N,
    cudaStream_t stream
) {
    if (M <= 32 && G <= 8 && w_i4_arr && s_i4_arr && r_i4_arr && w_i4_arr[0] && s_i4_arr[0] && r_i4_arr[0] && (M * G) <= 256) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        launch_quant_i8_eo_f16((const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, M * G, K, stream);
        PtrArr8 ptrs{};
        for (int g = 0; g < G; ++g) {
            ptrs.w[g] = w_i4_arr[g];
            ptrs.s[g] = s_i4_arr[g];
            ptrs.r[g] = r_i4_arr[g];
        }
        dim3 grid((N + 7) / 8, G);
        if ((K & 127) == 0 && (N & 7) == 0) {
            if (N <= 512 && K >= 1024) {
                dim3 tgrid((N + 7) / 8, G);
                if (M <= 8) k_int4_g32_tc_group_f16<1, 4, 4, 1, false, false, true><<<tgrid, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, M, G, N, K, nullptr, nullptr, nullptr);
                else if (M <= 16) k_int4_g32_tc_group_f16<1, 4, 4, 1, false, false, false><<<tgrid, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, M, G, N, K, nullptr, nullptr, nullptr);
                else k_int4_g32_tc_group_f16<2, 4, 4, 1, false, false, false><<<tgrid, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, M, G, N, K, nullptr, nullptr, nullptr);
            } else {
                if (M <= 8) {
                    dim3 tgrid((N + 15) / 16, G);
                    k_int4_g32_tc_group_f16<1, 1, 2, 1, false, false, true><<<tgrid, 64, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, M, G, N, K, nullptr, nullptr, nullptr);
                } else if (M <= 16) {
                    dim3 tgrid((N + 15) / 16, G);
                    k_int4_g32_tc_group_f16<1, 1, 2, 1, false, false, false><<<tgrid, 64, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, M, G, N, K, nullptr, nullptr, nullptr);
                } else {
                    dim3 tgrid((N + 63) / 64, G);
                    k_int4_g32_tc_group_f16<2, 1, 4, 2, true, false, false><<<tgrid, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, M, G, N, K, nullptr, nullptr, nullptr);
                }
            }
        }
        else if (M <= 1) k_int4_g32_dp4a_group_f16<1, 8, false><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, 0, M, G, N, K);
        else if (M <= 4) k_int4_g32_dp4a_group_f16<4, 8, false><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, 0, M, G, N, K);
        else if (M <= 8) k_int4_g32_dp4a_group_f16<8, 8, false><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, 0, M, G, N, K);
        else if (M <= 12) k_int4_g32_dp4a_group_f16<12, 8, false><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, 0, M, G, N, K);
        else {
            k_int4_g32_dp4a_group_f16<12, 8, true><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, 0, 12, G, N, K);
            k_int4_g32_dp4a_group_f16<12, 8, false><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, 12, M - 12, G, N, K);
        }
        return;
    }
    if (M <= 32 && G <= 8 && w_sc_raw_arr && w_sc_raw_arr[0] && (M * G) <= 256 && (K & 31) == 0 && (N & 7) == 0 && K <= 16384) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int K_blk = K >> 5;
        int tot_blks = M * G * K_blk;
        k_quant_f16_to_mxfp8_row<<<(tot_blks + 63) / 64, 256, 0, stream>>>(
            (const half*)x_f16, sb.d_x_fp8, sb.d_x_i8_sc, M * G, K
        );
        PtrArr8 ptrs{};
        for (int g = 0; g < G; ++g) {
            ptrs.w[g] = w_fp8_arr[g];
            ptrs.s[g] = w_sc_raw_arr[g];
        }
        dim3 tgrid((N + 7) / 8, G);
        if (M <= 16) k_mxfp8_tc_group_sk4_f16<1><<<tgrid, 128, 0, stream>>>(sb.d_x_fp8, sb.d_x_i8_sc, ptrs, (half*)y_f16, M, G, N, K);
        else k_mxfp8_tc_group_sk4_f16<2><<<tgrid, 128, 0, stream>>>(sb.d_x_fp8, sb.d_x_i8_sc, ptrs, (half*)y_f16, M, G, N, K);
        return;
    }
    if (M > 32 && w_sc_swz_arr && w_sc_swz_arr[0]) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int max_c = (int)((sb.x_cap / (size_t)K) & ~127ULL);
        if (max_c > 8192) max_c = 8192;
        if (max_c < 128) max_c = 128;
        int chunk = (M > max_c) ? max_c : M;
        int K_blk = K >> 5;
        int K_blk_pad = ((K_blk + 3) / 4) * 4;
        bool ok_all = ((size_t)chunk * K <= sb.x_cap);
        for (int g = 0; g < G && ok_all; ++g) {
            for (int m0 = 0; m0 < M; m0 += chunk) {
                int sub = (M - m0 < chunk) ? (M - m0) : chunk;
                int M_pad = ((sub + 127) / 128) * 128;
                int tot_blks = M_pad * K_blk_pad;
                k_quant_f16_group_to_mxfp8_128x4<<<(tot_blks + 63) / 64, 256, 0, stream>>>(
                    (const half*)x_f16 + (size_t)m0 * G * K, sb.d_x_fp8, sb.d_x_sc,
                    sub, G, g, K, M_pad, K_blk, K_blk_pad
                );
                half* yg = (half*)y_f16 + ((size_t)m0 * G + g) * N;
                if (!cublaslt_mxfp8_gemm_f16_prequant_ldc(
                        (const uint8_t*)w_fp8_arr[g], (const uint8_t*)w_sc_swz_arr[g],
                        yg, sub, K, N, G * N, 0, stream)) {
                    ok_all = false;
                    break;
                }
            }
        }
        if (ok_all) return;
    }
    half* x_tmp = (half*)scratch_f16;
    half* y_tmp = x_tmp + (size_t)M * K;
    size_t tot_x = (size_t)M * K;
    size_t tot_y = (size_t)M * N;
    for (int g = 0; g < G; ++g) {
        k_pack_group_slice_f16<<<(int)((tot_x + 255) / 256), 256, 0, stream>>>(
            (const half*)x_f16, x_tmp, M, G, g, K
        );
        rad_cuda_janght_mxfp8_gemm_f16(
            x_tmp, w_fp8_arr[g], w_sc_raw_arr[g], w_sc_swz_arr[g],
            w_i4_arr ? w_i4_arr[g] : nullptr, s_i4_arr ? s_i4_arr[g] : nullptr,
            r_i4_arr ? r_i4_arr[g] : nullptr,
            nullptr, y_tmp, M, K, N, 0, 0.0f, stream
        );
        k_unpack_group_slice_f16<<<(int)((tot_y + 255) / 256), 256, 0, stream>>>(
            y_tmp, (half*)y_f16, M, G, g, N
        );
    }
}

void rad_cuda_janght_mxfp8_batched_group_prequant_f16(
    const void* x_fp8_and_sc,
    const void* const* w_fp8_arr,
    const void* const* w_sc_swz_arr,
    void* y_f16,
    int M,
    int G,
    int K,
    int N,
    cudaStream_t stream
) {
    int m_pad = (M + 127) & ~127;
    int K_blk_pad = (((K >> 5) + 3) / 4) * 4;
    const uint8_t* fp8_base = reinterpret_cast<const uint8_t*>(x_fp8_and_sc);
    const uint8_t* sc_base = fp8_base + (size_t)G * M * K;
    int chunk = (M > 4096) ? 4096 : M;
    for (int g = 0; g < G; ++g) {
        const uint8_t* xg = fp8_base + (size_t)g * M * K;
        const uint8_t* sg = sc_base + (size_t)g * m_pad * K_blk_pad;
        for (int m0 = 0; m0 < M; m0 += chunk) {
            int sub = (M - m0 < chunk) ? (M - m0) : chunk;
            half* yg = reinterpret_cast<half*>(y_f16) + ((size_t)m0 * G + g) * N;
            cublaslt_mxfp8_gemm_f16_ext_ldc(
                xg + (size_t)m0 * K,
                sg + (size_t)m0 * K_blk_pad,
                (const uint8_t*)w_fp8_arr[g],
                (const uint8_t*)w_sc_swz_arr[g],
                yg, sub, K, N, G * N, 0, stream
            );
        }
    }
}

void rad_cuda_janght_affine_to_int4_g32_swz(
    const void* weight,
    const void* scales,
    const void* biases,
    void* w_i4,
    void* s_i4,
    void* d_row_err_l2,
    void* d_row_w_l2,
    int N,
    int K,
    int bits,
    cudaStream_t stream
) {
    if (bits == 8) {
        k_affine_to_int4_g32_swz<8><<<N, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (uint32_t*)w_i4, (half*)s_i4, (half*)d_row_err_l2, (half*)d_row_w_l2, N, K
        );
    } else {
        k_affine_to_int4_g32_swz<6><<<N, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (uint32_t*)w_i4, (half*)s_i4, (half*)d_row_err_l2, (half*)d_row_w_l2, N, K
        );
    }
}

void rad_cuda_janght_wo_ab_i4_f16(
    const void* x_f16,
    const void* const* woa_w_i4_arr,
    const void* const* woa_s_i4_arr,
    const void* const* woa_r_i4_arr,
    const void* wob_w_i4,
    const void* wob_s_i4,
    const void* wob_r_i4,
    void* y_f16,
    int M,
    int G,
    int K_a,
    int N_a,
    int N_b,
    cudaStream_t stream
) {
    if (M <= 0 || M > 32 || G <= 0 || G > 8) return;
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    launch_quant_i8_eo_f16((const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, M * G, K_a, stream);
    PtrArr8 ptrs{};
    for (int g = 0; g < G; ++g) {
        ptrs.w[g] = woa_w_i4_arr[g];
        ptrs.s[g] = woa_s_i4_arr[g];
        ptrs.r[g] = woa_r_i4_arr[g];
    }
    dim3 tgrid((N_a + 31) / 32, G);
    if (M <= 8 && (N_a & 31) == 0) {
        k_int4_g32_tc_group_f16<1, 1, 4, 1, false, true, true><<<tgrid, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, nullptr, M, G, N_a, K_a,
            sb.d_x_i8_b, sb.d_x_i8_sc_b, sb.d_x_sum8_b
        );
    } else if (M <= 8) {
        k_int4_g32_tc_group_f16<1, 1, 4, 1, false, true, true><<<tgrid, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, nullptr, M, G, N_a, K_a,
            sb.d_x_i8_b, sb.d_x_i8_sc_b, sb.d_x_sum8_b
        );
    } else if (M <= 16) {
        k_int4_g32_tc_group_f16<1, 1, 4, 1, false, true, false><<<tgrid, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, nullptr, M, G, N_a, K_a,
            sb.d_x_i8_b, sb.d_x_i8_sc_b, sb.d_x_sum8_b
        );
    } else {
        k_int4_g32_tc_group_f16<2, 1, 4, 1, false, true, false><<<tgrid, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, nullptr, M, G, N_a, K_a,
            sb.d_x_i8_b, sb.d_x_i8_sc_b, sb.d_x_sum8_b
        );
    }
    dispatch_int4_g32_tc_dense(
        sb.d_x_i8_b, sb.d_x_i8_sc_b, sb.d_x_sum8_b,
        (const uint32_t*)wob_w_i4, (const uint8_t*)wob_s_i4, (const float*)wob_r_i4,
        nullptr, (half*)y_f16, M, G * N_a, N_b, 0, 0.0f, false, nullptr, stream
    );
}

void rad_cuda_janght_int4_tc_head_f16(
    const void* x_f16,
    const void* w_i4,
    const void* s_i4,
    void* y_f16,
    int M,
    int K,
    int N,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return;
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    int grid = (N + 63) / 64;
    for (int m0 = 0; m0 < M; m0 += 32) {
        int sub = (M - m0 < 32) ? (M - m0) : 32;
        const half* xm = (const half*)x_f16 + (size_t)m0 * K;
        half* ym = (half*)y_f16 + (size_t)m0 * N;
        launch_quant_i8_eo_f16(xm, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, sub, K, stream);
        if (sub <= 8) {
            k_int4_g32_tc_m16n8k32_f16<1, 1, true, 4, 2, false, true, false><<<grid, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w_i4, (const half*)s_i4, nullptr, nullptr, ym, sub, N, K, 0, 0.0f, nullptr
            );
        } else if (sub <= 16) {
            k_int4_g32_tc_m16n8k32_f16<1, 1, true, 4, 2, false, false, false><<<grid, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w_i4, (const half*)s_i4, nullptr, nullptr, ym, sub, N, K, 0, 0.0f, nullptr
            );
        } else {
            k_int4_g32_tc_m16n8k32_f16<2, 1, true, 4, 2, false, false, false><<<grid, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w_i4, (const half*)s_i4, nullptr, nullptr, ym, sub, N, K, 0, 0.0f, nullptr
            );
        }
    }
}

void rad_cuda_janght_get_i8_ptrs(
    cudaStream_t target_stream,
    int8_t** x_i8,
    float** x_sc,
    int32_t** x_sum8
) {
    CublasLtStreamBuf& sb = *get_lt_slot(target_stream).second;
    *x_i8 = sb.d_x_i8;
    *x_sc = sb.d_x_i8_sc;
    *x_sum8 = sb.d_x_sum8;
}

void rad_cuda_rms_norm_bf16w_i8_f16(
    const void* x_f16,
    const void* w_bf16,
    void* y_f16,
    int M,
    int K,
    float eps,
    cudaStream_t stream
) {
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    k_rms_norm_bf16w_i8_f16<<<M, 256, 0, stream>>>(
        (const half*)x_f16, (const __nv_bfloat16*)w_bf16, (half*)y_f16,
        sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, K, eps
    );
}

void rad_cuda_janght_mxfp8_dual_swiglu_prequant_i8_f16(
    const void* wg_i4,
    const void* sg_i4,
    const void* rg_i4,
    const void* wu_i4,
    const void* su_i4,
    const void* ru_i4,
    void* y_out_f16,
    int M,
    int K,
    int N,
    float swiglu_lim,
    cudaStream_t stream
) {
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    int grid8 = (N + 7) / 8;
    int grid16 = (N + 15) / 16;
    bool nt2_ok = ((N & 15) == 0) && (N >= 1152);
    if (M <= 8) {
        k_int4_g32_tc_fused_gu_swiglu_f16<1, true, 1><<<grid8, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)wg_i4, (const uint8_t*)sg_i4, (const float*)rg_i4,
            (const uint32_t*)wu_i4, (const uint8_t*)su_i4, (const float*)ru_i4,
            (half*)y_out_f16, M, N, K, swiglu_lim
        );
    } else if (M <= 16) {
        k_int4_g32_tc_fused_gu_swiglu_f16<1, false, 1><<<grid8, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)wg_i4, (const uint8_t*)sg_i4, (const float*)rg_i4,
            (const uint32_t*)wu_i4, (const uint8_t*)su_i4, (const float*)ru_i4,
            (half*)y_out_f16, M, N, K, swiglu_lim
        );
    } else if (nt2_ok) {
        k_int4_g32_tc_fused_gu_swiglu_f16<2, false, 2><<<grid16, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)wg_i4, (const uint8_t*)sg_i4, (const float*)rg_i4,
            (const uint32_t*)wu_i4, (const uint8_t*)su_i4, (const float*)ru_i4,
            (half*)y_out_f16, M, N, K, swiglu_lim
        );
    } else {
        k_int4_g32_tc_fused_gu_swiglu_f16<2, false, 1><<<grid8, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)wg_i4, (const uint8_t*)sg_i4, (const float*)rg_i4,
            (const uint32_t*)wu_i4, (const uint8_t*)su_i4, (const float*)ru_i4,
            (half*)y_out_f16, M, N, K, swiglu_lim
        );
    }
}

void rad_cuda_janght_mxfp8_dual_proj_prequant_i8_f16(
    const void* w1_i4,
    const void* s1_i4,
    const void* r1_i4,
    void* y1_f16,
    int N1,
    const void* w2_i4,
    const void* s2_i4,
    const void* r2_i4,
    void* y2_f16,
    int N2,
    int M,
    int K,
    cudaStream_t stream
) {
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    int grid8 = (N1 + N2) >> 3;
    int grid16 = (N1 + N2 + 15) >> 4;
    bool nt2_ok = ((N1 & 15) == 0) && ((N2 & 15) == 0);
    if (M <= 8) {
        k_int4_g32_tc_dual_f16<1, true, 1><<<grid8, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)w1_i4, (const uint8_t*)s1_i4, (const float*)r1_i4, (half*)y1_f16, N1,
            (const uint32_t*)w2_i4, (const uint8_t*)s2_i4, (const float*)r2_i4, (half*)y2_f16, N2,
            M, K
        );
    } else if (M <= 16) {
        k_int4_g32_tc_dual_f16<1, false, 1><<<grid8, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)w1_i4, (const uint8_t*)s1_i4, (const float*)r1_i4, (half*)y1_f16, N1,
            (const uint32_t*)w2_i4, (const uint8_t*)s2_i4, (const float*)r2_i4, (half*)y2_f16, N2,
            M, K
        );
    } else if (nt2_ok) {
        k_int4_g32_tc_dual_f16<2, false, 2><<<grid16, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)w1_i4, (const uint8_t*)s1_i4, (const float*)r1_i4, (half*)y1_f16, N1,
            (const uint32_t*)w2_i4, (const uint8_t*)s2_i4, (const float*)r2_i4, (half*)y2_f16, N2,
            M, K
        );
    } else {
        k_int4_g32_tc_dual_f16<2, false, 1><<<grid8, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)w1_i4, (const uint8_t*)s1_i4, (const float*)r1_i4, (half*)y1_f16, N1,
            (const uint32_t*)w2_i4, (const uint8_t*)s2_i4, (const float*)r2_i4, (half*)y2_f16, N2,
            M, K
        );
    }
}

void rad_cuda_janght_mxfp8_gemm_prequant_i8_f16(
    const void* w_i4,
    const void* s_i4,
    const void* r_i4,
    const void* gate_in,
    void* y_f16,
    int M,
    int K,
    int N,
    int add_to_y,
    float swiglu_lim,
    cudaStream_t stream
) {
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    dispatch_int4_g32_tc_dense(
        sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
        (const uint32_t*)w_i4, (const uint8_t*)s_i4, (const float*)r_i4,
        (const half*)gate_in, (half*)y_f16, M, K, N, add_to_y, swiglu_lim, false, nullptr, stream
    );
}

void rad_cuda_janght_wq_b_rope_prequant_i8_f16(
    const void* w_i4,
    const void* s_i4,
    const void* r_i4,
    void* y_f16,
    int M,
    int K,
    int N,
    int start_pos,
    const int* d_start_pos,
    const int* d_pos,
    int rope_dim,
    float rope_theta,
    int rope_orig,
    float rope_sign,
    cudaStream_t stream
) {
    if (M <= 0 || M > 32) return;
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    k_precompute_yarn_rope_cs<<<M, 32, 0, stream>>>(
        M, start_pos, d_start_pos, d_pos, rope_dim, rope_theta, rope_orig, rope_sign, sb.d_rope_cs
    );
    dispatch_int4_g32_tc_dense(
        sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
        (const uint32_t*)w_i4, (const uint8_t*)s_i4, (const float*)r_i4,
        nullptr, (half*)y_f16, M, K, N, 0, 0.0f, true, sb.d_rope_cs, stream
    );
}

void rad_cuda_janght_affine_cert_head_p1_f16(
    const void* weight,
    const void* scales,
    const void* biases,
    const void* w_i4,
    const void* s_i4,
    const void* x_f16,
    void* logits_f16,
    void* d_lb,
    int M,
    int N,
    int K,
    int bits,
    cudaStream_t stream
) {
    (void)logits_f16;
    if (M <= 0 || M > 32 || N <= 0) return;
    CertHeadScratch& scr = get_cert_head_scratch();
    scr.ensure_logits((size_t)M * (size_t)N);
    k_cert_head_zero_init<<<1, 256, 0, stream>>>(scr.d_x_sq, scr.d_dx_sq, scr.d_cand_cnt, scr.d_union_cnt, scr.d_row_done, M);
    int tot_warps = M * (K >> 5);
    if (tot_warps <= 256) {
        k_quant_f16_to_i8_eo_g32_norms<<<tot_warps, 32, 0, stream>>>(
            (const half*)x_f16, scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, scr.d_x_sq, scr.d_dx_sq, M, K
        );
    } else {
        k_quant_f16_to_i8_eo_g32_norms<<<(tot_warps + 7) / 8, 256, 0, stream>>>(
            (const half*)x_f16, scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, scr.d_x_sq, scr.d_dx_sq, M, K
        );
    }
    int grid64 = (N + 63) / 64;
    half* y_alias = reinterpret_cast<half*>(scr.d_logits_f32);
    if (M <= 8) {
        k_int4_g32_tc_m16n8k32_f16<1, 1, true, 4, 2, false, true, false, true><<<grid64, 128, 0, stream>>>(
            scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8,
            (const uint32_t*)w_i4, (const half*)s_i4, nullptr, nullptr, y_alias, M, N, K, 0, 0.0f, nullptr
        );
    } else if (M <= 16) {
        k_int4_g32_tc_m16n8k32_f16<1, 1, true, 4, 2, false, false, false, true><<<grid64, 128, 0, stream>>>(
            scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8,
            (const uint32_t*)w_i4, (const half*)s_i4, nullptr, nullptr, y_alias, M, N, K, 0, 0.0f, nullptr
        );
    } else {
        k_int4_g32_tc_m16n8k32_f16<2, 1, true, 4, 2, false, false, false, true><<<grid64, 128, 0, stream>>>(
            scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8,
            (const uint32_t*)w_i4, (const half*)s_i4, nullptr, nullptr, y_alias, M, N, K, 0, 0.0f, nullptr
        );
    }
    int seed_p = (N >= 8192 && M <= 16) ? 8 : 1;
    if (bits == 8) {
        k_cert_head_seed_lb_f32<8><<<dim3(M, seed_p), 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, scr.d_logits_f32, scr.d_x_sq, scr.d_dx_sq,
            scr.d_x_l2, scr.d_dx_l2, (float*)d_lb, scr.d_seed_id,
            scr.d_part_v, scr.d_part_i, scr.d_row_done, M, N, K
        );
    } else {
        k_cert_head_seed_lb_f32<6><<<dim3(M, seed_p), 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, scr.d_logits_f32, scr.d_x_sq, scr.d_dx_sq,
            scr.d_x_l2, scr.d_dx_l2, (float*)d_lb, scr.d_seed_id,
            scr.d_part_v, scr.d_part_i, scr.d_row_done, M, N, K
        );
    }
}

void rad_cuda_janght_affine_cert_head_p2_f16(
    const void* weight,
    const void* scales,
    const void* biases,
    const void* row_err_l2,
    const void* row_w_l2,
    const void* x_f16,
    void* logits_f16,
    const void* d_lb,
    const void* d_lb_peer,
    int M,
    int N,
    int K,
    int bits,
    cudaStream_t stream
) {
    (void)logits_f16;
    if (M <= 0 || M > 32 || N <= 0) return;
    CertHeadScratch& scr = get_cert_head_scratch();
    k_cert_head_filter_union_f32<<<128, 256, 0, stream>>>(
        scr.d_logits_f32, (const uint4*)row_err_l2, (const uint4*)row_w_l2,
        scr.d_x_l2, scr.d_dx_l2, (const float*)d_lb, (const float*)d_lb_peer,
        scr.d_seed_id, scr.d_union_cnt, scr.d_union_ids, scr.d_union_mask, M, N
    );
    if (bits == 8) {
        k_cert_head_rescore_union_f32<8><<<384, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, scr.d_logits_f32, scr.d_union_cnt, scr.d_union_ids, scr.d_union_mask, M, N, K
        );
    } else {
        k_cert_head_rescore_union_f32<6><<<384, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, scr.d_logits_f32, scr.d_union_cnt, scr.d_union_ids, scr.d_union_mask, M, N, K
        );
    }
}

void rad_cuda_janght_cert_head_argmax_f32(
    void* best_val,
    void* best_id,
    int M,
    int N,
    cudaStream_t stream
) {
    if (M <= 0 || M > 32 || N <= 0) return;
    CertHeadScratch& scr = get_cert_head_scratch();
    k_cert_head_argmax_f32<<<M, 256, 0, stream>>>(
        scr.d_logits_f32, scr.d_seed_id, scr.d_union_cnt, scr.d_union_ids, scr.d_union_mask,
        (float*)best_val, (int32_t*)best_id, M, N
    );
}

int rad_cuda_janght_cert_head_last_union_cnt() {
    CertHeadScratch& scr = get_cert_head_scratch();
    int cnt = 0;
    if (scr.d_union_cnt) {
        cudaMemcpy(&cnt, scr.d_union_cnt, sizeof(int), cudaMemcpyDeviceToHost);
    }
    return cnt;
}

void rad_cuda_janght_mxfp8_swz_n8k64_repack(
    const void* w_raw,
    const void* s_raw,
    void* w_swz,
    void* s_swz,
    int N,
    int K,
    cudaStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 7) != 0 || (K & 63) != 0) return;
    int total_tiles = (N >> 3) * (K >> 6);
    k_mxfp8_swz_n8k64_repack<<<(total_tiles + 7) / 8, 256, 0, stream>>>(
        (const uint8_t*)w_raw, (const uint8_t*)s_raw, (uint8_t*)w_swz, (uint8_t*)s_swz, N, K
    );
}

void rad_cuda_janght_mxfp8_swz_gemm_f16(
    const void* x_f16,
    const void* w_swz,
    const void* s_swz,
    const void* gate_in,
    void* y_f16,
    int M,
    int K,
    int N,
    int add_to_y,
    float swiglu_lim,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (N & 7) != 0 || (K & 63) != 0) return;
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    int K_blk = K >> 5;
    for (int m0 = 0; m0 < M; m0 += 32) {
        int sub = (M - m0 < 32) ? (M - m0) : 32;
        const half* xm = (const half*)x_f16 + (size_t)m0 * K;
        const half* gm = gate_in ? ((const half*)gate_in + (size_t)m0 * N) : nullptr;
        half* ym = (half*)y_f16 + (size_t)m0 * N;
        int tot_blks = sub * K_blk;
        k_quant_f16_to_mxfp8_row<<<(tot_blks + 63) / 64, 256, 0, stream>>>(
            xm, sb.d_x_fp8, sb.d_x_i8_sc, sub, K
        );
        dispatch_mxfp8_swz_tc_dense(
            sb.d_x_fp8, sb.d_x_i8_sc, (const uint8_t*)w_swz, (const uint8_t*)s_swz,
            gm, ym, sub, K, N, add_to_y, swiglu_lim, stream
        );
    }
}

void rad_cuda_janght_mxfp8_swz_dual_swiglu_f16(
    const void* x_f16,
    const void* wg_swz,
    const void* sg_swz,
    const void* wu_swz,
    const void* su_swz,
    void* y_out_f16,
    int M,
    int K,
    int N,
    float swiglu_lim,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (N & 7) != 0 || (K & 63) != 0) return;
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    int K_blk = K >> 5;
    int grid = (N + 7) / 8;
    for (int m0 = 0; m0 < M; m0 += 32) {
        int sub = (M - m0 < 32) ? (M - m0) : 32;
        const half* xm = (const half*)x_f16 + (size_t)m0 * K;
        half* ym = (half*)y_out_f16 + (size_t)m0 * N;
        int tot_blks = sub * K_blk;
        k_quant_f16_to_mxfp8_row<<<(tot_blks + 63) / 64, 256, 0, stream>>>(
            xm, sb.d_x_fp8, sb.d_x_i8_sc, sub, K
        );
        if (sub <= 8) {
            k_mxfp8_swz_tc_fused_gu_swiglu_f16<1, true><<<grid, 128, 0, stream>>>(
                sb.d_x_fp8, sb.d_x_i8_sc, (const uint8_t*)wg_swz, (const uint8_t*)sg_swz,
                (const uint8_t*)wu_swz, (const uint8_t*)su_swz, ym, sub, N, K, swiglu_lim
            );
        } else if (sub <= 16) {
            k_mxfp8_swz_tc_fused_gu_swiglu_f16<1, false><<<grid, 128, 0, stream>>>(
                sb.d_x_fp8, sb.d_x_i8_sc, (const uint8_t*)wg_swz, (const uint8_t*)sg_swz,
                (const uint8_t*)wu_swz, (const uint8_t*)su_swz, ym, sub, N, K, swiglu_lim
            );
        } else {
            k_mxfp8_swz_tc_fused_gu_swiglu_f16<2, false><<<grid, 128, 0, stream>>>(
                sb.d_x_fp8, sb.d_x_i8_sc, (const uint8_t*)wg_swz, (const uint8_t*)sg_swz,
                (const uint8_t*)wu_swz, (const uint8_t*)su_swz, ym, sub, N, K, swiglu_lim
            );
        }
    }
}

void rad_cuda_janght_mxfp8_swz_wo_ab_f16(
    const void* x_f16,
    const void* const* woa_w_swz_arr,
    const void* const* woa_s_swz_arr,
    const void* wob_w_swz,
    const void* wob_s_swz,
    void* y_f16,
    int M,
    int G,
    int K_a,
    int N_a,
    int N_b,
    cudaStream_t stream
) {
    if (M <= 0 || G <= 0 || G > 8 || (K_a & 63) != 0 || (N_a & 31) != 0 || ((G * N_a) & 63) != 0 || (N_b & 7) != 0) return;
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    PtrArr8 ptrs{};
    for (int g = 0; g < G; ++g) {
        ptrs.w[g] = woa_w_swz_arr[g];
        ptrs.s[g] = woa_s_swz_arr[g];
    }
    int K_blk_a = K_a >> 5;
    dim3 tgrid((N_a + 31) / 32, G);
    uint8_t* mid_fp8 = reinterpret_cast<uint8_t*>(sb.d_x_i8_b);
    float* mid_sc = sb.d_x_i8_sc_b;
    for (int m0 = 0; m0 < M; m0 += 32) {
        int sub = (M - m0 < 32) ? (M - m0) : 32;
        const half* xm = (const half*)x_f16 + (size_t)m0 * G * K_a;
        half* ym = (half*)y_f16 + (size_t)m0 * N_b;
        int tot_blks = sub * G * K_blk_a;
        k_quant_f16_to_mxfp8_row<<<(tot_blks + 63) / 64, 256, 0, stream>>>(
            xm, sb.d_x_fp8, sb.d_x_i8_sc, sub * G, K_a
        );
        if (sub <= 8) {
            k_mxfp8_swz_tc_group_to_fp8<1, true><<<tgrid, 128, 0, stream>>>(
                sb.d_x_fp8, sb.d_x_i8_sc, ptrs, mid_fp8, mid_sc, sub, G, N_a, K_a
            );
        } else if (sub <= 16) {
            k_mxfp8_swz_tc_group_to_fp8<1, false><<<tgrid, 128, 0, stream>>>(
                sb.d_x_fp8, sb.d_x_i8_sc, ptrs, mid_fp8, mid_sc, sub, G, N_a, K_a
            );
        } else {
            k_mxfp8_swz_tc_group_to_fp8<2, false><<<tgrid, 128, 0, stream>>>(
                sb.d_x_fp8, sb.d_x_i8_sc, ptrs, mid_fp8, mid_sc, sub, G, N_a, K_a
            );
        }
        dispatch_mxfp8_swz_tc_dense(
            mid_fp8, mid_sc, (const uint8_t*)wob_w_swz, (const uint8_t*)wob_s_swz,
            nullptr, ym, sub, G * N_a, N_b, 0, 0.0f, stream
        );
    }
}

}
