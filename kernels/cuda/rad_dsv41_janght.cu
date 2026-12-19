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
__global__ void __launch_bounds__(256, MAX_M <= 8 ? 4 : 2) k_affine_lm_head_f16(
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

    __shared__ alignas(16) float4 s_xf[MAX_M][4][32];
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
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K + k0 + c8 * 8));
            float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            float2 a2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
            float2 a3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
            s_xf[m][h_idx * 2 + 0][lane_dst] = make_float4(a0.x, a0.y, a1.x, a1.y);
            s_xf[m][h_idx * 2 + 1][lane_dst] = make_float4(a2.x, a2.y, a3.x, a3.y);
        }
        __syncthreads();

        if (row < N) {
            int g_abs = (k0 >> 6) + g_in_tile;
            float s = __bfloat162float(__ldg(scr + g_abs));
            float b = __bfloat162float(__ldg(bir + g_abs));
            float qv[16];
            if constexpr (BITS == 8) {
                const uint4* wp4 = reinterpret_cast<const uint4*>(wr + (k0 >> 2));
                uint4 v = ld_s_u4(wp4 + lane);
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

__global__ void __launch_bounds__(256, 4) k_dspark_extract_top512_f16(
    const half* __restrict__ logits,
    int32_t* __restrict__ cand_ids,
    int M,
    int N
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const half* row = logits + (size_t)m * N;
    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    for (int v = tid; v < N; v += 256) {
        float val = __half2float(__ldg(row + v));
        if (val > v3) {
            if (val > v1) {
                if (val > v0) {
                    v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = val; i0 = v;
                } else {
                    v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = val; i1 = v;
                }
            } else if (val > v2) {
                v3 = v2; i3 = i2; v2 = val; i2 = v;
            } else {
                v3 = val; i3 = v;
            }
        }
    }
    int32_t* dst = cand_ids + (size_t)m * 1024;
    dst[tid * 4 + 0] = i0;
    dst[tid * 4 + 1] = i1;
    dst[tid * 4 + 2] = i2;
    dst[tid * 4 + 3] = i3;
}

template <int BITS>
__global__ void __launch_bounds__(128, 4) k_dspark_rescore_affine_f16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const half* __restrict__ x,
    const int32_t* __restrict__ cand_ids,
    float* __restrict__ cand_scores,
    int M,
    int N,
    int K
) {
    int m = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ci = blockIdx.x * 4 + warp;
    if (m >= M || ci >= 1024) return;
    int row = __ldg(cand_ids + (size_t)m * 1024 + ci);
    if (row < 0 || row >= N) {
        if (lane == 0) cand_scores[(size_t)m * 1024 + ci] = -1e30f;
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
        const uint4* xp4 = reinterpret_cast<const uint4*>(xm + k0 + lane * 16);
        uint4 x0 = __ldg(xp4 + 0);
        uint4 x1 = __ldg(xp4 + 1);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&x0.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&x0.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&x0.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&x0.w));
        float2 f4 = __half22float2(*reinterpret_cast<const half2*>(&x1.x));
        float2 f5 = __half22float2(*reinterpret_cast<const half2*>(&x1.y));
        float2 f6 = __half22float2(*reinterpret_cast<const half2*>(&x1.z));
        float2 f7 = __half22float2(*reinterpret_cast<const half2*>(&x1.w));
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
    if (lane == 0) cand_scores[(size_t)m * 1024 + ci] = acc;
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
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= M_pad * K_blk_pad) return;
    int r = warp_id / K_blk_pad;
    int kb = warp_id - r * K_blk_pad;
    if (r >= M || kb >= K_blk) {
        if (lane == 0) out_sc_swz[swz128x4_off(r, kb, K_blk_pad)] = 127u;
        return;
    }
    size_t off = (size_t)r * K + (size_t)kb * 32 + lane;
    float v = __half2float(x[off]);
    float amax = warp_max(fabsf(v));
    uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    float inv_sc = __uint_as_float((uint32_t)(254u - sc_u8) << 23);
    __nv_fp8_e4m3 q8(fminf(fmaxf(v * inv_sc, -448.0f), 448.0f));
    out_fp8[off] = *reinterpret_cast<const uint8_t*>(&q8);
    if (lane == 0) out_sc_swz[swz128x4_off(r, kb, K_blk_pad)] = sc_u8;
}

__global__ void __launch_bounds__(256, 4) k_mxfp8_to_int4_g32_swz(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_sc,
    uint32_t* __restrict__ w_i4,
    half* __restrict__ s_i4,
    int N,
    int K
) {
    int K_blk = K >> 5;
    size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * K_blk;
    if (blk >= tot) return;
    int r = (int)(blk / K_blk);
    int kb = (int)(blk - (size_t)r * K_blk);
    float msc = ue8m0_f32(w_sc[(size_t)r * K_blk + kb]);
    const uint8_t* wp = w_fp8 + (size_t)r * K + (size_t)kb * 32;
    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        __nv_fp8_e4m3 q8;
        memcpy(&q8, wp + i, 1);
        float v = (float)q8 * msc;
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    float sc4 = (amax > 1e-12f) ? (amax / 7.0f) : 0.0f;
    float inv4 = (sc4 > 0.0f) ? (1.0f / sc4) : 0.0f;
    bool swz = ((N & 7) == 0 && (K & 127) == 0);
    if (swz) {
        int K_tile = K_blk >> 2;
        int tile_n = r >> 3;
        int g = r & 7;
        int kt = kb >> 2;
        int s = kb & 3;
        size_t tidx = (size_t)tile_n * K_tile + kt;
        s_i4[tidx * 32 + (g >> 1) * 8 + s * 2 + (g & 1)] = __float2half(sc4);
#pragma unroll
        for (int wj = 0; wj < 4; ++wj) {
            uint32_t word = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                int k_even = (wj * 4 + b) * 2;
                int k_odd = k_even + 1;
                int qe = (int)rintf(fminf(fmaxf(vals[k_even] * inv4, -7.0f), 7.0f)) + 8;
                int qo = (int)rintf(fminf(fmaxf(vals[k_odd] * inv4, -7.0f), 7.0f)) + 8;
                word |= ((uint32_t)(qe & 15) | ((uint32_t)(qo & 15) << 4)) << (b * 8);
            }
            w_i4[(tidx * 32 + g * 4 + wj) * 4 + s] = word;
        }
    } else {
        s_i4[(size_t)r * K_blk + kb] = __float2half(sc4);
        uint32_t* dst = w_i4 + (size_t)r * (K >> 3) + (size_t)kb * 4;
#pragma unroll
        for (int wj = 0; wj < 4; ++wj) {
            uint32_t word = 0u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                int k_even = (wj * 4 + b) * 2;
                int k_odd = k_even + 1;
                int qe = (int)rintf(fminf(fmaxf(vals[k_even] * inv4, -7.0f), 7.0f)) + 8;
                int qo = (int)rintf(fminf(fmaxf(vals[k_odd] * inv4, -7.0f), 7.0f)) + 8;
                word |= ((uint32_t)(qe & 15) | ((uint32_t)(qo & 15) << 4)) << (b * 8);
            }
            dst[wj] = word;
        }
    }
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
    const half* __restrict__ s_i4,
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
    const half* sr = s_i4 + (size_t)row * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        uint4 wv = ld_s_u4(wr + kb * 4);
        float ws = __half2float(__ldg(sr + kb));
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
    half* d_swiglu_tmp = nullptr;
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
    size_t scap = 4096ULL * 2304ULL;
    cudaMalloc(&s.d_swiglu_tmp, scap * sizeof(half));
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
    int tot_warps = M_pad * K_blk_pad;
    k_quant_f16_to_mxfp8_128x4<<<(tot_warps + 7) / 8, 256, 0, stream>>>(
        x, sb.d_x_fp8, sb.d_x_sc, M, K, M_pad, K_blk, K_blk_pad
    );

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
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
        bool have_algo = false;
        {
            std::lock_guard<std::mutex> lk(ctx.mu);
            auto it = ctx.algo_cache.find(akey);
            if (it != ctx.algo_cache.end()) {
                algo = it->second;
                have_algo = true;
            }
        }
        if (!have_algo) {
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &sb.ws_bytes, sizeof(sb.ws_bytes));
            cublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            if (cublasLtMatmulAlgoGetHeuristic(ctx.handle, op, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned) != CUBLAS_STATUS_SUCCESS || returned == 0) {
                break;
            }
            algo = res.algo;
            std::lock_guard<std::mutex> lk(ctx.mu);
            ctx.algo_cache[akey] = algo;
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
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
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

struct PtrArr8 {
    const void* w[8];
    const void* s[8];
};

template <int MAX_M, int NW, bool KEEP_L2>
__global__ void __launch_bounds__(NW * 32, 4) k_int4_g32_dp4a_f16_l2(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ w_i4,
    const half* __restrict__ s_i4,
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
    const half* sr = s_i4 + (size_t)row * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        uint4 wv = KEEP_L2 ? __ldg(reinterpret_cast<const uint4*>(wr + kb * 4)) : ld_s_u4(wr + kb * 4);
        float ws = __half2float(__ldg(sr + kb));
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

template <int M_TILES, int N_WARPS, int N_TILES>
__global__ void __launch_bounds__(N_WARPS * 32, (M_TILES == 1) ? ((N_WARPS == 1) ? 16 : ((N_WARPS == 2) ? 12 : 6)) : ((N_WARPS == 1) ? 12 : ((N_WARPS == 2) ? 8 : 4)))
k_int4_g32_tc_m16n8k32_f16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ w_i4,
    const half* __restrict__ s_i4,
    const half* __restrict__ gate_in,
    half* __restrict__ y,
    int M,
    int N,
    int K,
    int add_to_y,
    float swiglu_lim
) {
    constexpr int ROWS_CTA = N_WARPS * N_TILES * 8;
    constexpr bool USE_SMEM_X = (N_WARPS >= 4);
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = blockIdx.x * ROWS_CTA + warp * (N_TILES * 8);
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

    float facc[N_TILES][M_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            facc[nt][mt][0] = 0.0f;
            facc[nt][mt][1] = 0.0f;
            facc[nt][mt][2] = 0.0f;
            facc[nt][mt][3] = 0.0f;
        }
    }

    __shared__ uint32_t s_x[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 32 : 1];
    __shared__ float s_xsc[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 4 : 1];
    __shared__ int32_t s_xs8[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 4 : 1];

    for (int kb = 0; kb < K_blk; kb += 4) {
        if constexpr (USE_SMEM_X) {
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
        int kt = kb >> 2;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            size_t tidx = (size_t)tile_n[nt] * K_tile + kt;
            uint4 wv = row_valid[nt] ? ld_s_u4(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
            bw[nt][0] = wv.x;
            bw[nt][1] = wv.y;
            bw[nt][2] = wv.z;
            bw[nt][3] = wv.w;
            uint4 sv = row_valid[nt] ? __ldg(reinterpret_cast<const uint4*>(s_i4 + tidx * 32) + t) : make_uint4(0u, 0u, 0u, 0u);
            float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
            float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
            float2 sf2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
            float2 sf3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
            swz_sc0[nt][0] = sf0.x; swz_sc1[nt][0] = sf0.y;
            swz_sc0[nt][1] = sf1.x; swz_sc1[nt][1] = sf1.y;
            swz_sc0[nt][2] = sf2.x; swz_sc1[nt][2] = sf2.y;
            swz_sc0[nt][3] = sf3.x; swz_sc1[nt][3] = sf3.y;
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
                    if (m1 < M) {
                        a1 = s_x[m1][s * 8 + t];
                        a3 = s_x[m1][s * 8 + 4 + t];
                        xsc1 = s_xsc[m1][s];
                        s81 = s_xs8[m1][s];
                    }
                } else {
                    if (m0 < M) {
                        size_t mb0 = (size_t)m0 * K_blk + kbs;
                        a0 = __ldg(x_u32 + mb0 * 8 + t);
                        a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                        xsc0 = __ldg(x_sc + mb0);
                        s80 = __ldg(x_sum8 + mb0);
                    }
                    if (m1 < M) {
                        size_t mb1 = (size_t)m1 * K_blk + kbs;
                        a1 = __ldg(x_u32 + mb1 * 8 + t);
                        a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                        xsc1 = __ldg(x_sc + mb1);
                        s81 = __ldg(x_sum8 + mb1);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0[nt], b1[nt]);
                    if (m0 < M) {
                        facc[nt][mt][0] = fmaf(wsc0[nt] * xsc0, (float)(d0 - s80), facc[nt][mt][0]);
                        facc[nt][mt][1] = fmaf(wsc1[nt] * xsc0, (float)(d1 - s80), facc[nt][mt][1]);
                    }
                    if (m1 < M) {
                        facc[nt][mt][2] = fmaf(wsc0[nt] * xsc1, (float)(d2 - s81), facc[nt][mt][2]);
                        facc[nt][mt][3] = fmaf(wsc1[nt] * xsc1, (float)(d3 - s81), facc[nt][mt][3]);
                    }
                }
            }
        }
        if constexpr (USE_SMEM_X) __syncthreads();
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

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int c0 = row_base + nt * 8 + 2 * t;
        int c1 = c0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            if (m0 < M) {
                if (c0 < N) store_val(m0, c0, facc[nt][mt][0]);
                if (c1 < N) store_val(m0, c1, facc[nt][mt][1]);
            }
            if (m1 < M) {
                if (c0 < N) store_val(m1, c0, facc[nt][mt][2]);
                if (c1 < N) store_val(m1, c1, facc[nt][mt][3]);
            }
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 6 : 4)
k_int4_g32_tc_fused_gu_swiglu_f16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ wg_i4,
    const half* __restrict__ sg_i4,
    const uint32_t* __restrict__ wu_i4,
    const half* __restrict__ su_i4,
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
    int tile_n = blockIdx.x;
    int row_base = tile_n * 8;
    if (row_base >= N) return;

    int K_blk = K >> 5;
    int K_tile = K_blk >> 2;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint4* wg_tile4 = reinterpret_cast<const uint4*>(wg_i4);
    const uint4* wu_tile4 = reinterpret_cast<const uint4*>(wu_i4);

    float fg[M_TILES][4];
    float fu[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        fg[mt][0] = 0.0f; fg[mt][1] = 0.0f; fg[mt][2] = 0.0f; fg[mt][3] = 0.0f;
        fu[mt][0] = 0.0f; fu[mt][1] = 0.0f; fu[mt][2] = 0.0f; fu[mt][3] = 0.0f;
    }

    for (int kt = sk; kt < K_tile; kt += 4) {
        int kb = kt << 2;
        size_t tidx = (size_t)tile_n * K_tile + kt;
        uint4 wvg = ld_s_u4(wg_tile4 + tidx * 32 + lane);
        uint4 wvu = ld_s_u4(wu_tile4 + tidx * 32 + lane);
        uint32_t bwg[4] = {wvg.x, wvg.y, wvg.z, wvg.w};
        uint32_t bwu[4] = {wvu.x, wvu.y, wvu.z, wvu.w};
        uint4 svg = __ldg(reinterpret_cast<const uint4*>(sg_i4 + tidx * 32) + t);
        uint4 svu = __ldg(reinterpret_cast<const uint4*>(su_i4 + tidx * 32) + t);
        float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&svg.x));
        float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&svg.y));
        float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&svg.z));
        float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&svg.w));
        float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&svu.x));
        float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&svu.y));
        float2 u2 = __half22float2(*reinterpret_cast<const half2*>(&svu.z));
        float2 u3 = __half22float2(*reinterpret_cast<const half2*>(&svu.w));
        float swg0[4] = {g0.x, g1.x, g2.x, g3.x};
        float swg1[4] = {g0.y, g1.y, g2.y, g3.y};
        float swu0[4] = {u0.x, u1.x, u2.x, u3.x};
        float swu1[4] = {u0.y, u1.y, u2.y, u3.y};

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int kbs = kb + s;
            uint32_t bg0 = bwg[s] & 0x0f0f0f0fu;
            uint32_t bg1 = (bwg[s] >> 4) & 0x0f0f0f0fu;
            uint32_t bu0 = bwu[s] & 0x0f0f0f0fu;
            uint32_t bu1 = (bwu[s] >> 4) & 0x0f0f0f0fu;
            float wg0 = swg0[s], wg1 = swg1[s];
            float wu0 = swu0[s], wu1 = swu1[s];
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
                if (m1 < M) {
                    size_t mb1 = (size_t)m1 * K_blk + kbs;
                    a1 = __ldg(x_u32 + mb1 * 8 + t);
                    a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                    s81 = __ldg(x_sum8 + mb1);
                }
                {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, bg0, bg1);
                    if (m0 < M) {
                        fg[mt][0] = fmaf(wg0 * xsc0, (float)(d0 - s80), fg[mt][0]);
                        fg[mt][1] = fmaf(wg1 * xsc0, (float)(d1 - s80), fg[mt][1]);
                    }
                    if (m1 < M) {
                        fg[mt][2] = fmaf(wg0 * xsc1, (float)(d2 - s81), fg[mt][2]);
                        fg[mt][3] = fmaf(wg1 * xsc1, (float)(d3 - s81), fg[mt][3]);
                    }
                }
                {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, bu0, bu1);
                    if (m0 < M) {
                        fu[mt][0] = fmaf(wu0 * xsc0, (float)(d0 - s80), fu[mt][0]);
                        fu[mt][1] = fmaf(wu1 * xsc0, (float)(d1 - s80), fu[mt][1]);
                    }
                    if (m1 < M) {
                        fu[mt][2] = fmaf(wu0 * xsc1, (float)(d2 - s81), fu[mt][2]);
                        fu[mt][3] = fmaf(wu1 * xsc1, (float)(d3 - s81), fu[mt][3]);
                    }
                }
            }
        }
    }

    __shared__ float s_g[4][16 * M_TILES][8];
    __shared__ float s_u[4][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        s_g[sk][m0][2 * t + 0] = fg[mt][0];
        s_g[sk][m0][2 * t + 1] = fg[mt][1];
        s_g[sk][m1][2 * t + 0] = fg[mt][2];
        s_g[sk][m1][2 * t + 1] = fg[mt][3];
        s_u[sk][m0][2 * t + 0] = fu[mt][0];
        s_u[sk][m0][2 * t + 1] = fu[mt][1];
        s_u[sk][m1][2 * t + 0] = fu[mt][2];
        s_u[sk][m1][2 * t + 1] = fu[mt][3];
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
                if (c0 < N) {
                    float gv = (s_g[0][m0][2 * t + 0] + s_g[1][m0][2 * t + 0]) + (s_g[2][m0][2 * t + 0] + s_g[3][m0][2 * t + 0]);
                    float uv = (s_u[0][m0][2 * t + 0] + s_u[1][m0][2 * t + 0]) + (s_u[2][m0][2 * t + 0] + s_u[3][m0][2 * t + 0]);
                    y_out[(size_t)m0 * N + c0] = __float2half(ds_swiglu(gv, uv, swiglu_lim));
                }
                if (c1 < N) {
                    float gv = (s_g[0][m0][2 * t + 1] + s_g[1][m0][2 * t + 1]) + (s_g[2][m0][2 * t + 1] + s_g[3][m0][2 * t + 1]);
                    float uv = (s_u[0][m0][2 * t + 1] + s_u[1][m0][2 * t + 1]) + (s_u[2][m0][2 * t + 1] + s_u[3][m0][2 * t + 1]);
                    y_out[(size_t)m0 * N + c1] = __float2half(ds_swiglu(gv, uv, swiglu_lim));
                }
            }
            if (m1 < M) {
                if (c0 < N) {
                    float gv = (s_g[0][m1][2 * t + 0] + s_g[1][m1][2 * t + 0]) + (s_g[2][m1][2 * t + 0] + s_g[3][m1][2 * t + 0]);
                    float uv = (s_u[0][m1][2 * t + 0] + s_u[1][m1][2 * t + 0]) + (s_u[2][m1][2 * t + 0] + s_u[3][m1][2 * t + 0]);
                    y_out[(size_t)m1 * N + c0] = __float2half(ds_swiglu(gv, uv, swiglu_lim));
                }
                if (c1 < N) {
                    float gv = (s_g[0][m1][2 * t + 1] + s_g[1][m1][2 * t + 1]) + (s_g[2][m1][2 * t + 1] + s_g[3][m1][2 * t + 1]);
                    float uv = (s_u[0][m1][2 * t + 1] + s_u[1][m1][2 * t + 1]) + (s_u[2][m1][2 * t + 1] + s_u[3][m1][2 * t + 1]);
                    y_out[(size_t)m1 * N + c1] = __float2half(ds_swiglu(gv, uv, swiglu_lim));
                }
            }
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 8 : 4)
k_int4_g32_tc_sk4_f16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ w_i4,
    const half* __restrict__ s_i4,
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
    int tile_n = blockIdx.x;
    int row_base = tile_n * 8;
    if (row_base >= N) return;

    int K_blk = K >> 5;
    int K_tile = K_blk >> 2;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint4* w_tile4 = reinterpret_cast<const uint4*>(w_i4);

    float facc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        facc[mt][0] = 0.0f; facc[mt][1] = 0.0f; facc[mt][2] = 0.0f; facc[mt][3] = 0.0f;
    }

    for (int kt = sk; kt < K_tile; kt += 4) {
        int kb = kt << 2;
        size_t tidx = (size_t)tile_n * K_tile + kt;
        uint4 wv = ld_s_u4(w_tile4 + tidx * 32 + lane);
        uint32_t bw[4] = {wv.x, wv.y, wv.z, wv.w};
        uint4 sv = __ldg(reinterpret_cast<const uint4*>(s_i4 + tidx * 32) + t);
        float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        float2 sf2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
        float2 sf3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
        float swz_sc0[4] = {sf0.x, sf1.x, sf2.x, sf3.x};
        float swz_sc1[4] = {sf0.y, sf1.y, sf2.y, sf3.y};

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int kbs = kb + s;
            uint32_t b0 = bw[s] & 0x0f0f0f0fu;
            uint32_t b1 = (bw[s] >> 4) & 0x0f0f0f0fu;
            float wsc0 = swz_sc0[s];
            float wsc1 = swz_sc1[s];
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
                if (m1 < M) {
                    size_t mb1 = (size_t)m1 * K_blk + kbs;
                    a1 = __ldg(x_u32 + mb1 * 8 + t);
                    a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                    s81 = __ldg(x_sum8 + mb1);
                }
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                if (m0 < M) {
                    facc[mt][0] = fmaf(wsc0 * xsc0, (float)(d0 - s80), facc[mt][0]);
                    facc[mt][1] = fmaf(wsc1 * xsc0, (float)(d1 - s80), facc[mt][1]);
                }
                if (m1 < M) {
                    facc[mt][2] = fmaf(wsc0 * xsc1, (float)(d2 - s81), facc[mt][2]);
                    facc[mt][3] = fmaf(wsc1 * xsc1, (float)(d3 - s81), facc[mt][3]);
                }
            }
        }
    }

    __shared__ float s_acc[4][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        s_acc[sk][m0][2 * t + 0] = facc[mt][0];
        s_acc[sk][m0][2 * t + 1] = facc[mt][1];
        s_acc[sk][m1][2 * t + 0] = facc[mt][2];
        s_acc[sk][m1][2 * t + 1] = facc[mt][3];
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
                if (c0 < N) {
                    float v = (s_acc[0][m0][2 * t + 0] + s_acc[1][m0][2 * t + 0]) + (s_acc[2][m0][2 * t + 0] + s_acc[3][m0][2 * t + 0]);
                    store_val(m0, c0, v);
                }
                if (c1 < N) {
                    float v = (s_acc[0][m0][2 * t + 1] + s_acc[1][m0][2 * t + 1]) + (s_acc[2][m0][2 * t + 1] + s_acc[3][m0][2 * t + 1]);
                    store_val(m0, c1, v);
                }
            }
            if (m1 < M) {
                if (c0 < N) {
                    float v = (s_acc[0][m1][2 * t + 0] + s_acc[1][m1][2 * t + 0]) + (s_acc[2][m1][2 * t + 0] + s_acc[3][m1][2 * t + 0]);
                    store_val(m1, c0, v);
                }
                if (c1 < N) {
                    float v = (s_acc[0][m1][2 * t + 1] + s_acc[1][m1][2 * t + 1]) + (s_acc[2][m1][2 * t + 1] + s_acc[3][m1][2 * t + 1]);
                    store_val(m1, c1, v);
                }
            }
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 8 : 4)
k_int4_g32_tc_dual_f16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ w1_i4,
    const half* __restrict__ s1_i4,
    half* __restrict__ y1,
    int N1,
    const uint32_t* __restrict__ w2_i4,
    const half* __restrict__ s2_i4,
    half* __restrict__ y2,
    int N2,
    int M,
    int K
) {
    int nt_g = blockIdx.x;
    int nt1 = N1 >> 3;
    bool is_first = (nt_g < nt1);
    int tile_n = is_first ? nt_g : (nt_g - nt1);
    int N = is_first ? N1 : N2;
    int row_base = tile_n * 8;
    if (row_base >= N) return;

    const uint4* w_tile4 = reinterpret_cast<const uint4*>(is_first ? w1_i4 : w2_i4);
    const half* s_i4 = is_first ? s1_i4 : s2_i4;
    half* y = is_first ? y1 : y2;

    int sk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int K_blk = K >> 5;
    int K_tile = K_blk >> 2;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);

    float facc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        facc[mt][0] = 0.0f; facc[mt][1] = 0.0f; facc[mt][2] = 0.0f; facc[mt][3] = 0.0f;
    }

    for (int kt = sk; kt < K_tile; kt += 4) {
        int kb = kt << 2;
        size_t tidx = (size_t)tile_n * K_tile + kt;
        uint4 wv = ld_s_u4(w_tile4 + tidx * 32 + lane);
        uint32_t bw[4] = {wv.x, wv.y, wv.z, wv.w};
        uint4 sv = __ldg(reinterpret_cast<const uint4*>(s_i4 + tidx * 32) + t);
        float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        float2 sf2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
        float2 sf3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
        float swz_sc0[4] = {sf0.x, sf1.x, sf2.x, sf3.x};
        float swz_sc1[4] = {sf0.y, sf1.y, sf2.y, sf3.y};

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int kbs = kb + s;
            uint32_t b0 = bw[s] & 0x0f0f0f0fu;
            uint32_t b1 = (bw[s] >> 4) & 0x0f0f0f0fu;
            float wsc0 = swz_sc0[s];
            float wsc1 = swz_sc1[s];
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
                if (m1 < M) {
                    size_t mb1 = (size_t)m1 * K_blk + kbs;
                    a1 = __ldg(x_u32 + mb1 * 8 + t);
                    a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                    s81 = __ldg(x_sum8 + mb1);
                }
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                if (m0 < M) {
                    facc[mt][0] = fmaf(wsc0 * xsc0, (float)(d0 - s80), facc[mt][0]);
                    facc[mt][1] = fmaf(wsc1 * xsc0, (float)(d1 - s80), facc[mt][1]);
                }
                if (m1 < M) {
                    facc[mt][2] = fmaf(wsc0 * xsc1, (float)(d2 - s81), facc[mt][2]);
                    facc[mt][3] = fmaf(wsc1 * xsc1, (float)(d3 - s81), facc[mt][3]);
                }
            }
        }
    }

    __shared__ float s_acc[4][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        s_acc[sk][m0][2 * t + 0] = facc[mt][0];
        s_acc[sk][m0][2 * t + 1] = facc[mt][1];
        s_acc[sk][m1][2 * t + 0] = facc[mt][2];
        s_acc[sk][m1][2 * t + 1] = facc[mt][3];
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
                if (c0 < N) y[(size_t)m0 * N + c0] = __float2half((s_acc[0][m0][2 * t + 0] + s_acc[1][m0][2 * t + 0]) + (s_acc[2][m0][2 * t + 0] + s_acc[3][m0][2 * t + 0]));
                if (c1 < N) y[(size_t)m0 * N + c1] = __float2half((s_acc[0][m0][2 * t + 1] + s_acc[1][m0][2 * t + 1]) + (s_acc[2][m0][2 * t + 1] + s_acc[3][m0][2 * t + 1]));
            }
            if (m1 < M) {
                if (c0 < N) y[(size_t)m1 * N + c0] = __float2half((s_acc[0][m1][2 * t + 0] + s_acc[1][m1][2 * t + 0]) + (s_acc[2][m1][2 * t + 0] + s_acc[3][m1][2 * t + 0]));
                if (c1 < N) y[(size_t)m1 * N + c1] = __float2half((s_acc[0][m1][2 * t + 1] + s_acc[1][m1][2 * t + 1]) + (s_acc[2][m1][2 * t + 1] + s_acc[3][m1][2 * t + 1]));
            }
        }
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

template <int M_TILES>
__global__ void __launch_bounds__(256, (M_TILES == 1) ? 4 : 2) k_moe_router_tc_i8_scores(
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

    int32_t d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0; d[mt][1] = 0; d[mt][2] = 0; d[mt][3] = 0;
    }

    for (int kt = warp; kt < K_t64; kt += 8) {
        uint4 bw = ld_s_u4(w_tile4 + ((size_t)et * K_t64 + kt) * 32 + lane);
        int off0 = kt * 16;
        int off1 = off0 + 8;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m0 = mt * 16 + g;
            int m1 = mt * 16 + g + 8;
            bool m0_ok = (m0 < M);
            bool m1_ok = (m1 < M);
            const uint32_t* x0_u32 = x_u32 + (size_t)(m0_ok ? m0 : 0) * K_u32;
            const uint32_t* x1_u32 = x_u32 + (size_t)(m1_ok ? m1 : 0) * K_u32;
            uint32_t a0 = m0_ok ? __ldg(x0_u32 + off0 + t) : 0u;
            uint32_t a2 = m0_ok ? __ldg(x0_u32 + off0 + 4 + t) : 0u;
            uint32_t a1 = m1_ok ? __ldg(x1_u32 + off0 + t) : 0u;
            uint32_t a3 = m1_ok ? __ldg(x1_u32 + off0 + 4 + t) : 0u;
            mma_m16n8k32_s8_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, bw.x, bw.y);

            a0 = m0_ok ? __ldg(x0_u32 + off1 + t) : 0u;
            a2 = m0_ok ? __ldg(x0_u32 + off1 + 4 + t) : 0u;
            a1 = m1_ok ? __ldg(x1_u32 + off1 + t) : 0u;
            a3 = m1_ok ? __ldg(x1_u32 + off1 + 4 + t) : 0u;
            mma_m16n8k32_s8_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, bw.z, bw.w);
        }
    }

    __shared__ int32_t s_red[8][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        s_red[warp][m0][2 * t + 0] = d[mt][0];
        s_red[warp][m0][2 * t + 1] = d[mt][1];
        s_red[warp][m1][2 * t + 0] = d[mt][2];
        s_red[warp][m1][2 * t + 1] = d[mt][3];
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
                for (int w = 0; w < 8; ++w) {
                    s0 += s_red[w][m0][2 * t + 0];
                    s1 += s_red[w][m0][2 * t + 1];
                }
                if (c0 < E) write_sc(m0, c0, s0, ws0, xs0, b0);
                if (c1 < E) write_sc(m0, c1, s1, ws1, xs0, b1);
            }
            if (m1 < M) {
                float xs1 = __ldg(x_s + m1);
                int32_t s2 = 0, s3 = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    s2 += s_red[w][m1][2 * t + 0];
                    s3 += s_red[w][m1][2 * t + 1];
                }
                if (c0 < E) write_sc(m1, c0, s2, ws0, xs1, b0);
                if (c1 < E) write_sc(m1, c1, s3, ws1, xs1, b1);
            }
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(64, (M_TILES == 1) ? 12 : 8)
k_int4_g32_tc_group_f16(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    PtrArr8 ptrs,
    half* __restrict__ y,
    int M,
    int G,
    int N,
    int K
) {
    int grp = blockIdx.y;
    if (grp >= G) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int row_base = blockIdx.x * 16 + warp * 8;
    if (row_base >= N) return;

    int K_blk = K >> 5;
    int K_tile = K_blk >> 2;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint4* w_tile4 = reinterpret_cast<const uint4*>(ptrs.w[grp]);
    const half* s_i4 = reinterpret_cast<const half*>(ptrs.s[grp]);

    int tile_n = row_base >> 3;
    bool row_valid = (tile_n * 8 < N);

    float facc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        facc[mt][0] = 0.0f;
        facc[mt][1] = 0.0f;
        facc[mt][2] = 0.0f;
        facc[mt][3] = 0.0f;
    }

    for (int kb = 0; kb < K_blk; kb += 4) {
        int kt = kb >> 2;
        size_t tidx = (size_t)tile_n * K_tile + kt;
        uint4 wv = row_valid ? ld_s_u4(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t bw[4] = {wv.x, wv.y, wv.z, wv.w};
        uint4 sv = row_valid ? __ldg(reinterpret_cast<const uint4*>(s_i4 + tidx * 32) + t) : make_uint4(0u, 0u, 0u, 0u);
        float2 sf0 = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        float2 sf1 = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        float2 sf2 = __half22float2(*reinterpret_cast<const half2*>(&sv.z));
        float2 sf3 = __half22float2(*reinterpret_cast<const half2*>(&sv.w));
        float swz_sc0[4] = {sf0.x, sf1.x, sf2.x, sf3.x};
        float swz_sc1[4] = {sf0.y, sf1.y, sf2.y, sf3.y};

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int kbs = kb + s;
            uint32_t b0 = bw[s] & 0x0f0f0f0fu;
            uint32_t b1 = (bw[s] >> 4) & 0x0f0f0f0fu;
            float wsc0 = swz_sc0[s];
            float wsc1 = swz_sc1[s];

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 16 + g;
                int m1 = mt * 16 + g + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float xsc0 = 0.0f, xsc1 = 0.0f;
                int32_t s80 = 0, s81 = 0;
                if (m0 < M) {
                    size_t mb0 = (size_t)(m0 * G + grp) * K_blk + kbs;
                    a0 = __ldg(x_u32 + mb0 * 8 + t);
                    a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                    xsc0 = __ldg(x_sc + mb0);
                    s80 = __ldg(x_sum8 + mb0);
                }
                if (m1 < M) {
                    size_t mb1 = (size_t)(m1 * G + grp) * K_blk + kbs;
                    a1 = __ldg(x_u32 + mb1 * 8 + t);
                    a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                    s81 = __ldg(x_sum8 + mb1);
                }
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                if (m0 < M) {
                    facc[mt][0] = fmaf(wsc0 * xsc0, (float)(d0 - s80), facc[mt][0]);
                    facc[mt][1] = fmaf(wsc1 * xsc0, (float)(d1 - s80), facc[mt][1]);
                }
                if (m1 < M) {
                    facc[mt][2] = fmaf(wsc0 * xsc1, (float)(d2 - s81), facc[mt][2]);
                    facc[mt][3] = fmaf(wsc1 * xsc1, (float)(d3 - s81), facc[mt][3]);
                }
            }
        }
    }

    int c0 = row_base + 2 * t;
    int c1 = c0 + 1;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + g;
        int m1 = mt * 16 + g + 8;
        if (m0 < M) {
            size_t base0 = (size_t)(m0 * G + grp) * N;
            if (c0 < N) y[base0 + c0] = __float2half(facc[mt][0]);
            if (c1 < N) y[base0 + c1] = __float2half(facc[mt][1]);
        }
        if (m1 < M) {
            size_t base1 = (size_t)(m1 * G + grp) * N;
            if (c0 < N) y[base1 + c0] = __float2half(facc[mt][2]);
            if (c1 < N) y[base1 + c1] = __float2half(facc[mt][3]);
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
    const half* sr = reinterpret_cast<const half*>(ptrs.s[g]) + (size_t)row * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        uint4 wv = KEEP_L2 ? __ldg(reinterpret_cast<const uint4*>(wr + kb * 4)) : ld_s_u4(wr + kb * 4);
        float ws = __half2float(__ldg(sr + kb));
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
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M_sub) {
            float v = warp_sum(acc[m]);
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
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = M_pad * K_blk_pad;
    if (warp_id >= total_warps) return;
    int r = warp_id / K_blk_pad;
    int kb = warp_id - r * K_blk_pad;
    if (r >= M || kb >= K_blk) {
        if (lane == 0) {
            x_sc_swz[swz128x4_off(r, kb, K_blk_pad)] = 127u;
        }
        return;
    }
    int col = (kb << 5) + lane;
    float v = __half2float(x[((size_t)r * G + g) * K + col]);
    float amax = warp_max(fabsf(v));
    uint8_t sc_u8 = ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
    float inv_sc = (sc_u8 == 0u) ? 0.0f : __uint_as_float((uint32_t)(254u - sc_u8) << 23);
    float qf = fminf(fmaxf(v * inv_sc, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(qf);
    uint8_t q_u8;
    memcpy(&q_u8, &q, 1);
    x_fp8[(size_t)r * K + col] = q_u8;
    if (lane == 0) {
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
    cublasLtMatmulPreference_t pref = nullptr;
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
        bool have_algo = false;
        {
            std::lock_guard<std::mutex> lk(ctx.mu);
            auto it = ctx.algo_cache.find(akey);
            if (it != ctx.algo_cache.end()) {
                algo = it->second;
                have_algo = true;
            }
        }
        if (!have_algo) {
            if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &sb.ws_bytes, sizeof(sb.ws_bytes));
            cublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            if (cublasLtMatmulAlgoGetHeuristic(ctx.handle, op, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned) != CUBLAS_STATUS_SUCCESS || returned == 0) {
                break;
            }
            algo = res.algo;
            std::lock_guard<std::mutex> lk(ctx.mu);
            ctx.algo_cache[akey] = algo;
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
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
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
    std::mutex mu;
};

static MoeWs g_moe_ws[8];

static MoeWs& get_moe_ws(size_t routes) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    MoeWs& ws = g_moe_ws[dev];
    size_t need_r = routes < 4096 ? 4096 : routes;
    size_t need_t = ((need_r / 64) + 512) * 96;
    if (ws.cap_routes >= need_r && ws.cap_tiles >= need_t) return ws;
    std::lock_guard<std::mutex> lk(ws.mu);
    if (ws.cap_routes >= need_r && ws.cap_tiles >= need_t) return ws;
    cudaDeviceGetAttribute(&ws.sm_count, cudaDevAttrMultiProcessorCount, dev);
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
    cudaMalloc(&ws.grp1_exp, cap_dec * sizeof(int32_t));
    cudaMalloc(&ws.grp1_slot, cap_dec * sizeof(int32_t));
    cudaMalloc(&ws.d_num_grps, 2 * sizeof(int32_t));
    cudaMalloc(&ws.exp_offs, 512 * sizeof(int32_t));
    cudaMalloc(&ws.sorted_slots, cap_r * sizeof(int32_t));
    cudaMalloc(&ws.inv_sorted_pos, cap_r * sizeof(int32_t));
    cudaMalloc(&ws.tile_meta, need_t * 4 * sizeof(int32_t));
    cudaMalloc(&ws.d_num_tiles, sizeof(int32_t));
    cudaMalloc(&ws.d_tile_ctr, 4 * sizeof(int32_t));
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

__global__ void __launch_bounds__(256, 1) k_group_decode_experts(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ grp_exp,
    int32_t* __restrict__ grp_cnt,
    int32_t* __restrict__ grp_slots,
    int32_t* __restrict__ grp1_exp,
    int32_t* __restrict__ grp1_slot,
    int32_t* __restrict__ d_num_grps,
    int routes,
    int E
) {
    __shared__ int32_t s_cnt[384];
    __shared__ int32_t s_cur[384];
    __shared__ int32_t s_gbase[384];
    __shared__ int32_t s_g1base[384];
    __shared__ int32_t s_chunk_tot[12];
    __shared__ int32_t s_chunk_off[12];
    __shared__ int32_t s_c1_tot[12];
    __shared__ int32_t s_c1_off[12];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    for (int e = tid; e < 384; e += 256) {
        s_cnt[e] = 0;
        s_cur[e] = 0;
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        int e = topk_ids[r];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    for (int ch = warp; ch < 12; ch += 8) {
        int e = ch * 32 + lane;
        int c = s_cnt[e];
        int is1 = (c == 1) ? 1 : 0;
        int ng = (c > 1) ? ((c + 15) >> 4) : 0;
        int incl = ng, incl1 = is1;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, incl, off);
            int n1 = __shfl_up_sync(0xffffffffu, incl1, off);
            if (lane >= off) { incl += n; incl1 += n1; }
        }
        s_gbase[e] = incl - ng;
        s_g1base[e] = incl1 - is1;
        if (lane == 31) {
            s_chunk_tot[ch] = incl;
            s_c1_tot[ch] = incl1;
        }
    }
    __syncthreads();

    if (warp == 0) {
        int v = (lane < 12) ? s_chunk_tot[lane] : 0;
        int v1 = (lane < 12) ? s_c1_tot[lane] : 0;
        int incl = v, incl1 = v1;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, incl, off);
            int n1 = __shfl_up_sync(0xffffffffu, incl1, off);
            if (lane >= off) { incl += n; incl1 += n1; }
        }
        if (lane < 12) {
            s_chunk_off[lane] = incl - v;
            s_c1_off[lane] = incl1 - v1;
        }
        if (lane == 11) {
            d_num_grps[0] = incl;
            d_num_grps[1] = incl1;
        }
    }
    __syncthreads();

    for (int e = tid; e < E; e += 256) {
        int cnt = s_cnt[e];
        if (cnt > 0) {
            if (cnt == 1) {
                int g1 = s_g1base[e] + s_c1_off[e >> 5];
                s_g1base[e] = g1;
                grp1_exp[g1] = e;
            } else {
                int gb = s_gbase[e] + s_chunk_off[e >> 5];
                s_gbase[e] = gb;
                int ng = (cnt + 15) >> 4;
                for (int k = 0; k < ng; ++k) {
                    grp_exp[gb + k] = e;
                    grp_cnt[gb + k] = min(16, cnt - k * 16);
                }
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        int e = topk_ids[r];
        if (e >= 0 && e < E) {
            if (s_cnt[e] == 1) {
                grp1_slot[s_g1base[e]] = r;
            } else {
                int pos = atomicAdd(&s_cur[e], 1);
                int g = s_gbase[e] + (pos >> 4);
                grp_slots[g * 16 + (pos & 15)] = r;
            }
        }
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS, int Mode>
__global__ void __launch_bounds__(64, 8) k_jangt_pair_swiglu_tc_s1(
    const half2* __restrict__ x_h2,
    const float* __restrict__ x_sc,
    const float* __restrict__ x_bias,
    const half* __restrict__ x_raw,
    const int32_t* __restrict__ exp_arr,
    const int32_t* __restrict__ slot_arr,
    const int32_t* __restrict__ d_num_grps,
    const uint32_t* __restrict__ g_packed,
    const float* __restrict__ g_scale,
    const int32_t* __restrict__ g_ocol,
    const half* __restrict__ g_wout,
    const uint32_t* __restrict__ u_packed,
    const float* __restrict__ u_scale,
    const int32_t* __restrict__ u_ocol,
    const half* __restrict__ u_wout,
    half* __restrict__ mid_out,
    int N, int K, int W, int routes, int topk, int n_out, float swiglu_limit, bool x_per_route
) {
    int n_grp = (Mode == 1) ? routes : d_num_grps[1];
    if (n_grp <= 0) return;
    int n_rb = N >> 3;
    int total_tiles = n_grp * n_rb;

    alignas(16) __shared__ uint32_t s_w[2][8][132];
    __shared__ float s_gate[8];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r_lo = lane >> 4;
    int u16 = lane & 15;
    int sh_t = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    int kh2 = K >> 1;
    int n_kt = K >> 7;
    int W2 = W >> 1;

    const uint32_t* w_packed = (warp == 0) ? g_packed : u_packed;
    const float* w_scale = (warp == 0) ? g_scale : u_scale;
    const int32_t* w_ocol = (warp == 0) ? g_ocol : u_ocol;
    const half* w_wout = (warp == 0) ? g_wout : u_wout;

    for (int tidx = (int)blockIdx.x; tidx < total_tiles; tidx += (int)gridDim.x) {
        int grp = tidx / n_rb;
        int rb = tidx - grp * n_rb;
        int row0 = rb * 8;

        int e = exp_arr[grp];
        int sl = (Mode == 1) ? grp : slot_arr[grp];
        int tok = (Mode == 1) ? 0 : (sl / topk);
        int x_idx = x_per_route ? sl : tok;
        size_t eo = (size_t)e * N;
        const uint2* wp_base2 = reinterpret_cast<const uint2*>(w_packed + (eo + row0) * W);
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_h2 + (size_t)x_idx * kh2);

        uint2 nxt0[4], nxt1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r_lo + i * 2;
            const uint2* rp = wp_base2 + (size_t)r * W2;
            uint2 w0 = (0 + u16 < W2) ? ld_s_u2(rp + 0 + u16) : make_uint2(0u, 0u);
            uint2 w1 = (16 + u16 < W2) ? ld_s_u2(rp + 16 + u16) : make_uint2(0u, 0u);
            uint2 w2 = (32 + u16 < W2) ? ld_s_u2(rp + 32 + u16) : make_uint2(0u, 0u);
            uint2 w3 = (48 + u16 < W2) ? ld_s_u2(rp + 48 + u16) : make_uint2(0u, 0u);
            nxt0[i] = (64 + u16 < W2) ? ld_s_u2(rp + 64 + u16) : make_uint2(0u, 0u);
            nxt1[i] = (80 + u16 < W2) ? ld_s_u2(rp + 80 + u16) : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&s_w[warp][r][0 + u16 * 2]) = w0;
            *reinterpret_cast<uint2*>(&s_w[warp][r][32 + u16 * 2]) = w1;
            *reinterpret_cast<uint2*>(&s_w[warp][r][64 + u16 * 2]) = w2;
            *reinterpret_cast<uint2*>(&s_w[warp][r][96 + u16 * 2]) = w3;
        }
        __syncwarp();
        int loaded_blk = 2;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int kt = 0; kt < n_kt; ++kt) {
            int w_max_plus1 = (((kt * 16 + 15) * STEP_BITS) >> 5) + 1;
            int need_blk = (w_max_plus1 >> 6) + 1;
            if (need_blk > loaded_blk) {
                __syncwarp();
                int b = loaded_blk;
                int dst_off = (b & 1) ? 64 : 0;
                int pf_u2a = (b + 1) * 32 + u16;
                int pf_u2b = pf_u2a + 16;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int r = r_lo + i * 2;
                    const uint2* rp = wp_base2 + (size_t)r * W2;
                    *reinterpret_cast<uint2*>(&s_w[warp][r][dst_off + u16 * 2]) = nxt0[i];
                    *reinterpret_cast<uint2*>(&s_w[warp][r][dst_off + 32 + u16 * 2]) = nxt1[i];
                    nxt0[i] = (pf_u2a < W2) ? ld_s_u2(rp + pf_u2a) : make_uint2(0u, 0u);
                    nxt1[i] = (pf_u2b < W2) ? ld_s_u2(rp + pf_u2b) : make_uint2(0u, 0u);
                }
                __syncwarp();
                ++loaded_blk;
            }

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int kp = kt * 64 + ks * 8;
                uint32_t a0 = (g == 0) ? __ldg(x_u32 + kp + t) : 0u;
                uint32_t a2 = (g == 0) ? __ldg(x_u32 + kp + 4 + t) : 0u;

                int q0 = (kt << 4) + (ks << 1);
                int bit0 = q0 * STEP_BITS;
                int wi0 = bit0 >> 5, sh0 = bit0 & 31;
                int bit1 = (q0 + 1) * STEP_BITS;
                int wi1 = bit1 >> 5, sh1 = bit1 & 31;
                int i0a = wi0 & 127, i0b = (wi0 + 1) & 127;
                int i1a = wi1 & 127, i1b = (wi1 + 1) & 127;

                uint32_t wl0 = s_w[warp][g][i0a], wh0 = s_w[warp][g][i0b];
                uint32_t kr0 = (sh0 == 0) ? wl0 : __funnelshift_r(wl0, wh0, sh0);
                uint32_t b0 = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                uint32_t wl1 = s_w[warp][g][i1a], wh1 = s_w[warp][g][i1b];
                uint32_t kr1 = (sh1 == 0) ? wl1 : __funnelshift_r(wl1, wh1, sh1);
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
                    const half* xr_tok = x_raw + (size_t)tok * K;
                    for (int oj = 0; oj < n_out; ++oj) {
                        int oc = oc_e[oj];
                        if (oc >= 0) {
                            float xv = __half2float(xr_tok[oc]);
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
            *reinterpret_cast<half2*>(mid_out + (size_t)sl * N + col0) =
                __floats2half2_rn(ds_swiglu(g0, y0, swiglu_limit), ds_swiglu(g1, y1, swiglu_limit));
        }
        __syncthreads();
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

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int la_row = lane & 15;
    int la_half = lane >> 4;
    int rm_a = tid >> 4;
    int c16_a = tid & 15;
    int u16 = lane & 15;
    int r_lo = lane >> 4;
    int sh_t = (t == 0) ? 0 : ((t == 1) ? SH1 : ((t == 2) ? SH2 : SH3));
    int W2 = W >> 1;
    int kh2 = K >> 1;
    int n_kt = K >> 7;

    for (int tidx = (int)blockIdx.x; tidx < total_tiles; tidx += (int)gridDim.x) {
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

        const uint2* gp_base2 = reinterpret_cast<const uint2*>(g_packed + (eo + row0_w) * W);
        const uint2* up_base2 = reinterpret_cast<const uint2*>(u_packed + (eo + row0_w) * W);

        uint2 nxt_g[4], nxt_u[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r_lo + i * 2;
            const uint2* rpg = gp_base2 + (size_t)r * W2;
            const uint2* rpu = up_base2 + (size_t)r * W2;
            uint2 g0 = (u16 < W2) ? ld_s_u2(rpg + u16) : make_uint2(0u, 0u);
            uint2 g1 = (16 + u16 < W2) ? ld_s_u2(rpg + 16 + u16) : make_uint2(0u, 0u);
            nxt_g[i] = (32 + u16 < W2) ? ld_s_u2(rpg + 32 + u16) : make_uint2(0u, 0u);
            uint2 u0 = (u16 < W2) ? ld_s_u2(rpu + u16) : make_uint2(0u, 0u);
            uint2 u1 = (16 + u16 < W2) ? ld_s_u2(rpu + 16 + u16) : make_uint2(0u, 0u);
            nxt_u[i] = (32 + u16 < W2) ? ld_s_u2(rpu + 32 + u16) : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&s_wg[warp][r][u16 * 2]) = g0;
            *reinterpret_cast<uint2*>(&s_wg[warp][r][32 + u16 * 2]) = g1;
            *reinterpret_cast<uint2*>(&s_wu[warp][r][u16 * 2]) = u0;
            *reinterpret_cast<uint2*>(&s_wu[warp][r][32 + u16 * 2]) = u1;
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

            int w_max_plus1 = (((kt * 16 + 15) * STEP_BITS) >> 5) + 1;
            int need_half = (w_max_plus1 >> 5) + 1;
            if (need_half > loaded_half) {
                __syncwarp();
                int h = loaded_half;
                int dst_off = (h & 1) ? 32 : 0;
                int pf_u2 = (h + 1) * 16 + u16;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int r = r_lo + i * 2;
                    *reinterpret_cast<uint2*>(&s_wg[warp][r][dst_off + u16 * 2]) = nxt_g[i];
                    *reinterpret_cast<uint2*>(&s_wu[warp][r][dst_off + u16 * 2]) = nxt_u[i];
                    nxt_g[i] = (pf_u2 < W2) ? ld_s_u2(gp_base2 + (size_t)r * W2 + pf_u2) : make_uint2(0u, 0u);
                    nxt_u[i] = (pf_u2 < W2) ? ld_s_u2(up_base2 + (size_t)r * W2 + pf_u2) : make_uint2(0u, 0u);
                }
                __syncwarp();
                ++loaded_half;
            }

#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &sA[cur][la_row][swz_dec_a(la_row, ks * 2 + la_half)]);

                int q0 = (kt << 4) + (ks << 1);
                int bit0 = q0 * STEP_BITS;
                int wi0 = bit0 >> 5, sh0 = bit0 & 31;
                int bit1 = (q0 + 1) * STEP_BITS;
                int wi1 = bit1 >> 5, sh1 = bit1 & 31;
                int i0a = wi0 & 63, i0b = (wi0 + 1) & 63;
                int i1a = wi1 & 63, i1b = (wi1 + 1) & 63;

                {
                    uint32_t wl0 = s_wg[warp][g][i0a], wh0 = s_wg[warp][g][i0b];
                    uint32_t kr0 = (sh0 == 0) ? wl0 : __funnelshift_r(wl0, wh0, sh0);
                    uint32_t b0 = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    uint32_t wl1 = s_wg[warp][g][i1a], wh1 = s_wg[warp][g][i1b];
                    uint32_t kr1 = (sh1 == 0) ? wl1 : __funnelshift_r(wl1, wh1, sh1);
                    uint32_t b1 = (((((kr1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(dg0, dg1, dg2, dg3, a0, a1, a2, a3, b0, b1);
                }
                {
                    uint32_t wl0 = s_wu[warp][g][i0a], wh0 = s_wu[warp][g][i0b];
                    uint32_t kr0 = (sh0 == 0) ? wl0 : __funnelshift_r(wl0, wh0, sh0);
                    uint32_t b0 = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    uint32_t wl1 = s_wu[warp][g][i1a], wh1 = s_wu[warp][g][i1b];
                    uint32_t kr1 = (sh1 == 0) ? wl1 : __funnelshift_r(wl1, wh1, sh1);
                    uint32_t b1 = (((((kr1 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                    mma_m16n8k16_f16(du0, du1, du2, du3, a0, a1, a2, a3, b0, b1);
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
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS, int Mode>
__global__ void __launch_bounds__(128, (Mode != 0) ? 5 : 4) k_jangt_down_tc(
    const half2* __restrict__ mid_h2,
    const float* __restrict__ mid_sc,
    const float* __restrict__ mid_bias,
    const half* __restrict__ mid_raw,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    const uint32_t* __restrict__ d_packed,
    const float* __restrict__ d_scale,
    const int32_t* __restrict__ d_ocol,
    const half* __restrict__ d_wout,
    half* __restrict__ down_slot_out,
    int N, int K, int W, int routes, int n_out
) {
    constexpr bool IsSingle = (Mode != 0);
    constexpr int NWARPS = 4;
    constexpr int BN = NWARPS * 8;
    int n_grp = (Mode == 1) ? routes : ((Mode == 2) ? d_num_grps[1] : d_num_grps[0]);
    if (n_grp <= 0) return;
    int n_rb = N >> 5;
    int total_tiles = n_grp * n_rb;

    extern __shared__ uint32_t s_w_dyn[];
    alignas(16) __shared__ uint32_t sA[IsSingle ? 1 : 2][IsSingle ? 1 : 16][IsSingle ? 1 : 64];
    __shared__ int32_t s_slots[IsSingle ? 1 : 16];
    __shared__ float s_xsc[IsSingle ? 1 : 16];
    __shared__ float s_xbias[IsSingle ? 1 : 16];
    __shared__ float s_xout[HAS_OUTLIERS ? (IsSingle ? 1 : 16) : 1][8];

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

    for (int tidx = (int)blockIdx.x; tidx < total_tiles; tidx += (int)gridDim.x) {
        int grp = tidx / n_rb;
        int rb = tidx - grp * n_rb;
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
                int q0 = (kt << 4) + (ks << 1);
                int bit0 = q0 * STEP_BITS;
                int wi0 = bit0 >> 5, sh0 = bit0 & 31;
                int bit1 = (q0 + 1) * STEP_BITS;
                int wi1 = bit1 >> 5, sh1 = bit1 & 31;

                uint32_t wl0 = sw_row[wi0], wh0 = sw_row[wi0 + 1];
                uint32_t kr0 = (sh0 == 0) ? wl0 : __funnelshift_r(wl0, wh0, sh0);
                uint32_t b0 = (((((kr0 >> sh_t) & 0xFFFu) * MULT) & kJangtMask) | kJangtOrb);
                uint32_t wl1 = sw_row[wi1], wh1 = sw_row[wi1 + 1];
                uint32_t kr1 = (sh1 == 0) ? wl1 : __funnelshift_r(wl1, wh1, sh1);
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
                if (d_ocol != nullptr && n_out > 0) {
                    const int32_t* oc_e = d_ocol + (size_t)e * n_out;
                    const half* mr = mid_raw + (size_t)sl * K;
                    for (int oj = 0; oj < n_out; ++oj) {
                        float xo = IsSingle ? ((oc_e[oj] >= 0) ? __half2float(mr[oc_e[oj]]) : 0.0f) : s_xout[m_idx][oj];
                        y0 = fmaf(xo, __half2float(wop0[oj]), y0);
                        y1 = fmaf(xo, __half2float(wop1[oj]), y1);
                    }
                }
            }
            *reinterpret_cast<half2*>(down_slot_out + (size_t)sl * N + col0) = __floats2half2_rn(y0, y1);
        };

        emit_pair(g, d0, d1);
        if constexpr (!IsSingle) {
            emit_pair(g + 8, d2, d3);
            __syncthreads();
        } else {
            __syncwarp();
        }
    }
}

template <int BITS, int Mode>
__global__ void __launch_bounds__(128, (Mode != 0) ? 5 : 4) k_jangh_down_tc(
    const half2* __restrict__ mid_h2,
    const float* __restrict__ mid_sc,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    const uint32_t* __restrict__ tq2_packed,
    const half* __restrict__ tq2_scales,
    half* __restrict__ down_slot_out,
    int N, int K, int routes
) {
    constexpr bool IsSingle = (Mode != 0);
    constexpr int NWARPS = 4;
    constexpr int BN = NWARPS * 8;
    int n_grp = (Mode == 1) ? routes : ((Mode == 2) ? d_num_grps[1] : d_num_grps[0]);
    if (n_grp <= 0) return;
    int n_rb = N >> 5;
    int total_tiles = n_grp * n_rb;

    extern __shared__ uint32_t s_w_dyn[];
    alignas(16) __shared__ uint32_t sA[IsSingle ? 1 : 2][IsSingle ? 1 : 16][IsSingle ? 1 : 64];
    __shared__ uint32_t s_lut_u32[1 << (BITS * 2)];
    __shared__ int32_t s_slots[IsSingle ? 1 : 16];
    __shared__ float s_xsc[IsSingle ? 1 : 16];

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
        for (int b = tid; b < kLutSz; b += 128) {
            uint32_t lo = (uint32_t)jangh_level_h16<BITS>(b & kMask);
            uint32_t hi = (uint32_t)jangh_level_h16<BITS>(b >> BITS);
            s_lut_u32[b] = lo | (hi << 16);
        }
    }
    __syncthreads();

    for (int tidx = (int)blockIdx.x; tidx < total_tiles; tidx += (int)gridDim.x) {
        int grp = tidx / n_rb;
        int rb = tidx - grp * n_rb;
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
        if constexpr (!IsSingle) {
            emit_pair(g + 8, d2, d3);
            __syncthreads();
        } else {
            __syncwarp();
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
    constexpr int WM_ROWS = BM / 4;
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
        int ar0 = wm * WM_ROWS + la_row;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[xstage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
        bool do_m1 = false;
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        if constexpr (M_ITERS > 1) {
            do_m1 = (wm * WM_ROWS + 16 < cnt);
            if (do_m1) {
                int ar1 = ar0 + 16;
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

        bool do_wm = (wm * WM_ROWS < cnt);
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
            int r0 = wm * WM_ROWS + mi * 16 + g;
            int r1 = r0 + 8;
            if (wm * WM_ROWS + mi * 16 >= cnt) continue;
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
    constexpr int WM_ROWS = BM / 4;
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
        bool ld = (ql < NW);
        int r0 = qw * 4;
        size_t er0 = (size_t)e * N + col0 + r0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pw[j] = (col0 + r0 + j < N && ld) ? ld_s_u32(tq2_packed + (er0 + j) * row_words + w0_idx + ql) : 0u;
        }
    };

    auto finish_w_row = [&](int wstage, int col0, int j, uint32_t mw_j) {
        int rr = qw * 4 + j;
        uint32_t bits;
        if constexpr (BITS == 4) {
            bits = mw_j;
        } else {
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
        int ar0 = wm * WM_ROWS + la_row;
        uint32_t a0_0, a0_1, a0_2, a0_3;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[stage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        if constexpr (M_ITERS > 1) {
            if (do_m1) {
                int ar1 = ar0 + 16;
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
        for (int j = 0; j < 4; ++j) finish_w_row(0, col0, j, pw[j]);
        cp_async_wait0();
        __syncthreads();

        int stage = 0;
        bool do_wm = (wm * WM_ROWS < cnt);
        bool do_m1 = (M_ITERS > 1) && (wm * WM_ROWS + 16 < cnt);
        for (int k0 = 0; k0 < K; k0 += BK) {
            bool has_next = (k0 + BK < K);
            if (has_next) {
                load_x_tile(stage ^ 1, start, k0 + BK, cnt);
                prefetch_w_tile(e, col0, k0 + BK, pw);
            }
            if (do_wm) mma_ks(stage, 0, do_m1, acc);
            if (has_next) {
                finish_w_row(stage ^ 1, col0, 0, pw[0]);
                finish_w_row(stage ^ 1, col0, 1, pw[1]);
            }
            if (do_wm) mma_ks(stage, 1, do_m1, acc);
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
            if (wm * WM_ROWS + mi * 16 >= cnt) continue;
            int r0 = wm * WM_ROWS + mi * 16 + g;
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

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
static void dispatch_jangt_gu_s1_impl(
    const half2* x_h2, const float* x_sc, const float* x_bias, const half* x_raw,
    const int32_t* exp_arr, const int32_t* slot_arr, const int32_t* d_num_grps,
    const uint32_t* gp, const float* gs, const int32_t* goc, const half* gwo,
    const uint32_t* up, const float* us, const int32_t* uoc, const half* uwo,
    half* mid_out, int N, int K, int W, int routes, int topk, int n_out, float swiglu_lim,
    bool x_per_route, int mode, int grid, cudaStream_t s
) {
    if (mode == 1) {
        k_jangt_pair_swiglu_tc_s1<STEP_BITS, SH1, SH2, SH3, MULT, HAS_OUTLIERS, 1><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps,
            gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route);
    } else {
        k_jangt_pair_swiglu_tc_s1<STEP_BITS, SH1, SH2, SH3, MULT, HAS_OUTLIERS, 2><<<grid, 64, 0, s>>>(
            x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps,
            gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route);
    }
}

static void dispatch_jangt_gu_s1(
    int bits_x2, bool has_out,
    const half2* x_h2, const float* x_sc, const float* x_bias, const half* x_raw,
    const int32_t* exp_arr, const int32_t* slot_arr, const int32_t* d_num_grps,
    const uint32_t* gp, const float* gs, const int32_t* goc, const half* gwo,
    const uint32_t* up, const float* us, const int32_t* uoc, const half* uwo,
    half* mid_out, int N, int K, int W, int routes, int topk, int n_out, float swiglu_lim,
    bool x_per_route, int mode, int grid, cudaStream_t s
) {
    if (has_out) {
        switch (bits_x2) {
            case 2: dispatch_jangt_gu_s1_impl<8, 2, 4, 6, 590428815u, true>(x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route, mode, grid, s); break;
            case 3: dispatch_jangt_gu_s1_impl<12, 2, 6, 8, 2124823417u, true>(x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route, mode, grid, s); break;
            case 4: dispatch_jangt_gu_s1_impl<16, 4, 8, 12, 636231159u, true>(x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route, mode, grid, s); break;
            case 5: dispatch_jangt_gu_s1_impl<20, 4, 10, 14, 636231159u, true>(x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route, mode, grid, s); break;
            default: dispatch_jangt_gu_s1_impl<24, 6, 12, 18, 668265263u, true>(x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route, mode, grid, s); break;
        }
    } else {
        switch (bits_x2) {
            case 2: dispatch_jangt_gu_s1_impl<8, 2, 4, 6, 590428815u, false>(x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route, mode, grid, s); break;
            case 3: dispatch_jangt_gu_s1_impl<12, 2, 6, 8, 2124823417u, false>(x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route, mode, grid, s); break;
            case 4: dispatch_jangt_gu_s1_impl<16, 4, 8, 12, 636231159u, false>(x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route, mode, grid, s); break;
            case 5: dispatch_jangt_gu_s1_impl<20, 4, 10, 14, 636231159u, false>(x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route, mode, grid, s); break;
            default: dispatch_jangt_gu_s1_impl<24, 6, 12, 18, 668265263u, false>(x_h2, x_sc, x_bias, x_raw, exp_arr, slot_arr, d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, routes, topk, n_out, swiglu_lim, x_per_route, mode, grid, s); break;
        }
    }
}

static void dispatch_jangt_gu_grp(
    int bits_x2, bool has_out,
    const half2* x_h2, const float* x_sc, const float* x_bias, const half* x_raw,
    const MoeWs& ws,
    const uint32_t* gp, const float* gs, const int32_t* goc, const half* gwo,
    const uint32_t* up, const float* us, const int32_t* uoc, const half* uwo,
    half* mid_out, int N, int K, int W, int topk, int n_out, float swiglu_lim,
    bool x_per_route, int grid, cudaStream_t s
) {
    if (has_out) {
        switch (bits_x2) {
            case 2: k_jangt_pair_swiglu_tc<8, 2, 4, 6, 590428815u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 3: k_jangt_pair_swiglu_tc<12, 2, 6, 8, 2124823417u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 4: k_jangt_pair_swiglu_tc<16, 4, 8, 12, 636231159u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 5: k_jangt_pair_swiglu_tc<20, 4, 10, 14, 636231159u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            default: k_jangt_pair_swiglu_tc<24, 6, 12, 18, 668265263u, true><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
        }
    } else {
        switch (bits_x2) {
            case 2: k_jangt_pair_swiglu_tc<8, 2, 4, 6, 590428815u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 3: k_jangt_pair_swiglu_tc<12, 2, 6, 8, 2124823417u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 4: k_jangt_pair_swiglu_tc<16, 4, 8, 12, 636231159u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 5: k_jangt_pair_swiglu_tc<20, 4, 10, 14, 636231159u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            default: k_jangt_pair_swiglu_tc<24, 6, 12, 18, 668265263u, false><<<grid, 64, 0, s>>>(x_h2, x_sc, x_bias, x_raw, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
        }
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS, int Mode>
static void launch_jangt_down_tc_one(
    const half2* mid_h2, const float* mid_sc, const float* mid_bias, const half* mid_raw,
    const int32_t* topk_or_g1e, const int32_t* ge_or_g1s, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    const uint32_t* dp, const float* ds, const int32_t* doc, const half* dwo,
    half* out, int N, int K, int W, int routes, int n_out, int grid, size_t smem, cudaStream_t s
) {
    k_jangt_down_tc<STEP_BITS, SH1, SH2, SH3, MULT, HAS_OUTLIERS, Mode><<<grid, 128, smem, s>>>(
        mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps,
        dp, ds, doc, dwo, out, N, K, W, routes, n_out);
}

template <int Mode>
static void dispatch_jangt_down_tc(
    int bits_x2, bool has_out,
    const half2* mid_h2, const float* mid_sc, const float* mid_bias, const half* mid_raw,
    const int32_t* topk_or_g1e, const int32_t* ge_or_g1s, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    const uint32_t* dp, const float* ds, const int32_t* doc, const half* dwo,
    half* out, int N, int K, int W, int routes, int n_out, int grid, cudaStream_t s
) {
    size_t smem = (size_t)W * 128;
    if (has_out) {
        switch (bits_x2) {
            case 2: launch_jangt_down_tc_one<8, 2, 4, 6, 590428815u, true, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 3: launch_jangt_down_tc_one<12, 2, 6, 8, 2124823417u, true, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 4: launch_jangt_down_tc_one<16, 4, 8, 12, 636231159u, true, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 5: launch_jangt_down_tc_one<20, 4, 10, 14, 636231159u, true, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            default: launch_jangt_down_tc_one<24, 6, 12, 18, 668265263u, true, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
        }
    } else {
        switch (bits_x2) {
            case 2: launch_jangt_down_tc_one<8, 2, 4, 6, 590428815u, false, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 3: launch_jangt_down_tc_one<12, 2, 6, 8, 2124823417u, false, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 4: launch_jangt_down_tc_one<16, 4, 8, 12, 636231159u, false, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            case 5: launch_jangt_down_tc_one<20, 4, 10, 14, 636231159u, false, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
            default: launch_jangt_down_tc_one<24, 6, 12, 18, 668265263u, false, Mode>(mid_h2, mid_sc, mid_bias, mid_raw, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, doc, dwo, out, N, K, W, routes, n_out, grid, smem, s); break;
        }
    }
}

template <int Mode>
static void dispatch_jangh_down_tc(
    int bits,
    const half2* mid_h2, const float* mid_sc,
    const int32_t* topk_or_g1e, const int32_t* ge_or_g1s, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    const uint32_t* dp, const half* ds, half* out, int N, int K, int routes, int grid, cudaStream_t s
) {
    int row_words = (K >> 5) * bits;
    int pad = ((row_words & 7) == 0) ? 4 : 0;
    size_t smem = (size_t)(row_words + pad) * 128;
    if (bits == 2) k_jangh_down_tc<2, Mode><<<grid, 128, smem, s>>>(mid_h2, mid_sc, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, out, N, K, routes);
    else if (bits == 3) k_jangh_down_tc<3, Mode><<<grid, 128, smem, s>>>(mid_h2, mid_sc, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, out, N, K, routes);
    else k_jangh_down_tc<4, Mode><<<grid, 128, smem, s>>>(mid_h2, mid_sc, topk_or_g1e, ge_or_g1s, grp_cnt, grp_slots, d_num_grps, dp, ds, out, N, K, routes);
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
    __shared__ int32_t s_route_pos[384];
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
        if (c > 0) {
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
__global__ void __launch_bounds__(256, 4) k_jangt_pair_swiglu_grouped_spark(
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

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_tiles = (N + 7) >> 3;
    int total_tiles = n_grp * n_tiles;
    int n_groups8 = K >> 3;
    int lbit = lane * STEP_BITS;
    int lwi = lbit >> 5;
    int lsh = lbit & 31;
    bool aligned_u2 = ((W & 1) == 0);

    __shared__ int32_t s_tidx[2];
    __shared__ int32_t s_slots[16];
    __shared__ int32_t s_xidx[16];
    __shared__ float s_xsc[16];
    __shared__ float s_xbias[16];
    __shared__ float s_xout_g[HAS_OUTLIERS ? 16 : 1][8];
    __shared__ float s_xout_u[HAS_OUTLIERS ? 16 : 1][8];
    __shared__ alignas(16) uint32_t s_wg[8][CHUNK_STRIDE];
    __shared__ alignas(16) uint32_t s_wu[8][CHUNK_STRIDE];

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
                    *reinterpret_cast<uint4*>(&s_wg[warp][lane << 2]) = vg;
                    *reinterpret_cast<uint4*>(&s_wu[warp][lane << 2]) = vu;
                }
                if (lane == 0) {
                    int tail = w_chunk + 4 * STEP_BITS;
                    s_wg[warp][4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(gp + tail) : ld_s_u32(gp + tail)) : 0u;
                    s_wu[warp][4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(up + tail) : ld_s_u32(up + tail)) : 0u;
                }
            } else {
                if (lane == 0) {
                    uint2 lg = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(gp + w_chunk)) : ld_s_u2(gp + w_chunk)) : make_uint2(0u, 0u);
                    uint2 lu = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(up + w_chunk)) : ld_s_u2(up + w_chunk)) : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&s_wg[warp][0]) = lg;
                    *reinterpret_cast<uint2*>(&s_wu[warp][0]) = lu;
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
                    *reinterpret_cast<uint2*>(&s_wg[warp][sw + 0]) = make_uint2(vg.x, vg.y);
                    *reinterpret_cast<uint2*>(&s_wg[warp][sw + 2]) = make_uint2(vg.z, vg.w);
                    *reinterpret_cast<uint2*>(&s_wu[warp][sw + 0]) = make_uint2(vu.x, vu.y);
                    *reinterpret_cast<uint2*>(&s_wu[warp][sw + 2]) = make_uint2(vu.z, vu.w);
                }
            }
        } else {
#pragma unroll
            for (int it = 0; it < N_LD; ++it) {
                int wi = it * 32 + lane;
                if (wi < CHUNK_WORDS) {
                    int idx = w_chunk + wi;
                    s_wg[warp][wi] = (idx < W) ? (keep_l2 ? __ldg(gp + idx) : ld_s_u32(gp + idx)) : 0u;
                    s_wu[warp][wi] = (idx < W) ? (keep_l2 ? __ldg(up + idx) : ld_s_u32(up + idx)) : 0u;
                }
            }
        }
        __syncwarp();
    };

    if (tid == 0) s_tidx[0] = atomicAdd(d_tile_ctr, 1);
    __syncthreads();

    for (int iter = 0; ; ++iter) {
        int tidx = s_tidx[iter & 1];
        if (tidx >= total_tiles) break;

        int grp = tidx / n_tiles;
        int nt = tidx - grp * n_tiles;
        int row = nt * 8 + warp;

        int e = grp_exp[grp];
        int cnt = grp_cnt[grp];

        if (tid < 16) {
            int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            s_slots[tid] = sl;
            int xi = x_per_route ? sl : (sl / topk);
            s_xidx[tid] = xi;
            s_xsc[tid] = (tid < cnt) ? x_sc[xi] : 0.0f;
            s_xbias[tid] = (tid < cnt) ? x_bias[xi] : 0.0f;
            if constexpr (HAS_OUTLIERS) {
                if (tid < cnt && n_out == 4 && pre_xout_g && pre_xout_u) {
                    float4 xg = __ldg(reinterpret_cast<const float4*>(pre_xout_g + (size_t)sl * 8));
                    float4 xu = __ldg(reinterpret_cast<const float4*>(pre_xout_u + (size_t)sl * 8));
                    s_xout_g[tid][0] = xg.x; s_xout_g[tid][1] = xg.y; s_xout_g[tid][2] = xg.z; s_xout_g[tid][3] = xg.w;
                    s_xout_u[tid][0] = xu.x; s_xout_u[tid][1] = xu.y; s_xout_u[tid][2] = xu.z; s_xout_u[tid][3] = xu.w;
                }
            }
        } else if (tid == 16) {
            s_tidx[(iter + 1) & 1] = atomicAdd(d_tile_ctr, 1);
        }
        __syncthreads();

        if constexpr (HAS_OUTLIERS) {
            if (!(n_out == 4 && pre_xout_g && pre_xout_u)) {
                if (pre_xout_g && pre_xout_u && n_out <= 8) {
                    for (int idx = tid; idx < cnt * n_out; idx += 256) {
                        int c_i = idx / n_out;
                        int oj = idx - c_i * n_out;
                        int sl = s_slots[c_i];
                        s_xout_g[c_i][oj] = __ldg(pre_xout_g + (size_t)sl * 8 + oj);
                        s_xout_u[c_i][oj] = __ldg(pre_xout_u + (size_t)sl * 8 + oj);
                    }
                } else {
                    for (int idx = tid; idx < cnt * n_out; idx += 256) {
                        int c_i = idx / n_out;
                        int oj = idx - c_i * n_out;
                        int tok = s_slots[c_i] / topk;
                        int cg = g_ocol ? g_ocol[(size_t)e * n_out + oj] : -1;
                        int cu = u_ocol ? u_ocol[(size_t)e * n_out + oj] : -1;
                        s_xout_g[c_i][oj] = (cg >= 0) ? __half2float(x_raw[(size_t)tok * K + cg]) : 0.0f;
                        s_xout_u[c_i][oj] = (cu >= 0) ? __half2float(x_raw[(size_t)tok * K + cu]) : 0.0f;
                    }
                }
                __syncthreads();
            }
        }

        if (row < N) {
            size_t er = (size_t)e * N + row;
            const uint32_t* gp = g_packed + er * W;
            const uint32_t* up = u_packed + er * W;
            bool row_aligned16 = (((uintptr_t)gp & 15u) == 0u) && (((uintptr_t)up & 15u) == 0u);
            float gs = g_scale[er], us = u_scale[er];

            if (cnt == 1) {
                const half2* xh = x_h2 + (size_t)s_xidx[0] * (K >> 1);
                float ag = 0.0f, au = 0.0f;
                for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                    int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                    load_pair_chunk(gp, up, w_chunk, row_aligned16);
                    half2 gh = __floats2half2_rn(0.0f, 0.0f);
                    half2 uh = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if (g8_chunk + sub * 32 >= n_groups8) break;
                        int g8 = g8_chunk + sub * 32 + lane;
                        if (g8 < n_groups8) {
                            int sw0 = sub * STEP_BITS + lwi;
                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                            half2 x0 = *reinterpret_cast<const half2*>(&xv.x);
                            half2 x1 = *reinterpret_cast<const half2*>(&xv.y);
                            half2 x2 = *reinterpret_cast<const half2*>(&xv.z);
                            half2 x3 = *reinterpret_cast<const half2*>(&xv.w);

                            uint32_t gw0 = s_wg[warp][sw0];
                            uint32_t gw1 = (lsh + SH3 + 12 > 32) ? s_wg[warp][sw0 + 1] : 0u;
                            uint32_t gb = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                            gh = __hfma2(decode_trellis_raw_h2<MULT>(gb & 0xFFFu), x0, gh);
                            gh = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu), x1, gh);
                            gh = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu), x2, gh);
                            gh = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu), x3, gh);

                            uint32_t uw0 = s_wu[warp][sw0];
                            uint32_t uw1 = (lsh + SH3 + 12 > 32) ? s_wu[warp][sw0 + 1] : 0u;
                            uint32_t ub = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                            uh = __hfma2(decode_trellis_raw_h2<MULT>(ub & 0xFFFu), x0, uh);
                            uh = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu), x1, uh);
                            uh = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu), x2, uh);
                            uh = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu), x3, uh);
                        }
                    }
                    float2 fg = __half22float2(gh);
                    float2 fu = __half22float2(uh);
                    ag += fg.x + fg.y;
                    au += fu.x + fu.y;
                    __syncwarp();
                }
                ag = (warp_sum(ag) * s_xsc[0] + s_xbias[0]) * gs;
                au = (warp_sum(au) * s_xsc[0] + s_xbias[0]) * us;
                if (lane == 0) {
                    if constexpr (HAS_OUTLIERS) {
                        if (n_out == 4) {
                            uint2 gw2 = __ldg(reinterpret_cast<const uint2*>(g_wout + er * 4));
                            uint2 uw2 = __ldg(reinterpret_cast<const uint2*>(u_wout + er * 4));
                            float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gw2.x));
                            float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gw2.y));
                            float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uw2.x));
                            float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uw2.y));
                            ag = fmaf(s_xout_g[0][0], g0.x, fmaf(s_xout_g[0][1], g0.y, fmaf(s_xout_g[0][2], g1.x, fmaf(s_xout_g[0][3], g1.y, ag))));
                            au = fmaf(s_xout_u[0][0], u0.x, fmaf(s_xout_u[0][1], u0.y, fmaf(s_xout_u[0][2], u1.x, fmaf(s_xout_u[0][3], u1.y, au))));
                        } else {
                            for (int oj = 0; oj < n_out; ++oj) {
                                ag = fmaf(s_xout_g[0][oj], __half2float(g_wout[er * n_out + oj]), ag);
                                au = fmaf(s_xout_u[0][oj], __half2float(u_wout[er * n_out + oj]), au);
                            }
                        }
                    }
                    mid_out[(size_t)s_slots[0] * N + row] = __float2half(ds_swiglu(ag, au, swiglu_limit));
                }
            } else if (cnt == 2) {
                const half2* xh0 = x_h2 + (size_t)s_xidx[0] * (K >> 1);
                const half2* xh1 = x_h2 + (size_t)s_xidx[1] * (K >> 1);
                float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
                for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                    int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                    load_pair_chunk(gp, up, w_chunk, row_aligned16);
                    half2 gh0 = __floats2half2_rn(0.0f, 0.0f), gh1 = __floats2half2_rn(0.0f, 0.0f);
                    half2 uh0 = __floats2half2_rn(0.0f, 0.0f), uh1 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if (g8_chunk + sub * 32 >= n_groups8) break;
                        int g8 = g8_chunk + sub * 32 + lane;
                        if (g8 < n_groups8) {
                            int sw0 = sub * STEP_BITS + lwi;
                            uint32_t gw0 = s_wg[warp][sw0];
                            uint32_t gw1 = (lsh + SH3 + 12 > 32) ? s_wg[warp][sw0 + 1] : 0u;
                            uint32_t gb = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                            half2 g0 = decode_trellis_raw_h2<MULT>(gb & 0xFFFu);
                            half2 g1 = decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu);
                            half2 g2 = decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu);
                            half2 g3 = decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu);

                            uint32_t uw0 = s_wu[warp][sw0];
                            uint32_t uw1 = (lsh + SH3 + 12 > 32) ? s_wu[warp][sw0 + 1] : 0u;
                            uint32_t ub = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                            half2 u0 = decode_trellis_raw_h2<MULT>(ub & 0xFFFu);
                            half2 u1 = decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu);
                            half2 u2 = decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu);
                            half2 u3 = decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu);

                            uint4 xv0 = __ldg(reinterpret_cast<const uint4*>(xh0 + g8 * 4));
                            gh0 = __hfma2(g0, *reinterpret_cast<const half2*>(&xv0.x), gh0);
                            gh0 = __hfma2(g1, *reinterpret_cast<const half2*>(&xv0.y), gh0);
                            gh0 = __hfma2(g2, *reinterpret_cast<const half2*>(&xv0.z), gh0);
                            gh0 = __hfma2(g3, *reinterpret_cast<const half2*>(&xv0.w), gh0);
                            uh0 = __hfma2(u0, *reinterpret_cast<const half2*>(&xv0.x), uh0);
                            uh0 = __hfma2(u1, *reinterpret_cast<const half2*>(&xv0.y), uh0);
                            uh0 = __hfma2(u2, *reinterpret_cast<const half2*>(&xv0.z), uh0);
                            uh0 = __hfma2(u3, *reinterpret_cast<const half2*>(&xv0.w), uh0);

                            uint4 xv1 = __ldg(reinterpret_cast<const uint4*>(xh1 + g8 * 4));
                            gh1 = __hfma2(g0, *reinterpret_cast<const half2*>(&xv1.x), gh1);
                            gh1 = __hfma2(g1, *reinterpret_cast<const half2*>(&xv1.y), gh1);
                            gh1 = __hfma2(g2, *reinterpret_cast<const half2*>(&xv1.z), gh1);
                            gh1 = __hfma2(g3, *reinterpret_cast<const half2*>(&xv1.w), gh1);
                            uh1 = __hfma2(u0, *reinterpret_cast<const half2*>(&xv1.x), uh1);
                            uh1 = __hfma2(u1, *reinterpret_cast<const half2*>(&xv1.y), uh1);
                            uh1 = __hfma2(u2, *reinterpret_cast<const half2*>(&xv1.z), uh1);
                            uh1 = __hfma2(u3, *reinterpret_cast<const half2*>(&xv1.w), uh1);
                        }
                    }
                    float2 fg0 = __half22float2(gh0), fg1 = __half22float2(gh1);
                    float2 fu0 = __half22float2(uh0), fu1 = __half22float2(uh1);
                    ag0 += fg0.x + fg0.y; ag1 += fg1.x + fg1.y;
                    au0 += fu0.x + fu0.y; au1 += fu1.x + fu1.y;
                    __syncwarp();
                }
                ag0 = (warp_sum(ag0) * s_xsc[0] + s_xbias[0]) * gs;
                au0 = (warp_sum(au0) * s_xsc[0] + s_xbias[0]) * us;
                ag1 = (warp_sum(ag1) * s_xsc[1] + s_xbias[1]) * gs;
                au1 = (warp_sum(au1) * s_xsc[1] + s_xbias[1]) * us;
                if (lane == 0) {
                    if constexpr (HAS_OUTLIERS) {
                        if (n_out == 4) {
                            uint2 gw2 = __ldg(reinterpret_cast<const uint2*>(g_wout + er * 4));
                            uint2 uw2 = __ldg(reinterpret_cast<const uint2*>(u_wout + er * 4));
                            float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gw2.x));
                            float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gw2.y));
                            float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uw2.x));
                            float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uw2.y));
                            ag0 = fmaf(s_xout_g[0][0], g0.x, fmaf(s_xout_g[0][1], g0.y, fmaf(s_xout_g[0][2], g1.x, fmaf(s_xout_g[0][3], g1.y, ag0))));
                            au0 = fmaf(s_xout_u[0][0], u0.x, fmaf(s_xout_u[0][1], u0.y, fmaf(s_xout_u[0][2], u1.x, fmaf(s_xout_u[0][3], u1.y, au0))));
                            ag1 = fmaf(s_xout_g[1][0], g0.x, fmaf(s_xout_g[1][1], g0.y, fmaf(s_xout_g[1][2], g1.x, fmaf(s_xout_g[1][3], g1.y, ag1))));
                            au1 = fmaf(s_xout_u[1][0], u0.x, fmaf(s_xout_u[1][1], u0.y, fmaf(s_xout_u[1][2], u1.x, fmaf(s_xout_u[1][3], u1.y, au1))));
                        } else {
                            for (int oj = 0; oj < n_out; ++oj) {
                                float gw = __half2float(g_wout[er * n_out + oj]);
                                float uw = __half2float(u_wout[er * n_out + oj]);
                                ag0 = fmaf(s_xout_g[0][oj], gw, ag0); au0 = fmaf(s_xout_u[0][oj], uw, au0);
                                ag1 = fmaf(s_xout_g[1][oj], gw, ag1); au1 = fmaf(s_xout_u[1][oj], uw, au1);
                            }
                        }
                    }
                    mid_out[(size_t)s_slots[0] * N + row] = __float2half(ds_swiglu(ag0, au0, swiglu_limit));
                    mid_out[(size_t)s_slots[1] * N + row] = __float2half(ds_swiglu(ag1, au1, swiglu_limit));
                }
            } else {
                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    int c_rem = min(4, cnt - c_base);
                    bool keep_l2 = (c_base + 4 < cnt);
                    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                        int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                        load_pair_chunk(gp, up, w_chunk, row_aligned16, keep_l2);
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
                                int sw0 = sub * STEP_BITS + lwi;
                                uint32_t gw0 = s_wg[warp][sw0];
                                uint32_t gw1 = (lsh + SH3 + 12 > 32) ? s_wg[warp][sw0 + 1] : 0u;
                                uint32_t gb = (lsh == 0) ? gw0 : __funnelshift_r(gw0, gw1, lsh);
                                half2 g0 = decode_trellis_raw_h2<MULT>(gb & 0xFFFu);
                                half2 g1 = decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu);
                                half2 g2 = decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu);
                                half2 g3 = decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu);

                                uint32_t uw0 = s_wu[warp][sw0];
                                uint32_t uw1 = (lsh + SH3 + 12 > 32) ? s_wu[warp][sw0 + 1] : 0u;
                                uint32_t ub = (lsh == 0) ? uw0 : __funnelshift_r(uw0, uw1, lsh);
                                half2 u0 = decode_trellis_raw_h2<MULT>(ub & 0xFFFu);
                                half2 u1 = decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu);
                                half2 u2 = decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu);
                                half2 u3 = decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu);

#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_h2 + (size_t)s_xidx[c_base + c] * (K >> 1) + g8 * 4));
                                        half2 x0 = *reinterpret_cast<const half2*>(&xv.x);
                                        half2 x1 = *reinterpret_cast<const half2*>(&xv.y);
                                        half2 x2 = *reinterpret_cast<const half2*>(&xv.z);
                                        half2 x3 = *reinterpret_cast<const half2*>(&xv.w);
                                        gh[c] = __hfma2(g0, x0, gh[c]);
                                        gh[c] = __hfma2(g1, x1, gh[c]);
                                        gh[c] = __hfma2(g2, x2, gh[c]);
                                        gh[c] = __hfma2(g3, x3, gh[c]);
                                        uh[c] = __hfma2(u0, x0, uh[c]);
                                        uh[c] = __hfma2(u1, x1, uh[c]);
                                        uh[c] = __hfma2(u2, x2, uh[c]);
                                        uh[c] = __hfma2(u3, x3, uh[c]);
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
                        __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            int cc = c_base + c;
                            float vg = (warp_sum(ag[c]) * s_xsc[cc] + s_xbias[cc]) * gs;
                            float vu = (warp_sum(au[c]) * s_xsc[cc] + s_xbias[cc]) * us;
                            if (lane == 0) {
                                if constexpr (HAS_OUTLIERS) {
                                    if (n_out == 4) {
                                        uint2 gw2 = __ldg(reinterpret_cast<const uint2*>(g_wout + er * 4));
                                        uint2 uw2 = __ldg(reinterpret_cast<const uint2*>(u_wout + er * 4));
                                        float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&gw2.x));
                                        float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&gw2.y));
                                        float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uw2.x));
                                        float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uw2.y));
                                        vg = fmaf(s_xout_g[cc][0], g0.x, fmaf(s_xout_g[cc][1], g0.y, fmaf(s_xout_g[cc][2], g1.x, fmaf(s_xout_g[cc][3], g1.y, vg))));
                                        vu = fmaf(s_xout_u[cc][0], u0.x, fmaf(s_xout_u[cc][1], u0.y, fmaf(s_xout_u[cc][2], u1.x, fmaf(s_xout_u[cc][3], u1.y, vu))));
                                    } else {
                                        for (int oj = 0; oj < n_out; ++oj) {
                                            vg = fmaf(s_xout_g[cc][oj], __half2float(g_wout[er * n_out + oj]), vg);
                                            vu = fmaf(s_xout_u[cc][oj], __half2float(u_wout[er * n_out + oj]), vu);
                                        }
                                    }
                                }
                                mid_out[(size_t)s_slots[cc] * N + row] = __float2half(ds_swiglu(vg, vu, swiglu_limit));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(256, 4) k_jangt_down_grouped_spark(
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

    int tid = threadIdx.x;
    int sub = tid >> 4;
    int slane = tid & 15;
    int n_tiles = (N + 15) >> 4;
    int total_tiles = n_grp * n_tiles;
    int n_groups8 = K >> 3;
    int lbit = slane * STEP_BITS;
    int lwi = lbit >> 5;
    int lsh = lbit & 31;
    bool aligned_u2 = ((W & 1) == 0);

    __shared__ int32_t s_tidx[2];
    __shared__ int32_t s_slots[16];
    __shared__ float s_xsc[16];
    __shared__ float s_xbias[16];
    __shared__ float s_xout[HAS_OUTLIERS ? 16 : 1][8];
    __shared__ alignas(16) uint32_t s_w[16][CHUNK_STRIDE];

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
                    *reinterpret_cast<uint2*>(&s_w[sub][u2i << 1]) = v;
                }
            }
            if (slane == 0) {
                int tail = w_chunk + rem_words;
                s_w[sub][rem_words] = (tail < W) ? (keep_l2 ? __ldg(dp + tail) : ld_s_u32(dp + tail)) : 0u;
            }
        } else {
            int lim_w = rem_words + 1;
#pragma unroll
            for (int it = 0; it < N_LD; ++it) {
                int wi = it * 16 + slane;
                if (wi < lim_w) {
                    int idx = w_chunk + wi;
                    s_w[sub][wi] = (idx < W) ? (keep_l2 ? __ldg(dp + idx) : ld_s_u32(dp + idx)) : 0u;
                }
            }
        }
        __syncwarp();
    };

    if (tid == 0) s_tidx[0] = atomicAdd(d_tile_ctr, 1);
    __syncthreads();

    for (int iter = 0; ; ++iter) {
        int tidx = s_tidx[iter & 1];
        if (tidx >= total_tiles) break;

        int grp = tidx / n_tiles;
        int nt = tidx - grp * n_tiles;
        int row = nt * 16 + sub;

        int e = grp_exp[grp];
        int cnt = grp_cnt[grp];
        if (tid < 16) {
            int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            s_slots[tid] = sl;
            s_xsc[tid] = (tid < cnt) ? mid_sc[sl] : 0.0f;
            s_xbias[tid] = (tid < cnt) ? mid_bias[sl] : 0.0f;
            if constexpr (HAS_OUTLIERS) {
                if (tid < cnt && n_out == 4 && pre_xout_dn) {
                    float4 xd = __ldg(reinterpret_cast<const float4*>(pre_xout_dn + (size_t)sl * 8));
                    s_xout[tid][0] = xd.x; s_xout[tid][1] = xd.y; s_xout[tid][2] = xd.z; s_xout[tid][3] = xd.w;
                }
            }
        } else if (tid == 16) {
            s_tidx[(iter + 1) & 1] = atomicAdd(d_tile_ctr, 1);
        }
        __syncthreads();

        if constexpr (HAS_OUTLIERS) {
            if (!(n_out == 4 && pre_xout_dn)) {
                if (pre_xout_dn && n_out <= 8) {
                    for (int idx = tid; idx < cnt * n_out; idx += 256) {
                        int c_i = idx / n_out;
                        int oj = idx - c_i * n_out;
                        s_xout[c_i][oj] = __ldg(pre_xout_dn + (size_t)s_slots[c_i] * 8 + oj);
                    }
                } else {
                    for (int idx = tid; idx < cnt * n_out; idx += 256) {
                        int c_i = idx / n_out;
                        int oj = idx - c_i * n_out;
                        int col = d_ocol ? d_ocol[(size_t)e * n_out + oj] : -1;
                        s_xout[c_i][oj] = (col >= 0) ? __half2float(mid_raw[(size_t)s_slots[c_i] * K + col]) : 0.0f;
                    }
                }
                __syncthreads();
            }
        }

        if (row < N) {
            size_t er = (size_t)e * N + row;
            const uint32_t* dp = d_packed + er * W;
            float ds = d_scale[er];

            if (cnt == 1) {
                const half2* xh = mid_h2 + (size_t)s_slots[0] * (K >> 1);
                float a0 = 0.0f;
                for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                    load_chunk(dp, g8_chunk);
                    half2 ah = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                    for (int sk = 0; sk < 4; ++sk) {
                        if (g8_chunk + sk * 16 >= n_groups8) break;
                        int g8 = g8_chunk + sk * 16 + slane;
                        if (g8 < n_groups8) {
                            int sw0 = sk * SUB_WORDS + lwi;
                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                            uint32_t w0 = s_w[sub][sw0];
                            uint32_t w1 = (lsh + SH3 + 12 > 32) ? s_w[sub][sw0 + 1] : 0u;
                            uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                            ah = __hfma2(decode_trellis_raw_h2<MULT>(b & 0xFFFu), *reinterpret_cast<const half2*>(&xv.x), ah);
                            ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.y), ah);
                            ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.z), ah);
                            ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), *reinterpret_cast<const half2*>(&xv.w), ah);
                        }
                    }
                    float2 f = __half22float2(ah);
                    a0 += f.x + f.y;
                    __syncwarp();
                }
                a0 += __shfl_xor_sync(0xffffffffu, a0, 8);
                a0 += __shfl_xor_sync(0xffffffffu, a0, 4);
                a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
                a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
                a0 = (a0 * s_xsc[0] + s_xbias[0]) * ds;
                if (slane == 0) {
                    if constexpr (HAS_OUTLIERS) {
                        if (n_out == 4) {
                            uint2 dw2 = __ldg(reinterpret_cast<const uint2*>(d_wout + er * 4));
                            float2 d0 = __half22float2(*reinterpret_cast<const half2*>(&dw2.x));
                            float2 d1 = __half22float2(*reinterpret_cast<const half2*>(&dw2.y));
                            a0 = fmaf(s_xout[0][0], d0.x, fmaf(s_xout[0][1], d0.y, fmaf(s_xout[0][2], d1.x, fmaf(s_xout[0][3], d1.y, a0))));
                        } else {
                            for (int oj = 0; oj < n_out; ++oj) {
                                a0 = fmaf(s_xout[0][oj], __half2float(d_wout[er * n_out + oj]), a0);
                            }
                        }
                    }
                    down_slot_out[(size_t)s_slots[0] * N + row] = __float2half(a0);
                }
            } else {
                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    int c_rem = min(4, cnt - c_base);
                    bool keep_l2 = (c_base + 4 < cnt);
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                        load_chunk(dp, g8_chunk, keep_l2);
                        half2 ah[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) ah[c] = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                        for (int sk = 0; sk < 4; ++sk) {
                            if (g8_chunk + sk * 16 >= n_groups8) break;
                            int g8 = g8_chunk + sk * 16 + slane;
                            if (g8 < n_groups8) {
                                int sw0 = sk * SUB_WORDS + lwi;
                                uint32_t w0 = s_w[sub][sw0];
                                uint32_t w1 = (lsh + SH3 + 12 > 32) ? s_w[sub][sw0 + 1] : 0u;
                                uint32_t b = (lsh == 0) ? w0 : __funnelshift_r(w0, w1, lsh);
                                half2 d0 = decode_trellis_raw_h2<MULT>(b & 0xFFFu);
                                half2 d1 = decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu);
                                half2 d2 = decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu);
                                half2 d3 = decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu);
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        uint4 xv = __ldg(reinterpret_cast<const uint4*>(mid_h2 + (size_t)s_slots[c_base + c] * (K >> 1) + g8 * 4));
                                        ah[c] = __hfma2(d0, *reinterpret_cast<const half2*>(&xv.x), ah[c]);
                                        ah[c] = __hfma2(d1, *reinterpret_cast<const half2*>(&xv.y), ah[c]);
                                        ah[c] = __hfma2(d2, *reinterpret_cast<const half2*>(&xv.z), ah[c]);
                                        ah[c] = __hfma2(d3, *reinterpret_cast<const half2*>(&xv.w), ah[c]);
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
                        __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            int cc = c_base + c;
                            float v = acc[c];
                            v += __shfl_xor_sync(0xffffffffu, v, 8);
                            v += __shfl_xor_sync(0xffffffffu, v, 4);
                            v += __shfl_xor_sync(0xffffffffu, v, 2);
                            v += __shfl_xor_sync(0xffffffffu, v, 1);
                            v = (v * s_xsc[cc] + s_xbias[cc]) * ds;
                            if (slane == 0) {
                                if constexpr (HAS_OUTLIERS) {
                                    if (n_out == 4) {
                                        uint2 dw2 = __ldg(reinterpret_cast<const uint2*>(d_wout + er * 4));
                                        float2 d0 = __half22float2(*reinterpret_cast<const half2*>(&dw2.x));
                                        float2 d1 = __half22float2(*reinterpret_cast<const half2*>(&dw2.y));
                                        v = fmaf(s_xout[cc][0], d0.x, fmaf(s_xout[cc][1], d0.y, fmaf(s_xout[cc][2], d1.x, fmaf(s_xout[cc][3], d1.y, v))));
                                    } else {
                                        for (int oj = 0; oj < n_out; ++oj) {
                                            v = fmaf(s_xout[cc][oj], __half2float(d_wout[er * n_out + oj]), v);
                                        }
                                    }
                                }
                                down_slot_out[(size_t)s_slots[cc] * N + row] = __float2half(v);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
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
__global__ void __launch_bounds__(128, (BITS >= 3) ? 4 : 8) k_jangh_down_grouped_spark(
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

    constexpr int LANES = (BITS >= 3) ? 4 : 8;
    constexpr int ROWS_WARP = 32 / LANES;
    constexpr int ROWS_CTA = 128 / LANES;
    constexpr int HALF_W = (BITS >= 3) ? (36 * BITS) : 1;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int sub = tid / LANES;
    int slane = tid & (LANES - 1);
    int r_in_warp = sub & (ROWS_WARP - 1);
    int n_tiles = (N + ROWS_CTA - 1) / ROWS_CTA;
    int total_tiles = n_grp * n_tiles;
    int pieces = K >> 5;
    int row_words = pieces * BITS;

    constexpr float kSubF = (BITS == 2) ? 513.5f : ((BITS == 3) ? 515.5f : 519.5f);
    constexpr float kAF = (BITS == 2) ? 0.8930000f : ((BITS == 3) ? 0.4712500f : 0.2405000f);
    constexpr float kBF = (BITS == 2) ? 0.0506500f : ((BITS == 3) ? 0.0116000f : 0.0021000f);
    half2 h_sub = __floats2half2_rn(kSubF, kSubF);
    half2 h_a = __floats2half2_rn(kAF, kAF);
    half2 h_b = __floats2half2_rn(kBF, kBF);

    __shared__ alignas(16) uint32_t s_w[4][ROWS_WARP * HALF_W];
    __shared__ alignas(16) half2 s_lut[(BITS == 3) ? 64 : ((BITS == 4) ? 256 : 2)];
    __shared__ int32_t s_tidx[2];
    __shared__ int32_t s_slots[16];
    __shared__ float s_xsc[16];

    if constexpr (BITS == 3) {
        if (tid < 64) s_lut[tid] = decode_jangh_pair_h2<3>((uint32_t)tid, h_sub, h_a, h_b);
    } else if constexpr (BITS == 4) {
        s_lut[tid] = decode_jangh_pair_h2<4>((uint32_t)tid, h_sub, h_a, h_b);
        s_lut[tid + 128] = decode_jangh_pair_h2<4>((uint32_t)(tid + 128), h_sub, h_a, h_b);
    }
    if (tid == 0) s_tidx[0] = atomicAdd(d_tile_ctr, 1);
    __syncthreads();

    for (int iter = 0; ; ++iter) {
        int tidx = s_tidx[iter & 1];
        if (tidx >= total_tiles) break;

        int grp = tidx / n_tiles;
        int nt = tidx - grp * n_tiles;
        int warp_row0 = nt * ROWS_CTA + warp * ROWS_WARP;
        int row = warp_row0 + r_in_warp;
        int safe_row = min(row, N - 1);
        int e = grp_exp[grp];
        int cnt = grp_cnt[grp];

        if (tid < 16) {
            int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            s_slots[tid] = sl;
            s_xsc[tid] = (tid < cnt) ? mid_sc[sl] : 0.0f;
        } else if (tid == 16) {
            s_tidx[(iter + 1) & 1] = atomicAdd(d_tile_ctr, 1);
        }
        __syncthreads();

        size_t er = (size_t)e * N + safe_row;
        const uint32_t* wr = tq2_packed + er * row_words;
        float rsc = __half2float(__ldg(tq2_scales + er));
        bool full_row_smem = (BITS >= 3) && (pieces == 36) && (warp_row0 + ROWS_WARP - 1 < N);
        bool chunk36_smem = (BITS >= 3) && (pieces == 72) && (warp_row0 + ROWS_WARP - 1 < N);

        if constexpr (BITS >= 3) {
            if (full_row_smem) {
                const uint4* wp4 = reinterpret_cast<const uint4*>(tq2_packed + ((size_t)e * N + warp_row0) * row_words);
                uint4* sp4 = reinterpret_cast<uint4*>(s_w[warp]);
                constexpr int TOTAL_U4 = (ROWS_WARP * 36 * BITS) >> 2;
#pragma unroll
                for (int u = lane; u < TOTAL_U4; u += 32) {
                    sp4[u] = ld_s_u4(wp4 + u);
                }
                __syncwarp();
            }
        }

        auto stage_chunk36 = [&](int pc_chunk, bool keep_l2) {
            if constexpr (BITS >= 3) {
                if (chunk36_smem) {
                    constexpr int ROW_U4 = (36 * BITS) >> 2;
                    const uint32_t* base_e = tq2_packed + ((size_t)e * N + warp_row0) * row_words + pc_chunk * BITS;
#pragma unroll
                    for (int r = 0; r < ROWS_WARP; ++r) {
                        const uint4* rp4 = reinterpret_cast<const uint4*>(base_e + (size_t)r * row_words);
                        uint4* dp4 = reinterpret_cast<uint4*>(s_w[warp] + r * HALF_W);
#pragma unroll
                        for (int u = lane; u < ROW_U4; u += 32) {
                            dp4[u] = keep_l2 ? __ldg(rp4 + u) : ld_s_u4(rp4 + u);
                        }
                    }
                    __syncwarp();
                }
            }
        };

        if constexpr (BITS >= 3) {
            auto load_w = [&](int pc, int pc_chunk, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
                if constexpr (BITS == 3) {
                    if (full_row_smem || chunk36_smem) {
                        const uint32_t* sp = s_w[warp] + r_in_warp * HALF_W + (pc - pc_chunk) * 3;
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
                        wv = *reinterpret_cast<const uint4*>(s_w[warp] + r_in_warp * HALF_W + (pc - pc_chunk) * 4);
                    } else {
                        wv = __ldg(reinterpret_cast<const uint4*>(wr + pc * 4));
                    }
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                }
            };
            auto lut_q = [&](int q, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                             half2& p0, half2& p1, half2& p2, half2& p3) {
                if constexpr (BITS == 3) {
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

            if (cnt == 1) {
                const half2* xbase = mid_h2 + (size_t)s_slots[0] * (K >> 1);
                float acc0 = 0.0f;
                for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += 36) {
                    if (chunk36_smem) stage_chunk36(pc_chunk, false);
                    int chunk_end = min(pieces, pc_chunk + 36);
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
                if (slane == 0 && row < N) down_slot_out[(size_t)s_slots[0] * N + row] = __float2half(acc0 * rsc * s_xsc[0]);
            } else if (cnt == 2) {
                const half2* xb0 = mid_h2 + (size_t)s_slots[0] * (K >> 1);
                const half2* xb1 = mid_h2 + (size_t)s_slots[1] * (K >> 1);
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += 36) {
                    if (chunk36_smem) stage_chunk36(pc_chunk, false);
                    int chunk_end = min(pieces, pc_chunk + 36);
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
                    down_slot_out[(size_t)s_slots[0] * N + row] = __float2half(acc0 * rsc * s_xsc[0]);
                    down_slot_out[(size_t)s_slots[1] * N + row] = __float2half(acc1 * rsc * s_xsc[1]);
                }
            } else {
                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    int c_rem = min(4, cnt - c_base);
                    bool keep_l2 = (c_base + 4 < cnt);
                    const half2* xb[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        xb[c] = (c < c_rem) ? (mid_h2 + (size_t)s_slots[c_base + c] * (K >> 1)) : nullptr;
                    }
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int pc_chunk = 0; pc_chunk < pieces; pc_chunk += 36) {
                        if (chunk36_smem) stage_chunk36(pc_chunk, keep_l2);
                        int chunk_end = min(pieces, pc_chunk + 36);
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
                            int cc = c_base + c;
                            float v = acc[c];
                            v += __shfl_xor_sync(0xffffffffu, v, 2);
                            v += __shfl_xor_sync(0xffffffffu, v, 1);
                            if (slane == 0 && row < N) down_slot_out[(size_t)s_slots[cc] * N + row] = __float2half(v * rsc * s_xsc[cc]);
                        }
                    }
                }
            }
        } else {
            auto decode_direct = [&](int pc, bool keep_l2, half2 wh[16]) {
                uint2 w = keep_l2 ? __ldg(reinterpret_cast<const uint2*>(wr + pc * 2)) : ld_s_u2(wr + pc * 2);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    wh[i] = decode_jangh_pair_h2<2>(w.x >> (i * 4), h_sub, h_a, h_b);
                    wh[8 + i] = decode_jangh_pair_h2<2>(w.y >> (i * 4), h_sub, h_a, h_b);
                }
            };
            for (int c_base = 0; c_base < cnt; c_base += 4) {
                int c_rem = min(4, cnt - c_base);
                bool keep_l2 = (c_base + 4 < cnt);
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int pc0 = 0; pc0 < pieces; pc0 += LANES) {
                    int pc = pc0 + slane;
                    if (pc < pieces) {
                        half2 wh[16];
                        decode_direct(pc, keep_l2, wh);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                const uint4* xp = reinterpret_cast<const uint4*>(mid_h2 + (size_t)s_slots[c_base + c] * (K >> 1) + pc * 16);
                                half2 sum_h = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    uint4 xv = __ldg(xp + q);
                                    sum_h = __hfma2(wh[q * 4 + 0], *reinterpret_cast<const half2*>(&xv.x), sum_h);
                                    sum_h = __hfma2(wh[q * 4 + 1], *reinterpret_cast<const half2*>(&xv.y), sum_h);
                                    sum_h = __hfma2(wh[q * 4 + 2], *reinterpret_cast<const half2*>(&xv.z), sum_h);
                                    sum_h = __hfma2(wh[q * 4 + 3], *reinterpret_cast<const half2*>(&xv.w), sum_h);
                                }
                                float2 f = __half22float2(sum_h);
                                acc[c] += f.x + f.y;
                            }
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < c_rem) {
                        int cc = c_base + c;
                        float v = acc[c];
                        v += __shfl_xor_sync(0xffffffffu, v, 4);
                        v += __shfl_xor_sync(0xffffffffu, v, 2);
                        v += __shfl_xor_sync(0xffffffffu, v, 1);
                        if (slane == 0 && row < N) down_slot_out[(size_t)s_slots[cc] * N + row] = __float2half(v * rsc * s_xsc[cc]);
                    }
                }
            }
        }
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
    if (has_out) {
        switch (bits_x2) {
            case 2: k_jangt_pair_swiglu_grouped_spark<8, 2, 4, 6, 590428815u, true><<<grid, 256, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 3: k_jangt_pair_swiglu_grouped_spark<12, 2, 6, 8, 2124823417u, true><<<grid, 256, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 4: k_jangt_pair_swiglu_grouped_spark<16, 4, 8, 12, 636231159u, true><<<grid, 256, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 5: k_jangt_pair_swiglu_grouped_spark<20, 4, 10, 14, 636231159u, true><<<grid, 256, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            default: k_jangt_pair_swiglu_grouped_spark<24, 6, 12, 18, 668265263u, true><<<grid, 256, 0, s>>>(x_h2, x_sc, x_bias, x_raw, pre_xout_g, pre_xout_u, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
        }
    } else {
        switch (bits_x2) {
            case 2: k_jangt_pair_swiglu_grouped_spark<8, 2, 4, 6, 590428815u, false><<<grid, 256, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 3: k_jangt_pair_swiglu_grouped_spark<12, 2, 6, 8, 2124823417u, false><<<grid, 256, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 4: k_jangt_pair_swiglu_grouped_spark<16, 4, 8, 12, 636231159u, false><<<grid, 256, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            case 5: k_jangt_pair_swiglu_grouped_spark<20, 4, 10, 14, 636231159u, false><<<grid, 256, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
            default: k_jangt_pair_swiglu_grouped_spark<24, 6, 12, 18, 668265263u, false><<<grid, 256, 0, s>>>(x_h2, x_sc, x_bias, x_raw, nullptr, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 0, gp, gs, goc, gwo, up, us, uoc, uwo, mid_out, N, K, W, topk, n_out, swiglu_lim, x_per_route); break;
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
    if (has_out) {
        switch (bits_x2) {
            case 2: k_jangt_down_grouped_spark<8, 2, 4, 6, 590428815u, true><<<grid, 256, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 3: k_jangt_down_grouped_spark<12, 2, 6, 8, 2124823417u, true><<<grid, 256, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 4: k_jangt_down_grouped_spark<16, 4, 8, 12, 636231159u, true><<<grid, 256, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 5: k_jangt_down_grouped_spark<20, 4, 10, 14, 636231159u, true><<<grid, 256, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            default: k_jangt_down_grouped_spark<24, 6, 12, 18, 668265263u, true><<<grid, 256, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, pre_xout_dn, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
        }
    } else {
        switch (bits_x2) {
            case 2: k_jangt_down_grouped_spark<8, 2, 4, 6, 590428815u, false><<<grid, 256, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 3: k_jangt_down_grouped_spark<12, 2, 6, 8, 2124823417u, false><<<grid, 256, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 4: k_jangt_down_grouped_spark<16, 4, 8, 12, 636231159u, false><<<grid, 256, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            case 5: k_jangt_down_grouped_spark<20, 4, 10, 14, 636231159u, false><<<grid, 256, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
            default: k_jangt_down_grouped_spark<24, 6, 12, 18, 668265263u, false><<<grid, 256, 0, s>>>(mid_h2, mid_sc, mid_bias, mid_raw, nullptr, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, dp, ds, doc, dwo, out, N, K, W, n_out); break;
        }
    }
}

constexpr int kRadCertHeadMaxCands = 4096;

struct CertHeadScratch {
    float* d_x_sq = nullptr;
    float* d_dx_sq = nullptr;
    float* d_x_l2 = nullptr;
    float* d_dx_l2 = nullptr;
    int32_t* d_seed_id = nullptr;
    int32_t* d_cand_cnt = nullptr;
    int32_t* d_cand_ids = nullptr;
    bool ready = false;
    void ensure() {
        if (ready) return;
        cudaMalloc(&d_x_sq, 32ULL * sizeof(float));
        cudaMalloc(&d_dx_sq, 32ULL * sizeof(float));
        cudaMalloc(&d_x_l2, 32ULL * sizeof(float));
        cudaMalloc(&d_dx_l2, 32ULL * sizeof(float));
        cudaMalloc(&d_seed_id, 32ULL * sizeof(int32_t));
        cudaMalloc(&d_cand_cnt, 32ULL * sizeof(int32_t));
        cudaMalloc(&d_cand_ids, 32ULL * kRadCertHeadMaxCands * sizeof(int32_t));
        ready = true;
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
    float* __restrict__ d_row_err_l2,
    float* __restrict__ d_row_w_l2,
    int N,
    int K
) {
    int K_blk = K >> 5;
    int K_tile = K_blk >> 2;
    size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)N * K_blk;
    if (blk >= tot) return;
    int r = (int)(blk / K_blk);
    int kb = (int)(blk - (size_t)r * K_blk);
    int g64 = kb >> 1;
    int groups = K >> 6;
    int row_words = (K * BITS) >> 5;
    float s = __bfloat162float(sc[(size_t)r * groups + g64]);
    float b = __bfloat162float(bi[(size_t)r * groups + g64]);
    const uint32_t* wr = w + (size_t)r * row_words;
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

    int tile_n = r >> 3;
    int g = r & 7;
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
    if (d_row_err_l2 && d_row_w_l2) {
        atomicAdd(d_row_err_l2 + r, e2);
        atomicAdd(d_row_w_l2 + r, w2);
    }
}

__global__ void __launch_bounds__(256, 4) k_sqrt_f32_pair(float* __restrict__ a, float* __restrict__ b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        a[i] = sqrtf(fmaxf(a[i], 0.0f));
        b[i] = sqrtf(fmaxf(b[i], 0.0f));
    }
}

__global__ void __launch_bounds__(32, 1) k_cert_head_zero_init(
    float* __restrict__ d_x_sq,
    float* __restrict__ d_dx_sq,
    int32_t* __restrict__ d_cand_cnt,
    int M
) {
    int tid = threadIdx.x;
    if (tid < M) {
        d_x_sq[tid] = 0.0f;
        d_dx_sq[tid] = 0.0f;
        d_cand_cnt[tid] = 0;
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
        atomicAdd(d_x_sq + m, x2);
        atomicAdd(d_dx_sq + m, dx2);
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
__global__ void __launch_bounds__(256, 4) k_cert_head_seed_lb_f16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const half* __restrict__ x,
    half* __restrict__ logits,
    const float* __restrict__ d_x_sq,
    const float* __restrict__ d_dx_sq,
    float* __restrict__ d_x_l2,
    float* __restrict__ d_dx_l2,
    float* __restrict__ d_lb,
    int32_t* __restrict__ d_seed_id,
    int M,
    int N,
    int K
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const half* row = logits + (size_t)m * N;

    float best_v = -1e30f;
    int32_t best_i = 0;
    int n8 = N >> 3;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (int i = tid; i < n8; i += 256) {
        uint4 v = __ldg(row8 + i);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        int32_t base = i << 3;
        float arr[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (arr[k] > best_v || (arr[k] == best_v && base + k < best_i)) {
                best_v = arr[k];
                best_i = base + k;
            }
        }
    }
    for (int i = (n8 << 3) + tid; i < N; i += 256) {
        float v = __half2float(__ldg(row + i));
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (s_v[tid + st] > s_v[tid] || (s_v[tid + st] == s_v[tid] && s_i[tid + st] < s_i[tid])) {
                s_v[tid] = s_v[tid + st];
                s_i[tid] = s_i[tid + st];
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        int32_t v_seed = s_i[0];
        float ex = affine_row_dot_exact_f16<BITS>(w, sc, bi, x + (size_t)m * K, v_seed, K, tid);
        if (tid == 0) {
            logits[(size_t)m * N + v_seed] = __float2half(ex);
            d_seed_id[m] = v_seed;
            d_lb[m] = ex - 0.02f;
            d_x_l2[m] = sqrtf(fmaxf(d_x_sq[m], 0.0f));
            d_dx_l2[m] = sqrtf(fmaxf(d_dx_sq[m], 0.0f));
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_cert_head_filter_f16(
    const half* __restrict__ logits,
    const float* __restrict__ row_err_l2,
    const float* __restrict__ row_w_l2,
    const float* __restrict__ d_x_l2,
    const float* __restrict__ d_dx_l2,
    const float* __restrict__ d_lb,
    const float* __restrict__ d_lb_peer,
    const int32_t* __restrict__ d_seed_id,
    int32_t* __restrict__ d_cand_cnt,
    int32_t* __restrict__ d_cand_ids,
    int M,
    int N
) {
    int m = blockIdx.y;
    if (m >= M) return;
    float xl2 = d_x_l2[m];
    float dxl2 = d_dx_l2[m];
    float lb = (d_lb_peer != nullptr) ? fmaxf(d_lb[m], d_lb_peer[m]) : d_lb[m];
    int32_t sid = d_seed_id[m];
    const half* row = logits + (size_t)m * N;
    int32_t* cids = d_cand_ids + (size_t)m * kRadCertHeadMaxCands;

    int stride = gridDim.x * 256;
    for (int v = blockIdx.x * 256 + threadIdx.x; v < N; v += stride) {
        if (v == sid) continue;
        float approx = __half2float(__ldg(row + v));
        float bound = 1.005f * fmaf(xl2, __ldg(row_err_l2 + v), dxl2 * __ldg(row_w_l2 + v)) + 0.03f;
        if (!(approx + bound < lb)) {
            int pos = atomicAdd(d_cand_cnt + m, 1);
            if (pos < kRadCertHeadMaxCands) cids[pos] = v;
        }
    }
}

template <int BITS>
__global__ void __launch_bounds__(128, 4) k_cert_head_rescore_f16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const half* __restrict__ x,
    half* __restrict__ logits,
    const float* __restrict__ row_err_l2,
    const float* __restrict__ row_w_l2,
    const float* __restrict__ d_x_l2,
    const float* __restrict__ d_dx_l2,
    const float* __restrict__ d_lb,
    const float* __restrict__ d_lb_peer,
    const int32_t* __restrict__ d_seed_id,
    const int32_t* __restrict__ d_cand_cnt,
    const int32_t* __restrict__ d_cand_ids,
    int M,
    int N,
    int K
) {
    int m = blockIdx.y;
    if (m >= M) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gw = blockIdx.x * 4 + warp;
    int n_warps = gridDim.x * 4;
    int cnt = d_cand_cnt[m];
    const half* xr = x + (size_t)m * K;
    half* out_row = logits + (size_t)m * N;

    if (cnt <= kRadCertHeadMaxCands) {
        const int32_t* cids = d_cand_ids + (size_t)m * kRadCertHeadMaxCands;
        for (int i = gw; i < cnt; i += n_warps) {
            int v = cids[i];
            float ex = affine_row_dot_exact_f16<BITS>(w, sc, bi, xr, v, K, lane);
            if (lane == 0) out_row[v] = __float2half(ex);
        }
    } else {
        float xl2 = d_x_l2[m];
        float dxl2 = d_dx_l2[m];
        float lb = (d_lb_peer != nullptr) ? fmaxf(d_lb[m], d_lb_peer[m]) : d_lb[m];
        int32_t sid = d_seed_id[m];
        for (int v = gw; v < N; v += n_warps) {
            if (v == sid) continue;
            float approx = __half2float(__ldg(out_row + v));
            float bound = 1.005f * fmaf(xl2, __ldg(row_err_l2 + v), dxl2 * __ldg(row_w_l2 + v)) + 0.03f;
            if (!(approx + bound < lb)) {
                float ex = affine_row_dot_exact_f16<BITS>(w, sc, bi, xr, v, K, lane);
                if (lane == 0) out_row[v] = __float2half(ex);
            }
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
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    k_quant_f16_row_i8<<<M, 256, 0, stream>>>((const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, M, K);
    int grid = (E + 7) / 8;
    if (M <= 16) {
        k_moe_router_tc_i8_scores<1><<<grid, 256, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, (const int8_t*)gate_w_i8, (const float*)gate_s_i8,
            (const float*)gate_bias, (float*)raw_scores, (float*)sel_scores, M, E, K
        );
    } else {
        k_moe_router_tc_i8_scores<2><<<grid, 256, 0, stream>>>(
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

void rad_cuda_janght_mxfp8_dual_swiglu_f16(
    const void* x_f16,
    const void* wg_fp8,
    const void* sg_raw,
    const void* sg_swz,
    const void* wg_i4,
    const void* sg_i4,
    const void* wu_fp8,
    const void* su_raw,
    const void* su_swz,
    const void* wu_i4,
    const void* su_i4,
    void* y_out_f16,
    int M,
    int K,
    int N,
    float swiglu_lim,
    cudaStream_t stream
) {
    if (M <= 32 && wg_i4 && sg_i4 && wu_i4 && su_i4 && (K & 127) == 0 && (N & 7) == 0) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int K_blk = K >> 5;
        int tot_warps = M * K_blk;
        k_quant_f16_to_i8_eo_g32<<<(tot_warps + 7) / 8, 256, 0, stream>>>(
            (const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, M, K
        );
        int grid = (N + 7) / 8;
        if (M <= 16) {
            k_int4_g32_tc_fused_gu_swiglu_f16<1><<<grid, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)wg_i4, (const half*)sg_i4,
                (const uint32_t*)wu_i4, (const half*)su_i4,
                (half*)y_out_f16, M, N, K, swiglu_lim
            );
        } else {
            k_int4_g32_tc_fused_gu_swiglu_f16<2><<<grid, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)wg_i4, (const half*)sg_i4,
                (const uint32_t*)wu_i4, (const half*)su_i4,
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
            int tot_warps = M_pad * K_blk_pad;
            const half* xm = (const half*)x_f16 + (size_t)m0 * K;
            half* ym = (half*)y_out_f16 + (size_t)m0 * N;
            k_quant_f16_to_mxfp8_128x4<<<(tot_warps + 7) / 8, 256, 0, stream>>>(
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
    rad_cuda_janght_mxfp8_gemm_f16(x_f16, wg_fp8, sg_raw, sg_swz, wg_i4, sg_i4, nullptr, y_out_f16, M, K, N, 0, 0.0f, stream);
    rad_cuda_janght_mxfp8_gemm_f16(x_f16, wu_fp8, su_raw, su_swz, wu_i4, su_i4, y_out_f16, y_out_f16, M, K, N, 0, swiglu_lim, stream);
}

void rad_cuda_janght_mxfp8_dual_proj_f16(
    const void* x_f16,
    const void* w1_fp8,
    const void* s1_raw,
    const void* s1_swz,
    const void* w1_i4,
    const void* s1_i4,
    void* y1_f16,
    int N1,
    const void* w2_fp8,
    const void* s2_raw,
    const void* s2_swz,
    const void* w2_i4,
    const void* s2_i4,
    void* y2_f16,
    int N2,
    int M,
    int K,
    cudaStream_t stream
) {
    if (M <= 32 && w1_i4 && s1_i4 && w2_i4 && s2_i4 && (K & 127) == 0 && (N1 & 7) == 0 && (N2 & 7) == 0) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int K_blk = K >> 5;
        int tot_warps = M * K_blk;
        k_quant_f16_to_i8_eo_g32<<<(tot_warps + 7) / 8, 256, 0, stream>>>(
            (const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, M, K
        );
        int grid = (N1 + N2) >> 3;
        if (M <= 16) {
            k_int4_g32_tc_dual_f16<1><<<grid, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w1_i4, (const half*)s1_i4, (half*)y1_f16, N1,
                (const uint32_t*)w2_i4, (const half*)s2_i4, (half*)y2_f16, N2,
                M, K
            );
        } else {
            k_int4_g32_tc_dual_f16<2><<<grid, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w1_i4, (const half*)s1_i4, (half*)y1_f16, N1,
                (const uint32_t*)w2_i4, (const half*)s2_i4, (half*)y2_f16, N2,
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
            int tot_warps = M_pad * K_blk_pad;
            const half* xm = (const half*)x_f16 + (size_t)m0 * K;
            half* y1m = (half*)y1_f16 + (size_t)m0 * N1;
            half* y2m = (half*)y2_f16 + (size_t)m0 * N2;
            k_quant_f16_to_mxfp8_128x4<<<(tot_warps + 7) / 8, 256, 0, stream>>>(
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
    rad_cuda_janght_mxfp8_gemm_f16(x_f16, w1_fp8, s1_raw, s1_swz, w1_i4, s1_i4, nullptr, y1_f16, M, K, N1, 0, 0.0f, stream);
    rad_cuda_janght_mxfp8_gemm_f16(x_f16, w2_fp8, s2_raw, s2_swz, w2_i4, s2_i4, nullptr, y2_f16, M, K, N2, 0, 0.0f, stream);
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
    for (int m0 = 0; m0 < M; m0 += 16) {
        int sub = (M - m0 < 16) ? (M - m0) : 16;
        const half* xm = (const half*)x_f16 + (size_t)m0 * K;
        half* ym = (half*)logits_f16 + (size_t)m0 * N;
        if (bits == 8) {
            if (sub <= 1) k_affine_lm_head_f16<8, 1><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 4) k_affine_lm_head_f16<8, 4><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 8) k_affine_lm_head_f16<8, 8><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else k_affine_lm_head_f16<8, 16><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
        } else {
            if (sub <= 1) k_affine_lm_head_f16<6, 1><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 4) k_affine_lm_head_f16<6, 4><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else if (sub <= 8) k_affine_lm_head_f16<6, 8><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
            else k_affine_lm_head_f16<6, 16><<<grid, 256, 0, stream>>>((const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases, xm, ym, sub, N, K);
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
    k_dspark_extract_top512_f16<<<M, 256, 0, stream>>>(
        (const half*)screen_logits_f16, (int32_t*)cand_ids, M, N
    );
    dim3 rgrid(256, M);
    if (bits == 8) {
        k_dspark_rescore_affine_f16<8><<<rgrid, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, (const int32_t*)cand_ids, (float*)cand_scores, M, N, K
        );
    } else {
        k_dspark_rescore_affine_f16<6><<<rgrid, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, (const int32_t*)cand_ids, (float*)cand_scores, M, N, K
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
    int N,
    int K,
    cudaStream_t stream
) {
    size_t tot = (size_t)N * (K >> 5);
    k_mxfp8_to_int4_g32_swz<<<(int)((tot + 255) / 256), 256, 0, stream>>>(
        (const uint8_t*)w_fp8, (const uint8_t*)w_sc, (uint32_t*)w_i4, (half*)s_i4, N, K
    );
}

void rad_cuda_janght_mxfp8_gemm_f16(
    const void* x_f16,
    const void* w_fp8,
    const void* w_sc_raw,
    const void* w_sc_swz,
    const void* w_i4,
    const void* s_i4,
    const void* gate_in,
    void* y_f16,
    int M,
    int K,
    int N,
    int add_to_y,
    float swiglu_lim,
    cudaStream_t stream
) {
    if (M <= 32 && w_i4 && s_i4) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int K_blk = K >> 5;
        int tot_warps = M * K_blk;
        k_quant_f16_to_i8_eo_g32<<<(tot_warps + 7) / 8, 256, 0, stream>>>(
            (const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, M, K
        );
        int grid = (N + 7) / 8;
        if ((K & 127) == 0 && (N & 7) == 0) {
            if (M <= 16) {
                if (N >= 8192) {
                    k_int4_g32_tc_m16n8k32_f16<1, 4, 2><<<(N + 63) / 64, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
                } else if (N <= 2304 && K >= 1024) {
                    k_int4_g32_tc_sk4_f16<1><<<(N + 7) / 8, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
                } else if (N <= 2304) {
                    k_int4_g32_tc_m16n8k32_f16<1, 1, 1><<<(N + 7) / 8, 32, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
                } else if (M >= 5 && (N & 31) == 0) {
                    k_int4_g32_tc_m16n8k32_f16<1, 4, 1><<<(N + 31) / 32, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
                } else {
                    k_int4_g32_tc_m16n8k32_f16<1, 2, 1><<<(N + 15) / 16, 64, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
                }
            } else {
                if (N >= 8192) {
                    k_int4_g32_tc_m16n8k32_f16<2, 4, 2><<<(N + 63) / 64, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
                } else if (N <= 2304 && K >= 1024) {
                    k_int4_g32_tc_sk4_f16<2><<<(N + 7) / 8, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
                } else if (N <= 2304) {
                    k_int4_g32_tc_m16n8k32_f16<2, 1, 1><<<(N + 7) / 8, 32, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
                } else if ((N & 31) == 0) {
                    k_int4_g32_tc_m16n8k32_f16<2, 4, 1><<<(N + 31) / 32, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
                } else {
                    k_int4_g32_tc_m16n8k32_f16<2, 2, 1><<<(N + 15) / 16, 64, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
                }
            }
        }
        else if (M <= 1) k_int4_g32_dp4a_f16<1, 8><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        else if (M <= 4) k_int4_g32_dp4a_f16<4, 8><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        else if (M <= 8) k_int4_g32_dp4a_f16<8, 8><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        else if (M <= 12) k_int4_g32_dp4a_f16_l2<12, 8, false><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        else {
            int m1 = M - 12;
            k_int4_g32_dp4a_f16_l2<12, 8, true><<<grid, 256, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, 12, N, K, add_to_y, swiglu_lim);
            k_int4_g32_dp4a_f16_l2<12, 8, false><<<grid, 256, 0, stream>>>(
                sb.d_x_i8 + (size_t)12 * K, sb.d_x_i8_sc + (size_t)12 * K_blk, sb.d_x_sum8 + (size_t)12 * K_blk,
                (const uint32_t*)w_i4, (const half*)s_i4,
                gate_in ? ((const half*)gate_in + (size_t)12 * N) : nullptr,
                (half*)y_f16 + (size_t)12 * N, m1, N, K, add_to_y, swiglu_lim
            );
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
    int W_gu = jangt_words_for_k_host(K_gu, gu_bits_x2);
    int W_dn = dn_is_jangh ? ((I_rank * dn_param) / 32) : jangt_words_for_k_host(I_rank, dn_param);
    int routes = M * topk;
    MoeWs& ws = get_moe_ws((size_t)routes);
    int gu_nout = (g_nout > u_nout) ? g_nout : u_nout;
    bool gu_has_out = (gu_nout > 0 && (g_ocol != nullptr || u_ocol != nullptr));
    bool dn_has_out = (!dn_is_jangh && d_nout > 0 && d_ocol != nullptr);

    if (M <= 48) {
        JangtConsts jc_gu = get_jangt_consts(gu_bits_x2);
        bool x_per_route = (g_ocol != nullptr && g_nout > 0);
        int x_prep_rows = x_per_route ? routes : M;
        bool pre_gu_out = gu_has_out && x_per_route && (gu_nout <= 8) && (ws.xout_g != nullptr) && (ws.xout_u != nullptr);
        k_jangt_prep_x_h2<<<x_prep_rows, 256, 0, stream>>>(
            (const half*)x_f16, (const float*)g_su, nullptr,
            (const int32_t*)g_ocol, pre_gu_out ? (const int32_t*)u_ocol : nullptr, topk_ids,
            ws.x_h2, ws.x_sc, ws.x_bias,
            pre_gu_out ? ws.xout_g : nullptr, pre_gu_out ? ws.xout_u : nullptr,
            jc_gu.mu0, jc_gu.mu1, jc_gu.isd0, jc_gu.isd1,
            K_gu, x_prep_rows, topk, g_nout, x_per_route, false
        );
        if (ws.sm_count <= 64 && routes <= 384 && (I_rank <= 1536 || (gu_bits_x2 >= 4 && !(dn_is_jangh && dn_param <= 2)))) {
            k_group_decode_experts_spark<<<1, 256, 0, stream>>>(
                topk_ids, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr, routes, E
            );
            int gu_grid = ws.sm_count * 4;
            dispatch_jangt_gu_spark(
                gu_bits_x2, gu_has_out,
                ws.x_h2, ws.x_sc, ws.x_bias, (const half*)x_f16,
                pre_gu_out ? ws.xout_g : nullptr, pre_gu_out ? ws.xout_u : nullptr, ws,
                (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
                (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
                (half*)moe_act_f16, I_rank, K_gu, W_gu, topk, gu_nout, swiglu_lim, x_per_route, gu_grid, stream
            );
            if (dn_is_jangh) {
                int dn_grid = (dn_param >= 3) ? (ws.sm_count * 4) : (ws.sm_count * 8);
                k_jangh_prep_x_h2<<<routes, 256, 0, stream>>>(
                    (const half*)moe_act_f16, ws.mid_h2, ws.mid_sc, I_rank, routes
                );
                if (dn_param == 2) k_jangh_down_grouped_spark<2><<<dn_grid, 128, 0, stream>>>(ws.mid_h2, ws.mid_sc, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
                else if (dn_param == 3) k_jangh_down_grouped_spark<3><<<dn_grid, 128, 0, stream>>>(ws.mid_h2, ws.mid_sc, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
                else k_jangh_down_grouped_spark<4><<<dn_grid, 128, 0, stream>>>(ws.mid_h2, ws.mid_sc, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps, ws.d_tile_ctr + 1, (const uint32_t*)d_packed, (const half*)d_scale, (half*)moe_outs_f16, K_gu, I_rank);
            } else {
                int dn_grid = ws.sm_count * 4;
                JangtConsts jc_dn = get_jangt_consts(dn_param);
                bool dn_per_route = (d_cs != nullptr || (d_ocol != nullptr && d_nout > 0));
                bool pre_dn_out = dn_has_out && dn_per_route && (d_nout <= 8) && (ws.xout_dn != nullptr);
                k_jangt_prep_x_h2<<<routes, 256, 0, stream>>>(
                    (const half*)moe_act_f16, (const float*)d_su, (const float*)d_cs,
                    (const int32_t*)d_ocol, nullptr, topk_ids,
                    ws.mid_h2, ws.mid_sc, ws.mid_bias,
                    pre_dn_out ? ws.xout_dn : nullptr, nullptr,
                    jc_dn.mu0, jc_dn.mu1, jc_dn.isd0, jc_dn.isd1,
                    I_rank, routes, topk, d_nout, dn_per_route, true
                );
                dispatch_jangt_down_spark(
                    dn_param, dn_has_out, ws.mid_h2, ws.mid_sc, ws.mid_bias, (const half*)moe_act_f16,
                    pre_dn_out ? ws.xout_dn : nullptr, ws,
                    (const uint32_t*)d_packed, (const float*)d_scale, (const int32_t*)d_ocol, (const half*)d_wout,
                    (half*)moe_outs_f16, K_gu, I_rank, W_dn, d_nout, dn_grid, stream
                );
            }
            if (wait_ev) cudaStreamWaitEvent(stream, (cudaEvent_t)wait_ev, 0);
            dim3 cg(((K_gu >> 3) + 255) / 256, M);
            k_moe_combine_f16<<<cg, 256, 0, stream>>>(
                (const half*)moe_outs_f16, nullptr, topk_wts, (const half*)shared_out_f16, (half*)y_out_f16, M, K_gu, topk
            );
            return;
        }

        int grid_s1 = ws.sm_count * 8;
        int grid_dn = ws.sm_count * 5;
        if (M == 1) {
            dispatch_jangt_gu_s1(
                gu_bits_x2, gu_has_out,
                ws.x_h2, ws.x_sc, ws.x_bias, (const half*)x_f16,
                topk_ids, nullptr, ws.d_num_grps,
                (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
                (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
                (half*)moe_act_f16, I_rank, K_gu, W_gu, routes, topk, gu_nout, swiglu_lim,
                x_per_route, 1, grid_s1, stream
            );
            if (dn_is_jangh) {
                k_jangh_prep_x_h2<<<routes, 256, 0, stream>>>(
                    (const half*)moe_act_f16, ws.mid_h2, ws.mid_sc, I_rank, routes
                );
                dispatch_jangh_down_tc<1>(
                    dn_param, ws.mid_h2, ws.mid_sc,
                    topk_ids, nullptr, nullptr, nullptr, ws.d_num_grps,
                    (const uint32_t*)d_packed, (const half*)d_scale,
                    (half*)moe_outs_f16, K_gu, I_rank, routes, grid_dn, stream
                );
            } else {
                JangtConsts jc_dn = get_jangt_consts(dn_param);
                bool dn_per_route = (d_cs != nullptr || (d_ocol != nullptr && d_nout > 0));
                k_jangt_prep_x_h2<<<routes, 256, 0, stream>>>(
                    (const half*)moe_act_f16, (const float*)d_su, (const float*)d_cs,
                    (const int32_t*)d_ocol, nullptr, topk_ids,
                    ws.mid_h2, ws.mid_sc, ws.mid_bias, nullptr, nullptr,
                    jc_dn.mu0, jc_dn.mu1, jc_dn.isd0, jc_dn.isd1,
                    I_rank, routes, topk, d_nout, dn_per_route, true
                );
                dispatch_jangt_down_tc<1>(
                    dn_param, dn_has_out, ws.mid_h2, ws.mid_sc, ws.mid_bias, (const half*)moe_act_f16,
                    topk_ids, nullptr, nullptr, nullptr, ws.d_num_grps,
                    (const uint32_t*)d_packed, (const float*)d_scale, (const int32_t*)d_ocol, (const half*)d_wout,
                    (half*)moe_outs_f16, K_gu, I_rank, W_dn, routes, d_nout, grid_dn, stream
                );
            }
        } else {
            k_group_decode_experts<<<1, 256, 0, stream>>>(
                topk_ids, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.grp1_exp, ws.grp1_slot, ws.d_num_grps, routes, E
            );
            int grid_grp = ws.sm_count * 5;
            dispatch_jangt_gu_s1(
                gu_bits_x2, gu_has_out,
                ws.x_h2, ws.x_sc, ws.x_bias, (const half*)x_f16,
                ws.grp1_exp, ws.grp1_slot, ws.d_num_grps,
                (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
                (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
                (half*)moe_act_f16, I_rank, K_gu, W_gu, routes, topk, gu_nout, swiglu_lim,
                x_per_route, 2, grid_s1, stream
            );
            dispatch_jangt_gu_grp(
                gu_bits_x2, gu_has_out,
                ws.x_h2, ws.x_sc, ws.x_bias, (const half*)x_f16, ws,
                (const uint32_t*)g_packed, (const float*)g_scale, (const int32_t*)g_ocol, (const half*)g_wout,
                (const uint32_t*)u_packed, (const float*)u_scale, (const int32_t*)u_ocol, (const half*)u_wout,
                (half*)moe_act_f16, I_rank, K_gu, W_gu, topk, gu_nout, swiglu_lim,
                x_per_route, grid_grp, stream
            );
            if (dn_is_jangh) {
                k_jangh_prep_x_h2<<<routes, 256, 0, stream>>>(
                    (const half*)moe_act_f16, ws.mid_h2, ws.mid_sc, I_rank, routes
                );
                dispatch_jangh_down_tc<2>(
                    dn_param, ws.mid_h2, ws.mid_sc,
                    ws.grp1_exp, ws.grp1_slot, ws.grp_cnt, ws.grp_slots, ws.d_num_grps,
                    (const uint32_t*)d_packed, (const half*)d_scale,
                    (half*)moe_outs_f16, K_gu, I_rank, routes, grid_dn, stream
                );
                dispatch_jangh_down_tc<0>(
                    dn_param, ws.mid_h2, ws.mid_sc,
                    topk_ids, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps,
                    (const uint32_t*)d_packed, (const half*)d_scale,
                    (half*)moe_outs_f16, K_gu, I_rank, routes, ws.sm_count * 4, stream
                );
            } else {
                JangtConsts jc_dn = get_jangt_consts(dn_param);
                bool dn_per_route = (d_cs != nullptr || (d_ocol != nullptr && d_nout > 0));
                k_jangt_prep_x_h2<<<routes, 256, 0, stream>>>(
                    (const half*)moe_act_f16, (const float*)d_su, (const float*)d_cs,
                    (const int32_t*)d_ocol, nullptr, topk_ids,
                    ws.mid_h2, ws.mid_sc, ws.mid_bias, nullptr, nullptr,
                    jc_dn.mu0, jc_dn.mu1, jc_dn.isd0, jc_dn.isd1,
                    I_rank, routes, topk, d_nout, dn_per_route, true
                );
                dispatch_jangt_down_tc<2>(
                    dn_param, dn_has_out, ws.mid_h2, ws.mid_sc, ws.mid_bias, (const half*)moe_act_f16,
                    ws.grp1_exp, ws.grp1_slot, ws.grp_cnt, ws.grp_slots, ws.d_num_grps,
                    (const uint32_t*)d_packed, (const float*)d_scale, (const int32_t*)d_ocol, (const half*)d_wout,
                    (half*)moe_outs_f16, K_gu, I_rank, W_dn, routes, d_nout, grid_dn, stream
                );
                dispatch_jangt_down_tc<0>(
                    dn_param, dn_has_out, ws.mid_h2, ws.mid_sc, ws.mid_bias, (const half*)moe_act_f16,
                    topk_ids, ws.grp_exp, ws.grp_cnt, ws.grp_slots, ws.d_num_grps,
                    (const uint32_t*)d_packed, (const float*)d_scale, (const int32_t*)d_ocol, (const half*)d_wout,
                    (half*)moe_outs_f16, K_gu, I_rank, W_dn, routes, d_nout, ws.sm_count * 4, stream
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

    bool use_bm128 = (M > 512);
    int BM = use_bm128 ? 128 : 64;
    int bn_gu = (I_rank + 63) / 64;
    int bn_dn = (K_gu + 127) / 128;
    int pf_grid = ws.sm_count * 2;

    k_pf_sort_and_tile<<<1, 256, 0, stream>>>(
        topk_ids, ws.exp_offs, ws.sorted_slots, ws.inv_sorted_pos,
        ws.tile_meta, ws.d_num_tiles, ws.d_tile_ctr, routes, E, BM, bn_gu
    );

    bool x_is_sorted_route = (g_ocol != nullptr && g_nout > 0);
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
    void* scratch_f16,
    void* y_f16,
    int M,
    int G,
    int K,
    int N,
    cudaStream_t stream
) {
    if (M <= 32 && G <= 8 && w_i4_arr && s_i4_arr && w_i4_arr[0] && s_i4_arr[0] && (M * G) <= 256) {
        CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
        int K_blk = K >> 5;
        int tot_warps = M * G * K_blk;
        k_quant_f16_to_i8_eo_g32<<<(tot_warps + 7) / 8, 256, 0, stream>>>(
            (const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, M * G, K
        );
        PtrArr8 ptrs{};
        for (int g = 0; g < G; ++g) {
            ptrs.w[g] = w_i4_arr[g];
            ptrs.s[g] = s_i4_arr[g];
        }
        dim3 grid((N + 7) / 8, G);
        if ((K & 127) == 0 && (N & 7) == 0) {
            dim3 tgrid((N + 15) / 16, G);
            if (M <= 16) k_int4_g32_tc_group_f16<1><<<tgrid, 64, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, M, G, N, K);
            else k_int4_g32_tc_group_f16<2><<<tgrid, 64, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, ptrs, (half*)y_f16, M, G, N, K);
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
                int tot_warps = M_pad * K_blk_pad;
                k_quant_f16_group_to_mxfp8_128x4<<<(tot_warps + 7) / 8, 256, 0, stream>>>(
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
    for (int g = 0; g < G; ++g) {
        const uint8_t* xg = fp8_base + (size_t)g * M * K;
        const uint8_t* sg = sc_base + (size_t)g * m_pad * K_blk_pad;
        half* yg = reinterpret_cast<half*>(y_f16) + (size_t)g * N;
        cublaslt_mxfp8_gemm_f16_ext_ldc(
            xg, sg, (const uint8_t*)w_fp8_arr[g], (const uint8_t*)w_sc_swz_arr[g],
            yg, M, K, N, G * N, 0, stream
        );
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
    if (d_row_err_l2 && d_row_w_l2) {
        cudaMemsetAsync(d_row_err_l2, 0, (size_t)N * sizeof(float), stream);
        cudaMemsetAsync(d_row_w_l2, 0, (size_t)N * sizeof(float), stream);
    }
    size_t tot = (size_t)N * (K >> 5);
    int grid = (int)((tot + 255) / 256);
    if (bits == 8) {
        k_affine_to_int4_g32_swz<8><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (uint32_t*)w_i4, (half*)s_i4, (float*)d_row_err_l2, (float*)d_row_w_l2, N, K
        );
    } else {
        k_affine_to_int4_g32_swz<6><<<grid, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (uint32_t*)w_i4, (half*)s_i4, (float*)d_row_err_l2, (float*)d_row_w_l2, N, K
        );
    }
    if (d_row_err_l2 && d_row_w_l2) {
        k_sqrt_f32_pair<<<(N + 255) / 256, 256, 0, stream>>>((float*)d_row_err_l2, (float*)d_row_w_l2, N);
    }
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
    int K_blk = K >> 5;
    int grid = (N + 63) / 64;
    for (int m0 = 0; m0 < M; m0 += 32) {
        int sub = (M - m0 < 32) ? (M - m0) : 32;
        const half* xm = (const half*)x_f16 + (size_t)m0 * K;
        half* ym = (half*)y_f16 + (size_t)m0 * N;
        int tot_warps = sub * K_blk;
        k_quant_f16_to_i8_eo_g32<<<(tot_warps + 7) / 8, 256, 0, stream>>>(
            xm, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, sub, K
        );
        if (sub <= 16) {
            k_int4_g32_tc_m16n8k32_f16<1, 4, 2><<<grid, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w_i4, (const half*)s_i4, nullptr, ym, sub, N, K, 0, 0.0f
            );
        } else {
            k_int4_g32_tc_m16n8k32_f16<2, 4, 2><<<grid, 128, 0, stream>>>(
                sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
                (const uint32_t*)w_i4, (const half*)s_i4, nullptr, ym, sub, N, K, 0, 0.0f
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
    const void* wu_i4,
    const void* su_i4,
    void* y_out_f16,
    int M,
    int K,
    int N,
    float swiglu_lim,
    cudaStream_t stream
) {
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    int grid = (N + 7) / 8;
    if (M <= 16) {
        k_int4_g32_tc_fused_gu_swiglu_f16<1><<<grid, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)wg_i4, (const half*)sg_i4,
            (const uint32_t*)wu_i4, (const half*)su_i4,
            (half*)y_out_f16, M, N, K, swiglu_lim
        );
    } else {
        k_int4_g32_tc_fused_gu_swiglu_f16<2><<<grid, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)wg_i4, (const half*)sg_i4,
            (const uint32_t*)wu_i4, (const half*)su_i4,
            (half*)y_out_f16, M, N, K, swiglu_lim
        );
    }
}

void rad_cuda_janght_mxfp8_dual_proj_prequant_i8_f16(
    const void* w1_i4,
    const void* s1_i4,
    void* y1_f16,
    int N1,
    const void* w2_i4,
    const void* s2_i4,
    void* y2_f16,
    int N2,
    int M,
    int K,
    cudaStream_t stream
) {
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    int grid = (N1 + N2) >> 3;
    if (M <= 16) {
        k_int4_g32_tc_dual_f16<1><<<grid, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)w1_i4, (const half*)s1_i4, (half*)y1_f16, N1,
            (const uint32_t*)w2_i4, (const half*)s2_i4, (half*)y2_f16, N2,
            M, K
        );
    } else {
        k_int4_g32_tc_dual_f16<2><<<grid, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)w1_i4, (const half*)s1_i4, (half*)y1_f16, N1,
            (const uint32_t*)w2_i4, (const half*)s2_i4, (half*)y2_f16, N2,
            M, K
        );
    }
}

void rad_cuda_janght_mxfp8_gemm_prequant_i8_f16(
    const void* w_i4,
    const void* s_i4,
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
    if (M <= 16) {
        if (N >= 8192) {
            k_int4_g32_tc_m16n8k32_f16<1, 4, 2><<<(N + 63) / 64, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        } else if (N <= 2304 && K >= 1024) {
            k_int4_g32_tc_sk4_f16<1><<<(N + 7) / 8, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        } else if (N <= 2304) {
            k_int4_g32_tc_m16n8k32_f16<1, 1, 1><<<(N + 7) / 8, 32, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        } else if (M >= 5 && (N & 31) == 0) {
            k_int4_g32_tc_m16n8k32_f16<1, 4, 1><<<(N + 31) / 32, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        } else {
            k_int4_g32_tc_m16n8k32_f16<1, 2, 1><<<(N + 15) / 16, 64, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        }
    } else {
        if (N >= 8192) {
            k_int4_g32_tc_m16n8k32_f16<2, 4, 2><<<(N + 63) / 64, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        } else if (N <= 2304 && K >= 1024) {
            k_int4_g32_tc_sk4_f16<2><<<(N + 7) / 8, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        } else if (N <= 2304) {
            k_int4_g32_tc_m16n8k32_f16<2, 1, 1><<<(N + 7) / 8, 32, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        } else if ((N & 31) == 0) {
            k_int4_g32_tc_m16n8k32_f16<2, 4, 1><<<(N + 31) / 32, 128, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        } else {
            k_int4_g32_tc_m16n8k32_f16<2, 2, 1><<<(N + 15) / 16, 64, 0, stream>>>(sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, (const uint32_t*)w_i4, (const half*)s_i4, (const half*)gate_in, (half*)y_f16, M, N, K, add_to_y, swiglu_lim);
        }
    }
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
    if (M <= 0 || M > 32 || N <= 0) return;
    CublasLtStreamBuf& sb = *get_lt_slot(stream).second;
    CertHeadScratch& scr = get_cert_head_scratch();
    k_cert_head_zero_init<<<1, 32, 0, stream>>>(scr.d_x_sq, scr.d_dx_sq, scr.d_cand_cnt, M);
    int tot_warps = M * (K >> 5);
    k_quant_f16_to_i8_eo_g32_norms<<<(tot_warps + 7) / 8, 256, 0, stream>>>(
        (const half*)x_f16, sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8, scr.d_x_sq, scr.d_dx_sq, M, K
    );
    int grid = (N + 63) / 64;
    if (M <= 16) {
        k_int4_g32_tc_m16n8k32_f16<1, 4, 2><<<grid, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)w_i4, (const half*)s_i4, nullptr, (half*)logits_f16, M, N, K, 0, 0.0f
        );
    } else {
        k_int4_g32_tc_m16n8k32_f16<2, 4, 2><<<grid, 128, 0, stream>>>(
            sb.d_x_i8, sb.d_x_i8_sc, sb.d_x_sum8,
            (const uint32_t*)w_i4, (const half*)s_i4, nullptr, (half*)logits_f16, M, N, K, 0, 0.0f
        );
    }
    if (bits == 8) {
        k_cert_head_seed_lb_f16<8><<<M, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, (half*)logits_f16, scr.d_x_sq, scr.d_dx_sq,
            scr.d_x_l2, scr.d_dx_l2, (float*)d_lb, scr.d_seed_id, M, N, K
        );
    } else {
        k_cert_head_seed_lb_f16<6><<<M, 256, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, (half*)logits_f16, scr.d_x_sq, scr.d_dx_sq,
            scr.d_x_l2, scr.d_dx_l2, (float*)d_lb, scr.d_seed_id, M, N, K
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
    if (M <= 0 || M > 32 || N <= 0) return;
    CertHeadScratch& scr = get_cert_head_scratch();
    dim3 fgrid(64, M);
    k_cert_head_filter_f16<<<fgrid, 256, 0, stream>>>(
        (const half*)logits_f16, (const float*)row_err_l2, (const float*)row_w_l2,
        scr.d_x_l2, scr.d_dx_l2, (const float*)d_lb, (const float*)d_lb_peer,
        scr.d_seed_id, scr.d_cand_cnt, scr.d_cand_ids, M, N
    );
    dim3 rgrid(32, M);
    if (bits == 8) {
        k_cert_head_rescore_f16<8><<<rgrid, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, (half*)logits_f16, (const float*)row_err_l2, (const float*)row_w_l2,
            scr.d_x_l2, scr.d_dx_l2, (const float*)d_lb, (const float*)d_lb_peer,
            scr.d_seed_id, scr.d_cand_cnt, scr.d_cand_ids, M, N, K
        );
    } else {
        k_cert_head_rescore_f16<6><<<rgrid, 128, 0, stream>>>(
            (const uint32_t*)weight, (const __nv_bfloat16*)scales, (const __nv_bfloat16*)biases,
            (const half*)x_f16, (half*)logits_f16, (const float*)row_err_l2, (const float*)row_w_l2,
            scr.d_x_l2, scr.d_dx_l2, (const float*)d_lb, (const float*)d_lb_peer,
            scr.d_seed_id, scr.d_cand_cnt, scr.d_cand_ids, M, N, K
        );
    }
}

}
