#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

namespace {

__device__ __align__(128) uint64_t g_iq2xxs_grid[256];
__device__ __align__(128) uint64_t g_iq2xs_grid[512];
__device__ __align__(128) uint64_t g_iq2s_grid[1024];
__device__ __align__(128) uint32_t g_iq3xxs_grid[256];
__device__ __align__(128) uint32_t g_iq3s_grid[512];
__device__ __align__(128) uint16_t g_iq1s_grid[2048];
__device__ __align__(128) uint8_t  g_ksigns[128];
__device__ __align__(128) int8_t   g_iq4nl[16];

static bool g_iq_tables_ready = false;

__device__ __forceinline__ uint16_t iq_u16(const uint8_t* p) {
    return (uint16_t)__ldg(p) | ((uint16_t)__ldg(p + 1) << 8);
}

__device__ __forceinline__ uint32_t iq_u32(const uint8_t* p) {
    return (uint32_t)__ldg(p) | ((uint32_t)__ldg(p + 1) << 8) | ((uint32_t)__ldg(p + 2) << 16) | ((uint32_t)__ldg(p + 3) << 24);
}

__device__ __forceinline__ float iq_f16(const uint8_t* p) {
    uint16_t u = iq_u16(p);
    __half h;
    memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ float iq_f16_u16(uint16_t u) {
    __half h;
    memcpy(&h, &u, sizeof(h));
    return __half2float(h);
}

__host__ __device__ __forceinline__ int iq_block_bytes(int ty) {
    switch (ty) {
        case 10: return 84;
        case 11: return 110;
        case 12: return 144;
        case 13: return 176;
        case 14: return 210;
        case 16: return 66;
        case 17: return 74;
        case 18: return 98;
        case 19: return 50;
        case 21: return 110;
        case 22: return 82;
        case 23: return 136;
        case 29: return 56;
        default: return 0;
    }
}

__device__ __forceinline__ float iq_act(float x, int act_kind) {
    if (act_kind == 1) {
        float c = 0.7978845608f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + tanhf(c));
    }
    if (act_kind == 2) {
        float r = x > 0.0f ? x : 0.0f;
        return r * r;
    }
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float iq_act_mul(float g, float u, int act_kind) {
    if (act_kind == 3) {
        float gc = fminf(g, 10.0f);
        float uc = fminf(fmaxf(u, -10.0f), 10.0f);
        return (gc / (1.0f + expf(-gc))) * uc;
    }
    return iq_act(g, act_kind) * u;
}

__device__ __forceinline__ void iq_get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& mn) {
    if (j < 4) {
        sc = q[j] & 63u;
        mn = q[j + 4] & 63u;
    } else {
        sc = (q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ void iq_decode8(int ty, const uint8_t* blk, int lane, float w[8]) {
    int ib32 = lane >> 2;
    int l = lane & 3;
    switch (ty) {
        case 21: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 66;
            const uint8_t* signs = blk + 74;
            const uint8_t* scales = blk + 106;
            int ib = ib32 >> 1;
            int half = ib32 & 1;
            uint8_t sc = __ldg(scales + ib);
            float db = d * (float)(1 + 2 * (int)(half ? (sc >> 4) : (sc & 0x0fu)));
            uint32_t qh_b = __ldg(qh + ib32);
            int qs_off = ib32 * 8;
            uint32_t i1 = (uint32_t)__ldg(qs + qs_off + 2 * l) | ((qh_b << (8 - 2 * l)) & 256u);
            uint32_t i2 = (uint32_t)__ldg(qs + qs_off + 2 * l + 1) | ((qh_b << (7 - 2 * l)) & 256u);
            uint32_t g1 = __ldg(&g_iq3s_grid[i1]);
            uint32_t g2 = __ldg(&g_iq3s_grid[i2]);
            uint8_t sg = __ldg(signs + ib32 * 4 + l);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s0 = (sg & (1u << j)) ? -db : db;
                float s1 = (sg & (1u << (j + 4))) ? -db : db;
                w[j] = s0 * (float)((g1 >> (8 * j)) & 0xffu);
                w[j + 4] = s1 * (float)((g2 >> (8 * j)) & 0xffu);
            }
            return;
        }
        case 22: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            const uint8_t* qs = blk + 2;
            const uint8_t* signs = blk + 34;
            const uint8_t* qh = blk + 66;
            const uint8_t* scales = blk + 74;
            uint8_t sc = __ldg(scales + ib32);
            float dl = d * (0.5f + (float)(l < 2 ? (sc & 0x0fu) : (sc >> 4))) * 0.25f;
            uint32_t idx = (uint32_t)__ldg(qs + ib32 * 4 + l) | (((uint32_t)__ldg(qh + ib32) << (8 - 2 * l)) & 0x300u);
            uint64_t g64 = __ldg(&g_iq2s_grid[idx]);
            uint8_t sg = __ldg(signs + ib32 * 4 + l);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float s = (sg & (1u << j)) ? -dl : dl;
                w[j] = s * (float)((g64 >> (8 * j)) & 0xffu);
            }
            return;
        }
        case 18: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            const uint8_t* qs = blk + 2;
            const uint8_t* ss = blk + 66;
            uint32_t aux32 = iq_u32(ss + ib32 * 4);
            float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            uint8_t sg = __ldg(&g_ksigns[(aux32 >> (7 * l)) & 127u]);
            uint32_t g1 = __ldg(&g_iq3xxs_grid[__ldg(qs + ib32 * 8 + 2 * l)]);
            uint32_t g2 = __ldg(&g_iq3xxs_grid[__ldg(qs + ib32 * 8 + 2 * l + 1)]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s0 = (sg & (1u << j)) ? -db : db;
                float s1 = (sg & (1u << (j + 4))) ? -db : db;
                w[j] = s0 * (float)((g1 >> (8 * j)) & 0xffu);
                w[j + 4] = s1 * (float)((g2 >> (8 * j)) & 0xffu);
            }
            return;
        }
        case 16: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            int off = 2 + ib32 * 8;
            uint32_t a0 = iq_u32(blk + off);
            uint32_t a1 = iq_u32(blk + off + 4);
            float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
            uint64_t g64 = __ldg(&g_iq2xxs_grid[(a0 >> (8 * l)) & 0xffu]);
            uint8_t sg = __ldg(&g_ksigns[(a1 >> (7 * l)) & 127u]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float s = (sg & (1u << j)) ? -db : db;
                w[j] = s * (float)((g64 >> (8 * j)) & 0xffu);
            }
            return;
        }
        case 17: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            const uint8_t* qs = blk + 2;
            const uint8_t* scales = blk + 66;
            uint8_t sc = __ldg(scales + ib32);
            float dl = d * (0.5f + (float)(l < 2 ? (sc & 0x0fu) : (sc >> 4))) * 0.25f;
            uint16_t q16 = iq_u16(qs + (ib32 * 4 + l) * 2);
            uint64_t g64 = __ldg(&g_iq2xs_grid[q16 & 511u]);
            uint8_t sg = __ldg(&g_ksigns[q16 >> 9]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float s = (sg & (1u << j)) ? -dl : dl;
                w[j] = s * (float)((g64 >> (8 * j)) & 0xffu);
            }
            return;
        }
        case 29: {
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + 32;
            const uint8_t* sc_b = blk + 48;
            uint32_t s_lo = __shfl_sync(0xffffffffu, lane == 0 ? iq_u32(sc_b + 0) : 0u, 0);
            uint32_t s_hi = __shfl_sync(0xffffffffu, lane == 0 ? iq_u32(sc_b + 4) : 0u, 0);
            uint16_t sc0 = (uint16_t)(s_lo & 0xffffu);
            uint16_t sc1 = (uint16_t)(s_lo >> 16);
            uint16_t sc2 = (uint16_t)(s_hi & 0xffffu);
            uint16_t sc3 = (uint16_t)(s_hi >> 16);
            uint16_t scale_u16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
            float d = iq_f16_u16(scale_u16);
            uint32_t sw_pair = (ib32 < 4) ? s_lo : s_hi;
            uint16_t sw = (uint16_t)((ib32 & 2) ? (sw_pair >> 16) : (sw_pair & 0xffffu));
            int sh = 6 * (ib32 & 1) + ((l >= 2) ? 3 : 0);
            float dl = d * (float)(2 * (int)((sw >> sh) & 7u) + 1);
            uint32_t hb = __ldg(qh + ib32 * 2 + (l >> 1));
            uint32_t idx = (uint32_t)__ldg(qs + ib32 * 4 + l) | ((hb << ((l & 1) ? 4 : 8)) & 0x700u);
            float delta = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            uint16_t p = __ldg(&g_iq1s_grid[idx]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float g = (float)((int)((p >> (2 * j)) & 3u) - 1);
                w[j] = dl * (g + delta);
            }
            return;
        }
        case 19: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 34;
            uint16_t qhi = iq_u16(qh + ib32 * 2);
            float dl = d * (float)(2 * (int)((qhi >> 12) & 7u) + 1);
            float delta = (qhi & 0x8000u) ? -0.125f : 0.125f;
            uint32_t idx = (uint32_t)__ldg(qs + ib32 * 4 + l) | (((uint32_t)((qhi >> (3 * l)) & 7u)) << 8);
            uint16_t p = __ldg(&g_iq1s_grid[idx]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float g = (float)((int)((p >> (2 * j)) & 3u) - 1);
                w[j] = dl * (g + delta);
            }
            return;
        }
        case 12: {
            float d = iq_f16(blk);
            float dmin = iq_f16(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* qs = blk + 16;
            int c = ib32 >> 1;
            int hi = ib32 & 1;
            uint8_t scv, mnv;
            iq_get_scale_min_k4(c * 2 + hi, sc, scv, mnv);
            float dl = d * (float)scv;
            float ml = dmin * (float)mnv;
            const uint8_t* q = qs + c * 32 + l * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t qv = hi ? (q[j] >> 4) : (q[j] & 0x0fu);
                w[j] = dl * (float)qv - ml;
            }
            return;
        }
        case 13: {
            float d = iq_f16(blk);
            float dmin = iq_f16(blk + 2);
            const uint8_t* sc = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            int c = ib32 >> 1;
            int hi = ib32 & 1;
            uint8_t scv, mnv;
            iq_get_scale_min_k4(c * 2 + hi, sc, scv, mnv);
            float dl = d * (float)scv;
            float ml = dmin * (float)mnv;
            uint8_t ubit = (uint8_t)(1u << (c * 2 + hi));
            const uint8_t* q = qs + c * 32 + l * 8;
            const uint8_t* h = qh + l * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int qv = (int)(hi ? (q[j] >> 4) : (q[j] & 0x0fu)) + ((h[j] & ubit) ? 16 : 0);
                w[j] = dl * (float)qv - ml;
            }
            return;
        }
        case 23: {
            float d = iq_f16(blk);
            uint16_t scales_h = iq_u16(blk + 2);
            const uint8_t* scales_l = blk + 4;
            const uint8_t* qs = blk + 8;
            uint8_t ls = ((scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0x0fu) | (uint8_t)(((scales_h >> (2 * ib32)) & 3u) << 4);
            float dl = d * (float)((int)ls - 32);
            int hi = l >> 1;
            const uint8_t* q = qs + ib32 * 16 + (l & 1) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t qv = hi ? (__ldg(q + j) >> 4) : (__ldg(q + j) & 0x0fu);
                w[j] = dl * (float)__ldg(&g_iq4nl[qv]);
            }
            return;
        }
        case 10: {
            const uint8_t* sc = blk;
            const uint8_t* qs = blk + 16;
            float d = iq_f16(blk + 80);
            float dmin = iq_f16(blk + 82);
            int n = ib32 >> 2;
            int sh = (ib32 & 3) * 2;
            int is = n * 8 + (ib32 & 3) * 2 + (l >> 1);
            uint8_t s = sc[is];
            float dl = d * (float)(s & 0x0fu);
            float ml = dmin * (float)(s >> 4);
            const uint8_t* q = qs + n * 32 + l * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                w[j] = dl * (float)((q[j] >> sh) & 3u) - ml;
            }
            return;
        }
        case 11: {
            const uint8_t* hm = blk;
            const uint8_t* qs = blk + 32;
            const uint8_t* sc_raw = blk + 96;
            float d_all = iq_f16(blk + 108);
            uint32_t a0 = iq_u32(sc_raw + 0);
            uint32_t a1 = iq_u32(sc_raw + 4);
            uint32_t a2 = iq_u32(sc_raw + 8);
            int n = ib32 >> 2;
            int sh = (ib32 & 3) * 2;
            int is = n * 8 + (ib32 & 3) * 2 + (l >> 1);
            int wi = is >> 2;
            int bj = is & 3;
            uint32_t km1 = 0x03030303u;
            uint32_t km2 = 0x0f0f0f0fu;
            uint32_t wv = (wi == 0) ? ((a0 & km2) | (((a2 >> 0) & km1) << 4))
                        : (wi == 1) ? ((a1 & km2) | (((a2 >> 2) & km1) << 4))
                        : (wi == 2) ? (((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4))
                        : (((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4));
            int sv = (int)((wv >> (8 * bj)) & 0xffu) - 32;
            float dl = d_all * (float)sv;
            uint8_t m = (uint8_t)(1u << (n * 4 + (ib32 & 3)));
            const uint8_t* q = qs + n * 32 + l * 8;
            const uint8_t* h = hm + l * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int qv = (int)((q[j] >> sh) & 3u) - ((h[j] & m) ? 0 : 4);
                w[j] = dl * (float)qv;
            }
            return;
        }
        case 14: {
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const uint8_t* sc = blk + 192;
            float d = iq_f16(blk + 208);
            int half = ib32 >> 2;
            int qgrp = ib32 & 3;
            int l_base = l * 8;
            int is = (l >= 2) ? 1 : 0;
            float dl = d * (float)(int8_t)sc[half * 8 + is + qgrp * 2];
            const uint8_t* ql_p = ql + half * 64 + ((qgrp & 1) ? 32 : 0) + l_base;
            const uint8_t* qh_p = qh + half * 32 + l_base;
            int ql_hi = (qgrp >= 2);
            int qh_sh = qgrp * 2;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int qv = (int)((ql_hi ? (ql_p[j] >> 4) : (ql_p[j] & 0x0fu)) | (((qh_p[j] >> qh_sh) & 3u) << 4)) - 32;
                w[j] = dl * (float)qv;
            }
            return;
        }
        default: {
#pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = 0.0f;
            return;
        }
    }
}

__device__ __forceinline__ float iq_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float iq_dot8(const float w[8], const float* xp) {
    float4 x0 = *reinterpret_cast<const float4*>(xp);
    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    float s = w[0] * x0.x + w[1] * x0.y + w[2] * x0.z + w[3] * x0.w;
    s += w[4] * x1.x + w[5] * x1.y + w[6] * x1.z + w[7] * x1.w;
    return s;
}

template<int TY>
__device__ __forceinline__ void iq_decode8_t(const uint8_t* blk, int lane, float w[8]) {
    iq_decode8(TY, blk, lane, w);
}

template<int TY>
__global__ __launch_bounds__(256, 4) void cu_moe_gu_act_iq_same_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ x_f32,
    const int* __restrict__ d_itop,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int topk, int b, int act_kind)
{
    int pair_idx = blockIdx.y;
    if (pair_idx >= b * topk) return;
    int t = pair_idx / topk;
    int eid = d_itop[pair_idx];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    extern __shared__ float sm_x[];
    const float* x_row = x_f32 + (size_t)t * (size_t)k_dim;
    for (int i = tid; i < (k_dim >> 2); i += blockDim.x) {
        reinterpret_cast<float4*>(sm_x)[i] = reinterpret_cast<const float4*>(x_row)[i];
    }
    __syncthreads();
    if (row >= n_ff) return;

    int n_sb = k_dim >> 8;
    constexpr int bb = (TY == 10) ? 84 : (TY == 11) ? 110 : (TY == 12) ? 144 : (TY == 13) ? 176
        : (TY == 14) ? 210 : (TY == 16) ? 66 : (TY == 17) ? 74 : (TY == 18) ? 98
        : (TY == 19) ? 50 : (TY == 21) ? 110 : (TY == 22) ? 82 : (TY == 23) ? 136 : 56;
    size_t rb = (size_t)n_sb * (size_t)bb;
    const uint8_t* gp = w_gate_exps + ((size_t)eid * (size_t)n_ff + (size_t)row) * rb;
    const uint8_t* up = w_up_exps + ((size_t)eid * (size_t)n_ff + (size_t)row) * rb;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const float* xp = sm_x + (sb << 8) + (lane << 3);
        float wg[8], wu[8];
        iq_decode8_t<TY>(gp + (size_t)sb * (size_t)bb, lane, wg);
        g_acc += iq_dot8(wg, xp);
        iq_decode8_t<TY>(up + (size_t)sb * (size_t)bb, lane, wu);
        u_acc += iq_dot8(wu, xp);
    }
    g_acc = iq_warp_sum(g_acc);
    u_acc = iq_warp_sum(u_acc);
    if (lane == 0) {
        act_f16[(size_t)pair_idx * (size_t)n_ff + (size_t)row] = __float2half(iq_act_mul(g_acc, u_acc, act_kind));
    }
}

template<int TY>
__global__ __launch_bounds__(256, 4) void cu_moe_dn_iq_t_k(
    const uint8_t* __restrict__ w_down_exps,
    const __half* __restrict__ act_f16,
    const int* __restrict__ d_itop,
    const float* __restrict__ d_wtop,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk, int b)
{
    int t = blockIdx.y;
    if (t >= b) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    extern __shared__ __half sm_ah[];
    const __half* a_base = act_f16 + (size_t)t * (size_t)topk * (size_t)n_ff;
    int tot2 = (topk * n_ff) >> 1;
    for (int i = tid; i < tot2; i += blockDim.x) {
        reinterpret_cast<uint32_t*>(sm_ah)[i] = reinterpret_cast<const uint32_t*>(a_base)[i];
    }
    __syncthreads();
    if (row >= n_embd) return;

    int n_sb = n_ff >> 8;
    constexpr int bb = (TY == 10) ? 84 : (TY == 11) ? 110 : (TY == 12) ? 144 : (TY == 13) ? 176
        : (TY == 14) ? 210 : (TY == 16) ? 66 : (TY == 17) ? 74 : (TY == 18) ? 98
        : (TY == 19) ? 50 : (TY == 21) ? 110 : (TY == 22) ? 82 : (TY == 23) ? 136 : 56;
    size_t d_rb = (size_t)n_sb * (size_t)bb;
    size_t d_eb = (size_t)n_embd * d_rb;
    float sum = 0.0f;
    for (int ki = 0; ki < topk; ++ki) {
        int eid = d_itop[t * topk + ki];
        float wt = d_wtop[t * topk + ki];
        const uint8_t* dp = w_down_exps + (size_t)eid * d_eb + (size_t)row * d_rb;
        const __half* ab = sm_ah + ki * n_ff;
        float acc = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            float wd[8];
            iq_decode8_t<TY>(dp + (size_t)sb * (size_t)bb, lane, wd);
            const __half2* ah2 = reinterpret_cast<const __half2*>(ab + (sb << 8) + (lane << 3));
            float2 f0 = __half22float2(ah2[0]);
            float2 f1 = __half22float2(ah2[1]);
            float2 f2 = __half22float2(ah2[2]);
            float2 f3 = __half22float2(ah2[3]);
            acc += wd[0] * f0.x + wd[1] * f0.y + wd[2] * f1.x + wd[3] * f1.y
                 + wd[4] * f2.x + wd[5] * f2.y + wd[6] * f3.x + wd[7] * f3.y;
        }
        acc = iq_warp_sum(acc);
        if (lane == 0) {
            sum += acc * wt;
        }
    }
    if (lane == 0) {
        out_f32[(size_t)t * (size_t)n_embd + (size_t)row] = sum;
    }
}

__global__ void cu_moe_gu_act_iq_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ x_f32,
    const int* __restrict__ d_itop,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int topk, int b,
    int gate_ty, int up_ty, int act_kind)
{
    int pair_idx = blockIdx.y;
    if (pair_idx >= b * topk) return;
    int t = pair_idx / topk;
    int eid = d_itop[pair_idx];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    extern __shared__ float sm_x[];
    const float* x_row = x_f32 + (size_t)t * (size_t)k_dim;
    for (int i = tid; i < (k_dim >> 2); i += blockDim.x) {
        reinterpret_cast<float4*>(sm_x)[i] = reinterpret_cast<const float4*>(x_row)[i];
    }
    __syncthreads();
    if (row >= n_ff) return;

    int n_sb = k_dim >> 8;
    int gb = iq_block_bytes(gate_ty);
    int ub = iq_block_bytes(up_ty);
    size_t g_rb = (size_t)n_sb * (size_t)gb;
    size_t u_rb = (size_t)n_sb * (size_t)ub;
    const uint8_t* gp = w_gate_exps + ((size_t)eid * (size_t)n_ff + (size_t)row) * g_rb;
    const uint8_t* up = w_up_exps + ((size_t)eid * (size_t)n_ff + (size_t)row) * u_rb;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const float* xp = sm_x + (sb << 8) + (lane << 3);
        float wg[8], wu[8];
        iq_decode8(gate_ty, gp + (size_t)sb * (size_t)gb, lane, wg);
        g_acc += iq_dot8(wg, xp);
        iq_decode8(up_ty, up + (size_t)sb * (size_t)ub, lane, wu);
        u_acc += iq_dot8(wu, xp);
    }
    g_acc = iq_warp_sum(g_acc);
    u_acc = iq_warp_sum(u_acc);
    if (lane == 0) {
        act_f16[(size_t)pair_idx * (size_t)n_ff + (size_t)row] = __float2half(iq_act_mul(g_acc, u_acc, act_kind));
    }
}

__global__ void cu_moe_dn_iq_k(
    const uint8_t* __restrict__ w_down_exps,
    const __half* __restrict__ act_f16,
    const int* __restrict__ d_itop,
    const float* __restrict__ d_wtop,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk, int b, int dn_ty)
{
    int t = blockIdx.y;
    if (t >= b) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    extern __shared__ float sm_a[];
    const __half* a_base = act_f16 + (size_t)t * (size_t)topk * (size_t)n_ff;
    int tot = topk * n_ff;
    for (int i = tid; i < tot; i += blockDim.x) {
        sm_a[i] = __half2float(a_base[i]);
    }
    __syncthreads();
    if (row >= n_embd) return;

    int n_sb = n_ff >> 8;
    int db = iq_block_bytes(dn_ty);
    size_t d_rb = (size_t)n_sb * (size_t)db;
    size_t d_eb = (size_t)n_embd * d_rb;
    float sum = 0.0f;
    for (int ki = 0; ki < topk; ++ki) {
        int eid = d_itop[t * topk + ki];
        float wt = d_wtop[t * topk + ki];
        const uint8_t* dp = w_down_exps + (size_t)eid * d_eb + (size_t)row * d_rb;
        const float* ab = sm_a + ki * n_ff;
        float acc = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            float wd[8];
            iq_decode8(dn_ty, dp + (size_t)sb * (size_t)db, lane, wd);
            acc += iq_dot8(wd, ab + (sb << 8) + (lane << 3));
        }
        acc = iq_warp_sum(acc);
        if (lane == 0) {
            sum += acc * wt;
        }
    }
    if (lane == 0) {
        out_f32[(size_t)t * (size_t)n_embd + (size_t)row] = sum;
    }
}

__global__ void cu_moe_gu_act_grouped_iq_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ x_f32,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int topk,
    int gate_ty, int up_ty, int act_kind)
{
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    int n_sb = k_dim >> 8;
    int gb = iq_block_bytes(gate_ty);
    int ub = iq_block_bytes(up_ty);
    size_t g_rb = (size_t)n_sb * (size_t)gb;
    size_t u_rb = (size_t)n_sb * (size_t)ub;
    const uint8_t* gp = w_gate_exps + ((size_t)eid * (size_t)n_ff + (size_t)row) * g_rb;
    const uint8_t* up = w_up_exps + ((size_t)eid * (size_t)n_ff + (size_t)row) * u_rb;

    extern __shared__ float sm_x4[];
    for (int p = p0; p < p1; p += 4) {
        int cnt = (p1 - p < 4) ? (p1 - p) : 4;
        int pairs[4];
        for (int m = 0; m < cnt; ++m) {
            pairs[m] = d_exp_pairs[p + m];
            int t = pairs[m] / topk;
            const float* xr = x_f32 + (size_t)t * (size_t)k_dim;
            float* xd = sm_x4 + (size_t)m * (size_t)k_dim;
            for (int i = tid; i < (k_dim >> 2); i += blockDim.x) {
                reinterpret_cast<float4*>(xd)[i] = reinterpret_cast<const float4*>(xr)[i];
            }
        }
        __syncthreads();
        if (row < n_ff) {
            float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int sb = 0; sb < n_sb; ++sb) {
                int xoff = (sb << 8) + (lane << 3);
                float wg[8], wu[8];
                iq_decode8(gate_ty, gp + (size_t)sb * (size_t)gb, lane, wg);
                iq_decode8(up_ty, up + (size_t)sb * (size_t)ub, lane, wu);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < cnt) {
                        const float* xp = sm_x4 + (size_t)m * (size_t)k_dim + xoff;
                        g_acc[m] += iq_dot8(wg, xp);
                        u_acc[m] += iq_dot8(wu, xp);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < cnt) {
                    float gv = iq_warp_sum(g_acc[m]);
                    float uv = iq_warp_sum(u_acc[m]);
                    if (lane == 0) {
                        act_f16[(size_t)pairs[m] * (size_t)n_ff + (size_t)row] = __float2half(iq_act_mul(gv, uv, act_kind));
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void cu_moe_dn_grouped_iq_k(
    const uint8_t* __restrict__ w_down_exps,
    const __half* __restrict__ act_f16,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk, int dn_ty)
{
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    int n_sb = n_ff >> 8;
    int db = iq_block_bytes(dn_ty);
    size_t d_rb = (size_t)n_sb * (size_t)db;
    const uint8_t* dp = w_down_exps + ((size_t)eid * (size_t)n_embd + (size_t)row) * d_rb;

    extern __shared__ float sm_a4[];
    for (int p = p0; p < p1; p += 4) {
        int cnt = (p1 - p < 4) ? (p1 - p) : 4;
        int pairs[4];
        float wts[4];
        for (int m = 0; m < cnt; ++m) {
            pairs[m] = d_exp_pairs[p + m];
            wts[m] = d_wtop[pairs[m]];
            const __half* ar = act_f16 + (size_t)pairs[m] * (size_t)n_ff;
            float* ad = sm_a4 + (size_t)m * (size_t)n_ff;
            for (int i = tid; i < n_ff; i += blockDim.x) {
                ad[i] = __half2float(ar[i]);
            }
        }
        __syncthreads();
        if (row < n_embd) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int sb = 0; sb < n_sb; ++sb) {
                int aoff = (sb << 8) + (lane << 3);
                float wd[8];
                iq_decode8(dn_ty, dp + (size_t)sb * (size_t)db, lane, wd);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < cnt) {
                        acc[m] += iq_dot8(wd, sm_a4 + (size_t)m * (size_t)n_ff + aoff);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < cnt) {
                    float v = iq_warp_sum(acc[m]);
                    if (lane == 0) {
                        float y = v * wts[m];
                        if (slots_f16 != nullptr) {
                            slots_f16[(size_t)pairs[m] * (size_t)n_embd + (size_t)row] = __float2half(y);
                        } else {
                            int t = pairs[m] / topk;
                            atomicAdd(out_f32 + (size_t)t * (size_t)n_embd + (size_t)row, y);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template<int TY>
__global__ __launch_bounds__(256, 4) void cu_moe_gu_act_grouped_iq_same_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const float* __restrict__ x_f32,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int topk, int act_kind)
{
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    int n_sb = k_dim >> 8;
    constexpr int bb = (TY == 10) ? 84 : (TY == 11) ? 110 : (TY == 12) ? 144 : (TY == 13) ? 176
        : (TY == 14) ? 210 : (TY == 16) ? 66 : (TY == 17) ? 74 : (TY == 18) ? 98
        : (TY == 19) ? 50 : (TY == 21) ? 110 : (TY == 22) ? 82 : (TY == 23) ? 136 : 56;
    size_t rb = (size_t)n_sb * (size_t)bb;
    const uint8_t* gp = w_gate_exps + ((size_t)eid * (size_t)n_ff + (size_t)row) * rb;
    const uint8_t* up = w_up_exps + ((size_t)eid * (size_t)n_ff + (size_t)row) * rb;

    extern __shared__ __half sm_xh[];
    for (int p = p0; p < p1; p += 8) {
        int cnt = (p1 - p < 8) ? (p1 - p) : 8;
        int pairs[8];
        for (int m = 0; m < cnt; ++m) {
            pairs[m] = d_exp_pairs[p + m];
            int t = pairs[m] / topk;
            const float4* xr4 = reinterpret_cast<const float4*>(x_f32 + (size_t)t * (size_t)k_dim);
            __half2* xd2 = reinterpret_cast<__half2*>(sm_xh + (size_t)m * (size_t)k_dim);
            for (int i = tid; i < (k_dim >> 2); i += blockDim.x) {
                float4 xv = xr4[i];
                xd2[i * 2] = __floats2half2_rn(xv.x, xv.y);
                xd2[i * 2 + 1] = __floats2half2_rn(xv.z, xv.w);
            }
        }
        __syncthreads();
        if (row < n_ff) {
            float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int sb = 0; sb < n_sb; ++sb) {
                int xoff = (sb << 8) + (lane << 3);
                float wg[8], wu[8];
                iq_decode8_t<TY>(gp + (size_t)sb * (size_t)bb, lane, wg);
                iq_decode8_t<TY>(up + (size_t)sb * (size_t)bb, lane, wu);
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < cnt) {
                        const __half2* xh2 = reinterpret_cast<const __half2*>(sm_xh + (size_t)m * (size_t)k_dim + xoff);
                        float2 f0 = __half22float2(xh2[0]);
                        float2 f1 = __half22float2(xh2[1]);
                        float2 f2 = __half22float2(xh2[2]);
                        float2 f3 = __half22float2(xh2[3]);
                        g_acc[m] += wg[0] * f0.x + wg[1] * f0.y + wg[2] * f1.x + wg[3] * f1.y
                                  + wg[4] * f2.x + wg[5] * f2.y + wg[6] * f3.x + wg[7] * f3.y;
                        u_acc[m] += wu[0] * f0.x + wu[1] * f0.y + wu[2] * f1.x + wu[3] * f1.y
                                  + wu[4] * f2.x + wu[5] * f2.y + wu[6] * f3.x + wu[7] * f3.y;
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < cnt) {
                    float gv = iq_warp_sum(g_acc[m]);
                    float uv = iq_warp_sum(u_acc[m]);
                    if (lane == 0) {
                        act_f16[(size_t)pairs[m] * (size_t)n_ff + (size_t)row] = __float2half(iq_act_mul(gv, uv, act_kind));
                    }
                }
            }
        }
        __syncthreads();
    }
}

template<int TY>
__global__ __launch_bounds__(256, 4) void cu_moe_dn_grouped_iq_t_k(
    const uint8_t* __restrict__ w_down_exps,
    const __half* __restrict__ act_f16,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk)
{
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + wid;

    int n_sb = n_ff >> 8;
    constexpr int bb = (TY == 10) ? 84 : (TY == 11) ? 110 : (TY == 12) ? 144 : (TY == 13) ? 176
        : (TY == 14) ? 210 : (TY == 16) ? 66 : (TY == 17) ? 74 : (TY == 18) ? 98
        : (TY == 19) ? 50 : (TY == 21) ? 110 : (TY == 22) ? 82 : (TY == 23) ? 136 : 56;
    size_t d_rb = (size_t)n_sb * (size_t)bb;
    const uint8_t* dp = w_down_exps + ((size_t)eid * (size_t)n_embd + (size_t)row) * d_rb;

    extern __shared__ __half sm_ah16[];
    int tile_m = (n_ff <= 1536) ? 16 : 4;
    for (int p = p0; p < p1; p += tile_m) {
        int cnt = (p1 - p < tile_m) ? (p1 - p) : tile_m;
        int pairs[16];
        float wts[16];
        for (int m = 0; m < cnt; ++m) {
            pairs[m] = d_exp_pairs[p + m];
            wts[m] = d_wtop[pairs[m]];
            const uint32_t* ar2 = reinterpret_cast<const uint32_t*>(act_f16 + (size_t)pairs[m] * (size_t)n_ff);
            uint32_t* ad2 = reinterpret_cast<uint32_t*>(sm_ah16 + (size_t)m * (size_t)n_ff);
            for (int i = tid; i < (n_ff >> 1); i += blockDim.x) {
                ad2[i] = ar2[i];
            }
        }
        __syncthreads();
        if (row < n_embd) {
            float acc[16];
#pragma unroll
            for (int m = 0; m < 16; ++m) acc[m] = 0.0f;
            for (int sb = 0; sb < n_sb; ++sb) {
                int aoff = (sb << 8) + (lane << 3);
                float wd[8];
                iq_decode8_t<TY>(dp + (size_t)sb * (size_t)bb, lane, wd);
                for (int m = 0; m < cnt; ++m) {
                    const __half2* ah2 = reinterpret_cast<const __half2*>(sm_ah16 + (size_t)m * (size_t)n_ff + aoff);
                    float2 f0 = __half22float2(ah2[0]);
                    float2 f1 = __half22float2(ah2[1]);
                    float2 f2 = __half22float2(ah2[2]);
                    float2 f3 = __half22float2(ah2[3]);
                    acc[m] += wd[0] * f0.x + wd[1] * f0.y + wd[2] * f1.x + wd[3] * f1.y
                            + wd[4] * f2.x + wd[5] * f2.y + wd[6] * f3.x + wd[7] * f3.y;
                }
            }
            for (int m = 0; m < cnt; ++m) {
                float v = iq_warp_sum(acc[m]);
                if (lane == 0) {
                    float y = v * wts[m];
                    if (slots_f16 != nullptr) {
                        slots_f16[(size_t)pairs[m] * (size_t)n_embd + (size_t)row] = __float2half(y);
                    } else {
                        int t = pairs[m] / topk;
                        atomicAdd(out_f32 + (size_t)t * (size_t)n_embd + (size_t)row, y);
                    }
                }
            }
        }
        __syncthreads();
    }
}

}

extern "C" {

__half* rad_cuda_moe_get_slots_f16(void* s_v, int total_pairs, int n_embd, int topk);
void rad_cuda_moe_slot_reduce_f16(void* s_v, const __half* slots_f16, float* out_f32, int n_embd, int topk, int b_cnt);

int rad_llm_moe_iq_supported() {
    return 1;
}

int rad_llm_moe_iq_init_tables(
    const uint64_t* iq2xxs, const uint64_t* iq2xs, const uint64_t* iq2s,
    const uint32_t* iq3xxs, const uint32_t* iq3s, const uint16_t* iq1s,
    const uint8_t* ksigns, const int8_t* iq4nl)
{
    if (g_iq_tables_ready) return 0;
    if (!iq2xxs || !iq2xs || !iq2s || !iq3xxs || !iq3s || !iq1s || !ksigns || !iq4nl) return 1;
    if (cudaMemcpyToSymbol(g_iq2xxs_grid, iq2xxs, sizeof(g_iq2xxs_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq2xs_grid, iq2xs, sizeof(g_iq2xs_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq2s_grid, iq2s, sizeof(g_iq2s_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq3xxs_grid, iq3xxs, sizeof(g_iq3xxs_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq3s_grid, iq3s, sizeof(g_iq3s_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq1s_grid, iq1s, sizeof(g_iq1s_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_ksigns, ksigns, sizeof(g_ksigns)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq4nl, iq4nl, sizeof(g_iq4nl)) != cudaSuccess) return 1;
    g_iq_tables_ready = true;
    return 0;
}

int rad_llm_moe_gu_act_iq(
    void* s_v, const uint8_t* w_gate_exps, const uint8_t* w_up_exps,
    const float* x_f32, const int* d_itop, void* act_f16,
    int n_ff, int k_dim, int topk, int b, int gate_ty, int up_ty, int act_kind)
{
    if (!g_iq_tables_ready || (k_dim & 255) != 0 || iq_block_bytes(gate_ty) == 0 || iq_block_bytes(up_ty) == 0) return 1;
    size_t smem = (size_t)k_dim * sizeof(float);
    if (smem > 49152) return 1;
    dim3 g((n_ff + 7) / 8, b * topk), th(256);
    cudaStream_t s = (cudaStream_t)s_v;
    __half* ah = reinterpret_cast<__half*>(act_f16);
    if (gate_ty == up_ty) {
        switch (gate_ty) {
            case 10: cu_moe_gu_act_iq_same_k<10><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 19: cu_moe_gu_act_iq_same_k<19><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 21: cu_moe_gu_act_iq_same_k<21><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 22: cu_moe_gu_act_iq_same_k<22><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 18: cu_moe_gu_act_iq_same_k<18><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 16: cu_moe_gu_act_iq_same_k<16><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 17: cu_moe_gu_act_iq_same_k<17><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 12: cu_moe_gu_act_iq_same_k<12><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 13: cu_moe_gu_act_iq_same_k<13><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 14: cu_moe_gu_act_iq_same_k<14><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 23: cu_moe_gu_act_iq_same_k<23><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 29: cu_moe_gu_act_iq_same_k<29><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, x_f32, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            default: break;
        }
    }
    cu_moe_gu_act_iq_k<<<g, th, smem, s>>>(
        w_gate_exps, w_up_exps, x_f32, d_itop, ah,
        n_ff, k_dim, topk, b, gate_ty, up_ty, act_kind);
    return 0;
}

int rad_llm_moe_dn_iq(
    void* s_v, const uint8_t* w_down_exps, const void* act_f16,
    const int* d_itop, const float* d_wtop, float* out_f32,
    int n_embd, int n_ff, int topk, int b, int dn_ty)
{
    if (!g_iq_tables_ready || (n_ff & 255) != 0 || iq_block_bytes(dn_ty) == 0) return 1;
    size_t smem_h = (size_t)topk * (size_t)n_ff * sizeof(__half);
    size_t smem_f = (size_t)topk * (size_t)n_ff * sizeof(float);
    if (smem_h > 49152) return 1;
    dim3 g((n_embd + 7) / 8, b), th(256);
    cudaStream_t s = (cudaStream_t)s_v;
    const __half* ah = reinterpret_cast<const __half*>(act_f16);
    switch (dn_ty) {
        case 10: cu_moe_dn_iq_t_k<10><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 19: cu_moe_dn_iq_t_k<19><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 21: cu_moe_dn_iq_t_k<21><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 22: cu_moe_dn_iq_t_k<22><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 18: cu_moe_dn_iq_t_k<18><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 16: cu_moe_dn_iq_t_k<16><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 17: cu_moe_dn_iq_t_k<17><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 12: cu_moe_dn_iq_t_k<12><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 13: cu_moe_dn_iq_t_k<13><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 14: cu_moe_dn_iq_t_k<14><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 23: cu_moe_dn_iq_t_k<23><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 29: cu_moe_dn_iq_t_k<29><<<g, th, smem_h, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        default: break;
    }
    if (smem_f > 49152) return 1;
    cu_moe_dn_iq_k<<<g, th, smem_f, s>>>(
        w_down_exps, ah, d_itop, d_wtop, out_f32,
        n_embd, n_ff, topk, b, dn_ty);
    return 0;
}

int rad_llm_moe_gu_act_grouped_iq(
    void* s_v, const uint8_t* w_gate_exps, const uint8_t* w_up_exps,
    const float* x_f32,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    void* act_f16, int n_ff, int k_dim, int topk, int n_exp, int total_pairs,
    int gate_ty, int up_ty, int act_kind)
{
    if (!g_iq_tables_ready || (k_dim & 255) != 0 || iq_block_bytes(gate_ty) == 0 || iq_block_bytes(up_ty) == 0) return 1;
    size_t smem_f = (size_t)k_dim * 4u * sizeof(float);
    if (smem_f > 49152) return 1;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    dim3 g((n_ff + 7) / 8, gy), th(256);
    cudaStream_t s = (cudaStream_t)s_v;
    __half* ah = reinterpret_cast<__half*>(act_f16);
    if (gate_ty == up_ty) {
        switch (gate_ty) {
            case 10: cu_moe_gu_act_grouped_iq_same_k<10><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 19: cu_moe_gu_act_grouped_iq_same_k<19><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 21: cu_moe_gu_act_grouped_iq_same_k<21><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 22: cu_moe_gu_act_grouped_iq_same_k<22><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 18: cu_moe_gu_act_grouped_iq_same_k<18><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 16: cu_moe_gu_act_grouped_iq_same_k<16><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 17: cu_moe_gu_act_grouped_iq_same_k<17><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 12: cu_moe_gu_act_grouped_iq_same_k<12><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 13: cu_moe_gu_act_grouped_iq_same_k<13><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 14: cu_moe_gu_act_grouped_iq_same_k<14><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 23: cu_moe_gu_act_grouped_iq_same_k<23><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 29: cu_moe_gu_act_grouped_iq_same_k<29><<<g, th, smem_f, s>>>(w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            default: break;
        }
    }
    cu_moe_gu_act_grouped_iq_k<<<g, th, smem_f, s>>>(
        w_gate_exps, w_up_exps, x_f32, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        ah, n_ff, k_dim, topk, gate_ty, up_ty, act_kind);
    return 0;
}

int rad_llm_moe_dn_grouped_iq(
    void* s_v, const uint8_t* w_down_exps, const void* act_f16, const float* d_wtop,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    float* out_f32, int n_embd, int n_ff, int topk, int n_exp, int total_pairs, int dn_ty)
{
    if (!g_iq_tables_ready || (n_ff & 255) != 0 || iq_block_bytes(dn_ty) == 0) return 1;
    int tile_m = (n_ff <= 1536) ? 16 : 4;
    size_t smem_h = (size_t)n_ff * (size_t)tile_m * sizeof(__half);
    size_t smem_f = (size_t)n_ff * 4u * sizeof(float);
    if (smem_h > 49152) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
    __half* slots_ptr = rad_cuda_moe_get_slots_f16(s_v, total_pairs, n_embd, topk);
    if (slots_ptr == nullptr) {
        cudaMemsetAsync(out_f32, 0, (size_t)b_tok * (size_t)n_embd * sizeof(float), s);
    }
    dim3 g((n_embd + 7) / 8, gy), th(256);
    const __half* ah = reinterpret_cast<const __half*>(act_f16);
    bool launched = true;
    switch (dn_ty) {
        case 10: cu_moe_dn_grouped_iq_t_k<10><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        case 19: cu_moe_dn_grouped_iq_t_k<19><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        case 21: cu_moe_dn_grouped_iq_t_k<21><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        case 22: cu_moe_dn_grouped_iq_t_k<22><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        case 18: cu_moe_dn_grouped_iq_t_k<18><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        case 16: cu_moe_dn_grouped_iq_t_k<16><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        case 17: cu_moe_dn_grouped_iq_t_k<17><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        case 12: cu_moe_dn_grouped_iq_t_k<12><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        case 13: cu_moe_dn_grouped_iq_t_k<13><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        case 14: cu_moe_dn_grouped_iq_t_k<14><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        case 23: cu_moe_dn_grouped_iq_t_k<23><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        case 29: cu_moe_dn_grouped_iq_t_k<29><<<g, th, smem_h, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
        default: launched = false; break;
    }
    if (!launched) {
        if (smem_f > 49152) return 1;
        cu_moe_dn_grouped_iq_k<<<g, th, smem_f, s>>>(
            w_down_exps, ah, d_wtop,
            d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32,
            n_embd, n_ff, topk, dn_ty);
    }
    if (slots_ptr != nullptr) {
        int b_tok = total_pairs / topk;
        rad_cuda_moe_slot_reduce_f16(s_v, slots_ptr, out_f32, n_embd, topk, b_tok);
    }
    return 0;
}

}
