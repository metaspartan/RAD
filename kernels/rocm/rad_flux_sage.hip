#include "rad_wmma_common.cuh"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>

static constexpr float SAGE_LOG2E = 1.4426950408889634f;

static __device__ __forceinline__ float sage_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

static __device__ __forceinline__ float sage_warp_max32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

static __device__ __forceinline__ int8_t sage_q_i8(float v, float inv) {
    int q = __float2int_rn(v * inv);
    return (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
}

static __device__ __forceinline__ uint32_t sage_pack4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return ((uint32_t)(uint8_t)a) | (((uint32_t)(uint8_t)b) << 8) | (((uint32_t)(uint8_t)c) << 16) | (((uint32_t)(uint8_t)d) << 24);
}

static void* g_rocm_sage_buf = nullptr;
static size_t g_rocm_sage_cap = 0;
static const void* g_rocm_sage_qk_tag = nullptr;
static int g_rocm_sage_seq = 0;
static int g_rocm_sage_heads = 0;
static int g_rocm_sage_dh = 0;

static void* grow_sage_buf(size_t need) {
    if (need > g_rocm_sage_cap) {
        if (g_rocm_sage_buf) { (void)hipFree(g_rocm_sage_buf); g_rocm_sage_buf = nullptr; g_rocm_sage_cap = 0; }
        if (hipMalloc(&g_rocm_sage_buf, need) != hipSuccess) { g_rocm_sage_buf = nullptr; g_rocm_sage_cap = 0; return nullptr; }
        g_rocm_sage_cap = need;
    }
    return g_rocm_sage_buf;
}

extern "C" void rad_rocm_flux_sage_clear() {
    g_rocm_sage_qk_tag = nullptr;
    if (g_rocm_sage_buf) { (void)hipFree(g_rocm_sage_buf); g_rocm_sage_buf = nullptr; g_rocm_sage_cap = 0; }
}

__global__ void rad_flux_qk_norm_rope_to_i8_rocm_k(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ norm_q, const float* __restrict__ norm_k,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    int8_t* __restrict__ qi8, int8_t* __restrict__ ki8,
    float* __restrict__ sq_out, float* __restrict__ sk_out,
    int seq_len, int seq_pad, int n_head, int dh, float eps)
{
    int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (h >= n_head || t >= seq_pad) return;
    int d4 = dh >> 2;
    size_t ho = ((size_t)h * seq_pad + t) * (size_t)dh + (size_t)lane * 4u;
    size_t so = (size_t)h * seq_pad + t;
    if (t >= seq_len) {
        if (lane < d4) {
            *reinterpret_cast<uint32_t*>(qi8 + ho) = 0u;
            *reinterpret_cast<uint32_t*>(ki8 + ho) = 0u;
        }
        if (lane == 0) { sq_out[so] = 0.0f; sk_out[so] = 0.0f; }
        return;
    }
    size_t off = ((size_t)t * n_head + h) * (size_t)dh;
    float4 qv = (lane < d4) ? reinterpret_cast<const float4*>(q + off)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float sq_sum = sage_warp_sum32((qv.x * qv.x + qv.y * qv.y) + (qv.z * qv.z + qv.w * qv.w));
    float inv_q = rsqrtf(sq_sum / (float)dh + eps);
    float4 kv = (lane < d4) ? reinterpret_cast<const float4*>(k + off)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float sk_sum = sage_warp_sum32((kv.x * kv.x + kv.y * kv.y) + (kv.z * kv.z + kv.w * kv.w));
    float inv_k = rsqrtf(sk_sum / (float)dh + eps);

    float rq0 = 0.f, rq1 = 0.f, rq2 = 0.f, rq3 = 0.f;
    float rk0 = 0.f, rk1 = 0.f, rk2 = 0.f, rk3 = 0.f;
    if (lane < d4) {
        float4 nq = reinterpret_cast<const float4*>(norm_q)[lane];
        float4 nk = reinterpret_cast<const float4*>(norm_k)[lane];
        float4 cv = reinterpret_cast<const float4*>(cos_tbl + (size_t)t * dh)[lane];
        float4 sv = reinterpret_cast<const float4*>(sin_tbl + (size_t)t * dh)[lane];
        float q0 = qv.x * inv_q * nq.x, q1 = qv.y * inv_q * nq.y, q2 = qv.z * inv_q * nq.z, q3 = qv.w * inv_q * nq.w;
        rq0 = q0 * cv.x - q1 * sv.x; rq1 = q0 * sv.x + q1 * cv.x;
        rq2 = q2 * cv.z - q3 * sv.z; rq3 = q2 * sv.z + q3 * cv.z;
        float k0 = kv.x * inv_k * nk.x, k1 = kv.y * inv_k * nk.y, k2 = kv.z * inv_k * nk.z, k3 = kv.w * inv_k * nk.w;
        rk0 = k0 * cv.x - k1 * sv.x; rk1 = k0 * sv.x + k1 * cv.x;
        rk2 = k2 * cv.z - k3 * sv.z; rk3 = k2 * sv.z + k3 * cv.z;
    }
    float q_am = sage_warp_max32(fmaxf(fmaxf(fabsf(rq0), fabsf(rq1)), fmaxf(fabsf(rq2), fabsf(rq3))));
    float k_am = sage_warp_max32(fmaxf(fmaxf(fabsf(rk0), fabsf(rk1)), fmaxf(fabsf(rk2), fabsf(rk3))));
    float q_sc = (q_am > 1e-8f) ? (q_am / 127.0f) : 0.0f;
    float k_sc = (k_am > 1e-8f) ? (k_am / 127.0f) : 0.0f;
    float q_inv = (q_am > 1e-8f) ? (127.0f / q_am) : 0.0f;
    float k_inv = (k_am > 1e-8f) ? (127.0f / k_am) : 0.0f;
    if (lane < d4) {
        *reinterpret_cast<uint32_t*>(qi8 + ho) = sage_pack4(
            sage_q_i8(rq0, q_inv), sage_q_i8(rq1, q_inv), sage_q_i8(rq2, q_inv), sage_q_i8(rq3, q_inv));
        *reinterpret_cast<uint32_t*>(ki8 + ho) = sage_pack4(
            sage_q_i8(rk0, k_inv), sage_q_i8(rk1, k_inv), sage_q_i8(rk2, k_inv), sage_q_i8(rk3, k_inv));
    }
    if (lane == 0) {
        sq_out[so] = q_sc * (rsqrtf((float)dh) * SAGE_LOG2E);
        sk_out[so] = k_sc;
    }
}

__global__ void rad_flux_qk_to_i8_rocm_k(
    const float* __restrict__ q, const float* __restrict__ k,
    int8_t* __restrict__ qi8, int8_t* __restrict__ ki8,
    float* __restrict__ sq_out, float* __restrict__ sk_out,
    int seq_len, int seq_pad, int n_head, int dh)
{
    int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (h >= n_head || t >= seq_pad) return;
    int d4 = dh >> 2;
    size_t ho = ((size_t)h * seq_pad + t) * (size_t)dh + (size_t)lane * 4u;
    size_t so = (size_t)h * seq_pad + t;
    if (t >= seq_len) {
        if (lane < d4) {
            *reinterpret_cast<uint32_t*>(qi8 + ho) = 0u;
            *reinterpret_cast<uint32_t*>(ki8 + ho) = 0u;
        }
        if (lane == 0) { sq_out[so] = 0.0f; sk_out[so] = 0.0f; }
        return;
    }
    size_t off = ((size_t)t * n_head + h) * (size_t)dh;
    float4 qv = (lane < d4) ? reinterpret_cast<const float4*>(q + off)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 kv = (lane < d4) ? reinterpret_cast<const float4*>(k + off)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float q_am = sage_warp_max32(fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
    float k_am = sage_warp_max32(fmaxf(fmaxf(fabsf(kv.x), fabsf(kv.y)), fmaxf(fabsf(kv.z), fabsf(kv.w))));
    float q_sc = (q_am > 1e-8f) ? (q_am / 127.0f) : 0.0f;
    float k_sc = (k_am > 1e-8f) ? (k_am / 127.0f) : 0.0f;
    float q_inv = (q_am > 1e-8f) ? (127.0f / q_am) : 0.0f;
    float k_inv = (k_am > 1e-8f) ? (127.0f / k_am) : 0.0f;
    if (lane < d4) {
        *reinterpret_cast<uint32_t*>(qi8 + ho) = sage_pack4(
            sage_q_i8(qv.x, q_inv), sage_q_i8(qv.y, q_inv), sage_q_i8(qv.z, q_inv), sage_q_i8(qv.w, q_inv));
        *reinterpret_cast<uint32_t*>(ki8 + ho) = sage_pack4(
            sage_q_i8(kv.x, k_inv), sage_q_i8(kv.y, k_inv), sage_q_i8(kv.z, k_inv), sage_q_i8(kv.w, k_inv));
    }
    if (lane == 0) {
        sq_out[so] = q_sc * (rsqrtf((float)dh) * SAGE_LOG2E);
        sk_out[so] = k_sc;
    }
}

template <int DH>
__global__ __launch_bounds__(256) void rad_flux_bidir_attn_sage_i8_t(
    const int8_t* __restrict__ qi8, const int8_t* __restrict__ ki8,
    const float* __restrict__ sq_tbl, const float* __restrict__ sk_tbl,
    const _Float16* __restrict__ vh_t,
    float* __restrict__ out, int q_len, int q_pad, int kv_len, int kv_pad, int n_head, int is_causal)
{
    constexpr int DB = DH >> 4;
    constexpr int D16 = DH >> 4;
    int h = blockIdx.x, q_blk = blockIdx.y * 128;
    if (h >= n_head || q_blk >= q_len) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int stride_tok = n_head * DH;
    int q_idx = q_blk + wid * 16 + col;
    bool vq = (q_idx < q_len);
    const int8_t* q_h = qi8 + (size_t)h * q_pad * (size_t)DH;
    const int8_t* k_h = ki8 + (size_t)h * kv_pad * (size_t)DH;
    const float* sq_h = sq_tbl + (size_t)h * q_pad;
    const float* sk_h = sk_tbl + (size_t)h * kv_pad;
    const _Float16* vh_h = vh_t + (size_t)h * kv_pad * (size_t)DH;

    wmma_i2_v q_reg[DB];
    float sq_q = vq ? sq_h[q_idx] : 0.0f;
    if (vq) {
        const uint2* qp = reinterpret_cast<const uint2*>(q_h + (size_t)q_idx * (size_t)DH);
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            uint2 v8 = qp[db * 2 + half];
            q_reg[db] = {(int32_t)v8.x, (int32_t)v8.y};
        }
    } else {
        #pragma unroll
        for (int db = 0; db < DB; ++db) q_reg[db] = {0, 0};
    }

    float m_q = -1e30f, l_q = 0.0f;
    wmma_f8_v o_acc[DB];
    #pragma unroll
    for (int db = 0; db < DB; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ int8_t sm_k[2][32][DH + 16];
    __shared__ float sm_sk[2][32];
#if RAD_ROCM_IS_GFX12
    __shared__ uint2 sm_vt_fp8[2][DH][4];
    __shared__ float sm_vsc[2][DH];
#else
    __shared__ _Float16 sm_vt[2][DH][36];
#endif

    auto load_kv = [&](int buf, int k_base) {
        if (tid < 32) {
            sm_sk[buf][tid] = sk_h[k_base + tid];
        }
        #pragma unroll
        for (int it = 0; it < (32 * D16) / 256; ++it) {
            int idx16 = it * 256 + tid;
            int tk = idx16 / D16, d = (idx16 % D16) * 16;
            *reinterpret_cast<uint4*>(&sm_k[buf][tk][d]) =
                *reinterpret_cast<const uint4*>(k_h + (size_t)(k_base + tk) * (size_t)DH + d);
        }
#if RAD_ROCM_IS_GFX12
        #pragma unroll
        for (int it = 0; it < (DH * 4) / 256; ++it) {
            int idx8 = it * 256 + tid;
            int d = idx8 >> 2, c4 = idx8 & 3, t8 = c4 << 3;
            uint4 raw = *reinterpret_cast<const uint4*>(vh_h + (size_t)k_base * (size_t)DH + (size_t)d * 32u + t8);
            const _Float16* vp = reinterpret_cast<const _Float16*>(&raw);
            float vf[8];
            float am = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                vf[j] = (float)vp[j];
                am = fmaxf(am, fabsf(vf[j]));
            }
            am = fmaxf(am, __shfl_xor(am, 1, 32));
            am = fmaxf(am, __shfl_xor(am, 2, 32));
            float inv = (am > 1e-8f) ? (448.0f / am) : 0.0f;
            if (c4 == 0) sm_vsc[buf][d] = (am > 1e-8f) ? (am * (1.0f / 448.0f)) : 0.0f;
            int32_t p0 = rad_pack4_fp8(vf[0] * inv, vf[1] * inv, vf[2] * inv, vf[3] * inv);
            int32_t p1 = rad_pack4_fp8(vf[4] * inv, vf[5] * inv, vf[6] * inv, vf[7] * inv);
            sm_vt_fp8[buf][d][c4] = make_uint2((uint32_t)p0, (uint32_t)p1);
        }
#else
        #pragma unroll
        for (int it = 0; it < (DH * 4) / 256; ++it) {
            int idx8 = it * 256 + tid;
            int d = idx8 >> 2, t8 = (idx8 & 3) << 3;
            *reinterpret_cast<uint4*>(&sm_vt[buf][d][t8]) =
                *reinterpret_cast<const uint4*>(vh_h + (size_t)k_base * (size_t)DH + (size_t)d * 32u + t8);
        }
#endif
    };

    int k_lim = is_causal ? min(kv_len, q_blk + 128) : kv_len;
    int n_tiles = (k_lim + 31) >> 5;
    if (n_tiles > 0) {
        load_kv(0, 0);
        __syncthreads();
    }
    for (int tile = 0; tile < n_tiles; ++tile) {
        int cur = tile & 1, nxt = cur ^ 1;
        int k_base = tile * 32;
        if (tile + 1 < n_tiles) load_kv(nxt, k_base + 32);
        int n_kv_big = min(32, kv_len - k_base);
        wmma_i8_v s0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i8_v s1 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            int dbase = db * 16 + half * 8;
            uint2 k0u = *reinterpret_cast<const uint2*>(&sm_k[cur][col][dbase]);
            uint2 k1u = *reinterpret_cast<const uint2*>(&sm_k[cur][16 + col][dbase]);
            wmma_i2_v kv0 = {(int32_t)k0u.x, (int32_t)k0u.y};
            wmma_i2_v kv1 = {(int32_t)k1u.x, (int32_t)k1u.y};
            s0 = rad_wmma_i32_16x16x16_iu8(true, kv0, true, q_reg[db], s0, false);
            s1 = rad_wmma_i32_16x16x16_iu8(true, kv1, true, q_reg[db], s1, false);
        }
        float local_max = -1e30f;
        float sc0[8], sc1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk0 = half * 8 + i;
            bool ok0 = vq && (tk0 < n_kv_big) && (!is_causal || (k_base + tk0) <= q_idx);
            sc0[i] = ok0 ? ((float)s0[i] * sq_q * sm_sk[cur][tk0]) : -1e30f;
            local_max = fmaxf(local_max, sc0[i]);
            int tk1 = 16 + half * 8 + i;
            bool ok1 = vq && (tk1 < n_kv_big) && (!is_causal || (k_base + tk1) <= q_idx);
            sc1[i] = ok1 ? ((float)s1[i] * sq_q * sm_sk[cur][tk1]) : -1e30f;
            local_max = fmaxf(local_max, sc1[i]);
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        bool need_rescale = (m_q > -1e29f && m_new > m_q);
        float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
#if RAD_ROCM_IS_GFX12
        float p0v[8], p1v[8];
        float local_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p0v[i] = (sc0[i] > -1e20f) ? exp2f(sc0[i] - m_new) : 0.0f;
            p1v[i] = (sc1[i] > -1e20f) ? exp2f(sc1[i] - m_new) : 0.0f;
            local_sum += p0v[i] + p1v[i];
        }
        wmma_i2_v p0_fp8 = {
            rad_pack4_fp8(p0v[0] * 256.0f, p0v[1] * 256.0f, p0v[2] * 256.0f, p0v[3] * 256.0f),
            rad_pack4_fp8(p0v[4] * 256.0f, p0v[5] * 256.0f, p0v[6] * 256.0f, p0v[7] * 256.0f)
        };
        wmma_i2_v p1_fp8 = {
            rad_pack4_fp8(p1v[0] * 256.0f, p1v[1] * 256.0f, p1v[2] * 256.0f, p1v[3] * 256.0f),
            rad_pack4_fp8(p1v[4] * 256.0f, p1v[5] * 256.0f, p1v[6] * 256.0f, p1v[7] * 256.0f)
        };
        l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
        m_q = m_new;
        if (alpha != 1.0f) {
            #pragma unroll
            for (int db = 0; db < DB; ++db) o_acc[db] *= alpha;
        }
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            int d_row = db * 16 + col;
            uint2 v0u = sm_vt_fp8[cur][d_row][half];
            uint2 v1u = sm_vt_fp8[cur][d_row][2 + half];
            wmma_f8_v pv_t = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            pv_t = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)v0u.x, (int32_t)v0u.y}, p0_fp8, pv_t);
            if (n_kv_big > 16) {
                pv_t = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)v1u.x, (int32_t)v1u.y}, p1_fp8, pv_t);
            }
            const float4* vsp = reinterpret_cast<const float4*>(&sm_vsc[cur][db * 16 + half * 8]);
            float4 vs0 = vsp[0], vs1 = vsp[1];
            o_acc[db][0] = fmaf(pv_t[0], vs0.x, o_acc[db][0]);
            o_acc[db][1] = fmaf(pv_t[1], vs0.y, o_acc[db][1]);
            o_acc[db][2] = fmaf(pv_t[2], vs0.z, o_acc[db][2]);
            o_acc[db][3] = fmaf(pv_t[3], vs0.w, o_acc[db][3]);
            o_acc[db][4] = fmaf(pv_t[4], vs1.x, o_acc[db][4]);
            o_acc[db][5] = fmaf(pv_t[5], vs1.y, o_acc[db][5]);
            o_acc[db][6] = fmaf(pv_t[6], vs1.z, o_acc[db][6]);
            o_acc[db][7] = fmaf(pv_t[7], vs1.w, o_acc[db][7]);
        }
#else
        wmma_h8_v p0_reg, p1_reg;
        float local_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float p0 = (sc0[i] > -1e20f) ? exp2f(sc0[i] - m_new) : 0.0f;
            float p1 = (sc1[i] > -1e20f) ? exp2f(sc1[i] - m_new) : 0.0f;
            p0_reg[i] = (_Float16)p0; p1_reg[i] = (_Float16)p1;
            local_sum += p0 + p1;
        }
        l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
        m_q = m_new;
        if (alpha != 1.0f) {
            #pragma unroll
            for (int db = 0; db < DB; ++db) o_acc[db] *= alpha;
        }
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            int d_row = db * 16 + col;
            wmma_h8_v vt0, vt1;
            uint4 v0u = *reinterpret_cast<const uint4*>(&sm_vt[cur][d_row][half * 8]);
            uint4 v1u = *reinterpret_cast<const uint4*>(&sm_vt[cur][d_row][16 + half * 8]);
            const _Float16* vp0 = reinterpret_cast<const _Float16*>(&v0u);
            const _Float16* vp1 = reinterpret_cast<const _Float16*>(&v1u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) { vt0[j] = vp0[j]; vt1[j] = vp1[j]; }
            o_acc[db] = rad_wmma_f32_16x16x16_f16(vt0, p0_reg, o_acc[db]);
            if (n_kv_big > 16) o_acc[db] = rad_wmma_f32_16x16x16_f16(vt1, p1_reg, o_acc[db]);
        }
#endif
        if (tile + 1 < n_tiles) __syncthreads();
    }
    if (vq) {
#if RAD_ROCM_IS_GFX12
        float inv_l = l_q > 0.0f ? (1.0f / (256.0f * l_q)) : 0.0f;
#else
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
#endif
        float* oh = out + (size_t)q_idx * stride_tok + (size_t)h * (size_t)DH;
        #pragma unroll
        for (int db = 0; db < DB; ++db) for (int i = 0; i < 8; ++i) oh[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
    }
}

extern "C" int rad_rocm_flux_sage_enabled() {
    static int en = -1;
    if (en < 0) {
        const char* no_s = getenv("RAD_NO_SAGE");
        const char* en_s = getenv("RAD_FLUX_SAGE");
        if (no_s && no_s[0] != '0') en = 0;
        else if (en_s && en_s[0]) en = (en_s[0] != '0') ? 1 : 0;
        else en = rad_rocm_device_is_gfx12() ? 1 : 0;
    }
    return en;
}

extern "C" void rad_rocm_flux_sage_invalidate() {
    g_rocm_sage_qk_tag = nullptr;
}

extern "C" int rad_rocm_flux_qk_norm_rope_sage(
    hipStream_t s, float* q, float* k, const float* norm_q, const float* norm_k,
    const float* cos_tbl, const float* sin_tbl, int seq_len, int n_head, int dh, float eps)
{
    if (!rad_rocm_flux_sage_enabled() || (dh != 128 && dh != 64) || seq_len < 128) return 0;
    int seq_pad = (seq_len + 31) & ~31;
    size_t qk_bytes = (size_t)n_head * (size_t)seq_pad * (size_t)dh;
    size_t sc_bytes = ((size_t)n_head * (size_t)seq_pad * sizeof(float) + 255u) & ~(size_t)255u;
    uint8_t* base = reinterpret_cast<uint8_t*>(grow_sage_buf(qk_bytes * 2u + sc_bytes * 2u));
    if (!base) return 0;
    int8_t* qi8 = reinterpret_cast<int8_t*>(base);
    int8_t* ki8 = reinterpret_cast<int8_t*>(base + qk_bytes);
    float* sq = reinterpret_cast<float*>(base + qk_bytes * 2u);
    float* sk = reinterpret_cast<float*>(base + qk_bytes * 2u + sc_bytes);
    rad_flux_qk_norm_rope_to_i8_rocm_k<<<dim3(n_head, seq_pad), dim3(32), 0, s>>>(
        q, k, norm_q, norm_k, cos_tbl, sin_tbl, qi8, ki8, sq, sk, seq_len, seq_pad, n_head, dh, eps);
    g_rocm_sage_qk_tag = q; g_rocm_sage_seq = seq_len; g_rocm_sage_heads = n_head; g_rocm_sage_dh = dh;
    return 1;
}

extern "C" int rad_rocm_flux_bidir_attn_sage(
    hipStream_t s, const float* q, const float* k, const _Float16* vh_t, float* out,
    int seq_len, int seq_pad, int n_head, int dh)
{
    if (!rad_rocm_flux_sage_enabled() || (dh != 128 && dh != 64) || seq_len < 128) {
        g_rocm_sage_qk_tag = nullptr;
        return 0;
    }
    size_t qk_bytes = (size_t)n_head * (size_t)seq_pad * (size_t)dh;
    size_t sc_bytes = ((size_t)n_head * (size_t)seq_pad * sizeof(float) + 255u) & ~(size_t)255u;
    uint8_t* base = reinterpret_cast<uint8_t*>(grow_sage_buf(qk_bytes * 2u + sc_bytes * 2u));
    if (!base) return 0;
    int8_t* qi8 = reinterpret_cast<int8_t*>(base);
    int8_t* ki8 = reinterpret_cast<int8_t*>(base + qk_bytes);
    float* sq = reinterpret_cast<float*>(base + qk_bytes * 2u);
    float* sk = reinterpret_cast<float*>(base + qk_bytes * 2u + sc_bytes);
    bool qk_ready = (g_rocm_sage_qk_tag == q && g_rocm_sage_seq == seq_len && g_rocm_sage_heads == n_head && g_rocm_sage_dh == dh);
    g_rocm_sage_qk_tag = nullptr;
    if (!qk_ready) {
        return 0;
    }
    if (dh == 128) {
        rad_flux_bidir_attn_sage_i8_t<128><<<dim3(n_head, (seq_len + 127) / 128), dim3(256), 0, s>>>(
            qi8, ki8, sq, sk, vh_t, out, seq_len, seq_pad, seq_len, seq_pad, n_head, 0);
    } else {
        rad_flux_bidir_attn_sage_i8_t<64><<<dim3(n_head, (seq_len + 127) / 128), dim3(256), 0, s>>>(
            qi8, ki8, sq, sk, vh_t, out, seq_len, seq_pad, seq_len, seq_pad, n_head, 0);
    }
    return 1;
}
