#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include "rad_rocm_arch.cuh"

static __device__ __constant__ float DS_TQ3_C[8] = {
    -2.15194f, -1.34391f, -0.75601f, -0.24509f,
     0.24509f,  0.75601f,  1.34391f,  2.15194f
};

static __device__ __constant__ float DS_TQ4_C[16] = {
    -2.73259f, -2.06902f, -1.61805f, -1.25615f,
    -0.94234f, -0.65676f, -0.38805f, -0.12840f,
     0.12840f,  0.38805f,  0.65676f,  0.94234f,
     1.25615f,  1.61805f,  2.06902f,  2.73259f
};

static __device__ __forceinline__ float ds_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

static __device__ __forceinline__ float ds_tq_sign(int d, uint32_t seed) {
    uint32_t h = (uint32_t)d * 0x9e3779b1u ^ seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

template <int DL>
static __device__ __forceinline__ void ds_fwht_warp(float v[DL], int lane, float inv_sqrt_d) {
#pragma unroll
    for (int i = 0; i < DL; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
    if (DL >= 4) {
#pragma unroll
        for (int i = 0; i < DL; i += 4) {
            float a0 = v[i], b0 = v[i + 2];
            float a1 = v[i + 1], b1 = v[i + 3];
            v[i] = a0 + b0; v[i + 2] = a0 - b0;
            v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
        }
    }
    if (DL == 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a = v[i], b = v[i + 4];
            v[i] = a + b; v[i + 4] = a - b;
        }
    }
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        int hi = lane & off;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            float o = __shfl_xor(v[i], off, 32);
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
#pragma unroll
    for (int i = 0; i < DL; ++i) v[i] *= inv_sqrt_d;
}

__global__ void rad_dstreamer_attn_f16_d128_k(
    const float* __restrict__ q,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int kv_len_imm,
    const int* __restrict__ d_kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int max_ctx,
    int attn_window
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_head || t >= blk_len) return;
    int kv_len = d_kv_len ? d_kv_len[0] : kv_len_imm;
    int group = n_head / n_head_kv;
    int kh = h / group;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    float scale = rsqrtf((float)dh);
    bool causal_blk = (attn_window < 0);
    int eff_win = causal_blk ? -(attn_window + 1) : attn_window;
    int lo = (eff_win > 0 && kv_len > eff_win) ? (kv_len - eff_win) : 0;
    int n_iters = (dh + 31) >> 5;
    const float* qh = q + ((size_t)t * n_head + h) * dh;
    float qreg[4];
    float o_w[4];
    bool exact128 = (dh == 128);
    if (exact128) {
        float4 qv = reinterpret_cast<const float4*>(qh)[lane];
        qreg[0] = qv.x * scale; qreg[1] = qv.y * scale; qreg[2] = qv.z * scale; qreg[3] = qv.w * scale;
        o_w[0] = 0.0f; o_w[1] = 0.0f; o_w[2] = 0.0f; o_w[3] = 0.0f;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            qreg[i] = (d < dh) ? (qh[d] * scale) : 0.0f;
            o_w[i] = 0.0f;
        }
    }
    float m_w = -1e30f;
    float l_w = 0.0f;
    if (k_cache && v_cache && kv_len > lo) {
        if (exact128) {
            for (int pos = lo + wid; pos < kv_len; pos += 8) {
                size_t kv_off = ((size_t)pos * (size_t)n_head_kv + (size_t)kh) * 128u;
                uint2 ku = reinterpret_cast<const uint2*>(k_cache + kv_off)[lane];
                uint2 vu = reinterpret_cast<const uint2*>(v_cache + kv_off)[lane];
                const __half2* kh2 = reinterpret_cast<const __half2*>(&ku);
                const __half2* vh2 = reinterpret_cast<const __half2*>(&vu);
                float2 k0 = __half22float2(kh2[0]), k1 = __half22float2(kh2[1]);
                float2 v0 = __half22float2(vh2[0]), v1 = __half22float2(vh2[1]);
                float dot = fmaf(qreg[0], k0.x, fmaf(qreg[1], k0.y, fmaf(qreg[2], k1.x, qreg[3] * k1.y)));
                dot = ds_warp_sum(dot);
                float nm = fmaxf(m_w, dot);
                float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
                float b = __expf(dot - nm);
                l_w = l_w * a + b;
                m_w = nm;
                o_w[0] = fmaf(o_w[0], a, b * v0.x);
                o_w[1] = fmaf(o_w[1], a, b * v0.y);
                o_w[2] = fmaf(o_w[2], a, b * v1.x);
                o_w[3] = fmaf(o_w[3], a, b * v1.y);
            }
        } else {
            for (int pos = lo + wid; pos < kv_len; pos += 8) {
                size_t kv_off = ((size_t)pos * (size_t)n_head_kv + (size_t)kh) * (size_t)dh;
                const __half* kp = k_cache + kv_off;
                const __half* vp = v_cache + kv_off;
                float dot = 0.0f;
                float vval[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int d = lane + i * 32;
                    float kv = (d < dh) ? __half2float(kp[d]) : 0.0f;
                    vval[i] = (d < dh) ? __half2float(vp[d]) : 0.0f;
                    dot = fmaf(qreg[i], kv, dot);
                }
                dot = ds_warp_sum(dot);
                float nm = fmaxf(m_w, dot);
                float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
                float b = __expf(dot - nm);
                l_w = l_w * a + b;
                m_w = nm;
#pragma unroll
                for (int i = 0; i < 4; ++i) o_w[i] = fmaf(o_w[i], a, b * vval[i]);
            }
        }
    }
    int j_end = causal_blk ? (t + 1) : blk_len;
    if (exact128) {
        for (int j = wid; j < j_end; j += 8) {
            size_t b_off = ((size_t)j * n_head_kv + kh) * 128u;
            float4 kv = reinterpret_cast<const float4*>(k_blk + b_off)[lane];
            float4 vv = reinterpret_cast<const float4*>(v_blk + b_off)[lane];
            float dot = fmaf(qreg[0], kv.x, fmaf(qreg[1], kv.y, fmaf(qreg[2], kv.z, qreg[3] * kv.w)));
            dot = ds_warp_sum(dot);
            float nm = fmaxf(m_w, dot);
            float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
            float b = __expf(dot - nm);
            l_w = l_w * a + b;
            m_w = nm;
            o_w[0] = fmaf(o_w[0], a, b * vv.x);
            o_w[1] = fmaf(o_w[1], a, b * vv.y);
            o_w[2] = fmaf(o_w[2], a, b * vv.z);
            o_w[3] = fmaf(o_w[3], a, b * vv.w);
        }
    } else {
        for (int j = wid; j < j_end; j += 8) {
            const float* kp = k_blk + ((size_t)j * n_head_kv + kh) * dh;
            const float* vp = v_blk + ((size_t)j * n_head_kv + kh) * dh;
            float dot = 0.0f;
            float vval[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane + i * 32;
                float kv = (d < dh) ? kp[d] : 0.0f;
                vval[i] = (d < dh) ? vp[d] : 0.0f;
                dot = fmaf(qreg[i], kv, dot);
            }
            dot = ds_warp_sum(dot);
            float nm = fmaxf(m_w, dot);
            float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
            float b = __expf(dot - nm);
            l_w = l_w * a + b;
            m_w = nm;
#pragma unroll
            for (int i = 0; i < 4; ++i) o_w[i] = fmaf(o_w[i], a, b * vval[i]);
        }
    }
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][128];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    if (exact128) {
        *reinterpret_cast<float4*>(&sm_o[wid][lane * 4]) = make_float4(o_w[0], o_w[1], o_w[2], o_w[3]);
    } else {
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            if (d < dh) sm_o[wid][d] = o_w[i];
        }
    }
    __syncthreads();
    if (wid == 0) {
        float mg = sm_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) mg = fmaxf(mg, sm_m[w]);
        float ww[8];
        float denom = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            ww[w] = (sm_l[w] > 0.0f) ? __expf(sm_m[w] - mg) : 0.0f;
            denom += sm_l[w] * ww[w];
        }
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float* oh = out + ((size_t)t * n_head + h) * dh;
        if (exact128) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                float4 v = *reinterpret_cast<const float4*>(&sm_o[w][lane * 4]);
                acc.x = fmaf(v.x, ww[w], acc.x);
                acc.y = fmaf(v.y, ww[w], acc.y);
                acc.z = fmaf(v.z, ww[w], acc.z);
                acc.w = fmaf(v.w, ww[w], acc.w);
            }
            reinterpret_cast<float4*>(oh)[lane] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
        } else {
            for (int i = 0; i < n_iters; ++i) {
                int d = lane + i * 32;
                if (d < dh) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) acc = fmaf(sm_o[w][d], ww[w], acc);
                    oh[d] = acc * inv;
                }
            }
        }
    }
}

__global__ void rad_dstreamer_attn_f16_d256_k(
    const float* __restrict__ q,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int kv_len_imm,
    const int* __restrict__ d_kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int max_ctx,
    int attn_window
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_head || t >= blk_len) return;
    int kv_len = d_kv_len ? d_kv_len[0] : kv_len_imm;
    int group = n_head / n_head_kv;
    int kh = h / group;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    float scale = rsqrtf((float)dh);
    bool causal_blk = (attn_window < 0);
    int eff_win = causal_blk ? -(attn_window + 1) : attn_window;
    int lo = (eff_win > 0 && kv_len > eff_win) ? (kv_len - eff_win) : 0;
    int n_iters = (dh + 31) >> 5;
    const float* qh = q + ((size_t)t * n_head + h) * dh;
    float qreg[8];
    float o_w[8];
    bool exact256 = (dh == 256);
    if (exact256) {
        const float4* q4 = reinterpret_cast<const float4*>(qh) + lane * 2;
        float4 qa = q4[0], qb = q4[1];
        qreg[0] = qa.x * scale; qreg[1] = qa.y * scale; qreg[2] = qa.z * scale; qreg[3] = qa.w * scale;
        qreg[4] = qb.x * scale; qreg[5] = qb.y * scale; qreg[6] = qb.z * scale; qreg[7] = qb.w * scale;
#pragma unroll
        for (int i = 0; i < 8; ++i) o_w[i] = 0.0f;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            qreg[i] = (d < dh) ? (qh[d] * scale) : 0.0f;
            o_w[i] = 0.0f;
        }
    }
    float m_w = -1e30f;
    float l_w = 0.0f;
    if (k_cache && v_cache && kv_len > lo) {
        if (exact256) {
            for (int pos = lo + wid; pos < kv_len; pos += 8) {
                size_t kv_off = ((size_t)pos * (size_t)n_head_kv + (size_t)kh) * 256u;
                uint4 ku = reinterpret_cast<const uint4*>(k_cache + kv_off)[lane];
                uint4 vu = reinterpret_cast<const uint4*>(v_cache + kv_off)[lane];
                const __half2* kh2 = reinterpret_cast<const __half2*>(&ku);
                const __half2* vh2 = reinterpret_cast<const __half2*>(&vu);
                float2 k0 = __half22float2(kh2[0]), k1 = __half22float2(kh2[1]);
                float2 k2 = __half22float2(kh2[2]), k3 = __half22float2(kh2[3]);
                float2 v0 = __half22float2(vh2[0]), v1 = __half22float2(vh2[1]);
                float2 v2 = __half22float2(vh2[2]), v3 = __half22float2(vh2[3]);
                float dot = fmaf(qreg[0], k0.x, fmaf(qreg[1], k0.y, fmaf(qreg[2], k1.x, fmaf(qreg[3], k1.y,
                            fmaf(qreg[4], k2.x, fmaf(qreg[5], k2.y, fmaf(qreg[6], k3.x, qreg[7] * k3.y)))))));
                dot = ds_warp_sum(dot);
                float nm = fmaxf(m_w, dot);
                float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
                float b = __expf(dot - nm);
                l_w = l_w * a + b;
                m_w = nm;
                o_w[0] = fmaf(o_w[0], a, b * v0.x); o_w[1] = fmaf(o_w[1], a, b * v0.y);
                o_w[2] = fmaf(o_w[2], a, b * v1.x); o_w[3] = fmaf(o_w[3], a, b * v1.y);
                o_w[4] = fmaf(o_w[4], a, b * v2.x); o_w[5] = fmaf(o_w[5], a, b * v2.y);
                o_w[6] = fmaf(o_w[6], a, b * v3.x); o_w[7] = fmaf(o_w[7], a, b * v3.y);
            }
        } else {
            for (int pos = lo + wid; pos < kv_len; pos += 8) {
                size_t kv_off = ((size_t)pos * (size_t)n_head_kv + (size_t)kh) * (size_t)dh;
                const __half* kp = k_cache + kv_off;
                const __half* vp = v_cache + kv_off;
                float dot = 0.0f;
                float vval[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int d = lane + i * 32;
                    float kv = (d < dh) ? __half2float(kp[d]) : 0.0f;
                    vval[i] = (d < dh) ? __half2float(vp[d]) : 0.0f;
                    dot = fmaf(qreg[i], kv, dot);
                }
                dot = ds_warp_sum(dot);
                float nm = fmaxf(m_w, dot);
                float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
                float b = __expf(dot - nm);
                l_w = l_w * a + b;
                m_w = nm;
#pragma unroll
                for (int i = 0; i < 8; ++i) o_w[i] = fmaf(o_w[i], a, b * vval[i]);
            }
        }
    }
    int j_end = causal_blk ? (t + 1) : blk_len;
    if (exact256) {
        for (int j = wid; j < j_end; j += 8) {
            size_t b_off = ((size_t)j * n_head_kv + kh) * 256u;
            const float4* k4 = reinterpret_cast<const float4*>(k_blk + b_off) + lane * 2;
            const float4* v4 = reinterpret_cast<const float4*>(v_blk + b_off) + lane * 2;
            float4 ka = k4[0], kb = k4[1];
            float4 va = v4[0], vb = v4[1];
            float dot = fmaf(qreg[0], ka.x, fmaf(qreg[1], ka.y, fmaf(qreg[2], ka.z, fmaf(qreg[3], ka.w,
                        fmaf(qreg[4], kb.x, fmaf(qreg[5], kb.y, fmaf(qreg[6], kb.z, qreg[7] * kb.w)))))));
            dot = ds_warp_sum(dot);
            float nm = fmaxf(m_w, dot);
            float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
            float b = __expf(dot - nm);
            l_w = l_w * a + b;
            m_w = nm;
            o_w[0] = fmaf(o_w[0], a, b * va.x); o_w[1] = fmaf(o_w[1], a, b * va.y);
            o_w[2] = fmaf(o_w[2], a, b * va.z); o_w[3] = fmaf(o_w[3], a, b * va.w);
            o_w[4] = fmaf(o_w[4], a, b * vb.x); o_w[5] = fmaf(o_w[5], a, b * vb.y);
            o_w[6] = fmaf(o_w[6], a, b * vb.z); o_w[7] = fmaf(o_w[7], a, b * vb.w);
        }
    } else {
        for (int j = wid; j < j_end; j += 8) {
            const float* kp = k_blk + ((size_t)j * n_head_kv + kh) * dh;
            const float* vp = v_blk + ((size_t)j * n_head_kv + kh) * dh;
            float dot = 0.0f;
            float vval[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + i * 32;
                float kv = (d < dh) ? kp[d] : 0.0f;
                vval[i] = (d < dh) ? vp[d] : 0.0f;
                dot = fmaf(qreg[i], kv, dot);
            }
            dot = ds_warp_sum(dot);
            float nm = fmaxf(m_w, dot);
            float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
            float b = __expf(dot - nm);
            l_w = l_w * a + b;
            m_w = nm;
#pragma unroll
            for (int i = 0; i < 8; ++i) o_w[i] = fmaf(o_w[i], a, b * vval[i]);
        }
    }
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][256];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    if (exact256) {
        float4* so4 = reinterpret_cast<float4*>(&sm_o[wid][lane * 8]);
        so4[0] = make_float4(o_w[0], o_w[1], o_w[2], o_w[3]);
        so4[1] = make_float4(o_w[4], o_w[5], o_w[6], o_w[7]);
    } else {
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            if (d < dh) sm_o[wid][d] = o_w[i];
        }
    }
    __syncthreads();
    if (wid == 0) {
        float mg = sm_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) mg = fmaxf(mg, sm_m[w]);
        float ww[8];
        float denom = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            ww[w] = (sm_l[w] > 0.0f) ? __expf(sm_m[w] - mg) : 0.0f;
            denom += sm_l[w] * ww[w];
        }
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float* oh = out + ((size_t)t * n_head + h) * dh;
        if (exact256) {
            float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float4* sp = reinterpret_cast<const float4*>(&sm_o[w][lane * 8]);
                float4 v0 = sp[0], v1 = sp[1];
                a0.x = fmaf(v0.x, ww[w], a0.x); a0.y = fmaf(v0.y, ww[w], a0.y);
                a0.z = fmaf(v0.z, ww[w], a0.z); a0.w = fmaf(v0.w, ww[w], a0.w);
                a1.x = fmaf(v1.x, ww[w], a1.x); a1.y = fmaf(v1.y, ww[w], a1.y);
                a1.z = fmaf(v1.z, ww[w], a1.z); a1.w = fmaf(v1.w, ww[w], a1.w);
            }
            float4* o4 = reinterpret_cast<float4*>(oh) + lane * 2;
            o4[0] = make_float4(a0.x * inv, a0.y * inv, a0.z * inv, a0.w * inv);
            o4[1] = make_float4(a1.x * inv, a1.y * inv, a1.z * inv, a1.w * inv);
        } else {
            for (int i = 0; i < n_iters; ++i) {
                int d = lane + i * 32;
                if (d < dh) {
                    float acc = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) acc = fmaf(sm_o[w][d], ww[w], acc);
                    oh[d] = acc * inv;
                }
            }
        }
    }
}

__global__ void rad_dstreamer_attn_f16_k(
    const float* __restrict__ q,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int kv_len_imm,
    const int* __restrict__ d_kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int max_ctx,
    int attn_window
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_head || t >= blk_len) return;
    int kv_len = d_kv_len ? d_kv_len[0] : kv_len_imm;
    int group = n_head / n_head_kv;
    int kh = h / group;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    float scale = rsqrtf((float)dh);
    bool causal_blk = (attn_window < 0);
    int eff_win = causal_blk ? -(attn_window + 1) : attn_window;
    int lo = (eff_win > 0 && kv_len > eff_win) ? (kv_len - eff_win) : 0;

    const float* qh = q + ((size_t)t * n_head + h) * dh;
    float qreg[16];
    float o_w[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int d = lane + i * 32;
        qreg[i] = (d < dh) ? (qh[d] * scale) : 0.0f;
        o_w[i] = 0.0f;
    }
    float m_w = -1e30f;
    float l_w = 0.0f;

    if (k_cache && v_cache && kv_len > lo) {
        for (int pos = lo + wid; pos < kv_len; pos += 8) {
            size_t kv_off = ((size_t)pos * (size_t)n_head_kv + (size_t)kh) * (size_t)dh;
            const __half* kp = k_cache + kv_off;
            const __half* vp = v_cache + kv_off;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int d = lane + i * 32;
                float kv = (d < dh) ? __half2float(kp[d]) : 0.0f;
                dot = fmaf(qreg[i], kv, dot);
            }
            dot = ds_warp_sum(dot);
            float nm = fmaxf(m_w, dot);
            float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
            float b = __expf(dot - nm);
            l_w = l_w * a + b;
            m_w = nm;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int d = lane + i * 32;
                float vv = (d < dh) ? __half2float(vp[d]) : 0.0f;
                o_w[i] = fmaf(o_w[i], a, b * vv);
            }
        }
    }

    int j_end = causal_blk ? (t + 1) : blk_len;
    for (int j = wid; j < j_end; j += 8) {
        const float* kp = k_blk + ((size_t)j * n_head_kv + kh) * dh;
        const float* vp = v_blk + ((size_t)j * n_head_kv + kh) * dh;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            int d = lane + i * 32;
            float kv = (d < dh) ? kp[d] : 0.0f;
            dot = fmaf(qreg[i], kv, dot);
        }
        dot = ds_warp_sum(dot);
        float nm = fmaxf(m_w, dot);
        float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
        float b = __expf(dot - nm);
        l_w = l_w * a + b;
        m_w = nm;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            int d = lane + i * 32;
            float vv = (d < dh) ? vp[d] : 0.0f;
            o_w[i] = fmaf(o_w[i], a, b * vv);
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][512];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int d = lane + i * 32;
        if (d < dh) sm_o[wid][d] = o_w[i];
    }
    __syncthreads();
    if (wid == 0) {
        float mg = sm_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) mg = fmaxf(mg, sm_m[w]);
        float ww[8];
        float denom = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            ww[w] = (sm_l[w] > 0.0f) ? __expf(sm_m[w] - mg) : 0.0f;
            denom += sm_l[w] * ww[w];
        }
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float* oh = out + ((size_t)t * n_head + h) * dh;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            int d = lane + i * 32;
            if (d < dh) {
                float acc = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) acc = fmaf(sm_o[w][d], ww[w], acc);
                oh[d] = acc * inv;
            }
        }
    }
}

template <int DL, int BITS>
__global__ void rad_dstreamer_attn_tq_k(
    const float* __restrict__ q,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    float* __restrict__ out,
    int kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int attn_window
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_head || t >= blk_len) return;
    int group = n_head / n_head_kv;
    int kh = h / group;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    uint32_t lmask = 1u << lane;
    float inv_sqrt_d = rsqrtf((float)dh);
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * LOG2E;
    int lo = (attn_window > 0 && kv_len > attn_window) ? (kv_len - attn_window) : 0;
    const float* qh = q + ((size_t)t * n_head + h) * dh;

    float q1[DL], q2[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        q1[i] = qh[d] * q_scale * ds_tq_sign(d, 0x51a7c3d9u);
    }
    ds_fwht_warp<DL>(q1, lane, inv_sqrt_d);
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        q2[i] = q1[i] * ds_tq_sign(d, 0xa3f19b27u);
    }
    ds_fwht_warp<DL>(q2, lane, inv_sqrt_d);

    int kw = 1 + DL * (BITS + 1);
    int vw = 1 + DL * BITS;
    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_w[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) o_w[i] = 0.0f;

    if (k_tq && v_tq && kv_len > lo) {
        for (int pos = lo + wid; pos < kv_len; pos += 4) {
            const uint32_t* kp = k_tq + ((size_t)pos * n_head_kv + kh) * kw;
            uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
            uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
            uint32_t kh_u = __shfl(raw0, 0, 32);
            __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
            float sk = __half2float(__low2half(kh2));
            float sr = __half2float(__high2half(kh2));
            float dm = 0.0f, dr = 0.0f;
#pragma unroll
            for (int i = 0; i < DL; ++i) {
                int b0 = 1 + i * BITS;
                uint32_t w0 = (b0 < 32) ? __shfl(raw0, b0, 32) : __shfl(raw1, b0 - 32, 32);
                uint32_t w1 = (b0 + 1 < 32) ? __shfl(raw0, b0 + 1, 32) : __shfl(raw1, b0 - 31, 32);
                uint32_t w2 = (b0 + 2 < 32) ? __shfl(raw0, b0 + 2, 32) : __shfl(raw1, b0 - 30, 32);
                int q_idx = ((w0 & lmask) ? 1 : 0) | ((w1 & lmask) ? 2 : 0) | ((w2 & lmask) ? 4 : 0);
                if (BITS == 4) {
                    uint32_t w3 = (b0 + 3 < 32) ? __shfl(raw0, b0 + 3, 32) : __shfl(raw1, b0 - 29, 32);
                    q_idx |= ((w3 & lmask) ? 8 : 0);
                }
                float cv = (BITS == 3) ? DS_TQ3_C[q_idx] : DS_TQ4_C[q_idx];
                dm = fmaf(q1[i], cv, dm);
                int ridx = 1 + DL * BITS + i;
                uint32_t qs = (ridx < 32) ? __shfl(raw0, ridx, 32) : __shfl(raw1, ridx - 32, 32);
                dr += (qs & lmask) ? q2[i] : -q2[i];
            }
            float dot = ds_warp_sum(fmaf(sk, dm, sr * dr));
            const uint32_t* vp = v_tq + ((size_t)pos * n_head_kv + kh) * vw;
            uint32_t vr0 = (lane < vw) ? vp[lane] : 0u;
            uint32_t vr1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
            uint32_t vh_u = __shfl(vr0, 0, 32);
            float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
            float eo = 1.0f, ec = 1.0f;
            if (dot > m_w) {
                eo = (m_w > -1e29f) ? exp2f(m_w - dot) : 0.0f;
                l_w = fmaf(l_w, eo, 1.0f);
                m_w = dot;
            } else {
                ec = exp2f(dot - m_w);
                l_w += ec;
            }
            float esv = ec * sv;
#pragma unroll
            for (int i = 0; i < DL; ++i) {
                int b0 = 1 + i * BITS;
                uint32_t w0 = (b0 < 32) ? __shfl(vr0, b0, 32) : __shfl(vr1, b0 - 32, 32);
                uint32_t w1 = (b0 + 1 < 32) ? __shfl(vr0, b0 + 1, 32) : __shfl(vr1, b0 - 31, 32);
                uint32_t w2 = (b0 + 2 < 32) ? __shfl(vr0, b0 + 2, 32) : __shfl(vr1, b0 - 30, 32);
                int v_idx = ((w0 & lmask) ? 1 : 0) | ((w1 & lmask) ? 2 : 0) | ((w2 & lmask) ? 4 : 0);
                if (BITS == 4) {
                    uint32_t w3 = (b0 + 3 < 32) ? __shfl(vr0, b0 + 3, 32) : __shfl(vr1, b0 - 29, 32);
                    v_idx |= ((w3 & lmask) ? 8 : 0);
                }
                float cv = (BITS == 3) ? DS_TQ3_C[v_idx] : DS_TQ4_C[v_idx];
                o_w[i] = fmaf(o_w[i], eo, esv * cv);
            }
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][DL * 32];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
#pragma unroll
    for (int i = 0; i < DL; ++i) sm_o[wid][lane * DL + i] = o_w[i];
    __syncthreads();

    if (wid == 0) {
        float m_tq = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? exp2f(sm_m[0] - m_tq) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? exp2f(sm_m[1] - m_tq) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? exp2f(sm_m[2] - m_tq) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? exp2f(sm_m[3] - m_tq) : 0.0f;
        float l_tq = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float o_tq[DL];
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            o_tq[i] = sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3;
        }
        if (l_tq > 0.0f) {
            ds_fwht_warp<DL>(o_tq, lane, inv_sqrt_d);
#pragma unroll
            for (int i = 0; i < DL; ++i) o_tq[i] *= ds_tq_sign(lane * DL + i, 0x51a7c3d9u);
        } else {
#pragma unroll
            for (int i = 0; i < DL; ++i) o_tq[i] = 0.0f;
            m_tq = -1e30f;
        }

        float m_blk = -1e30f;
        float l_blk = 0.0f;
        float o_blk[DL];
#pragma unroll
        for (int i = 0; i < DL; ++i) o_blk[i] = 0.0f;

        for (int j = 0; j < blk_len; ++j) {
            const float* kp = k_blk + ((size_t)j * n_head_kv + kh) * dh;
            const float* vp = v_blk + ((size_t)j * n_head_kv + kh) * dh;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < DL; ++i) {
                int d = lane * DL + i;
                dot = fmaf(qh[d] * q_scale, kp[d], dot);
            }
            dot = ds_warp_sum(dot);
            float eo = 1.0f, ec = 1.0f;
            if (dot > m_blk) {
                eo = (m_blk > -1e29f) ? exp2f(m_blk - dot) : 0.0f;
                l_blk = fmaf(l_blk, eo, 1.0f);
                m_blk = dot;
            } else {
                ec = exp2f(dot - m_blk);
                l_blk += ec;
            }
#pragma unroll
            for (int i = 0; i < DL; ++i) {
                int d = lane * DL + i;
                o_blk[i] = fmaf(o_blk[i], eo, ec * vp[d]);
            }
        }

        float m = fmaxf(m_tq, m_blk);
        float wt = (l_tq > 0.0f) ? exp2f(m_tq - m) : 0.0f;
        float wb = (l_blk > 0.0f) ? exp2f(m_blk - m) : 0.0f;
        float denom = l_tq * wt + l_blk * wb;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float* oh = out + ((size_t)t * n_head + h) * dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            oh[d] = (o_tq[i] * wt + o_blk[i] * wb) * inv;
        }
    }
}

__global__ void rad_dstreamer_gru_step_k(
    const float* __restrict__ ih,
    const float* __restrict__ hh,
    const float* __restrict__ b_ih,
    const float* __restrict__ b_hh,
    const float* __restrict__ g_in,
    float* __restrict__ g_out,
    int batch,
    int gru_hidden
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * gru_hidden;
    if (idx >= total) return;
    int t = idx / gru_hidden;
    int j = idx - t * gru_hidden;
    int g3 = 3 * gru_hidden;
    const float* iht = ih + (size_t)t * g3;
    const float* hht = hh + (size_t)t * g3;
    float ir = iht[j] + (b_ih ? b_ih[j] : 0.0f);
    float iz = iht[gru_hidden + j] + (b_ih ? b_ih[gru_hidden + j] : 0.0f);
    float in_v = iht[2 * gru_hidden + j] + (b_ih ? b_ih[2 * gru_hidden + j] : 0.0f);
    float hr = hht[j] + (b_hh ? b_hh[j] : 0.0f);
    float hz = hht[gru_hidden + j] + (b_hh ? b_hh[gru_hidden + j] : 0.0f);
    float hn = hht[2 * gru_hidden + j] + (b_hh ? b_hh[2 * gru_hidden + j] : 0.0f);
    float r = 1.0f / (1.0f + __expf(-(ir + hr)));
    float z = 1.0f / (1.0f + __expf(-(iz + hz)));
    float n = tanhf(in_v + r * hn);
    g_out[idx] = (1.0f - z) * n + z * g_in[idx];
}

__global__ void rad_dstreamer_swiglu_split_k(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int batch,
    int mlp_rank
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * mlp_rank;
    if (idx >= total) return;
    int t = idx / mlp_rank;
    int j = idx - t * mlp_rank;
    const float* src = gate_up + (size_t)t * (size_t)(2 * mlp_rank);
    float g = src[j];
    float u = src[mlp_rank + j];
    out[idx] = (g / (1.0f + expf(-g))) * u;
}

__global__ void rad_dstreamer_concat_f32_k(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int batch,
    int dim_a,
    int dim_b
) {
    int dim_out = dim_a + dim_b;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * dim_out;
    if (idx >= total) return;
    int t = idx / dim_out;
    int j = idx - t * dim_out;
    out[idx] = (j < dim_a) ? a[(size_t)t * dim_a + j] : b[(size_t)t * dim_b + (j - dim_a)];
}

struct ds_q8_1_blk {
    float d;
    int32_t s;
    int8_t q[32];
};

static __device__ __forceinline__ size_t ds_q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
}

static __device__ __forceinline__ float ds_bf16_to_f32(uint16_t u) {
    uint32_t v = (uint32_t)u << 16;
    return __uint_as_float(v);
}

__global__ void rad_dstreamer_swiglu_q8_k(
    const float* __restrict__ gate_up,
    float* __restrict__ out_f32,
    ds_q8_1_blk* __restrict__ out_q8,
    int batch,
    int mlp_rank
) {
    int bi = blockIdx.x;
    int t = blockIdx.y;
    int nblk = mlp_rank >> 5;
    if (bi >= nblk || t >= batch) return;
    int lane = threadIdx.x;
    int j = bi * 32 + lane;
    const float* src = gate_up + (size_t)t * (size_t)(2 * mlp_rank);
    float g = src[j];
    float u = src[mlp_rank + j];
    float v = (g / (1.0f + __expf(-g))) * u;
    if (out_f32) out_f32[(size_t)t * mlp_rank + j] = v;
    if (out_q8) {
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        float d = amax / 127.0f;
        float inv = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = max(-127, min(127, (int)rintf(v * inv)));
        int qsum = qi;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor(qsum, off, 32);
        ds_q8_1_blk* dst = out_q8 + (size_t)t * nblk + bi;
        if (lane == 0) {
            dst->d = d;
            dst->s = qsum;
        }
        dst->q[lane] = (int8_t)qi;
    }
}

__global__ void rad_dstreamer_gru_step_split_k(
    const float* __restrict__ ih_slot,
    const float* __restrict__ ih_emb,
    const float* __restrict__ hh,
    const float* __restrict__ b_ih,
    const float* __restrict__ b_hh,
    const float* __restrict__ g_in,
    float* __restrict__ g_out,
    int batch,
    int gru_hidden,
    int has_hh
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * gru_hidden;
    if (idx >= total) return;
    int t = idx / gru_hidden;
    int j = idx - t * gru_hidden;
    int g3 = 3 * gru_hidden;
    const float* is0 = ih_slot + (size_t)t * g3;
    const float* ie0 = ih_emb + (size_t)t * g3;
    float ir = is0[j] + ie0[j] + (b_ih ? b_ih[j] : 0.0f);
    float iz = is0[gru_hidden + j] + ie0[gru_hidden + j] + (b_ih ? b_ih[gru_hidden + j] : 0.0f);
    float in_v = is0[2 * gru_hidden + j] + ie0[2 * gru_hidden + j] + (b_ih ? b_ih[2 * gru_hidden + j] : 0.0f);
    float hr = b_hh ? b_hh[j] : 0.0f;
    float hz = b_hh ? b_hh[gru_hidden + j] : 0.0f;
    float hn = b_hh ? b_hh[2 * gru_hidden + j] : 0.0f;
    float gi = 0.0f;
    if (has_hh && hh && g_in) {
        const float* hht = hh + (size_t)t * g3;
        hr += hht[j];
        hz += hht[gru_hidden + j];
        hn += hht[2 * gru_hidden + j];
        gi = g_in[idx];
    }
    float r = 1.0f / (1.0f + __expf(-(ir + hr)));
    float z = 1.0f / (1.0f + __expf(-(iz + hz)));
    float n = tanhf(in_v + r * hn);
    g_out[idx] = (1.0f - z) * n + z * gi;
}

__global__ void rad_dstreamer_shortlist_extract_k(
    const float* __restrict__ logits,
    int* __restrict__ out_ids,
    int vocab,
    int n_rows,
    int n_cand
) {
    int row = blockIdx.x;
    if (row >= n_rows) return;
    int nt = blockDim.x;
    int lane = threadIdx.x;
    int kpt = (n_cand + nt - 1) / nt;
    if (kpt > 8) kpt = 8;
    const float* lr = logits + (size_t)row * (size_t)vocab;
    float bv[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    int bi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int v = lane; v < vocab; v += nt) {
        float x = lr[v];
        if (x > bv[kpt - 1]) {
            int pos = kpt - 1;
            while (pos > 0 && x > bv[pos - 1]) {
                bv[pos] = bv[pos - 1];
                bi[pos] = bi[pos - 1];
                pos -= 1;
            }
            bv[pos] = x;
            bi[pos] = v;
        }
    }
    int* dst = out_ids + (size_t)row * (size_t)n_cand;
    int base = lane * kpt;
    for (int k = 0; k < kpt; ++k) {
        if (base + k < n_cand) dst[base + k] = bi[k];
    }
}

struct ds_sl_part {
    float v0;
    float v1;
    int i0;
    int i1;
};

#define DS_TOP2_INSERT(val_, vid_, bv0_, bv1_, bi0_, bi1_) do { \
    float _v = (val_); int _id = (vid_); \
    if (_v > (bv0_)) { \
        if (_id != (bi0_)) { (bv1_) = (bv0_); (bi1_) = (bi0_); } \
        (bv0_) = _v; (bi0_) = _id; \
    } else if (_v > (bv1_) && _id != (bi0_)) { \
        (bv1_) = _v; (bi1_) = _id; \
    } \
} while (0)

static __device__ __forceinline__ float ds_dot_q4_blk(
    const uint8_t* __restrict__ wrow,
    const __half* __restrict__ wd,
    const ds_q8_1_blk* __restrict__ xb,
    int bi
) {
    uint4 wq = reinterpret_cast<const uint4*>(wrow)[bi];
    const int32_t* xq = reinterpret_cast<const int32_t*>(xb->q);
    int32_t si = 0;
    si = rad_sudot4(false, (int32_t)(wq.x & 0x0F0F0F0Fu), true, xq[0], si, false);
    si = rad_sudot4(false, (int32_t)((wq.x >> 4) & 0x0F0F0F0Fu), true, xq[4], si, false);
    si = rad_sudot4(false, (int32_t)(wq.y & 0x0F0F0F0Fu), true, xq[1], si, false);
    si = rad_sudot4(false, (int32_t)((wq.y >> 4) & 0x0F0F0F0Fu), true, xq[5], si, false);
    si = rad_sudot4(false, (int32_t)(wq.z & 0x0F0F0F0Fu), true, xq[2], si, false);
    si = rad_sudot4(false, (int32_t)((wq.z >> 4) & 0x0F0F0F0Fu), true, xq[6], si, false);
    si = rad_sudot4(false, (int32_t)(wq.w & 0x0F0F0F0Fu), true, xq[3], si, false);
    si = rad_sudot4(false, (int32_t)((wq.w >> 4) & 0x0F0F0F0Fu), true, xq[7], si, false);
    return (__half2float(wd[bi]) * xb->d) * (float)(si - 8 * xb->s);
}

static __device__ __forceinline__ float ds_dot_bf16_vec8(
    uint4 w8,
    float4 x0,
    float4 x1
) {
    float s = __uint_as_float((w8.x & 0xFFFFu) << 16) * x0.x;
    s = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), x0.y, s);
    s = fmaf(__uint_as_float((w8.y & 0xFFFFu) << 16), x0.z, s);
    s = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), x0.w, s);
    s = fmaf(__uint_as_float((w8.z & 0xFFFFu) << 16), x1.x, s);
    s = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), x1.y, s);
    s = fmaf(__uint_as_float((w8.w & 0xFFFFu) << 16), x1.z, s);
    s = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), x1.w, s);
    return s;
}

template <bool SPLIT>
__global__ void rad_dstreamer_shortlist_lm_head_core_k(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_bf16,
    int is_q4,
    const float* __restrict__ x_f32,
    const ds_q8_1_blk* __restrict__ x_q8,
    const int* __restrict__ cand_ids,
    int* __restrict__ out_top_ids,
    float* __restrict__ out_top_vals,
    ds_sl_part* __restrict__ out_parts,
    int batch,
    int n_cand,
    int k_dim,
    float softcap,
    int n_splits
) {
    int split = SPLIT ? (int)blockIdx.x : 0;
    int b = SPLIT ? (int)blockIdx.y : (int)blockIdx.x;
    if (b >= batch) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = ds_q4_soa_row_bytes(nblk);
    const int* cids = cand_ids + (size_t)b * (size_t)n_cand;
    const float* xb_f32 = x_f32 + (size_t)b * (size_t)k_dim;
    const ds_q8_1_blk* xb_q8 = x_q8 + (size_t)b * (size_t)nblk;

    __shared__ __align__(16) union {
        ds_q8_1_blk q8[256];
        float f32[4096];
    } sm_x;

    const bool use_q4_lds = (is_q4 != 0) && (nblk <= 256);
    const bool use_bf16_lds = (is_q4 == 0) && (k_dim <= 4096) && ((k_dim & 3) == 0);
    const bool use_bf16_vec8 = (is_q4 == 0) && ((k_dim & 7) == 0) && ((((uintptr_t)w_bf16) & 15u) == 0u);

    if (use_q4_lds) {
        int total_i32 = nblk * 10;
        const int32_t* src_i32 = reinterpret_cast<const int32_t*>(xb_q8);
        int32_t* dst_i32 = reinterpret_cast<int32_t*>(sm_x.q8);
        for (int i = tid; i < total_i32; i += 256) dst_i32[i] = src_i32[i];
        __syncthreads();
    } else if (use_bf16_lds) {
        int n4 = k_dim >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(xb_f32);
        float4* dst4 = reinterpret_cast<float4*>(sm_x.f32);
        for (int i = tid; i < n4; i += 256) dst4[i] = src4[i];
        __syncthreads();
    }

    const ds_q8_1_blk* xq_ptr = use_q4_lds ? sm_x.q8 : xb_q8;
    const float* xf_ptr = use_bf16_lds ? sm_x.f32 : xb_f32;
    int c_start = split * 8 + wid;
    int c_step = n_splits * 8;

    float bv0 = -1e30f, bv1 = -1e30f;
    int bi0 = 0, bi1 = 0;

    if (is_q4) {
        for (int c = c_start; c < n_cand; c += c_step) {
            int vid = cids[c];
            const uint8_t* wrow = w_q4 + (size_t)vid * rbytes;
            const __half* wd = reinterpret_cast<const __half*>(wrow + (size_t)nblk * 16u);
            float acc = 0.0f;
            for (int bi = lane; bi < nblk; bi += 32) {
                acc += ds_dot_q4_blk(wrow, wd, xq_ptr + bi, bi);
            }
            float val = ds_warp_sum(acc);
            if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
            if (lane == 0) DS_TOP2_INSERT(val, vid, bv0, bv1, bi0, bi1);
        }
    } else if (use_bf16_vec8) {
        int n8 = k_dim >> 3;
        const float4* xf4 = reinterpret_cast<const float4*>(xf_ptr);
        for (int c = c_start; c < n_cand; c += c_step) {
            int vid = cids[c];
            const uint4* w8p = reinterpret_cast<const uint4*>(w_bf16 + (size_t)vid * (size_t)k_dim);
            float acc = 0.0f;
            for (int d8 = lane; d8 < n8; d8 += 32) {
                acc += ds_dot_bf16_vec8(w8p[d8], xf4[d8 * 2], xf4[d8 * 2 + 1]);
            }
            float val = ds_warp_sum(acc);
            if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
            if (lane == 0) DS_TOP2_INSERT(val, vid, bv0, bv1, bi0, bi1);
        }
    } else {
        for (int c = c_start; c < n_cand; c += c_step) {
            int vid = cids[c];
            const uint16_t* wrow = w_bf16 + (size_t)vid * (size_t)k_dim;
            float acc = 0.0f;
            for (int d = lane; d < k_dim; d += 32) {
                acc = fmaf(ds_bf16_to_f32(wrow[d]), xf_ptr[d], acc);
            }
            float val = ds_warp_sum(acc);
            if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
            if (lane == 0) DS_TOP2_INSERT(val, vid, bv0, bv1, bi0, bi1);
        }
    }

    __shared__ float sm_v0[8];
    __shared__ float sm_v1[8];
    __shared__ int sm_i0[8];
    __shared__ int sm_i1[8];
    if (lane == 0) {
        sm_v0[wid] = bv0; sm_v1[wid] = bv1;
        sm_i0[wid] = bi0; sm_i1[wid] = bi1;
    }
    __syncthreads();

    if (tid == 0) {
        float g0 = -1e30f, g1 = -1e30f;
        int gi0 = 0, gi1 = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            DS_TOP2_INSERT(sm_v0[w], sm_i0[w], g0, g1, gi0, gi1);
            DS_TOP2_INSERT(sm_v1[w], sm_i1[w], g0, g1, gi0, gi1);
        }
        if (SPLIT) {
            ds_sl_part p;
            p.v0 = g0; p.v1 = g1; p.i0 = gi0; p.i1 = gi1;
            out_parts[b * n_splits + split] = p;
        } else {
            out_top_ids[b * 2 + 0] = gi0;
            out_top_ids[b * 2 + 1] = gi1;
            out_top_vals[b * 2 + 0] = g0;
            out_top_vals[b * 2 + 1] = g1;
        }
    }
}

__global__ void rad_dstreamer_shortlist_reduce_k(
    const ds_sl_part* __restrict__ parts,
    int* __restrict__ out_top_ids,
    float* __restrict__ out_top_vals,
    int batch,
    int n_splits
) {
    int b = blockIdx.x;
    if (b >= batch) return;
    int lane = threadIdx.x;
    __shared__ ds_sl_part sm_p[32];
    if (lane < n_splits) {
        sm_p[lane] = parts[b * n_splits + lane];
    }
    __syncthreads();
    if (lane == 0) {
        float g0 = -1e30f, g1 = -1e30f;
        int gi0 = 0, gi1 = 0;
        for (int i = 0; i < n_splits; ++i) {
            DS_TOP2_INSERT(sm_p[i].v0, sm_p[i].i0, g0, g1, gi0, gi1);
            DS_TOP2_INSERT(sm_p[i].v1, sm_p[i].i1, g0, g1, gi0, gi1);
        }
        out_top_ids[b * 2 + 0] = gi0;
        out_top_ids[b * 2 + 1] = gi1;
        out_top_vals[b * 2 + 0] = g0;
        out_top_vals[b * 2 + 1] = g1;
    }
}

__global__ void rad_dstreamer_top2_logits_k(
    const float* __restrict__ logits,
    int* __restrict__ out_top_ids,
    float* __restrict__ out_top_vals,
    int batch,
    int vocab
) {
    int b = blockIdx.x;
    if (b >= batch) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* lr = logits + (size_t)b * (size_t)vocab;
    float bv0 = -1e30f, bv1 = -1e30f;
    int bi0 = 0, bi1 = 0;
    if (((vocab & 3) == 0) && ((((uintptr_t)lr) & 15u) == 0u)) {
        int n4 = vocab >> 2;
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        for (int v4 = tid; v4 < n4; v4 += 256) {
            float4 x = lr4[v4];
            int base = v4 << 2;
            if (x.x > bv0) { bv1 = bv0; bi1 = bi0; bv0 = x.x; bi0 = base; } else if (x.x > bv1) { bv1 = x.x; bi1 = base; }
            if (x.y > bv0) { bv1 = bv0; bi1 = bi0; bv0 = x.y; bi0 = base + 1; } else if (x.y > bv1) { bv1 = x.y; bi1 = base + 1; }
            if (x.z > bv0) { bv1 = bv0; bi1 = bi0; bv0 = x.z; bi0 = base + 2; } else if (x.z > bv1) { bv1 = x.z; bi1 = base + 2; }
            if (x.w > bv0) { bv1 = bv0; bi1 = bi0; bv0 = x.w; bi0 = base + 3; } else if (x.w > bv1) { bv1 = x.w; bi1 = base + 3; }
        }
    } else {
        for (int v = tid; v < vocab; v += 256) {
            float val = lr[v];
            if (val > bv0) {
                bv1 = bv0; bi1 = bi0;
                bv0 = val; bi0 = v;
            } else if (val > bv1) {
                bv1 = val; bi1 = v;
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float c0 = __shfl_xor(bv0, off, 32);
        float c1 = __shfl_xor(bv1, off, 32);
        int ci0 = __shfl_xor(bi0, off, 32);
        int ci1 = __shfl_xor(bi1, off, 32);
        DS_TOP2_INSERT(c0, ci0, bv0, bv1, bi0, bi1);
        DS_TOP2_INSERT(c1, ci1, bv0, bv1, bi0, bi1);
    }
    __shared__ float sm_v0[8];
    __shared__ float sm_v1[8];
    __shared__ int sm_i0[8];
    __shared__ int sm_i1[8];
    if (lane == 0) {
        sm_v0[wid] = bv0; sm_v1[wid] = bv1;
        sm_i0[wid] = bi0; sm_i1[wid] = bi1;
    }
    __syncthreads();
    if (tid == 0) {
        float g0 = -1e30f, g1 = -1e30f;
        int gi0 = 0, gi1 = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            DS_TOP2_INSERT(sm_v0[w], sm_i0[w], g0, g1, gi0, gi1);
            DS_TOP2_INSERT(sm_v1[w], sm_i1[w], g0, g1, gi0, gi1);
        }
        out_top_ids[b * 2 + 0] = gi0;
        out_top_ids[b * 2 + 1] = gi1;
        out_top_vals[b * 2 + 0] = g0;
        out_top_vals[b * 2 + 1] = g1;
    }
}

extern "C" {

int rad_dstreamer_attn_f16(
    hipStream_t s,
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    float* out,
    int kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int max_ctx,
    int attn_window
) {
    if (blk_len <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return 0;
    if (dh <= 128) {
        hipLaunchKernelGGL(
            rad_dstreamer_attn_f16_d128_k,
            dim3(n_head, blk_len), dim3(256), 0, s,
            q, k_blk, v_blk,
            reinterpret_cast<const __half*>(k_cache),
            reinterpret_cast<const __half*>(v_cache),
            out, kv_len, nullptr, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
        );
        return 0;
    }
    if (dh <= 256) {
        hipLaunchKernelGGL(
            rad_dstreamer_attn_f16_d256_k,
            dim3(n_head, blk_len), dim3(256), 0, s,
            q, k_blk, v_blk,
            reinterpret_cast<const __half*>(k_cache),
            reinterpret_cast<const __half*>(v_cache),
            out, kv_len, nullptr, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
        );
        return 0;
    }
    hipLaunchKernelGGL(
        rad_dstreamer_attn_f16_k,
        dim3(n_head, blk_len), dim3(256), 0, s,
        q, k_blk, v_blk,
        reinterpret_cast<const __half*>(k_cache),
        reinterpret_cast<const __half*>(v_cache),
        out, kv_len, nullptr, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
    );
    return 0;
}

int rad_dstreamer_attn_f16_dpos(
    hipStream_t s,
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    float* out,
    const int* d_kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int max_ctx,
    int attn_window
) {
    if (blk_len <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return 0;
    if (dh <= 128) {
        hipLaunchKernelGGL(
            rad_dstreamer_attn_f16_d128_k,
            dim3(n_head, blk_len), dim3(256), 0, s,
            q, k_blk, v_blk,
            reinterpret_cast<const __half*>(k_cache),
            reinterpret_cast<const __half*>(v_cache),
            out, 0, d_kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
        );
        return 0;
    }
    if (dh <= 256) {
        hipLaunchKernelGGL(
            rad_dstreamer_attn_f16_d256_k,
            dim3(n_head, blk_len), dim3(256), 0, s,
            q, k_blk, v_blk,
            reinterpret_cast<const __half*>(k_cache),
            reinterpret_cast<const __half*>(v_cache),
            out, 0, d_kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
        );
        return 0;
    }
    hipLaunchKernelGGL(
        rad_dstreamer_attn_f16_k,
        dim3(n_head, blk_len), dim3(256), 0, s,
        q, k_blk, v_blk,
        reinterpret_cast<const __half*>(k_cache),
        reinterpret_cast<const __half*>(v_cache),
        out, 0, d_kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
    );
    return 0;
}

int rad_dstreamer_attn_tq(
    hipStream_t s,
    const float* q,
    const float* k_blk,
    const float* v_blk,
    const uint32_t* k_tq,
    const uint32_t* v_tq,
    float* out,
    int kv_len,
    int blk_len,
    int n_head,
    int n_head_kv,
    int dh,
    int,
    int attn_window,
    int tq_bits
) {
    if (blk_len <= 0 || n_head <= 0 || n_head_kv <= 0 || dh <= 0) return 0;
    dim3 grid(n_head, blk_len);
    if (tq_bits == 3) {
        if (dh == 64) hipLaunchKernelGGL((rad_dstreamer_attn_tq_k<2, 3>), grid, dim3(128), 0, s, q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else if (dh == 128) hipLaunchKernelGGL((rad_dstreamer_attn_tq_k<4, 3>), grid, dim3(128), 0, s, q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else if (dh == 256) hipLaunchKernelGGL((rad_dstreamer_attn_tq_k<8, 3>), grid, dim3(128), 0, s, q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else return -1;
    } else if (tq_bits == 4) {
        if (dh == 64) hipLaunchKernelGGL((rad_dstreamer_attn_tq_k<2, 4>), grid, dim3(128), 0, s, q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else if (dh == 128) hipLaunchKernelGGL((rad_dstreamer_attn_tq_k<4, 4>), grid, dim3(128), 0, s, q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else if (dh == 256) hipLaunchKernelGGL((rad_dstreamer_attn_tq_k<8, 4>), grid, dim3(128), 0, s, q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else return -1;
    } else {
        return -1;
    }
    return 0;
}

int rad_dstreamer_gru_step(
    hipStream_t s,
    const float* ih,
    const float* hh,
    const float* b_ih,
    const float* b_hh,
    const float* g_in,
    float* g_out,
    int batch,
    int gru_hidden
) {
    int total = batch * gru_hidden;
    if (total <= 0) return 0;
    int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(rad_dstreamer_gru_step_k, dim3(blocks), dim3(256), 0, s, ih, hh, b_ih, b_hh, g_in, g_out, batch, gru_hidden);
    return 0;
}

int rad_dstreamer_swiglu_split(
    hipStream_t s,
    const float* gate_up,
    float* out,
    int batch,
    int mlp_rank
) {
    int total = batch * mlp_rank;
    if (total <= 0) return 0;
    int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(rad_dstreamer_swiglu_split_k, dim3(blocks), dim3(256), 0, s, gate_up, out, batch, mlp_rank);
    return 0;
}

int rad_dstreamer_concat_f32(
    hipStream_t s,
    const float* a,
    const float* b,
    float* out,
    int batch,
    int dim_a,
    int dim_b
) {
    int total = batch * (dim_a + dim_b);
    if (total <= 0) return 0;
    int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(rad_dstreamer_concat_f32_k, dim3(blocks), dim3(256), 0, s, a, b, out, batch, dim_a, dim_b);
    return 0;
}

int rad_dstreamer_swiglu_q8(
    hipStream_t s,
    const float* gate_up,
    float* out_f32,
    void* out_q8,
    int batch,
    int mlp_rank
) {
    if (batch <= 0 || mlp_rank <= 0 || (mlp_rank & 31) != 0) return -1;
    int nblk = mlp_rank >> 5;
    hipLaunchKernelGGL(
        rad_dstreamer_swiglu_q8_k,
        dim3(nblk, batch), dim3(32), 0, s,
        gate_up, out_f32, reinterpret_cast<ds_q8_1_blk*>(out_q8), batch, mlp_rank
    );
    return 0;
}

int rad_dstreamer_gru_step_split(
    hipStream_t s,
    const float* ih_slot,
    const float* ih_emb,
    const float* hh,
    const float* b_ih,
    const float* b_hh,
    const float* g_in,
    float* g_out,
    int batch,
    int gru_hidden,
    int has_hh
) {
    int total = batch * gru_hidden;
    if (total <= 0) return 0;
    int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(
        rad_dstreamer_gru_step_split_k,
        dim3(blocks), dim3(256), 0, s,
        ih_slot, ih_emb, hh, b_ih, b_hh, g_in, g_out, batch, gru_hidden, has_hh
    );
    return 0;
}

int rad_dstreamer_shortlist_extract(
    hipStream_t s,
    const float* logits,
    int* out_ids,
    int vocab,
    int n_rows,
    int n_cand
) {
    if (vocab <= 0 || n_rows <= 0 || n_cand <= 0) return 0;
    int nt = (n_cand + 1) / 2;
    if (nt > 256) nt = 256;
    if (nt < 1) nt = 1;
    hipLaunchKernelGGL(rad_dstreamer_shortlist_extract_k, dim3(n_rows), dim3(nt), 0, s, logits, out_ids, vocab, n_rows, n_cand);
    return 0;
}

int rad_dstreamer_shortlist_lm_head(
    hipStream_t s,
    const uint8_t* w_q4,
    const uint16_t* w_bf16,
    int is_q4,
    const float* x_f32,
    const void* x_q8,
    const int* cand_ids,
    int* out_top_ids,
    float* out_top_vals,
    int batch,
    int n_cand,
    int k_dim,
    float softcap
) {
    if (batch <= 0 || k_dim <= 0) return 0;
    if (is_q4 == 3) {
        hipLaunchKernelGGL(
            rad_dstreamer_top2_logits_k,
            dim3(batch), dim3(256), 0, s,
            x_f32, out_top_ids, out_top_vals, batch, k_dim
        );
        return 0;
    }
    if (n_cand <= 0) return 0;
    if (n_cand >= 128 && batch <= 16) {
        int n_splits = (batch <= 2) ? 16 : (batch <= 4) ? 8 : 4;
        while (n_splits > 1 && n_splits * 8 > n_cand) n_splits >>= 1;
        if (n_splits > 1) {
            static ds_sl_part* s_part_buf = nullptr;
            if (!s_part_buf) {
                hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
                if (hipStreamIsCapturing(s, &cap) == hipSuccess && cap == hipStreamCaptureStatusNone) {
                    ds_sl_part* p = nullptr;
                    if (hipMalloc(&p, 256u * sizeof(ds_sl_part)) == hipSuccess) {
                        s_part_buf = p;
                    }
                }
            }
            if (s_part_buf && batch * n_splits <= 256) {
                hipLaunchKernelGGL(
                    (rad_dstreamer_shortlist_lm_head_core_k<true>),
                    dim3(n_splits, batch), dim3(256), 0, s,
                    w_q4, w_bf16, is_q4, x_f32, reinterpret_cast<const ds_q8_1_blk*>(x_q8),
                    cand_ids, out_top_ids, out_top_vals, s_part_buf,
                    batch, n_cand, k_dim, softcap, n_splits
                );
                hipLaunchKernelGGL(
                    rad_dstreamer_shortlist_reduce_k,
                    dim3(batch), dim3(32), 0, s,
                    s_part_buf, out_top_ids, out_top_vals, batch, n_splits
                );
                return 0;
            }
        }
    }
    hipLaunchKernelGGL(
        (rad_dstreamer_shortlist_lm_head_core_k<false>),
        dim3(batch), dim3(256), 0, s,
        w_q4, w_bf16, is_q4, x_f32, reinterpret_cast<const ds_q8_1_blk*>(x_q8),
        cand_ids, out_top_ids, out_top_vals, nullptr,
        batch, n_cand, k_dim, softcap, 1
    );
    return 0;
}

}
