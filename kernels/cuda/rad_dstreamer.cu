#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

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
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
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
    if constexpr (DL >= 4) {
#pragma unroll
        for (int i = 0; i < DL; i += 4) {
            float a0 = v[i], b0 = v[i + 2];
            float a1 = v[i + 1], b1 = v[i + 3];
            v[i] = a0 + b0; v[i + 2] = a0 - b0;
            v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
        }
    }
    if constexpr (DL == 8) {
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
            float o = __shfl_xor_sync(0xffffffffu, v[i], off);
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
    if (dh == 128) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + ((size_t)t * n_head + h) * 128u);
        float4 qv = qh4[lane];
        qv.x *= scale; qv.y *= scale; qv.z *= scale; qv.w *= scale;
        float4 ow = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float m_w = -1e30f;
        float l_w = 0.0f;
        if (k_cache && v_cache && kv_len > lo) {
            for (int pos = lo + wid; pos < kv_len; pos += 8) {
                size_t kv_off = ((size_t)pos * (size_t)n_head_kv + (size_t)kh) * 128u;
                uint2 kp2 = reinterpret_cast<const uint2*>(k_cache + kv_off)[lane];
                uint2 vp2 = reinterpret_cast<const uint2*>(v_cache + kv_off)[lane];
                float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kp2.x));
                float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kp2.y));
                float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vp2.x));
                float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vp2.y));
                float dot = fmaf(qv.x, k0.x, fmaf(qv.y, k0.y, fmaf(qv.z, k1.x, qv.w * k1.y)));
                dot = ds_warp_sum(dot);
                float nm = fmaxf(m_w, dot);
                float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
                float b = __expf(dot - nm);
                l_w = l_w * a + b;
                m_w = nm;
                ow.x = fmaf(ow.x, a, b * v0.x);
                ow.y = fmaf(ow.y, a, b * v0.y);
                ow.z = fmaf(ow.z, a, b * v1.x);
                ow.w = fmaf(ow.w, a, b * v1.y);
            }
        }
        int j_end = causal_blk ? (t + 1) : blk_len;
        for (int j = wid; j < j_end; j += 8) {
            const float4* kp4 = reinterpret_cast<const float4*>(k_blk + ((size_t)j * n_head_kv + kh) * 128u);
            const float4* vp4 = reinterpret_cast<const float4*>(v_blk + ((size_t)j * n_head_kv + kh) * 128u);
            float4 kv = kp4[lane];
            float4 vv = vp4[lane];
            float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
            dot = ds_warp_sum(dot);
            float nm = fmaxf(m_w, dot);
            float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
            float b = __expf(dot - nm);
            l_w = l_w * a + b;
            m_w = nm;
            ow.x = fmaf(ow.x, a, b * vv.x);
            ow.y = fmaf(ow.y, a, b * vv.y);
            ow.z = fmaf(ow.z, a, b * vv.z);
            ow.w = fmaf(ow.w, a, b * vv.w);
        }
        __shared__ float sm_m[8];
        __shared__ float sm_l[8];
        __shared__ float4 sm_o4[8][32];
        if (lane == 0) {
            sm_m[wid] = m_w;
            sm_l[wid] = l_w;
        }
        sm_o4[wid][lane] = ow;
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
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                float4 sw = sm_o4[w][lane];
                acc.x = fmaf(sw.x, ww[w], acc.x);
                acc.y = fmaf(sw.y, ww[w], acc.y);
                acc.z = fmaf(sw.z, ww[w], acc.z);
                acc.w = fmaf(sw.w, ww[w], acc.w);
            }
            acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
            reinterpret_cast<float4*>(out + ((size_t)t * n_head + h) * 128u)[lane] = acc;
        }
        return;
    }
    int n_iters = (dh + 31) >> 5;
    const float* qh = q + ((size_t)t * n_head + h) * dh;
    float qreg[4];
    float o_w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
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
    int j_end = causal_blk ? (t + 1) : blk_len;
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
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][128];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    for (int i = 0; i < n_iters; ++i) {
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
#pragma unroll
    for (int i = 0; i < 8; ++i) {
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
    int j_end = causal_blk ? (t + 1) : blk_len;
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
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][256];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    for (int i = 0; i < n_iters; ++i) {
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
    int t0 = blockIdx.y * 4;
    if (h >= n_head || t0 >= blk_len) return;
    int nt = min(4, blk_len - t0);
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

    float qreg[4][8];
    float m_w[4];
    float l_w[4];
    float o_w[4][8];
    for (int qt = 0; qt < nt; ++qt) {
        const float* qh = q + ((size_t)(t0 + qt) * n_head + h) * dh;
        m_w[qt] = -1e30f;
        l_w[qt] = 0.0f;
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            qreg[qt][i] = (d < dh) ? (qh[d] * scale) : 0.0f;
            o_w[qt][i] = 0.0f;
        }
    }

    if (k_cache && v_cache && kv_len > lo) {
        for (int pos = lo + wid; pos < kv_len; pos += 4) {
            size_t kv_off = ((size_t)pos * (size_t)n_head_kv + (size_t)kh) * (size_t)dh;
            const __half* kp = k_cache + kv_off;
            const __half* vp = v_cache + kv_off;
            float kval[8];
            float vval[8];
            for (int i = 0; i < n_iters; ++i) {
                int d = lane + i * 32;
                kval[i] = (d < dh) ? __half2float(kp[d]) : 0.0f;
                vval[i] = (d < dh) ? __half2float(vp[d]) : 0.0f;
            }
            for (int qt = 0; qt < nt; ++qt) {
                float dot = 0.0f;
                for (int i = 0; i < n_iters; ++i) dot = fmaf(qreg[qt][i], kval[i], dot);
                dot = ds_warp_sum(dot);
                float nm = fmaxf(m_w[qt], dot);
                float a = (m_w[qt] > -1e29f) ? __expf(m_w[qt] - nm) : 0.0f;
                float b = __expf(dot - nm);
                l_w[qt] = l_w[qt] * a + b;
                m_w[qt] = nm;
                for (int i = 0; i < n_iters; ++i) o_w[qt][i] = fmaf(o_w[qt][i], a, b * vval[i]);
            }
        }
    }

    for (int j = wid; j < blk_len; j += 4) {
        const float* kp = k_blk + ((size_t)j * n_head_kv + kh) * dh;
        const float* vp = v_blk + ((size_t)j * n_head_kv + kh) * dh;
        float kval[8];
        float vval[8];
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            kval[i] = (d < dh) ? kp[d] : 0.0f;
            vval[i] = (d < dh) ? vp[d] : 0.0f;
        }
        for (int qt = 0; qt < nt; ++qt) {
            if (causal_blk && j > t0 + qt) continue;
            float dot = 0.0f;
            for (int i = 0; i < n_iters; ++i) dot = fmaf(qreg[qt][i], kval[i], dot);
            dot = ds_warp_sum(dot);
            float nm = fmaxf(m_w[qt], dot);
            float a = (m_w[qt] > -1e29f) ? __expf(m_w[qt] - nm) : 0.0f;
            float b = __expf(dot - nm);
            l_w[qt] = l_w[qt] * a + b;
            m_w[qt] = nm;
            for (int i = 0; i < n_iters; ++i) o_w[qt][i] = fmaf(o_w[qt][i], a, b * vval[i]);
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][256];
    for (int qt = 0; qt < nt; ++qt) {
        if (lane == 0) {
            sm_m[wid] = m_w[qt];
            sm_l[wid] = l_w[qt];
        }
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            if (d < dh) sm_o[wid][d] = o_w[qt][i];
        }
        __syncthreads();
        if (wid == 0) {
            float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float w0 = (sm_l[0] > 0.0f) ? __expf(sm_m[0] - mg) : 0.0f;
            float w1 = (sm_l[1] > 0.0f) ? __expf(sm_m[1] - mg) : 0.0f;
            float w2 = (sm_l[2] > 0.0f) ? __expf(sm_m[2] - mg) : 0.0f;
            float w3 = (sm_l[3] > 0.0f) ? __expf(sm_m[3] - mg) : 0.0f;
            float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
            float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            float* oh = out + ((size_t)(t0 + qt) * n_head + h) * dh;
            for (int i = 0; i < n_iters; ++i) {
                int d = lane + i * 32;
                if (d < dh) {
                    oh[d] = (sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3) * inv;
                }
            }
        }
        __syncthreads();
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
            uint32_t kh_u = __shfl_sync(0xffffffffu, raw0, 0);
            __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
            float sk = __half2float(__low2half(kh2));
            float sr = __half2float(__high2half(kh2));
            float dm = 0.0f, dr = 0.0f;
#pragma unroll
            for (int i = 0; i < DL; ++i) {
                int b0 = 1 + i * BITS;
                uint32_t w0 = (b0 < 32) ? __shfl_sync(0xffffffffu, raw0, b0) : __shfl_sync(0xffffffffu, raw1, b0 - 32);
                uint32_t w1 = (b0 + 1 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 1) : __shfl_sync(0xffffffffu, raw1, b0 - 31);
                uint32_t w2 = (b0 + 2 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 2) : __shfl_sync(0xffffffffu, raw1, b0 - 30);
                int q_idx = ((w0 & lmask) ? 1 : 0) | ((w1 & lmask) ? 2 : 0) | ((w2 & lmask) ? 4 : 0);
                if constexpr (BITS == 4) {
                    uint32_t w3 = (b0 + 3 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 3) : __shfl_sync(0xffffffffu, raw1, b0 - 29);
                    q_idx |= ((w3 & lmask) ? 8 : 0);
                }
                float cv = (BITS == 3) ? DS_TQ3_C[q_idx] : DS_TQ4_C[q_idx];
                dm = fmaf(q1[i], cv, dm);
                int ridx = 1 + DL * BITS + i;
                uint32_t qs = (ridx < 32) ? __shfl_sync(0xffffffffu, raw0, ridx) : __shfl_sync(0xffffffffu, raw1, ridx - 32);
                dr += (qs & lmask) ? q2[i] : -q2[i];
            }
            float dot = ds_warp_sum(fmaf(sk, dm, sr * dr));
            const uint32_t* vp = v_tq + ((size_t)pos * n_head_kv + kh) * vw;
            uint32_t vr0 = (lane < vw) ? vp[lane] : 0u;
            uint32_t vr1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
            uint32_t vh_u = __shfl_sync(0xffffffffu, vr0, 0);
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
                uint32_t w0 = (b0 < 32) ? __shfl_sync(0xffffffffu, vr0, b0) : __shfl_sync(0xffffffffu, vr1, b0 - 32);
                uint32_t w1 = (b0 + 1 < 32) ? __shfl_sync(0xffffffffu, vr0, b0 + 1) : __shfl_sync(0xffffffffu, vr1, b0 - 31);
                uint32_t w2 = (b0 + 2 < 32) ? __shfl_sync(0xffffffffu, vr0, b0 + 2) : __shfl_sync(0xffffffffu, vr1, b0 - 30);
                int v_idx = ((w0 & lmask) ? 1 : 0) | ((w1 & lmask) ? 2 : 0) | ((w2 & lmask) ? 4 : 0);
                if constexpr (BITS == 4) {
                    uint32_t w3 = (b0 + 3 < 32) ? __shfl_sync(0xffffffffu, vr0, b0 + 3) : __shfl_sync(0xffffffffu, vr1, b0 - 29);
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
    float r = 1.0f / (1.0f + expf(-(ir + hr)));
    float z = 1.0f / (1.0f + expf(-(iz + hz)));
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
    int32_t q[8];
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
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float d = amax / 127.0f;
        float inv = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int qi = max(-127, min(127, __float2int_rn(v * inv)));
        int qsum = qi;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        ds_q8_1_blk* dst = out_q8 + (size_t)t * nblk + bi;
        if (lane == 0) {
            dst->d = d;
            dst->s = qsum;
        }
        reinterpret_cast<int8_t*>(dst->q)[lane] = (int8_t)qi;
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

__global__ void rad_dstreamer_shortlist_lm_head_k(
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_bf16,
    int is_q4,
    const float* __restrict__ x_f32,
    const ds_q8_1_blk* __restrict__ x_q8,
    const int* __restrict__ cand_ids,
    int* __restrict__ out_top_ids,
    float* __restrict__ out_top_vals,
    int batch,
    int n_cand,
    int k_dim,
    float softcap
) {
    int b = blockIdx.x;
    if (b >= batch) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = ds_q4_soa_row_bytes(nblk);
    const int* cids = cand_ids + (size_t)b * (size_t)n_cand;
    const float* xb_f32 = x_f32 + (size_t)b * (size_t)k_dim;
    const ds_q8_1_blk* xb_q8 = x_q8 + (size_t)b * (size_t)nblk;

    extern __shared__ uint8_t sm_raw[];
    float* sm_xf = reinterpret_cast<float*>(sm_raw);
    ds_q8_1_blk* sm_xq = reinterpret_cast<ds_q8_1_blk*>(sm_raw);
    bool use_sm_f = (!is_q4 && (k_dim & 7) == 0 && k_dim <= 4096);
    bool use_sm_q = (is_q4 && nblk <= 256);
    if (use_sm_f) {
        const float4* src4 = reinterpret_cast<const float4*>(xb_f32);
        float4* dst4 = reinterpret_cast<float4*>(sm_xf);
        int n4 = k_dim >> 2;
        for (int i = tid; i < n4; i += 256) dst4[i] = src4[i];
        __syncthreads();
    } else if (use_sm_q) {
        for (int bi = wid; bi < nblk; bi += 8) {
            const ds_q8_1_blk& sb = xb_q8[bi];
            if (lane < 8) sm_xq[bi].q[lane] = sb.q[lane];
            if (lane == 0) { sm_xq[bi].d = sb.d; sm_xq[bi].s = sb.s; }
        }
        __syncthreads();
    }

    float bv0 = -1e30f, bv1 = -1e30f;
    int bi0 = 0, bi1 = 0;

    for (int c = wid; c < n_cand; c += 8) {
        int vid = cids[c];
        float acc = 0.0f;
        if (is_q4) {
            const uint8_t* wrow = w_q4 + (size_t)vid * rbytes;
            const __half* wd = reinterpret_cast<const __half*>(wrow + (size_t)nblk * 16u);
            const ds_q8_1_blk* xsrc = use_sm_q ? sm_xq : xb_q8;
            for (int bi = lane; bi < nblk; bi += 32) {
                uint4 q4 = reinterpret_cast<const uint4*>(wrow)[bi];
                ds_q8_1_blk xb = xsrc[bi];
                int32_t s0 = 0, s1 = 0;
                s0 = __dp4a((int32_t)(q4.x & 0x0F0F0F0Fu), xb.q[0], s0);
                s1 = __dp4a((int32_t)(q4.y & 0x0F0F0F0Fu), xb.q[1], s1);
                s0 = __dp4a((int32_t)(q4.z & 0x0F0F0F0Fu), xb.q[2], s0);
                s1 = __dp4a((int32_t)(q4.w & 0x0F0F0F0Fu), xb.q[3], s1);
                s0 = __dp4a((int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), xb.q[4], s0);
                s1 = __dp4a((int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), xb.q[5], s1);
                s0 = __dp4a((int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), xb.q[6], s0);
                s1 = __dp4a((int32_t)((q4.w >> 4) & 0x0F0F0F0Fu), xb.q[7], s1);
                acc = fmaf(__half2float(wd[bi]) * xb.d, (float)((s0 + s1) - 8 * xb.s), acc);
            }
        } else if (use_sm_f) {
            const uint4* wrow4 = reinterpret_cast<const uint4*>(w_bf16 + (size_t)vid * (size_t)k_dim);
            const float4* x4 = reinterpret_cast<const float4*>(sm_xf);
            int n8 = k_dim >> 3;
            for (int i = lane; i < n8; i += 32) {
                uint4 wv = __ldg(wrow4 + i);
                float4 xa = x4[i * 2];
                float4 xb = x4[i * 2 + 1];
                acc = fmaf(ds_bf16_to_f32((uint16_t)(wv.x & 0xFFFFu)), xa.x, acc);
                acc = fmaf(ds_bf16_to_f32((uint16_t)(wv.x >> 16)), xa.y, acc);
                acc = fmaf(ds_bf16_to_f32((uint16_t)(wv.y & 0xFFFFu)), xa.z, acc);
                acc = fmaf(ds_bf16_to_f32((uint16_t)(wv.y >> 16)), xa.w, acc);
                acc = fmaf(ds_bf16_to_f32((uint16_t)(wv.z & 0xFFFFu)), xb.x, acc);
                acc = fmaf(ds_bf16_to_f32((uint16_t)(wv.z >> 16)), xb.y, acc);
                acc = fmaf(ds_bf16_to_f32((uint16_t)(wv.w & 0xFFFFu)), xb.z, acc);
                acc = fmaf(ds_bf16_to_f32((uint16_t)(wv.w >> 16)), xb.w, acc);
            }
        } else {
            const uint16_t* wrow = w_bf16 + (size_t)vid * (size_t)k_dim;
            for (int d = lane; d < k_dim; d += 32) {
                acc = fmaf(ds_bf16_to_f32(wrow[d]), xb_f32[d], acc);
            }
        }
        float val = ds_warp_sum(acc);
        if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
        if (lane == 0) {
            if (val > bv0) {
                if (vid != bi0) { bv1 = bv0; bi1 = bi0; }
                bv0 = val; bi0 = vid;
            } else if (val > bv1 && vid != bi0) {
                bv1 = val; bi1 = vid;
            }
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

    if (threadIdx.x == 0) {
        float g0 = -1e30f, g1 = -1e30f;
        int gi0 = 0, gi1 = 0;
        for (int w = 0; w < 8; ++w) {
            float cv[2] = {sm_v0[w], sm_v1[w]};
            int ci[2] = {sm_i0[w], sm_i1[w]};
            for (int k = 0; k < 2; ++k) {
                if (cv[k] > g0) {
                    if (ci[k] != gi0) { g1 = g0; gi1 = gi0; }
                    g0 = cv[k]; gi0 = ci[k];
                } else if (cv[k] > g1 && ci[k] != gi0) {
                    g1 = cv[k]; gi1 = ci[k];
                }
            }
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
    const float* lr = logits + (size_t)b * (size_t)vocab;
    float bv0 = -1e30f, bv1 = -1e30f;
    int bi0 = 0, bi1 = 0;
    for (int v = tid; v < vocab; v += 256) {
        float val = lr[v];
        if (val > bv0) {
            bv1 = bv0; bi1 = bi0;
            bv0 = val; bi0 = v;
        } else if (val > bv1) {
            bv1 = val; bi1 = v;
        }
    }
    __shared__ float sm_v0[256];
    __shared__ float sm_v1[256];
    __shared__ int sm_i0[256];
    __shared__ int sm_i1[256];
    sm_v0[tid] = bv0; sm_v1[tid] = bv1;
    sm_i0[tid] = bi0; sm_i1[tid] = bi1;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float a0 = sm_v0[tid], a1 = sm_v1[tid];
            int ai0 = sm_i0[tid], ai1 = sm_i1[tid];
            float c0 = sm_v0[tid + stride], c1 = sm_v1[tid + stride];
            int ci0 = sm_i0[tid + stride], ci1 = sm_i1[tid + stride];
            if (c0 > a0) {
                if (ci0 != ai0) { a1 = a0; ai1 = ai0; }
                a0 = c0; ai0 = ci0;
            } else if (c0 > a1 && ci0 != ai0) {
                a1 = c0; ai1 = ci0;
            }
            if (c1 > a0) {
                if (ci1 != ai0) { a1 = a0; ai1 = ai0; }
                a0 = c1; ai0 = ci1;
            } else if (c1 > a1 && ci1 != ai0) {
                a1 = c1; ai1 = ci1;
            }
            sm_v0[tid] = a0; sm_v1[tid] = a1;
            sm_i0[tid] = ai0; sm_i1[tid] = ai1;
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_top_ids[b * 2 + 0] = sm_i0[0];
        out_top_ids[b * 2 + 1] = sm_i1[0];
        out_top_vals[b * 2 + 0] = sm_v0[0];
        out_top_vals[b * 2 + 1] = sm_v1[0];
    }
}

extern "C" {

int rad_dstreamer_attn_f16(
    void* s_v,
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
    cudaStream_t s = (cudaStream_t)s_v;
    if (dh <= 128) {
        rad_dstreamer_attn_f16_d128_k<<<dim3(n_head, blk_len), 256, 0, s>>>(
            q, k_blk, v_blk,
            reinterpret_cast<const __half*>(k_cache),
            reinterpret_cast<const __half*>(v_cache),
            out, kv_len, nullptr, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
        );
        return 0;
    }
    if (dh <= 256) {
        rad_dstreamer_attn_f16_d256_k<<<dim3(n_head, blk_len), 256, 0, s>>>(
            q, k_blk, v_blk,
            reinterpret_cast<const __half*>(k_cache),
            reinterpret_cast<const __half*>(v_cache),
            out, kv_len, nullptr, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
        );
        return 0;
    }
    int gy = (blk_len + 3) / 4;
    rad_dstreamer_attn_f16_k<<<dim3(n_head, gy), 128, 0, s>>>(
        q, k_blk, v_blk,
        reinterpret_cast<const __half*>(k_cache),
        reinterpret_cast<const __half*>(v_cache),
        out, kv_len, nullptr, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
    );
    return 0;
}

int rad_dstreamer_attn_f16_dpos(
    void* s_v,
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
    cudaStream_t s = (cudaStream_t)s_v;
    if (dh <= 128) {
        rad_dstreamer_attn_f16_d128_k<<<dim3(n_head, blk_len), 256, 0, s>>>(
            q, k_blk, v_blk,
            reinterpret_cast<const __half*>(k_cache),
            reinterpret_cast<const __half*>(v_cache),
            out, 0, d_kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
        );
        return 0;
    }
    if (dh <= 256) {
        rad_dstreamer_attn_f16_d256_k<<<dim3(n_head, blk_len), 256, 0, s>>>(
            q, k_blk, v_blk,
            reinterpret_cast<const __half*>(k_cache),
            reinterpret_cast<const __half*>(v_cache),
            out, 0, d_kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
        );
        return 0;
    }
    int gy = (blk_len + 3) / 4;
    rad_dstreamer_attn_f16_k<<<dim3(n_head, gy), 128, 0, s>>>(
        q, k_blk, v_blk,
        reinterpret_cast<const __half*>(k_cache),
        reinterpret_cast<const __half*>(v_cache),
        out, 0, d_kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
    );
    return 0;
}

int rad_dstreamer_attn_tq(
    void* s_v,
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
    cudaStream_t s = (cudaStream_t)s_v;
    dim3 grid(n_head, blk_len);
    if (tq_bits == 3) {
        if (dh == 64) rad_dstreamer_attn_tq_k<2, 3><<<grid, 128, 0, s>>>(q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else if (dh == 128) rad_dstreamer_attn_tq_k<4, 3><<<grid, 128, 0, s>>>(q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else if (dh == 256) rad_dstreamer_attn_tq_k<8, 3><<<grid, 128, 0, s>>>(q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else return -1;
    } else if (tq_bits == 4) {
        if (dh == 64) rad_dstreamer_attn_tq_k<2, 4><<<grid, 128, 0, s>>>(q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else if (dh == 128) rad_dstreamer_attn_tq_k<4, 4><<<grid, 128, 0, s>>>(q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else if (dh == 256) rad_dstreamer_attn_tq_k<8, 4><<<grid, 128, 0, s>>>(q, k_blk, v_blk, k_tq, v_tq, out, kv_len, blk_len, n_head, n_head_kv, dh, attn_window);
        else return -1;
    } else {
        return -1;
    }
    return 0;
}

int rad_dstreamer_gru_step(
    void* s_v,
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
    rad_dstreamer_gru_step_k<<<blocks, 256, 0, (cudaStream_t)s_v>>>(ih, hh, b_ih, b_hh, g_in, g_out, batch, gru_hidden);
    return 0;
}

int rad_dstreamer_swiglu_split(
    void* s_v,
    const float* gate_up,
    float* out,
    int batch,
    int mlp_rank
) {
    int total = batch * mlp_rank;
    if (total <= 0) return 0;
    int blocks = (total + 255) / 256;
    rad_dstreamer_swiglu_split_k<<<blocks, 256, 0, (cudaStream_t)s_v>>>(gate_up, out, batch, mlp_rank);
    return 0;
}

int rad_dstreamer_concat_f32(
    void* s_v,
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
    rad_dstreamer_concat_f32_k<<<blocks, 256, 0, (cudaStream_t)s_v>>>(a, b, out, batch, dim_a, dim_b);
    return 0;
}

int rad_dstreamer_swiglu_q8(
    void* s_v,
    const float* gate_up,
    float* out_f32,
    void* out_q8,
    int batch,
    int mlp_rank
) {
    if (batch <= 0 || mlp_rank <= 0 || (mlp_rank & 31) != 0) return -1;
    int nblk = mlp_rank >> 5;
    rad_dstreamer_swiglu_q8_k<<<dim3(nblk, batch), 32, 0, (cudaStream_t)s_v>>>(
        gate_up, out_f32, reinterpret_cast<ds_q8_1_blk*>(out_q8), batch, mlp_rank
    );
    return 0;
}

int rad_dstreamer_gru_step_split(
    void* s_v,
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
    rad_dstreamer_gru_step_split_k<<<blocks, 256, 0, (cudaStream_t)s_v>>>(
        ih_slot, ih_emb, hh, b_ih, b_hh, g_in, g_out, batch, gru_hidden, has_hh
    );
    return 0;
}

int rad_dstreamer_shortlist_extract(
    void* s_v,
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
    rad_dstreamer_shortlist_extract_k<<<n_rows, nt, 0, (cudaStream_t)s_v>>>(logits, out_ids, vocab, n_rows, n_cand);
    return 0;
}

int rad_dstreamer_shortlist_lm_head(
    void* s_v,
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
        rad_dstreamer_top2_logits_k<<<batch, 256, 0, (cudaStream_t)s_v>>>(
            x_f32, out_top_ids, out_top_vals, batch, k_dim
        );
        return 0;
    }
    if (n_cand <= 0) return 0;
    size_t smem = 0;
    if (!is_q4 && (k_dim & 7) == 0 && k_dim <= 4096) smem = (size_t)k_dim * sizeof(float);
    else if (is_q4 && (k_dim >> 5) <= 256) smem = (size_t)(k_dim >> 5) * sizeof(ds_q8_1_blk);
    rad_dstreamer_shortlist_lm_head_k<<<batch, 256, smem, (cudaStream_t)s_v>>>(
        w_q4, w_bf16, is_q4, x_f32, reinterpret_cast<const ds_q8_1_blk*>(x_q8),
        cand_ids, out_top_ids, out_top_vals, batch, n_cand, k_dim, softcap
    );
    return 0;
}

}
