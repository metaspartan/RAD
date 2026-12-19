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

__global__ void rad_dstreamer_attn_f16_k(
    const float* __restrict__ q,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int kv_len,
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
    int group = n_head / n_head_kv;
    int kh = h / group;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    float scale = rsqrtf((float)dh);
    int lo = (attn_window > 0 && kv_len > attn_window) ? (kv_len - attn_window) : 0;
    const float* qh = q + ((size_t)t * n_head + h) * dh;

    float qreg[8];
    int n_iters = (dh + 31) >> 5;
    for (int i = 0; i < n_iters; ++i) {
        int d = lane + i * 32;
        qreg[i] = (d < dh) ? (qh[d] * scale) : 0.0f;
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_w[8];
    for (int i = 0; i < 8; ++i) o_w[i] = 0.0f;

    if (k_cache && v_cache && kv_len > lo) {
        for (int pos = lo + wid; pos < kv_len; pos += 4) {
            size_t kv_off = ((size_t)pos * (size_t)n_head_kv + (size_t)kh) * (size_t)dh;
            const __half* kp = k_cache + kv_off;
            const __half* vp = v_cache + kv_off;
            float dot = 0.0f;
            for (int i = 0; i < n_iters; ++i) {
                int d = lane + i * 32;
                if (d < dh) dot = fmaf(qreg[i], __half2float(kp[d]), dot);
            }
            dot = ds_warp_sum(dot);
            float nm = fmaxf(m_w, dot);
            float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
            float b = __expf(dot - nm);
            l_w = l_w * a + b;
            m_w = nm;
            for (int i = 0; i < n_iters; ++i) {
                int d = lane + i * 32;
                if (d < dh) o_w[i] = fmaf(o_w[i], a, b * __half2float(vp[d]));
            }
        }
    }

    for (int j = wid; j < blk_len; j += 4) {
        const float* kp = k_blk + ((size_t)j * n_head_kv + kh) * dh;
        const float* vp = v_blk + ((size_t)j * n_head_kv + kh) * dh;
        float dot = 0.0f;
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            if (d < dh) dot = fmaf(qreg[i], kp[d], dot);
        }
        dot = ds_warp_sum(dot);
        float nm = fmaxf(m_w, dot);
        float a = (m_w > -1e29f) ? __expf(m_w - nm) : 0.0f;
        float b = __expf(dot - nm);
        l_w = l_w * a + b;
        m_w = nm;
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            if (d < dh) o_w[i] = fmaf(o_w[i], a, b * vp[d]);
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][256];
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
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? __expf(sm_m[0] - mg) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? __expf(sm_m[1] - mg) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? __expf(sm_m[2] - mg) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? __expf(sm_m[3] - mg) : 0.0f;
        float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float* oh = out + ((size_t)t * n_head + h) * dh;
        for (int i = 0; i < n_iters; ++i) {
            int d = lane + i * 32;
            if (d < dh) {
                oh[d] = (sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3) * inv;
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
    rad_dstreamer_attn_f16_k<<<dim3(n_head, blk_len), 128, 0, s>>>(
        q, k_blk, v_blk,
        reinterpret_cast<const __half*>(k_cache),
        reinterpret_cast<const __half*>(v_cache),
        out, kv_len, blk_len, n_head, n_head_kv, dh, max_ctx, attn_window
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

}
