#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

struct q8_1_blk_hip {
    float d;
    int s;
    int8_t q[32];
};

static __device__ __forceinline__ float hip_bf16_to_f32(uint16_t u) {
    uint32_t v = ((uint32_t)u) << 16;
    return __uint_as_float(v);
}

static __device__ __forceinline__ float hip_block_sum256(float v, float* sm) {
    int tid = threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    return sm[0];
}

extern "C" __global__ void rad_llm_embed_lookup_k(
    const uint8_t* __restrict__ embd, const int* __restrict__ d_toks,
    float* __restrict__ out, int n_embd, int b_cnt, int fmt, float scale)
{
    int b = blockIdx.x;
    if (b >= b_cnt) return;
    int tok = d_toks[b];
    float* dst = out + (size_t)b * n_embd;
    if (fmt == 8) {
        int nblk = n_embd >> 5;
        const uint8_t* row = embd + (size_t)tok * nblk * 34;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            int bi = i >> 5;
            int j = i & 31;
            const uint8_t* blk = row + (size_t)bi * 34;
            uint16_t dh_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            __half dh = *reinterpret_cast<const __half*>(&dh_bits);
            dst[i] = __half2float(dh) * (float)((int8_t)blk[2 + j]) * scale;
        }
    } else if (fmt == 30) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(embd) + (size_t)tok * n_embd;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            dst[i] = hip_bf16_to_f32(row[i]) * scale;
        }
    } else {
        const float* row = reinterpret_cast<const float*>(embd) + (size_t)tok * n_embd;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            dst[i] = row[i] * scale;
        }
    }
}

extern "C" __global__ void rad_llm_rmsnorm_k(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, int n, int b_cnt, float eps, float offset)
{
    int row = blockIdx.x;
    if (row >= b_cnt) return;
    const float* xr = x + (size_t)row * n;
    float* yr = y + (size_t)row * n;
    __shared__ float sm[256];
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) {
        float v = xr[i];
        sq += v * v;
    }
    float tot = hip_block_sum256(sq, sm);
    float inv = rsqrtf(tot / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += 256) {
        yr[i] = xr[i] * inv * (w[i] + offset);
    }
}

extern "C" __global__ void rad_llm_add_bias_k(float* __restrict__ y, const float* __restrict__ bias, int n, int b_cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i < n && b < b_cnt) {
        y[(size_t)b * n + i] += bias[i];
    }
}

extern "C" __global__ void rad_llm_res_add_batch_k(float* __restrict__ x, const float* __restrict__ delta, int n, int b_cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i < n && b < b_cnt) {
        size_t idx = (size_t)b * n + i;
        x[idx] += delta[idx];
    }
}

extern "C" __global__ void rad_llm_qk_norm_rope_kv_k(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    __half* __restrict__ kc, __half* __restrict__ vc,
    const int* __restrict__ d_pos, const int* __restrict__ d_kv_pos,
    int b_cnt, int n_head, int n_head_kv, int dh, int rope_dim, int max_ctx,
    float rope_theta, float eps, int neox, float norm_offset, int store_kv)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (t >= b_cnt) return;
    int tid = threadIdx.x;
    int pos = d_pos[t];
    int kv_pos = d_kv_pos[t];
    int half_r = rope_dim >> 1;
    __shared__ float sm_v[256];
    __shared__ float sm_sq[32];

    if (h < n_head) {
        float* qh = q + ((size_t)t * n_head + h) * dh;
        float sq = 0.0f;
        for (int d = tid; d < dh; d += 32) {
            float val = qh[d];
            sm_v[d] = val;
            sq += val * val;
        }
        sm_sq[tid] = sq;
        __syncthreads();
        for (int st = 16; st > 0; st >>= 1) {
            if (tid < st) sm_sq[tid] += sm_sq[tid + st];
            __syncthreads();
        }
        if (q_norm_w != nullptr) {
            float inv = rsqrtf(sm_sq[0] / (float)dh + eps);
            for (int d = tid; d < dh; d += 32) sm_v[d] = sm_v[d] * inv * (q_norm_w[d] + norm_offset);
            __syncthreads();
        }
        for (int i = tid; i < half_r; i += 32) {
            float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
            float c = cosf(ang);
            float s = sinf(ang);
            int i0 = neox ? i : (2 * i);
            int i1 = neox ? (i + half_r) : (2 * i + 1);
            float x0 = sm_v[i0];
            float x1 = sm_v[i1];
            qh[i0] = x0 * c - x1 * s;
            qh[i1] = x0 * s + x1 * c;
        }
        for (int d = rope_dim + tid; d < dh; d += 32) qh[d] = sm_v[d];
    } else {
        int kh_idx = h - n_head;
        if (kh_idx >= n_head_kv) return;
        float* kh = k + ((size_t)t * n_head_kv + kh_idx) * dh;
        const float* vh = v + ((size_t)t * n_head_kv + kh_idx) * dh;
        float sq = 0.0f;
        for (int d = tid; d < dh; d += 32) {
            float val = kh[d];
            sm_v[d] = val;
            sq += val * val;
        }
        sm_sq[tid] = sq;
        __syncthreads();
        for (int st = 16; st > 0; st >>= 1) {
            if (tid < st) sm_sq[tid] += sm_sq[tid + st];
            __syncthreads();
        }
        if (k_norm_w != nullptr) {
            float inv = rsqrtf(sm_sq[0] / (float)dh + eps);
            for (int d = tid; d < dh; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
            __syncthreads();
        }
        for (int i = tid; i < half_r; i += 32) {
            float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
            float c = cosf(ang);
            float s = sinf(ang);
            int i0 = neox ? i : (2 * i);
            int i1 = neox ? (i + half_r) : (2 * i + 1);
            float x0 = sm_v[i0];
            float x1 = sm_v[i1];
            float r0 = x0 * c - x1 * s;
            float r1 = x0 * s + x1 * c;
            kh[i0] = r0;
            kh[i1] = r1;
            sm_v[i0] = r0;
            sm_v[i1] = r1;
        }
        for (int d = rope_dim + tid; d < dh; d += 32) kh[d] = sm_v[d];
        __syncthreads();
        if (store_kv && kv_pos >= 0 && kv_pos < max_ctx) {
            size_t off = ((size_t)kv_pos * n_head_kv + kh_idx) * dh;
            for (int d = tid; d < dh; d += 32) {
                kc[off + d] = __float2half(sm_v[d]);
                vc[off + d] = __float2half(vh[d]);
            }
        }
    }
}

extern "C" __global__ void rad_llm_gqa_decode_k(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    float* __restrict__ out, int seq_len, int n_head, int n_head_kv, int dh, int swa_window, float softcap)
{
    int h = blockIdx.x;
    if (h >= n_head) return;
    int tid = threadIdx.x;
    int kh = h * n_head_kv / n_head;
    float scale = rsqrtf((float)dh);
    int start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    __shared__ float sm_q[256];
    __shared__ float sm_o[256];
    __shared__ float sm_red[128];
    for (int d = tid; d < dh; d += 128) {
        sm_q[d] = q[(size_t)h * dh + d];
        sm_o[d] = 0.0f;
    }
    __syncthreads();
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s = start; s < seq_len; ++s) {
        size_t off = ((size_t)s * n_head_kv + kh) * dh;
        float dot = 0.0f;
        for (int d = tid; d < dh; d += 128) dot += sm_q[d] * __half2float(kc[off + d]);
        sm_red[tid] = dot;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) sm_red[tid] += sm_red[tid + st];
            __syncthreads();
        }
        float sc = sm_red[0] * scale;
        if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
        float m_new = fmaxf(m_loc, sc);
        float eo = expf(m_loc - m_new);
        float ec = expf(sc - m_new);
        l_loc = l_loc * eo + ec;
        for (int d = tid; d < dh; d += 128) sm_o[d] = sm_o[d] * eo + ec * __half2float(vc[off + d]);
        m_loc = m_new;
        __syncthreads();
    }
    float inv_l = l_loc > 0.0f ? (1.0f / l_loc) : 0.0f;
    for (int d = tid; d < dh; d += 128) out[(size_t)h * dh + d] = sm_o[d] * inv_l;
}

extern "C" __global__ void rad_llm_gqa_prefill_k(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    const int* __restrict__ d_mask, float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int dh, int swa_window, float softcap, int use_mask)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_head || t >= b_cnt) return;
    int tid = threadIdx.x;
    int kh = h * n_head_kv / n_head;
    float scale = rsqrtf((float)dh);
    int end = pos0 + t + 1;
    int start = (swa_window > 0 && end > swa_window) ? (end - swa_window) : 0;
    __shared__ float sm_q[256];
    __shared__ float sm_o[256];
    __shared__ float sm_red[128];
    const float* qh = q + ((size_t)t * n_head + h) * dh;
    for (int d = tid; d < dh; d += 128) {
        sm_q[d] = qh[d];
        sm_o[d] = 0.0f;
    }
    __syncthreads();
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s = start; s < end; ++s) {
        if (use_mask && s >= pos0 && s < pos0 + b_cnt && d_mask[s - pos0] == 0) continue;
        size_t off = ((size_t)s * n_head_kv + kh) * dh;
        float dot = 0.0f;
        for (int d = tid; d < dh; d += 128) dot += sm_q[d] * __half2float(kc[off + d]);
        sm_red[tid] = dot;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) sm_red[tid] += sm_red[tid + st];
            __syncthreads();
        }
        float sc = sm_red[0] * scale;
        if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
        float m_new = fmaxf(m_loc, sc);
        float eo = expf(m_loc - m_new);
        float ec = expf(sc - m_new);
        l_loc = l_loc * eo + ec;
        for (int d = tid; d < dh; d += 128) sm_o[d] = sm_o[d] * eo + ec * __half2float(vc[off + d]);
        m_loc = m_new;
        __syncthreads();
    }
    float inv_l = l_loc > 0.0f ? (1.0f / l_loc) : 0.0f;
    float* oh = out + ((size_t)t * n_head + h) * dh;
    for (int d = tid; d < dh; d += 128) oh[d] = sm_o[d] * inv_l;
}

extern "C" __global__ void rad_llm_act_mul_q8_k(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out_f32, q8_1_blk_hip* __restrict__ out_q8,
    int n, int b_cnt, int act_kind, int write_q8)
{
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int nblk = n >> 5;
    if (blk >= nblk || b >= b_cnt) return;
    int lane = threadIdx.x;
    int col = blk * 32 + lane;
    size_t idx = (size_t)b * n + col;
    float g = gate[idx];
    float u = up[idx];
    float act = (act_kind == 1)
        ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u)
        : ((g / (1.0f + expf(-g))) * u);
    out_f32[idx] = act;
    if (write_q8) {
        __shared__ float sm_a[32];
        __shared__ int sm_s[32];
        sm_a[lane] = fabsf(act);
        __syncthreads();
        for (int st = 16; st > 0; st >>= 1) {
            if (lane < st) sm_a[lane] = fmaxf(sm_a[lane], sm_a[lane + st]);
            __syncthreads();
        }
        float d = sm_a[0] / 127.0f;
        float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        int q = (int)lrintf(act * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        sm_s[lane] = q;
        __syncthreads();
        for (int st = 16; st > 0; st >>= 1) {
            if (lane < st) sm_s[lane] += sm_s[lane + st];
            __syncthreads();
        }
        q8_1_blk_hip& dst = out_q8[(size_t)b * nblk + blk];
        dst.q[lane] = (int8_t)q;
        if (lane == 0) {
            dst.d = d;
            dst.s = sm_s[0];
        }
    }
}

extern "C" {

int rad_llm_embed_lookup(hipStream_t s, const uint8_t* embd, const int* d_toks, float* out, int n_embd, int b, int fmt, float scale) {
    rad_llm_embed_lookup_k<<<dim3(b), dim3(256), 0, s>>>(embd, d_toks, out, n_embd, b, fmt, scale);
    return 0;
}
int rad_llm_rmsnorm(hipStream_t s, const float* x, const float* w, float* y, int n, int b, float eps, float weight_offset) {
    rad_llm_rmsnorm_k<<<dim3(b), dim3(256), 0, s>>>(x, w, y, n, b, eps, weight_offset);
    return 0;
}
int rad_llm_add_bias(hipStream_t s, float* y, const float* bias, int n, int b) {
    rad_llm_add_bias_k<<<dim3((n + 255) / 256, b), dim3(256), 0, s>>>(y, bias, n, b);
    return 0;
}
int rad_llm_res_add_batch(hipStream_t s, float* x, const float* delta, int n, int b) {
    rad_llm_res_add_batch_k<<<dim3((n + 255) / 256, b), dim3(256), 0, s>>>(x, delta, n, b);
    return 0;
}
int rad_llm_qk_norm_rope_kv(
    hipStream_t s, float* q, float* k, const float* v,
    const float* q_norm_w, const float* k_norm_w,
    uint16_t* kc, uint16_t* vc, const int* d_pos, const int* d_kv_pos,
    int b, int n_head, int n_head_kv, int dh, int rope_dim, int max_ctx,
    float rope_theta, float eps, int neox, float norm_offset, int store_kv)
{
    rad_llm_qk_norm_rope_kv_k<<<dim3(n_head + n_head_kv, b), dim3(32), 0, s>>>(
        q, k, v, q_norm_w, k_norm_w,
        reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc),
        d_pos, d_kv_pos, b, n_head, n_head_kv, dh, rope_dim, max_ctx,
        rope_theta, eps, neox, norm_offset, store_kv);
    return 0;
}
int rad_llm_gqa_decode(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int seq_len, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    (void)max_ctx;
    rad_llm_gqa_decode_k<<<dim3(n_head), dim3(128), 0, s>>>(
        q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
        out, seq_len, n_head, n_head_kv, dh, swa_window, softcap);
    return 0;
}
int rad_llm_gqa_prefill(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, const int* d_attn_mask, float* out, int pos0, int b, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap, int use_mask) {
    (void)max_ctx;
    rad_llm_gqa_prefill_k<<<dim3(n_head, b), dim3(128), 0, s>>>(
        q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
        d_attn_mask, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, use_mask);
    return 0;
}
int rad_llm_act_mul_q8(hipStream_t s, const float* gate, const float* up, float* out_f32, void* out_q8, int n, int b, int act_kind, int write_q8) {
    rad_llm_act_mul_q8_k<<<dim3(n >> 5, b), dim3(32), 0, s>>>(
        gate, up, out_f32, reinterpret_cast<q8_1_blk_hip*>(out_q8), n, b, act_kind, write_q8);
    return 0;
}

}
