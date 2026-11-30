#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <math.h>

using namespace nvcuda;

static constexpr float LOG2E_LLM = 1.4426950408889634f;

struct q8_1_blk_llm {
    float d;
    int s;
    int8_t q[32];
};

static __device__ __forceinline__ float llm_bf16_to_f32(uint16_t u) {
    uint32_t v = ((uint32_t)u) << 16;
    return __uint_as_float(v);
}

static __device__ __forceinline__ float llm_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float llm_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ int llm_warp_isum(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float llm_block_sum256(float v, float* sm) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    v = llm_warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = tot;
    }
    __syncthreads();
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
            dst[i] = llm_bf16_to_f32(row[i]) * scale;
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
    __shared__ float sm[8];
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) {
        float v = xr[i];
        sq += v * v;
    }
    float tot = llm_block_sum256(sq, sm);
    float inv = rsqrtf(tot / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += 256) {
        yr[i] = xr[i] * inv * (w[i] + offset);
    }
}

extern "C" __global__ void rad_llm_add_bias_k(float* __restrict__ y, const float* __restrict__ bias, int n, int b_cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i < n && b < b_cnt) y[(size_t)b * n + i] += bias[i];
}

extern "C" __global__ void rad_llm_res_add_batch_k(float* __restrict__ x, const float* __restrict__ delta, int n, int b_cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i < n && b < b_cnt) {
        size_t idx = (size_t)b * n + i;
        x[idx] += delta[idx];
    }
}

extern "C" __global__ void rad_llm_scale_add_k(float* __restrict__ dst, const float* __restrict__ src, float scale, int n, int b_cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i < n && b < b_cnt) {
        size_t idx = (size_t)b * n + i;
        dst[idx] = fmaf(src[idx], scale, dst[idx]);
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
    int lane = threadIdx.x;
    int pos = d_pos[t];
    int kv_pos = d_kv_pos[t];
    int half_r = rope_dim >> 1;
    __shared__ float sm_v[256];

    if (h < n_head) {
        float* qh = q + ((size_t)t * n_head + h) * dh;
        float sq = 0.0f;
        for (int d = lane; d < dh; d += 32) {
            float val = qh[d];
            sm_v[d] = val;
            sq += val * val;
        }
        sq = llm_warp_sum(sq);
        if (q_norm_w != nullptr) {
            float inv = rsqrtf(sq / (float)dh + eps);
            for (int d = lane; d < dh; d += 32) sm_v[d] = sm_v[d] * inv * (q_norm_w[d] + norm_offset);
            __syncwarp();
        }
        for (int i = lane; i < half_r; i += 32) {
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
        for (int d = rope_dim + lane; d < dh; d += 32) qh[d] = sm_v[d];
    } else {
        int kh_idx = h - n_head;
        if (kh_idx >= n_head_kv) return;
        float* kh = k + ((size_t)t * n_head_kv + kh_idx) * dh;
        const float* vh = v + ((size_t)t * n_head_kv + kh_idx) * dh;
        float sq = 0.0f;
        for (int d = lane; d < dh; d += 32) {
            float val = kh[d];
            sm_v[d] = val;
            sq += val * val;
        }
        sq = llm_warp_sum(sq);
        if (k_norm_w != nullptr) {
            float inv = rsqrtf(sq / (float)dh + eps);
            for (int d = lane; d < dh; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
            __syncwarp();
        }
        for (int i = lane; i < half_r; i += 32) {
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
        for (int d = rope_dim + lane; d < dh; d += 32) kh[d] = sm_v[d];
        __syncwarp();
        if (store_kv && kv_pos >= 0 && kv_pos < max_ctx) {
            size_t off = ((size_t)kv_pos * n_head_kv + kh_idx) * dh;
            for (int d = lane; d < dh; d += 32) {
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
    int wid = tid >> 5;
    int lane = tid & 31;
    int kh = h * n_head_kv / n_head;
    float scale = rsqrtf((float)dh);
    int start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;

    float qv[8];
    int elems = (dh + 31) >> 5;
    const float* qh = q + (size_t)h * dh;
    for (int e = 0; e < elems; ++e) {
        int d = lane + e * 32;
        qv[e] = (d < dh) ? qh[d] : 0.0f;
    }

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float o_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int s = start + wid; s < seq_len; s += 4) {
        size_t off = ((size_t)s * n_head_kv + kh) * dh;
        float dot = 0.0f;
        for (int e = 0; e < elems; ++e) {
            int d = lane + e * 32;
            if (d < dh) dot += qv[e] * __half2float(kc[off + d]);
        }
        dot = llm_warp_sum(dot) * scale;
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        float m_new = fmaxf(m_loc, dot);
        float eo = expf(m_loc - m_new);
        float ec = expf(dot - m_new);
        l_loc = l_loc * eo + ec;
        for (int e = 0; e < elems; ++e) {
            int d = lane + e * 32;
            float vv = (d < dh) ? __half2float(vc[off + d]) : 0.0f;
            o_loc[e] = o_loc[e] * eo + ec * vv;
        }
        m_loc = m_new;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][256];
    if (lane == 0) {
        sm_m[wid] = m_loc;
        sm_l[wid] = l_loc;
    }
    for (int e = 0; e < elems; ++e) {
        int d = lane + e * 32;
        if (d < dh) sm_o[wid][d] = o_loc[e];
    }
    __syncthreads();

    if (wid == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = expf(sm_m[0] - mg);
        float w1 = expf(sm_m[1] - mg);
        float w2 = expf(sm_m[2] - mg);
        float w3 = expf(sm_m[3] - mg);
        float lg = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv_l = lg > 0.0f ? (1.0f / lg) : 0.0f;
        float* oh = out + (size_t)h * dh;
        for (int e = 0; e < elems; ++e) {
            int d = lane + e * 32;
            if (d < dh) {
                float ov = sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3;
                oh[d] = ov * inv_l;
            }
        }
    }
}

extern "C" __global__ void rad_llm_gqa_prefill_tc_k(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    const int* __restrict__ d_mask, float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int dh, int swa_window, float softcap, int use_mask)
{
    int h = blockIdx.x;
    int q0 = blockIdx.y * 32;
    if (h >= n_head || q0 >= b_cnt) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kh = h * n_head_kv / n_head;
    int stride_q = n_head * dh;
    int stride_kv = n_head_kv * dh;
    float q_scale = rsqrtf((float)dh) * (softcap > 0.0f ? 1.0f : LOG2E_LLM);

    __shared__ half sm_q[32][128];
    __shared__ half sm_k[32][128];
    __shared__ half sm_v[32][128];
    __shared__ float sm_s[32][32];
    __shared__ half sm_p[32][32];
    __shared__ float sm_o[32][128];
    __shared__ float sm_m[32];
    __shared__ float sm_l[32];
    __shared__ float sm_eo[32];

    for (int idx4 = tid; idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d = (idx4 & 31) * 4;
        int gt = q0 + r;
        if (gt < b_cnt) {
            float4 fv = *reinterpret_cast<const float4*>(q + (size_t)gt * stride_q + (size_t)h * dh + d);
            sm_q[r][d + 0] = __float2half(fv.x * q_scale);
            sm_q[r][d + 1] = __float2half(fv.y * q_scale);
            sm_q[r][d + 2] = __float2half(fv.z * q_scale);
            sm_q[r][d + 3] = __float2half(fv.w * q_scale);
        } else {
            sm_q[r][d + 0] = __float2half(0.0f);
            sm_q[r][d + 1] = __float2half(0.0f);
            sm_q[r][d + 2] = __float2half(0.0f);
            sm_q[r][d + 3] = __float2half(0.0f);
        }
        sm_o[r][d + 0] = 0.0f;
        sm_o[r][d + 1] = 0.0f;
        sm_o[r][d + 2] = 0.0f;
        sm_o[r][d + 3] = 0.0f;
    }
    if (tid < 32) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
    }
    __syncthreads();

    int min_q_pos = pos0 + q0;
    int max_q_pos = pos0 + min(q0 + 31, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window) ? ((min_q_pos + 1 - swa_window) & ~31) : 0;
    int k_end = max_q_pos + 1;
    int wr = wid >> 1;
    int wc = wid & 1;

    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        int klim = min(32, k_end - k0);
        for (int idx4 = tid; idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d = (idx4 & 31) * 4;
            if (r < klim) {
                size_t off = (size_t)(k0 + r) * stride_kv + (size_t)kh * dh + d;
                const uint2 kv = *reinterpret_cast<const uint2*>(kc + off);
                const uint2 vv = *reinterpret_cast<const uint2*>(vc + off);
                *reinterpret_cast<uint2*>(&sm_k[r][d]) = kv;
                *reinterpret_cast<uint2*>(&sm_v[r][d]) = vv;
            } else {
                *reinterpret_cast<uint2*>(&sm_k[r][d]) = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&sm_v[r][d]) = make_uint2(0, 0);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> k_frag;
            wmma::load_matrix_sync(q_frag, &sm_q[wr * 16][db * 16], 128);
            wmma::load_matrix_sync(k_frag, &sm_k[wc * 16][db * 16], 128);
            wmma::mma_sync(s_frag, q_frag, k_frag, s_frag);
        }
        wmma::store_matrix_sync(&sm_s[wr * 16][wc * 16], s_frag, 32, wmma::mem_row_major);
        __syncthreads();

        int ks = k0 + lane;
        bool k_ok = (lane < klim);
        if (k_ok && use_mask && ks >= pos0 && ks < pos0 + b_cnt && d_mask[ks - pos0] == 0) k_ok = false;

        int rbase = wid * 8;
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            int gt = q0 + row;
            int qpos = pos0 + gt;
            int win_lo = (swa_window > 0 && qpos + 1 > swa_window) ? (qpos + 1 - swa_window) : 0;
            bool valid = (gt < b_cnt) && k_ok && (ks <= qpos) && (ks >= win_lo);
            float sc = -1e30f;
            if (valid) {
                sc = sm_s[row][lane];
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * LOG2E_LLM;
            }
            float mt = llm_warp_max(sc);
            float m_old = sm_m[row];
            float m_new = fmaxf(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2f(m_old - m_new) : 1.0f) : 0.0f;
            float pv = (valid && m_new > -1e29f) ? exp2f(sc - m_new) : 0.0f;
            float lsum = llm_warp_sum(pv);
            sm_p[row][lane] = __float2half(pv);
            if (lane == 0) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        __syncthreads();

        for (int idx4 = tid; idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d = (idx4 & 31) * 4;
            float eo = sm_eo[r];
            if (eo != 1.0f) {
                sm_o[r][d + 0] *= eo;
                sm_o[r][d + 1] *= eo;
                sm_o[r][d + 2] *= eo;
                sm_o[r][d + 3] *= eo;
            }
        }
        __syncthreads();

        int col_base = wc * 64;
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
            int c_off = col_base + cb * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
            wmma::load_matrix_sync(o_frag, &sm_o[wr * 16][c_off], 128, wmma::mem_row_major);
#pragma unroll
            for (int ks_i = 0; ks_i < 2; ++ks_i) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> p_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v_frag;
                wmma::load_matrix_sync(p_frag, &sm_p[wr * 16][ks_i * 16], 32);
                wmma::load_matrix_sync(v_frag, &sm_v[ks_i * 16][c_off], 128);
                wmma::mma_sync(o_frag, p_frag, v_frag, o_frag);
            }
            wmma::store_matrix_sync(&sm_o[wr * 16][c_off], o_frag, 128, wmma::mem_row_major);
        }
        __syncthreads();
    }

    for (int idx4 = tid; idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d = (idx4 & 31) * 4;
        int gt = q0 + r;
        if (gt < b_cnt) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            float4 ov = make_float4(
                sm_o[r][d + 0] * inv_l,
                sm_o[r][d + 1] * inv_l,
                sm_o[r][d + 2] * inv_l,
                sm_o[r][d + 3] * inv_l);
            *reinterpret_cast<float4*>(out + (size_t)gt * stride_q + (size_t)h * dh + d) = ov;
        }
    }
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
    float* __restrict__ out_f32, q8_1_blk_llm* __restrict__ out_q8,
    int n, int b_cnt, int act_kind, int write_q8)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 4 + wid;
    int b = blockIdx.y;
    int nblk = n >> 5;
    if (blk >= nblk || b >= b_cnt) return;
    int col = blk * 32 + lane;
    size_t idx = (size_t)b * n + col;
    float g = gate[idx];
    float u = up[idx];
    float act = (act_kind == 1)
        ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u)
        : ((g / (1.0f + expf(-g))) * u);
    out_f32[idx] = act;
    if (write_q8) {
        float amax = llm_warp_max(fabsf(act));
        float d = amax / 127.0f;
        float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        int q = (int)lrintf(act * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        int sumi = llm_warp_isum(q);
        q8_1_blk_llm& dst = out_q8[(size_t)b * nblk + blk];
        dst.q[lane] = (int8_t)q;
        if (lane == 0) {
            dst.d = d;
            dst.s = sumi;
        }
    }
}

extern "C" {

int rad_llm_embed_lookup(void* s_v, const uint8_t* embd, const int* d_toks, float* out, int n_embd, int b, int fmt, float scale) {
    rad_llm_embed_lookup_k<<<dim3(b), dim3(256), 0, (cudaStream_t)s_v>>>(embd, d_toks, out, n_embd, b, fmt, scale);
    return 0;
}
int rad_llm_rmsnorm(void* s_v, const float* x, const float* w, float* y, int n, int b, float eps, float weight_offset) {
    rad_llm_rmsnorm_k<<<dim3(b), dim3(256), 0, (cudaStream_t)s_v>>>(x, w, y, n, b, eps, weight_offset);
    return 0;
}
int rad_llm_add_bias(void* s_v, float* y, const float* bias, int n, int b) {
    rad_llm_add_bias_k<<<dim3((n + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(y, bias, n, b);
    return 0;
}
int rad_llm_res_add_batch(void* s_v, float* x, const float* delta, int n, int b) {
    rad_llm_res_add_batch_k<<<dim3((n + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(x, delta, n, b);
    return 0;
}
int rad_llm_scale_add(void* s_v, float* dst, const float* src, float scale, int n, int b) {
    rad_llm_scale_add_k<<<dim3((n + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(dst, src, scale, n, b);
    return 0;
}
int rad_llm_qk_norm_rope_kv(
    void* s_v, float* q, float* k, const float* v,
    const float* q_norm_w, const float* k_norm_w,
    uint16_t* kc, uint16_t* vc, const int* d_pos, const int* d_kv_pos,
    int b, int n_head, int n_head_kv, int dh, int rope_dim, int max_ctx,
    float rope_theta, float eps, int neox, float norm_offset, int store_kv)
{
    rad_llm_qk_norm_rope_kv_k<<<dim3(n_head + n_head_kv, b), dim3(32), 0, (cudaStream_t)s_v>>>(
        q, k, v, q_norm_w, k_norm_w,
        reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc),
        d_pos, d_kv_pos, b, n_head, n_head_kv, dh, rope_dim, max_ctx,
        rope_theta, eps, neox, norm_offset, store_kv);
    return 0;
}
int rad_llm_gqa_decode(void* s_v, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int seq_len, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    (void)max_ctx;
    rad_llm_gqa_decode_k<<<dim3(n_head), dim3(128), 0, (cudaStream_t)s_v>>>(
        q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
        out, seq_len, n_head, n_head_kv, dh, swa_window, softcap);
    return 0;
}
int rad_llm_gqa_prefill(void* s_v, const float* q, const uint16_t* kc, const uint16_t* vc, const int* d_attn_mask, float* out, int pos0, int b, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap, int use_mask) {
    (void)max_ctx;
    if (dh == 128 && b >= 16) {
        rad_llm_gqa_prefill_tc_k<<<dim3(n_head, (b + 31) / 32), dim3(128), 0, (cudaStream_t)s_v>>>(
            q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
            d_attn_mask, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, use_mask);
        return 0;
    }
    rad_llm_gqa_prefill_k<<<dim3(n_head, b), dim3(128), 0, (cudaStream_t)s_v>>>(
        q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
        d_attn_mask, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, use_mask);
    return 0;
}
extern "C" __global__ void rad_llm_gemm_q1_0_k(
    const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    int n, int k, int b)
{
    int sg = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + sg;
    int bt = blockIdx.y;
    if (row >= n || bt >= b) return;
    int nblk = k >> 7;
    const uint8_t* wrow = w + (size_t)row * (size_t)nblk * 18u;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)bt * (size_t)k);
    float acc = 0.0f;
    for (int bi = lane; bi < nblk; bi += 32) {
        const uint8_t* bp = wrow + (size_t)bi * 18u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        const float4* xb = x4 + (size_t)bi * 32u;
        float bsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint32_t b8 = (uint32_t)bp[2 + j];
            float4 v0 = xb[j * 2 + 0];
            float4 v1 = xb[j * 2 + 1];
            bsum += (((b8 >> 0) & 1u) ? v0.x : -v0.x)
                  + (((b8 >> 1) & 1u) ? v0.y : -v0.y)
                  + (((b8 >> 2) & 1u) ? v0.z : -v0.z)
                  + (((b8 >> 3) & 1u) ? v0.w : -v0.w)
                  + (((b8 >> 4) & 1u) ? v1.x : -v1.x)
                  + (((b8 >> 5) & 1u) ? v1.y : -v1.y)
                  + (((b8 >> 6) & 1u) ? v1.z : -v1.z)
                  + (((b8 >> 7) & 1u) ? v1.w : -v1.w);
        }
        acc = fmaf(bsum, d, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[(size_t)bt * (size_t)n + (size_t)row] = acc;
}

extern "C" __global__ void rad_llm_gemm_q2_0_k(
    const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    int n, int k, int b)
{
    int sg = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + sg;
    int bt = blockIdx.y;
    if (row >= n || bt >= b) return;
    int nblk = k >> 6;
    const uint8_t* wrow = w + (size_t)row * (size_t)nblk * 18u;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)bt * (size_t)k);
    float acc = 0.0f;
    for (int bi = lane; bi < nblk; bi += 32) {
        const uint8_t* bp = wrow + (size_t)bi * 18u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        const float4* xb = x4 + (size_t)bi * 16u;
        float bsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint32_t b8 = (uint32_t)bp[2 + j];
            float4 v = xb[j];
            bsum += v.x * (float)((int)((b8 >> 0) & 3u) - 1)
                  + v.y * (float)((int)((b8 >> 2) & 3u) - 1)
                  + v.z * (float)((int)((b8 >> 4) & 3u) - 1)
                  + v.w * (float)((int)((b8 >> 6) & 3u) - 1);
        }
        acc = fmaf(bsum, d, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[(size_t)bt * (size_t)n + (size_t)row] = acc;
}

int rad_llm_act_mul_q8(void* s_v, const float* gate, const float* up, float* out_f32, void* out_q8, int n, int b, int act_kind, int write_q8) {
    int nblk = n >> 5;
    rad_llm_act_mul_q8_k<<<dim3((nblk + 3) / 4, b), dim3(128), 0, (cudaStream_t)s_v>>>(
        gate, up, out_f32, reinterpret_cast<q8_1_blk_llm*>(out_q8), n, b, act_kind, write_q8);
    return 0;
}
int rad_llm_gemm_q1_0(void* s_v, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    rad_llm_gemm_q1_0_k<<<dim3((n + 3) / 4, b), dim3(128), 0, (cudaStream_t)s_v>>>(w, x, y, n, k, b);
    return 0;
}
int rad_llm_gemm_q2_0(void* s_v, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    rad_llm_gemm_q2_0_k<<<dim3((n + 3) / 4, b), dim3(128), 0, (cudaStream_t)s_v>>>(w, x, y, n, k, b);
    return 0;
}

}
