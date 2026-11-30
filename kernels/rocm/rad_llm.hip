#include "rad_wmma_common.cuh"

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
    int wid = tid >> 5;
    int lane = tid & 31;
    v = w_warp_sum32(v);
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
    __shared__ float sm[8];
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
        sq = __shfl(w_warp_sum32(sq), 0, 32);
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
        sq = __shfl(w_warp_sum32(sq), 0, 32);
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
        dot = __shfl(w_warp_sum32(dot), 0, 32) * scale;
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

extern "C" __global__ void rad_llm_gqa_prefill_wmma_k(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    const int* __restrict__ d_mask, float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int dh, int swa_window, float softcap, int use_mask)
{
    int h = blockIdx.x;
    int q_blk = blockIdx.y * 64;
    if (h >= n_head || q_blk >= b_cnt) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int kh = h * n_head_kv / n_head;
    int stride_q = n_head * dh;
    int stride_kv = n_head_kv * dh;
    int q_idx = q_blk + wid * 16 + col;
    bool vq = (q_idx < b_cnt);
    int q_pos = pos0 + q_idx;
    int win_lo_q = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;

    int min_q_pos = pos0 + q_blk;
    int max_q_pos = pos0 + min(q_blk + 63, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window) ? ((min_q_pos + 1 - swa_window) & ~31) : 0;
    int k_end = max_q_pos + 1;

    float q_scale = rsqrtf((float)dh) * (softcap > 0.0f ? 1.0f : LOG2E);
    wmma_h8_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * dh);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4];
            float4 qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale);
            q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale);
            q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale);
            q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale);
            q_reg[db][7] = (_Float16)(qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ _Float16 sm_k[32][136];
    __shared__ _Float16 sm_vt[128][40];
    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);

    for (int k_base = k_start; k_base < k_end; k_base += 32) {
        int n_kv_big = min(32, k_end - k_base);
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int tk = idx >> 5;
            int d4 = (idx & 31) * 4;
            if (tk < n_kv_big) {
                size_t off = (size_t)(k_base + tk) * stride_kv + (size_t)kh * dh + d4;
                const uint2 kv = *reinterpret_cast<const uint2*>(kc_f + off);
                *reinterpret_cast<uint2*>(&sm_k[tk][d4]) = kv;
                const _Float16* vp = vc_f + off;
                sm_vt[d4 + 0][tk] = vp[0];
                sm_vt[d4 + 1][tk] = vp[1];
                sm_vt[d4 + 2][tk] = vp[2];
                sm_vt[d4 + 3][tk] = vp[3];
            } else {
                *reinterpret_cast<uint2*>(&sm_k[tk][d4]) = make_uint2(0, 0);
                sm_vt[d4 + 0][tk] = (_Float16)0.0f;
                sm_vt[d4 + 1][tk] = (_Float16)0.0f;
                sm_vt[d4 + 2][tk] = (_Float16)0.0f;
                sm_vt[d4 + 3][tk] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        for (int sub = 0; sub < 2; ++sub) {
            int sub_off = sub * 16;
            int n_kv = min(16, n_kv_big - sub_off);
            if (n_kv <= 0) break;
            wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                wmma_h8_v kv_v;
                int dbase = db * 16 + half * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) kv_v[j] = sm_k[sub_off + col][dbase + j];
                s_v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kv_v, q_reg[db], s_v);
            }

            float local_max = -1e30f;
            float sc_arr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + sub_off + tk;
                bool ok = vq && (tk < n_kv) && (ks <= q_pos) && (ks >= win_lo_q);
                if (ok && use_mask && ks >= pos0 && ks < pos0 + b_cnt && d_mask[ks - pos0] == 0) ok = false;
                if (ok) {
                    float sc = s_v[i];
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
            float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
            float m_new = fmaxf(m_q, tile_max);
            bool need_rescale = (m_q > -1e29f && m_new > m_q);
            float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;

            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = (sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
            m_q = m_new;
            if (alpha != 1.0f) {
#pragma unroll
                for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
            }
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                wmma_h8_v vt_v;
                int d_row = db * 16 + col;
#pragma unroll
                for (int j = 0; j < 8; ++j) vt_v[j] = sm_vt[d_row][sub_off + half * 8 + j];
                o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vt_v, p_reg, o_acc[db]);
            }
        }
        __syncthreads();
    }

    if (vq) {
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
        float* oh = out + (size_t)q_idx * stride_q + (size_t)h * dh;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                oh[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
            }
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
    float* __restrict__ out_f32, q8_1_blk_hip* __restrict__ out_q8,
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
        float amax = __shfl(w_fmax32_top(fabsf(act)), 0, 32);
        float d = amax / 127.0f;
        float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        int q = (int)lrintf(act * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        int sumi = __shfl(w_isum32_top(q), 0, 32);
        q8_1_blk_hip& dst = out_q8[(size_t)b * nblk + blk];
        dst.q[lane] = (int8_t)q;
        if (lane == 0) {
            dst.d = d;
            dst.s = sumi;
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
int rad_llm_scale_add(hipStream_t s, float* dst, const float* src, float scale, int n, int b) {
    rad_llm_scale_add_k<<<dim3((n + 255) / 256, b), dim3(256), 0, s>>>(dst, src, scale, n, b);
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
    if (dh == 128 && b >= 16) {
        rad_llm_gqa_prefill_wmma_k<<<dim3(n_head, (b + 63) / 64), dim3(128), 0, s>>>(
            q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
            d_attn_mask, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, use_mask);
        return 0;
    }
    rad_llm_gqa_prefill_k<<<dim3(n_head, b), dim3(128), 0, s>>>(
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
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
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
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) y[(size_t)bt * (size_t)n + (size_t)row] = acc;
}

int rad_llm_act_mul_q8(hipStream_t s, const float* gate, const float* up, float* out_f32, void* out_q8, int n, int b, int act_kind, int write_q8) {
    int nblk = n >> 5;
    rad_llm_act_mul_q8_k<<<dim3((nblk + 3) / 4, b), dim3(128), 0, s>>>(
        gate, up, out_f32, reinterpret_cast<q8_1_blk_hip*>(out_q8), n, b, act_kind, write_q8);
    return 0;
}
int rad_llm_gemm_q1_0(hipStream_t s, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    rad_llm_gemm_q1_0_k<<<dim3((n + 3) / 4, b), dim3(128), 0, s>>>(w, x, y, n, k, b);
    return 0;
}
int rad_llm_gemm_q2_0(hipStream_t s, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    rad_llm_gemm_q2_0_k<<<dim3((n + 3) / 4, b), dim3(128), 0, s>>>(w, x, y, n, k, b);
    return 0;
}

}
