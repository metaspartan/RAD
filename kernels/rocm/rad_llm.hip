#include "rad_wmma_common.cuh"
#include <mutex>
#include <unordered_map>

static std::mutex g_kv_ring_mu;
static std::unordered_map<uintptr_t, int> g_kv_ring_map;
static int g_kv_ring_count = 0;

static void rad_rocm_kv_ring_register(const void* ptr, int cap) {
    if (!ptr || cap <= 1 || (cap & (cap - 1)) != 0) return;
    std::lock_guard<std::mutex> lk(g_kv_ring_mu);
    g_kv_ring_map[(uintptr_t)ptr] = cap - 1;
    g_kv_ring_count = (int)g_kv_ring_map.size();
}

static void rad_rocm_kv_ring_unregister(const void* ptr) {
    if (!ptr) return;
    std::lock_guard<std::mutex> lk(g_kv_ring_mu);
    g_kv_ring_map.erase((uintptr_t)ptr);
    g_kv_ring_count = (int)g_kv_ring_map.size();
}

static void rad_rocm_kv_ring_unregister_range(const void* base, size_t nbytes) {
    if (!base || nbytes == 0) return;
    uintptr_t lo = (uintptr_t)base;
    uintptr_t hi = lo + nbytes;
    std::lock_guard<std::mutex> lk(g_kv_ring_mu);
    for (auto it = g_kv_ring_map.begin(); it != g_kv_ring_map.end(); ) {
        if (it->first >= lo && it->first < hi) it = g_kv_ring_map.erase(it);
        else ++it;
    }
    g_kv_ring_count = (int)g_kv_ring_map.size();
}

extern "C" int rad_rocm_kv_ring_mask(const void* ptr) {
    if (!ptr || g_kv_ring_count == 0) return 0;
    std::lock_guard<std::mutex> lk(g_kv_ring_mu);
    auto it = g_kv_ring_map.find((uintptr_t)ptr);
    return (it != g_kv_ring_map.end()) ? it->second : 0;
}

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
    float res = sm[0];
    __syncthreads();
    return res;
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
    } else if (fmt == 41) {
        int nblk = n_embd >> 7;
        const uint8_t* row = embd + (size_t)tok * (size_t)nblk * 18u;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            int bi = i >> 7;
            int j = i & 127;
            const uint8_t* blk = row + (size_t)bi * 18u;
            uint16_t dh_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
            float sgn = ((blk[2 + (j >> 3)] >> (j & 7)) & 1u) ? 1.0f : -1.0f;
            dst[i] = d * sgn * scale;
        }
    } else if (fmt == 42) {
        int nblk = n_embd >> 6;
        const uint8_t* row = embd + (size_t)tok * (size_t)nblk * 18u;
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            int bi = i >> 6;
            int j = i & 63;
            const uint8_t* blk = row + (size_t)bi * 18u;
            uint16_t dh_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
            int q = (int)((blk[2 + (j >> 2)] >> ((j & 3) * 2)) & 3u) - 1;
            dst[i] = d * (float)q * scale;
        }
    } else if (fmt == 2) {
        int nblk = n_embd >> 5;
        size_t qb = (size_t)nblk * 16u;
        size_t rb = qb + (((size_t)nblk * 2u + 15u) & ~(size_t)15u);
        const uint8_t* row = embd + (size_t)tok * rb;
        const __half* dp = reinterpret_cast<const __half*>(row + qb);
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            int bi = i >> 5;
            int j = i & 31;
            uint8_t by = row[bi * 16 + (j & 15)];
            dst[i] = __half2float(dp[bi]) * (float)((int)(j < 16 ? (by & 0x0fu) : (by >> 4)) - 8) * scale;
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
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * n;
    float* yr = y + (size_t)row * n;
    __shared__ float sm[8];
    if ((n & 3) == 0 && (n >> 2) <= 1024) {
        int d4 = n >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(yr);
        float4 cache[4];
        int n_it = (d4 + 255) >> 8;
        float sq = 0.0f;
        for (int it = 0; it < n_it; ++it) {
            int i = it * 256 + tid;
            if (i < d4) {
                float4 v = x4[i];
                cache[it] = v;
                sq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
            }
        }
        float inv = rsqrtf(hip_block_sum256(sq, sm) / (float)n + eps);
        for (int it = 0; it < n_it; ++it) {
            int i = it * 256 + tid;
            if (i < d4) {
                float4 v = cache[it];
                float4 wv = w4[i];
                y4[i] = make_float4(
                    v.x * inv * (wv.x + offset),
                    v.y * inv * (wv.y + offset),
                    v.z * inv * (wv.z + offset),
                    v.w * inv * (wv.w + offset));
            }
        }
        return;
    }
    float sq = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float v = xr[i];
        sq += v * v;
    }
    float tot = hip_block_sum256(sq, sm);
    float inv = rsqrtf(tot / (float)n + eps);
    for (int i = tid; i < n; i += 256) {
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
    float rope_theta, float eps, int neox, float norm_offset, int store_kv, int ring_mask)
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
        if (neox == 2) {
            int half_dh = dh >> 1;
            for (int d = lane; d < dh; d += 32) qh[d] = sm_v[d];
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)dh);
                float c = cosf(ang);
                float s = sinf(ang);
                int i0 = i;
                int i1 = i + half_dh;
                float x0 = sm_v[i0];
                float x1 = sm_v[i1];
                qh[i0] = x0 * c - x1 * s;
                qh[i1] = x0 * s + x1 * c;
            }
        } else {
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
        }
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
        if (neox == 2) {
            int half_dh = dh >> 1;
            for (int d = lane; d < dh; d += 32) kh[d] = sm_v[d];
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)dh);
                float c = cosf(ang);
                float s = sinf(ang);
                int i0 = i;
                int i1 = i + half_dh;
                float x0 = sm_v[i0];
                float x1 = sm_v[i1];
                float r0 = x0 * c - x1 * s;
                float r1 = x0 * s + x1 * c;
                kh[i0] = r0;
                kh[i1] = r1;
                sm_v[i0] = r0;
                sm_v[i1] = r1;
            }
        } else {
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
        }
        __syncwarp();
        if (store_kv && kv_pos >= 0 && (ring_mask != 0 || kv_pos < max_ctx)) {
            int slot = ring_mask ? (kv_pos & ring_mask) : kv_pos;
            size_t off = ((size_t)slot * n_head_kv + kh_idx) * dh;
            for (int d = lane; d < dh; d += 32) {
                kc[off + d] = __float2half(sm_v[d]);
                vc[off + d] = __float2half(vh[d]);
            }
        }
    }
}

static __device__ __forceinline__ float hip_warp_sum8(float v) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down(v, off, 8);
    return v;
}

static __device__ __forceinline__ float hip_dot_q4_soa_q8_1(uint4 q4, float dw, const q8_1_blk_hip& xb) {
    const int32_t* xq = reinterpret_cast<const int32_t*>(xb.q);
    int32_t s0 = 0, s1 = 0;
    s0 = rad_sudot4(false, (int32_t)(q4.x & 0x0F0F0F0Fu), true, xq[0], s0, false);
    s1 = rad_sudot4(false, (int32_t)(q4.y & 0x0F0F0F0Fu), true, xq[1], s1, false);
    s0 = rad_sudot4(false, (int32_t)(q4.z & 0x0F0F0F0Fu), true, xq[2], s0, false);
    s1 = rad_sudot4(false, (int32_t)(q4.w & 0x0F0F0F0Fu), true, xq[3], s1, false);
    s0 = rad_sudot4(false, (int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), true, xq[4], s0, false);
    s1 = rad_sudot4(false, (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), true, xq[5], s1, false);
    s0 = rad_sudot4(false, (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), true, xq[6], s0, false);
    s1 = rad_sudot4(false, (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu), true, xq[7], s1, false);
    return dw * xb.d * (float)((s0 + s1) - 8 * xb.s);
}

static __device__ __forceinline__ void hip_store_q8_1_warp(q8_1_blk_hip* dst, float v, int lane) {
    float amax = __shfl(w_fmax32_top(fabsf(v)), 0, 32);
    float d = amax / 127.0f;
    float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv_q);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    int32_t qsum = w_isum32_top(qi);
    int q1 = __shfl_down(qi, 1, 32);
    int q2 = __shfl_down(qi, 2, 32);
    int q3 = __shfl_down(qi, 3, 32);
    if (lane == 0) {
        dst->d = d;
        dst->s = qsum;
    }
    if ((lane & 3) == 0) {
        reinterpret_cast<int32_t*>(dst->q)[lane >> 2] = w_p4i8_top((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    }
}

static __device__ __forceinline__ void hip_store_q8_1_quad(q8_1_blk_hip* dst, float4 v, int lane) {
    int sub = lane & 7;
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    float d = amax * (1.0f / 127.0f);
    float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv_q)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv_q)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv_q)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv_q)));
    int32_t qsum = (q0 + q1) + (q2 + q3);
    qsum += __shfl_xor(qsum, 1, 32);
    qsum += __shfl_xor(qsum, 2, 32);
    qsum += __shfl_xor(qsum, 4, 32);
    if (sub == 0) {
        dst->d = d;
        dst->s = qsum;
    }
    reinterpret_cast<int32_t*>(dst->q)[sub] = w_p4i8_top((int8_t)q0, (int8_t)q1, (int8_t)q2, (int8_t)q3);
}

extern "C" __global__ void rad_llm_gqa_decode_split_p1_k(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    float* __restrict__ part, int seq_len, int n_head, int n_head_kv, int swa_window, int n_splits, float softcap, int ring_mask)
{
    int h = blockIdx.x;
    int sp = blockIdx.y;
    if (h >= n_head || sp >= n_splits) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kh = h * n_head_kv / n_head;
    float scale = rsqrtf(128.0f);
    float q_sc = (softcap > 0.0f) ? scale : (scale * LOG2E);
    int start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    int total = seq_len - start;
    int chunk = (total + n_splits - 1) / n_splits;
    int s_beg = start + sp * chunk;
    int s_end = min(seq_len, s_beg + chunk);

    float4 qv = reinterpret_cast<const float4*>(q + (size_t)h * 128u)[lane];
    qv.x *= q_sc; qv.y *= q_sc; qv.z *= q_sc; qv.w *= q_sc;
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    float4 o_loc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint2* kc4 = reinterpret_cast<const uint2*>(kc);
    const uint2* vc4 = reinterpret_cast<const uint2*>(vc);
    for (int s = s_beg + wid; s < s_end; s += 4) {
        int slot = ring_mask ? (s & ring_mask) : s;
        size_t off4 = ((size_t)slot * (size_t)n_head_kv + (size_t)kh) * 32u + (size_t)lane;
        uint2 ku = kc4[off4];
        __half2 k0 = *reinterpret_cast<const __half2*>(&ku.x);
        __half2 k1 = *reinterpret_cast<const __half2*>(&ku.y);
        float2 kf0 = __half22float2(k0);
        float2 kf1 = __half22float2(k1);
        float dot_v = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;
        dot_v = __shfl(w_warp_sum32(dot_v), 0, 32);
        if (softcap > 0.0f) dot_v = softcap * tanhf(dot_v / softcap) * LOG2E;
        uint2 vu = vc4[off4];
        __half2 v0 = *reinterpret_cast<const __half2*>(&vu.x);
        __half2 v1 = *reinterpret_cast<const __half2*>(&vu.y);
        float2 vf0 = __half22float2(v0);
        float2 vf1 = __half22float2(v1);
        if (dot_v > m_loc) {
            float eo = exp2f(m_loc - dot_v);
            l_loc = fmaf(l_loc, eo, 1.0f);
            m_loc = dot_v;
            o_loc.x = fmaf(o_loc.x, eo, vf0.x);
            o_loc.y = fmaf(o_loc.y, eo, vf0.y);
            o_loc.z = fmaf(o_loc.z, eo, vf1.x);
            o_loc.w = fmaf(o_loc.w, eo, vf1.y);
        } else {
            float ec = exp2f(dot_v - m_loc);
            l_loc += ec;
            o_loc.x = fmaf(ec, vf0.x, o_loc.x);
            o_loc.y = fmaf(ec, vf0.y, o_loc.y);
            o_loc.z = fmaf(ec, vf1.x, o_loc.z);
            o_loc.w = fmaf(ec, vf1.y, o_loc.w);
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float4 sm_o[4][32];
    if (lane == 0) {
        sm_m[wid] = m_loc;
        sm_l[wid] = l_loc;
    }
    sm_o[wid][lane] = o_loc;
    __syncthreads();

    if (wid == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = exp2f(sm_m[0] - mg);
        float w1 = exp2f(sm_m[1] - mg);
        float w2 = exp2f(sm_m[2] - mg);
        float w3 = exp2f(sm_m[3] - mg);
        float lg = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float4 a0 = sm_o[0][lane], a1 = sm_o[1][lane], a2 = sm_o[2][lane], a3 = sm_o[3][lane];
        float4 acc = make_float4(
            a0.x * w0 + a1.x * w1 + a2.x * w2 + a3.x * w3,
            a0.y * w0 + a1.y * w1 + a2.y * w2 + a3.y * w3,
            a0.z * w0 + a1.z * w1 + a2.z * w2 + a3.z * w3,
            a0.w * w0 + a1.w * w1 + a2.w * w2 + a3.w * w3);
        size_t base = ((size_t)h * (size_t)n_splits + (size_t)sp) * 132u;
        if (lane == 0) {
            part[base + 0u] = mg;
            part[base + 1u] = lg;
        }
        reinterpret_cast<float4*>(part + base + 4u)[lane] = acc;
    }
}

extern "C" __global__ void rad_llm_gqa_decode_split_p2_k(
    const float* __restrict__ part, float* __restrict__ out, int n_head, int n_splits)
{
    int h = blockIdx.x;
    if (h >= n_head) return;
    int lane = threadIdx.x;
    float mg = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        size_t base = ((size_t)h * (size_t)n_splits + (size_t)sp) * 132u;
        mg = fmaxf(mg, part[base]);
    }
    float lg = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int sp = 0; sp < n_splits; ++sp) {
        size_t base = ((size_t)h * (size_t)n_splits + (size_t)sp) * 132u;
        float w = exp2f(part[base] - mg);
        lg = fmaf(part[base + 1u], w, lg);
        float4 p4 = reinterpret_cast<const float4*>(part + base + 4u)[lane];
        acc.x = fmaf(p4.x, w, acc.x);
        acc.y = fmaf(p4.y, w, acc.y);
        acc.z = fmaf(p4.z, w, acc.z);
        acc.w = fmaf(p4.w, w, acc.w);
    }
    float inv_l = lg > 0.0f ? (1.0f / lg) : 0.0f;
    reinterpret_cast<float4*>(out + (size_t)h * 128u)[lane] = make_float4(
        acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
}

extern "C" __global__ void rad_llm_gqa_decode_k(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    float* __restrict__ out, int seq_len, int n_head, int n_head_kv, int dh, int swa_window, float softcap, int ring_mask)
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
        int slot = ring_mask ? (s & ring_mask) : s;
        size_t off = ((size_t)slot * n_head_kv + kh) * dh;
        float dot = 0.0f;
        for (int e = 0; e < elems; ++e) {
            int d = lane + e * 32;
            if (d < dh) dot += qv[e] * __half2float(kc[off + d]);
        }
        dot = __shfl(w_warp_sum32(dot), 0, 32) * scale;
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        dot *= LOG2E;
        if (dot > m_loc) {
            float eo = exp2f(m_loc - dot);
            l_loc = fmaf(l_loc, eo, 1.0f);
            m_loc = dot;
            for (int e = 0; e < elems; ++e) {
                int d = lane + e * 32;
                float vv = (d < dh) ? __half2float(vc[off + d]) : 0.0f;
                o_loc[e] = fmaf(o_loc[e], eo, vv);
            }
        } else {
            float ec = exp2f(dot - m_loc);
            l_loc += ec;
            for (int e = 0; e < elems; ++e) {
                int d = lane + e * 32;
                float vv = (d < dh) ? __half2float(vc[off + d]) : 0.0f;
                o_loc[e] = fmaf(ec, vv, o_loc[e]);
            }
        }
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
        float w0 = exp2f(sm_m[0] - mg);
        float w1 = exp2f(sm_m[1] - mg);
        float w2 = exp2f(sm_m[2] - mg);
        float w3 = exp2f(sm_m[3] - mg);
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
    int pos0, int b_cnt, int n_head, int n_head_kv, int dh, int swa_window, float softcap, int use_mask, int ring_mask)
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
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window)
        ? (ring_mask ? (min_q_pos + 1 - swa_window) : ((min_q_pos + 1 - swa_window) & ~31))
        : 0;
    int k_end = max_q_pos + 1;

    float q_scale = rsqrtf((float)dh) * (softcap > 0.0f ? 1.0f : LOG2E);
#if RAD_ROCM_IS_GFX12
    float q_post = q_scale;
    wmma_i2_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * dh);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4];
            float4 qv1 = qh4[d4 + 1];
            q_reg[db][0] = rad_pack4_fp8(qv0.x, qv0.y, qv0.z, qv0.w);
            q_reg[db][1] = rad_pack4_fp8(qv1.x, qv1.y, qv1.z, qv1.w);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) { q_reg[db][0] = 0; q_reg[db][1] = 0; }
    }
#elif RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    wmma_h16_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * dh);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (db * 16) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1], qv2 = qh4[d4 + 2], qv3 = qh4[d4 + 3];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
            q_reg[db][8] = (_Float16)(qv2.x * q_scale); q_reg[db][9] = (_Float16)(qv2.y * q_scale);
            q_reg[db][10] = (_Float16)(qv2.z * q_scale); q_reg[db][11] = (_Float16)(qv2.w * q_scale);
            q_reg[db][12] = (_Float16)(qv3.x * q_scale); q_reg[db][13] = (_Float16)(qv3.y * q_scale);
            q_reg[db][14] = (_Float16)(qv3.z * q_scale); q_reg[db][15] = (_Float16)(qv3.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#else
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
#endif

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#if RAD_ROCM_IS_GFX12
    __shared__ uint8_t sm_k[32][136];
    __shared__ uint8_t sm_vt[128][40];
#else
    __shared__ _Float16 sm_k[32][136];
    __shared__ _Float16 sm_vt[128][40];
#endif
    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);

    for (int k_base = k_start; k_base < k_end; k_base += 32) {
        int n_kv_big = min(32, k_end - k_base);
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int tk = idx >> 5;
            int d4 = (idx & 31) * 4;
            if (tk < n_kv_big) {
                int ks_ld = k_base + tk;
                int slot_ld = ring_mask ? (ks_ld & ring_mask) : ks_ld;
                size_t off = (size_t)slot_ld * stride_kv + (size_t)kh * dh + d4;
#if RAD_ROCM_IS_GFX12
                const uint2 kv = *reinterpret_cast<const uint2*>(kc_f + off);
                const _Float16* kp = reinterpret_cast<const _Float16*>(&kv);
                *reinterpret_cast<int32_t*>(&sm_k[tk][d4]) = rad_pack4_fp8((float)kp[0], (float)kp[1], (float)kp[2], (float)kp[3]);
                const uint2 vv = *reinterpret_cast<const uint2*>(vc_f + off);
                const _Float16* vp = reinterpret_cast<const _Float16*>(&vv);
                uint32_t vp8 = (uint32_t)rad_pack4_fp8((float)vp[0], (float)vp[1], (float)vp[2], (float)vp[3]);
                sm_vt[d4 + 0][tk] = (uint8_t)(vp8 & 0xFFu);
                sm_vt[d4 + 1][tk] = (uint8_t)((vp8 >> 8) & 0xFFu);
                sm_vt[d4 + 2][tk] = (uint8_t)((vp8 >> 16) & 0xFFu);
                sm_vt[d4 + 3][tk] = (uint8_t)(vp8 >> 24);
#else
                const uint2 kv = *reinterpret_cast<const uint2*>(kc_f + off);
                *reinterpret_cast<uint2*>(&sm_k[tk][d4]) = kv;
                const _Float16* vp = vc_f + off;
                sm_vt[d4 + 0][tk] = vp[0];
                sm_vt[d4 + 1][tk] = vp[1];
                sm_vt[d4 + 2][tk] = vp[2];
                sm_vt[d4 + 3][tk] = vp[3];
#endif
            } else {
#if RAD_ROCM_IS_GFX12
                *reinterpret_cast<int32_t*>(&sm_k[tk][d4]) = 0;
                sm_vt[d4 + 0][tk] = 0u;
                sm_vt[d4 + 1][tk] = 0u;
                sm_vt[d4 + 2][tk] = 0u;
                sm_vt[d4 + 3][tk] = 0u;
#else
                *reinterpret_cast<uint2*>(&sm_k[tk][d4]) = make_uint2(0, 0);
                sm_vt[d4 + 0][tk] = (_Float16)0.0f;
                sm_vt[d4 + 1][tk] = (_Float16)0.0f;
                sm_vt[d4 + 2][tk] = (_Float16)0.0f;
                sm_vt[d4 + 3][tk] = (_Float16)0.0f;
#endif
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
#if RAD_ROCM_IS_GFX12
                int dbase = db * 16 + half * 8;
                wmma_i2_v kv_v = *reinterpret_cast<const wmma_i2_v*>(&sm_k[sub_off + col][dbase]);
                s_v = rad_wmma_f32_16x16x16_fp8(kv_v, q_reg[db], s_v);
#elif RAD_ROCM_IS_GFX11
                wmma_h16_v kv_v = rad_gfx11_load_h16(&sm_k[sub_off + src_a][db * 16]);
                s_v = rad_wmma_f32_16x16x16_f16_gfx11(kv_v, q_reg[db], s_v);
#else
                int dbase = db * 16 + half * 8;
                wmma_h8_v kv_v;
#pragma unroll
                for (int j = 0; j < 8; ++j) kv_v[j] = sm_k[sub_off + col][dbase + j];
                s_v = rad_wmma_f32_16x16x16_f16(kv_v, q_reg[db], s_v);
#endif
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
#if RAD_ROCM_IS_GFX12
                    float sc = s_v[i] * q_post;
#else
                    float sc = s_v[i];
#endif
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

#if RAD_ROCM_IS_GFX12
            float p_arr[8];
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = (sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_arr[i] = p * 256.0f;
                local_sum += p;
            }
            wmma_i2_v p_reg;
            p_reg[0] = rad_pack4_fp8(p_arr[0], p_arr[1], p_arr[2], p_arr[3]);
            p_reg[1] = rad_pack4_fp8(p_arr[4], p_arr[5], p_arr[6], p_arr[7]);
#else
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = (sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
#endif
            l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
            m_q = m_new;
            if (alpha != 1.0f) {
#pragma unroll
                for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
            }
#if RAD_ROCM_IS_GFX11
            wmma_h16_v p_reg16 = rad_gfx11_pack_h16_from_half8(p_reg, half);
#endif
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX12
                int d_row = db * 16 + col;
                wmma_i2_v vt_v = *reinterpret_cast<const wmma_i2_v*>(&sm_vt[d_row][sub_off + half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_fp8(vt_v, p_reg, o_acc[db]);
#elif RAD_ROCM_IS_GFX11
                int d_row = db * 16 + src_a;
                wmma_h16_v vt_v = rad_gfx11_load_h16(&sm_vt[d_row][sub_off]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16_gfx11(vt_v, p_reg16, o_acc[db]);
#else
                int d_row = db * 16 + col;
                wmma_h8_v vt_v;
#pragma unroll
                for (int j = 0; j < 8; ++j) vt_v[j] = sm_vt[d_row][sub_off + half * 8 + j];
                o_acc[db] = rad_wmma_f32_16x16x16_f16(vt_v, p_reg, o_acc[db]);
#endif
            }
        }
        __syncthreads();
    }

    if (vq) {
#if RAD_ROCM_IS_GFX12
        float inv_l = l_q > 0.0f ? (0.00390625f / l_q) : 0.0f;
#else
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
#endif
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
    int pos0, int b_cnt, int n_head, int n_head_kv, int dh, int swa_window, float softcap, int use_mask, int ring_mask)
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
        int slot = ring_mask ? (s & ring_mask) : s;
        size_t off = ((size_t)slot * n_head_kv + kh) * dh;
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

extern "C" __global__ void rad_llm_act_mul_f32_k(
    const float4* __restrict__ gate, const float4* __restrict__ up,
    float4* __restrict__ out_f32, size_t tot4, int act_kind)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot4) return;
    float4 g = gate[idx];
    float4 u = up[idx];
    float4 o;
    if (act_kind == 4) {
        float rx = fmaxf(g.x, 0.0f), ry = fmaxf(g.y, 0.0f), rz = fmaxf(g.z, 0.0f), rw = fmaxf(g.w, 0.0f);
        o.x = 16.0f * tanhf((rx * rx) * 0.0625f);
        o.y = 16.0f * tanhf((ry * ry) * 0.0625f);
        o.z = 16.0f * tanhf((rz * rz) * 0.0625f);
        o.w = 16.0f * tanhf((rw * rw) * 0.0625f);
    } else if (act_kind == 3) {
        float gx = fminf(g.x, 10.0f), gy = fminf(g.y, 10.0f), gz = fminf(g.z, 10.0f), gw = fminf(g.w, 10.0f);
        o.x = (gx / (1.0f + expf(-gx))) * fminf(fmaxf(u.x, -10.0f), 10.0f);
        o.y = (gy / (1.0f + expf(-gy))) * fminf(fmaxf(u.y, -10.0f), 10.0f);
        o.z = (gz / (1.0f + expf(-gz))) * fminf(fmaxf(u.z, -10.0f), 10.0f);
        o.w = (gw / (1.0f + expf(-gw))) * fminf(fmaxf(u.w, -10.0f), 10.0f);
    } else if (act_kind == 1) {
        o.x = 0.5f * g.x * (1.0f + tanhf(0.7978845608f * (g.x + 0.044715f * g.x * g.x * g.x))) * u.x;
        o.y = 0.5f * g.y * (1.0f + tanhf(0.7978845608f * (g.y + 0.044715f * g.y * g.y * g.y))) * u.y;
        o.z = 0.5f * g.z * (1.0f + tanhf(0.7978845608f * (g.z + 0.044715f * g.z * g.z * g.z))) * u.z;
        o.w = 0.5f * g.w * (1.0f + tanhf(0.7978845608f * (g.w + 0.044715f * g.w * g.w * g.w))) * u.w;
    } else {
        o.x = (g.x / (1.0f + expf(-g.x))) * u.x;
        o.y = (g.y / (1.0f + expf(-g.y))) * u.y;
        o.z = (g.z / (1.0f + expf(-g.z))) * u.z;
        o.w = (g.w / (1.0f + expf(-g.w))) * u.w;
    }
    out_f32[idx] = o;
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
    float act;
    if (act_kind == 4) {
        float r = fmaxf(g, 0.0f);
        act = 16.0f * tanhf((r * r) * 0.0625f);
    } else if (act_kind == 3) {
        float gc = fminf(g, 10.0f);
        float uc = fminf(fmaxf(u, -10.0f), 10.0f);
        act = (gc / (1.0f + expf(-gc))) * uc;
    } else if (act_kind == 1) {
        act = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
    } else {
        act = (g / (1.0f + expf(-g))) * u;
    }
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

extern "C" void rad_rocm_invalidate_xi8(const void* xq);

extern "C" {

int rad_llm_embed_lookup(hipStream_t s, const uint8_t* embd, const int* d_toks, float* out, int n_embd, int b, int fmt, float scale) {
    rad_rocm_invalidate_xi8(out);
    rad_llm_embed_lookup_k<<<dim3(b), dim3(256), 0, s>>>(embd, d_toks, out, n_embd, b, fmt, scale);
    return 0;
}
int rad_llm_rmsnorm(hipStream_t s, const float* x, const float* w, float* y, int n, int b, float eps, float weight_offset) {
    rad_rocm_invalidate_xi8(y);
    rad_llm_rmsnorm_k<<<dim3(b), dim3(256), 0, s>>>(x, w, y, n, b, eps, weight_offset);
    return 0;
}
int rad_llm_add_bias(hipStream_t s, float* y, const float* bias, int n, int b) {
    rad_rocm_invalidate_xi8(y);
    rad_llm_add_bias_k<<<dim3((n + 255) / 256, b), dim3(256), 0, s>>>(y, bias, n, b);
    return 0;
}
int rad_llm_res_add_batch(hipStream_t s, float* x, const float* delta, int n, int b) {
    rad_rocm_invalidate_xi8(x);
    rad_llm_res_add_batch_k<<<dim3((n + 255) / 256, b), dim3(256), 0, s>>>(x, delta, n, b);
    return 0;
}
int rad_llm_scale_add(hipStream_t s, float* dst, const float* src, float scale, int n, int b) {
    rad_rocm_invalidate_xi8(dst);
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
    if (store_kv == -778) {
        rad_rocm_kv_ring_register(kc, max_ctx);
        if (vc) rad_rocm_kv_ring_register(vc, max_ctx);
        return 0;
    }
    if (store_kv == -779) {
        rad_rocm_kv_ring_unregister(kc);
        if (vc) rad_rocm_kv_ring_unregister(vc);
        return 0;
    }
    if (store_kv == -780) {
        rad_rocm_kv_ring_unregister_range(kc, (size_t)max_ctx);
        return 0;
    }
    int ring_mask = store_kv ? rad_rocm_kv_ring_mask(kc) : 0;
    rad_llm_qk_norm_rope_kv_k<<<dim3(n_head + n_head_kv, b), dim3(32), 0, s>>>(
        q, k, v, q_norm_w, k_norm_w,
        reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc),
        d_pos, d_kv_pos, b, n_head, n_head_kv, dh, rope_dim, max_ctx,
        rope_theta, eps, neox, norm_offset, store_kv, ring_mask);
    return 0;
}
static float* g_hip_gqa_split_part = nullptr;
static size_t g_hip_gqa_split_part_cap = 0;

extern "C" int rad_rocm_gqa_decode_splitk_dh256(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int seq_len, int n_head, int n_head_kv, int max_ctx, int swa_window, float softcap);
int rad_llm_gqa_decode(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int seq_len, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    rad_rocm_invalidate_xi8(out);
    int ring_mask = rad_rocm_kv_ring_mask(kc);
    int eff_len = (swa_window > 0 && seq_len > swa_window) ? swa_window : seq_len;
    if (dh == 256 && eff_len >= 512 && rad_rocm_gqa_decode_splitk_dh256(s, q, kc, vc, out, seq_len, n_head, n_head_kv, max_ctx, swa_window, softcap) == 0) return 0;
    if (dh == 128 && eff_len >= 192) {
        int n_splits = (eff_len >= 512) ? 16 : ((eff_len >= 192) ? 8 : 4);
        size_t need = (size_t)n_head * (size_t)n_splits * 132u * sizeof(float);
        if (need > g_hip_gqa_split_part_cap) {
            if (g_hip_gqa_split_part) (void)hipFree(g_hip_gqa_split_part);
            (void)hipMalloc(&g_hip_gqa_split_part, need);
            g_hip_gqa_split_part_cap = need;
        }
        rad_llm_gqa_decode_split_p1_k<<<dim3(n_head, n_splits), dim3(128), 0, s>>>(
            q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
            g_hip_gqa_split_part, seq_len, n_head, n_head_kv, swa_window, n_splits, softcap, ring_mask);
        rad_llm_gqa_decode_split_p2_k<<<dim3(n_head), dim3(32), 0, s>>>(
            g_hip_gqa_split_part, out, n_head, n_splits);
        return 0;
    }
    rad_llm_gqa_decode_k<<<dim3(n_head), dim3(128), 0, s>>>(
        q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
        out, seq_len, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
    return 0;
}
extern "C" int rad_llm_gqa_prefill_dh256(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, const int* d_attn_mask, float* out, int pos0, int b, int n_head, int n_head_kv, int swa_window, float softcap, int use_mask);
extern "C" int rad_rocm_gqa_prefill_dh256_fast_ring(hipStream_t s, const float* q, const __half* kc, const __half* vc, const int* d_mask, float* out, int pos0, int b_cnt, int n_head, int n_head_kv, int swa_window, float softcap, int use_mask, int ring_mask);
extern "C" int rad_rocm_gqa_prefill_dh128_fast_ring(hipStream_t s, const float* q, const __half* kc, const __half* vc, const int* d_mask, float* out, int pos0, int b_cnt, int n_head, int n_head_kv, int swa_window, float softcap, int use_mask, int ring_mask);

int rad_llm_gqa_prefill(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, const int* d_attn_mask, float* out, int pos0, int b, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap, int use_mask) {
    rad_rocm_invalidate_xi8(out);
    int ring_mask = (max_ctx < -1) ? ((-max_ctx) - 1) : rad_rocm_kv_ring_mask(kc);
    if (dh == 128 && b >= 16) {
        if (rad_rocm_gqa_prefill_dh128_fast_ring(s, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), d_attn_mask, out, pos0, b, n_head, n_head_kv, swa_window, softcap, use_mask, ring_mask) == 0) {
            return 0;
        }
        rad_llm_gqa_prefill_wmma_k<<<dim3(n_head, (b + 63) / 64), dim3(128), 0, s>>>(q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), d_attn_mask, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, use_mask, ring_mask);
        return 0;
    }
    if (dh == 256 && b >= 8) {
        if (ring_mask != 0) {
            if (rad_rocm_gqa_prefill_dh256_fast_ring(s, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), d_attn_mask, out, pos0, b, n_head, n_head_kv, swa_window, softcap, use_mask, ring_mask) == 0) {
                return 0;
            }
        } else {
            return rad_llm_gqa_prefill_dh256(s, q, kc, vc, d_attn_mask, out, pos0, b, n_head, n_head_kv, swa_window, softcap, use_mask);
        }
    }
    rad_llm_gqa_prefill_k<<<dim3(n_head, b), dim3(128), 0, s>>>(q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), d_attn_mask, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, use_mask, ring_mask);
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

static __device__ __forceinline__ float hip_q2_sub_dot(const uint8_t* bp, int sub, float4 x0, float4 x1, float4 x2, float4 x3, float xsum) {
    uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    float d = __half2float(*reinterpret_cast<const __half*>(&dh));
    const uint8_t* qp = bp + 2 + sub * 4;
    uint32_t w0 = (uint32_t)qp[0] | ((uint32_t)qp[1] << 8);
    uint32_t w1 = (uint32_t)qp[2] | ((uint32_t)qp[3] << 8);
    float s = x0.x * (float)(w0 & 3u) + x0.y * (float)((w0 >> 2) & 3u) + x0.z * (float)((w0 >> 4) & 3u) + x0.w * (float)((w0 >> 6) & 3u)
            + x1.x * (float)((w0 >> 8) & 3u) + x1.y * (float)((w0 >> 10) & 3u) + x1.z * (float)((w0 >> 12) & 3u) + x1.w * (float)((w0 >> 14) & 3u)
            + x2.x * (float)(w1 & 3u) + x2.y * (float)((w1 >> 2) & 3u) + x2.z * (float)((w1 >> 4) & 3u) + x2.w * (float)((w1 >> 6) & 3u)
            + x3.x * (float)((w1 >> 8) & 3u) + x3.y * (float)((w1 >> 10) & 3u) + x3.z * (float)((w1 >> 12) & 3u) + x3.w * (float)((w1 >> 14) & 3u);
    return (s - xsum) * d;
}

extern "C" __global__ void rad_llm_gemm_q2_0_k(
    const uint8_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
    int n, int k, int b)
{
    int sg = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 8 + sg * 2;
    int bt = blockIdx.y;
    if (row0 >= n || bt >= b) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < n);
    int nblk = k >> 6;
    size_t rbytes = (size_t)nblk * 18u;
    const uint8_t* wr0 = w + (size_t)row0 * rbytes;
    const uint8_t* wr1 = w + (size_t)(has1 ? row1 : row0) * rbytes;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)bt * (size_t)k);
    int sub = lane & 3;
    int bi0 = lane >> 2;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int bi = bi0; bi < nblk; bi += 8) {
        const float4* xb = x4 + (size_t)bi * 16u + (size_t)sub * 4u;
        float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
        float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        acc0 += hip_q2_sub_dot(wr0 + (size_t)bi * 18u, sub, x0, x1, x2, x3, xsum);
        if (has1) acc1 += hip_q2_sub_dot(wr1 + (size_t)bi * 18u, sub, x0, x1, x2, x3, xsum);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor(acc0, off, 32);
        acc1 += __shfl_xor(acc1, off, 32);
    }
    if (lane == 0) {
        size_t yb = (size_t)bt * (size_t)n;
        y[yb + (size_t)row0] = acc0;
        if (has1) y[yb + (size_t)row1] = acc1;
    }
}

extern "C" int rad_rocm_try_prep_fp8_buf(hipStream_t s, const void* tag, int k, int B, uint8_t** out_fp8, float** out_sx);
extern "C" int rad_rocm_try_prep_cap_fp8_buf(hipStream_t s, const void* tag, int k, int B, uint8_t** out_fp8, float** out_sx);

extern "C" __global__ __launch_bounds__(128, 4) void rad_llm_act_mul_fp8_512_k(
    const float* __restrict__ gate, const float* __restrict__ up,
    uint8_t* __restrict__ out_fp8, float* __restrict__ out_sx, int b_cnt)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float4* g4 = reinterpret_cast<const float4*>(gate + (size_t)t * 512u);
    const float4* u4 = reinterpret_cast<const float4*>(up + (size_t)t * 512u);
    float4 g = g4[tid], u = u4[tid];
    float4 ov = make_float4(
        (g.x / (1.0f + __expf(-g.x))) * u.x,
        (g.y / (1.0f + __expf(-g.y))) * u.y,
        (g.z / (1.0f + __expf(-g.z))) * u.z,
        (g.w / (1.0f + __expf(-g.w))) * u.w);
    float am = fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    am = (lane < 4) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv_sc = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    if (tid == 0) out_sx[t] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
    int32_t* o32 = reinterpret_cast<int32_t*>(out_fp8 + (size_t)t * 512u);
    o32[tid] = rad_pack4_fp8(ov.x * inv_sc, ov.y * inv_sc, ov.z * inv_sc, ov.w * inv_sc);
}

int rad_llm_act_mul_q8(hipStream_t s, const float* gate, const float* up, float* out_f32, void* out_q8, int n, int b, int act_kind, int write_q8) {
    if (out_f32 != nullptr) rad_rocm_invalidate_xi8(out_f32);
    if (write_q8 != 0 && out_q8 != nullptr) rad_rocm_invalidate_xi8(out_q8);
    if (write_q8 != 0 && out_q8 != nullptr && b >= 256 && n == 512 && act_kind == 0) {
        uint8_t* fp8_buf = nullptr;
        float* sx_buf = nullptr;
        if (rad_rocm_try_prep_fp8_buf(s, out_q8, 512, b, &fp8_buf, &sx_buf)) {
            rad_llm_act_mul_fp8_512_k<<<dim3(b), dim3(128), 0, s>>>(gate, up, fp8_buf, sx_buf, b);
            return 0;
        }
    }
    if (write_q8 == 0 && (n & 3) == 0) {
        size_t tot4 = ((size_t)b * (size_t)n) >> 2;
        rad_llm_act_mul_f32_k<<<dim3((unsigned int)((tot4 + 255u) / 256u)), dim3(256), 0, s>>>(reinterpret_cast<const float4*>(gate), reinterpret_cast<const float4*>(up), reinterpret_cast<float4*>(out_f32), tot4, act_kind);
        return 0;
    }
    int nblk = n >> 5;
    rad_llm_act_mul_q8_k<<<dim3((nblk + 3) / 4, b), dim3(128), 0, s>>>(gate, up, out_f32, reinterpret_cast<q8_1_blk_hip*>(out_q8), n, b, act_kind, write_q8);
    return 0;
}
static __half* g_hip_lowbit_wh = nullptr;
static size_t g_hip_lowbit_wh_cap = 0;

int rad_gemm_f16_bias(hipStream_t s, const __half* W, const float* bias, const float* X, float* Y, int N, int K, int B);

extern "C" __global__ void rad_llm_q1_0_dequant_f16_k(
    const uint8_t* __restrict__ w, __half* __restrict__ out, int n, int k)
{
    int r = blockIdx.x;
    if (r >= n) return;
    int nblk = k >> 7;
    const uint8_t* wrow = w + (size_t)r * (size_t)nblk * 18u;
    __half* orow = out + (size_t)r * (size_t)k;
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const uint8_t* bp = wrow + (size_t)bi * 18u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        __half d = *reinterpret_cast<const __half*>(&dh);
        __half md = __hneg(d);
        __half* dst = orow + (size_t)bi * 128u;
        for (int j = 0; j < 16; ++j) {
            uint32_t b8 = (uint32_t)bp[2 + j];
            dst[j * 8 + 0] = ((b8 >> 0) & 1u) ? d : md;
            dst[j * 8 + 1] = ((b8 >> 1) & 1u) ? d : md;
            dst[j * 8 + 2] = ((b8 >> 2) & 1u) ? d : md;
            dst[j * 8 + 3] = ((b8 >> 3) & 1u) ? d : md;
            dst[j * 8 + 4] = ((b8 >> 4) & 1u) ? d : md;
            dst[j * 8 + 5] = ((b8 >> 5) & 1u) ? d : md;
            dst[j * 8 + 6] = ((b8 >> 6) & 1u) ? d : md;
            dst[j * 8 + 7] = ((b8 >> 7) & 1u) ? d : md;
        }
    }
}

extern "C" __global__ void rad_llm_q2_0_dequant_f16_k(
    const uint8_t* __restrict__ w, __half* __restrict__ out, int n, int k)
{
    int r = blockIdx.x;
    if (r >= n) return;
    int nblk = k >> 6;
    const uint8_t* wrow = w + (size_t)r * (size_t)nblk * 18u;
    __half* orow = out + (size_t)r * (size_t)k;
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const uint8_t* bp = wrow + (size_t)bi * 18u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        __half* dst = orow + (size_t)bi * 64u;
        for (int j = 0; j < 16; ++j) {
            uint32_t bv = (uint32_t)bp[2 + j];
            dst[j * 4 + 0] = __float2half((float)((int)(bv & 3u) - 1) * d);
            dst[j * 4 + 1] = __float2half((float)((int)((bv >> 2) & 3u) - 1) * d);
            dst[j * 4 + 2] = __float2half((float)((int)((bv >> 4) & 3u) - 1) * d);
            dst[j * 4 + 3] = __float2half((float)((int)((bv >> 6) & 3u) - 1) * d);
        }
    }
}

static __half* hip_grow_lowbit_wh(hipStream_t s, size_t elems) {
    if (elems > g_hip_lowbit_wh_cap) {
        if (g_hip_lowbit_wh) {
            (void)hipStreamSynchronize(s);
            (void)hipFree(g_hip_lowbit_wh);
        }
        if (hipMalloc(&g_hip_lowbit_wh, elems * sizeof(__half)) != hipSuccess) {
            g_hip_lowbit_wh = nullptr;
            g_hip_lowbit_wh_cap = 0;
            return nullptr;
        }
        g_hip_lowbit_wh_cap = elems;
    }
    return g_hip_lowbit_wh;
}

int rad_llm_gemm_q1_0(hipStream_t s, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    if (b >= 16 && (k & 127) == 0 && (size_t)n * (size_t)k <= 160000000ULL) {
        __half* wh = hip_grow_lowbit_wh(s, (size_t)n * (size_t)k);
        if (wh != nullptr) {
            rad_llm_q1_0_dequant_f16_k<<<dim3(n), dim3(128), 0, s>>>(w, wh, n, k);
            return rad_gemm_f16_bias(s, wh, nullptr, x, y, n, k, b);
        }
    }
    rad_llm_gemm_q1_0_k<<<dim3((n + 3) / 4, b), dim3(128), 0, s>>>(w, x, y, n, k, b);
    return 0;
}
extern "C" __global__ void rad_llm_lfm_shortconv_k(
    const float* __restrict__ bcx,
    const float* __restrict__ conv_w,
    float* __restrict__ state,
    float* __restrict__ out,
    q8_1_blk_hip* __restrict__ out_q8,
    int d_dim, int l_cache, int b, int write_q8)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_dim) return;
    int lane = threadIdx.x & 31;
    int slen = l_cache > 1 ? (l_cache - 1) : 0;
    float w[16];
    float st[16];
    const float* wc = conv_w + (size_t)c * (size_t)l_cache;
    for (int k = 0; k < l_cache; ++k) w[k] = wc[k];
    float* sc = state + (size_t)c * (size_t)slen;
    for (int k = 0; k < slen; ++k) st[k] = sc[k];
    size_t d3 = (size_t)d_dim * 3u;
    float last_y = 0.0f;
    for (int t = 0; t < b; ++t) {
        const float* bt = bcx + (size_t)t * d3;
        float bv = bt[c];
        float cv = bt[d_dim + c];
        float xv = bt[d_dim * 2 + c];
        float u = bv * xv;
        float y = w[l_cache - 1] * u;
        for (int k = 0; k < slen; ++k) y = fmaf(w[k], st[k], y);
        for (int k = 0; k < slen - 1; ++k) st[k] = st[k + 1];
        if (slen > 0) st[slen - 1] = u;
        last_y = cv * y;
        out[(size_t)t * (size_t)d_dim + (size_t)c] = last_y;
    }
    for (int k = 0; k < slen; ++k) sc[k] = st[k];
    if (write_q8 && b == 1) {
        hip_store_q8_1_warp(out_q8 + (size_t)(c >> 5), last_y, lane);
    }
}

extern "C" __global__ void rad_llm_head_gate_mul_k(
    float* __restrict__ attn_out,
    const float* __restrict__ gate_logits,
    q8_1_blk_hip* __restrict__ out_q8,
    int n_head, int dh, int b, int write_q8)
{
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)b * (size_t)n_head * (size_t)dh;
    if (idx >= total) return;
    int lane = threadIdx.x & 31;
    size_t hd = idx / (size_t)dh;
    float g = 1.0f / (1.0f + __expf(-gate_logits[hd]));
    float v = attn_out[idx] * g;
    attn_out[idx] = v;
    if (write_q8 && b == 1) {
        hip_store_q8_1_warp(out_q8 + (idx >> 5), v, lane);
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void rad_llm_head_gate_mul_fp8_k(
    float* __restrict__ attn_out,
    const float* __restrict__ gate_logits,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sx,
    int n_head, int dh, int b_cnt, int write_f32)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n = n_head * dh;
    int n4 = n >> 2;
    int dh4 = dh >> 2;
    float4* a4 = reinterpret_cast<float4*>(attn_out + (size_t)t * (size_t)n);
    const float* g_row = gate_logits + (size_t)t * (size_t)n_head;
    __shared__ float sm[8];
    if (n <= 8192) {
        float4 r[8];
        float am = 0.0f;
        int it = 0;
        for (int i4 = tid; i4 < n4; i4 += 256, ++it) {
            int h = i4 / dh4;
            float g = 1.0f / (1.0f + __expf(-g_row[h]));
            float4 a = a4[i4];
            float4 ov = make_float4(a.x * g, a.y * g, a.z * g, a.w * g);
            if (write_f32) a4[i4] = ov;
            r[it] = ov;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        if (lane == 0) sm[wid] = am;
        __syncthreads();
        am = (lane < 8) ? sm[lane] : 0.0f;
        am = fmaxf(am, __shfl_xor(am, 4, 32));
        am = fmaxf(am, __shfl_xor(am, 2, 32));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        am = __shfl(am, 0, 32);
        float inv_sc = (am > 1e-12f) ? (240.0f / am) : 0.0f;
        if (tid == 0) out_sx[t] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
        int32_t* o32 = reinterpret_cast<int32_t*>(out_fp8 + (size_t)t * (size_t)n);
        it = 0;
        for (int i4 = tid; i4 < n4; i4 += 256, ++it) {
            o32[i4] = rad_pack4_fp8(r[it].x * inv_sc, r[it].y * inv_sc, r[it].z * inv_sc, r[it].w * inv_sc);
        }
        return;
    }
    float am = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += 256) {
        int h = i4 / dh4;
        float g = 1.0f / (1.0f + __expf(-g_row[h]));
        float4 a = a4[i4];
        float4 ov = make_float4(a.x * g, a.y * g, a.z * g, a.w * g);
        if (write_f32) a4[i4] = ov;
        am = fmaxf(am, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    am = (lane < 8) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv_sc = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    if (tid == 0) out_sx[t] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
    int32_t* o32 = reinterpret_cast<int32_t*>(out_fp8 + (size_t)t * (size_t)n);
    for (int i4 = tid; i4 < n4; i4 += 256) {
        float4 ov = a4[i4];
        if (!write_f32) {
            int h = i4 / dh4;
            float g = 1.0f / (1.0f + __expf(-g_row[h]));
            ov = make_float4(ov.x * g, ov.y * g, ov.z * g, ov.w * g);
        }
        o32[i4] = rad_pack4_fp8(ov.x * inv_sc, ov.y * inv_sc, ov.z * inv_sc, ov.w * inv_sc);
    }
}

}
template <int K_IT>
static __device__ __forceinline__ void rad_llm_post_res_rmsnorm_fp8_body(
    float4* __restrict__ cr4,
    const float4* __restrict__ dr4,
    const float4* __restrict__ pw4,
    const float4* __restrict__ nw4,
    float4* __restrict__ nr4,
    int32_t* __restrict__ o32,
    float* __restrict__ out_sx,
    int row, int tid, int wid, int lane, int n, int n4, float eps, float offset, int has_delta, int has_post, int write_f32, float* sm)
{
    float4 r[K_IT];
    float sq_c = 0.0f;
    if (has_delta) {
        if (has_post) {
            float sq_d = 0.0f;
#pragma unroll
            for (int k = 0; k < K_IT; ++k) {
                int i = tid + k * 256;
                float4 dv = (i < n4) ? dr4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                r[k] = dv;
                sq_d += dv.x * dv.x + dv.y * dv.y + dv.z * dv.z + dv.w * dv.w;
            }
            float peps = (has_post == 2) ? 1e-8f : eps;
            float inv_d = rsqrtf(hip_block_sum256(sq_d, sm) / (float)n + peps);
#pragma unroll
            for (int k = 0; k < K_IT; ++k) {
                int i = tid + k * 256;
                if (i < n4) {
                    float4 p = pw4[i];
                    float4 x = cr4[i];
                    float4 d = r[k];
                    float4 c = make_float4(
                        fmaf(d.x * inv_d, p.x + offset, x.x),
                        fmaf(d.y * inv_d, p.y + offset, x.y),
                        fmaf(d.z * inv_d, p.z + offset, x.z),
                        fmaf(d.w * inv_d, p.w + offset, x.w));
                    r[k] = c;
                    cr4[i] = c;
                    sq_c += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < K_IT; ++k) {
                int i = tid + k * 256;
                if (i < n4) {
                    float4 x = cr4[i];
                    float4 d = dr4[i];
                    float4 c = make_float4(x.x + d.x, x.y + d.y, x.z + d.z, x.w + d.w);
                    r[k] = c;
                    cr4[i] = c;
                    sq_c += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
                }
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < K_IT; ++k) {
            int i = tid + k * 256;
            if (i < n4) {
                float4 c = cr4[i];
                r[k] = c;
                sq_c += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            }
        }
    }
    float inv_c = rsqrtf(hip_block_sum256(sq_c, sm) / (float)n + eps);
    float am = 0.0f;
#pragma unroll
    for (int k = 0; k < K_IT; ++k) {
        int i = tid + k * 256;
        if (i < n4) {
            float4 wv = nw4[i];
            float4 c = r[k];
            float4 y4 = make_float4(
                c.x * inv_c * (wv.x + offset),
                c.y * inv_c * (wv.y + offset),
                c.z * inv_c * (wv.z + offset),
                c.w * inv_c * (wv.w + offset));
            r[k] = y4;
            if (write_f32) nr4[i] = y4;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(y4.x), fabsf(y4.y)), fmaxf(fabsf(y4.z), fabsf(y4.w))));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    am = (lane < 8) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv_sc = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    if (tid == 0) out_sx[row] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
#pragma unroll
    for (int k = 0; k < K_IT; ++k) {
        int i = tid + k * 256;
        if (i < n4) {
            float4 y4 = r[k];
            o32[i] = rad_pack4_fp8(y4.x * inv_sc, y4.y * inv_sc, y4.z * inv_sc, y4.w * inv_sc);
        }
    }
}

extern "C" {
extern "C" __global__ __launch_bounds__(256, 4) void rad_llm_post_res_rmsnorm_fp8_k(
    float* __restrict__ cur,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ norm_w,
    float* __restrict__ norm_out,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sx,
    int n, int b_cnt, float eps, float offset, int has_delta, int has_post, int write_f32)
{
    int row = blockIdx.x;
    if (row >= b_cnt) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n4 = n >> 2;
    float4* cr4 = reinterpret_cast<float4*>(cur + (size_t)row * (size_t)n);
    const float4* dr4 = reinterpret_cast<const float4*>(delta + (size_t)row * (size_t)n);
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    float4* nr4 = reinterpret_cast<float4*>(norm_out + (size_t)row * (size_t)n);
    int32_t* o32 = reinterpret_cast<int32_t*>(out_fp8 + (size_t)row * (size_t)n);
    __shared__ float sm[8];
    if (n4 <= 1024) {
        rad_llm_post_res_rmsnorm_fp8_body<4>(cr4, dr4, pw4, nw4, nr4, o32, out_sx, row, tid, wid, lane, n, n4, eps, offset, has_delta, has_post, write_f32, sm);
    } else if (n4 <= 1792) {
        rad_llm_post_res_rmsnorm_fp8_body<7>(cr4, dr4, pw4, nw4, nr4, o32, out_sx, row, tid, wid, lane, n, n4, eps, offset, has_delta, has_post, write_f32, sm);
    } else {
        rad_llm_post_res_rmsnorm_fp8_body<8>(cr4, dr4, pw4, nw4, nr4, o32, out_sx, row, tid, wid, lane, n, n4, eps, offset, has_delta, has_post, write_f32, sm);
    }
}

}
template <int K_IT>
static __device__ __forceinline__ void rad_llm_post_res_rmsnorm_q8_body(
    float4* __restrict__ cr4,
    const float4* __restrict__ dr4,
    const float4* __restrict__ pw4,
    const float4* __restrict__ nw4,
    float4* __restrict__ nr4,
    q8_1_blk_hip* __restrict__ qr,
    int tid, int lane, int n, int n4, float eps, float offset, int has_delta, int has_post, int write_q8, float* sm)
{
    float4 r[K_IT];
    float sq_c = 0.0f;
    if (has_delta) {
        if (has_post) {
            float sq_d = 0.0f;
#pragma unroll
            for (int k = 0; k < K_IT; ++k) {
                int i = tid + k * 256;
                float4 dv = (i < n4) ? dr4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                r[k] = dv;
                sq_d += dv.x * dv.x + dv.y * dv.y + dv.z * dv.z + dv.w * dv.w;
            }
            float peps = (has_post == 2) ? 1e-8f : eps;
            float inv_d = rsqrtf(hip_block_sum256(sq_d, sm) / (float)n + peps);
#pragma unroll
            for (int k = 0; k < K_IT; ++k) {
                int i = tid + k * 256;
                if (i < n4) {
                    float4 p = pw4[i];
                    float4 x = cr4[i];
                    float4 d = r[k];
                    float4 c = make_float4(
                        fmaf(d.x * inv_d, p.x + offset, x.x),
                        fmaf(d.y * inv_d, p.y + offset, x.y),
                        fmaf(d.z * inv_d, p.z + offset, x.z),
                        fmaf(d.w * inv_d, p.w + offset, x.w));
                    r[k] = c;
                    cr4[i] = c;
                    sq_c += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < K_IT; ++k) {
                int i = tid + k * 256;
                if (i < n4) {
                    float4 x = cr4[i];
                    float4 d = dr4[i];
                    float4 c = make_float4(x.x + d.x, x.y + d.y, x.z + d.z, x.w + d.w);
                    r[k] = c;
                    cr4[i] = c;
                    sq_c += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
                }
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < K_IT; ++k) {
            int i = tid + k * 256;
            if (i < n4) {
                float4 c = cr4[i];
                r[k] = c;
                sq_c += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            }
        }
    }
    float inv_c = rsqrtf(hip_block_sum256(sq_c, sm) / (float)n + eps);
    if (write_q8) {
#pragma unroll
        for (int k = 0; k < K_IT; ++k) {
            int i = tid + k * 256;
            if (i < n4) {
                float4 wv = nw4[i];
                float4 c = r[k];
                float4 y4 = make_float4(
                    c.x * inv_c * (wv.x + offset),
                    c.y * inv_c * (wv.y + offset),
                    c.z * inv_c * (wv.z + offset),
                    c.w * inv_c * (wv.w + offset));
                nr4[i] = y4;
                hip_store_q8_1_quad(qr + (i >> 3), y4, lane);
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < K_IT; ++k) {
            int i = tid + k * 256;
            if (i < n4) {
                float4 wv = nw4[i];
                float4 c = r[k];
                nr4[i] = make_float4(
                    c.x * inv_c * (wv.x + offset),
                    c.y * inv_c * (wv.y + offset),
                    c.z * inv_c * (wv.z + offset),
                    c.w * inv_c * (wv.w + offset));
            }
        }
    }
}

extern "C" {
extern "C" __global__ __launch_bounds__(256, 4) void rad_llm_post_res_rmsnorm_q8_k(
    float* __restrict__ cur,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ norm_w,
    float* __restrict__ norm_out,
    q8_1_blk_hip* __restrict__ q8_out,
    int n, int b_cnt, float eps, float offset, int has_delta, int has_post, int write_q8)
{
    int row = blockIdx.x;
    if (row >= b_cnt) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    float* cr = cur + (size_t)row * (size_t)n;
    const float* dr = delta + (size_t)row * (size_t)n;
    float* nr = norm_out + (size_t)row * (size_t)n;
    __shared__ float sm[8];

    if (((!write_q8 && (n & 3) == 0) || (write_q8 && (n & 31) == 0)) && n <= 8192) {
        int n4 = n >> 2;
        int nblk = n >> 5;
        float4* cr4 = reinterpret_cast<float4*>(cr);
        const float4* dr4 = reinterpret_cast<const float4*>(dr);
        const float4* pw4 = reinterpret_cast<const float4*>(post_w);
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        float4* nr4 = reinterpret_cast<float4*>(nr);
        q8_1_blk_hip* qr = q8_out + (size_t)row * (size_t)nblk;
        if (n4 <= 1024) {
            rad_llm_post_res_rmsnorm_q8_body<4>(cr4, dr4, pw4, nw4, nr4, qr, tid, lane, n, n4, eps, offset, has_delta, has_post, write_q8, sm);
        } else if (n4 <= 1792) {
            rad_llm_post_res_rmsnorm_q8_body<7>(cr4, dr4, pw4, nw4, nr4, qr, tid, lane, n, n4, eps, offset, has_delta, has_post, write_q8, sm);
        } else {
            rad_llm_post_res_rmsnorm_q8_body<8>(cr4, dr4, pw4, nw4, nr4, qr, tid, lane, n, n4, eps, offset, has_delta, has_post, write_q8, sm);
        }
        return;
    }

    float sq_c = 0.0f;
    if (has_delta) {
        if (has_post) {
            float sq_d = 0.0f;
            for (int i = tid; i < n; i += 256) {
                float dv = dr[i];
                sq_d = fmaf(dv, dv, sq_d);
            }
            float tot_d = hip_block_sum256(sq_d, sm);
            float peps = (has_post == 2) ? 1e-8f : eps;
            float inv_d = rsqrtf(tot_d / (float)n + peps);
            for (int i = tid; i < n; i += 256) {
                float c = cr[i] + dr[i] * inv_d * (post_w[i] + offset);
                cr[i] = c;
                sq_c = fmaf(c, c, sq_c);
            }
        } else {
            for (int i = tid; i < n; i += 256) {
                float c = cr[i] + dr[i];
                cr[i] = c;
                sq_c = fmaf(c, c, sq_c);
            }
        }
    } else {
        for (int i = tid; i < n; i += 256) {
            float c = cr[i];
            sq_c = fmaf(c, c, sq_c);
        }
    }
    float tot_c = hip_block_sum256(sq_c, sm);
    float inv_c = rsqrtf(tot_c / (float)n + eps);
    if (write_q8 && (n & 31) == 0) {
        int nblk = n >> 5;
        q8_1_blk_hip* qr = q8_out + (size_t)row * (size_t)nblk;
        for (int bi = wid; bi < nblk; bi += 8) {
            int i = (bi << 5) + lane;
            float y = cr[i] * inv_c * (norm_w[i] + offset);
            nr[i] = y;
            hip_store_q8_1_warp(qr + bi, y, lane);
        }
    } else {
        for (int i = tid; i < n; i += 256) {
            nr[i] = cr[i] * inv_c * (norm_w[i] + offset);
        }
    }
}

extern "C" __global__ void rad_llm_gu_act_q8_b1_k(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const q8_1_blk_hip* __restrict__ xq,
    q8_1_blk_hip* __restrict__ out_q8,
    int n_ff, int k_dim, int act_kind)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    if (row_base >= n_ff) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    const uint4* gq[4];
    const __half* gd[4];
    const uint4* uq[4];
    const __half* ud[4];
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rc = min(row_base + wid * 4 + j, n_ff - 1);
        size_t off = (size_t)rc * rbytes;
        gq[j] = reinterpret_cast<const uint4*>(wg + off);
        gd[j] = reinterpret_cast<const __half*>(wg + off + (size_t)nblk * 16u);
        uq[j] = reinterpret_cast<const uint4*>(wu + off);
        ud[j] = reinterpret_cast<const __half*>(wu + off + (size_t)nblk * 16u);
    }
    __shared__ q8_1_blk_hip smx[256];
    bool use_smx = (nblk <= 256);
    if (use_smx) {
        for (int b = tid; b < nblk; b += blockDim.x) smx[b] = xq[b];
    }
    __syncthreads();
    for (int b = lane; b < nblk; b += 32) {
        q8_1_blk_hip xb = use_smx ? smx[b] : xq[b];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ag[j] += hip_dot_q4_soa_q8_1(gq[j][b], __half2float(gd[j][b]), xb);
            au[j] += hip_dot_q4_soa_q8_1(uq[j][b], __half2float(ud[j][b]), xb);
        }
    }
    __shared__ float sm_g[32];
    __shared__ float sm_u[32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ag[j] = w_warp_sum32(ag[j]);
        au[j] = w_warp_sum32(au[j]);
        if (lane == 0) {
            sm_g[wid * 4 + j] = ag[j];
            sm_u[wid * 4 + j] = au[j];
        }
    }
    __syncthreads();
    if (tid < 32) {
        float g = sm_g[tid];
        float u = sm_u[tid];
        float yv;
        if (act_kind == 3) {
            float gc = fminf(g, 10.0f);
            float uc = fminf(fmaxf(u, -10.0f), 10.0f);
            yv = (gc / (1.0f + __expf(-gc))) * uc;
        } else if (act_kind == 1) {
            yv = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
        } else {
            yv = (g / (1.0f + __expf(-g))) * u;
        }
        float y = (row_base + tid < n_ff) ? yv : 0.0f;
        hip_store_q8_1_warp(out_q8 + (size_t)n_tile, y, tid);
    }
}

extern "C" __global__ void rad_llm_qkv_b1_k(
    const uint8_t* __restrict__ wq,
    const uint8_t* __restrict__ wk,
    const uint8_t* __restrict__ wv,
    const q8_1_blk_hip* __restrict__ xq,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int n_q, int n_kv, int k_dim)
{
    int nt_q = (n_q + 7) >> 3;
    int nt_kv = (n_kv + 7) >> 3;
    int gid = blockIdx.x;
    const uint8_t* w;
    float* y;
    int n_out;
    int n_tile;
    if (gid < nt_q) {
        w = wq; y = q_out; n_out = n_q; n_tile = gid;
    } else if (gid < nt_q + nt_kv) {
        w = wk; y = k_out; n_out = n_kv; n_tile = gid - nt_q;
    } else {
        w = wv; y = v_out; n_out = n_kv; n_tile = gid - nt_q - nt_kv;
    }
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nblk = k_dim >> 5;
    int r0 = n_tile * 8 + wid * 2;
    int r1 = r0 + 1;
    __shared__ q8_1_blk_hip smx[256];
    bool use_smx = (nblk <= 256);
    if (use_smx) {
        for (int b = tid; b < nblk; b += blockDim.x) smx[b] = xq[b];
    }
    __syncthreads();
    if (r0 >= n_out) return;
    int r1c = min(r1, n_out - 1);
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    const uint4* q0 = reinterpret_cast<const uint4*>(w + (size_t)r0 * rbytes);
    const __half* d0 = reinterpret_cast<const __half*>(w + (size_t)r0 * rbytes + (size_t)nblk * 16u);
    const uint4* q1 = reinterpret_cast<const uint4*>(w + (size_t)r1c * rbytes);
    const __half* d1 = reinterpret_cast<const __half*>(w + (size_t)r1c * rbytes + (size_t)nblk * 16u);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        q8_1_blk_hip xb = use_smx ? smx[b] : xq[b];
        acc0 += hip_dot_q4_soa_q8_1(q0[b], __half2float(d0[b]), xb);
        acc1 += hip_dot_q4_soa_q8_1(q1[b], __half2float(d1[b]), xb);
    }
    acc0 = w_warp_sum32(acc0);
    acc1 = w_warp_sum32(acc1);
    if (lane == 0) {
        y[r0] = acc0;
        if (r1 < n_out) y[r1] = acc1;
    }
}

int rad_llm_gemm_q2_0(hipStream_t s, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    if (b >= 16 && (k & 63) == 0 && (size_t)n * (size_t)k <= 160000000ULL) {
        __half* wh = hip_grow_lowbit_wh(s, (size_t)n * (size_t)k);
        if (wh != nullptr) {
            rad_llm_q2_0_dequant_f16_k<<<dim3(n), dim3(128), 0, s>>>(w, wh, n, k);
            return rad_gemm_f16_bias(s, wh, nullptr, x, y, n, k, b);
        }
    }
    rad_llm_gemm_q2_0_k<<<dim3((n + 7) / 8, b), dim3(128), 0, s>>>(w, x, y, n, k, b);
    return 0;
}
extern "C" __global__ void rad_llm_lfm_shortconv_par_k(
    const float* __restrict__ bcx, const float* __restrict__ conv_w,
    const float* __restrict__ state, float* __restrict__ out,
    int d_dim, int l_cache, int b)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = (blockIdx.y * blockDim.y + threadIdx.y) * 4;
    if (c >= d_dim || t0 >= b) return;
    int slen = l_cache > 1 ? (l_cache - 1) : 0;
    size_t d = (size_t)d_dim;
    size_t d3 = d * 3u;
    const float* wc = conv_w + (size_t)c * (size_t)l_cache;
    const float* sc = state + (size_t)c * (size_t)slen;
    float w[16];
    for (int k = 0; k < l_cache; ++k) w[k] = wc[k];
    float hist[16];
    for (int k = 0; k < slen; ++k) {
        int ts = t0 - slen + k;
        if (ts < 0) hist[k] = sc[slen + ts];
        else {
            const float* bts = bcx + (size_t)ts * d3;
            hist[k] = bts[c] * bts[d * 2u + (size_t)c];
        }
    }
    int t_lim = min(4, b - t0);
    for (int j = 0; j < t_lim; ++j) {
        int t = t0 + j;
        const float* bt = bcx + (size_t)t * d3;
        float u = bt[c] * bt[d * 2u + (size_t)c];
        float y = w[l_cache - 1] * u;
        for (int k = 0; k < slen; ++k) y = fmaf(w[k], hist[k], y);
        for (int k = 0; k < slen - 1; ++k) hist[k] = hist[k + 1];
        if (slen > 0) hist[slen - 1] = u;
        out[(size_t)t * d + (size_t)c] = bt[d + (size_t)c] * y;
    }
}

extern "C" __global__ void rad_llm_lfm_shortconv_state_k(
    const float* __restrict__ bcx, float* __restrict__ state,
    int d_dim, int l_cache, int b)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d_dim) return;
    int slen = l_cache > 1 ? (l_cache - 1) : 0;
    if (slen <= 0) return;
    size_t d = (size_t)d_dim;
    size_t d3 = d * 3u;
    float* sc = state + (size_t)c * (size_t)slen;
    float nxt[16];
    for (int k = 0; k < slen; ++k) {
        int ts = b - slen + k;
        if (ts < 0) nxt[k] = sc[slen + ts];
        else {
            const float* bts = bcx + (size_t)ts * d3;
            nxt[k] = bts[c] * bts[d * 2u + (size_t)c];
        }
    }
    for (int k = 0; k < slen; ++k) sc[k] = nxt[k];
}

int rad_llm_lfm_shortconv(hipStream_t s, const float* bcx, const float* conv_w, float* state, float* out, void* out_q8, int d_dim, int l_cache, int b, int write_q8) {
    if (b >= 16 && l_cache <= 16) {
        rad_llm_lfm_shortconv_par_k<<<dim3((d_dim + 63) / 64, (b + 15) / 16), dim3(64, 4), 0, s>>>(bcx, conv_w, state, out, d_dim, l_cache, b);
        rad_llm_lfm_shortconv_state_k<<<dim3((d_dim + 255) / 256), dim3(256), 0, s>>>(bcx, state, d_dim, l_cache, b);
        return 0;
    }
    int do_q8 = (write_q8 != 0 && b == 1 && out_q8 != nullptr && (d_dim & 31) == 0) ? 1 : 0;
    rad_llm_lfm_shortconv_k<<<dim3((d_dim + 255) / 256), dim3(256), 0, s>>>(
        bcx, conv_w, state, out, reinterpret_cast<q8_1_blk_hip*>(out_q8), d_dim, l_cache, b, do_q8);
    return 0;
}
extern "C" __global__ void rad_llm_elem_gate_mul_q8_k(const float* __restrict__ attn_out, const float* __restrict__ gate, q8_1_blk_hip* __restrict__ out_q8, int n, int b_cnt);
extern "C" __global__ __launch_bounds__(256, 4) void rad_llm_elem_gate_mul_fp8_k(float* __restrict__ attn_out, const float* __restrict__ gate, uint8_t* __restrict__ out_fp8, float* __restrict__ out_sx, int n, int b_cnt, int strided_dh, int write_f32);
int rad_llm_head_gate_mul(hipStream_t s, float* attn_out, const float* gate_logits, void* out_q8, int n_head, int dh, int b, int write_q8) {
    if (attn_out != nullptr) rad_rocm_invalidate_xi8(attn_out);
    if ((write_q8 == 2 || write_q8 == 3) && out_q8 != nullptr && ((n_head * dh) & 31) == 0) {
        int n = n_head * dh;
        rad_rocm_invalidate_xi8(out_q8);
        if (write_q8 == 3 && b >= 9 && b <= 64 && (n & 63) == 0) {
            uint8_t* fp8_buf = nullptr;
            float* sx_buf = nullptr;
            if (rad_rocm_try_prep_cap_fp8_buf(s, out_q8, n, b, &fp8_buf, &sx_buf)) {
                rad_llm_elem_gate_mul_fp8_k<<<dim3(b), dim3(256), 0, s>>>(attn_out, gate_logits, fp8_buf, sx_buf, n, b, 0, 0);
                return 0;
            }
        }
        rad_llm_elem_gate_mul_q8_k<<<dim3(((n >> 2) + 255) / 256, b), dim3(256), 0, s>>>(
            attn_out, gate_logits, reinterpret_cast<q8_1_blk_hip*>(out_q8), n, b);
        return 0;
    }
    if (write_q8 == 4 && b >= 65 && ((n_head * dh) & 63) == 0 && (dh & 3) == 0) {
        uint8_t* fp8_buf = nullptr;
        float* sx_buf = nullptr;
        if (rad_rocm_try_prep_fp8_buf(s, attn_out, n_head * dh, b, &fp8_buf, &sx_buf)) {
            rad_llm_head_gate_mul_fp8_k<<<dim3(b), dim3(256), 0, s>>>(attn_out, gate_logits, fp8_buf, sx_buf, n_head, dh, b, 0);
            return 0;
        }
    }
    size_t total = (size_t)b * (size_t)n_head * (size_t)dh;
    int do_q8 = (write_q8 == 1 && b == 1 && out_q8 != nullptr && ((n_head * dh) & 31) == 0) ? 1 : 0;
    rad_llm_head_gate_mul_k<<<dim3((unsigned int)((total + 255u) / 256u)), dim3(256), 0, s>>>(
        attn_out, gate_logits, reinterpret_cast<q8_1_blk_hip*>(out_q8), n_head, dh, b, do_q8);
    return 0;
}
int rad_llm_post_res_rmsnorm_q8(hipStream_t s, float* cur, const float* delta, const float* post_w, const float* norm_w, float* norm_out, void* q8_out, int n, int b, float eps, float weight_offset, int write_q8) {
    int do_q8 = ((write_q8 & 1) != 0 && q8_out != nullptr && (n & 31) == 0) ? 1 : 0;
    int post_mode = (post_w != nullptr) ? (((write_q8 & 2) != 0) ? 2 : 1) : 0;
    if (norm_out != nullptr) rad_rocm_invalidate_xi8(norm_out);
    if (cur != nullptr) rad_rocm_invalidate_xi8(cur);
    if (do_q8) rad_rocm_invalidate_xi8(q8_out);
    if ((write_q8 & 4) != 0 && !do_q8 && b >= 9 && (n & 63) == 0 && n <= 8192 && norm_out != nullptr) {
        uint8_t* fp8_buf = nullptr;
        float* sx_buf = nullptr;
        int ok = (b <= 64) ? rad_rocm_try_prep_cap_fp8_buf(s, norm_out, n, b, &fp8_buf, &sx_buf)
                           : rad_rocm_try_prep_fp8_buf(s, norm_out, n, b, &fp8_buf, &sx_buf);
        if (ok) {
            int write_f32 = ((write_q8 & 8) != 0) ? 0 : 1;
            rad_llm_post_res_rmsnorm_fp8_k<<<dim3(b), dim3(256), 0, s>>>(
                cur, delta ? delta : cur, post_w ? post_w : norm_w, norm_w, norm_out, fp8_buf, sx_buf,
                n, b, eps, weight_offset, delta != nullptr ? 1 : 0, post_mode, write_f32);
            return 0;
        }
    }
    rad_llm_post_res_rmsnorm_q8_k<<<dim3(b), dim3(256), 0, s>>>(cur, delta ? delta : cur, post_w ? post_w : norm_w, norm_w, norm_out, reinterpret_cast<q8_1_blk_hip*>(q8_out), n, b, eps, weight_offset, delta != nullptr ? 1 : 0, post_mode, do_q8);
    return 0;
}
int rad_llm_gu_act_q8_b1(hipStream_t s, const uint8_t* w_gate, const uint8_t* w_up, const void* xq, void* out_q8, int n_ff, int k_dim, int act_kind) {
    rad_rocm_invalidate_xi8(out_q8);
    rad_llm_gu_act_q8_b1_k<<<dim3((n_ff + 31) / 32), dim3(256), 0, s>>>(
        w_gate, w_up, reinterpret_cast<const q8_1_blk_hip*>(xq), reinterpret_cast<q8_1_blk_hip*>(out_q8), n_ff, k_dim, act_kind);
    return 0;
}
extern "C" __global__ void rad_llm_gu_act_q2_0_b1_k(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const float* __restrict__ x, float* __restrict__ out,
    int n_ff, int k_dim, int act_kind)
{
    int sg = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 8 + sg * 2;
    if (row0 >= n_ff) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < n_ff);
    int nblk = k_dim >> 6;
    size_t rbytes = (size_t)nblk * 18u;
    const uint8_t* wgr0 = wg + (size_t)row0 * rbytes;
    const uint8_t* wur0 = wu + (size_t)row0 * rbytes;
    const uint8_t* wgr1 = wg + (size_t)(has1 ? row1 : row0) * rbytes;
    const uint8_t* wur1 = wu + (size_t)(has1 ? row1 : row0) * rbytes;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    int sub = lane & 3;
    int bi0 = lane >> 2;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (int bi = bi0; bi < nblk; bi += 8) {
        const float4* xb = x4 + (size_t)bi * 16u + (size_t)sub * 4u;
        float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
        float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        size_t bo = (size_t)bi * 18u;
        ag0 += hip_q2_sub_dot(wgr0 + bo, sub, x0, x1, x2, x3, xsum);
        au0 += hip_q2_sub_dot(wur0 + bo, sub, x0, x1, x2, x3, xsum);
        if (has1) {
            ag1 += hip_q2_sub_dot(wgr1 + bo, sub, x0, x1, x2, x3, xsum);
            au1 += hip_q2_sub_dot(wur1 + bo, sub, x0, x1, x2, x3, xsum);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        ag0 += __shfl_xor(ag0, off, 32);
        au0 += __shfl_xor(au0, off, 32);
        ag1 += __shfl_xor(ag1, off, 32);
        au1 += __shfl_xor(au1, off, 32);
    }
    if (lane == 0) {
        float act0 = (act_kind == 1)
            ? (0.5f * ag0 * (1.0f + tanhf(0.7978845608f * (ag0 + 0.044715f * ag0 * ag0 * ag0))))
            : (ag0 / (1.0f + expf(-ag0)));
        out[row0] = act0 * au0;
        if (has1) {
            float act1 = (act_kind == 1)
                ? (0.5f * ag1 * (1.0f + tanhf(0.7978845608f * (ag1 + 0.044715f * ag1 * ag1 * ag1))))
                : (ag1 / (1.0f + expf(-ag1)));
            out[row1] = act1 * au1;
        }
    }
}

extern "C" __global__ void rad_llm_qkv_q2_0_b1_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const float* __restrict__ x, float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    int n_q, int n_kv, int k_dim)
{
    int nt_q = (n_q + 7) >> 3;
    int nt_kv = (n_kv + 7) >> 3;
    int gid = blockIdx.x;
    const uint8_t* w;
    float* y;
    int n_out;
    int tile;
    if (gid < nt_q) {
        w = wq; y = q_out; n_out = n_q; tile = gid;
    } else if (gid < nt_q + nt_kv) {
        w = wk; y = k_out; n_out = n_kv; tile = gid - nt_q;
    } else {
        w = wv; y = v_out; n_out = n_kv; tile = gid - nt_q - nt_kv;
    }
    int sg = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = tile * 8 + sg * 2;
    if (row0 >= n_out) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < n_out);
    int nblk = k_dim >> 6;
    size_t rbytes = (size_t)nblk * 18u;
    const uint8_t* wr0 = w + (size_t)row0 * rbytes;
    const uint8_t* wr1 = w + (size_t)(has1 ? row1 : row0) * rbytes;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    int sub = lane & 3;
    int bi0 = lane >> 2;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int bi = bi0; bi < nblk; bi += 8) {
        const float4* xb = x4 + (size_t)bi * 16u + (size_t)sub * 4u;
        float4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
        float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        acc0 += hip_q2_sub_dot(wr0 + (size_t)bi * 18u, sub, x0, x1, x2, x3, xsum);
        if (has1) acc1 += hip_q2_sub_dot(wr1 + (size_t)bi * 18u, sub, x0, x1, x2, x3, xsum);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor(acc0, off, 32);
        acc1 += __shfl_xor(acc1, off, 32);
    }
    if (lane == 0) {
        y[row0] = acc0;
        if (has1) y[row1] = acc1;
    }
}

int rad_llm_qkv_b1(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q_out, float* k_out, float* v_out, int n_q, int n_kv, int k_dim) {
    unsigned int total_tiles = (unsigned int)((n_q + 7) / 8 + 2 * ((n_kv + 7) / 8));
    rad_llm_qkv_b1_k<<<dim3(total_tiles), dim3(128), 0, s>>>(
        wq, wk, wv, reinterpret_cast<const q8_1_blk_hip*>(xq), q_out, k_out, v_out, n_q, n_kv, k_dim);
    return 0;
}
int rad_llm_gu_act_q2_0_b1(hipStream_t s, const uint8_t* w_gate, const uint8_t* w_up, const float* x, float* out, int n_ff, int k_dim, int act_kind) {
    rad_llm_gu_act_q2_0_b1_k<<<dim3((n_ff + 7) / 8), dim3(128), 0, s>>>(w_gate, w_up, x, out, n_ff, k_dim, act_kind);
    return 0;
}
int rad_llm_qkv_q2_0_b1(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const float* x, float* q_out, float* k_out, float* v_out, int n_q, int n_kv, int k_dim) {
    unsigned int total_tiles = (unsigned int)((n_q + 7) / 8 + (wv ? 2 : 1) * ((n_kv + 7) / 8));
    rad_llm_qkv_q2_0_b1_k<<<dim3(total_tiles), dim3(128), 0, s>>>(wq, wk, wv ? wv : wk, x, q_out, k_out, v_out ? v_out : k_out, n_q, n_kv, k_dim);
    return 0;
}

extern "C" __global__ void rad_llm_fwht_k(
    const float* __restrict__ x, const float* __restrict__ signs, float* __restrict__ y,
    int dim, int b_cnt, int block_size, int inverse, int perm_hd, int perm_nk, int perm_rep)
{
    int blk_idx = blockIdx.x;
    int t = blockIdx.y;
    int col0 = blk_idx * block_size;
    if (col0 >= dim || t >= b_cnt) return;
    __shared__ float sm[1024];
    const float* xt = x + (size_t)t * (size_t)dim;
    float* yt = y + (size_t)t * (size_t)dim;
    int tid = threadIdx.x;
    int lane = tid & 31;
    if (block_size == 1024) {
        int base_i = tid * 4;
        float4 v;
        if (perm_rep > 1 && inverse != 1) {
            int col = col0 + base_i;
            int head_g = col / perm_hd;
            int d = col - head_g * perm_hd;
            int hk = head_g / perm_rep;
            int r = head_g - hk * perm_rep;
            int src_col = (r * perm_nk + hk) * perm_hd + d;
            v = *reinterpret_cast<const float4*>(xt + src_col);
        } else {
            v = *reinterpret_cast<const float4*>(xt + col0 + base_i);
        }
        if (inverse == 0 && signs != nullptr) {
            float4 sv = *reinterpret_cast<const float4*>(signs + col0 + base_i);
            v.x *= sv.x; v.y *= sv.y; v.z *= sv.z; v.w *= sv.w;
        }
        float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
        float4 u = make_float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        #pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            float px = __shfl_xor(u.x, m, 32);
            float py = __shfl_xor(u.y, m, 32);
            float pz = __shfl_xor(u.z, m, 32);
            float pw = __shfl_xor(u.w, m, 32);
            if ((lane & m) == 0) {
                u.x += px; u.y += py; u.z += pz; u.w += pw;
            } else {
                u.x = px - u.x; u.y = py - u.y; u.z = pz - u.z; u.w = pw - u.w;
            }
        }
        reinterpret_cast<float4*>(sm)[tid] = u;
        __syncthreads();
        if (tid < 128) {
            float inv_sq = 0.03125f;
            float u0 = sm[0 * 128 + tid], u1 = sm[1 * 128 + tid];
            float u2 = sm[2 * 128 + tid], u3 = sm[3 * 128 + tid];
            float u4 = sm[4 * 128 + tid], u5 = sm[5 * 128 + tid];
            float u6 = sm[6 * 128 + tid], u7 = sm[7 * 128 + tid];
            float t0 = u0 + u1, t1 = u0 - u1, t2 = u2 + u3, t3 = u2 - u3;
            float t4 = u4 + u5, t5 = u4 - u5, t6 = u6 + u7, t7 = u6 - u7;
            float s0 = t0 + t2, s1 = t1 + t3, s2 = t0 - t2, s3 = t1 - t3;
            float s4 = t4 + t6, s5 = t5 + t7, s6 = t4 - t6, s7 = t5 - t7;
            float r0 = (s0 + s4) * inv_sq, r1 = (s1 + s5) * inv_sq, r2 = (s2 + s6) * inv_sq, r3 = (s3 + s7) * inv_sq;
            float r4 = (s0 - s4) * inv_sq, r5 = (s1 - s5) * inv_sq, r6 = (s2 - s6) * inv_sq, r7 = (s3 - s7) * inv_sq;
            int c0 = col0 + tid;
            if (inverse != 0 && signs != nullptr) {
                r0 *= signs[c0 + 0 * 128]; r1 *= signs[c0 + 1 * 128];
                r2 *= signs[c0 + 2 * 128]; r3 *= signs[c0 + 3 * 128];
                r4 *= signs[c0 + 4 * 128]; r5 *= signs[c0 + 5 * 128];
                r6 *= signs[c0 + 6 * 128]; r7 *= signs[c0 + 7 * 128];
            }
            yt[c0 + 0 * 128] = r0; yt[c0 + 1 * 128] = r1;
            yt[c0 + 2 * 128] = r2; yt[c0 + 3 * 128] = r3;
            yt[c0 + 4 * 128] = r4; yt[c0 + 5 * 128] = r5;
            yt[c0 + 6 * 128] = r6; yt[c0 + 7 * 128] = r7;
        }
        return;
    }
    for (int i = tid; i < block_size; i += 256) {
        int col = col0 + i;
        int src_col = col;
        if (perm_rep > 1 && inverse != 1) {
            int head_g = col / perm_hd;
            int d = col - head_g * perm_hd;
            int hk = head_g / perm_rep;
            int r = head_g - hk * perm_rep;
            src_col = (r * perm_nk + hk) * perm_hd + d;
        }
        float v = xt[src_col];
        if (inverse == 0 && signs != nullptr) v *= signs[col];
        sm[i] = v;
    }
    __syncthreads();
    int half_bs = block_size >> 1;
    for (int step = 1; step < block_size; step <<= 1) {
        for (int p_idx = tid; p_idx < half_bs; p_idx += 256) {
            int b_id = p_idx / step;
            int rem = p_idx & (step - 1);
            int i0 = b_id * (step << 1) + rem;
            int i1 = i0 + step;
            float a = sm[i0];
            float b_v = sm[i1];
            sm[i0] = a + b_v;
            sm[i1] = a - b_v;
        }
        __syncthreads();
    }
    float inv_sq = rsqrtf((float)block_size);
    for (int i = tid; i < block_size; i += 256) {
        int col = col0 + i;
        float v = sm[i] * inv_sq;
        if (inverse != 0 && signs != nullptr) v *= signs[col];
        yt[col] = v;
    }
}

extern "C" __global__ void rad_llm_q_gate_split_k(
    const float* __restrict__ q_full, float* __restrict__ q_out, float* __restrict__ gate_out,
    int n_head, int dh, int b_cnt)
{
    int t = blockIdx.y;
    if (t >= b_cnt) return;
    if ((dh & 3) == 0) {
        int dh4 = dh >> 2;
        int tot4 = n_head * dh4;
        int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= tot4) return;
        int h = idx4 / dh4;
        int d4 = idx4 - h * dh4;
        size_t in_base4 = ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)(dh4 * 2) + (size_t)d4;
        size_t out_off4 = (size_t)t * (size_t)tot4 + (size_t)idx4;
        const float4* qf4 = reinterpret_cast<const float4*>(q_full);
        reinterpret_cast<float4*>(q_out)[out_off4] = qf4[in_base4];
        if (gate_out != nullptr) {
            reinterpret_cast<float4*>(gate_out)[out_off4] = qf4[in_base4 + (size_t)dh4];
        }
        return;
    }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = n_head * dh;
    if (idx >= tot) return;
    int h = idx / dh;
    int d = idx - h * dh;
    size_t in_base = ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)(dh * 2) + (size_t)d;
    size_t out_off = (size_t)t * (size_t)tot + (size_t)idx;
    q_out[out_off] = q_full[in_base];
    if (gate_out != nullptr) gate_out[out_off] = q_full[in_base + (size_t)dh];
}

}
template <int K_IT>
static __device__ __forceinline__ void rad_llm_elem_gate_mul_fp8_body(
    float4* __restrict__ a4, const float4* __restrict__ g4,
    int32_t* __restrict__ o32, float* __restrict__ out_sx,
    int t, int tid, int wid, int lane, int n4, int strided_dh, int write_f32, float* sm)
{
    float4 r[K_IT];
    float am = 0.0f;
#pragma unroll
    for (int k = 0; k < K_IT; ++k) {
        int i4 = tid + k * 256;
        if (i4 < n4) {
            float4 a = a4[i4];
            int gi4 = i4;
            if (strided_dh > 0) {
                int dh4 = strided_dh >> 2;
                int h = i4 / dh4;
                int d4 = i4 - h * dh4;
                gi4 = (h * 2 + 1) * dh4 + d4;
            }
            float4 g = g4[gi4];
            float4 ov = make_float4(
                a.x / (1.0f + __expf(-g.x)),
                a.y / (1.0f + __expf(-g.y)),
                a.z / (1.0f + __expf(-g.z)),
                a.w / (1.0f + __expf(-g.w)));
            if (write_f32) a4[i4] = ov;
            r[k] = ov;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    am = (lane < 8) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv_sc = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    if (tid == 0) out_sx[t] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
#pragma unroll
    for (int k = 0; k < K_IT; ++k) {
        int i4 = tid + k * 256;
        if (i4 < n4) {
            float4 ov = r[k];
            o32[i4] = rad_pack4_fp8(ov.x * inv_sc, ov.y * inv_sc, ov.z * inv_sc, ov.w * inv_sc);
        }
    }
}
extern "C" {

extern "C" __global__ __launch_bounds__(256, 4) void rad_llm_elem_gate_mul_fp8_k(
    float* __restrict__ attn_out, const float* __restrict__ gate,
    uint8_t* __restrict__ out_fp8, float* __restrict__ out_sx,
    int n, int b_cnt, int strided_dh, int write_f32)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n4 = n >> 2;
    float4* a4 = reinterpret_cast<float4*>(attn_out + (size_t)t * (size_t)n);
    const float4* g4 = reinterpret_cast<const float4*>(gate + (size_t)t * (strided_dh > 0 ? (size_t)(n * 2) : (size_t)n));
    int32_t* o32 = reinterpret_cast<int32_t*>(out_fp8 + (size_t)t * (size_t)n);
    __shared__ float sm[8];
    if (n <= 4096) {
        rad_llm_elem_gate_mul_fp8_body<4>(a4, g4, o32, out_sx, t, tid, wid, lane, n4, strided_dh, write_f32, sm);
        return;
    }
    if (n <= 8192) {
        rad_llm_elem_gate_mul_fp8_body<8>(a4, g4, o32, out_sx, t, tid, wid, lane, n4, strided_dh, write_f32, sm);
        return;
    }
    float am = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += 256) {
        float4 a = a4[i4];
        int gi4 = i4;
        if (strided_dh > 0) {
            int dh4 = strided_dh >> 2;
            int h = i4 / dh4;
            int d4 = i4 - h * dh4;
            gi4 = (h * 2 + 1) * dh4 + d4;
        }
        float4 g = g4[gi4];
        float4 ov = make_float4(
            a.x / (1.0f + __expf(-g.x)),
            a.y / (1.0f + __expf(-g.y)),
            a.z / (1.0f + __expf(-g.z)),
            a.w / (1.0f + __expf(-g.w)));
        if (write_f32) a4[i4] = ov;
        am = fmaxf(am, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    am = (lane < 8) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv_sc = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    if (tid == 0) out_sx[t] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
    for (int i4 = tid; i4 < n4; i4 += 256) {
        float4 ov = a4[i4];
        if (!write_f32) {
            int gi4 = i4;
            if (strided_dh > 0) {
                int dh4 = strided_dh >> 2;
                int h = i4 / dh4;
                int d4 = i4 - h * dh4;
                gi4 = (h * 2 + 1) * dh4 + d4;
            }
            float4 g = g4[gi4];
            ov = make_float4(
                ov.x / (1.0f + __expf(-g.x)),
                ov.y / (1.0f + __expf(-g.y)),
                ov.z / (1.0f + __expf(-g.z)),
                ov.w / (1.0f + __expf(-g.w)));
        }
        o32[i4] = rad_pack4_fp8(ov.x * inv_sc, ov.y * inv_sc, ov.z * inv_sc, ov.w * inv_sc);
    }
}

extern "C" __global__ void rad_llm_elem_gate_mul_q8_k(
    const float* __restrict__ attn_out, const float* __restrict__ gate,
    q8_1_blk_hip* __restrict__ out_q8, int n, int b_cnt)
{
    int tid = threadIdx.x;
    int lane = tid & 31;
    int t = blockIdx.y;
    int i4 = blockIdx.x * 256 + tid;
    int n4 = n >> 2;
    if (t >= b_cnt || i4 >= n4) return;
    size_t off = (size_t)t * (size_t)n4 + (size_t)i4;
    float4 a = reinterpret_cast<const float4*>(attn_out)[off];
    float4 g = reinterpret_cast<const float4*>(gate)[off];
    float4 o = make_float4(
        a.x / (1.0f + __expf(-g.x)),
        a.y / (1.0f + __expf(-g.y)),
        a.z / (1.0f + __expf(-g.z)),
        a.w / (1.0f + __expf(-g.w)));
    int grp_lane = lane & 7;
    float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(o.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(o.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(o.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(o.w * inv)));
    int qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor(qsum, 1, 32);
    qsum += __shfl_xor(qsum, 2, 32);
    qsum += __shfl_xor(qsum, 4, 32);
    int32_t pk = (int32_t)(((uint32_t)(uint8_t)(int8_t)q0) | (((uint32_t)(uint8_t)(int8_t)q1) << 8) | (((uint32_t)(uint8_t)(int8_t)q2) << 16) | (((uint32_t)(uint8_t)(int8_t)q3) << 24));
    size_t blk_idx = (size_t)t * (size_t)(n >> 5) + (size_t)(i4 >> 3);
    int32_t* dst = reinterpret_cast<int32_t*>(out_q8 + blk_idx);
    if (grp_lane == 0) {
        dst[0] = __float_as_int(d);
        dst[1] = qsum;
    }
    dst[2 + grp_lane] = pk;
}

extern "C" __global__ void rad_llm_elem_gate_mul_k(
    float* __restrict__ attn_out, const float* __restrict__ gate, int n, int b_cnt)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t = blockIdx.y;
    if (idx >= n || t >= b_cnt) return;
    size_t off = (size_t)t * (size_t)n + (size_t)idx;
    if (idx + 3 < n && (n & 3) == 0) {
        float4 a = *reinterpret_cast<const float4*>(attn_out + off);
        float4 g = *reinterpret_cast<const float4*>(gate + off);
        a.x /= (1.0f + __expf(-g.x));
        a.y /= (1.0f + __expf(-g.y));
        a.z /= (1.0f + __expf(-g.z));
        a.w /= (1.0f + __expf(-g.w));
        *reinterpret_cast<float4*>(attn_out + off) = a;
    } else {
        for (int k = 0; k < 4 && idx + k < n; ++k) attn_out[off + k] /= (1.0f + __expf(-gate[off + k]));
    }
}

extern "C" __global__ void rad_llm_gdn_conv_silu_k(
    const float* __restrict__ qkv, const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    float* __restrict__ qkv_out, int conv_dim, int d_conv, int b_cnt)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= conv_dim || t >= b_cnt) return;
    int hist = d_conv - 1;
    const float* cw = conv_w + (size_t)c * (size_t)d_conv;
    float acc = 0.0f;
    for (int tap = 0; tap < d_conv; ++tap) {
        int st = t - hist + tap;
        float v = (st < 0)
            ? conv_state[(size_t)(st + hist) * (size_t)conv_dim + (size_t)c]
            : qkv[(size_t)st * (size_t)conv_dim + (size_t)c];
        acc = fmaf(v, cw[tap], acc);
    }
    qkv_out[(size_t)t * (size_t)conv_dim + (size_t)c] = acc / (1.0f + expf(-acc));
}

extern "C" __global__ void rad_llm_gdn_conv_state_upd_k(
    const float* __restrict__ qkv, float* __restrict__ conv_state, int conv_dim, int d_conv, int b_cnt)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    int hist = d_conv - 1;
    float tmp[8];
    for (int tap = 0; tap < hist; ++tap) {
        int st = b_cnt - hist + tap;
        tmp[tap] = (st < 0)
            ? conv_state[(size_t)(st + hist) * (size_t)conv_dim + (size_t)c]
            : qkv[(size_t)st * (size_t)conv_dim + (size_t)c];
    }
    for (int tap = 0; tap < hist; ++tap) {
        conv_state[(size_t)tap * (size_t)conv_dim + (size_t)c] = tmp[tap];
    }
}

extern "C" __global__ void rad_llm_gdn_conv_silu_b1_k(
    const float* __restrict__ qkv, const float* __restrict__ conv_w, float* __restrict__ conv_state,
    float* __restrict__ qkv_out, int conv_dim, int d_conv)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    int hist = d_conv - 1;
    const float* cw = conv_w + (size_t)c * (size_t)d_conv;
    float acc = 0.0f;
    for (int tap = 0; tap < hist; ++tap) {
        float v = conv_state[(size_t)tap * (size_t)conv_dim + (size_t)c];
        acc = fmaf(v, cw[tap], acc);
        if (tap + 1 < hist) {
            conv_state[(size_t)tap * (size_t)conv_dim + (size_t)c] = conv_state[(size_t)(tap + 1) * (size_t)conv_dim + (size_t)c];
        }
    }
    float cur = qkv[c];
    acc = fmaf(cur, cw[hist], acc);
    if (hist > 0) conv_state[(size_t)(hist - 1) * (size_t)conv_dim + (size_t)c] = cur;
    qkv_out[c] = acc / (1.0f + expf(-acc));
}

extern "C" __global__ void rad_llm_gdn_recur_k(
    const float* __restrict__ qkv_conv, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt, float* __restrict__ ssm_state,
    float* __restrict__ out, int n_k_heads, int n_v_heads, int head_dim_arg, int b_cnt, float eps)
{
    bool state_f16 = (head_dim_arg < 0);
    int head_dim = state_f16 ? -head_dim_arg : head_dim_arg;
    int sg = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int hv = blockIdx.y;
    int row0 = (blockIdx.x * 4 + sg) * 4;
    if (hv >= n_v_heads || row0 >= head_dim) return;
    int r1 = min(row0 + 1, head_dim - 1);
    int r2 = min(row0 + 2, head_dim - 1);
    int r3 = min(row0 + 3, head_dim - 1);
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads; int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * head_dim;
    int v_dim = n_v_heads * head_dim;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = rsqrtf((float)head_dim);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    size_t h_off = (size_t)hv * (size_t)head_dim * (size_t)head_dim;
    auto ld4 = [&](size_t e_off) -> float4 {
        if (!state_f16) return reinterpret_cast<const float4*>(ssm_state + e_off)[lane];
        uint2 v = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(ssm_state) + e_off)[lane];
        const __half2* h = reinterpret_cast<const __half2*>(&v);
        float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };
    auto st4 = [&](size_t e_off, float4 v) {
        if (!state_f16) { reinterpret_cast<float4*>(ssm_state + e_off)[lane] = v; return; }
        uint2 u; __half2* h = reinterpret_cast<__half2*>(&u);
        h[0] = __float22half2_rn(make_float2(v.x, v.y));
        h[1] = __float22half2_rn(make_float2(v.z, v.w));
        reinterpret_cast<uint2*>(reinterpret_cast<__half*>(ssm_state) + e_off)[lane] = u;
    };
    float4 sr0 = ld4(h_off + (size_t)row0 * (size_t)head_dim);
    float4 sr1 = ld4(h_off + (size_t)r1 * (size_t)head_dim);
    float4 sr2 = ld4(h_off + (size_t)r2 * (size_t)head_dim);
    float4 sr3 = ld4(h_off + (size_t)r3 * (size_t)head_dim);
    for (int t = 0; t < b_cnt; ++t) {
        const float* qt = qkv_conv + (size_t)t * (size_t)conv_dim;
        const float4* qh4 = reinterpret_cast<const float4*>(qt + (size_t)hk * (size_t)head_dim);
        const float4* kh4 = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * (size_t)head_dim);
        const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * (size_t)head_dim;
        float4 qv = qh4[lane];
        float4 kv = kh4[lane];
        float qq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        float kk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        for (int off = 16; off > 0; off >>= 1) {
            qq += __shfl_xor(qq, off, 32);
            kk += __shfl_xor(kk, off, 32);
        }
        float inv_q = rsqrtf(qq + eps) * q_scale;
        float inv_k = rsqrtf(kk + eps);
        qv.x *= inv_q; qv.y *= inv_q; qv.z *= inv_q; qv.w *= inv_q;
        kv.x *= inv_k; kv.y *= inv_k; kv.z *= inv_k; kv.w *= inv_k;
        float a_in = alpha[(size_t)t * (size_t)n_v_heads + (size_t)hv] + dt_b;
        float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
        float decay = expf(sa * sp);
        float bv = 1.0f / (1.0f + expf(-beta[(size_t)t * (size_t)n_v_heads + (size_t)hv]));
        sr0.x *= decay; sr0.y *= decay; sr0.z *= decay; sr0.w *= decay;
        sr1.x *= decay; sr1.y *= decay; sr1.z *= decay; sr1.w *= decay;
        sr2.x *= decay; sr2.y *= decay; sr2.z *= decay; sr2.w *= decay;
        sr3.x *= decay; sr3.y *= decay; sr3.z *= decay; sr3.w *= decay;
        float km0 = sr0.x * kv.x + sr0.y * kv.y + sr0.z * kv.z + sr0.w * kv.w;
        float km1 = sr1.x * kv.x + sr1.y * kv.y + sr1.z * kv.z + sr1.w * kv.w;
        float km2 = sr2.x * kv.x + sr2.y * kv.y + sr2.z * kv.z + sr2.w * kv.w;
        float km3 = sr3.x * kv.x + sr3.y * kv.y + sr3.z * kv.z + sr3.w * kv.w;
        for (int off = 16; off > 0; off >>= 1) {
            km0 += __shfl_xor(km0, off, 32);
            km1 += __shfl_xor(km1, off, 32);
            km2 += __shfl_xor(km2, off, 32);
            km3 += __shfl_xor(km3, off, 32);
        }
        float4 v4 = (row0 + 3 < head_dim)
            ? *reinterpret_cast<const float4*>(vh + row0)
            : make_float4(vh[row0], vh[r1], vh[r2], vh[r3]);
        float d0 = (v4.x - km0) * bv, d1 = (v4.y - km1) * bv;
        float d2 = (v4.z - km2) * bv, d3 = (v4.w - km3) * bv;
        sr0.x = fmaf(kv.x, d0, sr0.x); sr0.y = fmaf(kv.y, d0, sr0.y); sr0.z = fmaf(kv.z, d0, sr0.z); sr0.w = fmaf(kv.w, d0, sr0.w);
        sr1.x = fmaf(kv.x, d1, sr1.x); sr1.y = fmaf(kv.y, d1, sr1.y); sr1.z = fmaf(kv.z, d1, sr1.z); sr1.w = fmaf(kv.w, d1, sr1.w);
        sr2.x = fmaf(kv.x, d2, sr2.x); sr2.y = fmaf(kv.y, d2, sr2.y); sr2.z = fmaf(kv.z, d2, sr2.z); sr2.w = fmaf(kv.w, d2, sr2.w);
        sr3.x = fmaf(kv.x, d3, sr3.x); sr3.y = fmaf(kv.y, d3, sr3.y); sr3.z = fmaf(kv.z, d3, sr3.z); sr3.w = fmaf(kv.w, d3, sr3.w);
        float y0 = sr0.x * qv.x + sr0.y * qv.y + sr0.z * qv.z + sr0.w * qv.w;
        float y1 = sr1.x * qv.x + sr1.y * qv.y + sr1.z * qv.z + sr1.w * qv.w;
        float y2 = sr2.x * qv.x + sr2.y * qv.y + sr2.z * qv.z + sr2.w * qv.w;
        float y3 = sr3.x * qv.x + sr3.y * qv.y + sr3.z * qv.z + sr3.w * qv.w;
        for (int off = 16; off > 0; off >>= 1) {
            y0 += __shfl_xor(y0, off, 32);
            y1 += __shfl_xor(y1, off, 32);
            y2 += __shfl_xor(y2, off, 32);
            y3 += __shfl_xor(y3, off, 32);
        }
        if (lane == 0) {
            size_t ob = ((size_t)t * (size_t)n_v_heads + (size_t)hv) * (size_t)head_dim + (size_t)row0;
            if (row0 + 3 < head_dim) *reinterpret_cast<float4*>(out + ob) = make_float4(y0, y1, y2, y3);
            else { out[ob] = y0; if (row0 + 1 < head_dim) out[ob + 1] = y1; if (row0 + 2 < head_dim) out[ob + 2] = y2; }
        }
    }
    st4(h_off + (size_t)row0 * (size_t)head_dim, sr0);
    if (row0 + 1 < head_dim) st4(h_off + (size_t)r1 * (size_t)head_dim, sr1);
    if (row0 + 2 < head_dim) st4(h_off + (size_t)r2 * (size_t)head_dim, sr2);
    if (row0 + 3 < head_dim) st4(h_off + (size_t)r3 * (size_t)head_dim, sr3);
}

extern "C" __global__ __launch_bounds__(256, 4) void rad_llm_gdn_norm_gate_k(float* __restrict__ out, const float* __restrict__ z, const float* __restrict__ ssm_norm, int n_v_heads, int head_dim, int b_cnt, float eps) {
    int hv = blockIdx.x * 8 + (threadIdx.x >> 5);
    int t = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (hv >= n_v_heads || t >= b_cnt) return;
    size_t base = ((size_t)t * (size_t)n_v_heads + (size_t)hv) * (size_t)head_dim;
    float4* o4 = reinterpret_cast<float4*>(out + base);
    float4 yv = o4[lane], zv = reinterpret_cast<const float4*>(z + base)[lane], wv = reinterpret_cast<const float4*>(ssm_norm)[lane];
    float ss = yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    float inv = rsqrtf(ss / (float)head_dim + fabsf(eps));
    float m0 = (eps < 0.0f) ? 1.0f : zv.x, m1 = (eps < 0.0f) ? 1.0f : zv.y, m2 = (eps < 0.0f) ? 1.0f : zv.z, m3 = (eps < 0.0f) ? 1.0f : zv.w;
    o4[lane] = make_float4(yv.x * inv * wv.x * (m0 / (1.0f + __expf(-zv.x))), yv.y * inv * wv.y * (m1 / (1.0f + __expf(-zv.y))), yv.z * inv * wv.z * (m2 / (1.0f + __expf(-zv.z))), yv.w * inv * wv.w * (m3 / (1.0f + __expf(-zv.w))));
}

extern "C" __global__ __launch_bounds__(256, 4) void rad_llm_gdn_norm_gate_fp8_k(
    float* __restrict__ out, const float* __restrict__ z, const float* __restrict__ ssm_norm,
    uint8_t* __restrict__ out_fp8, float* __restrict__ out_sx,
    int n_v_heads, int b_cnt, float eps, int skip_f32_out)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float4 wv = reinterpret_cast<const float4*>(ssm_norm)[lane];
    size_t row_base = (size_t)t * (size_t)n_v_heads * 128u;
    __shared__ float sm[8];
    auto proc_head = [&](int hv, float& am_ref, bool write_f32) -> float4 {
        size_t base = row_base + (size_t)hv * 128u;
        float4* o4 = reinterpret_cast<float4*>(out + base);
        float4 yv = o4[lane];
        float4 zv = reinterpret_cast<const float4*>(z + base)[lane];
        float ss = yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + fabsf(eps));
        float m0 = (eps < 0.0f) ? 1.0f : zv.x, m1 = (eps < 0.0f) ? 1.0f : zv.y, m2 = (eps < 0.0f) ? 1.0f : zv.z, m3 = (eps < 0.0f) ? 1.0f : zv.w;
        float4 ov = make_float4(
            yv.x * inv * wv.x * (m0 / (1.0f + __expf(-zv.x))),
            yv.y * inv * wv.y * (m1 / (1.0f + __expf(-zv.y))),
            yv.z * inv * wv.z * (m2 / (1.0f + __expf(-zv.z))),
            yv.w * inv * wv.w * (m3 / (1.0f + __expf(-zv.w))));
        if (write_f32) o4[lane] = ov;
        am_ref = fmaxf(am_ref, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
        return ov;
    };
    if (n_v_heads == 32) {
        float am = 0.0f;
        bool wf = (skip_f32_out == 0);
        float4 r0 = proc_head(wid, am, wf);
        float4 r1 = proc_head(8 + wid, am, wf);
        float4 r2 = proc_head(16 + wid, am, wf);
        float4 r3 = proc_head(24 + wid, am, wf);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        if (lane == 0) sm[wid] = am;
        __syncthreads();
        am = (lane < 8) ? sm[lane] : 0.0f;
        am = fmaxf(am, __shfl_xor(am, 4, 32));
        am = fmaxf(am, __shfl_xor(am, 2, 32));
        am = fmaxf(am, __shfl_xor(am, 1, 32));
        am = __shfl(am, 0, 32);
        float inv_sc = (am > 1e-12f) ? (240.0f / am) : 0.0f;
        if (tid == 0) out_sx[t] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
        reinterpret_cast<int32_t*>(out_fp8 + row_base + (size_t)(wid) * 128u)[lane] = rad_pack4_fp8(r0.x * inv_sc, r0.y * inv_sc, r0.z * inv_sc, r0.w * inv_sc);
        reinterpret_cast<int32_t*>(out_fp8 + row_base + (size_t)(8 + wid) * 128u)[lane] = rad_pack4_fp8(r1.x * inv_sc, r1.y * inv_sc, r1.z * inv_sc, r1.w * inv_sc);
        reinterpret_cast<int32_t*>(out_fp8 + row_base + (size_t)(16 + wid) * 128u)[lane] = rad_pack4_fp8(r2.x * inv_sc, r2.y * inv_sc, r2.z * inv_sc, r2.w * inv_sc);
        reinterpret_cast<int32_t*>(out_fp8 + row_base + (size_t)(24 + wid) * 128u)[lane] = rad_pack4_fp8(r3.x * inv_sc, r3.y * inv_sc, r3.z * inv_sc, r3.w * inv_sc);
        return;
    }
    float am = 0.0f;
    int n_iters = (n_v_heads + 7) >> 3;
    for (int it = 0; it < n_iters; ++it) {
        int hv = it * 8 + wid;
        if (hv < n_v_heads) (void)proc_head(hv, am, true);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    am = (lane < 8) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv_sc = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    if (tid == 0) out_sx[t] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
    for (int it = 0; it < n_iters; ++it) {
        int hv = it * 8 + wid;
        if (hv < n_v_heads) {
            size_t base = row_base + (size_t)hv * 128u;
            float4 ov = reinterpret_cast<const float4*>(out + base)[lane];
            reinterpret_cast<int32_t*>(out_fp8 + base)[lane] =
                rad_pack4_fp8(ov.x * inv_sc, ov.y * inv_sc, ov.z * inv_sc, ov.w * inv_sc);
        }
    }
}

extern "C" int rad_rocm_try_prep_fp8_buf(hipStream_t s, const void* tag, int k, int B, uint8_t** out_fp8, float** out_sx);
extern "C" int rad_rocm_try_prep_cap_fp8_buf(hipStream_t s, const void* tag, int k, int B, uint8_t** out_fp8, float** out_sx);

int rad_llm_fwht(hipStream_t s, const float* x, const float* signs, float* y, int dim, int b, int block_size, int inverse, int perm_hd, int perm_nk, int perm_rep) {
    rad_rocm_invalidate_xi8(y);
    rad_llm_fwht_k<<<dim3(dim / block_size, b), dim3(256), 0, s>>>(x, signs, y, dim, b, block_size, inverse, perm_hd, perm_nk, perm_rep); return 0;
}
int rad_llm_q_gate_split(hipStream_t s, const float* q_full, float* q_out, float* gate_out, int n_head, int dh, int b) {
    int n_work = ((dh & 3) == 0) ? (n_head * (dh >> 2)) : (n_head * dh);
    rad_llm_q_gate_split_k<<<dim3((n_work + 255) / 256, b), dim3(256), 0, s>>>(q_full, q_out, gate_out, n_head, dh, b); return 0;
}
int rad_llm_elem_gate_mul(hipStream_t s, float* attn_out, const float* gate, int n, int b) {
    int skip_f32 = (b < 0) ? 1 : 0;
    int abs_b = (b < 0) ? -b : b;
    int strided_dh = (n < 0) ? 256 : 0;
    int abs_n = (n < 0) ? -n : n;
    if (strided_dh > 0) skip_f32 = 1;
    uint8_t* fp8_buf = nullptr;
    float* sx_buf = nullptr;
    if ((abs_b >= 65 || (!skip_f32 && abs_b >= 9 && abs_b <= 64)) && (abs_n & 63) == 0) {
        int ok = (abs_b <= 64) ? rad_rocm_try_prep_cap_fp8_buf(s, attn_out, abs_n, abs_b, &fp8_buf, &sx_buf)
                               : rad_rocm_try_prep_fp8_buf(s, attn_out, abs_n, abs_b, &fp8_buf, &sx_buf);
        if (ok) {
            rad_llm_elem_gate_mul_fp8_k<<<dim3(abs_b), dim3(256), 0, s>>>(attn_out, gate, fp8_buf, sx_buf, abs_n, abs_b, strided_dh, skip_f32 ? 0 : 1);
            return 0;
        }
    }
    rad_rocm_invalidate_xi8(attn_out);
    if (strided_dh > 0) return 1;
    rad_llm_elem_gate_mul_k<<<dim3((abs_n + 1023) / 1024, abs_b), dim3(256), 0, s>>>(attn_out, gate, abs_n, abs_b); return 0;
}
extern "C" int rad_rocm_gdn_conv_silu_d4_tile16(hipStream_t s, const float* qkv, const float* conv_w, const float* conv_state, float* qkv_out, int conv_dim, int b);
int rad_llm_gdn_conv_silu(hipStream_t s, const float* qkv, const float* conv_w, float* conv_state, float* qkv_out, int conv_dim, int d_conv, int b) {
    if (b == 1) { rad_llm_gdn_conv_silu_b1_k<<<dim3((conv_dim + 255) / 256), dim3(256), 0, s>>>(qkv, conv_w, conv_state, qkv_out, conv_dim, d_conv); return 0; }
    if (d_conv == 4 && b >= 32) rad_rocm_gdn_conv_silu_d4_tile16(s, qkv, conv_w, conv_state, qkv_out, conv_dim, b);
    else rad_llm_gdn_conv_silu_k<<<dim3((conv_dim + 255) / 256, b), dim3(256), 0, s>>>(qkv, conv_w, conv_state, qkv_out, conv_dim, d_conv, b);
    rad_llm_gdn_conv_state_upd_k<<<dim3((conv_dim + 255) / 256), dim3(256), 0, s>>>(qkv, conv_state, conv_dim, d_conv, b); return 0;
}
extern "C" int rad_rocm_gdn_recur_chunk32(hipStream_t s, const float* qkv_conv, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, float* ssm_state, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps);
extern "C" int rad_rocm_gdn_recur_norm_gate_b1_128(hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* ssm_state, float* out, int n_k_heads, int n_v_heads, float eps);
extern "C" int rad_rocm_gdn_state_f16_flag();
int rad_llm_gdn_recur_norm_gate(hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* ssm_state, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps) {
    int want_skip_f32 = 0;
    if (n_v_heads < 0) { n_v_heads = -n_v_heads; want_skip_f32 = 1; }
    if (b == 1 && head_dim == 128) { rad_rocm_gdn_recur_norm_gate_b1_128(s, qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, out, n_k_heads, n_v_heads, eps); return 0; }
    int hd_arg = (head_dim == 128 && rad_rocm_gdn_state_f16_flag()) ? -128 : head_dim;
    if (!rad_rocm_gdn_recur_chunk32(s, qkv_conv, alpha, beta, ssm_a, ssm_dt, ssm_state, out, n_k_heads, n_v_heads, head_dim, b, eps)) rad_llm_gdn_recur_k<<<dim3((head_dim + 15) / 16, n_v_heads), dim3(128), 0, s>>>(qkv_conv, alpha, beta, ssm_a, ssm_dt, ssm_state, out, n_k_heads, n_v_heads, hd_arg, b, fabsf(eps));
    uint8_t* fp8_buf = nullptr;
    float* sx_buf = nullptr;
    if (b >= 32 && head_dim == 128 && n_v_heads > 0 && n_v_heads <= 32 && rad_rocm_try_prep_fp8_buf(s, out, n_v_heads * 128, b, &fp8_buf, &sx_buf)) {
        int skip_f32 = (want_skip_f32 && b >= 256 && n_v_heads == 32) ? 1 : 0;
        rad_llm_gdn_norm_gate_fp8_k<<<dim3(b), dim3(256), 0, s>>>(out, z, ssm_norm, fp8_buf, sx_buf, n_v_heads, b, eps, skip_f32);
        return 0;
    }
    rad_rocm_invalidate_xi8(out);
    rad_llm_gdn_norm_gate_k<<<dim3((n_v_heads + 7) / 8, b), dim3(256), 0, s>>>(out, z, ssm_norm, n_v_heads, head_dim, b, eps); return 0;
}
}
