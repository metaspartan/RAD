#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static __device__ __constant__ float TQ3_C[8] = {
    -2.15194f, -1.34391f, -0.75601f, -0.24509f,
     0.24509f,  0.75601f,  1.34391f,  2.15194f
};

static __device__ __constant__ float TQ4_C[16] = {
    -2.73259f, -2.06902f, -1.61805f, -1.25615f,
    -0.94234f, -0.65676f, -0.38805f, -0.12840f,
     0.12840f,  0.38805f,  0.65676f,  0.94234f,
     1.25615f,  1.61805f,  2.06902f,  2.73259f
};

static __device__ __forceinline__ float tq_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float tq_sign(int d, uint32_t seed) {
    uint32_t h = (uint32_t)d * 0x9e3779b1u ^ seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

template <int DL>
static __device__ __forceinline__ void tq_fwht_warp(float v[DL], int lane, float inv_sqrt_d) {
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

static __device__ __forceinline__ int tq3_quant(float x) {
    if (x < 0.0f) {
        if (x < -1.04996f) return (x < -1.74792f) ? 0 : 1;
        return (x < -0.50055f) ? 2 : 3;
    }
    if (x < 1.04996f) return (x < 0.50055f) ? 4 : 5;
    return (x < 1.74792f) ? 6 : 7;
}

static __device__ __forceinline__ int tq4_quant(float x) {
    if (x < 0.0f) {
        if (x < -1.09925f) {
            if (x < -1.84354f) return (x < -2.40080f) ? 0 : 1;
            return (x < -1.43710f) ? 2 : 3;
        }
        if (x < -0.52240f) return (x < -0.79955f) ? 4 : 5;
        return (x < -0.25822f) ? 6 : 7;
    }
    if (x < 1.09925f) {
        if (x < 0.52240f) return (x < 0.25822f) ? 8 : 9;
        return (x < 0.79955f) ? 10 : 11;
    }
    if (x < 1.84354f) return (x < 1.43710f) ? 12 : 13;
    return (x < 2.40080f) ? 14 : 15;
}

static __host__ __device__ __forceinline__ int tq_k_words(int dh, int bits) {
    return 1 + (dh >> 5) * (bits + 1);
}

static __host__ __device__ __forceinline__ int tq_v_words(int dh, int bits) {
    return 1 + (dh >> 5) * bits;
}

template <int DL, int BITS>
__global__ void rad_llm_tq_store_kv_k(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint32_t* __restrict__ k_tq,
    uint32_t* __restrict__ v_tq,
    const int* __restrict__ d_kv_pos,
    int b_cnt, int n_head_kv, int dh
) {
    int kh = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (kh >= n_head_kv || t >= b_cnt) return;
    int pos = d_kv_pos[t];
    float inv_sqrt_d = rsqrtf((float)dh);
    size_t in_off = ((size_t)t * n_head_kv + kh) * dh;
    int kw = tq_k_words(dh, BITS);
    int vw = tq_v_words(dh, BITS);
    uint32_t* kdst = k_tq + ((size_t)pos * n_head_kv + kh) * kw;
    uint32_t* vdst = v_tq + ((size_t)pos * n_head_kv + kh) * vw;

    float kv[DL];
    float ss_k = 0.0f;
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        float x = k_in[in_off + d];
        ss_k = fmaf(x, x, ss_k);
        kv[i] = x * tq_sign(d, 0x51a7c3d9u);
    }
    float norm_k = sqrtf(tq_warp_sum(ss_k));
    float sig_k = norm_k * inv_sqrt_d;
    float inv_sig_k = (sig_k > 1e-8f) ? (1.0f / sig_k) : 0.0f;
    tq_fwht_warp<DL>(kv, lane, inv_sqrt_d);

    float rv[DL];
    float ss_r = 0.0f;
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        int q = (BITS == 3) ? tq3_quant(kv[i] * inv_sig_k) : tq4_quant(kv[i] * inv_sig_k);
        uint32_t p0 = __ballot_sync(0xffffffffu, (q & 1) != 0);
        uint32_t p1 = __ballot_sync(0xffffffffu, (q & 2) != 0);
        uint32_t p2 = __ballot_sync(0xffffffffu, (q & 4) != 0);
        if (lane == 0) {
            kdst[1 + i * BITS + 0] = p0;
            kdst[1 + i * BITS + 1] = p1;
            kdst[1 + i * BITS + 2] = p2;
        }
        if constexpr (BITS == 4) {
            uint32_t p3 = __ballot_sync(0xffffffffu, (q & 8) != 0);
            if (lane == 0) kdst[1 + i * BITS + 3] = p3;
        }
        float c = (BITS == 3) ? TQ3_C[q] : TQ4_C[q];
        float r = kv[i] - sig_k * c;
        ss_r = fmaf(r, r, ss_r);
        rv[i] = r * tq_sign(d, 0xa3f19b27u);
    }
    float norm_r = sqrtf(tq_warp_sum(ss_r));
    tq_fwht_warp<DL>(rv, lane, inv_sqrt_d);
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        uint32_t ps = __ballot_sync(0xffffffffu, rv[i] >= 0.0f);
        if (lane == 0) kdst[1 + DL * BITS + i] = ps;
    }
    if (lane == 0) {
        __half2 hdr = __halves2half2(__float2half(sig_k), __float2half(norm_r * 1.2533141373f * inv_sqrt_d));
        kdst[0] = *reinterpret_cast<uint32_t*>(&hdr);
    }

    float vv[DL];
    float ss_v = 0.0f;
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        float x = v_in[in_off + d];
        ss_v = fmaf(x, x, ss_v);
        vv[i] = x * tq_sign(d, 0x51a7c3d9u);
    }
    float norm_v = sqrtf(tq_warp_sum(ss_v));
    float sig_v = norm_v * inv_sqrt_d;
    float inv_sig_v = (sig_v > 1e-8f) ? (1.0f / sig_v) : 0.0f;
    tq_fwht_warp<DL>(vv, lane, inv_sqrt_d);
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int q = (BITS == 3) ? tq3_quant(vv[i] * inv_sig_v) : tq4_quant(vv[i] * inv_sig_v);
        uint32_t p0 = __ballot_sync(0xffffffffu, (q & 1) != 0);
        uint32_t p1 = __ballot_sync(0xffffffffu, (q & 2) != 0);
        uint32_t p2 = __ballot_sync(0xffffffffu, (q & 4) != 0);
        if (lane == 0) {
            vdst[1 + i * BITS + 0] = p0;
            vdst[1 + i * BITS + 1] = p1;
            vdst[1 + i * BITS + 2] = p2;
        }
        if constexpr (BITS == 4) {
            uint32_t p3 = __ballot_sync(0xffffffffu, (q & 8) != 0);
            if (lane == 0) vdst[1 + i * BITS + 3] = p3;
        }
    }
    if (lane == 0) {
        __half2 hdr = __halves2half2(__float2half(sig_v), __float2half(0.0f));
        vdst[0] = *reinterpret_cast<uint32_t*>(&hdr);
    }
}

template <int DL, int BITS>
__global__ void rad_llm_gqa_decode_tq_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    float* __restrict__ out,
    int seq_len, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap
) {
    int h = blockIdx.x;
    if (h >= n_head) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kh = h / (n_head / n_head_kv);
    int start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    float inv_sqrt_d = rsqrtf((float)dh);
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : LOG2E);
    uint32_t lmask = 1u << lane;

    const float* qh = q + (size_t)h * dh;
    float q1[DL];
    float q2[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
    }
    tq_fwht_warp<DL>(q1, lane, inv_sqrt_d);
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        q2[i] = q1[i] * tq_sign(d, 0xa3f19b27u);
    }
    tq_fwht_warp<DL>(q2, lane, inv_sqrt_d);

    int kw = tq_k_words(dh, BITS);
    int vw = tq_v_words(dh, BITS);
    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_w[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) o_w[i] = 0.0f;

    for (int pos = start + wid; pos < seq_len; pos += 4) {
        const uint32_t* kp = k_tq + ((size_t)pos * n_head_kv + kh) * kw;
        uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
        uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
        uint32_t kh_u = __shfl_sync(0xffffffffu, raw0, 0);
        __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
        float sk = __half2float(__low2half(kh2));
        float sr = __half2float(__high2half(kh2));
        float dm = 0.0f;
        float dr = 0.0f;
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
            float cv = (BITS == 3) ? TQ3_C[q_idx] : TQ4_C[q_idx];
            dm = fmaf(q1[i], cv, dm);
            int ridx = 1 + DL * BITS + i;
            uint32_t qs = (ridx < 32) ? __shfl_sync(0xffffffffu, raw0, ridx) : __shfl_sync(0xffffffffu, raw1, ridx - 32);
            dr += (qs & lmask) ? q2[i] : -q2[i];
        }
        float dot = tq_warp_sum(fmaf(sk, dm, sr * dr));
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
        if (dot < m_w - 18.0f) continue;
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
            float cv = (BITS == 3) ? TQ3_C[v_idx] : TQ4_C[v_idx];
            o_w[i] = fmaf(o_w[i], eo, esv * cv);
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
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = exp2f(sm_m[0] - mg);
        float w1 = exp2f(sm_m[1] - mg);
        float w2 = exp2f(sm_m[2] - mg);
        float w3 = exp2f(sm_m[3] - mg);
        float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float fin[DL];
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            fin[i] = (sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3) * inv;
        }
        tq_fwht_warp<DL>(fin, lane, inv_sqrt_d);
        float* oh = out + (size_t)h * dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            oh[d] = fin[i] * tq_sign(d, 0x51a7c3d9u);
        }
    }
}

static __device__ __forceinline__ float tq3_decode_bits(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t lmask) {
    bool neg = (w2 & lmask) == 0u;
    bool x0 = ((w0 & lmask) != 0u) ^ neg;
    bool x1 = ((w1 & lmask) != 0u) ^ neg;
    float mag = x1 ? (x0 ? 2.15194f : 1.34391f) : (x0 ? 0.75601f : 0.24509f);
    return neg ? -mag : mag;
}

static __device__ __forceinline__ float tq4_decode_bits(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t lmask) {
    bool neg = (w3 & lmask) == 0u;
    bool x0 = ((w0 & lmask) != 0u) ^ neg;
    bool x1 = ((w1 & lmask) != 0u) ^ neg;
    bool x2 = ((w2 & lmask) != 0u) ^ neg;
    float lo = x1 ? (x0 ? 0.94234f : 0.65676f) : (x0 ? 0.38805f : 0.12840f);
    float hi = x1 ? (x0 ? 2.73259f : 2.06902f) : (x0 ? 1.61805f : 1.25615f);
    float mag = x2 ? hi : lo;
    return neg ? -mag : mag;
}

template <int DL, int BITS>
__global__ void rad_llm_gqa_batch_tq_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int is_tree
) {
    int kh = blockIdx.x;
    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int qi_base = blockIdx.y * 16;
    int qi0 = qi_base + wid * 2;
    int qi1 = qi0 + 1;
    bool act0 = (kh < n_head_kv && qi0 < total_q);
    bool act1 = (kh < n_head_kv && qi1 < total_q);
    int t0 = act0 ? (qi0 / gqa) : 0;
    int h0 = act0 ? (kh * gqa + (qi0 % gqa)) : 0;
    int t1 = act1 ? (qi1 / gqa) : 0;
    int h1 = act1 ? (kh * gqa + (qi1 % gqa)) : 0;
    int end_all = pos0 + b_cnt;
    int t_min = qi_base / gqa;
    int t_max = min(b_cnt - 1, (qi_base + 15) / gqa);
    int s_end = is_tree ? end_all : (pos0 + t_max + 1);
    int s_beg = (swa_window > 0 && (pos0 + t_min + 1) > swa_window) ? (pos0 + t_min + 1 - swa_window) : 0;
    if (is_tree && swa_window > 0 && end_all > swa_window) s_beg = end_all - swa_window;

    int q_end0 = is_tree ? end_all : (pos0 + t0 + 1);
    int q_start0 = (swa_window > 0 && q_end0 > swa_window) ? (q_end0 - swa_window) : 0;
    int q_end1 = is_tree ? end_all : (pos0 + t1 + 1);
    int q_start1 = (swa_window > 0 && q_end1 > swa_window) ? (q_end1 - swa_window) : 0;
    float inv_sqrt_d = rsqrtf((float)dh);
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : LOG2E);
    uint64_t anc0 = (act0 && is_tree && d_tree_anc != nullptr) ? d_tree_anc[t0] : ~0ULL;
    uint64_t anc1 = (act1 && is_tree && d_tree_anc != nullptr) ? d_tree_anc[t1] : ~0ULL;
    uint32_t lmask = 1u << lane;

    float q1_0[DL], q2_0[DL], o_0[DL];
    float q1_1[DL], q2_1[DL], o_1[DL];
    if (act0) {
        const float* qh = q + ((size_t)t0 * n_head + h0) * dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            q1_0[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
            o_0[i] = 0.0f;
        }
        tq_fwht_warp<DL>(q1_0, lane, inv_sqrt_d);
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            q2_0[i] = q1_0[i] * tq_sign(d, 0xa3f19b27u);
        }
        tq_fwht_warp<DL>(q2_0, lane, inv_sqrt_d);
    } else {
#pragma unroll
        for (int i = 0; i < DL; ++i) { q1_0[i] = 0.0f; q2_0[i] = 0.0f; o_0[i] = 0.0f; }
    }
    if (act1) {
        const float* qh = q + ((size_t)t1 * n_head + h1) * dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            q1_1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
            o_1[i] = 0.0f;
        }
        tq_fwht_warp<DL>(q1_1, lane, inv_sqrt_d);
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            q2_1[i] = q1_1[i] * tq_sign(d, 0xa3f19b27u);
        }
        tq_fwht_warp<DL>(q2_1, lane, inv_sqrt_d);
    } else {
#pragma unroll
        for (int i = 0; i < DL; ++i) { q1_1[i] = 0.0f; q2_1[i] = 0.0f; o_1[i] = 0.0f; }
    }

    int kw = tq_k_words(dh, BITS);
    int vw = tq_v_words(dh, BITS);
    __shared__ __half sm_km[8][DL * 32 + 8];
    __shared__ __half sm_kr[8][DL * 32 + 8];
    __shared__ uint32_t sm_vneed;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    for (int s0 = s_beg; s0 < s_end; s0 += 8) {
        if (tid == 0) sm_vneed = 0u;
        int tile_n = min(8, s_end - s0);
        if (wid < tile_n) {
            const uint32_t* kp = k_tq + ((size_t)(s0 + wid) * n_head_kv + kh) * kw;
            uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
            uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
            uint32_t kh_u = __shfl_sync(0xffffffffu, raw0, 0);
            __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
            float sk = __half2float(__low2half(kh2));
            float sr = __half2float(__high2half(kh2));
            __half sr_p = __float2half(sr);
            __half sr_n = __float2half(-sr);
#pragma unroll
            for (int i = 0; i < DL; ++i) {
                int b0 = 1 + i * BITS;
                uint32_t w0 = (b0 < 32) ? __shfl_sync(0xffffffffu, raw0, b0) : __shfl_sync(0xffffffffu, raw1, b0 - 32);
                uint32_t w1 = (b0 + 1 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 1) : __shfl_sync(0xffffffffu, raw1, b0 - 31);
                uint32_t w2 = (b0 + 2 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 2) : __shfl_sync(0xffffffffu, raw1, b0 - 30);
                float cv;
                if constexpr (BITS == 3) {
                    cv = tq3_decode_bits(w0, w1, w2, lmask);
                } else {
                    uint32_t w3 = (b0 + 3 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 3) : __shfl_sync(0xffffffffu, raw1, b0 - 29);
                    cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
                }
                sm_km[wid][lane * DL + i] = __float2half(sk * cv);
                int ridx = 1 + DL * BITS + i;
                uint32_t qs = (ridx < 32) ? __shfl_sync(0xffffffffu, raw0, ridx) : __shfl_sync(0xffffffffu, raw1, ridx - 32);
                sm_kr[wid][lane * DL + i] = (qs & lmask) ? sr_p : sr_n;
            }
        }
        __syncthreads();

        float dots0[8], dots1[8];
        uint32_t wm0 = 0u, wm1 = 0u;
        float mt0 = m0, mt1 = m1;
        if (act0) {
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s < q_start0 || s >= q_end0 || (is_tree && s >= pos0 && (((anc0 >> (uint32_t)(s - pos0)) & 1ULL) == 0ULL))) {
                    dots0[k] = -1e30f;
                    continue;
                }
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < DL; ++i) {
                    acc = fmaf(q1_0[i], __half2float(sm_km[k][lane * DL + i]), acc);
                    acc = fmaf(q2_0[i], __half2float(sm_kr[k][lane * DL + i]), acc);
                }
                float dot = tq_warp_sum(acc);
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                dots0[k] = dot;
                if (dot > mt0) mt0 = dot;
            }
            if (mt0 > -1e29f) {
                float thr = mt0 - 18.0f;
                for (int k = 0; k < tile_n; ++k) {
                    if (dots0[k] >= thr) wm0 |= (1u << k);
                }
            }
        }
        if (act1) {
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s < q_start1 || s >= q_end1 || (is_tree && s >= pos0 && (((anc1 >> (uint32_t)(s - pos0)) & 1ULL) == 0ULL))) {
                    dots1[k] = -1e30f;
                    continue;
                }
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < DL; ++i) {
                    acc = fmaf(q1_1[i], __half2float(sm_km[k][lane * DL + i]), acc);
                    acc = fmaf(q2_1[i], __half2float(sm_kr[k][lane * DL + i]), acc);
                }
                float dot = tq_warp_sum(acc);
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                dots1[k] = dot;
                if (dot > mt1) mt1 = dot;
            }
            if (mt1 > -1e29f) {
                float thr = mt1 - 18.0f;
                for (int k = 0; k < tile_n; ++k) {
                    if (dots1[k] >= thr) wm1 |= (1u << k);
                }
            }
        }
        if (lane == 0 && (wm0 | wm1)) atomicOr(&sm_vneed, wm0 | wm1);
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed != 0u) {
            if (wid < tile_n && ((vneed >> wid) & 1u)) {
                const uint32_t* vp = v_tq + ((size_t)(s0 + wid) * n_head_kv + kh) * vw;
                uint32_t raw0 = (lane < vw) ? vp[lane] : 0u;
                uint32_t raw1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
                uint32_t vh_u = __shfl_sync(0xffffffffu, raw0, 0);
                float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
#pragma unroll
                for (int i = 0; i < DL; ++i) {
                    int b0 = 1 + i * BITS;
                    uint32_t w0 = (b0 < 32) ? __shfl_sync(0xffffffffu, raw0, b0) : __shfl_sync(0xffffffffu, raw1, b0 - 32);
                    uint32_t w1 = (b0 + 1 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 1) : __shfl_sync(0xffffffffu, raw1, b0 - 31);
                    uint32_t w2 = (b0 + 2 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 2) : __shfl_sync(0xffffffffu, raw1, b0 - 30);
                    float cv;
                    if constexpr (BITS == 3) {
                        cv = tq3_decode_bits(w0, w1, w2, lmask);
                    } else {
                        uint32_t w3 = (b0 + 3 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 3) : __shfl_sync(0xffffffffu, raw1, b0 - 29);
                        cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
                    }
                    sm_km[wid][lane * DL + i] = __float2half(sv * cv);
                }
            }
            __syncthreads();
            if (act0 && wm0 != 0u) {
                if (mt0 > m0) {
                    float eo = (m0 > -1e29f) ? exp2f(m0 - mt0) : 0.0f;
                    l0 *= eo;
#pragma unroll
                    for (int i = 0; i < DL; ++i) o_0[i] *= eo;
                    m0 = mt0;
                }
                for (int k = 0; k < tile_n; ++k) {
                    if (((wm0 >> k) & 1u) == 0u) continue;
                    float ec = exp2f(dots0[k] - m0);
                    l0 += ec;
#pragma unroll
                    for (int i = 0; i < DL; ++i) o_0[i] = fmaf(ec, __half2float(sm_km[k][lane * DL + i]), o_0[i]);
                }
            }
            if (act1 && wm1 != 0u) {
                if (mt1 > m1) {
                    float eo = (m1 > -1e29f) ? exp2f(m1 - mt1) : 0.0f;
                    l1 *= eo;
#pragma unroll
                    for (int i = 0; i < DL; ++i) o_1[i] *= eo;
                    m1 = mt1;
                }
                for (int k = 0; k < tile_n; ++k) {
                    if (((wm1 >> k) & 1u) == 0u) continue;
                    float ec = exp2f(dots1[k] - m1);
                    l1 += ec;
#pragma unroll
                    for (int i = 0; i < DL; ++i) o_1[i] = fmaf(ec, __half2float(sm_km[k][lane * DL + i]), o_1[i]);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }
    if (act0) {
        float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
#pragma unroll
        for (int i = 0; i < DL; ++i) o_0[i] *= inv;
        tq_fwht_warp<DL>(o_0, lane, inv_sqrt_d);
        float* oh = out + ((size_t)t0 * n_head + h0) * dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            oh[d] = o_0[i] * tq_sign(d, 0x51a7c3d9u);
        }
    }
    if (act1) {
        float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#pragma unroll
        for (int i = 0; i < DL; ++i) o_1[i] *= inv;
        tq_fwht_warp<DL>(o_1, lane, inv_sqrt_d);
        float* oh = out + ((size_t)t1 * n_head + h1) * dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            oh[d] = o_1[i] * tq_sign(d, 0x51a7c3d9u);
        }
    }
}

extern "C" __global__ void rad_llm_tq_compact_tree_k(
    uint32_t* __restrict__ k_tq,
    uint32_t* __restrict__ v_tq,
    const int* __restrict__ d_path,
    int pos0, int n_head_kv, int kw, int vw, int n_acc
) {
    int h = blockIdx.x;
    int w0 = threadIdx.x;
    if (h >= n_head_kv) return;
    for (int step = 1; step < n_acc; ++step) {
        int src = d_path[step];
        if (src == step) continue;
        size_t ks = ((size_t)(pos0 + src) * n_head_kv + h) * kw;
        size_t kd = ((size_t)(pos0 + step) * n_head_kv + h) * kw;
        for (int w = w0; w < kw; w += blockDim.x) k_tq[kd + w] = k_tq[ks + w];
        size_t vs = ((size_t)(pos0 + src) * n_head_kv + h) * vw;
        size_t vd = ((size_t)(pos0 + step) * n_head_kv + h) * vw;
        for (int w = w0; w < vw; w += blockDim.x) v_tq[vd + w] = v_tq[vs + w];
    }
}

static __device__ __forceinline__ int tq_eff_splits(int span, int n_splits) {
    int cap = (span < 128) ? 4 : ((span < 512) ? 8 : ((span < 2048) ? 16 : ((span < 8192) ? 32 : n_splits)));
    int eff = (cap < n_splits) ? cap : n_splits;
    return eff > 0 ? eff : 1;
}

template <int DL, int BITS>
__global__ void rad_llm_gqa_batch_tq_splitk_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    int pos0, const int* __restrict__ d_pos0, int b_cnt, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int is_tree, int n_splits
) {
    if (d_pos0 != nullptr) pos0 = d_pos0[0];
    int kh = blockIdx.x;
    int sp = blockIdx.z;
    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int span = end_all - start_all;
    int eff_splits = tq_eff_splits(span, n_splits);
    if (sp >= eff_splits) return;
    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int qi0 = blockIdx.y * 16 + wid * 2;
    int qi1 = qi0 + 1;
    bool act0 = (kh < n_head_kv && qi0 < total_q);
    bool act1 = (kh < n_head_kv && qi1 < total_q);
    int t0 = act0 ? (qi0 / gqa) : 0;
    int h0 = act0 ? (kh * gqa + (qi0 % gqa)) : 0;
    int t1 = act1 ? (qi1 / gqa) : 0;
    int h1 = act1 ? (kh * gqa + (qi1 % gqa)) : 0;
    int chunk = (span + eff_splits - 1) / eff_splits;
    int s_beg = start_all + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);

    if (s_beg >= s_end) {
        if (lane == 0) {
            if (act0) {
                size_t sidx = ((size_t)t0 * n_head + h0) * (size_t)n_splits + (size_t)sp;
                sk_m[sidx] = -1e30f;
                sk_l[sidx] = 0.0f;
            }
            if (act1) {
                size_t sidx = ((size_t)t1 * n_head + h1) * (size_t)n_splits + (size_t)sp;
                sk_m[sidx] = -1e30f;
                sk_l[sidx] = 0.0f;
            }
        }
        return;
    }

    int q_end0 = is_tree ? end_all : (pos0 + t0 + 1);
    int q_start0 = (swa_window > 0 && q_end0 > swa_window) ? (q_end0 - swa_window) : 0;
    int q_end1 = is_tree ? end_all : (pos0 + t1 + 1);
    int q_start1 = (swa_window > 0 && q_end1 > swa_window) ? (q_end1 - swa_window) : 0;
    float inv_sqrt_d = rsqrtf((float)dh);
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : LOG2E);
    uint64_t anc0 = (act0 && is_tree && d_tree_anc != nullptr) ? d_tree_anc[t0] : ~0ULL;
    uint64_t anc1 = (act1 && is_tree && d_tree_anc != nullptr) ? d_tree_anc[t1] : ~0ULL;
    uint32_t lmask = 1u << lane;

    float q1_0[DL], q2_0[DL], o_0[DL];
    float q1_1[DL], q2_1[DL], o_1[DL];
    if (act0) {
        const float* qh = q + ((size_t)t0 * n_head + h0) * dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            q1_0[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
            o_0[i] = 0.0f;
        }
        tq_fwht_warp<DL>(q1_0, lane, inv_sqrt_d);
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            q2_0[i] = q1_0[i] * tq_sign(d, 0xa3f19b27u);
        }
        tq_fwht_warp<DL>(q2_0, lane, inv_sqrt_d);
    } else {
#pragma unroll
        for (int i = 0; i < DL; ++i) { q1_0[i] = 0.0f; q2_0[i] = 0.0f; o_0[i] = 0.0f; }
    }
    if (act1) {
        const float* qh = q + ((size_t)t1 * n_head + h1) * dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            q1_1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
            o_1[i] = 0.0f;
        }
        tq_fwht_warp<DL>(q1_1, lane, inv_sqrt_d);
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            q2_1[i] = q1_1[i] * tq_sign(d, 0xa3f19b27u);
        }
        tq_fwht_warp<DL>(q2_1, lane, inv_sqrt_d);
    } else {
#pragma unroll
        for (int i = 0; i < DL; ++i) { q1_1[i] = 0.0f; q2_1[i] = 0.0f; o_1[i] = 0.0f; }
    }

    int kw = tq_k_words(dh, BITS);
    int vw = tq_v_words(dh, BITS);
    __shared__ __half sm_km[8][DL * 32 + 8];
    __shared__ __half sm_kr[8][DL * 32 + 8];
    __shared__ uint32_t sm_vneed;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    for (int s0 = s_beg; s0 < s_end; s0 += 8) {
        if (tid == 0) sm_vneed = 0u;
        int tile_n = min(8, s_end - s0);
        if (wid < tile_n) {
            const uint32_t* kp = k_tq + ((size_t)(s0 + wid) * n_head_kv + kh) * kw;
            uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
            uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
            uint32_t kh_u = __shfl_sync(0xffffffffu, raw0, 0);
            __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
            float sk = __half2float(__low2half(kh2));
            float sr = __half2float(__high2half(kh2));
            __half sr_p = __float2half(sr);
            __half sr_n = __float2half(-sr);
#pragma unroll
            for (int i = 0; i < DL; ++i) {
                int b0 = 1 + i * BITS;
                uint32_t w0 = (b0 < 32) ? __shfl_sync(0xffffffffu, raw0, b0) : __shfl_sync(0xffffffffu, raw1, b0 - 32);
                uint32_t w1 = (b0 + 1 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 1) : __shfl_sync(0xffffffffu, raw1, b0 - 31);
                uint32_t w2 = (b0 + 2 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 2) : __shfl_sync(0xffffffffu, raw1, b0 - 30);
                float cv;
                if constexpr (BITS == 3) {
                    cv = tq3_decode_bits(w0, w1, w2, lmask);
                } else {
                    uint32_t w3 = (b0 + 3 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 3) : __shfl_sync(0xffffffffu, raw1, b0 - 29);
                    cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
                }
                sm_km[wid][lane * DL + i] = __float2half(sk * cv);
                int ridx = 1 + DL * BITS + i;
                uint32_t qs = (ridx < 32) ? __shfl_sync(0xffffffffu, raw0, ridx) : __shfl_sync(0xffffffffu, raw1, ridx - 32);
                sm_kr[wid][lane * DL + i] = (qs & lmask) ? sr_p : sr_n;
            }
        }
        __syncthreads();

        float dots0[8], dots1[8];
        uint32_t wm0 = 0u, wm1 = 0u;
        float mt0 = m0, mt1 = m1;
        if (act0) {
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s < q_start0 || s >= q_end0 || (is_tree && s >= pos0 && (((anc0 >> (uint32_t)(s - pos0)) & 1ULL) == 0ULL))) {
                    dots0[k] = -1e30f;
                    continue;
                }
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < DL; ++i) {
                    acc = fmaf(q1_0[i], __half2float(sm_km[k][lane * DL + i]), acc);
                    acc = fmaf(q2_0[i], __half2float(sm_kr[k][lane * DL + i]), acc);
                }
                float dot = tq_warp_sum(acc);
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                dots0[k] = dot;
                if (dot > mt0) mt0 = dot;
            }
            if (mt0 > -1e29f) {
                float thr = mt0 - 18.0f;
                for (int k = 0; k < tile_n; ++k) {
                    if (dots0[k] >= thr) wm0 |= (1u << k);
                }
            }
        }
        if (act1) {
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s < q_start1 || s >= q_end1 || (is_tree && s >= pos0 && (((anc1 >> (uint32_t)(s - pos0)) & 1ULL) == 0ULL))) {
                    dots1[k] = -1e30f;
                    continue;
                }
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < DL; ++i) {
                    acc = fmaf(q1_1[i], __half2float(sm_km[k][lane * DL + i]), acc);
                    acc = fmaf(q2_1[i], __half2float(sm_kr[k][lane * DL + i]), acc);
                }
                float dot = tq_warp_sum(acc);
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                dots1[k] = dot;
                if (dot > mt1) mt1 = dot;
            }
            if (mt1 > -1e29f) {
                float thr = mt1 - 18.0f;
                for (int k = 0; k < tile_n; ++k) {
                    if (dots1[k] >= thr) wm1 |= (1u << k);
                }
            }
        }
        if (lane == 0 && (wm0 | wm1)) atomicOr(&sm_vneed, wm0 | wm1);
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed != 0u) {
            if (wid < tile_n && ((vneed >> wid) & 1u)) {
                const uint32_t* vp = v_tq + ((size_t)(s0 + wid) * n_head_kv + kh) * vw;
                uint32_t raw0 = (lane < vw) ? vp[lane] : 0u;
                uint32_t raw1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
                uint32_t vh_u = __shfl_sync(0xffffffffu, raw0, 0);
                float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
#pragma unroll
                for (int i = 0; i < DL; ++i) {
                    int b0 = 1 + i * BITS;
                    uint32_t w0 = (b0 < 32) ? __shfl_sync(0xffffffffu, raw0, b0) : __shfl_sync(0xffffffffu, raw1, b0 - 32);
                    uint32_t w1 = (b0 + 1 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 1) : __shfl_sync(0xffffffffu, raw1, b0 - 31);
                    uint32_t w2 = (b0 + 2 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 2) : __shfl_sync(0xffffffffu, raw1, b0 - 30);
                    float cv;
                    if constexpr (BITS == 3) {
                        cv = tq3_decode_bits(w0, w1, w2, lmask);
                    } else {
                        uint32_t w3 = (b0 + 3 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 3) : __shfl_sync(0xffffffffu, raw1, b0 - 29);
                        cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
                    }
                    sm_km[wid][lane * DL + i] = __float2half(sv * cv);
                }
            }
            __syncthreads();
            if (act0 && wm0 != 0u) {
                if (mt0 > m0) {
                    float eo = (m0 > -1e29f) ? exp2f(m0 - mt0) : 0.0f;
                    l0 *= eo;
#pragma unroll
                    for (int i = 0; i < DL; ++i) o_0[i] *= eo;
                    m0 = mt0;
                }
                for (int k = 0; k < tile_n; ++k) {
                    if (((wm0 >> k) & 1u) == 0u) continue;
                    float ec = exp2f(dots0[k] - m0);
                    l0 += ec;
#pragma unroll
                    for (int i = 0; i < DL; ++i) o_0[i] = fmaf(ec, __half2float(sm_km[k][lane * DL + i]), o_0[i]);
                }
            }
            if (act1 && wm1 != 0u) {
                if (mt1 > m1) {
                    float eo = (m1 > -1e29f) ? exp2f(m1 - mt1) : 0.0f;
                    l1 *= eo;
#pragma unroll
                    for (int i = 0; i < DL; ++i) o_1[i] *= eo;
                    m1 = mt1;
                }
                for (int k = 0; k < tile_n; ++k) {
                    if (((wm1 >> k) & 1u) == 0u) continue;
                    float ec = exp2f(dots1[k] - m1);
                    l1 += ec;
#pragma unroll
                    for (int i = 0; i < DL; ++i) o_1[i] = fmaf(ec, __half2float(sm_km[k][lane * DL + i]), o_1[i]);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }
    if (act0) {
        size_t sidx = ((size_t)t0 * n_head + h0) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            sk_m[sidx] = m0;
            sk_l[sidx] = l0;
        }
        if (l0 > 0.0f) {
            float* op = sk_o + sidx * (size_t)dh;
#pragma unroll
            for (int i = 0; i < DL; ++i) op[lane * DL + i] = o_0[i];
        }
    }
    if (act1) {
        size_t sidx = ((size_t)t1 * n_head + h1) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            sk_m[sidx] = m1;
            sk_l[sidx] = l1;
        }
        if (l1 > 0.0f) {
            float* op = sk_o + sidx * (size_t)dh;
#pragma unroll
            for (int i = 0; i < DL; ++i) op[lane * DL + i] = o_1[i];
        }
    }
}

template <int DL>
__global__ void rad_llm_gqa_tq_splitk_reduce_k(
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    const float* __restrict__ sk_o,
    float* __restrict__ out,
    int n_head, int dh, int n_splits,
    int pos0, const int* __restrict__ d_pos0, int b_cnt, int swa_window
) {
    if (d_pos0 != nullptr) pos0 = d_pos0[0];
    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int eff_splits = tq_eff_splits(end_all - start_all, n_splits);
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    size_t base = ((size_t)t * n_head + h) * (size_t)n_splits;
    __shared__ float sm_m[128];
    __shared__ float sm_l[128];
    if (tid < eff_splits) {
        sm_m[tid] = sk_m[base + tid];
        sm_l[tid] = sk_l[base + tid];
    }
    __syncthreads();
    float m_max = -1e30f;
    for (int sp = 0; sp < eff_splits; ++sp) {
        float ms = sm_m[sp];
        if (ms > m_max) m_max = ms;
    }
    float l_part = 0.0f;
    float fin[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) fin[i] = 0.0f;
    for (int sp = wid; sp < eff_splits; sp += 4) {
        float ls = sm_l[sp];
        if (ls > 0.0f) {
            float w = exp2f(sm_m[sp] - m_max);
            l_part += ls * w;
            const float* op = sk_o + (base + sp) * (size_t)dh;
#pragma unroll
            for (int i = 0; i < DL; ++i) fin[i] = fmaf(w, op[lane * DL + i], fin[i]);
        }
    }
    __shared__ float sm_ls[4];
    __shared__ float sm_o[4][256];
    if (lane == 0) sm_ls[wid] = l_part;
#pragma unroll
    for (int i = 0; i < DL; ++i) sm_o[wid][lane * DL + i] = fin[i];
    __syncthreads();
    if (wid == 0) {
        float l_sum = sm_ls[0] + sm_ls[1] + sm_ls[2] + sm_ls[3];
        float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            fin[i] = (sm_o[0][d] + sm_o[1][d] + sm_o[2][d] + sm_o[3][d]) * inv;
        }
        tq_fwht_warp<DL>(fin, lane, rsqrtf((float)dh));
        float* oh = out + ((size_t)t * n_head + h) * (size_t)dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            oh[d] = fin[i] * tq_sign(d, 0x51a7c3d9u);
        }
    }
}

static float* g_cu_tq_sk_m = nullptr;
static float* g_cu_tq_sk_l = nullptr;
static float* g_cu_tq_sk_o = nullptr;
static size_t g_cu_tq_sk_cap_ml = 0;
static size_t g_cu_tq_sk_cap_o = 0;

static void ensure_cu_tq_splitk(cudaStream_t s, size_t need_ml, size_t need_o) {
    if (need_ml > g_cu_tq_sk_cap_ml || need_o > g_cu_tq_sk_cap_o) {
        (void)cudaStreamSynchronize(s);
    }
    if (need_ml > g_cu_tq_sk_cap_ml) {
        if (g_cu_tq_sk_m) (void)cudaFree(g_cu_tq_sk_m);
        if (g_cu_tq_sk_l) (void)cudaFree(g_cu_tq_sk_l);
        size_t alloc_ml = need_ml < (1024ULL * 16ULL) ? (1024ULL * 16ULL) : need_ml;
        (void)cudaMalloc(&g_cu_tq_sk_m, alloc_ml * sizeof(float));
        (void)cudaMalloc(&g_cu_tq_sk_l, alloc_ml * sizeof(float));
        g_cu_tq_sk_cap_ml = alloc_ml;
    }
    if (need_o > g_cu_tq_sk_cap_o) {
        if (g_cu_tq_sk_o) (void)cudaFree(g_cu_tq_sk_o);
        size_t alloc_o = need_o < (1024ULL * 16ULL * 256ULL) ? (1024ULL * 16ULL * 256ULL) : need_o;
        (void)cudaMalloc(&g_cu_tq_sk_o, alloc_o * sizeof(float));
        g_cu_tq_sk_cap_o = alloc_o;
    }
}

template <int DL, int BITS>
__global__ void rad_llm_tq_dequant_kv_f16_k(
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int k_start, int k_end, int n_head_kv, int dh
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int pos = k_start + blockIdx.x * 4 + wid;
    int kh = blockIdx.y;
    if (kh >= n_head_kv || pos >= k_end) return;
    float inv_sqrt_d = rsqrtf((float)dh);
    uint32_t lmask = 1u << lane;
    int kw = tq_k_words(dh, BITS);
    int vw = tq_v_words(dh, BITS);
    const uint32_t* kp = k_tq + ((size_t)pos * n_head_kv + kh) * kw;
    uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
    uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
    uint32_t kh_u = __shfl_sync(0xffffffffu, raw0, 0);
    __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
    float sk = __half2float(__low2half(kh2));
    float sr = __half2float(__high2half(kh2));
    float km[DL];
    float kr[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int b0 = 1 + i * BITS;
        uint32_t w0 = (b0 < 32) ? __shfl_sync(0xffffffffu, raw0, b0) : __shfl_sync(0xffffffffu, raw1, b0 - 32);
        uint32_t w1 = (b0 + 1 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 1) : __shfl_sync(0xffffffffu, raw1, b0 - 31);
        uint32_t w2 = (b0 + 2 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 2) : __shfl_sync(0xffffffffu, raw1, b0 - 30);
        float cv;
        if constexpr (BITS == 3) {
            cv = tq3_decode_bits(w0, w1, w2, lmask);
        } else {
            uint32_t w3 = (b0 + 3 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 3) : __shfl_sync(0xffffffffu, raw1, b0 - 29);
            cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
        }
        km[i] = sk * cv;
        int ridx = 1 + DL * BITS + i;
        uint32_t qs = (ridx < 32) ? __shfl_sync(0xffffffffu, raw0, ridx) : __shfl_sync(0xffffffffu, raw1, ridx - 32);
        kr[i] = (qs & lmask) ? sr : -sr;
    }
    tq_fwht_warp<DL>(kr, lane, inv_sqrt_d);
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        km[i] += kr[i] * tq_sign(d, 0xa3f19b27u);
    }
    tq_fwht_warp<DL>(km, lane, inv_sqrt_d);
    size_t out_off = ((size_t)pos * n_head_kv + kh) * (size_t)dh;
    __half* kdst = k_f16 + out_off + lane * DL;
    __half kh_out[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) kh_out[i] = __float2half(km[i] * tq_sign(lane * DL + i, 0x51a7c3d9u));
    if constexpr (DL == 8) *reinterpret_cast<uint4*>(kdst) = *reinterpret_cast<const uint4*>(kh_out);
    else if constexpr (DL == 4) *reinterpret_cast<uint2*>(kdst) = *reinterpret_cast<const uint2*>(kh_out);
    else *reinterpret_cast<uint32_t*>(kdst) = *reinterpret_cast<const uint32_t*>(kh_out);

    const uint32_t* vp = v_tq + ((size_t)pos * n_head_kv + kh) * vw;
    uint32_t vraw0 = (lane < vw) ? vp[lane] : 0u;
    uint32_t vraw1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
    uint32_t vh_u = __shfl_sync(0xffffffffu, vraw0, 0);
    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
    float vm[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int b0 = 1 + i * BITS;
        uint32_t w0 = (b0 < 32) ? __shfl_sync(0xffffffffu, vraw0, b0) : __shfl_sync(0xffffffffu, vraw1, b0 - 32);
        uint32_t w1 = (b0 + 1 < 32) ? __shfl_sync(0xffffffffu, vraw0, b0 + 1) : __shfl_sync(0xffffffffu, vraw1, b0 - 31);
        uint32_t w2 = (b0 + 2 < 32) ? __shfl_sync(0xffffffffu, vraw0, b0 + 2) : __shfl_sync(0xffffffffu, vraw1, b0 - 30);
        float cv;
        if constexpr (BITS == 3) {
            cv = tq3_decode_bits(w0, w1, w2, lmask);
        } else {
            uint32_t w3 = (b0 + 3 < 32) ? __shfl_sync(0xffffffffu, vraw0, b0 + 3) : __shfl_sync(0xffffffffu, vraw1, b0 - 29);
            cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
        }
        vm[i] = sv * cv;
    }
    tq_fwht_warp<DL>(vm, lane, inv_sqrt_d);
    __half* vdst = v_f16 + out_off + lane * DL;
    __half vh_out[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) vh_out[i] = __float2half(vm[i] * tq_sign(lane * DL + i, 0x51a7c3d9u));
    if constexpr (DL == 8) *reinterpret_cast<uint4*>(vdst) = *reinterpret_cast<const uint4*>(vh_out);
    else if constexpr (DL == 4) *reinterpret_cast<uint2*>(vdst) = *reinterpret_cast<const uint2*>(vh_out);
    else *reinterpret_cast<uint32_t*>(vdst) = *reinterpret_cast<const uint32_t*>(vh_out);
}

static uint16_t* g_cu_tq_dq_k = nullptr;
static uint16_t* g_cu_tq_dq_v = nullptr;
static size_t g_cu_tq_dq_cap = 0;

static bool ensure_cu_tq_dequant_f16(cudaStream_t s, size_t need_elems) {
    const size_t max_e = 131072ULL * 4ULL * 256ULL;
    if (need_elems > max_e) return false;
    if (need_elems > g_cu_tq_dq_cap) {
        (void)cudaStreamSynchronize(s);
        if (g_cu_tq_dq_k) { (void)cudaFree(g_cu_tq_dq_k); g_cu_tq_dq_k = nullptr; }
        if (g_cu_tq_dq_v) { (void)cudaFree(g_cu_tq_dq_v); g_cu_tq_dq_v = nullptr; }
        size_t grow = g_cu_tq_dq_cap ? (g_cu_tq_dq_cap * 2ULL) : (16384ULL * 2ULL * 256ULL);
        g_cu_tq_dq_cap = 0;
        size_t alloc_e = need_elems > grow ? need_elems : grow;
        if (alloc_e > max_e) alloc_e = max_e;
        if (cudaMalloc(&g_cu_tq_dq_k, alloc_e * sizeof(uint16_t)) != cudaSuccess) {
            g_cu_tq_dq_k = nullptr;
            return false;
        }
        if (cudaMalloc(&g_cu_tq_dq_v, alloc_e * sizeof(uint16_t)) != cudaSuccess) {
            (void)cudaFree(g_cu_tq_dq_k);
            g_cu_tq_dq_k = nullptr;
            g_cu_tq_dq_v = nullptr;
            return false;
        }
        g_cu_tq_dq_cap = alloc_e;
    }
    return g_cu_tq_dq_k != nullptr && g_cu_tq_dq_v != nullptr;
}

extern "C" {

int rad_llm_gqa_prefill(
    void* s_v, const float* q, const uint16_t* kc, const uint16_t* vc,
    const int* d_attn_mask, float* out, int pos0, int b, int n_head,
    int n_head_kv, int dh, int max_ctx, int swa_window, float softcap, int use_mask
);

int rad_llm_gqa_batch_tq(
    void* s_v, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, float* out, int pos0, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits, int is_tree
);

int rad_llm_tq_store_kv(
    void* s_v, const float* k_in, const float* v_in,
    uint32_t* k_tq, uint32_t* v_tq, const int* d_kv_pos,
    int b, int n_head_kv, int dh, int bits
) {
    cudaStream_t s = (cudaStream_t)s_v;
    dim3 g(n_head_kv, b);
    if (bits == 3) {
        if (dh == 64) rad_llm_tq_store_kv_k<2, 3><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh);
        else if (dh == 128) rad_llm_tq_store_kv_k<4, 3><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh);
        else if (dh == 256) rad_llm_tq_store_kv_k<8, 3><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh);
        else return -1;
    } else {
        if (dh == 64) rad_llm_tq_store_kv_k<2, 4><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh);
        else if (dh == 128) rad_llm_tq_store_kv_k<4, 4><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh);
        else if (dh == 256) rad_llm_tq_store_kv_k<8, 4><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh);
        else return -1;
    }
    return 0;
}

int rad_llm_gqa_decode_tq(
    void* s_v, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    float* out, int seq_len, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int bits
) {
    int eff_len = (swa_window > 0 && seq_len > swa_window) ? swa_window : seq_len;
    if (eff_len >= 256 && n_head >= n_head_kv && (n_head % n_head_kv) == 0 && (dh == 64 || dh == 128 || dh == 256)) {
        return rad_llm_gqa_batch_tq(s_v, q, k_tq, v_tq, nullptr, out, seq_len - 1, 1, n_head, n_head_kv, dh, swa_window, softcap, bits, 0);
    }
    cudaStream_t s = (cudaStream_t)s_v;
    if (bits == 3) {
        if (dh == 64) rad_llm_gqa_decode_tq_k<2, 3><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap);
        else if (dh == 128) rad_llm_gqa_decode_tq_k<4, 3><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap);
        else if (dh == 256) rad_llm_gqa_decode_tq_k<8, 3><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap);
        else return -1;
    } else {
        if (dh == 64) rad_llm_gqa_decode_tq_k<2, 4><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap);
        else if (dh == 128) rad_llm_gqa_decode_tq_k<4, 4><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap);
        else if (dh == 256) rad_llm_gqa_decode_tq_k<8, 4><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap);
        else return -1;
    }
    return 0;
}

int rad_llm_gqa_batch_tq(
    void* s_v, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, float* out, int pos0, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits, int is_tree
) {
    cudaStream_t s = (cudaStream_t)s_v;
    int gqa = n_head / n_head_kv;
    int end_all = pos0 + b;
    {
        cudaStreamCaptureStatus cap_pre = cudaStreamCaptureStatusNone;
        if (!(cudaStreamIsCapturing(s, &cap_pre) == cudaSuccess && cap_pre != cudaStreamCaptureStatusNone)) {
            if (g_cu_tq_sk_cap_ml < 32768u || g_cu_tq_sk_cap_o < 32768u * 256u) {
                ensure_cu_tq_splitk(s, 32768u, 32768u * 256u);
            }
        }
    }
    if (is_tree == 0 && b >= 64 && end_all <= 131072 && (dh == 64 || dh == 128 || dh == 256)) {
        size_t need_elems = (size_t)end_all * (size_t)n_head_kv * (size_t)dh;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        bool capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
        if (!capturing && ensure_cu_tq_dequant_f16(s, need_elems)) {
            int k_start = (swa_window > 0 && pos0 + 1 > swa_window) ? ((pos0 + 1 - swa_window) & ~15) : 0;
            int n_tok = end_all - k_start;
            dim3 gd((n_tok + 3) / 4, n_head_kv);
            if (bits == 3) {
                if (dh == 64) rad_llm_tq_dequant_kv_f16_k<2, 3><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_cu_tq_dq_k), reinterpret_cast<__half*>(g_cu_tq_dq_v), k_start, end_all, n_head_kv, dh);
                else if (dh == 128) rad_llm_tq_dequant_kv_f16_k<4, 3><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_cu_tq_dq_k), reinterpret_cast<__half*>(g_cu_tq_dq_v), k_start, end_all, n_head_kv, dh);
                else rad_llm_tq_dequant_kv_f16_k<8, 3><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_cu_tq_dq_k), reinterpret_cast<__half*>(g_cu_tq_dq_v), k_start, end_all, n_head_kv, dh);
            } else {
                if (dh == 64) rad_llm_tq_dequant_kv_f16_k<2, 4><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_cu_tq_dq_k), reinterpret_cast<__half*>(g_cu_tq_dq_v), k_start, end_all, n_head_kv, dh);
                else if (dh == 128) rad_llm_tq_dequant_kv_f16_k<4, 4><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_cu_tq_dq_k), reinterpret_cast<__half*>(g_cu_tq_dq_v), k_start, end_all, n_head_kv, dh);
                else rad_llm_tq_dequant_kv_f16_k<8, 4><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_cu_tq_dq_k), reinterpret_cast<__half*>(g_cu_tq_dq_v), k_start, end_all, n_head_kv, dh);
            }
            return rad_llm_gqa_prefill(s_v, q, g_cu_tq_dq_k, g_cu_tq_dq_v, nullptr, out, pos0, b, n_head, n_head_kv, dh, end_all, swa_window, softcap, 0);
        }
    }
    int span = pos0 + b;
    if (swa_window > 0 && span > swa_window) span = swa_window;
    if (span >= 256 && b <= 32 && (dh == 64 || dh == 128 || dh == 256)) {
        int n_splits = (span >= 16384 && b <= 8) ? 128 : ((span >= 8192 && b <= 16) ? 64 : (span >= 2048 ? 32 : (span >= 512 ? 16 : 8)));
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        size_t need_o = need_ml * (size_t)dh;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        bool capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
        if (!capturing) ensure_cu_tq_splitk(s, need_ml, need_o);
        if (g_cu_tq_sk_cap_ml >= need_ml && g_cu_tq_sk_cap_o >= need_o && g_cu_tq_sk_m && g_cu_tq_sk_l && g_cu_tq_sk_o) {
            int ny = (gqa * b + 15) / 16;
            dim3 gs(n_head_kv, ny, n_splits);
            if (bits == 3) {
                if (dh == 64) { rad_llm_gqa_batch_tq_splitk_k<2, 3><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<2><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, pos0, nullptr, b, swa_window); }
                else if (dh == 128) { rad_llm_gqa_batch_tq_splitk_k<4, 3><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<4><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, pos0, nullptr, b, swa_window); }
                else { rad_llm_gqa_batch_tq_splitk_k<8, 3><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<8><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, pos0, nullptr, b, swa_window); }
            } else {
                if (dh == 64) { rad_llm_gqa_batch_tq_splitk_k<2, 4><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<2><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, pos0, nullptr, b, swa_window); }
                else if (dh == 128) { rad_llm_gqa_batch_tq_splitk_k<4, 4><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<4><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, pos0, nullptr, b, swa_window); }
                else { rad_llm_gqa_batch_tq_splitk_k<8, 4><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<8><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, pos0, nullptr, b, swa_window); }
            }
            return 0;
        }
    }
    dim3 g(n_head_kv, (gqa * b + 15) / 16);
    if (bits == 3) {
        if (dh == 64) rad_llm_gqa_batch_tq_k<2, 3><<<g, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree);
        else if (dh == 128) rad_llm_gqa_batch_tq_k<4, 3><<<g, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree);
        else if (dh == 256) rad_llm_gqa_batch_tq_k<8, 3><<<g, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree);
        else return -1;
    } else {
        if (dh == 64) rad_llm_gqa_batch_tq_k<2, 4><<<g, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree);
        else if (dh == 128) rad_llm_gqa_batch_tq_k<4, 4><<<g, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree);
        else if (dh == 256) rad_llm_gqa_batch_tq_k<8, 4><<<g, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree);
        else return -1;
    }
    return 0;
}

int rad_llm_gqa_batch_tq_dpos(
    void* s_v, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, float* out, const int* d_pos0, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits, int is_tree
) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (b <= 0 || b > 32 || (dh != 64 && dh != 128 && dh != 256)) return -1;
    int gqa = n_head / n_head_kv;
    int n_splits = (b <= 8) ? 128 : ((b <= 16) ? 64 : 32);
    size_t max_ml = (size_t)1024 * (size_t)n_head;
    size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
    size_t alloc_ml = (need_ml > max_ml) ? need_ml : max_ml;
    size_t alloc_o = alloc_ml * (size_t)dh;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    bool capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
    if (!capturing) ensure_cu_tq_splitk(s, alloc_ml, alloc_o);
    if (g_cu_tq_sk_cap_ml < need_ml || g_cu_tq_sk_cap_o < need_ml * (size_t)dh || !g_cu_tq_sk_m || !g_cu_tq_sk_l || !g_cu_tq_sk_o) {
        return -1;
    }
    int ny = (gqa * b + 15) / 16;
    dim3 gs(n_head_kv, ny, n_splits);
    if (bits == 3) {
        if (dh == 64) { rad_llm_gqa_batch_tq_splitk_k<2, 3><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<2><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, 0, d_pos0, b, swa_window); }
        else if (dh == 128) { rad_llm_gqa_batch_tq_splitk_k<4, 3><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<4><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, 0, d_pos0, b, swa_window); }
        else { rad_llm_gqa_batch_tq_splitk_k<8, 3><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<8><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, 0, d_pos0, b, swa_window); }
    } else {
        if (dh == 64) { rad_llm_gqa_batch_tq_splitk_k<2, 4><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<2><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, 0, d_pos0, b, swa_window); }
        else if (dh == 128) { rad_llm_gqa_batch_tq_splitk_k<4, 4><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<4><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, 0, d_pos0, b, swa_window); }
        else { rad_llm_gqa_batch_tq_splitk_k<8, 4><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits); rad_llm_gqa_tq_splitk_reduce_k<8><<<dim3(n_head, b), 128, 0, s>>>(g_cu_tq_sk_m, g_cu_tq_sk_l, g_cu_tq_sk_o, out, n_head, dh, n_splits, 0, d_pos0, b, swa_window); }
    }
    return 0;
}

int rad_llm_tq_compact_tree(
    void* s_v, uint32_t* k_tq, uint32_t* v_tq, const int* d_path,
    int pos0, int n_head_kv, int dh, int bits, int n_acc
) {
    int kw = tq_k_words(dh, bits);
    int vw = tq_v_words(dh, bits);
    rad_llm_tq_compact_tree_k<<<dim3(n_head_kv), dim3(128), 0, (cudaStream_t)s_v>>>(
        k_tq, v_tq, d_path, pos0, n_head_kv, kw, vw, n_acc
    );
    return 0;
}

}

struct TqMultiPtrs16 {
    uint32_t* p[16];
};

struct TqMultiConstPtrs16 {
    const uint32_t* p[16];
};

template <int DL, int BITS>
__global__ void rad_llm_tq_store_kv_multi_k(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    TqMultiPtrs16 k_ptrs,
    TqMultiPtrs16 v_ptrs,
    const int* __restrict__ d_kv_pos,
    int b_cnt, int n_head_kv, int dh
) {
    int kh = blockIdx.x;
    int t = blockIdx.y;
    if (kh >= n_head_kv || t >= b_cnt) return;
    int pos = d_kv_pos[t];
    if (pos < 0) return;
    int lane = threadIdx.x;
    float inv_sqrt_d = rsqrtf((float)dh);
    size_t in_off = ((size_t)t * n_head_kv + kh) * dh;
    int kw = tq_k_words(dh, BITS);
    int vw = tq_v_words(dh, BITS);
    uint32_t* kdst = k_ptrs.p[t] + ((size_t)pos * n_head_kv + kh) * kw;
    uint32_t* vdst = v_ptrs.p[t] + ((size_t)pos * n_head_kv + kh) * vw;

    float kv[DL];
    float ss_k = 0.0f;
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        float x = k_in[in_off + d];
        ss_k = fmaf(x, x, ss_k);
        kv[i] = x * tq_sign(d, 0x51a7c3d9u);
    }
    float sig_k = sqrtf(tq_warp_sum(ss_k)) * inv_sqrt_d;
    float inv_sig_k = (sig_k > 1e-8f) ? (1.0f / sig_k) : 0.0f;
    tq_fwht_warp<DL>(kv, lane, inv_sqrt_d);

    float rv[DL];
    float ss_r = 0.0f;
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        int q = (BITS == 3) ? tq3_quant(kv[i] * inv_sig_k) : tq4_quant(kv[i] * inv_sig_k);
        uint32_t p0 = __ballot_sync(0xffffffffu, (q & 1) != 0);
        uint32_t p1 = __ballot_sync(0xffffffffu, (q & 2) != 0);
        uint32_t p2 = __ballot_sync(0xffffffffu, (q & 4) != 0);
        if (lane == 0) {
            kdst[1 + i * BITS + 0] = p0;
            kdst[1 + i * BITS + 1] = p1;
            kdst[1 + i * BITS + 2] = p2;
        }
        if (BITS == 4) {
            uint32_t p3 = __ballot_sync(0xffffffffu, (q & 8) != 0);
            if (lane == 0) kdst[1 + i * BITS + 3] = p3;
        }
        float c = (BITS == 3) ? TQ3_C[q] : TQ4_C[q];
        float r = kv[i] - sig_k * c;
        ss_r = fmaf(r, r, ss_r);
        rv[i] = r * tq_sign(d, 0xa3f19b27u);
    }
    float norm_r = sqrtf(tq_warp_sum(ss_r));
    tq_fwht_warp<DL>(rv, lane, inv_sqrt_d);
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        uint32_t ps = __ballot_sync(0xffffffffu, rv[i] >= 0.0f);
        if (lane == 0) kdst[1 + DL * BITS + i] = ps;
    }
    if (lane == 0) {
        __half2 hdr = __halves2half2(__float2half(sig_k), __float2half(norm_r * 1.2533141373f * inv_sqrt_d));
        kdst[0] = *reinterpret_cast<uint32_t*>(&hdr);
    }

    float vv[DL];
    float ss_v = 0.0f;
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        float x = v_in[in_off + d];
        ss_v = fmaf(x, x, ss_v);
        vv[i] = x * tq_sign(d, 0x51a7c3d9u);
    }
    float sig_v = sqrtf(tq_warp_sum(ss_v)) * inv_sqrt_d;
    float inv_sig_v = (sig_v > 1e-8f) ? (1.0f / sig_v) : 0.0f;
    tq_fwht_warp<DL>(vv, lane, inv_sqrt_d);
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int q = (BITS == 3) ? tq3_quant(vv[i] * inv_sig_v) : tq4_quant(vv[i] * inv_sig_v);
        uint32_t p0 = __ballot_sync(0xffffffffu, (q & 1) != 0);
        uint32_t p1 = __ballot_sync(0xffffffffu, (q & 2) != 0);
        uint32_t p2 = __ballot_sync(0xffffffffu, (q & 4) != 0);
        if (lane == 0) {
            vdst[1 + i * BITS + 0] = p0;
            vdst[1 + i * BITS + 1] = p1;
            vdst[1 + i * BITS + 2] = p2;
        }
        if (BITS == 4) {
            uint32_t p3 = __ballot_sync(0xffffffffu, (q & 8) != 0);
            if (lane == 0) vdst[1 + i * BITS + 3] = p3;
        }
    }
    if (lane == 0) {
        __half2 hdr = __halves2half2(__float2half(sig_v), __float2half(0.0f));
        vdst[0] = *reinterpret_cast<uint32_t*>(&hdr);
    }
}

template <int DL, int BITS>
__global__ void rad_llm_gqa_decode_tq_multi_k(
    const float* __restrict__ q,
    TqMultiConstPtrs16 k_ptrs,
    TqMultiConstPtrs16 v_ptrs,
    float* __restrict__ out,
    const int* __restrict__ d_kv_pos,
    int b_cnt, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap
) {
    int h = blockIdx.x;
    int u = blockIdx.y;
    if (h >= n_head || u >= b_cnt) return;
    int seq_len = d_kv_pos[u] + 1;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kh = h / (n_head / n_head_kv);
    int start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    float inv_sqrt_d = rsqrtf((float)dh);
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : LOG2E);
    uint32_t lmask = 1u << lane;

    const float* qh = q + ((size_t)u * n_head + h) * dh;
    float q1[DL];
    float q2[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
    }
    tq_fwht_warp<DL>(q1, lane, inv_sqrt_d);
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        q2[i] = q1[i] * tq_sign(d, 0xa3f19b27u);
    }
    tq_fwht_warp<DL>(q2, lane, inv_sqrt_d);

    const uint32_t* k_tq = k_ptrs.p[u];
    const uint32_t* v_tq = v_ptrs.p[u];
    int kw = tq_k_words(dh, BITS);
    int vw = tq_v_words(dh, BITS);
    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_w[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) o_w[i] = 0.0f;

    for (int pos = start + wid; pos < seq_len; pos += 4) {
        const uint32_t* kp = k_tq + ((size_t)pos * n_head_kv + kh) * kw;
        uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
        uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
        uint32_t kh_u = __shfl_sync(0xffffffffu, raw0, 0);
        __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
        float sk = __half2float(__low2half(kh2));
        float sr = __half2float(__high2half(kh2));
        float dm = 0.0f;
        float dr = 0.0f;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int b0 = 1 + i * BITS;
            uint32_t w0 = (b0 < 32) ? __shfl_sync(0xffffffffu, raw0, b0) : __shfl_sync(0xffffffffu, raw1, b0 - 32);
            uint32_t w1 = (b0 + 1 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 1) : __shfl_sync(0xffffffffu, raw1, b0 - 31);
            uint32_t w2 = (b0 + 2 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 2) : __shfl_sync(0xffffffffu, raw1, b0 - 30);
            float cv;
            if constexpr (BITS == 3) {
                cv = tq3_decode_bits(w0, w1, w2, lmask);
            } else {
                uint32_t w3 = (b0 + 3 < 32) ? __shfl_sync(0xffffffffu, raw0, b0 + 3) : __shfl_sync(0xffffffffu, raw1, b0 - 29);
                cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
            }
            dm = fmaf(q1[i], cv, dm);
            int ridx = 1 + DL * BITS + i;
            uint32_t qs = (ridx < 32) ? __shfl_sync(0xffffffffu, raw0, ridx) : __shfl_sync(0xffffffffu, raw1, ridx - 32);
            dr += (qs & lmask) ? q2[i] : -q2[i];
        }
        float dot = tq_warp_sum(fmaf(sk, dm, sr * dr));
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
        if (dot < m_w - 18.0f) continue;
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
            float cv;
            if constexpr (BITS == 3) {
                cv = tq3_decode_bits(w0, w1, w2, lmask);
            } else {
                uint32_t w3 = (b0 + 3 < 32) ? __shfl_sync(0xffffffffu, vr0, b0 + 3) : __shfl_sync(0xffffffffu, vr1, b0 - 29);
                cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
            }
            o_w[i] = fmaf(o_w[i], eo, esv * cv);
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][DL * 32];
    if (lane == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
#pragma unroll
    for (int i = 0; i < DL; ++i) sm_o[wid][lane * DL + i] = o_w[i];
    __syncthreads();
    if (wid == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = exp2f(sm_m[0] - mg), w1 = exp2f(sm_m[1] - mg), w2 = exp2f(sm_m[2] - mg), w3 = exp2f(sm_m[3] - mg);
        float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float fin[DL];
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            fin[i] = (sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3) * inv;
        }
        tq_fwht_warp<DL>(fin, lane, inv_sqrt_d);
        float* oh = out + ((size_t)u * n_head + h) * dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            oh[d] = fin[i] * tq_sign(d, 0x51a7c3d9u);
        }
    }
}

extern "C" {

int rad_llm_tq_store_kv_multi(
    void* s_v, const float* k_in, const float* v_in,
    uint32_t* const* k_ptrs, uint32_t* const* v_ptrs, const int* d_kv_pos,
    int b, int n_head_kv, int dh, int bits
) {
    if (b <= 0 || b > 256 || (dh != 64 && dh != 128 && dh != 256)) return -1;
    cudaStream_t s = (cudaStream_t)s_v;
    size_t kv_stride = (size_t)n_head_kv * (size_t)dh;
    for (int u0 = 0; u0 < b; u0 += 16) {
        int cnt = (b - u0 > 16) ? 16 : (b - u0);
        TqMultiPtrs16 kp{}, vp{};
        for (int i = 0; i < cnt; ++i) { kp.p[i] = k_ptrs[u0 + i]; vp.p[i] = v_ptrs[u0 + i]; }
        dim3 g(n_head_kv, cnt);
        const float* ku = k_in + (size_t)u0 * kv_stride;
        const float* vu = v_in + (size_t)u0 * kv_stride;
        if (bits == 3) {
            if (dh == 64) rad_llm_tq_store_kv_multi_k<2, 3><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh);
            else if (dh == 128) rad_llm_tq_store_kv_multi_k<4, 3><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh);
            else rad_llm_tq_store_kv_multi_k<8, 3><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh);
        } else {
            if (dh == 64) rad_llm_tq_store_kv_multi_k<2, 4><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh);
            else if (dh == 128) rad_llm_tq_store_kv_multi_k<4, 4><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh);
            else rad_llm_tq_store_kv_multi_k<8, 4><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh);
        }
    }
    return 0;
}

int rad_llm_gqa_decode_tq_multi(
    void* s_v, const float* q,
    const uint32_t* const* k_ptrs, const uint32_t* const* v_ptrs,
    float* out, const int* d_kv_pos, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits
) {
    if (b <= 0 || b > 256 || (dh != 64 && dh != 128 && dh != 256)) return -1;
    cudaStream_t s = (cudaStream_t)s_v;
    size_t stride = (size_t)n_head * (size_t)dh;
    if (dh == 256 && b <= 4 && g_cu_tq_sk_m && g_cu_tq_sk_l && g_cu_tq_sk_o) {
        for (int u = 0; u < b; ++u) {
            int rc = rad_llm_gqa_batch_tq_dpos(
                s_v, q + (size_t)u * stride, k_ptrs[u], v_ptrs[u], nullptr,
                out + (size_t)u * stride, d_kv_pos + u, 1,
                n_head, n_head_kv, dh, swa_window, softcap, bits, 0
            );
            if (rc != 0) break;
            if (u + 1 == b) return 0;
        }
    }
    for (int u0 = 0; u0 < b; u0 += 16) {
        int cnt = (b - u0 > 16) ? 16 : (b - u0);
        TqMultiConstPtrs16 kp{}, vp{};
        for (int i = 0; i < cnt; ++i) { kp.p[i] = k_ptrs[u0 + i]; vp.p[i] = v_ptrs[u0 + i]; }
        dim3 g(n_head, cnt);
        const float* qu = q + (size_t)u0 * stride;
        float* ou = out + (size_t)u0 * stride;
        if (bits == 3) {
            if (dh == 64) rad_llm_gqa_decode_tq_multi_k<2, 3><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap);
            else if (dh == 128) rad_llm_gqa_decode_tq_multi_k<4, 3><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap);
            else rad_llm_gqa_decode_tq_multi_k<8, 3><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap);
        } else {
            if (dh == 64) rad_llm_gqa_decode_tq_multi_k<2, 4><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap);
            else if (dh == 128) rad_llm_gqa_decode_tq_multi_k<4, 4><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap);
            else rad_llm_gqa_decode_tq_multi_k<8, 4><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap);
        }
    }
    return 0;
}

}
