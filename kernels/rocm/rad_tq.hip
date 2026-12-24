#include "rad_wmma_common.cuh"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

extern "C" int rad_rocm_kv_ring_mask(const void* ptr);
extern "C" void rad_rocm_invalidate_xi8(const void* xq);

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
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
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
static __device__ __forceinline__ void tq_store_kv_body(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint32_t* __restrict__ kdst,
    uint32_t* __restrict__ vdst,
    int lane, int dh
) {
    float inv_sqrt_d = rsqrtf((float)dh);
    float kv[DL];
    float ss_k = 0.0f;
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        float x = k_in[d];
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
        uint32_t p0 = (uint32_t)(__ballot((q & 1) != 0) & 0xffffffffull);
        uint32_t p1 = (uint32_t)(__ballot((q & 2) != 0) & 0xffffffffull);
        uint32_t p2 = (uint32_t)(__ballot((q & 4) != 0) & 0xffffffffull);
        if (lane == 0) {
            kdst[1 + i * BITS + 0] = p0;
            kdst[1 + i * BITS + 1] = p1;
            kdst[1 + i * BITS + 2] = p2;
        }
        if (BITS == 4) {
            uint32_t p3 = (uint32_t)(__ballot((q & 8) != 0) & 0xffffffffull);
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
        uint32_t ps = (uint32_t)(__ballot(rv[i] >= 0.0f) & 0xffffffffull);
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
        float x = v_in[d];
        ss_v = fmaf(x, x, ss_v);
        vv[i] = x * tq_sign(d, 0x51a7c3d9u);
    }
    float sig_v = sqrtf(tq_warp_sum(ss_v)) * inv_sqrt_d;
    float inv_sig_v = (sig_v > 1e-8f) ? (1.0f / sig_v) : 0.0f;
    tq_fwht_warp<DL>(vv, lane, inv_sqrt_d);
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int q = (BITS == 3) ? tq3_quant(vv[i] * inv_sig_v) : tq4_quant(vv[i] * inv_sig_v);
        uint32_t p0 = (uint32_t)(__ballot((q & 1) != 0) & 0xffffffffull);
        uint32_t p1 = (uint32_t)(__ballot((q & 2) != 0) & 0xffffffffull);
        uint32_t p2 = (uint32_t)(__ballot((q & 4) != 0) & 0xffffffffull);
        if (lane == 0) {
            vdst[1 + i * BITS + 0] = p0;
            vdst[1 + i * BITS + 1] = p1;
            vdst[1 + i * BITS + 2] = p2;
        }
        if (BITS == 4) {
            uint32_t p3 = (uint32_t)(__ballot((q & 8) != 0) & 0xffffffffull);
            if (lane == 0) vdst[1 + i * BITS + 3] = p3;
        }
    }
    if (lane == 0) {
        __half2 hdr = __halves2half2(__float2half(sig_v), __float2half(0.0f));
        vdst[0] = *reinterpret_cast<uint32_t*>(&hdr);
    }
}

template <int DL, int BITS>
__global__ void rad_llm_tq_store_kv_k(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    uint32_t* __restrict__ k_tq,
    uint32_t* __restrict__ v_tq,
    const int* __restrict__ d_kv_pos,
    int b_cnt, int n_head_kv, int dh, int ring_mask
) {
    int kh = blockIdx.x;
    int t = blockIdx.y;
    if (kh >= n_head_kv || t >= b_cnt) return;
    int pos = d_kv_pos[t];
    int slot = ring_mask ? (pos & ring_mask) : pos;
    size_t in_off = ((size_t)t * n_head_kv + kh) * dh;
    uint32_t* kdst = k_tq + ((size_t)slot * n_head_kv + kh) * tq_k_words(dh, BITS);
    uint32_t* vdst = v_tq + ((size_t)slot * n_head_kv + kh) * tq_v_words(dh, BITS);
    tq_store_kv_body<DL, BITS>(k_in + in_off, v_in + in_off, kdst, vdst, threadIdx.x, dh);
}

template <int DL, int BITS>
__global__ void rad_llm_gqa_decode_tq_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    float* __restrict__ out,
    int seq_len, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int ring_mask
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
        int slot = ring_mask ? (pos & ring_mask) : pos;
        const uint32_t* kp = k_tq + ((size_t)slot * n_head_kv + kh) * kw;
        uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
        uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
        uint32_t kh_u = __shfl(raw0, 0, 32);
        __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
        float sk = __half2float(__low2half(kh2));
        float sr = __half2float(__high2half(kh2));
        float dm = 0.0f;
        float dr = 0.0f;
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
            float cv = (BITS == 3) ? TQ3_C[q_idx] : TQ4_C[q_idx];
            dm = fmaf(q1[i], cv, dm);
            int ridx = 1 + DL * BITS + i;
            uint32_t qs = (ridx < 32) ? __shfl(raw0, ridx, 32) : __shfl(raw1, ridx - 32, 32);
            dr += (qs & lmask) ? q2[i] : -q2[i];
        }
        float dot = tq_warp_sum(fmaf(sk, dm, sr * dr));
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
        if (dot < m_w - 18.0f) continue;
        const uint32_t* vp = v_tq + ((size_t)slot * n_head_kv + kh) * vw;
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

template <int DL, int BITS>
__global__ void rad_llm_gqa_batch_tq_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int is_tree, int ring_mask
) {
    int kh = blockIdx.x;
    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qi = blockIdx.y * 4 + wid;
    if (kh >= n_head_kv || qi >= total_q) return;
    int t = qi / gqa;
    int h = kh * gqa + (qi % gqa);
    int end = is_tree ? (pos0 + b_cnt) : (pos0 + t + 1);
    int start = (swa_window > 0 && end > swa_window) ? (end - swa_window) : 0;
    float inv_sqrt_d = rsqrtf((float)dh);
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : LOG2E);
    uint64_t anc = (is_tree && d_tree_anc != nullptr) ? d_tree_anc[t] : ~0ULL;
    uint32_t lmask = 1u << lane;

    const float* qh = q + ((size_t)t * n_head + h) * dh;
    float q1[DL];
    float q2[DL];
    float o_reg[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
        o_reg[i] = 0.0f;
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
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s = start; s < end; ++s) {
        if (is_tree && s >= pos0) {
            int j = s - pos0;
            if (((anc >> (uint32_t)j) & 1ULL) == 0ULL) continue;
        }
        int slot = ring_mask ? (s & ring_mask) : s;
        const uint32_t* kp = k_tq + ((size_t)slot * n_head_kv + kh) * kw;
        uint32_t kh_u = kp[0];
        __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
        float sk = __half2float(__low2half(kh2));
        float sr = __half2float(__high2half(kh2));
        float dm = 0.0f;
        float dr = 0.0f;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int q_idx = ((kp[1 + i * BITS + 0] & lmask) ? 1 : 0)
                      | ((kp[1 + i * BITS + 1] & lmask) ? 2 : 0)
                      | ((kp[1 + i * BITS + 2] & lmask) ? 4 : 0);
            if (BITS == 4) {
                q_idx |= ((kp[1 + i * BITS + 3] & lmask) ? 8 : 0);
            }
            float cv = (BITS == 3) ? TQ3_C[q_idx] : TQ4_C[q_idx];
            dm = fmaf(q1[i], cv, dm);
            uint32_t qs = kp[1 + DL * BITS + i];
            dr += (qs & lmask) ? q2[i] : -q2[i];
        }
        float dot = tq_warp_sum(fmaf(sk, dm, sr * dr));
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
        const uint32_t* vp = v_tq + ((size_t)slot * n_head_kv + kh) * vw;
        uint32_t vh_u = vp[0];
        float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
        if (dot > m_loc) {
            float eo = exp2f(m_loc - dot);
            l_loc = fmaf(l_loc, eo, 1.0f);
            m_loc = dot;
#pragma unroll
            for (int i = 0; i < DL; ++i) {
                int v_idx = ((vp[1 + i * BITS + 0] & lmask) ? 1 : 0)
                          | ((vp[1 + i * BITS + 1] & lmask) ? 2 : 0)
                          | ((vp[1 + i * BITS + 2] & lmask) ? 4 : 0);
                if (BITS == 4) {
                    v_idx |= ((vp[1 + i * BITS + 3] & lmask) ? 8 : 0);
                }
                float cv = (BITS == 3) ? TQ3_C[v_idx] : TQ4_C[v_idx];
                o_reg[i] = fmaf(o_reg[i], eo, sv * cv);
            }
        } else {
            float ec = exp2f(dot - m_loc);
            l_loc += ec;
            float esv = ec * sv;
#pragma unroll
            for (int i = 0; i < DL; ++i) {
                int v_idx = ((vp[1 + i * BITS + 0] & lmask) ? 1 : 0)
                          | ((vp[1 + i * BITS + 1] & lmask) ? 2 : 0)
                          | ((vp[1 + i * BITS + 2] & lmask) ? 4 : 0);
                if (BITS == 4) {
                    v_idx |= ((vp[1 + i * BITS + 3] & lmask) ? 8 : 0);
                }
                float cv = (BITS == 3) ? TQ3_C[v_idx] : TQ4_C[v_idx];
                o_reg[i] = fmaf(esv, cv, o_reg[i]);
            }
        }
    }
    float inv = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
#pragma unroll
    for (int i = 0; i < DL; ++i) o_reg[i] *= inv;
    tq_fwht_warp<DL>(o_reg, lane, inv_sqrt_d);
    float* oh = out + ((size_t)t * n_head + h) * dh;
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        oh[d] = o_reg[i] * tq_sign(d, 0x51a7c3d9u);
    }
}

extern "C" __global__ void rad_llm_tq_compact_tree_k(
    uint32_t* __restrict__ k_tq,
    uint32_t* __restrict__ v_tq,
    const int* __restrict__ d_path,
    int pos0, int n_head_kv, int kw, int vw, int n_acc, int ring_mask
) {
    int h = blockIdx.x;
    int w0 = threadIdx.x;
    if (h >= n_head_kv) return;
    for (int step = 1; step < n_acc; ++step) {
        int src = d_path[step];
        if (src == step) continue;
        int s_slot = ring_mask ? ((pos0 + src) & ring_mask) : (pos0 + src);
        int d_slot = ring_mask ? ((pos0 + step) & ring_mask) : (pos0 + step);
        size_t ks = ((size_t)s_slot * n_head_kv + h) * kw;
        size_t kd = ((size_t)d_slot * n_head_kv + h) * kw;
        for (int w = w0; w < kw; w += blockDim.x) k_tq[kd + w] = k_tq[ks + w];
        size_t vs = ((size_t)s_slot * n_head_kv + h) * vw;
        size_t vd = ((size_t)d_slot * n_head_kv + h) * vw;
        for (int w = w0; w < vw; w += blockDim.x) v_tq[vd + w] = v_tq[vs + w];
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

static __device__ __forceinline__ void tq_split_params(
    int start_all, int end_all, int n_splits, int& s_base, int& chunk, int& eff_splits
) {
    int span = end_all - start_all;
    if (span <= 0) {
        s_base = start_all;
        chunk = 64;
        eff_splits = 1;
        return;
    }
    int b64 = start_all & ~63;
    if (n_splits >= 16 && end_all - b64 <= 1024) {
        s_base = b64;
        chunk = 64;
        int es = (end_all - b64 + 63) >> 6;
        eff_splits = (es > n_splits) ? n_splits : ((es < 1) ? 1 : es);
        return;
    }
    int b128 = start_all & ~127;
    if (n_splits >= 16 && end_all - b128 <= 2048) {
        s_base = b128;
        chunk = 128;
        int es = (end_all - b128 + 127) >> 7;
        eff_splits = (es > n_splits) ? n_splits : ((es < 1) ? 1 : es);
        return;
    }
    int b256 = start_all & ~255;
    if (n_splits >= 16 && end_all - b256 <= 4096) {
        s_base = b256;
        chunk = 256;
        int es = (end_all - b256 + 255) >> 8;
        eff_splits = (es > n_splits) ? n_splits : ((es < 1) ? 1 : es);
        return;
    }
    int es = (span >= 8192) ? n_splits
        : (span >= 2048 ? 32 : (span >= 512 ? 16 : (span >= 128 ? 8 : 4)));
    if (es > n_splits) es = n_splits;
    if (es < 1) es = 1;
    s_base = start_all;
    eff_splits = es;
    chunk = (span + es - 1) / es;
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
    int swa_window, float softcap, int is_tree, int n_splits, int ring_mask
) {
    if (d_pos0 != nullptr) pos0 = d_pos0[0];
    int kh = blockIdx.x;
    int sp = blockIdx.z;
    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int qi = blockIdx.y * 8 + wid;
    bool active = (kh < n_head_kv && qi < total_q);
    int t = active ? (qi / gqa) : 0;
    int h = active ? (kh * gqa + (qi % gqa)) : 0;
    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int s_base, chunk, eff_splits;
    tq_split_params(start_all, end_all, n_splits, s_base, chunk, eff_splits);
    if (sp >= eff_splits) return;
    int s_beg = s_base + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);
    if (s_beg >= s_end) {
        if (active && lane == 0) {
            size_t sidx = ((size_t)t * n_head + h) * (size_t)n_splits + (size_t)sp;
            sk_m[sidx] = -1e30f;
            sk_l[sidx] = 0.0f;
        }
        return;
    }
    int q_end = is_tree ? end_all : (pos0 + t + 1);
    int q_start = (swa_window > 0 && q_end > swa_window) ? (q_end - swa_window) : 0;
    float inv_sqrt_d = rsqrtf((float)dh);
    const float LOG2E = 1.4426950408889634f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : LOG2E);
    uint64_t anc = (active && is_tree && d_tree_anc != nullptr) ? d_tree_anc[t] : ~0ULL;
    uint32_t lmask = 1u << lane;

    float q1[DL];
    float q2[DL];
    float o_reg[DL];
    if (active) {
        const float* qh = q + ((size_t)t * n_head + h) * dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
            o_reg[i] = 0.0f;
        }
        tq_fwht_warp<DL>(q1, lane, inv_sqrt_d);
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            q2[i] = q1[i] * tq_sign(d, 0xa3f19b27u);
        }
        tq_fwht_warp<DL>(q2, lane, inv_sqrt_d);
    } else {
#pragma unroll
        for (int i = 0; i < DL; ++i) { q1[i] = 0.0f; q2[i] = 0.0f; o_reg[i] = 0.0f; }
    }

    int kw = tq_k_words(dh, BITS);
    int vw = tq_v_words(dh, BITS);
    __shared__ uint32_t sm_k[8][42];
    __shared__ uint32_t sm_v[8][34];
    __shared__ uint32_t sm_vneed;

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s0 = s_beg; s0 < s_end; s0 += 8) {
        if (tid == 0) sm_vneed = 0u;
        int s_load = s0 + wid;
        if (s_load < s_end) {
            int slot = ring_mask ? (s_load & ring_mask) : s_load;
            const uint32_t* kp = k_tq + ((size_t)slot * n_head_kv + kh) * kw;
            for (int w = lane; w < kw; w += 32) sm_k[wid][w] = kp[w];
        }
        __syncthreads();
        int tile_n = min(8, s_end - s0);
        float dots[8];
        uint32_t w_mask = 0u;
        float m_tile = m_loc;
        if (active) {
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s < q_start || s >= q_end || (is_tree && s >= pos0 && (((anc >> (uint32_t)(s - pos0)) & 1ULL) == 0ULL))) {
                    dots[k] = -1e30f;
                    continue;
                }
                const uint32_t* kp = sm_k[k];
                uint32_t kh_u = kp[0];
                __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
                float sk = __half2float(__low2half(kh2));
                float sr = __half2float(__high2half(kh2));
                float dm = 0.0f;
                float dr = 0.0f;
#pragma unroll
                for (int i = 0; i < DL; ++i) {
                    float cv = (BITS == 3)
                        ? tq3_decode_bits(kp[1 + i * 3 + 0], kp[1 + i * 3 + 1], kp[1 + i * 3 + 2], lmask)
                        : tq4_decode_bits(kp[1 + i * 4 + 0], kp[1 + i * 4 + 1], kp[1 + i * 4 + 2], kp[1 + i * 4 + 3], lmask);
                    dm = fmaf(q1[i], cv, dm);
                    uint32_t qs = kp[1 + DL * BITS + i];
                    dr += (qs & lmask) ? q2[i] : -q2[i];
                }
                float dot = tq_warp_sum(fmaf(sk, dm, sr * dr));
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                dots[k] = dot;
                if (dot > m_tile) m_tile = dot;
            }
            if (m_tile > -1e29f) {
                float thresh = m_tile - 18.0f;
                for (int k = 0; k < tile_n; ++k) {
                    if (dots[k] >= thresh) w_mask |= (1u << k);
                }
            }
            if (lane == 0 && w_mask) atomicOr(&sm_vneed, w_mask);
        }
        __syncthreads();
        uint32_t vneed = sm_vneed;
        if (vneed != 0u) {
            if (wid < tile_n && ((vneed >> wid) & 1u)) {
                int vslot = ring_mask ? ((s0 + wid) & ring_mask) : (s0 + wid);
                const uint32_t* vp = v_tq + ((size_t)vslot * n_head_kv + kh) * vw;
                for (int w = lane; w < vw; w += 32) sm_v[wid][w] = vp[w];
            }
            __syncthreads();
            if (active && w_mask != 0u) {
                if (m_tile > m_loc) {
                    float eo = (m_loc > -1e29f) ? exp2f(m_loc - m_tile) : 0.0f;
                    l_loc *= eo;
#pragma unroll
                    for (int i = 0; i < DL; ++i) o_reg[i] *= eo;
                    m_loc = m_tile;
                }
                for (int k = 0; k < tile_n; ++k) {
                    if (((w_mask >> k) & 1u) == 0u) continue;
                    float ec = exp2f(dots[k] - m_loc);
                    l_loc += ec;
                    const uint32_t* vp = sm_v[k];
                    uint32_t vh_u = vp[0];
                    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
                    float esv = ec * sv;
#pragma unroll
                    for (int i = 0; i < DL; ++i) {
                        float cv = (BITS == 3)
                            ? tq3_decode_bits(vp[1 + i * 3 + 0], vp[1 + i * 3 + 1], vp[1 + i * 3 + 2], lmask)
                            : tq4_decode_bits(vp[1 + i * 4 + 0], vp[1 + i * 4 + 1], vp[1 + i * 4 + 2], vp[1 + i * 4 + 3], lmask);
                        o_reg[i] = fmaf(esv, cv, o_reg[i]);
                    }
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }
    if (active) {
        size_t sidx = ((size_t)t * n_head + h) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            sk_m[sidx] = m_loc;
            sk_l[sidx] = l_loc;
        }
        float* op = sk_o + sidx * (size_t)dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) op[lane * DL + i] = o_reg[i];
    }
}

template <int DL>
__global__ void rad_llm_gqa_tq_splitk_reduce_k(
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    const float* __restrict__ sk_o,
    float* __restrict__ out,
    int pos0, const int* __restrict__ d_pos0, int b_cnt, int swa_window,
    int n_head, int dh, int n_splits
) {
    if (d_pos0 != nullptr) pos0 = d_pos0[0];
    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int s_base, chunk, eff_splits;
    tq_split_params(start_all, end_all, n_splits, s_base, chunk, eff_splits);
    (void)s_base;
    (void)chunk;
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    size_t base = ((size_t)t * n_head + h) * (size_t)n_splits;
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][256];
    float m_w = -1e30f;
    for (int sp = wid; sp < eff_splits; sp += 4) {
        float ms = sk_m[base + sp];
        if (ms > m_w) m_w = ms;
    }
    if (lane == 0) sm_m[wid] = m_w;
    __syncthreads();
    float m_max = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float l_w = 0.0f;
    float fin[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) fin[i] = 0.0f;
    for (int sp = wid; sp < eff_splits; sp += 4) {
        float ls = sk_l[base + sp];
        if (ls > 0.0f) {
            float w = exp2f(sk_m[base + sp] - m_max);
            l_w += ls * w;
            const float* op = sk_o + (base + sp) * (size_t)dh;
#pragma unroll
            for (int i = 0; i < DL; ++i) fin[i] = fmaf(w, op[lane * DL + i], fin[i]);
        }
    }
    if (lane == 0) sm_l[wid] = l_w;
#pragma unroll
    for (int i = 0; i < DL; ++i) sm_o[wid][lane * DL + i] = fin[i];
    __syncthreads();
    if (wid == 0) {
        float l_sum = sm_l[0] + sm_l[1] + sm_l[2] + sm_l[3];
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

extern "C" int rad_rocm_gqa_decode_tq_splitk_dh256(hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq, float* sk_m, float* sk_l, float* sk_o, int pos0, const int* d_pos0, int b, int n_head, int n_head_kv, int swa_window, float softcap, int bits, int n_splits);
extern "C" int rad_rocm_gqa_decode_tq_multi_splitk_dh256(hipStream_t s, const float* q, const uint32_t* const* k_ptrs, const uint32_t* const* v_ptrs, float* sk_m, float* sk_l, float* sk_o, float* out, const int* d_kv_pos, int b, int n_head, int n_head_kv, int swa_window, float softcap, int bits, int n_splits);

static float* g_tq_sk_m = nullptr;
static float* g_tq_sk_l = nullptr;
static float* g_tq_sk_o = nullptr;
static size_t g_tq_sk_cap_ml = 0;
static size_t g_tq_sk_cap_o = 0;

static void ensure_tq_splitk(hipStream_t s, size_t need_ml, size_t need_o) {
    if (need_ml > g_tq_sk_cap_ml || need_o > g_tq_sk_cap_o) {
        (void)hipStreamSynchronize(s);
    }
    if (need_ml > g_tq_sk_cap_ml) {
        if (g_tq_sk_m) (void)hipFree(g_tq_sk_m);
        if (g_tq_sk_l) (void)hipFree(g_tq_sk_l);
        size_t alloc_ml = need_ml < 32768ULL ? 32768ULL : need_ml;
        (void)hipMalloc(&g_tq_sk_m, alloc_ml * sizeof(float));
        (void)hipMalloc(&g_tq_sk_l, alloc_ml * sizeof(float));
        g_tq_sk_cap_ml = alloc_ml;
    }
    if (need_o > g_tq_sk_cap_o) {
        if (g_tq_sk_o) (void)hipFree(g_tq_sk_o);
        size_t alloc_o = need_o < (32768ULL * 256ULL) ? (32768ULL * 256ULL) : need_o;
        (void)hipMalloc(&g_tq_sk_o, alloc_o * sizeof(float));
        g_tq_sk_cap_o = alloc_o;
    }
}

extern "C" {

int rad_llm_gqa_batch_tq(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, float* out, int pos0, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits, int is_tree
);

int rad_llm_tq_store_kv(
    hipStream_t s, const float* k_in, const float* v_in,
    uint32_t* k_tq, uint32_t* v_tq, const int* d_kv_pos,
    int b, int n_head_kv, int dh, int bits
) {
    int ring_mask = rad_rocm_kv_ring_mask(k_tq);
    dim3 g(n_head_kv, b);
    if (bits == 3) {
        if (dh == 64) rad_llm_tq_store_kv_k<2, 3><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh, ring_mask);
        else if (dh == 128) rad_llm_tq_store_kv_k<4, 3><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh, ring_mask);
        else if (dh == 256) rad_llm_tq_store_kv_k<8, 3><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh, ring_mask);
        else return -1;
    } else {
        if (dh == 64) rad_llm_tq_store_kv_k<2, 4><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh, ring_mask);
        else if (dh == 128) rad_llm_tq_store_kv_k<4, 4><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh, ring_mask);
        else if (dh == 256) rad_llm_tq_store_kv_k<8, 4><<<g, 32, 0, s>>>(k_in, v_in, k_tq, v_tq, d_kv_pos, b, n_head_kv, dh, ring_mask);
        else return -1;
    }
    return 0;
}

int rad_llm_gqa_decode_tq(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    float* out, int seq_len, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int bits
) {
    rad_rocm_invalidate_xi8(out);
    int ring_mask = rad_rocm_kv_ring_mask(k_tq);
    int eff_len = (swa_window > 0 && seq_len > swa_window) ? swa_window : seq_len;
    if (eff_len >= 1 && n_head >= n_head_kv && (n_head % n_head_kv) == 0 && (dh == 64 || dh == 128 || dh == 256)) {
        return rad_llm_gqa_batch_tq(s, q, k_tq, v_tq, nullptr, out, seq_len - 1, 1, n_head, n_head_kv, dh, swa_window, softcap, bits, 0);
    }
    if (bits == 3) {
        if (dh == 64) rad_llm_gqa_decode_tq_k<2, 3><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
        else if (dh == 128) rad_llm_gqa_decode_tq_k<4, 3><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
        else if (dh == 256) rad_llm_gqa_decode_tq_k<8, 3><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
        else return -1;
    } else {
        if (dh == 64) rad_llm_gqa_decode_tq_k<2, 4><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
        else if (dh == 128) rad_llm_gqa_decode_tq_k<4, 4><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
        else if (dh == 256) rad_llm_gqa_decode_tq_k<8, 4><<<n_head, 128, 0, s>>>(q, k_tq, v_tq, out, seq_len, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
        else return -1;
    }
    return 0;
}

}

template <int BITS>
__launch_bounds__(128, 4)
__global__ void rad_llm_gqa_batch_tq_wmma_dh128_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int ring_mask
) {
    int kh = blockIdx.x;
    int q_blk = blockIdx.y * 16;
    int gqa = n_head / n_head_kv;
    int g_grp = blockIdx.z * 4;
    if (kh >= n_head_kv || q_blk >= b_cnt || g_grp >= gqa) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int g_loc = g_grp + wid;
    bool vh = (g_loc < gqa);
    int stride_q = n_head * 128;
    int q_idx = q_blk + col;
    bool vq = vh && (q_idx < b_cnt);
    int q_pos = pos0 + q_idx;
    int win_lo_q = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;

    int min_q_pos = pos0 + q_blk;
    int max_q_pos = pos0 + min(q_blk + 15, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window)
        ? (ring_mask ? (min_q_pos + 1 - swa_window) : ((min_q_pos + 1 - swa_window) & ~15))
        : 0;
    int k_end = max_q_pos + 1;

    float inv_sqrt_d = rsqrtf(128.0f);
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : LOG2E);
    uint32_t lmask = 1u << lane;

    __shared__ union {
        struct {
            _Float16 km[16][136];
            _Float16 kr[16][136];
        } k2;
        _Float16 vt[128][24];
        float of[16][128];
    } sm_kv;
    __shared__ uint32_t sm_vneed;

    wmma_h8_v q1_reg[8];
    wmma_h8_v q2_reg[8];

    for (int p = 0; p < 4; ++p) {
        int gp = g_grp + p;
        bool vhp = (gp < gqa);
        int hp = kh * gqa + min(gp, gqa - 1);
        for (int sub = 0; sub < 4; ++sub) {
            int qi = wid + sub * 4;
            int t = q_blk + qi;
            if (vhp && t < b_cnt) {
                const float* qh = q + (size_t)t * stride_q + (size_t)hp * 128u;
                float q1[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int d = lane * 4 + i;
                    q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
                }
                tq_fwht_warp<4>(q1, lane, inv_sqrt_d);
                _Float16 h1[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h1[i] = (_Float16)q1[i];
                *reinterpret_cast<uint2*>(&sm_kv.k2.km[qi][lane * 4]) = *reinterpret_cast<const uint2*>(h1);
                float q2[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int d = lane * 4 + i;
                    q2[i] = (float)h1[i] * tq_sign(d, 0xa3f19b27u);
                }
                tq_fwht_warp<4>(q2, lane, inv_sqrt_d);
                _Float16 h2[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h2[i] = (_Float16)q2[i];
                *reinterpret_cast<uint2*>(&sm_kv.k2.kr[qi][lane * 4]) = *reinterpret_cast<const uint2*>(h2);
            } else {
                *reinterpret_cast<uint2*>(&sm_kv.k2.km[qi][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sm_kv.k2.kr[qi][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
        if (wid == p) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = db * 16 + half * 8;
                uint4 v1 = *reinterpret_cast<const uint4*>(&sm_kv.k2.km[col][dbase]);
                uint4 v2 = *reinterpret_cast<const uint4*>(&sm_kv.k2.kr[col][dbase]);
                q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v1);
                q2_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v2);
            }
        }
        __syncthreads();
    }

    int kw = tq_k_words(128, BITS);
    int vw = tq_v_words(128, BITS);
    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k_base = k_start; k_base < k_end; k_base += 16) {
        int n_kv = min(16, k_end - k_base);
        if (tid == 0) sm_vneed = 0u;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            if (tk < n_kv) {
                int ks = k_base + tk;
                int slot = ring_mask ? (ks & ring_mask) : ks;
                const uint32_t* kp = k_tq + ((size_t)slot * n_head_kv + kh) * kw;
                uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
                uint32_t kh_u = __shfl(raw0, 0, 32);
                __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
                float sk = __half2float(__low2half(kh2));
                float sr = __half2float(__high2half(kh2));
                _Float16 sr_p = (_Float16)sr;
                _Float16 sr_n = (_Float16)(-sr);
                _Float16 hm[4];
                _Float16 hr[4];
                if constexpr (BITS == 3) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int b0 = 1 + i * 3;
                        uint32_t w0 = __shfl(raw0, b0, 32);
                        uint32_t w1 = __shfl(raw0, b0 + 1, 32);
                        uint32_t w2 = __shfl(raw0, b0 + 2, 32);
                        hm[i] = (_Float16)(sk * tq3_decode_bits(w0, w1, w2, lmask));
                        uint32_t rw = __shfl(raw0, 13 + i, 32);
                        hr[i] = (rw & lmask) ? sr_p : sr_n;
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int b0 = 1 + i * 4;
                        uint32_t w0 = __shfl(raw0, b0, 32);
                        uint32_t w1 = __shfl(raw0, b0 + 1, 32);
                        uint32_t w2 = __shfl(raw0, b0 + 2, 32);
                        uint32_t w3 = __shfl(raw0, b0 + 3, 32);
                        hm[i] = (_Float16)(sk * tq4_decode_bits(w0, w1, w2, w3, lmask));
                        uint32_t rw = __shfl(raw0, 17 + i, 32);
                        hr[i] = (rw & lmask) ? sr_p : sr_n;
                    }
                }
                *reinterpret_cast<uint2*>(&sm_kv.k2.km[tk][lane * 4]) = *reinterpret_cast<const uint2*>(hm);
                *reinterpret_cast<uint2*>(&sm_kv.k2.kr[tk][lane * 4]) = *reinterpret_cast<const uint2*>(hr);
            } else {
                *reinterpret_cast<uint2*>(&sm_kv.k2.km[tk][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sm_kv.k2.kr[tk][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int dbase = db * 16 + half * 8;
            uint4 vm = *reinterpret_cast<const uint4*>(&sm_kv.k2.km[col][dbase]);
            uint4 vr = *reinterpret_cast<const uint4*>(&sm_kv.k2.kr[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vm), q1_reg[db], s_v);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vr), q2_reg[db], s_v);
        }

        float local_max = -1e30f;
        float sc_arr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            int ks = k_base + tk;
            bool ok = vq && (tk < n_kv) && (ks <= q_pos) && (ks >= win_lo_q);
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
        uint32_t tmask = 0u;
        if (vq && tile_max > -1e29f && tile_max >= m_new - 18.0f) {
            float thr = m_new - 18.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
        if (lane == 0 && tmask) atomicOr(&sm_vneed, tmask);
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed != 0u) {
#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                if (tk < n_kv && ((vneed >> tk) & 1u)) {
                    int ks = k_base + tk;
                    int slot = ring_mask ? (ks & ring_mask) : ks;
                    const uint32_t* vp = v_tq + ((size_t)slot * n_head_kv + kh) * vw;
                    uint32_t vr0 = (lane < vw) ? vp[lane] : 0u;
                    uint32_t vh_u = __shfl(vr0, 0, 32);
                    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
                    if constexpr (BITS == 3) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int b0 = 1 + i * 3;
                            uint32_t w0 = __shfl(vr0, b0, 32);
                            uint32_t w1 = __shfl(vr0, b0 + 1, 32);
                            uint32_t w2 = __shfl(vr0, b0 + 2, 32);
                            sm_kv.vt[lane * 4 + i][tk] = (_Float16)(sv * tq3_decode_bits(w0, w1, w2, lmask));
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int b0 = 1 + i * 4;
                            uint32_t w0 = __shfl(vr0, b0, 32);
                            uint32_t w1 = __shfl(vr0, b0 + 1, 32);
                            uint32_t w2 = __shfl(vr0, b0 + 2, 32);
                            uint32_t w3 = __shfl(vr0, b0 + 3, 32);
                            sm_kv.vt[lane * 4 + i][tk] = (_Float16)(sv * tq4_decode_bits(w0, w1, w2, w3, lmask));
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) sm_kv.vt[lane * 4 + i][tk] = (_Float16)0.0f;
                }
            }
            __syncthreads();

            if (tmask != 0u) {
                bool need_rescale = (m_q > -1e29f && m_new > m_q);
                float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
                wmma_h8_v p_reg;
                float local_sum = 0.0f;
                float p_thr = m_new - 18.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int tk = half * 8 + i;
                    float p = (((vneed >> tk) & 1u) && sc_arr[i] >= p_thr && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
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
                    int d_row = db * 16 + col;
                    uint4 vv = *reinterpret_cast<const uint4*>(&sm_kv.vt[d_row][half * 8]);
                    o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vv), p_reg, o_acc[db]);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    for (int p = 0; p < 4; ++p) {
        if (wid == p && vq) {
            float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
            float* dst = sm_kv.of[col];
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int i = 0; i < 8; ++i) dst[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
            }
        }
        __syncthreads();
        int gp = g_grp + p;
        if (gp < gqa) {
            int hp = kh * gqa + gp;
            for (int sub = 0; sub < 4; ++sub) {
                int qi = wid + sub * 4;
                int t = q_blk + qi;
                if (t < b_cnt) {
                    const float* src = sm_kv.of[qi];
                    float o_rot[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) o_rot[i] = src[lane * 4 + i];
                    tq_fwht_warp<4>(o_rot, lane, inv_sqrt_d);
                    float* oh = out + (size_t)t * stride_q + (size_t)hp * 128u;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int d = lane * 4 + i;
                        oh[d] = o_rot[i] * tq_sign(d, 0x51a7c3d9u);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int BITS>
__launch_bounds__(128, 2)
__global__ void rad_llm_gqa_batch_tq_wmma_dh256_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int ring_mask
) {
    int kh = blockIdx.x;
    int q_blk = blockIdx.y * 16;
    int gqa = n_head / n_head_kv;
    int g_grp = blockIdx.z * 2;
    if (kh >= n_head_kv || q_blk >= b_cnt || g_grp >= gqa) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int pair = wid >> 1;
    int dh_h = wid & 1;
    int g_loc = g_grp + pair;
    bool vh = (g_loc < gqa);
    int h = kh * gqa + min(g_loc, gqa - 1);
    int stride_q = n_head * 256;
    int q_idx = q_blk + col;
    bool vq = vh && (q_idx < b_cnt);
    int q_pos = pos0 + q_idx;
    int win_lo_q = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;

    int min_q_pos = pos0 + q_blk;
    int max_q_pos = pos0 + min(q_blk + 15, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window)
        ? (ring_mask ? (min_q_pos + 1 - swa_window) : ((min_q_pos + 1 - swa_window) & ~15))
        : 0;
    int k_end = max_q_pos + 1;

    float inv_sqrt_d = rsqrtf(256.0f);
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : LOG2E);
    uint32_t lmask = 1u << lane;

    __shared__ union {
        struct {
            _Float16 km[16][264];
            _Float16 kr[16][264];
        } k2;
        _Float16 vt[256][24];
        float of[16][256];
    } sm_kv;
    __shared__ float sm_s[2][2][16][18];
    __shared__ uint32_t sm_vneed;

    wmma_h8_v q1_reg[8];
    wmma_h8_v q2_reg[8];
    int d_off = dh_h * 128;

    for (int p = 0; p < 2; ++p) {
        int gp = g_grp + p;
        bool vhp = (gp < gqa);
        int hp = kh * gqa + min(gp, gqa - 1);
        for (int sub = 0; sub < 4; ++sub) {
            int qi = wid + sub * 4;
            int t = q_blk + qi;
            if (vhp && t < b_cnt) {
                const float* qh = q + (size_t)t * stride_q + (size_t)hp * 256u;
                float q1[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int d = lane * 8 + i;
                    q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
                }
                tq_fwht_warp<8>(q1, lane, inv_sqrt_d);
                wmma_h8_v h1;
#pragma unroll
                for (int i = 0; i < 8; ++i) h1[i] = (_Float16)q1[i];
                *reinterpret_cast<uint4*>(&sm_kv.k2.km[qi][lane * 8]) = *reinterpret_cast<const uint4*>(&h1);
                float q2[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int d = lane * 8 + i;
                    q2[i] = (float)h1[i] * tq_sign(d, 0xa3f19b27u);
                }
                tq_fwht_warp<8>(q2, lane, inv_sqrt_d);
                wmma_h8_v h2;
#pragma unroll
                for (int i = 0; i < 8; ++i) h2[i] = (_Float16)q2[i];
                *reinterpret_cast<uint4*>(&sm_kv.k2.kr[qi][lane * 8]) = *reinterpret_cast<const uint4*>(&h2);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv.k2.km[qi][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_kv.k2.kr[qi][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (pair == p) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = d_off + db * 16 + half * 8;
                uint4 v1 = *reinterpret_cast<const uint4*>(&sm_kv.k2.km[col][dbase]);
                uint4 v2 = *reinterpret_cast<const uint4*>(&sm_kv.k2.kr[col][dbase]);
                q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v1);
                q2_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v2);
            }
        }
        __syncthreads();
    }

    int kw = tq_k_words(256, BITS);
    int vw = tq_v_words(256, BITS);
    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k_base = k_start; k_base < k_end; k_base += 16) {
        int n_kv = min(16, k_end - k_base);
        if (tid == 0) sm_vneed = 0u;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            if (tk < n_kv) {
                int ks = k_base + tk;
                int slot = ring_mask ? (ks & ring_mask) : ks;
                const uint32_t* kp = k_tq + ((size_t)slot * n_head_kv + kh) * kw;
                uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
                uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
                uint32_t kh_u = __shfl(raw0, 0, 32);
                __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
                float sk = __half2float(__low2half(kh2));
                float sr = __half2float(__high2half(kh2));
                _Float16 sr_p = (_Float16)sr;
                _Float16 sr_n = (_Float16)(-sr);
                wmma_h8_v hm;
                wmma_h8_v hr;
                if constexpr (BITS == 3) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * 3;
                        uint32_t w0 = __shfl(raw0, b0, 32);
                        uint32_t w1 = __shfl(raw0, b0 + 1, 32);
                        uint32_t w2 = __shfl(raw0, b0 + 2, 32);
                        hm[i] = (_Float16)(sk * tq3_decode_bits(w0, w1, w2, lmask));
                        int ridx = 25 + i;
                        uint32_t rw = (ridx < 32) ? __shfl(raw0, ridx, 32) : __shfl(raw1, ridx - 32, 32);
                        hr[i] = (rw & lmask) ? sr_p : sr_n;
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * 4;
                        uint32_t w0 = (b0 < 32) ? __shfl(raw0, b0, 32) : __shfl(raw1, b0 - 32, 32);
                        uint32_t w1 = (b0 + 1 < 32) ? __shfl(raw0, b0 + 1, 32) : __shfl(raw1, b0 - 31, 32);
                        uint32_t w2 = (b0 + 2 < 32) ? __shfl(raw0, b0 + 2, 32) : __shfl(raw1, b0 - 30, 32);
                        uint32_t w3 = (b0 + 3 < 32) ? __shfl(raw0, b0 + 3, 32) : __shfl(raw1, b0 - 29, 32);
                        hm[i] = (_Float16)(sk * tq4_decode_bits(w0, w1, w2, w3, lmask));
                        uint32_t rw = __shfl(raw1, 1 + i, 32);
                        hr[i] = (rw & lmask) ? sr_p : sr_n;
                    }
                }
                *reinterpret_cast<uint4*>(&sm_kv.k2.km[tk][lane * 8]) = *reinterpret_cast<const uint4*>(&hm);
                *reinterpret_cast<uint4*>(&sm_kv.k2.kr[tk][lane * 8]) = *reinterpret_cast<const uint4*>(&hr);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv.k2.km[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_kv.k2.kr[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int dbase = d_off + db * 16 + half * 8;
            uint4 vm = *reinterpret_cast<const uint4*>(&sm_kv.k2.km[col][dbase]);
            uint4 vr = *reinterpret_cast<const uint4*>(&sm_kv.k2.kr[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vm), q1_reg[db], s_v);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vr), q2_reg[db], s_v);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_s[pair][dh_h][col][half * 8 + i] = s_v[i];
        __syncthreads();

        float local_max = -1e30f;
        float sc_arr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            int ks = k_base + tk;
            bool ok = vq && (tk < n_kv) && (ks <= q_pos) && (ks >= win_lo_q);
            if (ok) {
                float sc = s_v[i] + sm_s[pair][dh_h ^ 1][col][tk];
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * LOG2E;
                sc_arr[i] = sc;
                local_max = fmaxf(local_max, sc);
            } else {
                sc_arr[i] = -1e30f;
            }
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        if (vq && tile_max > -1e29f && tile_max >= m_new - 18.0f) {
            float thr = m_new - 18.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
        if (dh_h == 0 && lane == 0 && tmask) atomicOr(&sm_vneed, tmask);
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed != 0u) {
#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                if (tk < n_kv && ((vneed >> tk) & 1u)) {
                    int ks = k_base + tk;
                    int slot = ring_mask ? (ks & ring_mask) : ks;
                    const uint32_t* vp = v_tq + ((size_t)slot * n_head_kv + kh) * vw;
                    uint32_t vr0 = (lane < vw) ? vp[lane] : 0u;
                    uint32_t vr1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
                    uint32_t vh_u = __shfl(vr0, 0, 32);
                    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
                    if constexpr (BITS == 3) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int b0 = 1 + i * 3;
                            uint32_t w0 = __shfl(vr0, b0, 32);
                            uint32_t w1 = __shfl(vr0, b0 + 1, 32);
                            uint32_t w2 = __shfl(vr0, b0 + 2, 32);
                            sm_kv.vt[lane * 8 + i][tk] = (_Float16)(sv * tq3_decode_bits(w0, w1, w2, lmask));
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int b0 = 1 + i * 4;
                            uint32_t w0 = (b0 < 32) ? __shfl(vr0, b0, 32) : __shfl(vr1, b0 - 32, 32);
                            uint32_t w1 = (b0 + 1 < 32) ? __shfl(vr0, b0 + 1, 32) : __shfl(vr1, b0 - 31, 32);
                            uint32_t w2 = (b0 + 2 < 32) ? __shfl(vr0, b0 + 2, 32) : __shfl(vr1, b0 - 30, 32);
                            uint32_t w3 = (b0 + 3 < 32) ? __shfl(vr0, b0 + 3, 32) : __shfl(vr1, b0 - 29, 32);
                            sm_kv.vt[lane * 8 + i][tk] = (_Float16)(sv * tq4_decode_bits(w0, w1, w2, w3, lmask));
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) sm_kv.vt[lane * 8 + i][tk] = (_Float16)0.0f;
                }
            }
            __syncthreads();

            if (tmask != 0u) {
                bool need_rescale = (m_q > -1e29f && m_new > m_q);
                float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
                wmma_h8_v p_reg;
                float local_sum = 0.0f;
                float p_thr = m_new - 18.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int tk = half * 8 + i;
                    float p = (((vneed >> tk) & 1u) && sc_arr[i] >= p_thr && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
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
                    int d_row = d_off + db * 16 + col;
                    uint4 vv = *reinterpret_cast<const uint4*>(&sm_kv.vt[d_row][half * 8]);
                    o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vv), p_reg, o_acc[db]);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    for (int p = 0; p < 2; ++p) {
        if (pair == p && vq) {
            float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
            float* dst = sm_kv.of[col] + d_off;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int i = 0; i < 8; ++i) dst[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
            }
        }
        __syncthreads();
        int gp = g_grp + p;
        if (gp < gqa) {
            int hp = kh * gqa + gp;
            for (int sub = 0; sub < 4; ++sub) {
                int qi = wid + sub * 4;
                int t = q_blk + qi;
                if (t < b_cnt) {
                    const float* src = sm_kv.of[qi];
                    float o_rot[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) o_rot[i] = src[lane * 8 + i];
                    tq_fwht_warp<8>(o_rot, lane, inv_sqrt_d);
                    float* oh = out + (size_t)t * stride_q + (size_t)hp * 256u;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int d = lane * 8 + i;
                        oh[d] = o_rot[i] * tq_sign(d, 0x51a7c3d9u);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int BITS>
__launch_bounds__(128, 2)
__global__ __launch_bounds__(128, 4) void rad_llm_gqa_batch_tq_splitk_wmma_dh256_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    int pos0, const int* __restrict__ d_pos0, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int is_tree, int n_splits, int ring_mask
) {
    if (d_pos0 != nullptr) pos0 = d_pos0[0];
    int kh = blockIdx.x;
    int sp = blockIdx.z;
    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int pair = wid >> 1;
    int dh_h = wid & 1;
    int qi_base = blockIdx.y * 32;
    int qi = qi_base + pair * 16 + col;
    bool vq = (kh < n_head_kv && qi < total_q);
    int t_q = vq ? (qi / gqa) : 0;
    int h_q = vq ? (kh * gqa + (qi % gqa)) : 0;

    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int s_base, chunk, eff_splits;
    tq_split_params(start_all, end_all, n_splits, s_base, chunk, eff_splits);
    if (sp >= eff_splits) return;
    int s_beg = s_base + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);

    if (s_beg >= s_end) {
        if (vq && dh_h == 0 && half == 0) {
            size_t sidx = ((size_t)t_q * n_head + h_q) * (size_t)n_splits + (size_t)sp;
            sk_m[sidx] = -1e30f;
            sk_l[sidx] = 0.0f;
        }
        return;
    }

    int q_end = is_tree ? end_all : (pos0 + t_q + 1);
    int q_start = (swa_window > 0 && q_end > swa_window) ? (q_end - swa_window) : 0;
    uint64_t anc_q = (vq && is_tree && d_tree_anc != nullptr) ? d_tree_anc[t_q] : ~0ULL;
    bool pair_active = (kh < n_head_kv && (qi_base + pair * 16) < total_q);

    float inv_sqrt_d = rsqrtf(256.0f);
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : LOG2E);
    uint32_t lmask = 1u << lane;

    __shared__ union {
        struct {
            _Float16 k1[16][264];
            float s[2][2][16][17];
        } ks;
        _Float16 vt[256][24];
    } sm_kv;
    __shared__ _Float16 sm_q2[32][256];
    __shared__ uint32_t sm_vneed;

    wmma_h8_v q1_reg[8];
    int d_off = dh_h * 128;

    for (int p = 0; p < 2; ++p) {
        int q_p0 = qi_base + p * 16;
        if (q_p0 < total_q) {
            for (int sub = 0; sub < 4; ++sub) {
                int u = wid + sub * 4;
                int qiu = q_p0 + u;
                if (qiu < total_q) {
                    int tu = qiu / gqa;
                    int hu = kh * gqa + (qiu % gqa);
                    const float* qh = q + ((size_t)tu * n_head + hu) * 256u;
                    float q1[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int d = lane * 8 + i;
                        q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
                    }
                    tq_fwht_warp<8>(q1, lane, inv_sqrt_d);
                    wmma_h8_v h1;
#pragma unroll
                    for (int i = 0; i < 8; ++i) h1[i] = (_Float16)q1[i];
                    *reinterpret_cast<uint4*>(&sm_kv.ks.k1[u][lane * 8]) = *reinterpret_cast<const uint4*>(&h1);
                    float q2[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int d = lane * 8 + i;
                        q2[i] = (float)h1[i] * tq_sign(d, 0xa3f19b27u);
                    }
                    tq_fwht_warp<8>(q2, lane, inv_sqrt_d);
                    wmma_h8_v h2;
#pragma unroll
                    for (int i = 0; i < 8; ++i) h2[i] = (_Float16)q2[i];
                    *reinterpret_cast<uint4*>(&sm_q2[p * 16 + u][lane * 8]) = *reinterpret_cast<const uint4*>(&h2);
                } else {
                    *reinterpret_cast<uint4*>(&sm_kv.ks.k1[u][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sm_q2[p * 16 + u][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            if (pair == p) {
#pragma unroll
                for (int db = 0; db < 8; ++db) {
                    int dbase = d_off + db * 16 + half * 8;
                    uint4 v1 = *reinterpret_cast<const uint4*>(&sm_kv.ks.k1[col][dbase]);
                    q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v1);
                }
            }
            __syncthreads();
        }
    }

    int kw = tq_k_words(256, BITS);
    int vw = tq_v_words(256, BITS);
    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        if (tid == 0) sm_vneed = 0u;
        uint32_t hr_bits = 0u;
        _Float16 sr_arr[4];
#pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            if (tk < n_kv) {
                int ks = k_base + tk;
                int slot = ring_mask ? (ks & ring_mask) : ks;
                const uint32_t* kp = k_tq + ((size_t)slot * n_head_kv + kh) * kw;
                uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
                uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
                uint32_t kh_u = __shfl(raw0, 0, 32);
                __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
                float sk = __half2float(__low2half(kh2));
                float sr = __half2float(__high2half(kh2));
                sr_arr[sub] = (_Float16)sr;
                wmma_h8_v hm;
                uint32_t sb = 0u;
                if constexpr (BITS == 3) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * 3;
                        uint32_t w0 = __shfl(raw0, b0, 32);
                        uint32_t w1 = __shfl(raw0, b0 + 1, 32);
                        uint32_t w2 = __shfl(raw0, b0 + 2, 32);
                        hm[i] = (_Float16)(sk * tq3_decode_bits(w0, w1, w2, lmask));
                        int ridx = 25 + i;
                        uint32_t rw = (ridx < 32) ? __shfl(raw0, ridx, 32) : __shfl(raw1, ridx - 32, 32);
                        if (rw & lmask) sb |= (1u << i);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * 4;
                        uint32_t w0 = (b0 < 32) ? __shfl(raw0, b0, 32) : __shfl(raw1, b0 - 32, 32);
                        uint32_t w1 = (b0 + 1 < 32) ? __shfl(raw0, b0 + 1, 32) : __shfl(raw1, b0 - 31, 32);
                        uint32_t w2 = (b0 + 2 < 32) ? __shfl(raw0, b0 + 2, 32) : __shfl(raw1, b0 - 30, 32);
                        uint32_t w3 = (b0 + 3 < 32) ? __shfl(raw0, b0 + 3, 32) : __shfl(raw1, b0 - 29, 32);
                        hm[i] = (_Float16)(sk * tq4_decode_bits(w0, w1, w2, w3, lmask));
                        uint32_t rw = __shfl(raw1, 1 + i, 32);
                        if (rw & lmask) sb |= (1u << i);
                    }
                }
                hr_bits |= (sb << (sub * 8));
                *reinterpret_cast<uint4*>(&sm_kv.ks.k1[tk][lane * 8]) = *reinterpret_cast<const uint4*>(&hm);
            } else {
                sr_arr[sub] = (_Float16)0.0f;
                *reinterpret_cast<uint4*>(&sm_kv.ks.k1[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (pair_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = d_off + db * 16 + half * 8;
                uint4 vm = *reinterpret_cast<const uint4*>(&sm_kv.ks.k1[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vm), q1_reg[db], s_v);
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            if (tk < n_kv) {
                _Float16 sr_p = sr_arr[sub];
                _Float16 sr_n = -sr_p;
                uint32_t sb = hr_bits >> (sub * 8);
                wmma_h8_v hr;
#pragma unroll
                for (int i = 0; i < 8; ++i) hr[i] = ((sb >> i) & 1u) ? sr_p : sr_n;
                *reinterpret_cast<uint4*>(&sm_kv.ks.k1[tk][lane * 8]) = *reinterpret_cast<const uint4*>(&hr);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv.ks.k1[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (pair_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = d_off + db * 16 + half * 8;
                uint4 vr = *reinterpret_cast<const uint4*>(&sm_kv.ks.k1[col][dbase]);
                uint4 vq2 = *reinterpret_cast<const uint4*>(&sm_q2[pair * 16 + col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vr), *reinterpret_cast<const wmma_h8_v*>(&vq2), s_v);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_kv.ks.s[pair][dh_h][col][half * 8 + i] = s_v[i];
        }
        __syncthreads();

        float sc_arr[8];
        float m_new = m_q;
        uint32_t tmask = 0u;
        if (pair_active) {
            float local_max = -1e30f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + tk;
                bool ok = vq && (tk < n_kv) && (ks >= q_start) && (ks < q_end)
                    && (!is_tree || ks < pos0 || (((anc_q >> (uint32_t)(ks - pos0)) & 1ULL) != 0ULL));
                if (ok) {
                    float sc = s_v[i] + sm_kv.ks.s[pair][dh_h ^ 1][col][tk];
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
            float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
            m_new = fmaxf(m_q, tile_max);
            if (vq && tile_max > -1e29f && tile_max >= m_new - 18.0f) {
                float thr = m_new - 18.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
            if (dh_h == 0 && lane == 0 && tmask) atomicOr(&sm_vneed, tmask);
        }
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed != 0u) {
#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                if (tk < n_kv && ((vneed >> tk) & 1u)) {
                    int ks = k_base + tk;
                    int slot = ring_mask ? (ks & ring_mask) : ks;
                    const uint32_t* vp = v_tq + ((size_t)slot * n_head_kv + kh) * vw;
                    uint32_t vr0 = (lane < vw) ? vp[lane] : 0u;
                    uint32_t vr1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
                    uint32_t vh_u = __shfl(vr0, 0, 32);
                    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
                    if constexpr (BITS == 3) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int b0 = 1 + i * 3;
                            uint32_t w0 = __shfl(vr0, b0, 32);
                            uint32_t w1 = __shfl(vr0, b0 + 1, 32);
                            uint32_t w2 = __shfl(vr0, b0 + 2, 32);
                            sm_kv.vt[lane * 8 + i][tk] = (_Float16)(sv * tq3_decode_bits(w0, w1, w2, lmask));
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int b0 = 1 + i * 4;
                            uint32_t w0 = (b0 < 32) ? __shfl(vr0, b0, 32) : __shfl(vr1, b0 - 32, 32);
                            uint32_t w1 = (b0 + 1 < 32) ? __shfl(vr0, b0 + 1, 32) : __shfl(vr1, b0 - 31, 32);
                            uint32_t w2 = (b0 + 2 < 32) ? __shfl(vr0, b0 + 2, 32) : __shfl(vr1, b0 - 30, 32);
                            uint32_t w3 = (b0 + 3 < 32) ? __shfl(vr0, b0 + 3, 32) : __shfl(vr1, b0 - 29, 32);
                            sm_kv.vt[lane * 8 + i][tk] = (_Float16)(sv * tq4_decode_bits(w0, w1, w2, w3, lmask));
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) sm_kv.vt[lane * 8 + i][tk] = (_Float16)0.0f;
                }
            }
            __syncthreads();

            if (pair_active && tmask != 0u) {
                bool need_rescale = (m_q > -1e29f && m_new > m_q);
                float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
                wmma_h8_v p_reg;
                float local_sum = 0.0f;
                float p_thr = m_new - 18.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int tk = half * 8 + i;
                    float p = (((vneed >> tk) & 1u) && sc_arr[i] >= p_thr && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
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
                    int d_row = d_off + db * 16 + col;
                    uint4 vv = *reinterpret_cast<const uint4*>(&sm_kv.vt[d_row][half * 8]);
                    o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vv), p_reg, o_acc[db]);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    if (vq) {
        size_t sidx = ((size_t)t_q * n_head + h_q) * (size_t)n_splits + (size_t)sp;
        if (dh_h == 0 && half == 0) {
            sk_m[sidx] = m_q;
            sk_l[sidx] = l_q;
        }
        if (l_q > 0.0f) {
            float* op = sk_o + sidx * 256u + (size_t)d_off;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    op[db * 16 + half * 8 + i] = o_acc[db][i];
                }
            }
        }
    }
}

template <int BITS>
__launch_bounds__(128, 2)
__global__ void rad_llm_gqa_batch_tq_splitk_wmma_dh128_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    int pos0_in, const int* __restrict__ d_pos0, int b_cnt,
    int n_head, int n_head_kv, int swa_window, float softcap, int is_tree, int n_splits, int ring_mask
) {
    int pos0 = d_pos0 ? *d_pos0 : pos0_in;
    int kh = blockIdx.x;
    int qi_base = blockIdx.y * 64;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int s_base, chunk, eff_splits;
    tq_split_params(start_all, end_all, n_splits, s_base, chunk, eff_splits);
    if (sp >= eff_splits) return;
    int s_beg = s_base + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);

    int q_idx = qi_base + wid * 16 + col;
    bool vq = (kh < n_head_kv && q_idx < total_q);
    int t_q = vq ? (q_idx / gqa) : 0;
    int h_q = vq ? (kh * gqa + (q_idx % gqa)) : 0;
    if (s_beg >= s_end) {
        if (vq && half == 0) {
            size_t sidx = ((size_t)t_q * n_head + h_q) * (size_t)n_splits + (size_t)sp;
            sk_m[sidx] = -1e30f;
            sk_l[sidx] = 0.0f;
        }
        return;
    }

    int q_end = is_tree ? end_all : (pos0 + t_q + 1);
    int q_start = (swa_window > 0 && q_end > swa_window) ? (q_end - swa_window) : 0;
    uint64_t anc_q = (vq && is_tree && d_tree_anc != nullptr) ? d_tree_anc[t_q] : ~0ULL;
    bool warp_active = (kh < n_head_kv && (qi_base + wid * 16) < total_q);

    float inv_sqrt_d = rsqrtf(128.0f);
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : LOG2E);
    uint32_t lmask = 1u << lane;

    __shared__ union {
        _Float16 k1[16][136];
        _Float16 vt[128][24];
    } sm_kv;
    __shared__ _Float16 sm_q2[64][128];
    __shared__ uint32_t sm_vneed;

    wmma_h8_v q1_reg[8];

    for (int w = 0; w < 4; ++w) {
        int q_w0 = qi_base + w * 16;
        if (q_w0 < total_q) {
            for (int sub = 0; sub < 4; ++sub) {
                int u = wid + sub * 4;
                int qiu = q_w0 + u;
                if (qiu < total_q) {
                    int tu = qiu / gqa;
                    int hu = kh * gqa + (qiu % gqa);
                    const float* qh = q + ((size_t)tu * n_head + hu) * 128u;
                    float q1[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int d = lane * 4 + i;
                        q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
                    }
                    tq_fwht_warp<4>(q1, lane, inv_sqrt_d);
                    _Float16 h1[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) h1[i] = (_Float16)q1[i];
                    *reinterpret_cast<uint2*>(&sm_kv.k1[u][lane * 4]) = *reinterpret_cast<const uint2*>(h1);
                    float q2[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int d = lane * 4 + i;
                        q2[i] = (float)h1[i] * tq_sign(d, 0xa3f19b27u);
                    }
                    tq_fwht_warp<4>(q2, lane, inv_sqrt_d);
                    _Float16 h2[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) h2[i] = (_Float16)q2[i];
                    *reinterpret_cast<uint2*>(&sm_q2[w * 16 + u][lane * 4]) = *reinterpret_cast<const uint2*>(h2);
                } else {
                    *reinterpret_cast<uint2*>(&sm_kv.k1[u][lane * 4]) = make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sm_q2[w * 16 + u][lane * 4]) = make_uint2(0u, 0u);
                }
            }
            __syncthreads();
            if (wid == w) {
#pragma unroll
                for (int db = 0; db < 8; ++db) {
                    int dbase = db * 16 + half * 8;
                    uint4 v1 = *reinterpret_cast<const uint4*>(&sm_kv.k1[col][dbase]);
                    q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v1);
                }
            }
            __syncthreads();
        }
    }

    int kw = tq_k_words(128, BITS);
    int vw = tq_v_words(128, BITS);
    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        if (tid == 0) sm_vneed = 0u;
        uint32_t hr_bits = 0u;
        _Float16 sr_arr[4];
#pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            if (tk < n_kv) {
                int ks = k_base + tk;
                int slot = ring_mask ? (ks & ring_mask) : ks;
                const uint32_t* kp = k_tq + ((size_t)slot * n_head_kv + kh) * kw;
                uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
                uint32_t kh_u = __shfl(raw0, 0, 32);
                __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
                float sk = __half2float(__low2half(kh2));
                float sr = __half2float(__high2half(kh2));
                sr_arr[sub] = (_Float16)sr;
                _Float16 hm[4];
                uint32_t sb = 0u;
                if constexpr (BITS == 3) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int b0 = 1 + i * 3;
                        uint32_t w0 = __shfl(raw0, b0, 32);
                        uint32_t w1 = __shfl(raw0, b0 + 1, 32);
                        uint32_t w2 = __shfl(raw0, b0 + 2, 32);
                        hm[i] = (_Float16)(sk * tq3_decode_bits(w0, w1, w2, lmask));
                        uint32_t rw = __shfl(raw0, 13 + i, 32);
                        if (rw & lmask) sb |= (1u << i);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int b0 = 1 + i * 4;
                        uint32_t w0 = __shfl(raw0, b0, 32);
                        uint32_t w1 = __shfl(raw0, b0 + 1, 32);
                        uint32_t w2 = __shfl(raw0, b0 + 2, 32);
                        uint32_t w3 = __shfl(raw0, b0 + 3, 32);
                        hm[i] = (_Float16)(sk * tq4_decode_bits(w0, w1, w2, w3, lmask));
                        uint32_t rw = __shfl(raw0, 17 + i, 32);
                        if (rw & lmask) sb |= (1u << i);
                    }
                }
                hr_bits |= (sb << (sub * 4));
                *reinterpret_cast<uint2*>(&sm_kv.k1[tk][lane * 4]) = *reinterpret_cast<const uint2*>(hm);
            } else {
                sr_arr[sub] = (_Float16)0.0f;
                *reinterpret_cast<uint2*>(&sm_kv.k1[tk][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = db * 16 + half * 8;
                uint4 vm = *reinterpret_cast<const uint4*>(&sm_kv.k1[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vm), q1_reg[db], s_v);
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            if (tk < n_kv) {
                _Float16 sr_p = sr_arr[sub];
                _Float16 sr_n = -sr_p;
                uint32_t sb = hr_bits >> (sub * 4);
                _Float16 hr[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) hr[i] = ((sb >> i) & 1u) ? sr_p : sr_n;
                *reinterpret_cast<uint2*>(&sm_kv.k1[tk][lane * 4]) = *reinterpret_cast<const uint2*>(hr);
            } else {
                *reinterpret_cast<uint2*>(&sm_kv.k1[tk][lane * 4]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = db * 16 + half * 8;
                uint4 vr = *reinterpret_cast<const uint4*>(&sm_kv.k1[col][dbase]);
                uint4 vq2 = *reinterpret_cast<const uint4*>(&sm_q2[wid * 16 + col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vr), *reinterpret_cast<const wmma_h8_v*>(&vq2), s_v);
            }
        }

        float sc_arr[8];
        float m_new = m_q;
        uint32_t tmask = 0u;
        if (warp_active) {
            float local_max = -1e30f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + tk;
                bool ok = vq && (tk < n_kv) && (ks >= q_start) && (ks < q_end)
                    && (!is_tree || ks < pos0 || (((anc_q >> (uint32_t)(ks - pos0)) & 1ULL) != 0ULL));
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
            m_new = fmaxf(m_q, tile_max);
            if (vq && tile_max > -1e29f && tile_max >= m_new - 18.0f) {
                float thr = m_new - 18.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
            if (lane == 0 && tmask) atomicOr(&sm_vneed, tmask);
        }
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed != 0u) {
#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                if (tk < n_kv && ((vneed >> tk) & 1u)) {
                    int ks = k_base + tk;
                    int slot = ring_mask ? (ks & ring_mask) : ks;
                    const uint32_t* vp = v_tq + ((size_t)slot * n_head_kv + kh) * vw;
                    uint32_t vr0 = (lane < vw) ? vp[lane] : 0u;
                    uint32_t vh_u = __shfl(vr0, 0, 32);
                    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
                    if constexpr (BITS == 3) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int b0 = 1 + i * 3;
                            uint32_t w0 = __shfl(vr0, b0, 32);
                            uint32_t w1 = __shfl(vr0, b0 + 1, 32);
                            uint32_t w2 = __shfl(vr0, b0 + 2, 32);
                            sm_kv.vt[lane * 4 + i][tk] = (_Float16)(sv * tq3_decode_bits(w0, w1, w2, lmask));
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int b0 = 1 + i * 4;
                            uint32_t w0 = __shfl(vr0, b0, 32);
                            uint32_t w1 = __shfl(vr0, b0 + 1, 32);
                            uint32_t w2 = __shfl(vr0, b0 + 2, 32);
                            uint32_t w3 = __shfl(vr0, b0 + 3, 32);
                            sm_kv.vt[lane * 4 + i][tk] = (_Float16)(sv * tq4_decode_bits(w0, w1, w2, w3, lmask));
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) sm_kv.vt[lane * 4 + i][tk] = (_Float16)0.0f;
                }
            }
            __syncthreads();

            if (warp_active && tmask != 0u) {
                bool need_rescale = (m_q > -1e29f && m_new > m_q);
                float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
                wmma_h8_v p_reg;
                float local_sum = 0.0f;
                float p_thr = m_new - 18.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int tk = half * 8 + i;
                    float p = (((vneed >> tk) & 1u) && sc_arr[i] >= p_thr && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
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
                    int d_row = db * 16 + col;
                    uint4 vv = *reinterpret_cast<const uint4*>(&sm_kv.vt[d_row][half * 8]);
                    o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vv), p_reg, o_acc[db]);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    if (vq) {
        size_t sidx = ((size_t)t_q * n_head + h_q) * (size_t)n_splits + (size_t)sp;
        if (half == 0) {
            sk_m[sidx] = m_q;
            sk_l[sidx] = l_q;
        }
        if (l_q > 0.0f) {
            float* op = sk_o + sidx * 128u;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    op[db * 16 + half * 8 + i] = o_acc[db][i];
                }
            }
        }
    }
}

template <int DL, int BITS>
__global__ void rad_llm_tq_dequant_kv_f16_k(
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int k_start, int k_end, int n_head_kv, int dh, int ring_mask
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int pos = k_start + blockIdx.x * 4 + wid;
    int kh = blockIdx.y;
    if (kh >= n_head_kv || pos >= k_end) return;
    int slot = ring_mask ? (pos & ring_mask) : pos;
    float inv_sqrt_d = rsqrtf((float)dh);
    uint32_t lmask = 1u << lane;
    int kw = tq_k_words(dh, BITS);
    int vw = tq_v_words(dh, BITS);
    const uint32_t* kp = k_tq + ((size_t)slot * n_head_kv + kh) * kw;
    uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
    uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
    uint32_t kh_u = __shfl(raw0, 0, 32);
    __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
    float sk = __half2float(__low2half(kh2));
    float sr = __half2float(__high2half(kh2));
    float km[DL];
    float kr[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int b0 = 1 + i * BITS;
        uint32_t w0 = (b0 < 32) ? __shfl(raw0, b0, 32) : __shfl(raw1, b0 - 32, 32);
        uint32_t w1 = (b0 + 1 < 32) ? __shfl(raw0, b0 + 1, 32) : __shfl(raw1, b0 - 31, 32);
        uint32_t w2 = (b0 + 2 < 32) ? __shfl(raw0, b0 + 2, 32) : __shfl(raw1, b0 - 30, 32);
        float cv = (BITS == 3)
            ? tq3_decode_bits(w0, w1, w2, lmask)
            : tq4_decode_bits(w0, w1, w2, (b0 + 3 < 32) ? __shfl(raw0, b0 + 3, 32) : __shfl(raw1, b0 - 29, 32), lmask);
        km[i] = sk * cv;
        int ridx = 1 + DL * BITS + i;
        uint32_t qs = (ridx < 32) ? __shfl(raw0, ridx, 32) : __shfl(raw1, ridx - 32, 32);
        kr[i] = (qs & lmask) ? sr : -sr;
    }
    tq_fwht_warp<DL>(kr, lane, inv_sqrt_d);
#pragma unroll
    for (int i = 0; i < DL; ++i) km[i] += kr[i] * tq_sign(lane * DL + i, 0xa3f19b27u);
    tq_fwht_warp<DL>(km, lane, inv_sqrt_d);
    size_t out_off = ((size_t)slot * n_head_kv + kh) * (size_t)dh;
    __half* kdst = k_f16 + out_off + lane * DL;
    __half kh_out[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) kh_out[i] = __float2half(km[i] * tq_sign(lane * DL + i, 0x51a7c3d9u));
    if constexpr (DL == 8) *reinterpret_cast<uint4*>(kdst) = *reinterpret_cast<const uint4*>(kh_out);
    else if constexpr (DL == 4) *reinterpret_cast<uint2*>(kdst) = *reinterpret_cast<const uint2*>(kh_out);
    else *reinterpret_cast<uint32_t*>(kdst) = *reinterpret_cast<const uint32_t*>(kh_out);

    const uint32_t* vp = v_tq + ((size_t)slot * n_head_kv + kh) * vw;
    uint32_t vr0 = (lane < vw) ? vp[lane] : 0u;
    uint32_t vr1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
    uint32_t vh_u = __shfl(vr0, 0, 32);
    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
    float vm[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int b0 = 1 + i * BITS;
        uint32_t w0 = (b0 < 32) ? __shfl(vr0, b0, 32) : __shfl(vr1, b0 - 32, 32);
        uint32_t w1 = (b0 + 1 < 32) ? __shfl(vr0, b0 + 1, 32) : __shfl(vr1, b0 - 31, 32);
        uint32_t w2 = (b0 + 2 < 32) ? __shfl(vr0, b0 + 2, 32) : __shfl(vr1, b0 - 30, 32);
        float cv = (BITS == 3)
            ? tq3_decode_bits(w0, w1, w2, lmask)
            : tq4_decode_bits(w0, w1, w2, (b0 + 3 < 32) ? __shfl(vr0, b0 + 3, 32) : __shfl(vr1, b0 - 29, 32), lmask);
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

template <int DL, int BITS>
__launch_bounds__(128, 4)
__global__ void rad_llm_tq_dequant_kv_fp8_k(
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    uint8_t* __restrict__ k_fp8,
    uint8_t* __restrict__ v_fp8,
    int k_start, int end_all, int n_head_kv, int dh
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int blk4 = (k_start >> 2) + blockIdx.x;
    int pos = blk4 * 4 + wid;
    int kh = blockIdx.y;
    if (kh >= n_head_kv) return;
    int n_blk4 = (end_all + 3) >> 2;
    int kw = 1 + DL * BITS + DL;
    int vw = 1 + DL * BITS;
    float inv_sqrt_d = rsqrtf((float)dh);
    uint32_t lmask = 1u << lane;

    __shared__ uint2 sm_v[4][32];

    if (pos < end_all) {
        const uint32_t* kp = k_tq + ((size_t)pos * n_head_kv + kh) * kw;
        uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
        uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
        uint32_t kh_u = __shfl(raw0, 0, 32);
        __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
        float sk = __half2float(__low2half(kh2));
        float sr = __half2float(__high2half(kh2));
        float km[DL];
        float kr[DL];
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int b0 = 1 + i * BITS;
            uint32_t w0 = (b0 < 32) ? __shfl(raw0, b0, 32) : __shfl(raw1, b0 - 32, 32);
            uint32_t w1 = (b0 + 1 < 32) ? __shfl(raw0, b0 + 1, 32) : __shfl(raw1, b0 - 31, 32);
            uint32_t w2 = (b0 + 2 < 32) ? __shfl(raw0, b0 + 2, 32) : __shfl(raw1, b0 - 30, 32);
            float cv = (BITS == 3)
                ? tq3_decode_bits(w0, w1, w2, lmask)
                : tq4_decode_bits(w0, w1, w2, (b0 + 3 < 32) ? __shfl(raw0, b0 + 3, 32) : __shfl(raw1, b0 - 29, 32), lmask);
            km[i] = sk * cv;
            int ridx = 1 + DL * BITS + i;
            uint32_t qs = (ridx < 32) ? __shfl(raw0, ridx, 32) : __shfl(raw1, ridx - 32, 32);
            kr[i] = (qs & lmask) ? sr : -sr;
        }
        tq_fwht_warp<DL>(kr, lane, inv_sqrt_d);
#pragma unroll
        for (int i = 0; i < DL; ++i) km[i] += kr[i] * tq_sign(lane * DL + i, 0xa3f19b27u);
        tq_fwht_warp<DL>(km, lane, inv_sqrt_d);
        uint8_t* kdst = k_fp8 + ((size_t)kh * (size_t)end_all + (size_t)pos) * (size_t)dh + lane * DL;
        float ko[DL];
#pragma unroll
        for (int i = 0; i < DL; ++i) ko[i] = fminf(fmaxf(km[i] * tq_sign(lane * DL + i, 0x51a7c3d9u), -448.0f), 448.0f);
        if constexpr (DL == 8) {
            *reinterpret_cast<uint2*>(kdst) = make_uint2(
                (uint32_t)rad_pack4_fp8(ko[0], ko[1], ko[2], ko[3]),
                (uint32_t)rad_pack4_fp8(ko[4], ko[5], ko[6], ko[7]));
        } else if constexpr (DL == 4) {
            *reinterpret_cast<uint32_t*>(kdst) = (uint32_t)rad_pack4_fp8(ko[0], ko[1], ko[2], ko[3]);
        }

        const uint32_t* vp = v_tq + ((size_t)pos * n_head_kv + kh) * vw;
        uint32_t vr0 = (lane < vw) ? vp[lane] : 0u;
        uint32_t vr1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
        uint32_t vh_u = __shfl(vr0, 0, 32);
        float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
        float vm[DL];
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int b0 = 1 + i * BITS;
            uint32_t w0 = (b0 < 32) ? __shfl(vr0, b0, 32) : __shfl(vr1, b0 - 32, 32);
            uint32_t w1 = (b0 + 1 < 32) ? __shfl(vr0, b0 + 1, 32) : __shfl(vr1, b0 - 31, 32);
            uint32_t w2 = (b0 + 2 < 32) ? __shfl(vr0, b0 + 2, 32) : __shfl(vr1, b0 - 30, 32);
            float cv = (BITS == 3)
                ? tq3_decode_bits(w0, w1, w2, lmask)
                : tq4_decode_bits(w0, w1, w2, (b0 + 3 < 32) ? __shfl(vr0, b0 + 3, 32) : __shfl(vr1, b0 - 29, 32), lmask);
            vm[i] = sv * cv;
        }
        tq_fwht_warp<DL>(vm, lane, inv_sqrt_d);
        float vo[DL];
#pragma unroll
        for (int i = 0; i < DL; ++i) vo[i] = fminf(fmaxf(vm[i] * tq_sign(lane * DL + i, 0x51a7c3d9u), -448.0f), 448.0f);
        if constexpr (DL == 8) {
            sm_v[wid][lane] = make_uint2(
                (uint32_t)rad_pack4_fp8(vo[0], vo[1], vo[2], vo[3]),
                (uint32_t)rad_pack4_fp8(vo[4], vo[5], vo[6], vo[7]));
        }
    } else {
        sm_v[wid][lane] = make_uint2(0u, 0u);
    }
    __syncthreads();
    if constexpr (DL == 8) {
        int d2 = tid * 2;
        int l_src = d2 >> 3;
        int b_off = d2 & 7;
        bool hi_word = (b_off >= 4);
        uint32_t w0 = hi_word ? sm_v[0][l_src].y : sm_v[0][l_src].x;
        uint32_t w1 = hi_word ? sm_v[1][l_src].y : sm_v[1][l_src].x;
        uint32_t w2 = hi_word ? sm_v[2][l_src].y : sm_v[2][l_src].x;
        uint32_t w3 = hi_word ? sm_v[3][l_src].y : sm_v[3][l_src].x;
        uint32_t sel = ((b_off & 2) != 0) ? 0x7362u : 0x5140u;
        uint32_t p01 = __byte_perm(w0, w1, sel);
        uint32_t p23 = __byte_perm(w2, w3, sel);
        uint32_t out0 = __byte_perm(p01, p23, 0x5410u);
        uint32_t out1 = __byte_perm(p01, p23, 0x7632u);
        *reinterpret_cast<uint2*>(v_fp8 + ((size_t)kh * (size_t)n_blk4 + (size_t)blk4) * 1024u + (size_t)tid * 8u) = make_uint2(out0, out1);
    }
}

static uint16_t* g_tq_dq_k = nullptr;
static uint16_t* g_tq_dq_v = nullptr;
static size_t g_tq_dq_cap = 0;

static bool ensure_tq_dequant_f16(hipStream_t s, size_t need_elems) {
    const size_t max_e = 131072ULL * 4ULL * 256ULL;
    if (need_elems > max_e) return false;
    if (need_elems > g_tq_dq_cap) {
        (void)hipStreamSynchronize(s);
        if (g_tq_dq_k) { (void)hipFree(g_tq_dq_k); g_tq_dq_k = nullptr; }
        if (g_tq_dq_v) { (void)hipFree(g_tq_dq_v); g_tq_dq_v = nullptr; }
        size_t grow = g_tq_dq_cap ? (g_tq_dq_cap * 2ULL) : (16384ULL * 2ULL * 256ULL);
        g_tq_dq_cap = 0;
        size_t alloc_e = need_elems > grow ? need_elems : grow;
        if (alloc_e > max_e) alloc_e = max_e;
        if (hipMalloc(&g_tq_dq_k, alloc_e * sizeof(uint16_t)) != hipSuccess) {
            g_tq_dq_k = nullptr;
            return false;
        }
        if (hipMalloc(&g_tq_dq_v, alloc_e * sizeof(uint16_t)) != hipSuccess) {
            (void)hipFree(g_tq_dq_k);
            g_tq_dq_k = nullptr;
            g_tq_dq_v = nullptr;
            return false;
        }
        g_tq_dq_cap = alloc_e;
    }
    return g_tq_dq_k != nullptr && g_tq_dq_v != nullptr;
}

extern "C" {

int rad_rocm_tq_dequant_kv_fp8_buf(
    hipStream_t s, const uint32_t* k_tq, const uint32_t* v_tq,
    int k_start, int end_all, int n_head_kv, int dh, int bits,
    const uint8_t** out_k, const uint8_t** out_v
) {
    if (!rad_rocm_device_is_gfx12() || rad_rocm_kv_ring_mask(k_tq) != 0) return 1;
    if (end_all <= 0 || end_all > 131072 || k_start < 0 || k_start >= end_all || dh != 256 || (bits != 3 && bits != 4)) return 1;
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) return 1;
    size_t end_pad4 = (size_t)((end_all + 3) & ~3);
    size_t need_bytes = end_pad4 * (size_t)n_head_kv * (size_t)dh;
    size_t need_u16 = (need_bytes + 1u) >> 1;
    if (!ensure_tq_dequant_f16(s, need_u16)) return 1;
    int k_start_a = k_start & ~3;
    int n_tok = end_all - k_start_a;
    dim3 gd((n_tok + 3) / 4, n_head_kv);
    uint8_t* kp8 = reinterpret_cast<uint8_t*>(g_tq_dq_k);
    uint8_t* vp8 = reinterpret_cast<uint8_t*>(g_tq_dq_v);
    if (bits == 3) {
        rad_llm_tq_dequant_kv_fp8_k<8, 3><<<gd, 128, 0, s>>>(k_tq, v_tq, kp8, vp8, k_start_a, end_all, n_head_kv, dh);
    } else {
        rad_llm_tq_dequant_kv_fp8_k<8, 4><<<gd, 128, 0, s>>>(k_tq, v_tq, kp8, vp8, k_start_a, end_all, n_head_kv, dh);
    }
    *out_k = kp8;
    *out_v = vp8;
    return 0;
}

int rad_rocm_tq_dequant_kv_f16_buf(
    hipStream_t s, const uint32_t* k_tq, const uint32_t* v_tq,
    int k_start, int end_all, int n_head_kv, int dh, int bits,
    const uint16_t** out_k, const uint16_t** out_v
) {
    if (end_all <= 0 || end_all > 131072 || k_start < 0 || k_start >= end_all || (dh != 64 && dh != 128 && dh != 256) || (bits != 3 && bits != 4)) return 1;
    if (rad_rocm_kv_ring_mask(k_tq) != 0) return 1;
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) return 1;
    size_t need_elems = (size_t)end_all * (size_t)n_head_kv * (size_t)dh;
    if (!ensure_tq_dequant_f16(s, need_elems)) return 1;
    int n_tok = end_all - k_start;
    dim3 gd((n_tok + 3) / 4, n_head_kv);
    if (bits == 3) {
        if (dh == 64) rad_llm_tq_dequant_kv_f16_k<2, 3><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, 0);
        else if (dh == 128) rad_llm_tq_dequant_kv_f16_k<4, 3><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, 0);
        else rad_llm_tq_dequant_kv_f16_k<8, 3><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, 0);
    } else {
        if (dh == 64) rad_llm_tq_dequant_kv_f16_k<2, 4><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, 0);
        else if (dh == 128) rad_llm_tq_dequant_kv_f16_k<4, 4><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, 0);
        else rad_llm_tq_dequant_kv_f16_k<8, 4><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, 0);
    }
    *out_k = g_tq_dq_k;
    *out_v = g_tq_dq_v;
    return 0;
}

int rad_llm_gqa_prefill(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const int* d_attn_mask, float* out, int pos0, int b, int n_head,
    int n_head_kv, int dh, int max_ctx, int swa_window, float softcap, int use_mask
);

int rad_llm_gqa_batch_tq(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, float* out, int pos0, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits, int is_tree
) {
    rad_rocm_invalidate_xi8(out);
    int ring_mask = rad_rocm_kv_ring_mask(k_tq);
    int gqa = n_head / n_head_kv;
    int end_all = pos0 + b;
    {
        hipStreamCaptureStatus cap_pre = hipStreamCaptureStatusNone;
        if (!(hipStreamIsCapturing(s, &cap_pre) == hipSuccess && cap_pre != hipStreamCaptureStatusNone)) {
            if (g_tq_sk_cap_ml < 32768u || g_tq_sk_cap_o < 32768u * 256u) {
                ensure_tq_splitk(s, 32768u, 32768u * 256u);
            }
        }
    }
    if (is_tree == 0 && b >= 64 && (ring_mask != 0 || end_all <= 131072) && (dh == 64 || dh == 128 || dh == 256)) {
        size_t dq_tokens = ring_mask ? (size_t)(ring_mask + 1) : (size_t)end_all;
        size_t need_elems = dq_tokens * (size_t)n_head_kv * (size_t)dh;
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        bool capturing = (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone);
        if (!capturing && ensure_tq_dequant_f16(s, need_elems)) {
            int k_start = (swa_window > 0 && pos0 + 1 > swa_window)
                ? (ring_mask ? (pos0 + 1 - swa_window) : ((pos0 + 1 - swa_window) & ~15))
                : 0;
            int n_tok = end_all - k_start;
            dim3 gd((n_tok + 3) / 4, n_head_kv);
            if (bits == 3) {
                if (dh == 64) rad_llm_tq_dequant_kv_f16_k<2, 3><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, ring_mask);
                else if (dh == 128) rad_llm_tq_dequant_kv_f16_k<4, 3><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, ring_mask);
                else rad_llm_tq_dequant_kv_f16_k<8, 3><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, ring_mask);
            } else {
                if (dh == 64) rad_llm_tq_dequant_kv_f16_k<2, 4><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, ring_mask);
                else if (dh == 128) rad_llm_tq_dequant_kv_f16_k<4, 4><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, ring_mask);
                else rad_llm_tq_dequant_kv_f16_k<8, 4><<<gd, 128, 0, s>>>(k_tq, v_tq, reinterpret_cast<__half*>(g_tq_dq_k), reinterpret_cast<__half*>(g_tq_dq_v), k_start, end_all, n_head_kv, dh, ring_mask);
            }
            int pf_max_ctx = ring_mask ? -(ring_mask + 1) : end_all;
            return rad_llm_gqa_prefill(s, q, g_tq_dq_k, g_tq_dq_v, nullptr, out, pos0, b, n_head, n_head_kv, dh, pf_max_ctx, swa_window, softcap, 0);
        }
    }
    if (is_tree == 0 && dh == 128 && b >= 64) {
        dim3 gw(n_head_kv, (b + 15) / 16, (gqa + 3) / 4);
        if (bits == 3) {
            rad_llm_gqa_batch_tq_wmma_dh128_k<3><<<gw, 128, 0, s>>>(q, k_tq, v_tq, out, pos0, b, n_head, n_head_kv, swa_window, softcap, ring_mask);
        } else {
            rad_llm_gqa_batch_tq_wmma_dh128_k<4><<<gw, 128, 0, s>>>(q, k_tq, v_tq, out, pos0, b, n_head, n_head_kv, swa_window, softcap, ring_mask);
        }
        return 0;
    }
    if (is_tree == 0 && dh == 256 && b >= 64) {
        dim3 gw(n_head_kv, (b + 15) / 16, (gqa + 1) / 2);
        if (bits == 3) {
            rad_llm_gqa_batch_tq_wmma_dh256_k<3><<<gw, 128, 0, s>>>(q, k_tq, v_tq, out, pos0, b, n_head, n_head_kv, swa_window, softcap, ring_mask);
        } else {
            rad_llm_gqa_batch_tq_wmma_dh256_k<4><<<gw, 128, 0, s>>>(q, k_tq, v_tq, out, pos0, b, n_head, n_head_kv, swa_window, softcap, ring_mask);
        }
        return 0;
    }
    int span = pos0 + b;
    if (swa_window > 0 && span > swa_window) span = swa_window;
    if (((span >= 1 && (dh == 128 || dh == 256)) || (span >= 256 && dh == 64)) && b <= 32) {
        int n_splits = (span >= 65536 && b <= 2) ? 256 : ((span >= 16384 && b <= 8) ? 128 : ((span >= 4096 && b <= 16) ? 64 : (b <= 16 ? 32 : 16)));
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        size_t need_o = need_ml * (size_t)dh;
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        bool capturing = (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone);
        if (!capturing) ensure_tq_splitk(s, need_ml, need_o);
        if (g_tq_sk_cap_ml >= need_ml && g_tq_sk_cap_o >= need_o && g_tq_sk_m && g_tq_sk_l && g_tq_sk_o) {
            if (dh == 256) {
                if (ring_mask == 0 && is_tree == 0 && b <= 16 && rad_rocm_gqa_decode_tq_splitk_dh256(s, q, k_tq, v_tq, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, swa_window, softcap, bits, n_splits) == 0) {
                    rad_llm_gqa_tq_splitk_reduce_k<8><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, pos0, nullptr, b, swa_window, n_head, dh, n_splits);
                    return 0;
                }
                int ny = (gqa * b + 31) / 32;
                dim3 gs(n_head_kv, ny, n_splits);
                if (bits == 3) {
                    rad_llm_gqa_batch_tq_splitk_wmma_dh256_k<3><<<gs, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, swa_window, softcap, is_tree, n_splits, ring_mask);
                } else {
                    rad_llm_gqa_batch_tq_splitk_wmma_dh256_k<4><<<gs, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, swa_window, softcap, is_tree, n_splits, ring_mask);
                }
                rad_llm_gqa_tq_splitk_reduce_k<8><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, pos0, nullptr, b, swa_window, n_head, dh, n_splits);
                return 0;
            }
            if (dh == 128) {
                int ny = (gqa * b + 63) / 64;
                dim3 gs(n_head_kv, ny, n_splits);
                if (bits == 3) {
                    rad_llm_gqa_batch_tq_splitk_wmma_dh128_k<3><<<gs, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, swa_window, softcap, is_tree, n_splits, ring_mask);
                } else {
                    rad_llm_gqa_batch_tq_splitk_wmma_dh128_k<4><<<gs, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, swa_window, softcap, is_tree, n_splits, ring_mask);
                }
                rad_llm_gqa_tq_splitk_reduce_k<4><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, pos0, nullptr, b, swa_window, n_head, dh, n_splits);
                return 0;
            }
            int ny = (gqa * b + 7) / 8;
            dim3 gs(n_head_kv, ny, n_splits);
            if (bits == 3) {
                if (dh == 64) { rad_llm_gqa_batch_tq_splitk_k<2, 3><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits, ring_mask); rad_llm_gqa_tq_splitk_reduce_k<2><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, pos0, nullptr, b, swa_window, n_head, dh, n_splits); }
                else { rad_llm_gqa_batch_tq_splitk_k<4, 3><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits, ring_mask); rad_llm_gqa_tq_splitk_reduce_k<4><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, pos0, nullptr, b, swa_window, n_head, dh, n_splits); }
            } else {
                if (dh == 64) { rad_llm_gqa_batch_tq_splitk_k<2, 4><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits, ring_mask); rad_llm_gqa_tq_splitk_reduce_k<2><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, pos0, nullptr, b, swa_window, n_head, dh, n_splits); }
                else { rad_llm_gqa_batch_tq_splitk_k<4, 4><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, pos0, nullptr, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits, ring_mask); rad_llm_gqa_tq_splitk_reduce_k<4><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, pos0, nullptr, b, swa_window, n_head, dh, n_splits); }
            }
            return 0;
        }
    }
    if (is_tree == 0 && dh == 128 && b >= 16) {
        dim3 gw(n_head_kv, (b + 15) / 16, (gqa + 3) / 4);
        if (bits == 3) {
            rad_llm_gqa_batch_tq_wmma_dh128_k<3><<<gw, 128, 0, s>>>(q, k_tq, v_tq, out, pos0, b, n_head, n_head_kv, swa_window, softcap, ring_mask);
        } else {
            rad_llm_gqa_batch_tq_wmma_dh128_k<4><<<gw, 128, 0, s>>>(q, k_tq, v_tq, out, pos0, b, n_head, n_head_kv, swa_window, softcap, ring_mask);
        }
        return 0;
    }
    if (is_tree == 0 && dh == 256 && b >= 16) {
        dim3 gw(n_head_kv, (b + 15) / 16, (gqa + 1) / 2);
        if (bits == 3) {
            rad_llm_gqa_batch_tq_wmma_dh256_k<3><<<gw, 128, 0, s>>>(q, k_tq, v_tq, out, pos0, b, n_head, n_head_kv, swa_window, softcap, ring_mask);
        } else {
            rad_llm_gqa_batch_tq_wmma_dh256_k<4><<<gw, 128, 0, s>>>(q, k_tq, v_tq, out, pos0, b, n_head, n_head_kv, swa_window, softcap, ring_mask);
        }
        return 0;
    }
    dim3 g(n_head_kv, (gqa * b + 3) / 4);
    if (bits == 3) {
        if (dh == 64) rad_llm_gqa_batch_tq_k<2, 3><<<g, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, ring_mask);
        else if (dh == 128) rad_llm_gqa_batch_tq_k<4, 3><<<g, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, ring_mask);
        else if (dh == 256) rad_llm_gqa_batch_tq_k<8, 3><<<g, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, ring_mask);
        else return -1;
    } else {
        if (dh == 64) rad_llm_gqa_batch_tq_k<2, 4><<<g, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, ring_mask);
        else if (dh == 128) rad_llm_gqa_batch_tq_k<4, 4><<<g, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, ring_mask);
        else if (dh == 256) rad_llm_gqa_batch_tq_k<8, 4><<<g, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, out, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, ring_mask);
        else return -1;
    }
    return 0;
}

int rad_llm_gqa_batch_tq_dpos(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, float* out, const int* d_pos0, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits, int is_tree
) {
    if (b == 0 && bits == -777) return 777;
    if (b <= 0 || b > 32 || (dh != 64 && dh != 128 && dh != 256)) return -1;
    rad_rocm_invalidate_xi8(out);
    int ring_mask = rad_rocm_kv_ring_mask(k_tq);
    int gqa = n_head / n_head_kv;
    int n_splits = (b == 1) ? 64 : ((b <= 16) ? 32 : 16);
    size_t max_ml = (size_t)1024 * (size_t)n_head;
    size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
    size_t alloc_ml = (need_ml > max_ml) ? need_ml : max_ml;
    size_t alloc_o = alloc_ml * (size_t)dh;
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    bool capturing = (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone);
    if (!capturing) ensure_tq_splitk(s, alloc_ml, alloc_o);
    if (g_tq_sk_cap_ml < need_ml || g_tq_sk_cap_o < need_ml * (size_t)dh || !g_tq_sk_m || !g_tq_sk_l || !g_tq_sk_o) {
        return -1;
    }
    if (dh == 256) {
        if (ring_mask == 0 && is_tree == 0 && b <= 16 && rad_rocm_gqa_decode_tq_splitk_dh256(s, q, k_tq, v_tq, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, swa_window, softcap, bits, n_splits) == 0) {
            rad_llm_gqa_tq_splitk_reduce_k<8><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, 0, d_pos0, b, swa_window, n_head, dh, n_splits);
            return 0;
        }
        int ny = (gqa * b + 31) / 32;
        dim3 gs(n_head_kv, ny, n_splits);
        if (bits == 3) {
            rad_llm_gqa_batch_tq_splitk_wmma_dh256_k<3><<<gs, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, swa_window, softcap, is_tree, n_splits, ring_mask);
        } else {
            rad_llm_gqa_batch_tq_splitk_wmma_dh256_k<4><<<gs, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, swa_window, softcap, is_tree, n_splits, ring_mask);
        }
        rad_llm_gqa_tq_splitk_reduce_k<8><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, 0, d_pos0, b, swa_window, n_head, dh, n_splits);
        return 0;
    }
    if (dh == 128) {
        int ny = (gqa * b + 63) / 64;
        dim3 gs(n_head_kv, ny, n_splits);
        if (bits == 3) {
            rad_llm_gqa_batch_tq_splitk_wmma_dh128_k<3><<<gs, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, swa_window, softcap, is_tree, n_splits, ring_mask);
        } else {
            rad_llm_gqa_batch_tq_splitk_wmma_dh128_k<4><<<gs, 128, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, swa_window, softcap, is_tree, n_splits, ring_mask);
        }
        rad_llm_gqa_tq_splitk_reduce_k<4><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, 0, d_pos0, b, swa_window, n_head, dh, n_splits);
        return 0;
    }
    int ny = (gqa * b + 7) / 8;
    dim3 gs(n_head_kv, ny, n_splits);
    if (bits == 3) {
        if (dh == 64) { rad_llm_gqa_batch_tq_splitk_k<2, 3><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits, ring_mask); rad_llm_gqa_tq_splitk_reduce_k<2><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, 0, d_pos0, b, swa_window, n_head, dh, n_splits); }
        else { rad_llm_gqa_batch_tq_splitk_k<4, 3><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits, ring_mask); rad_llm_gqa_tq_splitk_reduce_k<4><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, 0, d_pos0, b, swa_window, n_head, dh, n_splits); }
    } else {
        if (dh == 64) { rad_llm_gqa_batch_tq_splitk_k<2, 4><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits, ring_mask); rad_llm_gqa_tq_splitk_reduce_k<2><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, 0, d_pos0, b, swa_window, n_head, dh, n_splits); }
        else { rad_llm_gqa_batch_tq_splitk_k<4, 4><<<gs, 256, 0, s>>>(q, k_tq, v_tq, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, 0, d_pos0, b, n_head, n_head_kv, dh, swa_window, softcap, is_tree, n_splits, ring_mask); rad_llm_gqa_tq_splitk_reduce_k<4><<<dim3(n_head, b), 128, 0, s>>>(g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, 0, d_pos0, b, swa_window, n_head, dh, n_splits); }
    }
    return 0;
}

int rad_llm_tq_compact_tree(
    hipStream_t s, uint32_t* k_tq, uint32_t* v_tq, const int* d_path,
    int pos0, int n_head_kv, int dh, int bits, int n_acc
) {
    int ring_mask = rad_rocm_kv_ring_mask(k_tq);
    int kw = tq_k_words(dh, bits);
    int vw = tq_v_words(dh, bits);
    rad_llm_tq_compact_tree_k<<<dim3(n_head_kv), dim3(128), 0, s>>>(
        k_tq, v_tq, d_path, pos0, n_head_kv, kw, vw, n_acc, ring_mask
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
    int b_cnt, int n_head_kv, int dh, int ring_mask
) {
    int kh = blockIdx.x;
    int t = blockIdx.y;
    if (kh >= n_head_kv || t >= b_cnt) return;
    int pos = d_kv_pos[t];
    if (pos < 0) return;
    int slot = ring_mask ? (pos & ring_mask) : pos;
    size_t in_off = ((size_t)t * n_head_kv + kh) * dh;
    uint32_t* kdst = k_ptrs.p[t] + ((size_t)slot * n_head_kv + kh) * tq_k_words(dh, BITS);
    uint32_t* vdst = v_ptrs.p[t] + ((size_t)slot * n_head_kv + kh) * tq_v_words(dh, BITS);
    tq_store_kv_body<DL, BITS>(k_in + in_off, v_in + in_off, kdst, vdst, threadIdx.x, dh);
}

template <int DL, int BITS>
__global__ void rad_llm_gqa_decode_tq_multi_k(
    const float* __restrict__ q,
    TqMultiConstPtrs16 k_ptrs,
    TqMultiConstPtrs16 v_ptrs,
    float* __restrict__ out,
    const int* __restrict__ d_kv_pos,
    int b_cnt, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int ring_mask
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
        int slot = ring_mask ? (pos & ring_mask) : pos;
        const uint32_t* kp = k_tq + ((size_t)slot * n_head_kv + kh) * kw;
        uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
        uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
        uint32_t kh_u = __shfl(raw0, 0, 32);
        __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
        float sk = __half2float(__low2half(kh2));
        float sr = __half2float(__high2half(kh2));
        float dm = 0.0f;
        float dr = 0.0f;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int b0 = 1 + i * BITS;
            uint32_t w0 = (b0 < 32) ? __shfl(raw0, b0, 32) : __shfl(raw1, b0 - 32, 32);
            uint32_t w1 = (b0 + 1 < 32) ? __shfl(raw0, b0 + 1, 32) : __shfl(raw1, b0 - 31, 32);
            uint32_t w2 = (b0 + 2 < 32) ? __shfl(raw0, b0 + 2, 32) : __shfl(raw1, b0 - 30, 32);
            float cv;
            if constexpr (BITS == 3) {
                cv = tq3_decode_bits(w0, w1, w2, lmask);
            } else {
                uint32_t w3 = (b0 + 3 < 32) ? __shfl(raw0, b0 + 3, 32) : __shfl(raw1, b0 - 29, 32);
                cv = tq4_decode_bits(w0, w1, w2, w3, lmask);
            }
            dm = fmaf(q1[i], cv, dm);
            int ridx = 1 + DL * BITS + i;
            uint32_t qs = (ridx < 32) ? __shfl(raw0, ridx, 32) : __shfl(raw1, ridx - 32, 32);
            dr += (qs & lmask) ? q2[i] : -q2[i];
        }
        float dot = tq_warp_sum(fmaf(sk, dm, sr * dr));
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
        if (dot < m_w - 18.0f) continue;
        const uint32_t* vp = v_tq + ((size_t)slot * n_head_kv + kh) * vw;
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
            float cv;
            if constexpr (BITS == 3) {
                cv = tq3_decode_bits(w0, w1, w2, lmask);
            } else {
                uint32_t w3 = (b0 + 3 < 32) ? __shfl(vr0, b0 + 3, 32) : __shfl(vr1, b0 - 29, 32);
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
    hipStream_t s, const float* k_in, const float* v_in,
    uint32_t* const* k_ptrs, uint32_t* const* v_ptrs, const int* d_kv_pos,
    int b, int n_head_kv, int dh, int bits
) {
    if (b <= 0 || b > 256 || (dh != 64 && dh != 128 && dh != 256)) return -1;
    int ring_mask = rad_rocm_kv_ring_mask(k_ptrs[0]);
    size_t kv_stride = (size_t)n_head_kv * (size_t)dh;
    for (int u0 = 0; u0 < b; u0 += 16) {
        int cnt = (b - u0 > 16) ? 16 : (b - u0);
        TqMultiPtrs16 kp{}, vp{};
        for (int i = 0; i < cnt; ++i) { kp.p[i] = k_ptrs[u0 + i]; vp.p[i] = v_ptrs[u0 + i]; }
        dim3 g(n_head_kv, cnt);
        const float* ku = k_in + (size_t)u0 * kv_stride;
        const float* vu = v_in + (size_t)u0 * kv_stride;
        if (bits == 3) {
            if (dh == 64) rad_llm_tq_store_kv_multi_k<2, 3><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh, ring_mask);
            else if (dh == 128) rad_llm_tq_store_kv_multi_k<4, 3><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh, ring_mask);
            else rad_llm_tq_store_kv_multi_k<8, 3><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh, ring_mask);
        } else {
            if (dh == 64) rad_llm_tq_store_kv_multi_k<2, 4><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh, ring_mask);
            else if (dh == 128) rad_llm_tq_store_kv_multi_k<4, 4><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh, ring_mask);
            else rad_llm_tq_store_kv_multi_k<8, 4><<<g, 32, 0, s>>>(ku, vu, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh, ring_mask);
        }
    }
    return 0;
}

int rad_llm_gqa_decode_tq_multi(
    hipStream_t s, const float* q,
    const uint32_t* const* k_ptrs, const uint32_t* const* v_ptrs,
    float* out, const int* d_kv_pos, int b,
    int n_head, int n_head_kv, int dh, int swa_window, float softcap, int bits
) {
    if (b <= 0 || b > 256 || (dh != 64 && dh != 128 && dh != 256)) return -1;
    rad_rocm_invalidate_xi8(out);
    int ring_mask = rad_rocm_kv_ring_mask(k_ptrs[0]);
    if (ring_mask == 0 && dh == 256 && b <= 16) {
        int n_splits = (b <= 4) ? 64 : ((b <= 8) ? 32 : 16);
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        size_t need_o = need_ml * 256u;
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        bool capturing = (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone);
        if (!capturing) ensure_tq_splitk(s, need_ml, need_o);
        if (g_tq_sk_cap_ml >= need_ml && g_tq_sk_cap_o >= need_o && g_tq_sk_m && g_tq_sk_l && g_tq_sk_o) {
            if (rad_rocm_gqa_decode_tq_multi_splitk_dh256(s, q, k_ptrs, v_ptrs, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, d_kv_pos, b, n_head, n_head_kv, swa_window, softcap, bits, n_splits) == 0) return 0;
        }
    }
    size_t stride = (size_t)n_head * (size_t)dh;
    for (int u0 = 0; u0 < b; u0 += 16) {
        int cnt = (b - u0 > 16) ? 16 : (b - u0);
        TqMultiConstPtrs16 kp{}, vp{};
        for (int i = 0; i < cnt; ++i) { kp.p[i] = k_ptrs[u0 + i]; vp.p[i] = v_ptrs[u0 + i]; }
        dim3 g(n_head, cnt);
        const float* qu = q + (size_t)u0 * stride;
        float* ou = out + (size_t)u0 * stride;
        if (bits == 3) {
            if (dh == 64) rad_llm_gqa_decode_tq_multi_k<2, 3><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
            else if (dh == 128) rad_llm_gqa_decode_tq_multi_k<4, 3><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
            else rad_llm_gqa_decode_tq_multi_k<8, 3><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
        } else {
            if (dh == 64) rad_llm_gqa_decode_tq_multi_k<2, 4><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
            else if (dh == 128) rad_llm_gqa_decode_tq_multi_k<4, 4><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
            else rad_llm_gqa_decode_tq_multi_k<8, 4><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, swa_window, softcap, ring_mask);
        }
    }
    return 0;
}

}

struct TqMultiStoreArgs16 {
    uint32_t* kc[16];
    uint32_t* vc[16];
    uint32_t* const* d_kc;
    uint32_t* const* d_vc;
    const int* d_off;
    const int* d_len;
    int off[16];
    int len[16];
    int ring_mask;
};

struct TqMultiGqaArgs16 {
    const uint32_t* kc[16];
    const uint32_t* vc[16];
    const uint32_t* const* d_kc;
    const uint32_t* const* d_vc;
    const int* d_off;
    const int* d_len;
    int off[16];
    int len[16];
    int pos0[16];
    int ring_mask;
};

template <int DL, int BITS>
__global__ void rad_llm_tq_store_kv_multi_dev_k(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    TqMultiStoreArgs16 args,
    const int* __restrict__ d_kv_pos,
    int cnt, int n_head_kv, int dh
) {
    int kh = blockIdx.x;
    int t = blockIdx.y;
    int u = blockIdx.z;
    if (kh >= n_head_kv || u >= cnt) return;
    int ku = args.d_len ? args.d_len[u] : args.len[u];
    if (t >= ku) return;
    int uoff = args.d_off ? args.d_off[u] : args.off[u];
    int g_idx = uoff + t;
    int pos = d_kv_pos[g_idx];
    if (pos < 0) return;
    int slot = args.ring_mask ? (pos & args.ring_mask) : pos;
    uint32_t* kbase = args.d_kc ? args.d_kc[u] : args.kc[u];
    uint32_t* vbase = args.d_vc ? args.d_vc[u] : args.vc[u];
    size_t in_off = ((size_t)g_idx * n_head_kv + kh) * dh;
    uint32_t* kdst = kbase + ((size_t)slot * n_head_kv + kh) * tq_k_words(dh, BITS);
    uint32_t* vdst = vbase + ((size_t)slot * n_head_kv + kh) * tq_v_words(dh, BITS);
    tq_store_kv_body<DL, BITS>(k_in + in_off, v_in + in_off, kdst, vdst, threadIdx.x, dh);
}

template <int BITS>
__global__ __launch_bounds__(256, 2) void rad_llm_gqa_batch_tq_splitk_wmma_dh256_multi_k(
    const float* __restrict__ q,
    TqMultiGqaArgs16 args,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    const int* __restrict__ d_kv_pos,
    int cnt, int ny, int n_head, int n_head_kv,
    int swa_window, float softcap, int is_tree, int use_dpos, int n_splits
) {
    int kh = blockIdx.x;
    int u = blockIdx.y / ny;
    int iy = blockIdx.y - u * ny;
    int sp = blockIdx.z;
    if (kh >= n_head_kv || u >= cnt) return;
    int uoff = args.d_off ? args.d_off[u] : args.off[u];
    int b_cnt = args.d_len ? args.d_len[u] : args.len[u];
    int pos0 = use_dpos ? d_kv_pos[uoff] : args.pos0[u];
    const uint32_t* k_tq = args.d_kc ? args.d_kc[u] : args.kc[u];
    const uint32_t* v_tq = args.d_vc ? args.d_vc[u] : args.vc[u];
    int ring_mask = args.ring_mask;
    const float* q_u = q + (size_t)uoff * (size_t)n_head * 256u;

    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int q_tile = wid >> 2;
    int dw = wid & 3;
    int qi_blk = iy * 32;
    if (qi_blk >= total_q) return;
    int qi_base = qi_blk + q_tile * 16;
    int qi = qi_base + col;
    bool vq = (qi < total_q);
    int t_q = vq ? (qi / gqa) : 0;
    int h_q = vq ? (kh * gqa + (qi % gqa)) : 0;

    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int s_base, chunk, eff_splits;
    tq_split_params(start_all, end_all, n_splits, s_base, chunk, eff_splits);
    if (sp >= eff_splits) return;
    int s_beg = s_base + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);

    if (s_beg >= s_end) {
        if (vq && dw == 0 && half == 0) {
            size_t sidx = ((size_t)(uoff + t_q) * n_head + h_q) * (size_t)n_splits + (size_t)sp;
            sk_m[sidx] = -1e30f;
            sk_l[sidx] = 0.0f;
        }
        return;
    }

    int q_end = is_tree ? end_all : (pos0 + t_q + 1);
    int q_start = (swa_window > 0 && q_end > swa_window) ? (q_end - swa_window) : 0;
    uint64_t anc_q = (vq && is_tree && d_tree_anc != nullptr) ? d_tree_anc[t_q] : ~0ULL;

    float inv_sqrt_d = rsqrtf(256.0f);
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : LOG2E);
    uint32_t lmask = 1u << lane;

    __shared__ union {
        struct {
            _Float16 k1[16][264];
            _Float16 kr[16][264];
            float s[2][4][16][17];
        } ks;
        _Float16 vt[256][24];
    } sm_kv;
    __shared__ uint32_t sm_vneed[2];

    wmma_h8_v q1_reg[4];
    wmma_h8_v q2_reg[4];
    int d_off = dw * 64;

    for (int qt = 0; qt < 2; ++qt) {
        int qbase_t = qi_blk + qt * 16;
        if (qbase_t >= total_q) {
            if (q_tile == qt) {
#pragma unroll
                for (int db = 0; db < 4; ++db) {
                    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                    q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&z4);
                    q2_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&z4);
                }
            }
            continue;
        }
        for (int sub = 0; sub < 2; ++sub) {
            int qi_u = wid + sub * 8;
            int qiu = qbase_t + qi_u;
            if (qiu < total_q) {
                int tu = qiu / gqa;
                int hu = kh * gqa + (qiu % gqa);
                const float* qh = q_u + ((size_t)tu * n_head + hu) * 256u;
                float q1[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int d = lane * 8 + i;
                    q1[i] = qh[d] * q_scale * tq_sign(d, 0x51a7c3d9u);
                }
                tq_fwht_warp<8>(q1, lane, inv_sqrt_d);
                wmma_h8_v h1;
#pragma unroll
                for (int i = 0; i < 8; ++i) h1[i] = (_Float16)q1[i];
                *reinterpret_cast<uint4*>(&sm_kv.ks.k1[qi_u][lane * 8]) = *reinterpret_cast<const uint4*>(&h1);
                float q2[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int d = lane * 8 + i;
                    q2[i] = (float)h1[i] * tq_sign(d, 0xa3f19b27u);
                }
                tq_fwht_warp<8>(q2, lane, inv_sqrt_d);
                wmma_h8_v h2;
#pragma unroll
                for (int i = 0; i < 8; ++i) h2[i] = (_Float16)q2[i];
                *reinterpret_cast<uint4*>(&sm_kv.ks.kr[qi_u][lane * 8]) = *reinterpret_cast<const uint4*>(&h2);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv.ks.k1[qi_u][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_kv.ks.kr[qi_u][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (q_tile == qt) {
#pragma unroll
            for (int db = 0; db < 4; ++db) {
                int dbase = d_off + db * 16 + half * 8;
                uint4 v1 = *reinterpret_cast<const uint4*>(&sm_kv.ks.k1[col][dbase]);
                uint4 v2 = *reinterpret_cast<const uint4*>(&sm_kv.ks.kr[col][dbase]);
                q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v1);
                q2_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&v2);
            }
        }
        __syncthreads();
    }

    int kw = tq_k_words(256, BITS);
    int vw = tq_v_words(256, BITS);
    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        if (tid < 2) sm_vneed[tid] = 0u;
#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            int tk = wid + sub * 8;
            if (tk < n_kv) {
                int ks = k_base + tk;
                int slot = ring_mask ? (ks & ring_mask) : ks;
                const uint32_t* kp = k_tq + ((size_t)slot * n_head_kv + kh) * kw;
                uint32_t raw0 = (lane < kw) ? kp[lane] : 0u;
                uint32_t raw1 = (lane + 32 < kw) ? kp[lane + 32] : 0u;
                uint32_t kh_u = __shfl(raw0, 0, 32);
                __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
                float sk = __half2float(__low2half(kh2));
                _Float16 sr_p = (_Float16)__half2float(__high2half(kh2));
                _Float16 sr_n = -sr_p;
                wmma_h8_v hm;
                wmma_h8_v hr;
                if constexpr (BITS == 3) {
#pragma unroll 1
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * 3;
                        uint32_t w0 = __shfl(raw0, b0, 32);
                        uint32_t w1 = __shfl(raw0, b0 + 1, 32);
                        uint32_t w2 = __shfl(raw0, b0 + 2, 32);
                        hm[i] = (_Float16)(sk * tq3_decode_bits(w0, w1, w2, lmask));
                        int ridx = 25 + i;
                        uint32_t rw = (ridx < 32) ? __shfl(raw0, ridx, 32) : __shfl(raw1, ridx - 32, 32);
                        hr[i] = (rw & lmask) ? sr_p : sr_n;
                    }
                } else {
#pragma unroll 1
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * 4;
                        uint32_t w0 = (b0 < 32) ? __shfl(raw0, b0, 32) : __shfl(raw1, b0 - 32, 32);
                        uint32_t w1 = (b0 + 1 < 32) ? __shfl(raw0, b0 + 1, 32) : __shfl(raw1, b0 - 31, 32);
                        uint32_t w2 = (b0 + 2 < 32) ? __shfl(raw0, b0 + 2, 32) : __shfl(raw1, b0 - 30, 32);
                        uint32_t w3 = (b0 + 3 < 32) ? __shfl(raw0, b0 + 3, 32) : __shfl(raw1, b0 - 29, 32);
                        hm[i] = (_Float16)(sk * tq4_decode_bits(w0, w1, w2, w3, lmask));
                        uint32_t rw = __shfl(raw1, 1 + i, 32);
                        hr[i] = (rw & lmask) ? sr_p : sr_n;
                    }
                }
                *reinterpret_cast<uint4*>(&sm_kv.ks.k1[tk][lane * 8]) = *reinterpret_cast<const uint4*>(&hm);
                *reinterpret_cast<uint4*>(&sm_kv.ks.kr[tk][lane * 8]) = *reinterpret_cast<const uint4*>(&hr);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv.ks.k1[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_kv.ks.kr[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (qi_base < total_q) {
#pragma unroll
            for (int db = 0; db < 4; ++db) {
                int dbase = d_off + db * 16 + half * 8;
                uint4 vm = *reinterpret_cast<const uint4*>(&sm_kv.ks.k1[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vm), q1_reg[db], s_v);
                uint4 vr = *reinterpret_cast<const uint4*>(&sm_kv.ks.kr[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vr), q2_reg[db], s_v);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_kv.ks.s[q_tile][dw][col][half * 8 + i] = s_v[i];
        }
        __syncthreads();

        float sc_arr[8];
        float m_new = m_q;
        uint32_t tmask = 0u;
        if (qi_base < total_q) {
            float local_max = -1e30f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + tk;
                bool ok = vq && (tk < n_kv) && (ks >= q_start) && (ks < q_end)
                    && (!is_tree || ks < pos0 || (((anc_q >> (uint32_t)(ks - pos0)) & 1ULL) != 0ULL));
                if (ok) {
                    float sc = sm_kv.ks.s[q_tile][0][col][tk] + sm_kv.ks.s[q_tile][1][col][tk] + sm_kv.ks.s[q_tile][2][col][tk] + sm_kv.ks.s[q_tile][3][col][tk];
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
            float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
            m_new = fmaxf(m_q, tile_max);
            if (vq && tile_max > -1e29f && tile_max >= m_new - 18.0f) {
                float thr = m_new - 18.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
            if (dw == 0 && lane == 0) sm_vneed[q_tile] = tmask;
        }
        __syncthreads();

        uint32_t vneed = sm_vneed[0] | sm_vneed[1];
        if (vneed != 0u) {
#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                int tk = wid + sub * 8;
                if (tk < n_kv && ((vneed >> tk) & 1u)) {
                    int ks = k_base + tk;
                    int slot = ring_mask ? (ks & ring_mask) : ks;
                    const uint32_t* vp = v_tq + ((size_t)slot * n_head_kv + kh) * vw;
                    uint32_t vr0 = (lane < vw) ? vp[lane] : 0u;
                    uint32_t vr1 = (lane + 32 < vw) ? vp[lane + 32] : 0u;
                    uint32_t vh_u = __shfl(vr0, 0, 32);
                    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
                    if constexpr (BITS == 3) {
#pragma unroll 1
                        for (int i = 0; i < 8; ++i) {
                            int b0 = 1 + i * 3;
                            uint32_t w0 = __shfl(vr0, b0, 32);
                            uint32_t w1 = __shfl(vr0, b0 + 1, 32);
                            uint32_t w2 = __shfl(vr0, b0 + 2, 32);
                            sm_kv.vt[lane * 8 + i][tk] = (_Float16)(sv * tq3_decode_bits(w0, w1, w2, lmask));
                        }
                    } else {
#pragma unroll 1
                        for (int i = 0; i < 8; ++i) {
                            int b0 = 1 + i * 4;
                            uint32_t w0 = (b0 < 32) ? __shfl(vr0, b0, 32) : __shfl(vr1, b0 - 32, 32);
                            uint32_t w1 = (b0 + 1 < 32) ? __shfl(vr0, b0 + 1, 32) : __shfl(vr1, b0 - 31, 32);
                            uint32_t w2 = (b0 + 2 < 32) ? __shfl(vr0, b0 + 2, 32) : __shfl(vr1, b0 - 30, 32);
                            uint32_t w3 = (b0 + 3 < 32) ? __shfl(vr0, b0 + 3, 32) : __shfl(vr1, b0 - 29, 32);
                            sm_kv.vt[lane * 8 + i][tk] = (_Float16)(sv * tq4_decode_bits(w0, w1, w2, w3, lmask));
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) sm_kv.vt[lane * 8 + i][tk] = (_Float16)0.0f;
                }
            }
            __syncthreads();

            if (tmask != 0u) {
                bool need_rescale = (m_q > -1e29f && m_new > m_q);
                float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
                wmma_h8_v p_reg;
                float local_sum = 0.0f;
                float p_thr = m_new - 18.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int tk = half * 8 + i;
                    float p = (((vneed >> tk) & 1u) && sc_arr[i] >= p_thr && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                    p_reg[i] = (_Float16)p;
                    local_sum += p;
                }
                l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
                m_q = m_new;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int db = 0; db < 4; ++db) o_acc[db] *= alpha;
                }
#pragma unroll
                for (int db = 0; db < 4; ++db) {
                    int d_row = d_off + db * 16 + col;
                    uint4 vv = *reinterpret_cast<const uint4*>(&sm_kv.vt[d_row][half * 8]);
                    o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vv), p_reg, o_acc[db]);
                }
            }
            __syncthreads();
        } else {
            __syncthreads();
        }
    }

    if (vq) {
        size_t sidx = ((size_t)(uoff + t_q) * n_head + h_q) * (size_t)n_splits + (size_t)sp;
        if (dw == 0 && half == 0) {
            sk_m[sidx] = m_q;
            sk_l[sidx] = l_q;
        }
        if (l_q > 0.0f) {
            float* op = sk_o + sidx * 256u + (size_t)d_off;
#pragma unroll
            for (int db = 0; db < 4; ++db) {
#pragma unroll
                for (int i = 0; i < 8; ++i) op[db * 16 + half * 8 + i] = o_acc[db][i];
            }
        }
    }
}

template <int DL>
__global__ void rad_llm_gqa_tq_splitk_reduce_multi_k(
    TqMultiGqaArgs16 args,
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    const float* __restrict__ sk_o,
    float* __restrict__ out,
    const int* __restrict__ d_kv_pos,
    int cnt, int swa_window, int n_head, int dh, int use_dpos, int n_splits
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int u = blockIdx.z;
    if (h >= n_head || u >= cnt) return;
    int b_cnt = args.d_len ? args.d_len[u] : args.len[u];
    if (t >= b_cnt) return;
    int uoff = args.d_off ? args.d_off[u] : args.off[u];
    int pos0 = use_dpos ? d_kv_pos[uoff] : args.pos0[u];
    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int s_base, chunk, eff_splits;
    tq_split_params(start_all, end_all, n_splits, s_base, chunk, eff_splits);
    (void)s_base;
    (void)chunk;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    size_t base = ((size_t)(uoff + t) * n_head + h) * (size_t)n_splits;
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][256];
    float m_w = -1e30f;
    for (int sp = wid; sp < eff_splits; sp += 4) {
        float ms = sk_m[base + sp];
        if (ms > m_w) m_w = ms;
    }
    if (lane == 0) sm_m[wid] = m_w;
    __syncthreads();
    float m_max = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float l_w = 0.0f;
    float fin[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) fin[i] = 0.0f;
    for (int sp = wid; sp < eff_splits; sp += 4) {
        float ls = sk_l[base + sp];
        if (ls > 0.0f) {
            float w = exp2f(sk_m[base + sp] - m_max);
            l_w += ls * w;
            const float* op = sk_o + (base + sp) * (size_t)dh;
#pragma unroll
            for (int i = 0; i < DL; ++i) fin[i] = fmaf(w, op[lane * DL + i], fin[i]);
        }
    }
    if (lane == 0) sm_l[wid] = l_w;
#pragma unroll
    for (int i = 0; i < DL; ++i) sm_o[wid][lane * DL + i] = fin[i];
    __syncthreads();
    if (wid == 0) {
        float l_sum = sm_l[0] + sm_l[1] + sm_l[2] + sm_l[3];
        float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            fin[i] = (sm_o[0][d] + sm_o[1][d] + sm_o[2][d] + sm_o[3][d]) * inv;
        }
        tq_fwht_warp<DL>(fin, lane, rsqrtf((float)dh));
        float* oh = out + ((size_t)(uoff + t) * n_head + h) * (size_t)dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            oh[d] = fin[i] * tq_sign(d, 0x51a7c3d9u);
        }
    }
}

extern "C" {

int rad_llm_tq_store_kv_multi_dev(
    hipStream_t s, const float* k_in, const float* v_in,
    uint32_t* const* k_ptrs, uint32_t* const* v_ptrs,
    const int* offsets, const int* lengths, const int* d_kv_pos,
    int n_users, int max_ku, int n_head_kv, int dh, int bits
) {
    bool dp_ol = (n_users <= -1000);
    bool dp = (n_users < 0);
    int nu = dp_ol ? -(n_users + 1000) : (dp ? -n_users : n_users);
    if (nu <= 0 || nu > 256 || max_ku <= 0 || (dh != 64 && dh != 128 && dh != 256)) return 1;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        TqMultiStoreArgs16 args{};
        args.ring_mask = rad_rocm_kv_ring_mask(dp ? (const void*)k_ptrs : (const void*)k_ptrs[u0]);
        if (dp) {
            args.d_kc = k_ptrs + u0;
            args.d_vc = v_ptrs + u0;
        }
        if (dp_ol) {
            args.d_off = offsets + u0;
            args.d_len = lengths + u0;
        }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) { args.kc[i] = k_ptrs[u]; args.vc[i] = v_ptrs[u]; }
            if (!dp_ol) {
                args.off[i] = offsets[u];
                args.len[i] = lengths[u];
            }
        }
        dim3 g(n_head_kv, max_ku, cnt);
        if (bits == 3) {
            if (dh == 64) rad_llm_tq_store_kv_multi_dev_k<2, 3><<<g, 32, 0, s>>>(k_in, v_in, args, d_kv_pos, cnt, n_head_kv, dh);
            else if (dh == 128) rad_llm_tq_store_kv_multi_dev_k<4, 3><<<g, 32, 0, s>>>(k_in, v_in, args, d_kv_pos, cnt, n_head_kv, dh);
            else rad_llm_tq_store_kv_multi_dev_k<8, 3><<<g, 32, 0, s>>>(k_in, v_in, args, d_kv_pos, cnt, n_head_kv, dh);
        } else {
            if (dh == 64) rad_llm_tq_store_kv_multi_dev_k<2, 4><<<g, 32, 0, s>>>(k_in, v_in, args, d_kv_pos, cnt, n_head_kv, dh);
            else if (dh == 128) rad_llm_tq_store_kv_multi_dev_k<4, 4><<<g, 32, 0, s>>>(k_in, v_in, args, d_kv_pos, cnt, n_head_kv, dh);
            else rad_llm_tq_store_kv_multi_dev_k<8, 4><<<g, 32, 0, s>>>(k_in, v_in, args, d_kv_pos, cnt, n_head_kv, dh);
        }
    }
    return 0;
}

int rad_llm_gqa_batch_tq_dpos_multi(
    hipStream_t s, const float* q,
    const uint32_t* const* kc_ptrs, const uint32_t* const* vc_ptrs,
    const int* offsets, const int* lengths, const int* pos0_imms,
    const uint64_t* d_tree_anc, float* out, const int* d_kv_pos,
    int n_users, int max_ku, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int bits, int use_dpos
) {
    bool dp_ol = (n_users <= -1000);
    bool dp = (n_users < 0);
    int nu = dp_ol ? -(n_users + 1000) : (dp ? -n_users : n_users);
    if (nu <= 0 || nu > 256 || max_ku <= 0 || max_ku > 32 || dh != 256 || n_head_kv <= 0) return 1;
    int total_b = 0;
    if (dp_ol) {
        total_b = nu * max_ku;
        if (total_b > 64) total_b = 64;
    } else {
        for (int u = 0; u < nu; ++u) {
            int e = offsets[u] + lengths[u];
            if (e > total_b) total_b = e;
        }
    }
    if (total_b <= 0) return 1;
    rad_rocm_invalidate_xi8(out);
    int gqa = n_head / n_head_kv;
    int ny = (gqa * max_ku + 31) / 32;
    int n_splits = (nu >= 4) ? 8 : ((max_ku <= 8 && total_b <= 64) ? 16 : 8);
    size_t need_ml = (size_t)total_b * (size_t)n_head * (size_t)n_splits;
    size_t need_o = need_ml * 256u;
    size_t alloc_ml = (need_ml > 32768u) ? need_ml : 32768u;
    size_t alloc_o = alloc_ml * 256u;
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    bool capturing = (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone);
    if (!capturing) ensure_tq_splitk(s, alloc_ml, alloc_o);
    if (g_tq_sk_cap_ml < need_ml || g_tq_sk_cap_o < need_o || !g_tq_sk_m || !g_tq_sk_l || !g_tq_sk_o) return 1;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        TqMultiGqaArgs16 args{};
        args.ring_mask = rad_rocm_kv_ring_mask(dp ? (const void*)kc_ptrs : (const void*)kc_ptrs[u0]);
        if (dp) {
            args.d_kc = kc_ptrs + u0;
            args.d_vc = vc_ptrs + u0;
        }
        if (dp_ol) {
            args.d_off = offsets + u0;
            args.d_len = lengths + u0;
        }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) { args.kc[i] = kc_ptrs[u]; args.vc[i] = vc_ptrs[u]; }
            if (!dp_ol) {
                args.off[i] = offsets[u];
                args.len[i] = lengths[u];
            }
            args.pos0[i] = pos0_imms ? pos0_imms[u] : 0;
        }
        dim3 gs(n_head_kv, cnt * ny, n_splits);
        if (bits == 3) {
            rad_llm_gqa_batch_tq_splitk_wmma_dh256_multi_k<3><<<gs, 256, 0, s>>>(
                q, args, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, d_kv_pos,
                cnt, ny, n_head, n_head_kv, swa_window, softcap, 1, use_dpos, n_splits);
        } else {
            rad_llm_gqa_batch_tq_splitk_wmma_dh256_multi_k<4><<<gs, 256, 0, s>>>(
                q, args, d_tree_anc, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, d_kv_pos,
                cnt, ny, n_head, n_head_kv, swa_window, softcap, 1, use_dpos, n_splits);
        }
        rad_llm_gqa_tq_splitk_reduce_multi_k<8><<<dim3(n_head, max_ku, cnt), 128, 0, s>>>(
            args, g_tq_sk_m, g_tq_sk_l, g_tq_sk_o, out, d_kv_pos,
            cnt, swa_window, n_head, 256, use_dpos, n_splits);
    }
    return 0;
}

}
