#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr float QSA_LOG2E = 1.4426950408889634f;

extern "C" int rad_cuda_qsa_build_union8(
    cudaStream_t s, const int* top_blocks, const int* n_sel,
    int b, int top_k_blocks, const uint32_t** out_u, const int** out_ucnt
);
extern "C" int rad_cuda_qsa_get_splitk(
    cudaStream_t s, size_t need_ml, size_t need_o,
    float** out_m, float** out_l, float** out_o
);

static __device__ __forceinline__ float cqsa_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

static __device__ __forceinline__ float cqsa_warp_max32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}


static __device__ __forceinline__ float cqsa_sign(int d, uint32_t seed) {
    uint32_t h = (uint32_t)d * 0x9e3779b1u ^ seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

static __device__ __forceinline__ void cqsa_fwht_warp8(float v[8], int lane, float inv_sqrt_d) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = v[i], b = v[i + 1]; v[i] = a + b; v[i + 1] = a - b; }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], b0 = v[i + 2], a1 = v[i + 1], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 2] = a0 - b0; v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { float a = v[i], b = v[i + 4]; v[i] = a + b; v[i + 4] = a - b; }
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        int hi = lane & off;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], off);
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sqrt_d;
}

static __device__ __forceinline__ float cqsatq3_dec(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t lmask) {
    bool s = (w2 & lmask) != 0u;
    bool b0 = ((w0 & lmask) != 0u) ^ (!s);
    bool b1 = ((w1 & lmask) != 0u) ^ (!s);
    float mag = b1 ? (b0 ? 2.15194f : 1.34391f) : (b0 ? 0.75601f : 0.24509f);
    return s ? mag : -mag;
}

static __device__ __constant__ float CQSATQ4_C[16] = {
    -2.73259f, -2.06902f, -1.61805f, -1.25615f,
    -0.94234f, -0.65676f, -0.38805f, -0.12840f,
     0.12840f,  0.38805f,  0.65676f,  0.94234f,
     1.25615f,  1.61805f,  2.06902f,  2.73259f
};


template <int BITS>
__global__ void rad_cuda_qsa_gqa_tq_b1_dh256_k(
    const float* __restrict__ Q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    const int* __restrict__ d_pos0,
    int pos0_imm, int n_head, int n_head_kv,
    int kpool, int top_k_blocks, float softcap, int n_splits
) {
    int kh = blockIdx.x;
    int sp = blockIdx.y;
    int gqa = n_head / n_head_kv;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    if (kh >= n_head_kv) return;
    bool vq = (wid < gqa);
    int h = vq ? (kh * gqa + wid) : 0;

    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int end_tok = pos0 + 1;
    int nv_t = end_tok / kpool;
    int nsel = n_sel[0];
    bool use_sparse = (nsel > 0);
    const float inv_sqrt_d = 0.0625f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : QSA_LOG2E);
    uint32_t lmask = 1u << lane;
    int kw = 1 + 8 * (BITS + 1);
    int vw = 1 + 8 * BITS;

    float q1[8], q2[8], oa[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane * 8 + i;
        q1[i] = vq ? (Q[(size_t)h * 256u + d] * q_scale * cqsa_sign(d, 0x51a7c3d9u)) : 0.0f;
        oa[i] = 0.0f;
    }
    if (vq) {
        cqsa_fwht_warp8(q1, lane, inv_sqrt_d);
#pragma unroll
        for (int i = 0; i < 8; ++i) q2[i] = q1[i] * cqsa_sign(lane * 8 + i, 0xa3f19b27u);
        cqsa_fwht_warp8(q2, lane, inv_sqrt_d);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) q2[i] = 0.0f;
    }
    float mq = -1e30f, lq = 0.0f;

    __shared__ __half sm_km[16][256];
    __shared__ __half sm_kr[16][256];
    __shared__ int sm_tpos[16];
    __shared__ uint32_t sm_vneed;

    auto proc_tq = [&](int n_kv) {
        for (int sub = 0; sub < 2; ++sub) {
            int tk = wid + sub * 8;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0) {
                const uint32_t* kp = k_tq + ((size_t)ks * n_head_kv + kh) * kw;
                __half2 kh2 = *reinterpret_cast<const __half2*>(&kp[0]);
                float sk = __half2float(__low2half(kh2));
                float sr = __half2float(__high2half(kh2));
                __half hsr = __float2half(sr), hnsr = __float2half(-sr);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int b0 = 1 + i * BITS;
                    float cv = (BITS == 3)
                        ? cqsatq3_dec(kp[b0], kp[b0 + 1], kp[b0 + 2], lmask)
                        : CQSATQ4_C[((kp[b0] & lmask) ? 1 : 0) | ((kp[b0 + 1] & lmask) ? 2 : 0) | ((kp[b0 + 2] & lmask) ? 4 : 0) | ((kp[b0 + 3] & lmask) ? 8 : 0)];
                    sm_km[tk][lane * 8 + i] = __float2half(sk * cv);
                    sm_kr[tk][lane * 8 + i] = (kp[1 + 8 * BITS + i] & lmask) ? hsr : hnsr;
                }
            }
        }
        if (tid == 0) sm_vneed = 0u;
        __syncthreads();
        float sc[16];
        float tmax = -1e30f;
        if (vq) {
            for (int tk = 0; tk < n_kv; ++tk) {
                if (sm_tpos[tk] >= 0) {
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dot = fmaf(q1[i], __half2float(sm_km[tk][lane * 8 + i]), dot);
                        dot = fmaf(q2[i], __half2float(sm_kr[tk][lane * 8 + i]), dot);
                    }
                    dot = cqsa_warp_sum32(dot);
                    if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * QSA_LOG2E;
                    sc[tk] = dot;
                    tmax = fmaxf(tmax, dot);
                } else sc[tk] = -1e30f;
            }
        }
        float m_new = fmaxf(mq, tmax);
        uint32_t my_need = 0u;
        if (vq && tmax > -1e29f && tmax >= m_new - 20.0f) {
            float thr = m_new - 20.0f;
            for (int tk = 0; tk < n_kv; ++tk) if (sc[tk] >= thr) my_need |= (1u << tk);
        }
        if (lane == 0 && my_need) atomicOr(&sm_vneed, my_need);
        __syncthreads();
        uint32_t vneed = sm_vneed;
        if (vneed == 0u) return;
        for (int sub = 0; sub < 2; ++sub) {
            int tk = wid + sub * 8;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0 && ((vneed >> tk) & 1u)) {
                const uint32_t* vp = v_tq + ((size_t)ks * n_head_kv + kh) * vw;
                float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vp[0])));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int b0 = 1 + i * BITS;
                    float cv = (BITS == 3)
                        ? cqsatq3_dec(vp[b0], vp[b0 + 1], vp[b0 + 2], lmask)
                        : CQSATQ4_C[((vp[b0] & lmask) ? 1 : 0) | ((vp[b0 + 1] & lmask) ? 2 : 0) | ((vp[b0 + 2] & lmask) ? 4 : 0) | ((vp[b0 + 3] & lmask) ? 8 : 0)];
                    sm_km[tk][lane * 8 + i] = __float2half(sv * cv);
                }
            }
        }
        __syncthreads();
        if (vq && my_need) {
            float alpha = (mq > -1e29f) ? ((m_new > mq) ? exp2f(mq - m_new) : 1.0f) : 0.0f;
            if (alpha != 1.0f) {
#pragma unroll
                for (int i = 0; i < 8; ++i) oa[i] *= alpha;
            }
            float ls = 0.0f;
            for (int tk = 0; tk < n_kv; ++tk) {
                if ((my_need >> tk) & 1u) {
                    float w = exp2f(sc[tk] - m_new);
                    ls += w;
#pragma unroll
                    for (int i = 0; i < 8; ++i) oa[i] = fmaf(w, __half2float(sm_km[tk][lane * 8 + i]), oa[i]);
                }
            }
            lq = lq * alpha + ls;
            mq = m_new;
        }
        __syncthreads();
    };

    if (!use_sparse) {
        int chunk = (end_tok + n_splits - 1) / n_splits;
        int s_beg = sp * chunk, s_end = min(end_tok, s_beg + chunk);
        for (int kb = s_beg; kb < s_end; kb += 16) {
            int n_kv = min(16, s_end - kb);
            if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (kb + tid) : -1;
            __syncthreads();
            proc_tq(n_kv);
        }
    } else {
        int blk_chunk = (nsel + n_splits - 1) / n_splits;
        int b_beg = sp * blk_chunk, b_end = min(nsel, b_beg + blk_chunk);
        int step_blks = 16 / kpool;
        for (int bi = b_beg; bi < b_end; bi += step_blks) {
            int nb = min(step_blks, b_end - bi);
            int n_kv = nb * kpool;
            if (tid < 16) {
                int bl = tid / kpool, sub = tid % kpool;
                sm_tpos[tid] = (bl < nb) ? (top_blocks[bi + bl] * kpool + sub) : -1;
            }
            __syncthreads();
            proc_tq(n_kv);
        }
        if (sp == 0) {
            int tail_beg = nv_t * kpool;
            if (tail_beg < end_tok) {
                int n_kv = min(16, end_tok - tail_beg);
                if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (tail_beg + tid) : -1;
                __syncthreads();
                proc_tq(n_kv);
            }
        }
    }

    if (vq) {
        size_t sidx = (size_t)h * (size_t)n_splits + (size_t)sp;
        if (lane == 0) { sk_m[sidx] = mq; sk_l[sidx] = lq; }
        if (lq > 0.0f) {
            float* op = sk_o + sidx * 256u + lane * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) op[i] = oa[i];
        }
    }
}

template <int BITS, bool SPLIT_K>
__global__ void rad_cuda_qsa_gqa_tq_union8_dh256_k(
    const float* __restrict__ Q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int kpool, float softcap, int is_tree, int n_splits
) {
    int gqa = n_head / n_head_kv;
    int h = blockIdx.x;
    int kh = h / gqa;
    int grp = blockIdx.y;
    int sp = SPLIT_K ? blockIdx.z : 0;
    int t_blk = grp * 8;
    if (h >= n_head || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int q_idx = t_blk + wid;
    bool vq = (q_idx < b_cnt);
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int q_pos = pos0 + q_idx;
    int ng = min(8, b_cnt - t_blk);
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    uint64_t anc = (vq && is_tree && d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;
    const float inv_sqrt_d = 0.0625f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : QSA_LOG2E);
    uint32_t lmask = 1u << lane;
    int kw = 1 + 8 * (BITS + 1);
    int vw = 1 + 8 * BITS;
    size_t stride_q = (size_t)n_head * 256u;

    float q1[8], q2[8], oa[8];
    if (vq) {
        const float* qp = Q + (size_t)q_idx * stride_q + (size_t)h * 256u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            q1[i] = qp[d] * q_scale * cqsa_sign(d, 0x51a7c3d9u);
            oa[i] = 0.0f;
        }
        cqsa_fwht_warp8(q1, lane, inv_sqrt_d);
#pragma unroll
        for (int i = 0; i < 8; ++i) q2[i] = q1[i] * cqsa_sign(lane * 8 + i, 0xa3f19b27u);
        cqsa_fwht_warp8(q2, lane, inv_sqrt_d);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) { q1[i] = 0.0f; q2[i] = 0.0f; oa[i] = 0.0f; }
    }
    float mq = -1e30f, lq = 0.0f;

    __shared__ __half sm_km[16][256];
    __shared__ __half sm_kr[16][256];
    __shared__ int sm_tpos[16];
    __shared__ uint8_t sm_tmask[16];
    __shared__ uint32_t sm_vneed;
    uint8_t my_bit = (uint8_t)(1u << (uint32_t)wid);

    auto proc_tq = [&](int n_kv, bool check_mask) {
        for (int sub = 0; sub < 2; ++sub) {
            int tk = wid + sub * 8;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0) {
                const uint32_t* kp = k_tq + ((size_t)ks * n_head_kv + kh) * kw;
                __half2 kh2 = *reinterpret_cast<const __half2*>(&kp[0]);
                float sk = __half2float(__low2half(kh2));
                float sr = __half2float(__high2half(kh2));
                __half hsr = __float2half(sr), hnsr = __float2half(-sr);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int b0 = 1 + i * BITS;
                    float cv = (BITS == 3)
                        ? cqsatq3_dec(kp[b0], kp[b0 + 1], kp[b0 + 2], lmask)
                        : CQSATQ4_C[((kp[b0] & lmask) ? 1 : 0) | ((kp[b0 + 1] & lmask) ? 2 : 0) | ((kp[b0 + 2] & lmask) ? 4 : 0) | ((kp[b0 + 3] & lmask) ? 8 : 0)];
                    sm_km[tk][lane * 8 + i] = __float2half(sk * cv);
                    sm_kr[tk][lane * 8 + i] = (kp[1 + 8 * BITS + i] & lmask) ? hsr : hnsr;
                }
            }
        }
        if (tid == 0) sm_vneed = 0u;
        __syncthreads();
        float sc[16];
        float tmax = -1e30f;
        if (vq) {
            for (int tk = 0; tk < n_kv; ++tk) {
                int ks = sm_tpos[tk];
                bool ok = (ks >= 0);
                if (ok && check_mask && ((sm_tmask[tk] & my_bit) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) { if (ks >= pos0 && (((anc >> (uint32_t)(ks - pos0)) & 1ULL) == 0ULL)) ok = false; }
                    else { if (ks > q_pos) ok = false; }
                }
                if (ok) {
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dot = fmaf(q1[i], __half2float(sm_km[tk][lane * 8 + i]), dot);
                        dot = fmaf(q2[i], __half2float(sm_kr[tk][lane * 8 + i]), dot);
                    }
                    dot = cqsa_warp_sum32(dot);
                    if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * QSA_LOG2E;
                    sc[tk] = dot;
                    tmax = fmaxf(tmax, dot);
                } else sc[tk] = -1e30f;
            }
        }
        float m_new = fmaxf(mq, tmax);
        uint32_t my_need = 0u;
        if (vq && tmax > -1e29f && tmax >= m_new - 20.0f) {
            float thr = m_new - 20.0f;
            for (int tk = 0; tk < n_kv; ++tk) if (sc[tk] >= thr) my_need |= (1u << tk);
        }
        if (lane == 0 && my_need) atomicOr(&sm_vneed, my_need);
        __syncthreads();
        uint32_t vneed = sm_vneed;
        if (vneed == 0u) return;
        for (int sub = 0; sub < 2; ++sub) {
            int tk = wid + sub * 8;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0 && ((vneed >> tk) & 1u)) {
                const uint32_t* vp = v_tq + ((size_t)ks * n_head_kv + kh) * vw;
                float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vp[0])));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int b0 = 1 + i * BITS;
                    float cv = (BITS == 3)
                        ? cqsatq3_dec(vp[b0], vp[b0 + 1], vp[b0 + 2], lmask)
                        : CQSATQ4_C[((vp[b0] & lmask) ? 1 : 0) | ((vp[b0 + 1] & lmask) ? 2 : 0) | ((vp[b0 + 2] & lmask) ? 4 : 0) | ((vp[b0 + 3] & lmask) ? 8 : 0)];
                    sm_km[tk][lane * 8 + i] = __float2half(sv * cv);
                }
            }
        }
        __syncthreads();
        if (vq && my_need) {
            float alpha = (mq > -1e29f) ? ((m_new > mq) ? exp2f(mq - m_new) : 1.0f) : 0.0f;
            if (alpha != 1.0f) {
#pragma unroll
                for (int i = 0; i < 8; ++i) oa[i] *= alpha;
            }
            float ls = 0.0f;
            for (int tk = 0; tk < n_kv; ++tk) {
                if ((my_need >> tk) & 1u) {
                    float w = exp2f(sc[tk] - m_new);
                    ls += w;
#pragma unroll
                    for (int i = 0; i < 8; ++i) oa[i] = fmaf(w, __half2float(sm_km[tk][lane * 8 + i]), oa[i]);
                }
            }
            lq = lq * alpha + ls;
            mq = m_new;
        }
        __syncthreads();
    };

    int ucnt = grp_union_cnt[grp];
    if (ucnt < 0) {
        int chunk = SPLIT_K ? ((max_end_tok + n_splits - 1) / n_splits) : max_end_tok;
        int s_beg = SPLIT_K ? (sp * chunk) : 0;
        int s_end = SPLIT_K ? min(max_end_tok, s_beg + chunk) : max_end_tok;
        for (int kb = s_beg; kb < s_end; kb += 16) {
            int n_kv = min(16, s_end - kb);
            if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (kb + tid) : -1;
            __syncthreads();
            proc_tq(n_kv, false);
        }
    } else {
        const uint32_t* usrc = grp_union + (size_t)grp * 4096u;
        int blk_chunk = SPLIT_K ? ((ucnt + n_splits - 1) / n_splits) : ucnt;
        int b_beg = SPLIT_K ? (sp * blk_chunk) : 0;
        int b_end = SPLIT_K ? min(ucnt, b_beg + blk_chunk) : ucnt;
        int step_blks = 16 / kpool;
        for (int bi = b_beg; bi < b_end; bi += step_blks) {
            int nb = min(step_blks, b_end - bi);
            int n_kv = nb * kpool;
            if (tid < 16) {
                int bl = tid / kpool, sub = tid % kpool;
                if (bl < nb) {
                    uint32_t e = usrc[bi + bl];
                    sm_tpos[tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sub);
                    sm_tmask[tid] = (uint8_t)(e & 0xFFu);
                } else { sm_tpos[tid] = -1; sm_tmask[tid] = 0u; }
            }
            __syncthreads();
            proc_tq(n_kv, true);
        }
        if (sp == 0) {
            int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
            for (int kb = tail_beg; kb < max_end_tok; kb += 16) {
                int n_kv = min(16, max_end_tok - kb);
                if (tid < 16) {
                    int ks = (tid < n_kv) ? (kb + tid) : -1;
                    sm_tpos[tid] = ks;
                    if (is_tree) sm_tmask[tid] = 0xFFu;
                    else {
                        uint8_t m = 0u;
                        if (ks >= 0) {
                            for (int g = 0; g < ng; ++g) {
                                int nv_g = (pos0 + t_blk + g + 1) / kpool;
                                if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) m |= (uint8_t)(1u << g);
                            }
                        }
                        sm_tmask[tid] = m;
                    }
                }
                __syncthreads();
                proc_tq(n_kv, true);
            }
        }
    }

    if (vq) {
        if (SPLIT_K) {
            size_t sidx = ((size_t)q_idx * n_head + h) * (size_t)n_splits + (size_t)sp;
            if (lane == 0) { sk_m[sidx] = mq; sk_l[sidx] = lq; }
            if (lq > 0.0f) {
                float* op = sk_o + sidx * 256u + lane * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) op[i] = oa[i];
            }
        } else {
            float inv_l = (lq > 0.0f) ? (1.0f / lq) : 0.0f;
            float fin[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) fin[i] = oa[i] * inv_l;
            cqsa_fwht_warp8(fin, lane, inv_sqrt_d);
            float* oh = out + (size_t)q_idx * stride_q + (size_t)h * 256u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane * 8 + i;
                oh[d] = fin[i] * cqsa_sign(d, 0x51a7c3d9u);
            }
        }
    }
}


__global__ void rad_cuda_qsa_reduce_tq_k(
    const float* __restrict__ sk_m, const float* __restrict__ sk_l, const float* __restrict__ sk_o,
    float* __restrict__ out, int n_head, int n_splits
) {
    int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (h >= n_head) return;
    size_t base = ((size_t)t * n_head + h) * (size_t)n_splits;
    float mv = (lane < n_splits) ? sk_m[base + lane] : -1e30f;
    float ls = (lane < n_splits) ? sk_l[base + lane] : 0.0f;
    float mg = cqsa_warp_max32(mv);
    float w = (ls > 0.0f) ? exp2f(mv - mg) : 0.0f;
    float lsum = cqsa_warp_sum32(ls * w);
    float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    __shared__ float sm_w[32];
    sm_w[lane] = w;
    __syncwarp();
    float fin[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int sp = 0; sp < n_splits; ++sp) {
        float ws = sm_w[sp];
        if (ws > 0.0f) {
            const float* op = sk_o + (base + sp) * 256u + lane * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) fin[i] = fmaf(ws, op[i], fin[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) fin[i] *= inv;
    cqsa_fwht_warp8(fin, lane, 0.0625f);
    float* oh = out + ((size_t)t * n_head + h) * 256u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane * 8 + i;
        oh[d] = fin[i] * cqsa_sign(d, 0x51a7c3d9u);
    }
}


extern "C" int rad_llm_gqa_qsa_tq(
    void* s_v, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel, float* out,
    const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv, int dh,
    int kpool, int top_k_blocks, float softcap, int bits, int is_tree
) {
    if (dh != 256 || n_head_kv <= 0 || (n_head % n_head_kv) != 0 || (bits != 3 && bits != 4)) return 1;
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || gqa > 8 || kpool < 1 || (16 % kpool) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    if (b == 1) {
        int n_splits = 32;
        size_t need_ml = (size_t)n_head * (size_t)n_splits;
        float *sk_m = nullptr, *sk_l = nullptr, *sk_o = nullptr;
        if (rad_cuda_qsa_get_splitk(s, need_ml, need_ml * 256u, &sk_m, &sk_l, &sk_o) != 0) return 1;
        if (bits == 3) {
            rad_cuda_qsa_gqa_tq_b1_dh256_k<3><<<dim3(n_head_kv, n_splits), dim3(256), 0, s>>>(
                q, k_tq, v_tq, top_blocks, n_sel, sk_m, sk_l, sk_o,
                d_pos0, pos0_imm, n_head, n_head_kv, kpool, top_k_blocks, softcap, n_splits);
        } else {
            rad_cuda_qsa_gqa_tq_b1_dh256_k<4><<<dim3(n_head_kv, n_splits), dim3(256), 0, s>>>(
                q, k_tq, v_tq, top_blocks, n_sel, sk_m, sk_l, sk_o,
                d_pos0, pos0_imm, n_head, n_head_kv, kpool, top_k_blocks, softcap, n_splits);
        }
        rad_cuda_qsa_reduce_tq_k<<<dim3(n_head, 1), dim3(32), 0, s>>>(sk_m, sk_l, sk_o, out, n_head, n_splits);
        return 0;
    }
    if (!d_pos0 && b > 16 && ((is_tree ? pos0_imm : (pos0_imm + b)) / kpool) <= top_k_blocks) return 1;
    int n_grps = (b + 7) / 8;
    const uint32_t* gu = nullptr;
    const int* guc = nullptr;
    if (top_k_blocks <= 512 && rad_cuda_qsa_build_union8(s, top_blocks, n_sel, b, top_k_blocks, &gu, &guc) == 0) {
        if (b <= 16) {
            int n_splits = (b <= 4) ? 16 : 8;
            size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
            float *sk_m = nullptr, *sk_l = nullptr, *sk_o = nullptr;
            if (rad_cuda_qsa_get_splitk(s, need_ml, need_ml * 256u, &sk_m, &sk_l, &sk_o) != 0) return 1;
            if (bits == 3) {
                rad_cuda_qsa_gqa_tq_union8_dh256_k<3, true><<<dim3(n_head, n_grps, n_splits), dim3(256), 0, s>>>(
                    q, k_tq, v_tq, d_tree_anc, gu, guc, sk_m, sk_l, sk_o, out,
                    d_pos0, pos0_imm, b, n_head, n_head_kv, kpool, softcap, is_tree, n_splits);
            } else {
                rad_cuda_qsa_gqa_tq_union8_dh256_k<4, true><<<dim3(n_head, n_grps, n_splits), dim3(256), 0, s>>>(
                    q, k_tq, v_tq, d_tree_anc, gu, guc, sk_m, sk_l, sk_o, out,
                    d_pos0, pos0_imm, b, n_head, n_head_kv, kpool, softcap, is_tree, n_splits);
            }
            rad_cuda_qsa_reduce_tq_k<<<dim3(n_head, b), dim3(32), 0, s>>>(sk_m, sk_l, sk_o, out, n_head, n_splits);
            return 0;
        }
        if (bits == 3) {
            rad_cuda_qsa_gqa_tq_union8_dh256_k<3, false><<<dim3(n_head, n_grps, 1), dim3(256), 0, s>>>(
                q, k_tq, v_tq, d_tree_anc, gu, guc, nullptr, nullptr, nullptr, out,
                d_pos0, pos0_imm, b, n_head, n_head_kv, kpool, softcap, is_tree, 1);
        } else {
            rad_cuda_qsa_gqa_tq_union8_dh256_k<4, false><<<dim3(n_head, n_grps, 1), dim3(256), 0, s>>>(
                q, k_tq, v_tq, d_tree_anc, gu, guc, nullptr, nullptr, nullptr, out,
                d_pos0, pos0_imm, b, n_head, n_head_kv, kpool, softcap, is_tree, 1);
        }
        return 0;
    }
    return 1;
}
