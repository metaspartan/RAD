#include "rad_wmma_common.cuh"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr float QSATQ_LOG2E = 1.4426950408889634f;

extern "C" int rad_qsa_build_union8(
    hipStream_t s, const int* top_blocks, const int* n_sel,
    int b, int top_k_blocks, const uint32_t** out_u, const int** out_ucnt
);
extern "C" int rad_qsa_build_union2(
    hipStream_t s, const int* top_blocks, const int* n_sel,
    int b, int top_k_blocks, const uint32_t** out_u, const int** out_ucnt
);
extern "C" int rad_rocm_tq_dequant_kv_fp8_buf(
    hipStream_t s, const uint32_t* k_tq, const uint32_t* v_tq,
    int k_start, int end_all, int n_head_kv, int dh, int bits,
    const uint8_t** out_k, const uint8_t** out_v
);
extern "C" int rad_llm_gqa_qsa_fp8(
    hipStream_t s, const float* q, const uint8_t* kc, const uint8_t* vc,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel, float* out,
    const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv, int dh,
    int max_ctx, int kpool, int top_k_blocks, float softcap, int is_tree
);
extern "C" int rad_rocm_tq_dequant_kv_f16_buf(
    hipStream_t s, const uint32_t* k_tq, const uint32_t* v_tq,
    int k_start, int end_all, int n_head_kv, int dh, int bits,
    const uint16_t** out_k, const uint16_t** out_v
);
extern "C" int rad_llm_gqa_qsa_f16(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel, float* out,
    const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv, int dh,
    int max_ctx, int kpool, int top_k_blocks, float softcap, int is_tree
);

static float* g_qsatq_sk_m = nullptr;
static float* g_qsatq_sk_l = nullptr;
static float* g_qsatq_sk_o = nullptr;
static size_t g_qsatq_sk_cap_ml = 0;
static size_t g_qsatq_sk_cap_o = 0;

static bool qsatq_ensure_splitk(hipStream_t s, size_t need_ml, size_t need_o) {
    if (g_qsatq_sk_m && g_qsatq_sk_l && g_qsatq_sk_o && g_qsatq_sk_cap_ml >= need_ml && g_qsatq_sk_cap_o >= need_o) return true;
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) return false;
    if (need_ml > g_qsatq_sk_cap_ml) {
        if (g_qsatq_sk_m) (void)hipFree(g_qsatq_sk_m);
        if (g_qsatq_sk_l) (void)hipFree(g_qsatq_sk_l);
        size_t alloc_ml = need_ml < 16384u ? 16384u : need_ml;
        if (hipMalloc(&g_qsatq_sk_m, alloc_ml * sizeof(float)) != hipSuccess) { g_qsatq_sk_m = nullptr; g_qsatq_sk_cap_ml = 0; return false; }
        if (hipMalloc(&g_qsatq_sk_l, alloc_ml * sizeof(float)) != hipSuccess) { g_qsatq_sk_l = nullptr; g_qsatq_sk_cap_ml = 0; return false; }
        g_qsatq_sk_cap_ml = alloc_ml;
    }
    if (need_o > g_qsatq_sk_cap_o) {
        if (g_qsatq_sk_o) (void)hipFree(g_qsatq_sk_o);
        size_t alloc_o = need_o < (16384u * 256u) ? (16384u * 256u) : need_o;
        if (hipMalloc(&g_qsatq_sk_o, alloc_o * sizeof(float)) != hipSuccess) { g_qsatq_sk_o = nullptr; g_qsatq_sk_cap_o = 0; return false; }
        g_qsatq_sk_cap_o = alloc_o;
    }
    return true;
}

static __device__ __forceinline__ float qsatq_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

static __device__ __forceinline__ float qsatq_sign(int d, uint32_t seed) {
    uint32_t h = (uint32_t)d * 0x9e3779b1u ^ seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? 1.0f : -1.0f;
}

static __device__ __forceinline__ void qsatq_fwht_warp8(float v[8], int lane, float inv_sqrt_d) {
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
            float o = __shfl_xor(v[i], off, 32);
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sqrt_d;
}

static __device__ __forceinline__ float qsatq3_dec(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t lmask) {
    bool s = (w2 & lmask) != 0u;
    bool b0 = ((w0 & lmask) != 0u) ^ (!s);
    bool b1 = ((w1 & lmask) != 0u) ^ (!s);
    float mag = b1 ? (b0 ? 2.15194f : 1.34391f) : (b0 ? 0.75601f : 0.24509f);
    return s ? mag : -mag;
}

static __device__ __constant__ float QSATQ4_C[16] = {
    -2.73259f, -2.06902f, -1.61805f, -1.25615f,
    -0.94234f, -0.65676f, -0.38805f, -0.12840f,
     0.12840f,  0.38805f,  0.65676f,  0.94234f,
     1.25615f,  1.61805f,  2.06902f,  2.73259f
};

template <int BITS>
__device__ __forceinline__ void qsatq_load_k_wave(
    const uint32_t* __restrict__ kp, int lane, uint32_t lmask,
    _Float16* __restrict__ dst_km, _Float16* __restrict__ dst_kr
) {
    uint32_t w_lo = kp[lane];
    uint32_t w_hi = (BITS == 3) ? kp[32] : ((lane < 9) ? kp[32 + lane] : 0u);
    uint32_t kh_u = __shfl(w_lo, 0, 32);
    __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
    float sk = __half2float(__low2half(kh2));
    float sr = __half2float(__high2half(kh2));
    _Float16 h_sr = (_Float16)sr;
    _Float16 h_nsr = (_Float16)(-sr);
    _Float16 km_v[8], kr_v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int b0 = 1 + i * BITS;
        float cv;
        if constexpr (BITS == 3) {
            uint32_t p0 = __shfl(w_lo, b0, 32);
            uint32_t p1 = __shfl(w_lo, b0 + 1, 32);
            uint32_t p2 = __shfl(w_lo, b0 + 2, 32);
            cv = qsatq3_dec(p0, p1, p2, lmask);
            uint32_t qs = (i < 7) ? __shfl(w_lo, 25 + i, 32) : w_hi;
            kr_v[i] = (qs & lmask) ? h_sr : h_nsr;
        } else {
            uint32_t p0 = __shfl(w_lo, b0, 32);
            uint32_t p1 = __shfl(w_lo, b0 + 1, 32);
            uint32_t p2 = __shfl(w_lo, b0 + 2, 32);
            uint32_t p3 = (b0 + 3 < 32) ? __shfl(w_lo, b0 + 3, 32) : __shfl(w_hi, 0, 32);
            int qid = ((p0 & lmask) ? 1 : 0) | ((p1 & lmask) ? 2 : 0)
                    | ((p2 & lmask) ? 4 : 0) | ((p3 & lmask) ? 8 : 0);
            cv = QSATQ4_C[qid];
            uint32_t qs = __shfl(w_hi, 1 + i, 32);
            kr_v[i] = (qs & lmask) ? h_sr : h_nsr;
        }
        km_v[i] = (_Float16)(sk * cv);
    }
    *reinterpret_cast<uint4*>(dst_km + lane * 8) = *reinterpret_cast<const uint4*>(km_v);
    *reinterpret_cast<uint4*>(dst_kr + lane * 8) = *reinterpret_cast<const uint4*>(kr_v);
}

template <int BITS>
__device__ __forceinline__ void qsatq_load_v_wave(
    const uint32_t* __restrict__ vp, int lane, uint32_t lmask,
    _Float16 (&vt)[288][16], int tk
) {
    uint32_t w_lo = (BITS == 3) ? ((lane < 25) ? vp[lane] : 0u) : vp[lane];
    uint32_t w_hi = (BITS == 4) ? vp[32] : 0u;
    uint32_t vh_u = __shfl(w_lo, 0, 32);
    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
    int rbase = lane * 9;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int b0 = 1 + i * BITS;
        float cv;
        if constexpr (BITS == 3) {
            uint32_t p0 = __shfl(w_lo, b0, 32);
            uint32_t p1 = __shfl(w_lo, b0 + 1, 32);
            uint32_t p2 = __shfl(w_lo, b0 + 2, 32);
            cv = qsatq3_dec(p0, p1, p2, lmask);
        } else {
            uint32_t p0 = __shfl(w_lo, b0, 32);
            uint32_t p1 = __shfl(w_lo, b0 + 1, 32);
            uint32_t p2 = __shfl(w_lo, b0 + 2, 32);
            uint32_t p3 = (b0 + 3 < 32) ? __shfl(w_lo, b0 + 3, 32) : w_hi;
            int vid = ((p0 & lmask) ? 1 : 0) | ((p1 & lmask) ? 2 : 0)
                    | ((p2 & lmask) ? 4 : 0) | ((p3 & lmask) ? 8 : 0);
            cv = QSATQ4_C[vid];
        }
        vt[rbase + i][tk] = (_Float16)(sv * cv);
    }
}

template <int BITS, bool SPLIT_K>
__launch_bounds__(256, 2)
__global__ void rad_qsa_gqa_tq_union8_dh256_k(
    const float* __restrict__ q,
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
    int kh = blockIdx.x;
    int grp = blockIdx.y;
    int sp = SPLIT_K ? blockIdx.z : 0;
    int t_blk = grp * 8;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int qw = wid & 3;
    int dw = wid >> 2;
    int d_off = dw * 128;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    uint32_t lmask = 1u << lane;

    int qi_local = qw * 16 + col;
    int t_local = qi_local / gqa;
    int h_local = qi_local % gqa;
    int q_idx = t_blk + t_local;
    int h = kh * gqa + h_local;
    bool vq = (q_idx < b_cnt);
    bool warp_active = ((t_blk + (qw * 16) / gqa) < b_cnt);

    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int q_pos = pos0 + q_idx;
    int ng = min(8, b_cnt - t_blk);
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    uint64_t anc = (vq && is_tree && d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;

    const float inv_sqrt_d = 0.0625f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : QSATQ_LOG2E);
    int stride_q = n_head * 256;

    __shared__ union {
        struct {
            _Float16 km[16][264];
            _Float16 kr[16][264];
        } k2;
        _Float16 vt[288][16];
        float o[16][256];
    } sm_u;
    __shared__ float sm_s[4][2][16][18];
    __shared__ int sm_tpos[16];
    __shared__ uint8_t sm_tmask[16];
    __shared__ uint32_t sm_vneed;
    __shared__ __align__(16) _Float16 sm_q2[4][16][256];

    wmma_h8_v q1_reg[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) {
#pragma unroll
        for (int j = 0; j < 8; ++j) { q1_reg[db][j] = (_Float16)0.0f; }
    }

    for (int qb = 0; qb < 4; ++qb) {
        for (int sub = 0; sub < 2; ++sub) {
            int c = wid + sub * 8;
            int ql = qb * 16 + c;
            int tl = ql / gqa;
            int hl = ql % gqa;
            if (t_blk + tl < b_cnt) {
                const float* qh = q + (size_t)(t_blk + tl) * stride_q + (size_t)(kh * gqa + hl) * 256u;
                float q1[8], q2[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int d = lane * 8 + i;
                    q1[i] = qh[d] * q_scale * qsatq_sign(d, 0x51a7c3d9u);
                }
                qsatq_fwht_warp8(q1, lane, inv_sqrt_d);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int d = lane * 8 + i;
                    q2[i] = q1[i] * qsatq_sign(d, 0xa3f19b27u);
                    sm_u.k2.km[c][d] = (_Float16)q1[i];
                }
                qsatq_fwht_warp8(q2, lane, inv_sqrt_d);
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_q2[qb][c][lane * 8 + i] = (_Float16)q2[i];
            } else {
                *reinterpret_cast<uint4*>(&sm_u.k2.km[c][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_q2[qb][c][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (qw == qb && vq) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = d_off + db * 16 + half * 8;
                uint4 u1 = *reinterpret_cast<const uint4*>(&sm_u.k2.km[col][dbase]);
                q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&u1);
            }
        }
        __syncthreads();
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int kw = 1 + 8 * (BITS + 1);
    int vw = 1 + 8 * BITS;

    auto process_tq_tile = [&](int n_kv, bool check_mask) {
        for (int sub = 0; sub < 2; ++sub) {
            int tk = wid + sub * 8;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0) {
                const uint32_t* kp = k_tq + ((size_t)ks * n_head_kv + kh) * kw;
                qsatq_load_k_wave<BITS>(kp, lane, lmask, sm_u.k2.km[tk], sm_u.k2.kr[tk]);
            } else {
                *reinterpret_cast<uint4*>(&sm_u.k2.km[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_u.k2.kr[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = d_off + db * 16 + half * 8;
                uint4 u1 = *reinterpret_cast<const uint4*>(&sm_u.k2.km[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&u1), q1_reg[db], s_v);
                uint4 u2 = *reinterpret_cast<const uint4*>(&sm_u.k2.kr[col][dbase]);
                uint4 vq2 = *reinterpret_cast<const uint4*>(&sm_q2[qw][col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&u2), *reinterpret_cast<const wmma_h8_v*>(&vq2), s_v);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_s[qw][dw][col][half * 8 + i] = s_v[i];
        }
        if (tid == 0) sm_vneed = 0u;
        __syncthreads();

        float local_max = -1e30f;
        float sc_arr[8];
        if (warp_active) {
            uint8_t my_bit = (uint8_t)(1u << (uint32_t)t_local);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                bool ok = vq && (ks >= 0);
                if (ok && check_mask && ((sm_tmask[tk] & my_bit) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) {
                        if (ks >= pos0 && (((anc >> (uint32_t)(ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                    } else {
                        if (ks > q_pos) ok = false;
                    }
                }
                if (ok) {
                    float sc = s_v[i] + sm_s[qw][dw ^ 1][col][tk];
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * QSATQ_LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sc_arr[i] = -1e30f;
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_new - 20.0f));
        if (lane_need) {
            float thr = m_new - 20.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
        if (dw == 0 && lane == 0 && tmask) atomicOr(&sm_vneed, tmask);
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed == 0u) return;

#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            int tk = wid + sub * 8;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0 && ((vneed >> tk) & 1u)) {
                const uint32_t* vp = v_tq + ((size_t)ks * n_head_kv + kh) * vw;
                qsatq_load_v_wave<BITS>(vp, lane, lmask, sm_u.vt, tk);
            } else {
                int rbase = lane * 9;
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_u.vt[rbase + i][tk] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        if (tmask != 0u) {
            bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
            float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                float p = (lane_need && ((vneed >> tk) & 1u) && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            if (lane_need) {
                l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
                m_q = m_new;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
                }
            }
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d_row = d_off + db * 16 + col;
                int r_idx = d_row + (d_row >> 3);
                uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_u.vt[r_idx][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
            }
        }
        __syncthreads();
    };

    int ucnt = grp_union_cnt[grp];
    if (ucnt < 0) {
        int chunk = SPLIT_K ? ((max_end_tok + n_splits - 1) / n_splits) : max_end_tok;
        int s_beg = SPLIT_K ? (sp * chunk) : 0;
        int s_end = SPLIT_K ? min(max_end_tok, s_beg + chunk) : max_end_tok;
        for (int k_base = s_beg; k_base < s_end; k_base += 16) {
            int n_kv = min(16, s_end - k_base);
            if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (k_base + tid) : -1;
            __syncthreads();
            process_tq_tile(n_kv, false);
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
                int bl = tid / kpool;
                int sub = tid % kpool;
                if (bl < nb) {
                    uint32_t e = usrc[bi + bl];
                    sm_tpos[tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sub);
                    sm_tmask[tid] = (uint8_t)(e & 0xFFu);
                } else {
                    sm_tpos[tid] = -1;
                    sm_tmask[tid] = 0u;
                }
            }
            __syncthreads();
            process_tq_tile(n_kv, true);
        }
        if (sp == 0) {
            int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
            for (int k_base = tail_beg; k_base < max_end_tok; k_base += 16) {
                int n_kv = min(16, max_end_tok - k_base);
                if (tid < 16) {
                    int ks = (tid < n_kv) ? (k_base + tid) : -1;
                    sm_tpos[tid] = ks;
                    if (is_tree) {
                        sm_tmask[tid] = 0xFFu;
                    } else {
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
                process_tq_tile(n_kv, true);
            }
        }
    }

    if (SPLIT_K) {
        if (vq) {
            size_t sidx = ((size_t)q_idx * n_head + h) * (size_t)n_splits + (size_t)sp;
            if (dw == 0 && half == 0) { sk_m[sidx] = m_q; sk_l[sidx] = l_q; }
            if (l_q > 0.0f) {
                float* op = sk_o + sidx * 256u + (size_t)d_off;
#pragma unroll
                for (int db = 0; db < 8; ++db) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) op[db * 16 + half * 8 + i] = o_acc[db][i];
                }
            }
        }
    } else {
        for (int qb = 0; qb < 4; ++qb) {
            __syncthreads();
            if (qw == qb && vq) {
                float inv_l = (l_q > 0.0f) ? (1.0f / l_q) : 0.0f;
#pragma unroll
                for (int db = 0; db < 8; ++db) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) sm_u.o[col][d_off + db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
                }
            }
            __syncthreads();
            for (int sub = 0; sub < 2; ++sub) {
                int c = wid + sub * 8;
                int ql = qb * 16 + c;
                int tl = ql / gqa;
                int hl = ql % gqa;
                if (t_blk + tl < b_cnt) {
                    float fin[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) fin[i] = sm_u.o[c][lane * 8 + i];
                    qsatq_fwht_warp8(fin, lane, inv_sqrt_d);
                    float* oh = out + (size_t)(t_blk + tl) * stride_q + (size_t)(kh * gqa + hl) * 256u;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int d = lane * 8 + i;
                        oh[d] = fin[i] * qsatq_sign(d, 0x51a7c3d9u);
                    }
                }
            }
        }
    }
}

template <int BITS>
__launch_bounds__(128, 3)
__global__ void rad_qsa_gqa_tq_b1_dh256_k(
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
    int col = lane & 15;
    int half = lane >> 4;
    if (kh >= n_head_kv) return;
    bool vq = (col < gqa);
    int h = vq ? (kh * gqa + col) : 0;

    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int end_tok = pos0 + 1;
    int nv_t = end_tok / kpool;
    int nsel = n_sel[0];
    bool use_sparse = (nsel > 0);

    const float inv_sqrt_d = 0.0625f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : QSATQ_LOG2E);
    uint32_t lmask = 1u << lane;

    __shared__ union {
        struct {
            _Float16 km[16][264];
            _Float16 kr[16][264];
        } k2;
        _Float16 vt[256][24];
    } sm_kv;
    __shared__ float sm_s[4][16][18];
    __shared__ int sm_tpos[16];
    __shared__ uint32_t sm_vneed;

    for (int g = wid; g < gqa; g += 4) {
        const float* qh = Q + (size_t)(kh * gqa + g) * 256u;
        float q1[8], q2[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { int d = lane * 8 + i; q1[i] = qh[d] * q_scale * qsatq_sign(d, 0x51a7c3d9u); }
        qsatq_fwht_warp8(q1, lane, inv_sqrt_d);
#pragma unroll
        for (int i = 0; i < 8; ++i) { int d = lane * 8 + i; q2[i] = q1[i] * qsatq_sign(d, 0xa3f19b27u); sm_kv.k2.km[g][d] = (_Float16)q1[i]; }
        qsatq_fwht_warp8(q2, lane, inv_sqrt_d);
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_kv.k2.kr[g][lane * 8 + i] = (_Float16)q2[i];
    }
    __syncthreads();

    int d_off = wid * 64;
    wmma_h8_v q1_reg[4], q2_reg[4];
    if (vq) {
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int dbase = d_off + db * 16 + half * 8;
            uint4 u1 = *reinterpret_cast<const uint4*>(&sm_kv.k2.km[col][dbase]);
            uint4 u2 = *reinterpret_cast<const uint4*>(&sm_kv.k2.kr[col][dbase]);
            q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&u1);
            q2_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&u2);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 4; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { q1_reg[db][j] = (_Float16)0.0f; q2_reg[db][j] = (_Float16)0.0f; }
        }
    }
    __syncthreads();

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int kw = 1 + 8 * (BITS + 1);
    int vw = 1 + 8 * BITS;

    auto process_tile = [&](int n_kv) {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0) {
                const uint32_t* kp = k_tq + ((size_t)ks * n_head_kv + kh) * kw;
                uint32_t kh_u = kp[0];
                __half2 kh2 = *reinterpret_cast<const __half2*>(&kh_u);
                float sk = __half2float(__low2half(kh2));
                float sr = __half2float(__high2half(kh2));
                _Float16 h_sr = (_Float16)sr;
                _Float16 h_nsr = (_Float16)(-sr);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int b0 = 1 + i * BITS;
                    float cv = (BITS == 3) ? qsatq3_dec(kp[b0], kp[b0 + 1], kp[b0 + 2], lmask)
                        : QSATQ4_C[((kp[b0] & lmask) ? 1 : 0) | ((kp[b0 + 1] & lmask) ? 2 : 0) | ((kp[b0 + 2] & lmask) ? 4 : 0) | ((kp[b0 + 3] & lmask) ? 8 : 0)];
                    sm_kv.k2.km[tk][lane * 8 + i] = (_Float16)(sk * cv);
                    uint32_t qs = kp[1 + 8 * BITS + i];
                    sm_kv.k2.kr[tk][lane * 8 + i] = (qs & lmask) ? h_sr : h_nsr;
                }
            } else {
                *reinterpret_cast<uint4*>(&sm_kv.k2.km[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_kv.k2.kr[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int dbase = d_off + db * 16 + half * 8;
            uint4 u1 = *reinterpret_cast<const uint4*>(&sm_kv.k2.km[col][dbase]);
            uint4 u2 = *reinterpret_cast<const uint4*>(&sm_kv.k2.kr[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&u1), q1_reg[db], s_v);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&u2), q2_reg[db], s_v);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_s[wid][col][half * 8 + i] = s_v[i];
        __syncthreads();

        float sc_arr[8];
        float local_max = -1e30f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            bool ok = vq && (tk < n_kv) && (sm_tpos[tk] >= 0);
            float sc = ok ? ((sm_s[0][col][tk] + sm_s[1][col][tk]) + (sm_s[2][col][tk] + sm_s[3][col][tk])) : -1e30f;
            if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * QSATQ_LOG2E;
            sc_arr[i] = sc;
            local_max = fmaxf(local_max, sc);
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        if (vq && tile_max > -1e29f && tile_max >= m_new - 20.0f) {
            float thr = m_new - 20.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) { if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i)); }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
        if (wid == 0 && lane == 0) sm_vneed = tmask;
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed != 0u) {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0 && ((vneed >> tk) & 1u)) {
                    const uint32_t* vp = v_tq + ((size_t)ks * n_head_kv + kh) * vw;
                    uint32_t vh_u = vp[0];
                    float sv = __half2float(__low2half(*reinterpret_cast<const __half2*>(&vh_u)));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int b0 = 1 + i * BITS;
                        float cv = (BITS == 3) ? qsatq3_dec(vp[b0], vp[b0 + 1], vp[b0 + 2], lmask)
                            : QSATQ4_C[((vp[b0] & lmask) ? 1 : 0) | ((vp[b0 + 1] & lmask) ? 2 : 0) | ((vp[b0 + 2] & lmask) ? 4 : 0) | ((vp[b0 + 3] & lmask) ? 8 : 0)];
                        sm_kv.vt[lane * 8 + i][tk] = (_Float16)(sv * cv);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) sm_kv.vt[lane * 8 + i][tk] = (_Float16)0.0f;
                }
            }
            __syncthreads();

            bool need_rescale = (m_q > -1e29f && m_new > m_q);
            float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                float p = (((vneed >> tk) & 1u) && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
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
                uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_kv.vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
            }
            __syncthreads();
        }
    };

    if (!use_sparse) {
        int chunk = (end_tok + n_splits - 1) / n_splits;
        int s_beg = sp * chunk;
        int s_end = min(end_tok, s_beg + chunk);
        for (int k_base = s_beg; k_base < s_end; k_base += 16) {
            int n_kv = min(16, s_end - k_base);
            if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (k_base + tid) : -1;
            __syncthreads();
            process_tile(n_kv);
        }
    } else {
        int blk_chunk = (nsel + n_splits - 1) / n_splits;
        int b_beg = sp * blk_chunk;
        int b_end = min(nsel, b_beg + blk_chunk);
        int step_blks = 16 / kpool;
        for (int bi = b_beg; bi < b_end; bi += step_blks) {
            int nb = min(step_blks, b_end - bi);
            int n_kv = nb * kpool;
            if (tid < 16) {
                int bl = tid / kpool;
                int sub = tid % kpool;
                sm_tpos[tid] = (bl < nb) ? (top_blocks[bi + bl] * kpool + sub) : -1;
            }
            __syncthreads();
            process_tile(n_kv);
        }
        if (sp == 0) {
            int tail_beg = nv_t * kpool;
            if (tail_beg < end_tok) {
                int n_kv = min(16, end_tok - tail_beg);
                if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (tail_beg + tid) : -1;
                __syncthreads();
                process_tile(n_kv);
            }
        }
    }

    if (vq) {
        size_t sidx = (size_t)h * (size_t)n_splits + (size_t)sp;
        if (wid == 0 && half == 0) { sk_m[sidx] = m_q; sk_l[sidx] = l_q; }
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

__global__ void rad_qsatq_reduce_dh256_k(
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    const float* __restrict__ sk_o,
    float* __restrict__ out,
    int n_head, int n_splits
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (h >= n_head) return;

    __shared__ float sm_w[64];
    __shared__ float sm_inv;
    size_t base = ((size_t)t * n_head + h) * (size_t)n_splits;
    float mg = -1e30f;
    for (int sp = lane; sp < n_splits; sp += 32) mg = fmaxf(mg, sk_m[base + sp]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mg = fmaxf(mg, __shfl_xor(mg, off, 32));
    float lsum = 0.0f;
    for (int sp = lane; sp < n_splits; sp += 32) {
        float ls = sk_l[base + sp];
        float w = (ls > 0.0f) ? exp2f(sk_m[base + sp] - mg) : 0.0f;
        sm_w[sp] = w;
        lsum += ls * w;
    }
    lsum = qsatq_warp_sum32(lsum);
    if (lane == 0) sm_inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    __syncwarp();

    float fin[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) fin[i] = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float ws = sm_w[sp];
        if (ws > 0.0f) {
            const float* op = sk_o + (base + sp) * 256u + lane * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) fin[i] = fmaf(ws, op[i], fin[i]);
        }
    }
    float inv = sm_inv;
#pragma unroll
    for (int i = 0; i < 8; ++i) fin[i] *= inv;
    qsatq_fwht_warp8(fin, lane, 0.0625f);
    float* oh = out + ((size_t)t * n_head + h) * 256u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane * 8 + i;
        oh[d] = fin[i] * qsatq_sign(d, 0x51a7c3d9u);
    }
}

template <int BITS>
__launch_bounds__(128, 4)
__global__ void rad_qsa_gqa_tq_qg2_dh256_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int kpool, float softcap, int is_tree
) {
    int gqa = n_head / n_head_kv;
    int kh = blockIdx.x;
    int grp = blockIdx.y;
    int t_blk = grp * 2;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int d_off = wid * 64;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    uint32_t lmask = 1u << lane;

    int t_local = col / gqa;
    int h_local = col % gqa;
    int q_idx = t_blk + t_local;
    int h = kh * gqa + h_local;
    bool vq = (q_idx < b_cnt);

    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int q_pos = pos0 + q_idx;
    int ng = min(2, b_cnt - t_blk);
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    uint64_t anc = (vq && is_tree && d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;

    const float inv_sqrt_d = 0.0625f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : QSATQ_LOG2E);
    int stride_q = n_head * 256;

    __shared__ union {
        struct {
            _Float16 km[16][264];
            _Float16 kr[16][264];
        } k2;
        _Float16 vt[288][16];
        float o[16][256];
    } sm_u;
    __shared__ float sm_s[4][16][18];
    __shared__ int sm_tpos[16];
    __shared__ uint8_t sm_tmask[16];
    __shared__ uint32_t sm_vneed;

    for (int sub = 0; sub < 4; ++sub) {
        int c = wid + sub * 4;
        int tl = c / gqa;
        int hl = c % gqa;
        if (t_blk + tl < b_cnt) {
            const float* qh = q + (size_t)(t_blk + tl) * stride_q + (size_t)(kh * gqa + hl) * 256u;
            float q1[8], q2[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane * 8 + i;
                q1[i] = qh[d] * q_scale * qsatq_sign(d, 0x51a7c3d9u);
            }
            qsatq_fwht_warp8(q1, lane, inv_sqrt_d);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane * 8 + i;
                q2[i] = q1[i] * qsatq_sign(d, 0xa3f19b27u);
                sm_u.k2.km[c][d] = (_Float16)q1[i];
            }
            qsatq_fwht_warp8(q2, lane, inv_sqrt_d);
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_u.k2.kr[c][lane * 8 + i] = (_Float16)q2[i];
        } else {
            *reinterpret_cast<uint4*>(&sm_u.k2.km[c][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_u.k2.kr[c][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    wmma_h8_v q1_reg[4], q2_reg[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) {
        int dbase = d_off + db * 16 + half * 8;
        uint4 u1 = *reinterpret_cast<const uint4*>(&sm_u.k2.km[col][dbase]);
        uint4 u2 = *reinterpret_cast<const uint4*>(&sm_u.k2.kr[col][dbase]);
        q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&u1);
        q2_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&u2);
    }
    __syncthreads();

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int kw = 1 + 8 * (BITS + 1);
    int vw = 1 + 8 * BITS;

    auto process_tq_tile = [&](int n_kv, bool check_mask) {
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0) {
                const uint32_t* kp = k_tq + ((size_t)ks * n_head_kv + kh) * kw;
                qsatq_load_k_wave<BITS>(kp, lane, lmask, sm_u.k2.km[tk], sm_u.k2.kr[tk]);
            } else {
                *reinterpret_cast<uint4*>(&sm_u.k2.km[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_u.k2.kr[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int dbase = d_off + db * 16 + half * 8;
            uint4 u1 = *reinterpret_cast<const uint4*>(&sm_u.k2.km[col][dbase]);
            uint4 u2 = *reinterpret_cast<const uint4*>(&sm_u.k2.kr[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&u1), q1_reg[db], s_v);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&u2), q2_reg[db], s_v);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_s[wid][col][half * 8 + i] = s_v[i];
        __syncthreads();

        float local_max = -1e30f;
        float sc_arr[8];
        uint8_t my_bit = (uint8_t)(1u << (uint32_t)t_local);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            bool ok = vq && (ks >= 0);
            if (ok && check_mask && ((sm_tmask[tk] & my_bit) == 0u)) ok = false;
            if (ok) {
                if (is_tree) {
                    if (ks >= pos0 && (((anc >> (uint32_t)(ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                } else {
                    if (ks > q_pos) ok = false;
                }
            }
            if (ok) {
                float sc = (sm_s[0][col][tk] + sm_s[1][col][tk]) + (sm_s[2][col][tk] + sm_s[3][col][tk]);
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * QSATQ_LOG2E;
                sc_arr[i] = sc;
                local_max = fmaxf(local_max, sc);
            } else {
                sc_arr[i] = -1e30f;
            }
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_new - 20.0f));
        if (lane_need) {
            float thr = m_new - 20.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
        if (wid == 0 && lane == 0) sm_vneed = tmask;
        __syncthreads();

        uint32_t vneed = sm_vneed;
        if (vneed == 0u) return;

        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0 && ((vneed >> tk) & 1u)) {
                const uint32_t* vp = v_tq + ((size_t)ks * n_head_kv + kh) * vw;
                qsatq_load_v_wave<BITS>(vp, lane, lmask, sm_u.vt, tk);
            } else {
                int rbase = lane * 9;
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_u.vt[rbase + i][tk] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
        float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
        wmma_h8_v p_reg;
        float local_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            float p = (lane_need && ((vneed >> tk) & 1u) && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
            p_reg[i] = (_Float16)p;
            local_sum += p;
        }
        if (lane_need) {
            l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
            m_q = m_new;
            if (alpha != 1.0f) {
#pragma unroll
                for (int db = 0; db < 4; ++db) o_acc[db] *= alpha;
            }
        }
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int d_row = d_off + db * 16 + col;
            int r_idx = d_row + (d_row >> 3);
            uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_u.vt[r_idx][half * 8]);
            o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
        }
        __syncthreads();
    };

    int ucnt = grp_union_cnt[grp];
    if (ucnt < 0) {
        for (int k_base = 0; k_base < max_end_tok; k_base += 16) {
            int n_kv = min(16, max_end_tok - k_base);
            if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (k_base + tid) : -1;
            __syncthreads();
            process_tq_tile(n_kv, false);
        }
    } else {
        const uint32_t* usrc = grp_union + (size_t)grp * 1024u;
        int step_blks = 16 / kpool;
        for (int bi = 0; bi < ucnt; bi += step_blks) {
            int nb = min(step_blks, ucnt - bi);
            int n_kv = nb * kpool;
            if (tid < 16) {
                int bl = tid / kpool;
                int sub = tid % kpool;
                if (bl < nb) {
                    uint32_t e = usrc[bi + bl];
                    sm_tpos[tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sub);
                    sm_tmask[tid] = (uint8_t)(e & 0xFFu);
                } else {
                    sm_tpos[tid] = -1;
                    sm_tmask[tid] = 0u;
                }
            }
            __syncthreads();
            process_tq_tile(n_kv, true);
        }
        int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
        for (int k_base = tail_beg; k_base < max_end_tok; k_base += 16) {
            int n_kv = min(16, max_end_tok - k_base);
            if (tid < 16) {
                int ks = (tid < n_kv) ? (k_base + tid) : -1;
                sm_tpos[tid] = ks;
                if (is_tree) {
                    sm_tmask[tid] = 0xFFu;
                } else {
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
            process_tq_tile(n_kv, true);
        }
    }

    __syncthreads();
    if (vq) {
        float inv_l = (l_q > 0.0f) ? (1.0f / l_q) : 0.0f;
#pragma unroll
        for (int db = 0; db < 4; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_u.o[col][d_off + db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
        }
    }
    __syncthreads();
    for (int sub = 0; sub < 4; ++sub) {
        int c = wid + sub * 4;
        int tl = c / gqa;
        int hl = c % gqa;
        if (t_blk + tl < b_cnt) {
            float fin[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) fin[i] = sm_u.o[c][lane * 8 + i];
            qsatq_fwht_warp8(fin, lane, inv_sqrt_d);
            float* oh = out + ((size_t)(t_blk + tl) * n_head + (kh * gqa + hl)) * 256u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane * 8 + i;
                oh[d] = fin[i] * qsatq_sign(d, 0x51a7c3d9u);
            }
        }
    }
}

template <int BITS>
__launch_bounds__(256, 2)
__global__ void rad_qsa_gqa_tq_qg4_dh256_k(
    const float* __restrict__ q,
    const uint32_t* __restrict__ k_tq,
    const uint32_t* __restrict__ v_tq,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int kpool, float softcap, int is_tree
) {
    int gqa = n_head / n_head_kv;
    int kh = blockIdx.x;
    int grp4 = blockIdx.y;
    int t_blk = grp4 * 4;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;
    int grp8 = grp4 >> 1;
    int g8_off = (grp4 & 1) * 4;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int q_half = wid >> 2;
    int dw = wid & 3;
    int d_off = dw * 64;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    uint32_t lmask = 1u << lane;

    int t_local = q_half * 2 + (col / gqa);
    int h_local = col % gqa;
    int q_idx = t_blk + t_local;
    bool vq = (q_idx < b_cnt);

    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int q_pos = pos0 + q_idx;
    int ng = min(4, b_cnt - t_blk);
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    uint64_t anc = (vq && is_tree && d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;

    const float inv_sqrt_d = 0.0625f;
    float q_scale = inv_sqrt_d * (softcap > 0.0f ? 1.0f : QSATQ_LOG2E);
    int stride_q = n_head * 256;

    __shared__ union {
        struct {
            _Float16 km[16][264];
            _Float16 kr[16][264];
        } k2;
        _Float16 vt[288][16];
        float o[16][256];
    } sm_u;
    __shared__ float sm_s[2][4][16][18];
    __shared__ int sm_tpos[16];
    __shared__ uint8_t sm_tmask[16];
    __shared__ uint32_t sm_vw[8];

    wmma_h8_v q1_reg[4], q2_reg[4];
    for (int qh = 0; qh < 2; ++qh) {
        for (int sub = 0; sub < 2; ++sub) {
            int c = wid + sub * 8;
            int tl = qh * 2 + (c / gqa);
            int hl = c % gqa;
            if (t_blk + tl < b_cnt) {
                const float* qh_p = q + (size_t)(t_blk + tl) * stride_q + (size_t)(kh * gqa + hl) * 256u;
                float q1[8], q2[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int d = lane * 8 + i;
                    q1[i] = qh_p[d] * q_scale * qsatq_sign(d, 0x51a7c3d9u);
                }
                qsatq_fwht_warp8(q1, lane, inv_sqrt_d);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int d = lane * 8 + i;
                    q2[i] = q1[i] * qsatq_sign(d, 0xa3f19b27u);
                    sm_u.k2.km[c][d] = (_Float16)q1[i];
                }
                qsatq_fwht_warp8(q2, lane, inv_sqrt_d);
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_u.k2.kr[c][lane * 8 + i] = (_Float16)q2[i];
            } else {
                *reinterpret_cast<uint4*>(&sm_u.k2.km[c][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_u.k2.kr[c][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (q_half == qh) {
#pragma unroll
            for (int db = 0; db < 4; ++db) {
                int dbase = d_off + db * 16 + half * 8;
                uint4 u1 = *reinterpret_cast<const uint4*>(&sm_u.k2.km[col][dbase]);
                uint4 u2 = *reinterpret_cast<const uint4*>(&sm_u.k2.kr[col][dbase]);
                q1_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&u1);
                q2_reg[db] = *reinterpret_cast<const wmma_h8_v*>(&u2);
            }
        }
        __syncthreads();
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int kw = 1 + 8 * (BITS + 1);
    int vw = 1 + 8 * BITS;

    auto process_tq_tile = [&](int n_kv, bool check_mask) {
        for (int sub = 0; sub < 2; ++sub) {
            int tk = wid + sub * 8;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0) {
                const uint32_t* kp = k_tq + ((size_t)ks * n_head_kv + kh) * kw;
                qsatq_load_k_wave<BITS>(kp, lane, lmask, sm_u.k2.km[tk], sm_u.k2.kr[tk]);
            } else {
                *reinterpret_cast<uint4*>(&sm_u.k2.km[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_u.k2.kr[tk][lane * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int dbase = d_off + db * 16 + half * 8;
            uint4 u1 = *reinterpret_cast<const uint4*>(&sm_u.k2.km[col][dbase]);
            uint4 u2 = *reinterpret_cast<const uint4*>(&sm_u.k2.kr[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&u1), q1_reg[db], s_v);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&u2), q2_reg[db], s_v);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_s[q_half][dw][col][half * 8 + i] = s_v[i];
        __syncthreads();

        float local_max = -1e30f;
        float sc_arr[8];
        uint8_t my_bit = (uint8_t)(1u << (uint32_t)(g8_off + t_local));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            bool ok = vq && (ks >= 0);
            if (ok && check_mask && ((sm_tmask[tk] & my_bit) == 0u)) ok = false;
            if (ok) {
                if (is_tree) {
                    if (ks >= pos0 && (((anc >> (uint32_t)(ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                } else {
                    if (ks > q_pos) ok = false;
                }
            }
            if (ok) {
                float sc = (sm_s[q_half][0][col][tk] + sm_s[q_half][1][col][tk]) + (sm_s[q_half][2][col][tk] + sm_s[q_half][3][col][tk]);
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * QSATQ_LOG2E;
                sc_arr[i] = sc;
                local_max = fmaxf(local_max, sc);
            } else {
                sc_arr[i] = -1e30f;
            }
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_new - 20.0f));
        if (lane_need) {
            float thr = m_new - 20.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);
        if (lane == 0) sm_vw[wid] = tmask;
        __syncthreads();

        uint32_t vneed = (sm_vw[0] | sm_vw[1] | sm_vw[2] | sm_vw[3]) | (sm_vw[4] | sm_vw[5] | sm_vw[6] | sm_vw[7]);
        if (vneed == 0u) return;

#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            int tk = wid + sub * 8;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0 && ((vneed >> tk) & 1u)) {
                const uint32_t* vp = v_tq + ((size_t)ks * n_head_kv + kh) * vw;
                qsatq_load_v_wave<BITS>(vp, lane, lmask, sm_u.vt, tk);
            } else {
                int rbase = lane * 9;
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_u.vt[rbase + i][tk] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
        float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
        wmma_h8_v p_reg;
        float local_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            float p = (lane_need && ((vneed >> tk) & 1u) && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
            p_reg[i] = (_Float16)p;
            local_sum += p;
        }
        if (lane_need) {
            l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
            m_q = m_new;
            if (alpha != 1.0f) {
#pragma unroll
                for (int db = 0; db < 4; ++db) o_acc[db] *= alpha;
            }
        }
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int d_row = d_off + db * 16 + col;
            int r_idx = d_row + (d_row >> 3);
            uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_u.vt[r_idx][half * 8]);
            o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
        }
        __syncthreads();
    };

    int ucnt = grp_union_cnt[grp8];
    if (ucnt < 0) {
        for (int k_base = 0; k_base < max_end_tok; k_base += 16) {
            int n_kv = min(16, max_end_tok - k_base);
            if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (k_base + tid) : -1;
            __syncthreads();
            process_tq_tile(n_kv, false);
        }
    } else {
        const uint32_t* usrc = grp_union + (size_t)grp8 * 4096u;
        int step_blks = 16 / kpool;
        for (int bi = 0; bi < ucnt; bi += step_blks) {
            int nb = min(step_blks, ucnt - bi);
            int n_kv = nb * kpool;
            if (tid < 16) {
                int bl = tid / kpool;
                int sub = tid % kpool;
                if (bl < nb) {
                    uint32_t e = usrc[bi + bl];
                    sm_tpos[tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sub);
                    sm_tmask[tid] = (uint8_t)(e & 0xFFu);
                } else {
                    sm_tpos[tid] = -1;
                    sm_tmask[tid] = 0u;
                }
            }
            __syncthreads();
            process_tq_tile(n_kv, true);
        }
        int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
        for (int k_base = tail_beg; k_base < max_end_tok; k_base += 16) {
            int n_kv = min(16, max_end_tok - k_base);
            if (tid < 16) {
                int ks = (tid < n_kv) ? (k_base + tid) : -1;
                sm_tpos[tid] = ks;
                if (is_tree) {
                    sm_tmask[tid] = 0xFFu;
                } else {
                    uint8_t m = 0u;
                    if (ks >= 0) {
                        for (int g = 0; g < ng; ++g) {
                            int nv_g = (pos0 + t_blk + g + 1) / kpool;
                            if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) m |= (uint8_t)(1u << (g8_off + g));
                        }
                    }
                    sm_tmask[tid] = m;
                }
            }
            __syncthreads();
            process_tq_tile(n_kv, true);
        }
    }

    for (int qh = 0; qh < 2; ++qh) {
        __syncthreads();
        if (q_half == qh && vq) {
            float inv_l = (l_q > 0.0f) ? (1.0f / l_q) : 0.0f;
#pragma unroll
            for (int db = 0; db < 4; ++db) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_u.o[col][d_off + db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
            }
        }
        __syncthreads();
        for (int sub = 0; sub < 2; ++sub) {
            int c = wid + sub * 8;
            int tl = qh * 2 + (c / gqa);
            int hl = c % gqa;
            if (t_blk + tl < b_cnt) {
                float fin[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) fin[i] = sm_u.o[c][lane * 8 + i];
                qsatq_fwht_warp8(fin, lane, inv_sqrt_d);
                float* oh = out + ((size_t)(t_blk + tl) * n_head + (kh * gqa + hl)) * 256u;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int d = lane * 8 + i;
                    oh[d] = fin[i] * qsatq_sign(d, 0x51a7c3d9u);
                }
            }
        }
    }
}

extern "C" int rad_llm_gqa_qsa_tq(
    hipStream_t s, const float* q, const uint32_t* k_tq, const uint32_t* v_tq,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel, float* out,
    const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv, int dh,
    int kpool, int top_k_blocks, float softcap, int bits, int is_tree
) {
    if (dh != 256 || n_head_kv <= 0 || (n_head % n_head_kv) != 0 || (bits != 3 && bits != 4)) return 1;
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || gqa > 8 || kpool < 1 || (16 % kpool) != 0) return 1;
    if (b == 1) {
        int n_splits = 32;
        size_t need_ml = (size_t)n_head * (size_t)n_splits;
        if (!qsatq_ensure_splitk(s, need_ml, need_ml * 256u)) return 1;
        if (bits == 3) {
            rad_qsa_gqa_tq_b1_dh256_k<3><<<dim3(n_head_kv, n_splits), dim3(128), 0, s>>>(
                q, k_tq, v_tq, top_blocks, n_sel, g_qsatq_sk_m, g_qsatq_sk_l, g_qsatq_sk_o,
                d_pos0, pos0_imm, n_head, n_head_kv, kpool, top_k_blocks, softcap, n_splits);
        } else {
            rad_qsa_gqa_tq_b1_dh256_k<4><<<dim3(n_head_kv, n_splits), dim3(128), 0, s>>>(
                q, k_tq, v_tq, top_blocks, n_sel, g_qsatq_sk_m, g_qsatq_sk_l, g_qsatq_sk_o,
                d_pos0, pos0_imm, n_head, n_head_kv, kpool, top_k_blocks, softcap, n_splits);
        }
        rad_qsatq_reduce_dh256_k<<<dim3(n_head, 1), dim3(32), 0, s>>>(
            g_qsatq_sk_m, g_qsatq_sk_l, g_qsatq_sk_o, out, n_head, n_splits);
        return 0;
    }
    const uint32_t* grp_u = nullptr;
    const int* grp_ucnt = nullptr;
    if (gqa == 8 && top_k_blocks <= 512) {
        if (is_tree == 0 && d_pos0 == nullptr && b > 128 && (pos0_imm + b) > 512 && (pos0_imm + b) <= 131072) {
            int end_all = pos0_imm + b;
            const uint8_t* dq_k8 = nullptr;
            const uint8_t* dq_v8 = nullptr;
            if (rad_rocm_tq_dequant_kv_fp8_buf(s, k_tq, v_tq, 0, end_all, n_head_kv, dh, bits, &dq_k8, &dq_v8) == 0) {
                if (rad_llm_gqa_qsa_fp8(
                        s, q, dq_k8, dq_v8, d_tree_anc, top_blocks, n_sel, out,
                        nullptr, pos0_imm, b, n_head, n_head_kv, dh, end_all, kpool, top_k_blocks, softcap, 0) == 0) {
                    return 0;
                }
            }
            const uint16_t* dq_k = nullptr;
            const uint16_t* dq_v = nullptr;
            if (rad_rocm_tq_dequant_kv_f16_buf(s, k_tq, v_tq, 0, end_all, n_head_kv, dh, bits, &dq_k, &dq_v) == 0) {
                if (rad_llm_gqa_qsa_f16(
                        s, q, dq_k, dq_v, d_tree_anc, top_blocks, n_sel, out,
                        nullptr, pos0_imm, b, n_head, n_head_kv, dh, end_all, kpool, top_k_blocks, softcap, 0) == 0) {
                    return 0;
                }
            }
        }
        if (b > 128 && (pos0_imm + b) > 512) {
            if (rad_qsa_build_union2(s, top_blocks, n_sel, b, top_k_blocks, &grp_u, &grp_ucnt) == 0) {
                int n_grps2 = (b + 1) / 2;
                if (bits == 3) {
                    rad_qsa_gqa_tq_qg2_dh256_k<3><<<dim3(n_head_kv, n_grps2), dim3(128), 0, s>>>(
                        q, k_tq, v_tq, d_tree_anc, grp_u, grp_ucnt, out,
                        d_pos0, pos0_imm, b, n_head, n_head_kv, kpool, softcap, is_tree);
                } else {
                    rad_qsa_gqa_tq_qg2_dh256_k<4><<<dim3(n_head_kv, n_grps2), dim3(128), 0, s>>>(
                        q, k_tq, v_tq, d_tree_anc, grp_u, grp_ucnt, out,
                        d_pos0, pos0_imm, b, n_head, n_head_kv, kpool, softcap, is_tree);
                }
                return 0;
            }
        }
        int n_grps = (b + 7) / 8;
        if (rad_qsa_build_union8(s, top_blocks, n_sel, b, top_k_blocks, &grp_u, &grp_ucnt) == 0) {
            if (b <= 128) {
                int n_splits = (b <= 16) ? 32 : ((b <= 32) ? 16 : 8);
                size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
                if (!qsatq_ensure_splitk(s, need_ml, need_ml * 256u)) return 1;
                if (bits == 3) {
                    rad_qsa_gqa_tq_union8_dh256_k<3, true><<<dim3(n_head_kv, n_grps, n_splits), dim3(256), 0, s>>>(
                        q, k_tq, v_tq, d_tree_anc, grp_u, grp_ucnt,
                        g_qsatq_sk_m, g_qsatq_sk_l, g_qsatq_sk_o, out,
                        d_pos0, pos0_imm, b, n_head, n_head_kv, kpool, softcap, is_tree, n_splits);
                } else {
                    rad_qsa_gqa_tq_union8_dh256_k<4, true><<<dim3(n_head_kv, n_grps, n_splits), dim3(256), 0, s>>>(
                        q, k_tq, v_tq, d_tree_anc, grp_u, grp_ucnt,
                        g_qsatq_sk_m, g_qsatq_sk_l, g_qsatq_sk_o, out,
                        d_pos0, pos0_imm, b, n_head, n_head_kv, kpool, softcap, is_tree, n_splits);
                }
                rad_qsatq_reduce_dh256_k<<<dim3(n_head, b), dim3(32), 0, s>>>(
                    g_qsatq_sk_m, g_qsatq_sk_l, g_qsatq_sk_o, out, n_head, n_splits);
                return 0;
            }
            if (bits == 3) {
                rad_qsa_gqa_tq_union8_dh256_k<3, false><<<dim3(n_head_kv, n_grps, 1), dim3(256), 0, s>>>(
                    q, k_tq, v_tq, d_tree_anc, grp_u, grp_ucnt,
                    nullptr, nullptr, nullptr, out,
                    d_pos0, pos0_imm, b, n_head, n_head_kv, kpool, softcap, is_tree, 1);
            } else {
                rad_qsa_gqa_tq_union8_dh256_k<4, false><<<dim3(n_head_kv, n_grps, 1), dim3(256), 0, s>>>(
                    q, k_tq, v_tq, d_tree_anc, grp_u, grp_ucnt,
                    nullptr, nullptr, nullptr, out,
                    d_pos0, pos0_imm, b, n_head, n_head_kv, kpool, softcap, is_tree, 1);
            }
            return 0;
        }
    }
    return 1;
}
