#include "rad_wmma_common.cuh"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr float QSA_LOG2E = 1.4426950408889634f;
static constexpr int QSA_SCORE_BATCH = 512;
static constexpr int QSA_MAX_PAR_B = 16;
static constexpr int QSA_RAW_RING_MASK = 16383;

static int qsa_score_batch_for(int max_pools) {
    if (max_pools <= 65552) return QSA_SCORE_BATCH;
    int sb = (int)(33554432u / (size_t)max_pools);
    sb = (sb / 64) * 64;
    if (sb < 64) sb = 64;
    if (sb > QSA_SCORE_BATCH) sb = QSA_SCORE_BATCH;
    return sb;
}

static uint16_t* g_qsa_scores = nullptr;
static size_t g_qsa_scores_cap = 0;
static uint16_t* g_qsa_cap_scores = nullptr;
static size_t g_qsa_cap_scores_cap = 0;
static uint32_t* g_qsa_hist = nullptr;
static uint32_t* g_qsa_meta = nullptr;
static uint32_t* g_qsa_cand = nullptr;
static size_t g_qsa_cand_cap = 0;
static uint32_t* g_qsa_union = nullptr;
static int* g_qsa_union_cnt = nullptr;
static size_t g_qsa_union_grps = 0;
static uint32_t* g_qsa_cap_union = nullptr;
static int* g_qsa_cap_union_cnt = nullptr;
static float* g_qsa_sk_m = nullptr;
static float* g_qsa_sk_l = nullptr;
static float* g_qsa_sk_o = nullptr;
static size_t g_qsa_sk_cap_ml = 0;
static size_t g_qsa_sk_cap_o = 0;

static bool qsa_ensure_cap_union(hipStream_t s) {
    if (g_qsa_cap_union && g_qsa_cap_union_cnt) return true;
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) return false;
    if (hipMalloc(&g_qsa_cap_union, 16u * 4096u * sizeof(uint32_t)) != hipSuccess) {
        g_qsa_cap_union = nullptr; return false;
    }
    if (hipMalloc(&g_qsa_cap_union_cnt, 16u * 4u * sizeof(int)) != hipSuccess) {
        (void)hipFree(g_qsa_cap_union);
        g_qsa_cap_union = nullptr; g_qsa_cap_union_cnt = nullptr; return false;
    }
    return true;
}

static bool qsa_ensure_scores(hipStream_t s, size_t need_elems, size_t max_pools) {
    size_t min_pools = max_pools < 131104u ? 131104u : max_pools;
    size_t cap_sc_need = (size_t)QSA_MAX_PAR_B * min_pools;
    bool ok_s = (g_qsa_scores && g_qsa_scores_cap >= need_elems);
    bool ok_cs = (g_qsa_cap_scores && g_qsa_cap_scores_cap >= (size_t)QSA_MAX_PAR_B * max_pools);
    bool ok_c = (g_qsa_hist && g_qsa_meta && g_qsa_cand && g_qsa_cand_cap >= (size_t)QSA_MAX_PAR_B * max_pools);
    if (ok_s && ok_cs && ok_c) return true;
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) return false;
    if (!ok_s) {
        if (g_qsa_scores) (void)hipFree(g_qsa_scores);
        size_t alloc_n = need_elems < (512u * 32784u) ? (512u * 32784u) : need_elems;
        if (hipMalloc(&g_qsa_scores, alloc_n * sizeof(uint16_t)) != hipSuccess) {
            g_qsa_scores = nullptr; g_qsa_scores_cap = 0; return false;
        }
        g_qsa_scores_cap = alloc_n;
    }
    if (!ok_cs) {
        if (g_qsa_cap_scores) (void)hipFree(g_qsa_cap_scores);
        if (hipMalloc(&g_qsa_cap_scores, cap_sc_need * sizeof(uint16_t)) != hipSuccess) {
            g_qsa_cap_scores = nullptr; g_qsa_cap_scores_cap = 0; return false;
        }
        g_qsa_cap_scores_cap = cap_sc_need;
    }
    if (!g_qsa_hist) {
        if (hipMalloc(&g_qsa_hist, (size_t)QSA_MAX_PAR_B * 256u * sizeof(uint32_t)) != hipSuccess) return false;
        (void)hipMemsetAsync(g_qsa_hist, 0, (size_t)QSA_MAX_PAR_B * 256u * sizeof(uint32_t), s);
    }
    if (!g_qsa_meta) {
        if (hipMalloc(&g_qsa_meta, (size_t)QSA_MAX_PAR_B * 8u * sizeof(uint32_t)) != hipSuccess) return false;
    }
    size_t need_c = (size_t)QSA_MAX_PAR_B * min_pools;
    if (!g_qsa_cand || g_qsa_cand_cap < need_c) {
        if (g_qsa_cand) (void)hipFree(g_qsa_cand);
        if (hipMalloc(&g_qsa_cand, need_c * sizeof(uint32_t)) != hipSuccess) {
            g_qsa_cand = nullptr; g_qsa_cand_cap = 0; return false;
        }
        g_qsa_cand_cap = need_c;
    }
    return true;
}

static bool qsa_ensure_union(hipStream_t s, size_t n_grps) {
    if (g_qsa_union && g_qsa_union_cnt && g_qsa_union_grps >= n_grps) return true;
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) return false;
    (void)hipStreamSynchronize(s);
    if (g_qsa_union) (void)hipFree(g_qsa_union);
    if (g_qsa_union_cnt) (void)hipFree(g_qsa_union_cnt);
    size_t ag = n_grps < 512u ? 512u : n_grps;
    if (hipMalloc(&g_qsa_union, ag * 4096u * sizeof(uint32_t)) != hipSuccess) {
        g_qsa_union = nullptr; g_qsa_union_cnt = nullptr; g_qsa_union_grps = 0; return false;
    }
    if (hipMalloc(&g_qsa_union_cnt, ag * 4u * sizeof(int)) != hipSuccess) {
        (void)hipFree(g_qsa_union);
        g_qsa_union = nullptr; g_qsa_union_cnt = nullptr; g_qsa_union_grps = 0; return false;
    }
    g_qsa_union_grps = ag;
    return true;
}

static bool qsa_ensure_splitk(hipStream_t s, size_t need_ml, size_t need_o) {
    if (g_qsa_sk_m && g_qsa_sk_l && g_qsa_sk_o && g_qsa_sk_cap_ml >= need_ml && g_qsa_sk_cap_o >= need_o) return true;
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) return false;
    if (need_ml > g_qsa_sk_cap_ml) {
        if (g_qsa_sk_m) (void)hipFree(g_qsa_sk_m);
        if (g_qsa_sk_l) (void)hipFree(g_qsa_sk_l);
        size_t alloc_ml = need_ml < 16384u ? 16384u : need_ml;
        if (hipMalloc(&g_qsa_sk_m, alloc_ml * sizeof(float)) != hipSuccess) { g_qsa_sk_m = nullptr; g_qsa_sk_cap_ml = 0; return false; }
        if (hipMalloc(&g_qsa_sk_l, alloc_ml * sizeof(float)) != hipSuccess) { g_qsa_sk_l = nullptr; g_qsa_sk_cap_ml = 0; return false; }
        g_qsa_sk_cap_ml = alloc_ml;
    }
    if (need_o > g_qsa_sk_cap_o) {
        if (g_qsa_sk_o) (void)hipFree(g_qsa_sk_o);
        size_t alloc_o = need_o < (16384u * 256u) ? (16384u * 256u) : need_o;
        if (hipMalloc(&g_qsa_sk_o, alloc_o * sizeof(float)) != hipSuccess) { g_qsa_sk_o = nullptr; g_qsa_sk_cap_o = 0; return false; }
        g_qsa_sk_cap_o = alloc_o;
    }
    return true;
}

static __device__ __forceinline__ float qsa_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

static __device__ __forceinline__ float qsa_warp_max32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

static __device__ __forceinline__ uint16_t qsa_f32_to_u16_nonneg(float v) {
    if (v <= 0.0f) return 0u;
    __half h = __float2half(v);
    uint16_t u = *reinterpret_cast<const uint16_t*>(&h);
    return (u & 0x7FFFu);
}

static __device__ __forceinline__ int8_t qsa_f32_to_i8(float v) {
    int q = __float2int_rn(v);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (int8_t)q;
}

static __device__ __forceinline__ void qsa_apply_rope_store_i8(
    float* sm_v, int8_t* dst_q, float* dst_s, int idx_dim, int rope_dim, int pos, float rope_theta, int neox, float scale, int lane
) {
    int half_r = rope_dim >> 1;
    if (neox == 2) {
        int half_dh = idx_dim >> 1;
        for (int d = lane; d < idx_dim; d += 32) sm_v[d] *= scale;
        __syncwarp();
        for (int i = lane; i < half_r; i += 32) {
            float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)idx_dim);
            float c = cosf(ang), s = sinf(ang);
            int i0 = i, i1 = i + half_dh;
            float x0 = sm_v[i0], x1 = sm_v[i1];
            sm_v[i0] = x0 * c - x1 * s;
            sm_v[i1] = x0 * s + x1 * c;
        }
    } else {
        for (int i = lane; i < half_r; i += 32) {
            float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
            float c = cosf(ang), s = sinf(ang);
            int i0 = neox ? i : (2 * i);
            int i1 = neox ? (i + half_r) : (2 * i + 1);
            float x0 = sm_v[i0], x1 = sm_v[i1];
            sm_v[i0] = (x0 * c - x1 * s) * scale;
            sm_v[i1] = (x0 * s + x1 * c) * scale;
        }
        for (int d = rope_dim + lane; d < idx_dim; d += 32) sm_v[d] *= scale;
    }
    __syncwarp();
    float amax = 0.0f;
    for (int d = lane; d < idx_dim; d += 32) amax = fmaxf(amax, fabsf(sm_v[d]));
    amax = qsa_warp_max32(amax);
    float s_out = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    for (int d = lane; d < idx_dim; d += 32) dst_q[d] = qsa_f32_to_i8(sm_v[d] * inv_s);
    if (lane == 0) *dst_s = s_out;
}

__global__ void rad_qsa_store_and_q_k(
    const float* __restrict__ q_idx,
    const float* __restrict__ k_raw_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    __half* __restrict__ k_raw_cache,
    int8_t* __restrict__ kp_q,
    float* __restrict__ kp_s,
    int8_t* __restrict__ q_q,
    float* __restrict__ q_s,
    const int* __restrict__ d_pos,
    const int* __restrict__ d_kv_pos,
    int b_cnt, int n_idx_h, int idx_dim, int kpool, int rope_dim, int max_ctx,
    float rope_theta, float eps, int neox, float norm_offset, int inline_pool
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (t >= b_cnt) return;
    int pos = d_pos[t];
    int kv_pos = d_kv_pos[t];
    __shared__ float sm_v[256];

    if (h < n_idx_h) {
        const float* qh = q_idx + ((size_t)t * n_idx_h + h) * idx_dim;
        float sq = 0.0f;
        for (int d = lane; d < idx_dim; d += 32) {
            float v = qh[d];
            sm_v[d] = v;
            sq = fmaf(v, v, sq);
        }
        sq = qsa_warp_sum32(sq);
        if (q_norm_w != nullptr) {
            float inv = rsqrtf(sq / (float)idx_dim + eps);
            for (int d = lane; d < idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (q_norm_w[d] + norm_offset);
            __syncwarp();
        }
        float q_sc = rsqrtf((float)idx_dim);
        size_t qh_idx = (size_t)t * (size_t)n_idx_h + (size_t)h;
        qsa_apply_rope_store_i8(sm_v, q_q + qh_idx * (size_t)idx_dim, &q_s[qh_idx], idx_dim, rope_dim, pos, rope_theta, neox, q_sc, lane);
    } else if (h == n_idx_h) {
        if (kv_pos >= 0 && kv_pos < max_ctx) {
            const float* kin = k_raw_in + (size_t)t * idx_dim;
            __half* kdst = k_raw_cache + (size_t)(kv_pos & QSA_RAW_RING_MASK) * idx_dim;
            for (int d = lane; d < idx_dim; d += 32) kdst[d] = __float2half(kin[d]);
            if (inline_pool && ((kv_pos + 1) % kpool) == 0) {
                __syncwarp();
                int blk = kv_pos / kpool;
                int base_kv = blk * kpool;
                int p0 = pos - (kpool - 1);
                if (p0 < 0) p0 = 0;
                float inv_kp = 1.0f / (float)kpool;
                float sq = 0.0f;
                for (int d = lane; d < idx_dim; d += 32) {
                    float acc = kin[d];
                    for (int m = 0; m < kpool - 1; ++m) {
                        acc += __half2float(k_raw_cache[(size_t)((base_kv + m) & QSA_RAW_RING_MASK) * idx_dim + d]);
                    }
                    float v = acc * inv_kp;
                    sm_v[d] = v;
                    sq = fmaf(v, v, sq);
                }
                sq = qsa_warp_sum32(sq);
                if (k_norm_w != nullptr) {
                    float inv = rsqrtf(sq / (float)idx_dim + eps);
                    for (int d = lane; d < idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
                    __syncwarp();
                }
                qsa_apply_rope_store_i8(sm_v, kp_q + (size_t)blk * (size_t)idx_dim, &kp_s[blk], idx_dim, rope_dim, p0, rope_theta, neox, 1.0f, lane);
            }
        }
    }
}

__global__ void rad_qsa_pool_blocks_k(
    const __half* __restrict__ k_raw_cache,
    const float* __restrict__ k_norm_w,
    int8_t* __restrict__ kp_q,
    float* __restrict__ kp_s,
    const int* __restrict__ d_pos,
    const int* __restrict__ d_kv_pos,
    int b_cnt, int idx_dim, int kpool, int rope_dim, int max_ctx,
    float rope_theta, float eps, int neox, float norm_offset
) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    if (t >= b_cnt) return;
    int kv_pos = d_kv_pos[t];
    if (kv_pos < 0 || kv_pos >= max_ctx || ((kv_pos + 1) % kpool) != 0) return;
    int blk = kv_pos / kpool;
    int base_kv = blk * kpool;
    int p0 = d_pos[t] - (kpool - 1);
    if (p0 < 0) p0 = 0;

    __shared__ float sm_v[256];
    float inv_kp = 1.0f / (float)kpool;
    float sq = 0.0f;
    for (int d = lane; d < idx_dim; d += 32) {
        float acc = 0.0f;
        for (int m = 0; m < kpool; ++m) {
            acc += __half2float(k_raw_cache[(size_t)((base_kv + m) & QSA_RAW_RING_MASK) * idx_dim + d]);
        }
        float v = acc * inv_kp;
        sm_v[d] = v;
        sq = fmaf(v, v, sq);
    }
    sq = qsa_warp_sum32(sq);
    if (k_norm_w != nullptr) {
        float inv = rsqrtf(sq / (float)idx_dim + eps);
        for (int d = lane; d < idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
        __syncwarp();
    }
    qsa_apply_rope_store_i8(sm_v, kp_q + (size_t)blk * (size_t)idx_dim, &kp_s[blk], idx_dim, rope_dim, p0, rope_theta, neox, 1.0f, lane);
}

__launch_bounds__(128, 4)
__global__ void rad_qsa_score_b1_hist_k(
    const int8_t* __restrict__ q_q,
    const float* __restrict__ q_s,
    const int8_t* __restrict__ kp_q,
    const float* __restrict__ kp_s,
    uint16_t* __restrict__ scores,
    uint32_t* __restrict__ g_hist,
    int* __restrict__ out_n_sel,
    const int* __restrict__ d_pos0,
    int pos0_imm, int kpool, int top_k_blocks, int is_tree, int n_splits
) {
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int nv = (is_tree ? pos0 : (pos0 + 1)) / kpool;
    if (nv <= top_k_blocks) {
        if (blockIdx.x == 0 && threadIdx.x == 0) out_n_sel[0] = -1;
        return;
    }
    int sp = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int grp4 = lane >> 3;
    int sub = lane & 7;
    int d16 = sub * 16;

    __shared__ uint32_t sm_h[256];
    sm_h[tid] = 0u;
    sm_h[tid + 128] = 0u;
    __syncthreads();

    int chunk = (nv + n_splits - 1) / n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv, s_beg + chunk);

    if (s_beg < s_end) {
        int4 q0 = *reinterpret_cast<const int4*>(q_q + 0 * 128 + d16);
        int4 q1 = *reinterpret_cast<const int4*>(q_q + 1 * 128 + d16);
        int4 q2 = *reinterpret_cast<const int4*>(q_q + 2 * 128 + d16);
        int4 q3 = *reinterpret_cast<const int4*>(q_q + 3 * 128 + d16);
        float qs0 = q_s[0], qs1 = q_s[1], qs2 = q_s[2], qs3 = q_s[3];

        for (int blk = s_beg + wid * 4 + grp4; blk < s_end; blk += 16) {
            int4 kv = *reinterpret_cast<const int4*>(kp_q + (size_t)blk * 128u + d16);
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            a0 = rad_sudot4(true, q0.x, true, kv.x, a0, false);
            a0 = rad_sudot4(true, q0.y, true, kv.y, a0, false);
            a0 = rad_sudot4(true, q0.z, true, kv.z, a0, false);
            a0 = rad_sudot4(true, q0.w, true, kv.w, a0, false);
            a1 = rad_sudot4(true, q1.x, true, kv.x, a1, false);
            a1 = rad_sudot4(true, q1.y, true, kv.y, a1, false);
            a1 = rad_sudot4(true, q1.z, true, kv.z, a1, false);
            a1 = rad_sudot4(true, q1.w, true, kv.w, a1, false);
            a2 = rad_sudot4(true, q2.x, true, kv.x, a2, false);
            a2 = rad_sudot4(true, q2.y, true, kv.y, a2, false);
            a2 = rad_sudot4(true, q2.z, true, kv.z, a2, false);
            a2 = rad_sudot4(true, q2.w, true, kv.w, a2, false);
            a3 = rad_sudot4(true, q3.x, true, kv.x, a3, false);
            a3 = rad_sudot4(true, q3.y, true, kv.y, a3, false);
            a3 = rad_sudot4(true, q3.z, true, kv.z, a3, false);
            a3 = rad_sudot4(true, q3.w, true, kv.w, a3, false);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                a0 += __shfl_xor(a0, off, 32);
                a1 += __shfl_xor(a1, off, 32);
                a2 += __shfl_xor(a2, off, 32);
                a3 += __shfl_xor(a3, off, 32);
            }
            if (sub == 0) {
                float ks = kp_s[blk];
                float sc = ks * (fmaxf(0.0f, (float)a0 * qs0) + fmaxf(0.0f, (float)a1 * qs1)
                               + fmaxf(0.0f, (float)a2 * qs2) + fmaxf(0.0f, (float)a3 * qs3));
                uint16_t u16 = qsa_f32_to_u16_nonneg(sc);
                scores[blk] = u16;
                atomicAdd(&sm_h[u16 >> 7], 1u);
            }
        }
    }
    __syncthreads();
    uint32_t c0 = sm_h[tid];
    uint32_t c1 = sm_h[tid + 128];
    if (c0) atomicAdd(&g_hist[tid], c0);
    if (c1) atomicAdd(&g_hist[tid + 128], c1);
}

__launch_bounds__(256, 2)
__global__ void rad_qsa_score_wmma_i8_q64_k(
    const int8_t* __restrict__ q_q,
    const float* __restrict__ q_s,
    const int8_t* __restrict__ kp_q,
    const float* __restrict__ kp_s,
    uint16_t* __restrict__ scores,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_total, int t_off, int sb_cur,
    int kpool, int top_k_blocks, int is_tree, int score_stride, int n_splits
) {
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int nv_max = (is_tree ? pos0 : (pos0 + b_total)) / kpool;
    if (nv_max <= top_k_blocks) return;

    int qblk = blockIdx.x * 64;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int ih = col & 3;

    int chunk = (nv_max + n_splits - 1) / n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv_max, s_beg + chunk);
    if (s_beg >= s_end) return;

#if RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    wmma_i4_v q_reg[2][8];
#else
    wmma_i2_v q_reg[2][8];
#endif
    float qs_val[2];
    int t_sub_v[2];
    int nv_t_v[2];
    bool vq_v[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int ts = qblk + p * 32 + wid * 4 + (col >> 2);
        int tg = t_off + ts;
        bool vq = (ts < sb_cur) && (tg < b_total);
        t_sub_v[p] = ts;
        vq_v[p] = vq;
        nv_t_v[p] = vq ? ((is_tree ? pos0 : (pos0 + tg + 1)) / kpool) : 0;
        if (vq) {
            size_t qh_idx = (size_t)tg * 4u + (size_t)ih;
            qs_val[p] = q_s[qh_idx];
            const int8_t* qh = q_q + qh_idx * 128u;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
                uint4 qv = *reinterpret_cast<const uint4*>(qh + db * 16);
                q_reg[p][db] = *reinterpret_cast<const wmma_i4_v*>(&qv);
#else
                uint2 qv = *reinterpret_cast<const uint2*>(qh + db * 16 + half * 8);
                q_reg[p][db] = *reinterpret_cast<const wmma_i2_v*>(&qv);
#endif
            }
        } else {
            qs_val[p] = 0.0f;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
                q_reg[p][db] = {0, 0, 0, 0};
#else
                q_reg[p][db][0] = 0; q_reg[p][db][1] = 0;
#endif
            }
        }
    }

    __shared__ __align__(16) int8_t sm_k[16][144];
    __shared__ float sm_ks[16];
    int load_tk = tid >> 3;
    int load_d16 = (tid & 7) * 16;

    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
    if (load_tk < 16) {
        int n0 = min(16, s_end - s_beg);
        if (load_tk < n0) pk = *reinterpret_cast<const uint4*>(kp_q + (size_t)(s_beg + load_tk) * 128u + load_d16);
    }

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        if (load_tk < 16) *reinterpret_cast<uint4*>(&sm_k[load_tk][load_d16]) = pk;
        if (tid < 16) sm_ks[tid] = (tid < n_kv) ? kp_s[k_base + tid] : 0.0f;
        __syncthreads();

        int nxt = k_base + 16;
        if (nxt < s_end && load_tk < 16) {
            int n_nxt = min(16, s_end - nxt);
            pk = (load_tk < n_nxt) ? *reinterpret_cast<const uint4*>(kp_q + (size_t)(nxt + load_tk) * 128u + load_d16) : make_uint4(0u, 0u, 0u, 0u);
        }

        wmma_i8_v s0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i8_v s1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
            uint4 kv4 = *reinterpret_cast<const uint4*>(&sm_k[src_a][db * 16]);
            wmma_i4_v kv = *reinterpret_cast<const wmma_i4_v*>(&kv4);
            s0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(kv, q_reg[0][db], s0);
            s1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(kv, q_reg[1][db], s1);
#else
            uint2 kv2 = *reinterpret_cast<const uint2*>(&sm_k[col][db * 16 + half * 8]);
            wmma_i2_v kv = *reinterpret_cast<const wmma_i2_v*>(&kv2);
            s0 = rad_wmma_i32_16x16x16_iu8(true, kv, true, q_reg[0][db], s0, false);
            s1 = rad_wmma_i32_16x16x16_iu8(true, kv, true, q_reg[1][db], s1, false);
#endif
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            float r0 = fmaxf(0.0f, (float)s0[i] * qs_val[0]);
            r0 += __shfl_xor(r0, 1, 32);
            r0 += __shfl_xor(r0, 2, 32);
            if (vq_v[0] && ih == 0 && tk < n_kv) {
                int blk = k_base + tk;
                if (blk < nv_t_v[0]) {
                    scores[(size_t)t_sub_v[0] * (size_t)score_stride + (size_t)blk] = qsa_f32_to_u16_nonneg(r0 * sm_ks[tk]);
                }
            }
            float r1 = fmaxf(0.0f, (float)s1[i] * qs_val[1]);
            r1 += __shfl_xor(r1, 1, 32);
            r1 += __shfl_xor(r1, 2, 32);
            if (vq_v[1] && ih == 0 && tk < n_kv) {
                int blk = k_base + tk;
                if (blk < nv_t_v[1]) {
                    scores[(size_t)t_sub_v[1] * (size_t)score_stride + (size_t)blk] = qsa_f32_to_u16_nonneg(r1 * sm_ks[tk]);
                }
            }
        }
        __syncthreads();
    }
}

template <bool FUSE_HIST>
__launch_bounds__(128, 4)
__global__ void rad_qsa_score_wmma_i8_k(
    const int8_t* __restrict__ q_q,
    const float* __restrict__ q_s,
    const int8_t* __restrict__ kp_q,
    const float* __restrict__ kp_s,
    uint16_t* __restrict__ scores,
    uint32_t* __restrict__ g_hist,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_total, int t_off, int sb_cur,
    int kpool, int top_k_blocks, int is_tree, int score_stride, int n_splits
) {
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int nv_max = (is_tree ? pos0 : (pos0 + b_total)) / kpool;
    if (nv_max <= top_k_blocks) return;

    int qblk = blockIdx.x * 16;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int t_sub = qblk + wid * 4 + (col >> 2);
    int ih = col & 3;
    int t_glob = t_off + t_sub;
    bool vq = (t_sub < sb_cur);
    int nv_t = vq ? ((is_tree ? pos0 : (pos0 + t_glob + 1)) / kpool) : 0;

    int chunk = (nv_max + n_splits - 1) / n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv_max, s_beg + chunk);
    if (s_beg >= s_end) return;

#if RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    wmma_i4_v q_reg[8];
#else
    wmma_i2_v q_reg[8];
#endif
    float qs_val = 0.0f;
    if (vq) {
        size_t qh_idx = (size_t)t_glob * 4u + (size_t)ih;
        qs_val = q_s[qh_idx];
        const int8_t* qh = q_q + qh_idx * 128u;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
            uint4 qv = *reinterpret_cast<const uint4*>(qh + db * 16);
            q_reg[db] = *reinterpret_cast<const wmma_i4_v*>(&qv);
#else
            uint2 qv = *reinterpret_cast<const uint2*>(qh + db * 16 + half * 8);
            q_reg[db] = *reinterpret_cast<const wmma_i2_v*>(&qv);
#endif
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
            q_reg[db] = {0, 0, 0, 0};
#else
            q_reg[db][0] = 0; q_reg[db][1] = 0;
#endif
        }
    }

    __shared__ __align__(16) int8_t sm_k[16][144];
    __shared__ float sm_ks[16];
    __shared__ uint32_t sm_h[FUSE_HIST ? (16 * 256) : 1];
    if constexpr (FUSE_HIST) {
        for (int idx = tid; idx < 16 * 256; idx += 128) {
            sm_h[idx] = 0u;
        }
        __syncthreads();
    }
    int load_tk = tid >> 3;
    int load_d16 = (tid & 7) * 16;

    uint4 pk = make_uint4(0u, 0u, 0u, 0u);
    {
        int n0 = min(16, s_end - s_beg);
        if (load_tk < n0) pk = *reinterpret_cast<const uint4*>(kp_q + (size_t)(s_beg + load_tk) * 128u + load_d16);
    }

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        *reinterpret_cast<uint4*>(&sm_k[load_tk][load_d16]) = pk;
        if (tid < 16) sm_ks[tid] = (tid < n_kv) ? kp_s[k_base + tid] : 0.0f;
        __syncthreads();

        int nxt = k_base + 16;
        if (nxt < s_end) {
            int n_nxt = min(16, s_end - nxt);
            pk = (load_tk < n_nxt) ? *reinterpret_cast<const uint4*>(kp_q + (size_t)(nxt + load_tk) * 128u + load_d16) : make_uint4(0u, 0u, 0u, 0u);
        }

        wmma_i8_v s_i = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
            uint4 kv4 = *reinterpret_cast<const uint4*>(&sm_k[src_a][db * 16]);
            s_i = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(*reinterpret_cast<const wmma_i4_v*>(&kv4), q_reg[db], s_i);
#else
            uint2 kv2 = *reinterpret_cast<const uint2*>(&sm_k[col][db * 16 + half * 8]);
            s_i = rad_wmma_i32_16x16x16_iu8(true, *reinterpret_cast<const wmma_i2_v*>(&kv2), true, q_reg[db], s_i, false);
#endif
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float r = fmaxf(0.0f, (float)s_i[i] * qs_val);
            r += __shfl_xor(r, 1, 32);
            r += __shfl_xor(r, 2, 32);
            int tk = half * 8 + i;
            if (vq && ih == 0 && tk < n_kv) {
                int blk = k_base + tk;
                if (blk < nv_t) {
                    uint16_t u16 = qsa_f32_to_u16_nonneg(r * sm_ks[tk]);
                    scores[(size_t)t_sub * (size_t)score_stride + (size_t)blk] = u16;
                    if constexpr (FUSE_HIST) {
                        atomicAdd(&sm_h[(t_sub << 8) + (u16 >> 7)], 1u);
                    }
                }
            }
        }
        __syncthreads();
    }
    if constexpr (FUSE_HIST) {
        for (int idx = tid; idx < sb_cur * 256; idx += 128) {
            uint32_t c = sm_h[idx];
            if (c) atomicAdd(&g_hist[idx], c);
        }
    }
}

__global__ void rad_qsa_hist_thr_k(
    uint32_t* __restrict__ g_hist,
    uint32_t* __restrict__ g_meta,
    int* __restrict__ out_n_sel,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int kpool, int top_k_blocks, int is_tree
) {
    int t = blockIdx.x;
    int lane = threadIdx.x;
    if (t >= b_cnt) return;
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int nv = (is_tree ? pos0 : (pos0 + t + 1)) / kpool;
    uint32_t* h = g_hist + (size_t)t * 256u;
    if (nv <= top_k_blocks) {
        if (lane == 0) {
            out_n_sel[t] = -1;
            g_meta[t * 8 + 0] = 256u;
        }
        return;
    }
    __shared__ uint32_t sm_c[256];
    for (int i = lane; i < 256; i += 32) {
        sm_c[i] = h[i];
        h[i] = 0u;
    }
    __syncwarp();
    if (lane == 0) {
        uint32_t acc = 0u;
        uint32_t thr = 0u;
        for (int k = 255; k >= 0; --k) {
            uint32_t c = sm_c[k];
            if (acc + c >= (uint32_t)top_k_blocks) {
                thr = (uint32_t)k;
                break;
            }
            acc += c;
        }
        g_meta[t * 8 + 0] = thr;
        g_meta[t * 8 + 1] = acc;
        g_meta[t * 8 + 2] = 0u;
        g_meta[t * 8 + 3] = 0u;
    }
}

__launch_bounds__(256, 4)
__global__ void rad_qsa_filter_par_k(
    const uint16_t* __restrict__ scores,
    uint32_t* __restrict__ g_meta,
    uint32_t* __restrict__ g_cand,
    int* __restrict__ out_top_blocks,
    const int* __restrict__ d_pos0,
    int pos0_imm, int kpool, int top_k_blocks, int is_tree, int score_stride, int n_splits
) {
    int t = blockIdx.x;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    uint32_t thr1 = g_meta[t * 8 + 0];
    if (thr1 >= 256u) return;

    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int nv = (is_tree ? pos0 : (pos0 + t + 1)) / kpool;
    int chunk = (nv + n_splits - 1) / n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv, s_beg + chunk);
    if (s_beg >= s_end) return;

    const uint16_t* sc = scores + (size_t)t * (size_t)score_stride;
    int* dst = out_top_blocks + (size_t)t * (size_t)top_k_blocks;
    uint32_t* cdst = g_cand + (size_t)t * (size_t)score_stride;

    int v_beg = (s_beg + 7) & ~7;
    int head_end = min(v_beg, s_end);
    for (int blk = s_beg + tid; blk < head_end; blk += 256) {
        uint16_t u16 = sc[blk];
        uint32_t k1 = u16 >> 7;
        if (k1 > thr1) {
            uint32_t p = atomicAdd(&g_meta[t * 8 + 2], 1u);
            if (p < (uint32_t)top_k_blocks) dst[p] = blk;
        } else if (k1 == thr1) {
            uint32_t cp = atomicAdd(&g_meta[t * 8 + 3], 1u);
            if (cp < (uint32_t)score_stride) cdst[cp] = (((uint32_t)(u16 & 127u)) << 24) | (uint32_t)blk;
        }
    }
    int v_end = s_end & ~7;
    for (int blk = v_beg + tid * 8; blk < v_end; blk += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(sc + blk);
        const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint16_t u16 = u[j];
            uint32_t k1 = u16 >> 7;
            if (k1 > thr1) {
                uint32_t p = atomicAdd(&g_meta[t * 8 + 2], 1u);
                if (p < (uint32_t)top_k_blocks) dst[p] = blk + j;
            } else if (k1 == thr1) {
                uint32_t cp = atomicAdd(&g_meta[t * 8 + 3], 1u);
                if (cp < (uint32_t)score_stride) cdst[cp] = (((uint32_t)(u16 & 127u)) << 24) | (uint32_t)(blk + j);
            }
        }
    }
    int tail_beg = max(v_beg, v_end);
    for (int blk = tail_beg + tid; blk < s_end; blk += 256) {
        uint16_t u16 = sc[blk];
        uint32_t k1 = u16 >> 7;
        if (k1 > thr1) {
            uint32_t p = atomicAdd(&g_meta[t * 8 + 2], 1u);
            if (p < (uint32_t)top_k_blocks) dst[p] = blk;
        } else if (k1 == thr1) {
            uint32_t cp = atomicAdd(&g_meta[t * 8 + 3], 1u);
            if (cp < (uint32_t)score_stride) cdst[cp] = (((uint32_t)(u16 & 127u)) << 24) | (uint32_t)blk;
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rad_qsa_cand_finish_k(
    const uint32_t* __restrict__ g_cand,
    uint32_t* __restrict__ g_meta,
    int* __restrict__ out_top_blocks,
    int* __restrict__ out_n_sel,
    int b_cnt, int top_k_blocks, int score_stride
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    if (t >= b_cnt) return;
    if (g_meta[t * 8 + 0] >= 256u) return;

    uint32_t cur_cnt = g_meta[t * 8 + 2];
    uint32_t cand_cnt = g_meta[t * 8 + 3];
    if (cand_cnt > (uint32_t)score_stride) cand_cnt = (uint32_t)score_stride;

    if (cur_cnt < (uint32_t)top_k_blocks) {
        uint32_t rem = (uint32_t)top_k_blocks - cur_cnt;
        const uint32_t* csrc = g_cand + (size_t)t * (size_t)score_stride;
        int* dst = out_top_blocks + (size_t)t * (size_t)top_k_blocks;

        __shared__ uint32_t sm_h[128];
        __shared__ uint32_t sm_m[4];
        if (tid < 128) sm_h[tid] = 0u;
        if (tid < 4) sm_m[tid] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < cand_cnt; i += 256u) {
            uint32_t k2 = csrc[i] >> 24;
            atomicAdd(&sm_h[k2], 1u);
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t thr2 = 0u;
            for (int k = 127; k >= 0; --k) {
                uint32_t c = sm_h[k];
                if (acc + c >= rem) { thr2 = (uint32_t)k; break; }
                acc += c;
            }
            sm_m[0] = thr2;
            sm_m[1] = cur_cnt;
        }
        __syncthreads();

        uint32_t thr2 = sm_m[0];
        for (uint32_t i = tid; i < cand_cnt; i += 256u) {
            uint32_t pack = csrc[i];
            if ((pack >> 24) > thr2) {
                uint32_t p = atomicAdd(&sm_m[1], 1u);
                if (p < (uint32_t)top_k_blocks) dst[p] = (int)(pack & 0xFFFFFFu);
            }
        }
        __syncthreads();

        if (sm_m[1] < (uint32_t)top_k_blocks) {
            for (uint32_t i = tid; i < cand_cnt; i += 256u) {
                if (sm_m[1] >= (uint32_t)top_k_blocks) break;
                uint32_t pack = csrc[i];
                if ((pack >> 24) == thr2) {
                    uint32_t p = atomicAdd(&sm_m[1], 1u);
                    if (p < (uint32_t)top_k_blocks) dst[p] = (int)(pack & 0xFFFFFFu);
                }
            }
        }
    }
    if (tid == 0) out_n_sel[t] = top_k_blocks;
}

__launch_bounds__(256, 4)
__global__ void rad_qsa_radix_top_f16_k(
    const uint16_t* __restrict__ scores,
    int* __restrict__ out_top_blocks,
    int* __restrict__ out_n_sel,
    const int* __restrict__ d_pos0,
    int pos0_imm, int t_off, int sb_cur,
    int kpool, int top_k_blocks, int is_tree, int score_stride
) {
    int t_sub = blockIdx.x;
    if (t_sub >= sb_cur) return;
    int t_glob = t_off + t_sub;
    int tid = threadIdx.x;

    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int nv = (is_tree ? pos0 : (pos0 + t_glob + 1)) / kpool;
    if (nv <= top_k_blocks) {
        if (tid == 0) out_n_sel[t_glob] = -1;
        return;
    }

    const uint16_t* sc = scores + (size_t)t_sub * (size_t)score_stride;
    int* dst = out_top_blocks + (size_t)t_glob * (size_t)top_k_blocks;

    __shared__ uint32_t sm_h[256];
    __shared__ uint32_t sm_meta[5];
    __shared__ uint32_t sm_cand[2048];

    sm_h[tid] = 0u;
    if (tid < 5) sm_meta[tid] = 0u;
    __syncthreads();

    int nv8 = nv & ~7;
    for (int b = tid * 8; b < nv8; b += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(sc + b);
        const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) atomicAdd(&sm_h[u[j] >> 7], 1u);
    }
    for (int b = nv8 + tid; b < nv; b += 256) {
        atomicAdd(&sm_h[sc[b] >> 7], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t thr = 0u;
        for (int k = 255; k >= 0; --k) {
            uint32_t c = sm_h[k];
            if (acc + c >= (uint32_t)top_k_blocks) { thr = (uint32_t)k; break; }
            acc += c;
        }
        sm_meta[0] = thr;
        sm_meta[1] = acc;
        sm_meta[2] = 0u;
        sm_meta[4] = 0u;
    }
    __syncthreads();

    uint32_t thr1 = sm_meta[0];
    uint32_t gt1 = sm_meta[1];
    sm_h[tid] = 0u;
    __syncthreads();

    for (int b = tid * 8; b < nv8; b += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(sc + b);
        const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint16_t u16 = u[j];
            uint32_t k1 = u16 >> 7;
            if (k1 > thr1) {
                uint32_t p = atomicAdd(&sm_meta[2], 1u);
                if (p < (uint32_t)top_k_blocks) dst[p] = b + j;
            } else if (k1 == thr1) {
                uint32_t k2 = u16 & 127u;
                atomicAdd(&sm_h[k2], 1u);
                uint32_t ci = atomicAdd(&sm_meta[4], 1u);
                if (ci < 2048u) sm_cand[ci] = (k2 << 24) | (uint32_t)(b + j);
            }
        }
    }
    for (int b = nv8 + tid; b < nv; b += 256) {
        uint16_t u = sc[b];
        uint32_t k1 = u >> 7;
        if (k1 > thr1) {
            uint32_t p = atomicAdd(&sm_meta[2], 1u);
            if (p < (uint32_t)top_k_blocks) dst[p] = b;
        } else if (k1 == thr1) {
            uint32_t k2 = u & 127u;
            atomicAdd(&sm_h[k2], 1u);
            uint32_t ci = atomicAdd(&sm_meta[4], 1u);
            if (ci < 2048u) sm_cand[ci] = (k2 << 24) | (uint32_t)b;
        }
    }
    __syncthreads();

    if (gt1 < (uint32_t)top_k_blocks) {
        uint32_t rem = (uint32_t)top_k_blocks - sm_meta[2];
        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t thr2 = 0u;
            for (int k = 127; k >= 0; --k) {
                uint32_t c = sm_h[k];
                if (acc + c >= rem) { thr2 = (uint32_t)k; break; }
                acc += c;
            }
            sm_meta[3] = thr2;
        }
        __syncthreads();

        uint32_t thr2 = sm_meta[3];
        uint32_t n_cand = sm_meta[4];
        if (n_cand <= 2048u) {
            for (uint32_t i = tid; i < n_cand; i += 256u) {
                uint32_t pack = sm_cand[i];
                if ((pack >> 24) > thr2) {
                    uint32_t p = atomicAdd(&sm_meta[2], 1u);
                    if (p < (uint32_t)top_k_blocks) dst[p] = (int)(pack & 0xFFFFFFu);
                }
            }
            __syncthreads();
            if (sm_meta[2] < (uint32_t)top_k_blocks) {
                for (uint32_t i = tid; i < n_cand; i += 256u) {
                    if (sm_meta[2] >= (uint32_t)top_k_blocks) break;
                    uint32_t pack = sm_cand[i];
                    if ((pack >> 24) == thr2) {
                        uint32_t p = atomicAdd(&sm_meta[2], 1u);
                        if (p < (uint32_t)top_k_blocks) dst[p] = (int)(pack & 0xFFFFFFu);
                    }
                }
            }
        } else {
            for (int b = tid * 8; b < nv8; b += 256 * 8) {
                uint4 v = *reinterpret_cast<const uint4*>(sc + b);
                const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if ((uint32_t)(u[j] >> 7) == thr1 && (uint32_t)(u[j] & 127u) > thr2) {
                        uint32_t p = atomicAdd(&sm_meta[2], 1u);
                        if (p < (uint32_t)top_k_blocks) dst[p] = b + j;
                    }
                }
            }
            for (int b = nv8 + tid; b < nv; b += 256) {
                uint16_t u = sc[b];
                if ((uint32_t)(u >> 7) == thr1 && (uint32_t)(u & 127u) > thr2) {
                    uint32_t p = atomicAdd(&sm_meta[2], 1u);
                    if (p < (uint32_t)top_k_blocks) dst[p] = b;
                }
            }
            __syncthreads();
            if (sm_meta[2] < (uint32_t)top_k_blocks) {
                for (int b = tid; b < nv; b += 256) {
                    if (sm_meta[2] >= (uint32_t)top_k_blocks) break;
                    uint16_t u = sc[b];
                    if ((uint32_t)(u >> 7) == thr1 && (uint32_t)(u & 127u) == thr2) {
                        uint32_t p = atomicAdd(&sm_meta[2], 1u);
                        if (p < (uint32_t)top_k_blocks) dst[p] = b;
                    }
                }
            }
        }
    }
    if (tid == 0) out_n_sel[t_glob] = top_k_blocks;
}

__launch_bounds__(256, 2)
__global__ void rad_qsa_group_union8_k(
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    uint32_t* __restrict__ out_union,
    int* __restrict__ out_union_cnt,
    int b_cnt, int top_k_blocks
) {
    int grp = blockIdx.x;
    int t0 = grp * 8;
    int ng = min(8, b_cnt - t0);
    int tid = threadIdx.x;
    if (ng <= 0) return;

    __shared__ uint32_t sm_ht[8192];
    __shared__ uint32_t sm_cnt;
    __shared__ int sm_any_dense;

    if (tid == 0) {
        sm_cnt = 0u;
        sm_any_dense = 0;
        for (int g = 0; g < ng; ++g) {
            if (n_sel[t0 + g] <= 0) sm_any_dense = 1;
        }
    }
    __syncthreads();
    if (sm_any_dense) {
        if (tid == 0) out_union_cnt[grp] = -1;
        return;
    }

    for (int i = tid; i < 8192; i += 256) sm_ht[i] = 0xFFFFFFFFu;
    __syncthreads();

    int total = ng * top_k_blocks;
    for (int idx = tid; idx < total; idx += 256) {
        int g = idx / top_k_blocks;
        int k = idx - g * top_k_blocks;
        uint32_t blk = (uint32_t)top_blocks[(size_t)(t0 + g) * (size_t)top_k_blocks + (size_t)k];
        uint32_t key_hi = blk << 8;
        uint32_t bit = 1u << (uint32_t)g;
        uint32_t slot = (blk * 2654435761u) & 8191u;
        for (int step = 0; step < 8192; ++step) {
            uint32_t cur = sm_ht[slot];
            if ((cur & 0xFFFFFF00u) == key_hi) {
                atomicOr(&sm_ht[slot], bit);
                break;
            }
            if (cur == 0xFFFFFFFFu) {
                uint32_t prev = atomicCAS(&sm_ht[slot], 0xFFFFFFFFu, key_hi | bit);
                if (prev == 0xFFFFFFFFu) break;
                if ((prev & 0xFFFFFF00u) == key_hi) {
                    atomicOr(&sm_ht[slot], bit);
                    break;
                }
            }
            slot = (slot + 1u) & 8191u;
        }
    }
    __syncthreads();

    uint32_t* dst = out_union + (size_t)grp * 4096u;
    for (int i = tid; i < 8192; i += 256) {
        uint32_t v = sm_ht[i];
        if (v != 0xFFFFFFFFu) {
            uint32_t p = atomicAdd(&sm_cnt, 1u);
            if (p < 4096u) dst[p] = v;
        }
    }
    __syncthreads();
    if (tid == 0) out_union_cnt[grp] = (int)(sm_cnt < 4096u ? sm_cnt : 4096u);
}

template <bool SPLIT_K>
__launch_bounds__(256, 2)
__global__ void rad_qsa_gqa_f16_union8_dh256_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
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
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    uint64_t anc = (vq && is_tree && d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;

    int stride_q = n_head * 256;
    int stride_kv = n_head_kv * 256;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : QSA_LOG2E);
#if RAD_ROCM_IS_GFX12
    float q_post = q_scale;
    wmma_i2_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db][0] = rad_pack4_fp8(
                fminf(fmaxf(qv0.x, -448.0f), 448.0f),
                fminf(fmaxf(qv0.y, -448.0f), 448.0f),
                fminf(fmaxf(qv0.z, -448.0f), 448.0f),
                fminf(fmaxf(qv0.w, -448.0f), 448.0f));
            q_reg[db][1] = rad_pack4_fp8(
                fminf(fmaxf(qv1.x, -448.0f), 448.0f),
                fminf(fmaxf(qv1.y, -448.0f), 448.0f),
                fminf(fmaxf(qv1.z, -448.0f), 448.0f),
                fminf(fmaxf(qv1.w, -448.0f), 448.0f));
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) { q_reg[db][0] = 0; q_reg[db][1] = 0; }
    }
#elif RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    wmma_h16_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16) >> 2;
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
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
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
    __shared__ uint8_t sm_k[16][264];
    __shared__ uint8_t sm_vt[256][20];
#else
    __shared__ _Float16 sm_k[16][264];
    __shared__ _Float16 sm_vt[256][24];
#endif
    __shared__ float sm_s[4][2][16][18];
    __shared__ int sm_tpos[16];
    __shared__ uint8_t sm_tmask[16];
    __shared__ uint32_t sm_vneed;

    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);
    int load_tk0 = tid >> 5;
    int load_d8 = (tid & 31) * 8;
    int load_tk1 = load_tk0 + 8;

#if RAD_ROCM_IS_GFX12
    auto store_k8 = [&](int tk, const uint4& pk) {
        const _Float16* hp = reinterpret_cast<const _Float16*>(&pk);
        wmma_i2_v fp8_2;
        fp8_2[0] = rad_pack4_fp8((float)hp[0], (float)hp[1], (float)hp[2], (float)hp[3]);
        fp8_2[1] = rad_pack4_fp8((float)hp[4], (float)hp[5], (float)hp[6], (float)hp[7]);
        *reinterpret_cast<wmma_i2_v*>(&sm_k[tk][load_d8]) = fp8_2;
    };
#endif

    auto process_tile = [&](int n_kv, bool check_mask) {
        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX12
                int dbase = d_off + db * 16 + half * 8;
                wmma_i2_v kv2 = *reinterpret_cast<const wmma_i2_v*>(&sm_k[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_fp8(kv2, q_reg[db], s_v);
#elif RAD_ROCM_IS_GFX11
                wmma_h16_v kv16 = rad_gfx11_load_h16(&sm_k[src_a][d_off + db * 16]);
                s_v = rad_wmma_f32_16x16x16_f16_gfx11(kv16, q_reg[db], s_v);
#else
                int dbase = d_off + db * 16 + half * 8;
                uint4 kv4 = *reinterpret_cast<const uint4*>(&sm_k[col][dbase]);
                s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&kv4), q_reg[db], s_v);
#endif
            }
#if RAD_ROCM_IS_GFX12
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_s[qw][dw][col][half * 8 + i] = s_v[i] * q_post;
#else
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_s[qw][dw][col][half * 8 + i] = s_v[i];
#endif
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
#if RAD_ROCM_IS_GFX12
                    float sc = s_v[i] * q_post + sm_s[qw][dw ^ 1][col][tk];
#else
                    float sc = s_v[i] + sm_s[qw][dw ^ 1][col][tk];
#endif
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * QSA_LOG2E;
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
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_new - 24.0f));
        if (lane_need) {
            float thr = m_new - 24.0f;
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

#if RAD_ROCM_IS_GFX12
        if (load_tk0 < n_kv && ((vneed >> load_tk0) & 1u) && sm_tpos[load_tk0] >= 0) {
            uint4 vv0 = *reinterpret_cast<const uint4*>(vc_f + (size_t)sm_tpos[load_tk0] * stride_kv + (size_t)kh * 256u + load_d8);
            const _Float16* vp0 = reinterpret_cast<const _Float16*>(&vv0);
            uint32_t p0 = (uint32_t)rad_pack4_fp8((float)vp0[0], (float)vp0[1], (float)vp0[2], (float)vp0[3]);
            uint32_t p1 = (uint32_t)rad_pack4_fp8((float)vp0[4], (float)vp0[5], (float)vp0[6], (float)vp0[7]);
            sm_vt[load_d8 + 0][load_tk0] = (uint8_t)(p0 & 0xFFu); sm_vt[load_d8 + 1][load_tk0] = (uint8_t)((p0 >> 8) & 0xFFu);
            sm_vt[load_d8 + 2][load_tk0] = (uint8_t)((p0 >> 16) & 0xFFu); sm_vt[load_d8 + 3][load_tk0] = (uint8_t)(p0 >> 24);
            sm_vt[load_d8 + 4][load_tk0] = (uint8_t)(p1 & 0xFFu); sm_vt[load_d8 + 5][load_tk0] = (uint8_t)((p1 >> 8) & 0xFFu);
            sm_vt[load_d8 + 6][load_tk0] = (uint8_t)((p1 >> 16) & 0xFFu); sm_vt[load_d8 + 7][load_tk0] = (uint8_t)(p1 >> 24);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk0] = 0u;
        }
        if (load_tk1 < n_kv && ((vneed >> load_tk1) & 1u) && sm_tpos[load_tk1] >= 0) {
            uint4 vv1 = *reinterpret_cast<const uint4*>(vc_f + (size_t)sm_tpos[load_tk1] * stride_kv + (size_t)kh * 256u + load_d8);
            const _Float16* vp1 = reinterpret_cast<const _Float16*>(&vv1);
            uint32_t p0 = (uint32_t)rad_pack4_fp8((float)vp1[0], (float)vp1[1], (float)vp1[2], (float)vp1[3]);
            uint32_t p1 = (uint32_t)rad_pack4_fp8((float)vp1[4], (float)vp1[5], (float)vp1[6], (float)vp1[7]);
            sm_vt[load_d8 + 0][load_tk1] = (uint8_t)(p0 & 0xFFu); sm_vt[load_d8 + 1][load_tk1] = (uint8_t)((p0 >> 8) & 0xFFu);
            sm_vt[load_d8 + 2][load_tk1] = (uint8_t)((p0 >> 16) & 0xFFu); sm_vt[load_d8 + 3][load_tk1] = (uint8_t)(p0 >> 24);
            sm_vt[load_d8 + 4][load_tk1] = (uint8_t)(p1 & 0xFFu); sm_vt[load_d8 + 5][load_tk1] = (uint8_t)((p1 >> 8) & 0xFFu);
            sm_vt[load_d8 + 6][load_tk1] = (uint8_t)((p1 >> 16) & 0xFFu); sm_vt[load_d8 + 7][load_tk1] = (uint8_t)(p1 >> 24);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk1] = 0u;
        }
#else
        if (load_tk0 < n_kv && ((vneed >> load_tk0) & 1u) && sm_tpos[load_tk0] >= 0) {
            uint4 vv0 = *reinterpret_cast<const uint4*>(vc_f + (size_t)sm_tpos[load_tk0] * stride_kv + (size_t)kh * 256u + load_d8);
            const _Float16* vp0 = reinterpret_cast<const _Float16*>(&vv0);
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk0] = vp0[j];
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk0] = (_Float16)0.0f;
        }
        if (load_tk1 < n_kv && ((vneed >> load_tk1) & 1u) && sm_tpos[load_tk1] >= 0) {
            uint4 vv1 = *reinterpret_cast<const uint4*>(vc_f + (size_t)sm_tpos[load_tk1] * stride_kv + (size_t)kh * 256u + load_d8);
            const _Float16* vp1 = reinterpret_cast<const _Float16*>(&vv1);
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk1] = vp1[j];
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[load_d8 + j][load_tk1] = (_Float16)0.0f;
        }
#endif
        __syncthreads();

        if (tmask != 0u) {
            bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
            float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
#if RAD_ROCM_IS_GFX12
            float p_arr[8];
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                float p = (lane_need && ((vneed >> tk) & 1u) && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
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
                int tk = half * 8 + i;
                float p = (lane_need && ((vneed >> tk) & 1u) && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
#endif
            if (lane_need) {
                l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
                m_q = m_new;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
                }
            }
#if RAD_ROCM_IS_GFX11
            wmma_h16_v p_reg16 = rad_gfx11_pack_h16_from_half8(p_reg, half);
#endif
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX12
                int d_row = d_off + db * 16 + col;
                wmma_i2_v vt2 = *reinterpret_cast<const wmma_i2_v*>(&sm_vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_fp8(vt2, p_reg, o_acc[db]);
#elif RAD_ROCM_IS_GFX11
                int d_row = d_off + db * 16 + src_a;
                wmma_h16_v vt16 = rad_gfx11_load_h16(&sm_vt[d_row][0]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16_gfx11(vt16, p_reg16, o_acc[db]);
#else
                int d_row = d_off + db * 16 + col;
                uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
#endif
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
            uint4 pk0 = (load_tk0 < n_kv) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(k_base + load_tk0) * stride_kv + (size_t)kh * 256u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
            uint4 pk1 = (load_tk1 < n_kv) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(k_base + load_tk1) * stride_kv + (size_t)kh * 256u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
#if RAD_ROCM_IS_GFX12
            store_k8(load_tk0, pk0);
            store_k8(load_tk1, pk1);
#else
            *reinterpret_cast<uint4*>(&sm_k[load_tk0][load_d8]) = pk0;
            *reinterpret_cast<uint4*>(&sm_k[load_tk1][load_d8]) = pk1;
#endif
            __syncthreads();
            process_tile(n_kv, false);
        }
    } else {
        const uint32_t* usrc = grp_union + (size_t)grp * 4096u;
        int blk_chunk = SPLIT_K ? ((ucnt + n_splits - 1) / n_splits) : ucnt;
        int b_beg = SPLIT_K ? (sp * blk_chunk) : 0;
        int b_end = SPLIT_K ? min(ucnt, b_beg + blk_chunk) : ucnt;
        int step_blks = 16 / kpool;
        int bl0 = load_tk0 / kpool, sub0 = load_tk0 % kpool;
        int bl1 = load_tk1 / kpool, sub1 = load_tk1 % kpool;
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
            uint4 pk0 = (bl0 < nb) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)((usrc[bi + bl0] >> 8) * (uint32_t)kpool + (uint32_t)sub0) * stride_kv + (size_t)kh * 256u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
            uint4 pk1 = (bl1 < nb) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)((usrc[bi + bl1] >> 8) * (uint32_t)kpool + (uint32_t)sub1) * stride_kv + (size_t)kh * 256u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
#if RAD_ROCM_IS_GFX12
            store_k8(load_tk0, pk0);
            store_k8(load_tk1, pk1);
#else
            *reinterpret_cast<uint4*>(&sm_k[load_tk0][load_d8]) = pk0;
            *reinterpret_cast<uint4*>(&sm_k[load_tk1][load_d8]) = pk1;
#endif
            __syncthreads();
            process_tile(n_kv, true);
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
                uint4 pk0 = (load_tk0 < n_kv) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(k_base + load_tk0) * stride_kv + (size_t)kh * 256u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
                uint4 pk1 = (load_tk1 < n_kv) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(k_base + load_tk1) * stride_kv + (size_t)kh * 256u + load_d8) : make_uint4(0u, 0u, 0u, 0u);
#if RAD_ROCM_IS_GFX12
                store_k8(load_tk0, pk0);
                store_k8(load_tk1, pk1);
#else
                *reinterpret_cast<uint4*>(&sm_k[load_tk0][load_d8]) = pk0;
                *reinterpret_cast<uint4*>(&sm_k[load_tk1][load_d8]) = pk1;
#endif
                __syncthreads();
                process_tile(n_kv, true);
            }
        }
    }

#if RAD_ROCM_IS_GFX12
    const float o_unscale = 0.00390625f;
#else
    const float o_unscale = 1.0f;
#endif
    if (vq) {
        if (SPLIT_K) {
            size_t sidx = ((size_t)q_idx * n_head + h) * (size_t)n_splits + (size_t)sp;
            if (dw == 0 && half == 0) {
                sk_m[sidx] = m_q;
                sk_l[sidx] = l_q;
            }
            if (l_q > 0.0f) {
                float* op = sk_o + sidx * 256u + (size_t)d_off;
#pragma unroll
                for (int db = 0; db < 8; ++db) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) op[db * 16 + half * 8 + i] = o_acc[db][i] * o_unscale;
                }
            }
        } else {
            float inv_l = (l_q > 0.0f) ? (o_unscale / l_q) : 0.0f;
            float* op = out + (size_t)q_idx * stride_q + (size_t)h * 256u + (size_t)d_off;
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int i = 0; i < 8; ++i) op[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
            }
        }
    }
}

__launch_bounds__(128, 4)
__global__ void rad_qsa_gqa_f16_b1_dh256_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    const int* __restrict__ d_pos0,
    int pos0_imm, int n_head, int n_head_kv, int max_ctx,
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
    if (end_tok > max_ctx) end_tok = max_ctx;
    int nv_t = end_tok / kpool;
    int nsel = n_sel[0];
    bool use_sparse = (nsel > 0);

    int d_off = wid * 64;
    int stride_kv = n_head_kv * 256;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : QSA_LOG2E);
#if RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    wmma_h16_v q_reg[4];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(Q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int d4 = (d_off + db * 16) >> 2;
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
        for (int db = 0; db < 4; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#else
    wmma_h8_v q_reg[4];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(Q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 4; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#endif

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ union {
        _Float16 km[16][264];
        _Float16 vt[256][24];
    } sm_kv;
    __shared__ float sm_s[4][16][18];
    __shared__ int sm_tpos[16];
    __shared__ uint32_t sm_vneed;

    const _Float16* kc_f = reinterpret_cast<const _Float16*>(K_cache);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(V_cache);
    int d8 = lane * 8;

    auto process_tile = [&](int n_kv) {
        __syncthreads();
        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 4; ++db) {
#if RAD_ROCM_IS_GFX11
            wmma_h16_v kv16 = rad_gfx11_load_h16(&sm_kv.km[src_a][d_off + db * 16]);
            s_v = rad_wmma_f32_16x16x16_f16_gfx11(kv16, q_reg[db], s_v);
#else
            int dbase = d_off + db * 16 + half * 8;
            uint4 kv4 = *reinterpret_cast<const uint4*>(&sm_kv.km[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&kv4), q_reg[db], s_v);
#endif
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
            if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * QSA_LOG2E;
            sc_arr[i] = sc;
            local_max = fmaxf(local_max, sc);
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        if (vq && tile_max > -1e29f && tile_max >= m_new - 24.0f) {
            float thr = m_new - 24.0f;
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
        if (vneed != 0u) {
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0 && ((vneed >> tk) & 1u)) {
                    uint4 vv = *reinterpret_cast<const uint4*>(vc_f + (size_t)ks * stride_kv + (size_t)kh * 256u + d8);
                    const _Float16* vp = reinterpret_cast<const _Float16*>(&vv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) sm_kv.vt[d8 + j][tk] = vp[j];
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) sm_kv.vt[d8 + j][tk] = (_Float16)0.0f;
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
#if RAD_ROCM_IS_GFX11
            wmma_h16_v p_reg16 = rad_gfx11_pack_h16_from_half8(p_reg, half);
#endif
#pragma unroll
            for (int db = 0; db < 4; ++db) {
#if RAD_ROCM_IS_GFX11
                int d_row = d_off + db * 16 + src_a;
                wmma_h16_v vt16 = rad_gfx11_load_h16(&sm_kv.vt[d_row][0]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16_gfx11(vt16, p_reg16, o_acc[db]);
#else
                int d_row = d_off + db * 16 + col;
                uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_kv.vt[d_row][half * 8]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
#endif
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
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                uint4 kv = (tk < n_kv) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(k_base + tk) * stride_kv + (size_t)kh * 256u + d8) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_kv.km[tk][d8]) = kv;
            }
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
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                uint4 kv = (ks >= 0) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)ks * stride_kv + (size_t)kh * 256u + d8) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_kv.km[tk][d8]) = kv;
            }
            process_tile(n_kv);
        }
        if (sp == 0) {
            int tail_beg = nv_t * kpool;
            if (tail_beg < end_tok) {
                int n_kv = min(16, end_tok - tail_beg);
                if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (tail_beg + tid) : -1;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int tk = wid + sub * 4;
                    uint4 kv = (tk < n_kv) ? *reinterpret_cast<const uint4*>(kc_f + (size_t)(tail_beg + tk) * stride_kv + (size_t)kh * 256u + d8) : make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sm_kv.km[tk][d8]) = kv;
                }
                process_tile(n_kv);
            }
        }
    }

    if (vq) {
        size_t sidx = (size_t)h * (size_t)n_splits + (size_t)sp;
        if (wid == 0 && half == 0) {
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

__global__ void rad_qsa_gqa_reduce_dh256_k(
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    const float* __restrict__ sk_o,
    float* __restrict__ out,
    int n_head, int n_splits
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_head || tid >= 256) return;

    __shared__ float sm_m[64];
    __shared__ float sm_w[64];
    __shared__ float sm_inv;
    size_t base = ((size_t)t * n_head + h) * (size_t)n_splits;
    if (tid < 64) sm_m[tid] = (tid < n_splits) ? sk_m[base + tid] : -1e30f;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (tid < st) sm_m[tid] = fmaxf(sm_m[tid], sm_m[tid + st]);
        __syncthreads();
    }
    float mg = sm_m[0];
    if (tid < 64) {
        float ls = (tid < n_splits) ? sk_l[base + tid] : 0.0f;
        float mv = (tid < n_splits) ? sk_m[base + tid] : -1e30f;
        float w = (ls > 0.0f) ? exp2f(mv - mg) : 0.0f;
        sm_w[tid] = w;
        sm_m[tid] = ls * w;
    }
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) {
        if (tid < st) sm_m[tid] += sm_m[tid + st];
        __syncthreads();
    }
    if (tid == 0) sm_inv = (sm_m[0] > 0.0f) ? (1.0f / sm_m[0]) : 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float ws = sm_w[sp];
        if (ws > 0.0f) acc = fmaf(ws, sk_o[(base + sp) * 256u + tid], acc);
    }
    out[((size_t)t * n_head + h) * 256u + tid] = acc * sm_inv;
}


__global__ void rad_qsa_group_union2_k(
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    uint32_t* __restrict__ out_union,
    int* __restrict__ out_union_cnt,
    int b_cnt, int top_k_blocks
) {
    int grp = blockIdx.x;
    int t0 = grp * 2;
    if (t0 >= b_cnt) return;
    int ng = min(2, b_cnt - t0);
    int tid = threadIdx.x;

    __shared__ uint32_t sm_ht[2048];
    __shared__ uint32_t sm_cnt;
    __shared__ int sm_any_dense;

    if (tid == 0) {
        sm_cnt = 0u;
        sm_any_dense = 0;
        for (int g = 0; g < ng; ++g) {
            if (n_sel[t0 + g] <= 0) sm_any_dense = 1;
        }
    }
    __syncthreads();
    if (sm_any_dense) {
        if (tid == 0) out_union_cnt[grp] = -1;
        return;
    }

    for (int i = tid; i < 2048; i += 256) sm_ht[i] = 0xFFFFFFFFu;
    __syncthreads();

    int total = ng * top_k_blocks;
    for (int idx = tid; idx < total; idx += 256) {
        int g = idx / top_k_blocks;
        int k = idx - g * top_k_blocks;
        uint32_t blk = (uint32_t)top_blocks[(size_t)(t0 + g) * (size_t)top_k_blocks + (size_t)k];
        uint32_t key_hi = blk << 8;
        uint32_t bit = 1u << (uint32_t)g;
        uint32_t slot = blk & 2047u;
        for (int step = 0; step < 2048; ++step) {
            uint32_t cur = sm_ht[slot];
            if ((cur & 0xFFFFFF00u) == key_hi) {
                atomicOr(&sm_ht[slot], bit);
                break;
            }
            if (cur == 0xFFFFFFFFu) {
                uint32_t prev = atomicCAS(&sm_ht[slot], 0xFFFFFFFFu, key_hi | bit);
                if (prev == 0xFFFFFFFFu) break;
                if ((prev & 0xFFFFFF00u) == key_hi) {
                    atomicOr(&sm_ht[slot], bit);
                    break;
                }
            }
            slot = (slot + 1u) & 2047u;
        }
    }
    __syncthreads();

    uint32_t* dst = out_union + (size_t)grp * 1024u;
    for (int i = tid; i < 2048; i += 256) {
        uint32_t v = sm_ht[i];
        if (v != 0xFFFFFFFFu) {
            uint32_t p = atomicAdd(&sm_cnt, 1u);
            if (p < 1024u) dst[p] = v;
        }
    }
    __syncthreads();
    if (tid == 0) out_union_cnt[grp] = (int)(sm_cnt < 1024u ? sm_cnt : 1024u);
}

extern "C" int rad_qsa_build_union8(
    hipStream_t s, const int* top_blocks, const int* n_sel,
    int b, int top_k_blocks, const uint32_t** out_u, const int** out_ucnt
) {
    int n_grps = (b + 7) / 8;
    if (n_grps <= 0 || top_k_blocks > 512) return 1;
    uint32_t* u_ptr = nullptr;
    int* uc_ptr = nullptr;
    if (n_grps <= 16) {
        if (!qsa_ensure_cap_union(s)) return 1;
        u_ptr = g_qsa_cap_union;
        uc_ptr = g_qsa_cap_union_cnt;
    } else {
        if (!qsa_ensure_union(s, (size_t)n_grps)) return 1;
        u_ptr = g_qsa_union;
        uc_ptr = g_qsa_union_cnt;
    }
    rad_qsa_group_union8_k<<<dim3(n_grps), dim3(256), 0, s>>>(
        top_blocks, n_sel, u_ptr, uc_ptr, b, top_k_blocks);
    *out_u = u_ptr;
    *out_ucnt = uc_ptr;
    return 0;
}

__global__ void rad_qsa_group_union4_k(
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    uint32_t* __restrict__ out_union,
    int* __restrict__ out_union_cnt,
    int b_cnt, int top_k_blocks
) {
    int grp = blockIdx.x;
    int t0 = grp * 4;
    if (t0 >= b_cnt) return;
    int ng = min(4, b_cnt - t0);
    int tid = threadIdx.x;

    __shared__ uint32_t sm_ht[4096];
    __shared__ uint32_t sm_cnt;
    __shared__ int sm_any_dense;

    if (tid == 0) {
        sm_cnt = 0u;
        sm_any_dense = 0;
        for (int g = 0; g < ng; ++g) {
            if (n_sel[t0 + g] <= 0) sm_any_dense = 1;
        }
    }
    __syncthreads();
    if (sm_any_dense) {
        if (tid == 0) out_union_cnt[grp] = -1;
        return;
    }

    for (int i = tid; i < 4096; i += 256) sm_ht[i] = 0xFFFFFFFFu;
    __syncthreads();

    int total = ng * top_k_blocks;
    for (int idx = tid; idx < total; idx += 256) {
        int g = idx / top_k_blocks;
        int k = idx - g * top_k_blocks;
        uint32_t blk = (uint32_t)top_blocks[(size_t)(t0 + g) * (size_t)top_k_blocks + (size_t)k];
        uint32_t key_hi = blk << 8;
        uint32_t bit = 1u << (uint32_t)g;
        uint32_t slot = blk & 4095u;
        for (int step = 0; step < 4096; ++step) {
            uint32_t cur = sm_ht[slot];
            if ((cur & 0xFFFFFF00u) == key_hi) {
                atomicOr(&sm_ht[slot], bit);
                break;
            }
            if (cur == 0xFFFFFFFFu) {
                uint32_t prev = atomicCAS(&sm_ht[slot], 0xFFFFFFFFu, key_hi | bit);
                if (prev == 0xFFFFFFFFu) break;
                if ((prev & 0xFFFFFF00u) == key_hi) {
                    atomicOr(&sm_ht[slot], bit);
                    break;
                }
            }
            slot = (slot + 1u) & 4095u;
        }
    }
    __syncthreads();

    uint32_t* dst = out_union + (size_t)grp * 2048u;
    for (int i = tid; i < 4096; i += 256) {
        uint32_t v = sm_ht[i];
        if (v != 0xFFFFFFFFu) {
            uint32_t p = atomicAdd(&sm_cnt, 1u);
            if (p < 2048u) dst[p] = v;
        }
    }
    __syncthreads();
    if (tid == 0) out_union_cnt[grp] = (int)(sm_cnt < 2048u ? sm_cnt : 2048u);
}

extern "C" int rad_qsa_build_union4(
    hipStream_t s, const int* top_blocks, const int* n_sel,
    int b, int top_k_blocks, const uint32_t** out_u, const int** out_ucnt
) {
    int n_grps = (b + 3) / 4;
    int need_u8 = (n_grps + 1) / 2;
    if (n_grps <= 0 || top_k_blocks > 512 || !qsa_ensure_union(s, (size_t)need_u8)) return 1;
    rad_qsa_group_union4_k<<<dim3(n_grps), dim3(256), 0, s>>>(
        top_blocks, n_sel, g_qsa_union, g_qsa_union_cnt, b, top_k_blocks);
    *out_u = g_qsa_union;
    *out_ucnt = g_qsa_union_cnt;
    return 0;
}

extern "C" int rad_qsa_build_union2(
    hipStream_t s, const int* top_blocks, const int* n_sel,
    int b, int top_k_blocks, const uint32_t** out_u, const int** out_ucnt
) {
    int n_grps = (b + 1) / 2;
    int need_u8 = (n_grps + 3) / 4;
    if (n_grps <= 0 || top_k_blocks > 512 || !qsa_ensure_union(s, (size_t)need_u8)) return 1;
    rad_qsa_group_union2_k<<<dim3(n_grps), dim3(256), 0, s>>>(
        top_blocks, n_sel, g_qsa_union, g_qsa_union_cnt, b, top_k_blocks);
    *out_u = g_qsa_union;
    *out_ucnt = g_qsa_union_cnt;
    return 0;
}

extern "C" int rad_llm_qsa_prep(
    hipStream_t s, const float* q_idx, const float* k_raw_in,
    const float* q_norm_w, const float* k_norm_w,
    uint16_t* k_raw_cache, uint16_t* k_pool_cache, uint16_t* q_idx_f16,
    const int* d_pos, const int* d_kv_pos,
    int b, int n_idx_h, int idx_dim, int kpool, int rope_dim, int max_ctx,
    float rope_theta, float eps, int neox, float norm_offset
) {
    if (b <= 0 || idx_dim != 128 || n_idx_h != 4 || kpool < 2 || kpool > 16) return 1;
    int pool_cap = (max_ctx + kpool - 1) / kpool + 16;
    int max_pools = (pool_cap + 7) & ~7;
    int sb_lim = qsa_score_batch_for(max_pools);
    (void)qsa_ensure_scores(s, (size_t)sb_lim * (size_t)max_pools, (size_t)max_pools);
    (void)qsa_ensure_cap_union(s);
    (void)qsa_ensure_union(s, 512u);
    (void)qsa_ensure_splitk(s, 16384u, 16384u * 256u);
    int8_t* kp_q = reinterpret_cast<int8_t*>(k_pool_cache);
    float* kp_s = reinterpret_cast<float*>(kp_q + (size_t)pool_cap * 128u);
    int8_t* q_q = reinterpret_cast<int8_t*>(q_idx_f16);
    float* q_s = reinterpret_cast<float*>(q_q + (size_t)b * 512u);
    int inline_pool = (b == 1) ? 1 : 0;
    rad_qsa_store_and_q_k<<<dim3(n_idx_h + 1, b), dim3(32), 0, s>>>(
        q_idx, k_raw_in, q_norm_w, k_norm_w,
        reinterpret_cast<__half*>(k_raw_cache), kp_q, kp_s, q_q, q_s,
        d_pos, d_kv_pos, b, n_idx_h, idx_dim, kpool, rope_dim, max_ctx, rope_theta, eps, neox, norm_offset, inline_pool);
    if (!inline_pool) {
        rad_qsa_pool_blocks_k<<<dim3(b), dim3(32), 0, s>>>(
            reinterpret_cast<const __half*>(k_raw_cache), k_norm_w,
            kp_q, kp_s,
            d_pos, d_kv_pos, b, idx_dim, kpool, rope_dim, max_ctx, rope_theta, eps, neox, norm_offset);
    }
    return 0;
}

extern "C" int rad_llm_qsa_select_top(
    hipStream_t s, const uint16_t* q_idx_f16, const uint16_t* k_pool_cache,
    const int* d_pos0, int pos0_imm, int b, int n_idx_h, int idx_dim,
    int kpool, int top_k_blocks, int max_ctx, int is_tree,
    int* out_top_blocks, int* out_n_sel
) {
    if (b <= 0 || idx_dim != 128 || n_idx_h != 4 || kpool < 2 || top_k_blocks <= 0) return 1;
    int pool_cap = (max_ctx + kpool - 1) / kpool + 16;
    int max_pools = (pool_cap + 7) & ~7;
    int sb_lim = qsa_score_batch_for(max_pools);
    int sb_cap = (b < sb_lim) ? b : sb_lim;
    if (!qsa_ensure_scores(s, (size_t)sb_cap * (size_t)max_pools, (size_t)max_pools)) return 1;

    const int8_t* kp_q = reinterpret_cast<const int8_t*>(k_pool_cache);
    const float* kp_s = reinterpret_cast<const float*>(kp_q + (size_t)pool_cap * 128u);
    const int8_t* q_q = reinterpret_cast<const int8_t*>(q_idx_f16);
    const float* q_s = reinterpret_cast<const float*>(q_q + (size_t)b * 512u);

    if (b <= QSA_MAX_PAR_B) {
        if (b == 1) {
            int b1_sp = (max_pools > 32768) ? 256 : 64;
            rad_qsa_score_b1_hist_k<<<dim3(b1_sp), dim3(128), 0, s>>>(
                q_q, q_s, kp_q, kp_s,
                g_qsa_cap_scores, g_qsa_hist, out_n_sel, d_pos0, pos0_imm, kpool, top_k_blocks, is_tree, b1_sp);
        } else {
            int bm_sp = (max_pools > 32768) ? 128 : 64;
            rad_qsa_score_wmma_i8_k<true><<<dim3(1, bm_sp), dim3(128), 0, s>>>(
                q_q, q_s, kp_q, kp_s,
                g_qsa_cap_scores, g_qsa_hist, d_pos0, pos0_imm, b, 0, b,
                kpool, top_k_blocks, is_tree, max_pools, bm_sp);
        }
        rad_qsa_hist_thr_k<<<dim3(b), dim3(32), 0, s>>>(
            g_qsa_hist, g_qsa_meta, out_n_sel, d_pos0, pos0_imm, b, kpool, top_k_blocks, is_tree);
        int f_sp = (b == 1) ? ((max_pools > 32768) ? 64 : 32) : ((b <= 4) ? 16 : 8);
        rad_qsa_filter_par_k<<<dim3(b, f_sp), dim3(256), 0, s>>>(
            g_qsa_cap_scores, g_qsa_meta, g_qsa_cand, out_top_blocks,
            d_pos0, pos0_imm, kpool, top_k_blocks, is_tree, max_pools, f_sp);
        rad_qsa_cand_finish_k<<<dim3(b), dim3(256), 0, s>>>(
            g_qsa_cand, g_qsa_meta, out_top_blocks, out_n_sel, b, top_k_blocks, max_pools);
        return 0;
    }

    int sp_n = (max_pools > 131072) ? 64 : ((max_pools > 32768) ? 32 : ((max_pools > 8192) ? 16 : 4));
    for (int t_off = 0; t_off < b; t_off += sb_lim) {
        int sb_cur = min(sb_lim, b - t_off);
        if (sb_cur >= 32) {
            rad_qsa_score_wmma_i8_q64_k<<<dim3((sb_cur + 63) / 64, sp_n), dim3(256), 0, s>>>(
                q_q, q_s, kp_q, kp_s,
                g_qsa_scores, d_pos0, pos0_imm, b, t_off, sb_cur,
                kpool, top_k_blocks, is_tree, max_pools, sp_n);
        } else {
            rad_qsa_score_wmma_i8_k<false><<<dim3((sb_cur + 15) / 16, sp_n), dim3(128), 0, s>>>(
                q_q, q_s, kp_q, kp_s,
                g_qsa_scores, nullptr, d_pos0, pos0_imm, b, t_off, sb_cur,
                kpool, top_k_blocks, is_tree, max_pools, sp_n);
        }
        rad_qsa_radix_top_f16_k<<<dim3(sb_cur), dim3(256), 0, s>>>(
            g_qsa_scores, out_top_blocks, out_n_sel, d_pos0, pos0_imm, t_off, sb_cur,
            kpool, top_k_blocks, is_tree, max_pools);
    }
    return 0;
}

__launch_bounds__(128, 4)
__global__ void rad_qsa_gqa_f16_qg2_dh256_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree
) {
    int gqa = n_head / n_head_kv;
    int grp = blockIdx.x;
    int kh = blockIdx.y;
    int t_blk = grp * 2;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int d_off = wid * 64;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int t_local = col / gqa;
    int h_local = col % gqa;
    int q_idx = t_blk + t_local;
    bool vq = (q_idx < b_cnt);
    int h = vq ? (kh * gqa + h_local) : 0;

    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int q_pos = pos0 + q_idx;
    int ng = min(2, b_cnt - t_blk);
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    uint64_t anc = (vq && is_tree && d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;

    int stride_q = n_head * 256;
    int stride_kv = n_head_kv * 256;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : QSA_LOG2E);

#if RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    wmma_h16_v q_reg[4];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int d4 = (d_off + db * 16) >> 2;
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
        for (int db = 0; db < 4; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#else
    wmma_h8_v q_reg[4];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 4; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#endif

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ union {
        _Float16 km[16][264];
        _Float16 vt[288][16];
    } sm_kv;
    __shared__ float sm_s[4][16][18];
    __shared__ int sm_tpos[16];
    __shared__ uint8_t sm_tmask[16];
    __shared__ uint32_t sm_vneed;

    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);
    int d8 = lane * 8;

    auto process_tile = [&](int n_kv, bool check_mask) {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0) {
                *reinterpret_cast<uint4*>(&sm_kv.km[tk][d8]) = *reinterpret_cast<const uint4*>(kc_f + (size_t)ks * stride_kv + (size_t)kh * 256u + d8);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv.km[tk][d8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 4; ++db) {
#if RAD_ROCM_IS_GFX11
            wmma_h16_v kv16 = rad_gfx11_load_h16(&sm_kv.km[src_a][d_off + db * 16]);
            s_v = rad_wmma_f32_16x16x16_f16_gfx11(kv16, q_reg[db], s_v);
#else
            int dbase = d_off + db * 16 + half * 8;
            uint4 kv4 = *reinterpret_cast<const uint4*>(&sm_kv.km[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&kv4), q_reg[db], s_v);
#endif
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
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * QSA_LOG2E;
                sc_arr[i] = sc;
                local_max = fmaxf(local_max, sc);
            } else {
                sc_arr[i] = -1e30f;
            }
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_new - 24.0f));
        if (lane_need) {
            float thr = m_new - 24.0f;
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

        int rbase = lane * 9;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int tk = wid + sub * 4;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            if (ks >= 0 && ((vneed >> tk) & 1u)) {
                uint4 vv = *reinterpret_cast<const uint4*>(vc_f + (size_t)ks * stride_kv + (size_t)kh * 256u + d8);
                const _Float16* vp = reinterpret_cast<const _Float16*>(&vv);
#pragma unroll
                for (int j = 0; j < 8; ++j) sm_kv.vt[rbase + j][tk] = vp[j];
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) sm_kv.vt[rbase + j][tk] = (_Float16)0.0f;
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
#if RAD_ROCM_IS_GFX11
        wmma_h16_v p_reg16 = rad_gfx11_pack_h16_from_half8(p_reg, half);
#endif
#pragma unroll
        for (int db = 0; db < 4; ++db) {
#if RAD_ROCM_IS_GFX11
            int d_row = d_off + db * 16 + src_a;
            int r_idx = d_row + (d_row >> 3);
            wmma_h16_v vt16 = rad_gfx11_load_h16(&sm_kv.vt[r_idx][0]);
            o_acc[db] = rad_wmma_f32_16x16x16_f16_gfx11(vt16, p_reg16, o_acc[db]);
#else
            int d_row = d_off + db * 16 + col;
            int r_idx = d_row + (d_row >> 3);
            uint4 vt4 = *reinterpret_cast<const uint4*>(&sm_kv.vt[r_idx][half * 8]);
            o_acc[db] = rad_wmma_f32_16x16x16_f16(*reinterpret_cast<const wmma_h8_v*>(&vt4), p_reg, o_acc[db]);
#endif
        }
        __syncthreads();
    };

    int ucnt = grp_union_cnt[grp];
    if (ucnt < 0) {
        for (int k_base = 0; k_base < max_end_tok; k_base += 16) {
            int n_kv = min(16, max_end_tok - k_base);
            if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (k_base + tid) : -1;
            __syncthreads();
            process_tile(n_kv, false);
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
            process_tile(n_kv, true);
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
            process_tile(n_kv, true);
        }
    }

    if (vq) {
        float inv_l = (l_q > 0.0f) ? (1.0f / l_q) : 0.0f;
        float* op = out + (size_t)q_idx * stride_q + (size_t)h * 256u + (size_t)d_off;
#pragma unroll
        for (int db = 0; db < 4; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) op[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
        }
    }
}

__launch_bounds__(128, 4)
__global__ void rad_qsa_gqa_fp8_qg2_dh256_k(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0, int pos0_imm,
    int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree, float vthr
) {
    int gqa = n_head / n_head_kv;
    int grp = blockIdx.x;
    int kh = blockIdx.y;
    int t_blk = grp * 2;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int d_off = wid * 64;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int t_local = col / gqa;
    int h_local = col % gqa;
    int q_idx = t_blk + t_local;
    bool vq = (q_idx < b_cnt);
    int h = vq ? (kh * gqa + h_local) : 0;

    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int q_pos = pos0 + q_idx;
    int ng = min(2, b_cnt - t_blk);
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    uint64_t anc = (vq && is_tree && d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;

    int stride_q = n_head * 256;
    int stride_kv = n_head_kv * 256;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : QSA_LOG2E);

    wmma_i2_v q_reg[4];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db] = {
                rad_pack4_fp8(
                    fminf(fmaxf(qv0.x, -448.0f), 448.0f),
                    fminf(fmaxf(qv0.y, -448.0f), 448.0f),
                    fminf(fmaxf(qv0.z, -448.0f), 448.0f),
                    fminf(fmaxf(qv0.w, -448.0f), 448.0f)),
                rad_pack4_fp8(
                    fminf(fmaxf(qv1.x, -448.0f), 448.0f),
                    fminf(fmaxf(qv1.y, -448.0f), 448.0f),
                    fminf(fmaxf(qv1.z, -448.0f), 448.0f),
                    fminf(fmaxf(qv1.w, -448.0f), 448.0f))
            };
        }
    } else {
#pragma unroll
        for (int db = 0; db < 4; ++db) q_reg[db] = {0, 0};
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) uint8_t sm_km[16][272];
    __shared__ float sm_s[4][16][18];
    __shared__ int sm_tpos[2][16];
    __shared__ uint8_t sm_tmask[2][16];

    int d8 = lane * 8;
    uint8_t my_bit = (uint8_t)(1u << (uint32_t)t_local);
    const uint8_t* kc_h = kc + (size_t)kh * (size_t)max_ctx * 256u;
    int n_blk4 = (max_ctx + 3) >> 2;
    const uint32_t* vc_h = reinterpret_cast<const uint32_t*>(vc) + (size_t)kh * (size_t)n_blk4 * 256u;
    int tile_iter = 0;

    auto process_tile = [&](int n_kv, bool check_mask, int buf) {
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int dbase = d_off + db * 16 + half * 8;
            uint2 kv0 = *reinterpret_cast<const uint2*>(&sm_km[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)kv0.x, (int32_t)kv0.y}, q_reg[db], s_v);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_s[wid][col][half * 8 + i] = s_v[i];
        __syncthreads();

        float local_max = -1e30f;
        float sc_arr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            int ks = (tk < n_kv) ? sm_tpos[buf][tk] : -1;
            bool ok = vq && (ks >= 0);
            if (ok && check_mask && ((sm_tmask[buf][tk] & my_bit) == 0u)) ok = false;
            if (ok) {
                if (is_tree) {
                    if (ks >= pos0 && (((anc >> (uint32_t)(ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                } else {
                    if (ks > q_pos) ok = false;
                }
            }
            if (ok) {
                float sc = ((sm_s[0][col][tk] + sm_s[1][col][tk]) + (sm_s[2][col][tk] + sm_s[3][col][tk])) * q_scale;
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * QSA_LOG2E;
                sc_arr[i] = sc;
                local_max = fmaxf(local_max, sc);
            } else {
                sc_arr[i] = -1e30f;
            }
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_new - vthr));
        if (lane_need) {
            float thr = m_new - vthr;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);

        uint32_t vneed = tmask;
        if (vneed == 0u) return;

        int tk_b0 = half * 8;
        int ks_b0 = (tk_b0 < n_kv) ? sm_tpos[buf][tk_b0] : -1;
        int ks_b1 = (tk_b0 + 4 < n_kv) ? sm_tpos[buf][tk_b0 + 4] : -1;
        bool need0 = (ks_b0 >= 0) && (((vneed >> tk_b0) & 0xFu) != 0u);
        bool need1 = (ks_b1 >= 0) && (((vneed >> (tk_b0 + 4)) & 0xFu) != 0u);
        const uint32_t* vp0 = need0 ? (vc_h + (size_t)(ks_b0 >> 2) * 256u + (size_t)d_off + (size_t)col) : nullptr;
        const uint32_t* vp1 = need1 ? (vc_h + (size_t)(ks_b1 >> 2) * 256u + (size_t)d_off + (size_t)col) : nullptr;

        bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
        float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
        float p0 = (lane_need && ((vneed >> (half * 8 + 0)) & 1u) && sc_arr[0] > -1e20f) ? exp2f(sc_arr[0] - m_new) : 0.0f;
        float p1 = (lane_need && ((vneed >> (half * 8 + 1)) & 1u) && sc_arr[1] > -1e20f) ? exp2f(sc_arr[1] - m_new) : 0.0f;
        float p2 = (lane_need && ((vneed >> (half * 8 + 2)) & 1u) && sc_arr[2] > -1e20f) ? exp2f(sc_arr[2] - m_new) : 0.0f;
        float p3 = (lane_need && ((vneed >> (half * 8 + 3)) & 1u) && sc_arr[3] > -1e20f) ? exp2f(sc_arr[3] - m_new) : 0.0f;
        float p4 = (lane_need && ((vneed >> (half * 8 + 4)) & 1u) && sc_arr[4] > -1e20f) ? exp2f(sc_arr[4] - m_new) : 0.0f;
        float p5 = (lane_need && ((vneed >> (half * 8 + 5)) & 1u) && sc_arr[5] > -1e20f) ? exp2f(sc_arr[5] - m_new) : 0.0f;
        float p6 = (lane_need && ((vneed >> (half * 8 + 6)) & 1u) && sc_arr[6] > -1e20f) ? exp2f(sc_arr[6] - m_new) : 0.0f;
        float p7 = (lane_need && ((vneed >> (half * 8 + 7)) & 1u) && sc_arr[7] > -1e20f) ? exp2f(sc_arr[7] - m_new) : 0.0f;
        float local_sum = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
        wmma_i2_v p_reg = {
            rad_pack4_fp8(p0 * 256.0f, p1 * 256.0f, p2 * 256.0f, p3 * 256.0f),
            rad_pack4_fp8(p4 * 256.0f, p5 * 256.0f, p6 * 256.0f, p7 * 256.0f)
        };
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
            int32_t vt0 = need0 ? (int32_t)vp0[db * 16] : 0;
            int32_t vt1 = need1 ? (int32_t)vp1[db * 16] : 0;
            o_acc[db] = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{vt0, vt1}, p_reg, o_acc[db]);
        }
    };

    int ucnt = grp_union_cnt[grp];
    if (ucnt < 0) {
        for (int k_base = 0; k_base < max_end_tok; k_base += 16) {
            int buf = (tile_iter++) & 1;
            int n_kv = min(16, max_end_tok - k_base);
            if (tid < 16) sm_tpos[buf][tid] = (tid < n_kv) ? (k_base + tid) : -1;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                int ks = (tk < n_kv) ? (k_base + tk) : -1;
                *reinterpret_cast<uint2*>(&sm_km[tk][d8]) = (ks >= 0)
                    ? *reinterpret_cast<const uint2*>(kc_h + (size_t)ks * 256u + d8)
                    : make_uint2(0u, 0u);
            }
            process_tile(n_kv, false, buf);
        }
    } else {
        const uint32_t* usrc = grp_union + (size_t)grp * 1024u;
        int step_blks = 16 / kpool;
        for (int bi = 0; bi < ucnt; bi += step_blks) {
            int buf = (tile_iter++) & 1;
            int nb = min(step_blks, ucnt - bi);
            int n_kv = nb * kpool;
            if (tid < 16) {
                int bl = tid / kpool;
                int sub = tid % kpool;
                if (bl < nb) {
                    uint32_t e = usrc[bi + bl];
                    sm_tpos[buf][tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sub);
                    sm_tmask[buf][tid] = (uint8_t)(e & 0xFFu);
                } else {
                    sm_tpos[buf][tid] = -1;
                    sm_tmask[buf][tid] = 0u;
                }
            }
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                int bl = tk / kpool;
                int ks = (bl < nb) ? (int)((usrc[bi + bl] >> 8) * (uint32_t)kpool + (uint32_t)(tk % kpool)) : -1;
                *reinterpret_cast<uint2*>(&sm_km[tk][d8]) = (ks >= 0)
                    ? *reinterpret_cast<const uint2*>(kc_h + (size_t)ks * 256u + d8)
                    : make_uint2(0u, 0u);
            }
            process_tile(n_kv, true, buf);
        }
        int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
        for (int k_base = tail_beg; k_base < max_end_tok; k_base += 16) {
            int buf = (tile_iter++) & 1;
            int n_kv = min(16, max_end_tok - k_base);
            if (tid < 16) {
                int ks = (tid < n_kv) ? (k_base + tid) : -1;
                sm_tpos[buf][tid] = ks;
                if (is_tree) {
                    sm_tmask[buf][tid] = 0xFFu;
                } else {
                    uint8_t m = 0u;
                    if (ks >= 0) {
                        for (int g = 0; g < ng; ++g) {
                            int nv_g = (pos0 + t_blk + g + 1) / kpool;
                            if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) m |= (uint8_t)(1u << g);
                        }
                    }
                    sm_tmask[buf][tid] = m;
                }
            }
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int tk = wid + sub * 4;
                int ks = (tk < n_kv) ? (k_base + tk) : -1;
                *reinterpret_cast<uint2*>(&sm_km[tk][d8]) = (ks >= 0)
                    ? *reinterpret_cast<const uint2*>(kc_h + (size_t)ks * 256u + d8)
                    : make_uint2(0u, 0u);
            }
            process_tile(n_kv, true, buf);
        }
    }

    if (vq) {
        float inv_l = (l_q > 0.0f) ? (1.0f / (256.0f * l_q)) : 0.0f;
        float* op = out + (size_t)q_idx * stride_q + (size_t)h * 256u + (size_t)d_off;
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int r0 = db * 16 + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                op[r0 + i] = o_acc[db][i] * inv_l;
            }
        }
    }
}

__launch_bounds__(256, 4)
__global__ void rad_qsa_gqa_fp8_qg4_dh256_k(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0, int pos0_imm,
    int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree
) {
    int gqa = n_head / n_head_kv;
    int grp = blockIdx.x;
    int kh = blockIdx.y;
    int t_blk = grp * 4;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int qgrp = wid >> 2;
    int dw = wid & 3;
    int d_off = dw * 64;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

    int t_local = qgrp * 2 + (col / gqa);
    int h_local = col % gqa;
    int q_idx = t_blk + t_local;
    bool vq = (q_idx < b_cnt);
    int h = vq ? (kh * gqa + h_local) : 0;

    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int q_pos = pos0 + q_idx;
    int ng = min(4, b_cnt - t_blk);
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    uint64_t anc = (vq && is_tree && d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;

    int stride_q = n_head * 256;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : QSA_LOG2E);

    wmma_i2_v q_reg[4];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db] = {
                rad_pack4_fp8(
                    fminf(fmaxf(qv0.x, -448.0f), 448.0f),
                    fminf(fmaxf(qv0.y, -448.0f), 448.0f),
                    fminf(fmaxf(qv0.z, -448.0f), 448.0f),
                    fminf(fmaxf(qv0.w, -448.0f), 448.0f)),
                rad_pack4_fp8(
                    fminf(fmaxf(qv1.x, -448.0f), 448.0f),
                    fminf(fmaxf(qv1.y, -448.0f), 448.0f),
                    fminf(fmaxf(qv1.z, -448.0f), 448.0f),
                    fminf(fmaxf(qv1.w, -448.0f), 448.0f))
            };
        }
    } else {
#pragma unroll
        for (int db = 0; db < 4; ++db) q_reg[db] = {0, 0};
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[4];
#pragma unroll
    for (int db = 0; db < 4; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) uint8_t sm_km[16][272];
    __shared__ float sm_s[2][4][16][18];
    __shared__ int sm_tpos[2][16];
    __shared__ uint8_t sm_tmask[2][16];

    int d8 = lane * 8;
    uint8_t my_bit = (uint8_t)(1u << (uint32_t)t_local);
    float vthr = 16.0f;
    const uint8_t* kc_h = kc + (size_t)kh * (size_t)max_ctx * 256u;
    int n_blk4 = (max_ctx + 3) >> 2;
    const uint32_t* vc_h = reinterpret_cast<const uint32_t*>(vc) + (size_t)kh * (size_t)n_blk4 * 256u;
    int tile_iter = 0;

    auto process_tile = [&](int n_kv, bool check_mask, int buf) {
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int dbase = d_off + db * 16 + half * 8;
            uint2 kv0 = *reinterpret_cast<const uint2*>(&sm_km[col][dbase]);
            s_v = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)kv0.x, (int32_t)kv0.y}, q_reg[db], s_v);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_s[qgrp][dw][col][half * 8 + i] = s_v[i];
        __syncthreads();

        float local_max = -1e30f;
        float sc_arr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            int ks = (tk < n_kv) ? sm_tpos[buf][tk] : -1;
            bool ok = vq && (ks >= 0);
            if (ok && check_mask && ((sm_tmask[buf][tk] & my_bit) == 0u)) ok = false;
            if (ok) {
                if (is_tree) {
                    if (ks >= pos0 && (((anc >> (uint32_t)(ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                } else {
                    if (ks > q_pos) ok = false;
                }
            }
            if (ok) {
                float sc = ((sm_s[qgrp][0][col][tk] + sm_s[qgrp][1][col][tk]) + (sm_s[qgrp][2][col][tk] + sm_s[qgrp][3][col][tk])) * q_scale;
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * QSA_LOG2E;
                sc_arr[i] = sc;
                local_max = fmaxf(local_max, sc);
            } else {
                sc_arr[i] = -1e30f;
            }
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        uint32_t tmask = 0u;
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_new - vthr));
        if (lane_need) {
            float thr = m_new - vthr;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);

        uint32_t vneed = tmask;
        if (vneed == 0u) return;

        int tk_b0 = half * 8;
        int ks_b0 = (tk_b0 < n_kv) ? sm_tpos[buf][tk_b0] : -1;
        int ks_b1 = (tk_b0 + 4 < n_kv) ? sm_tpos[buf][tk_b0 + 4] : -1;
        bool need0 = (ks_b0 >= 0) && (((vneed >> tk_b0) & 0xFu) != 0u);
        bool need1 = (ks_b1 >= 0) && (((vneed >> (tk_b0 + 4)) & 0xFu) != 0u);
        const uint32_t* vp0 = need0 ? (vc_h + (size_t)(ks_b0 >> 2) * 256u + (size_t)d_off + (size_t)col) : nullptr;
        const uint32_t* vp1 = need1 ? (vc_h + (size_t)(ks_b1 >> 2) * 256u + (size_t)d_off + (size_t)col) : nullptr;

        bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
        float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
        float p0 = (lane_need && ((vneed >> (half * 8 + 0)) & 1u) && sc_arr[0] > -1e20f) ? exp2f(sc_arr[0] - m_new) : 0.0f;
        float p1 = (lane_need && ((vneed >> (half * 8 + 1)) & 1u) && sc_arr[1] > -1e20f) ? exp2f(sc_arr[1] - m_new) : 0.0f;
        float p2 = (lane_need && ((vneed >> (half * 8 + 2)) & 1u) && sc_arr[2] > -1e20f) ? exp2f(sc_arr[2] - m_new) : 0.0f;
        float p3 = (lane_need && ((vneed >> (half * 8 + 3)) & 1u) && sc_arr[3] > -1e20f) ? exp2f(sc_arr[3] - m_new) : 0.0f;
        float p4 = (lane_need && ((vneed >> (half * 8 + 4)) & 1u) && sc_arr[4] > -1e20f) ? exp2f(sc_arr[4] - m_new) : 0.0f;
        float p5 = (lane_need && ((vneed >> (half * 8 + 5)) & 1u) && sc_arr[5] > -1e20f) ? exp2f(sc_arr[5] - m_new) : 0.0f;
        float p6 = (lane_need && ((vneed >> (half * 8 + 6)) & 1u) && sc_arr[6] > -1e20f) ? exp2f(sc_arr[6] - m_new) : 0.0f;
        float p7 = (lane_need && ((vneed >> (half * 8 + 7)) & 1u) && sc_arr[7] > -1e20f) ? exp2f(sc_arr[7] - m_new) : 0.0f;
        float local_sum = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
        wmma_i2_v p_reg = {
            rad_pack4_fp8(p0 * 256.0f, p1 * 256.0f, p2 * 256.0f, p3 * 256.0f),
            rad_pack4_fp8(p4 * 256.0f, p5 * 256.0f, p6 * 256.0f, p7 * 256.0f)
        };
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
            int32_t vt0 = need0 ? (int32_t)vp0[db * 16] : 0;
            int32_t vt1 = need1 ? (int32_t)vp1[db * 16] : 0;
            o_acc[db] = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{vt0, vt1}, p_reg, o_acc[db]);
        }
    };

    int ucnt = grp_union_cnt[grp];
    if (ucnt < 0) {
        for (int k_base = 0; k_base < max_end_tok; k_base += 16) {
            int buf = (tile_iter++) & 1;
            int n_kv = min(16, max_end_tok - k_base);
            if (tid < 16) sm_tpos[buf][tid] = (tid < n_kv) ? (k_base + tid) : -1;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int tk = wid + sub * 8;
                int ks = (tk < n_kv) ? (k_base + tk) : -1;
                *reinterpret_cast<uint2*>(&sm_km[tk][d8]) = (ks >= 0)
                    ? *reinterpret_cast<const uint2*>(kc_h + (size_t)ks * 256u + d8)
                    : make_uint2(0u, 0u);
            }
            process_tile(n_kv, false, buf);
        }
    } else {
        const uint32_t* usrc = grp_union + (size_t)grp * 2048u;
        int step_blks = 16 / kpool;
        for (int bi = 0; bi < ucnt; bi += step_blks) {
            int buf = (tile_iter++) & 1;
            int nb = min(step_blks, ucnt - bi);
            int n_kv = nb * kpool;
            if (tid < 16) {
                int bl = tid / kpool;
                int sub = tid % kpool;
                if (bl < nb) {
                    uint32_t e = usrc[bi + bl];
                    sm_tpos[buf][tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sub);
                    sm_tmask[buf][tid] = (uint8_t)(e & 0xFFu);
                } else {
                    sm_tpos[buf][tid] = -1;
                    sm_tmask[buf][tid] = 0u;
                }
            }
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int tk = wid + sub * 8;
                int bl = tk / kpool;
                int ks = (bl < nb) ? (int)((usrc[bi + bl] >> 8) * (uint32_t)kpool + (uint32_t)(tk % kpool)) : -1;
                *reinterpret_cast<uint2*>(&sm_km[tk][d8]) = (ks >= 0)
                    ? *reinterpret_cast<const uint2*>(kc_h + (size_t)ks * 256u + d8)
                    : make_uint2(0u, 0u);
            }
            process_tile(n_kv, true, buf);
        }
        int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
        for (int k_base = tail_beg; k_base < max_end_tok; k_base += 16) {
            int buf = (tile_iter++) & 1;
            int n_kv = min(16, max_end_tok - k_base);
            if (tid < 16) {
                int ks = (tid < n_kv) ? (k_base + tid) : -1;
                sm_tpos[buf][tid] = ks;
                if (is_tree) {
                    sm_tmask[buf][tid] = 0xFFu;
                } else {
                    uint8_t m = 0u;
                    if (ks >= 0) {
                        for (int g = 0; g < ng; ++g) {
                            int nv_g = (pos0 + t_blk + g + 1) / kpool;
                            if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) m |= (uint8_t)(1u << g);
                        }
                    }
                    sm_tmask[buf][tid] = m;
                }
            }
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int tk = wid + sub * 8;
                int ks = (tk < n_kv) ? (k_base + tk) : -1;
                *reinterpret_cast<uint2*>(&sm_km[tk][d8]) = (ks >= 0)
                    ? *reinterpret_cast<const uint2*>(kc_h + (size_t)ks * 256u + d8)
                    : make_uint2(0u, 0u);
            }
            process_tile(n_kv, true, buf);
        }
    }

    if (vq) {
        float inv_l = (l_q > 0.0f) ? (1.0f / (256.0f * l_q)) : 0.0f;
        float* op = out + (size_t)q_idx * stride_q + (size_t)h * 256u + (size_t)d_off;
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            int r0 = db * 16 + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                op[r0 + i] = o_acc[db][i] * inv_l;
            }
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rad_qsa_gqa_fp8_dense_qg8_dh256_k(
    const float* __restrict__ q,
    const uint8_t* __restrict__ kc,
    const uint8_t* __restrict__ vc,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int max_ctx, float softcap, float vthr
) {
#if RAD_ROCM_IS_GFX12
    int grp = blockIdx.x;
    int kh = blockIdx.y;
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

    int qi_local = qw * 16 + col;
    int t_local = qi_local >> 3;
    int h_local = qi_local & 7;
    int q_idx = t_blk + t_local;
    int h = kh * 8 + h_local;
    bool vq = (q_idx < b_cnt);

    int q_pos = pos0 + q_idx;
    int ng = min(8, b_cnt - t_blk);
    int max_end_tok = pos0 + t_blk + ng;
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;

    int stride_q = n_head * 256;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : QSA_LOG2E);

    wmma_i2_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1];
            q_reg[db][0] = rad_pack4_fp8(
                fminf(fmaxf(qv0.x, -448.0f), 448.0f),
                fminf(fmaxf(qv0.y, -448.0f), 448.0f),
                fminf(fmaxf(qv0.z, -448.0f), 448.0f),
                fminf(fmaxf(qv0.w, -448.0f), 448.0f));
            q_reg[db][1] = rad_pack4_fp8(
                fminf(fmaxf(qv1.x, -448.0f), 448.0f),
                fminf(fmaxf(qv1.y, -448.0f), 448.0f),
                fminf(fmaxf(qv1.z, -448.0f), 448.0f),
                fminf(fmaxf(qv1.w, -448.0f), 448.0f));
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) { q_reg[db][0] = 0; q_reg[db][1] = 0; }
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ __align__(16) uint8_t sm_km[2][16][264];
    __shared__ float sm_s[4][2][16][18];

    const uint8_t* kc_h = kc + (size_t)kh * (size_t)max_ctx * 256u;
    int n_blk4 = (max_ctx + 3) >> 2;
    const uint32_t* vc_h = reinterpret_cast<const uint32_t*>(vc) + (size_t)kh * (size_t)n_blk4 * 256u;

    int ld_tk = tid >> 4;
    int ld_d16 = (tid & 15) * 16;

    if (max_end_tok > 0) {
        int n_kv0 = min(16, max_end_tok);
        *reinterpret_cast<uint4*>(&sm_km[0][ld_tk][ld_d16]) = (ld_tk < n_kv0)
            ? *reinterpret_cast<const uint4*>(kc_h + (size_t)ld_tk * 256u + ld_d16)
            : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();

        for (int k_base = 0, step = 0; k_base < max_end_tok; k_base += 16, ++step) {
            int buf = step & 1;
            int nbuf = buf ^ 1;
            int n_kv = min(16, max_end_tok - k_base);
            int nk_base = k_base + 16;
            if (nk_base < max_end_tok) {
                int nn_kv = min(16, max_end_tok - nk_base);
                *reinterpret_cast<uint4*>(&sm_km[nbuf][ld_tk][ld_d16]) = (ld_tk < nn_kv)
                    ? *reinterpret_cast<const uint4*>(kc_h + (size_t)(nk_base + ld_tk) * 256u + ld_d16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }

            wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int dbase = d_off + db * 16 + half * 8;
                uint2 kv0 = *reinterpret_cast<const uint2*>(&sm_km[buf][col][dbase]);
                s_v = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)kv0.x, (int32_t)kv0.y}, q_reg[db], s_v);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_s[qw][dw][col][half * 8 + i] = s_v[i];
            __syncthreads();

            float local_max = -1e30f;
            float sc_arr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + tk;
                bool ok = vq && (tk < n_kv) && (ks <= q_pos);
                if (ok) {
                    float sc = (s_v[i] + sm_s[qw][dw ^ 1][col][tk]) * q_scale;
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * QSA_LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
            float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
            float m_new = fmaxf(m_q, tile_max);
            uint32_t tmask = 0u;
            bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_new - vthr));
            if (lane_need) {
                float thr = m_new - vthr;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (sc_arr[i] >= thr) tmask |= (1u << (half * 8 + i));
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmask |= __shfl_xor(tmask, off, 32);

            if (tmask != 0u) {
                int tk_b0 = half * 8;
                int ks_b0 = k_base + tk_b0;
                int ks_b1 = ks_b0 + 4;
                bool need0 = (tk_b0 < n_kv) && (((tmask >> tk_b0) & 0xFu) != 0u);
                bool need1 = (tk_b0 + 4 < n_kv) && (((tmask >> (tk_b0 + 4)) & 0xFu) != 0u);
                const uint32_t* vp0 = need0 ? (vc_h + (size_t)(ks_b0 >> 2) * 256u + (size_t)d_off + (size_t)col) : nullptr;
                const uint32_t* vp1 = need1 ? (vc_h + (size_t)(ks_b1 >> 2) * 256u + (size_t)d_off + (size_t)col) : nullptr;

                bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
                float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
                float p0 = (lane_need && ((tmask >> (half * 8 + 0)) & 1u) && sc_arr[0] > -1e20f) ? exp2f(sc_arr[0] - m_new) : 0.0f;
                float p1 = (lane_need && ((tmask >> (half * 8 + 1)) & 1u) && sc_arr[1] > -1e20f) ? exp2f(sc_arr[1] - m_new) : 0.0f;
                float p2 = (lane_need && ((tmask >> (half * 8 + 2)) & 1u) && sc_arr[2] > -1e20f) ? exp2f(sc_arr[2] - m_new) : 0.0f;
                float p3 = (lane_need && ((tmask >> (half * 8 + 3)) & 1u) && sc_arr[3] > -1e20f) ? exp2f(sc_arr[3] - m_new) : 0.0f;
                float p4 = (lane_need && ((tmask >> (half * 8 + 4)) & 1u) && sc_arr[4] > -1e20f) ? exp2f(sc_arr[4] - m_new) : 0.0f;
                float p5 = (lane_need && ((tmask >> (half * 8 + 5)) & 1u) && sc_arr[5] > -1e20f) ? exp2f(sc_arr[5] - m_new) : 0.0f;
                float p6 = (lane_need && ((tmask >> (half * 8 + 6)) & 1u) && sc_arr[6] > -1e20f) ? exp2f(sc_arr[6] - m_new) : 0.0f;
                float p7 = (lane_need && ((tmask >> (half * 8 + 7)) & 1u) && sc_arr[7] > -1e20f) ? exp2f(sc_arr[7] - m_new) : 0.0f;
                float local_sum = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                wmma_i2_v p_reg = {
                    rad_pack4_fp8(p0 * 256.0f, p1 * 256.0f, p2 * 256.0f, p3 * 256.0f),
                    rad_pack4_fp8(p4 * 256.0f, p5 * 256.0f, p6 * 256.0f, p7 * 256.0f)
                };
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
                    int32_t vt0 = need0 ? (int32_t)vp0[db * 16] : 0;
                    int32_t vt1 = need1 ? (int32_t)vp1[db * 16] : 0;
                    o_acc[db] = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{vt0, vt1}, p_reg, o_acc[db]);
                }
            }
            if (nk_base < max_end_tok) __syncthreads();
        }
    }

    if (vq) {
        float inv_l = (l_q > 0.0f) ? (1.0f / (256.0f * l_q)) : 0.0f;
        float* op = out + (size_t)q_idx * stride_q + (size_t)h * 256u + (size_t)d_off;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int r0 = db * 16 + half * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                op[r0 + i] = o_acc[db][i] * inv_l;
            }
        }
    }
#endif
}

extern "C" int rad_llm_gqa_qsa_fp8(
    hipStream_t s, const float* q, const uint8_t* kc, const uint8_t* vc,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel, float* out,
    const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv, int dh,
    int max_ctx, int kpool, int top_k_blocks, float softcap, int is_tree
) {
    if (!rad_rocm_device_is_gfx12()) return 1;
    if (dh != 256 || n_head_kv <= 0 || (n_head % n_head_kv) != 0) return 1;
    int gqa = n_head / n_head_kv;
    if (gqa != 8 || top_k_blocks > 512 || b <= 128 || kpool < 4 || (kpool & 3) != 0 || (16 % kpool) != 0) return 1;
    static float s_vthr = -1.0f;
    if (s_vthr < 0.0f) {
        const char* ev = getenv("RAD_QSA_VTHR");
        float v = ev ? (float)atof(ev) : 16.0f;
        s_vthr = (v >= 6.0f && v <= 32.0f) ? v : 16.0f;
    }
    static int use_dense_qg8 = -1;
    if (use_dense_qg8 < 0) {
        const char* ev = getenv("RAD_QSA_DENSE_QG8");
        use_dense_qg8 = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (use_dense_qg8 && d_pos0 == nullptr && is_tree == 0) {
        int dense_lim = top_k_blocks * kpool;
        if (pos0_imm < dense_lim) {
            int avail = dense_lim - pos0_imm;
            if (avail >= b) {
                int n_grps8 = (b + 7) / 8;
                rad_qsa_gqa_fp8_dense_qg8_dh256_k<<<dim3(n_grps8, n_head_kv), dim3(256), 0, s>>>(
                    q, kc, vc, out, pos0_imm, b, n_head, n_head_kv, max_ctx, softcap, s_vthr);
                return 0;
            }
            int b_dense = avail & ~7;
            if (b_dense >= 128) {
                int n_grps8 = b_dense >> 3;
                rad_qsa_gqa_fp8_dense_qg8_dh256_k<<<dim3(n_grps8, n_head_kv), dim3(256), 0, s>>>(
                    q, kc, vc, out, pos0_imm, b_dense, n_head, n_head_kv, max_ctx, softcap, s_vthr);
                q += (size_t)b_dense * (size_t)n_head * 256u;
                out += (size_t)b_dense * (size_t)n_head * 256u;
                top_blocks += (size_t)b_dense * (size_t)top_k_blocks;
                n_sel += b_dense;
                pos0_imm += b_dense;
                b -= b_dense;
            }
        }
    }
    static int use_qg4 = -1;
    if (use_qg4 < 0) {
        const char* ev = getenv("RAD_QSA_FP8_QG4");
        use_qg4 = (ev && ev[0] != '0') ? 1 : 0;
    }
    const uint32_t* grp_u = nullptr;
    const int* grp_ucnt = nullptr;
    if (use_qg4 && b >= 256 && rad_qsa_build_union4(s, top_blocks, n_sel, b, top_k_blocks, &grp_u, &grp_ucnt) == 0) {
        int n_grps4 = (b + 3) / 4;
        rad_qsa_gqa_fp8_qg4_dh256_k<<<dim3(n_grps4, n_head_kv), dim3(256), 0, s>>>(
            q, kc, vc, d_tree_anc, grp_u, grp_ucnt, out,
            d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
        return 0;
    }
    if (rad_qsa_build_union2(s, top_blocks, n_sel, b, top_k_blocks, &grp_u, &grp_ucnt) != 0) return 1;
    int n_grps2 = (b + 1) / 2;
    rad_qsa_gqa_fp8_qg2_dh256_k<<<dim3(n_grps2, n_head_kv), dim3(128), 0, s>>>(
        q, kc, vc, d_tree_anc, grp_u, grp_ucnt, out,
        d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree, s_vthr);
    return 0;
}

extern "C" int rad_llm_gqa_qsa_f16(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel, float* out,
    const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv, int dh,
    int max_ctx, int kpool, int top_k_blocks, float softcap, int is_tree
) {
    if (dh != 256 || n_head_kv <= 0 || (n_head % n_head_kv) != 0) return 1;
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || gqa > 8 || kpool < 1 || (16 % kpool) != 0) return 1;
    if (b == 1) {
        int n_splits = 32;
        size_t need_ml = (size_t)n_head * (size_t)n_splits;
        if (!qsa_ensure_splitk(s, need_ml, need_ml * 256u)) return 1;
        rad_qsa_gqa_f16_b1_dh256_k<<<dim3(n_head_kv, n_splits), dim3(128), 0, s>>>(
            q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
            top_blocks, n_sel, g_qsa_sk_m, g_qsa_sk_l, g_qsa_sk_o,
            d_pos0, pos0_imm, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, n_splits);
        rad_qsa_gqa_reduce_dh256_k<<<dim3(n_head, 1), dim3(256), 0, s>>>(
            g_qsa_sk_m, g_qsa_sk_l, g_qsa_sk_o, out, n_head, n_splits);
        return 0;
    }
    if (gqa == 8 && top_k_blocks <= 512 && b > 128 && (pos0_imm + b) > 512) {
        const uint32_t* grp_u = nullptr;
        const int* grp_ucnt = nullptr;
        if (rad_qsa_build_union2(s, top_blocks, n_sel, b, top_k_blocks, &grp_u, &grp_ucnt) == 0) {
            int n_grps2 = (b + 1) / 2;
            rad_qsa_gqa_f16_qg2_dh256_k<<<dim3(n_grps2, n_head_kv), dim3(128), 0, s>>>(
                q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                d_tree_anc, grp_u, grp_ucnt, out,
                d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
            return 0;
        }
    }
    int n_grps = (b + 7) / 8;
    const uint32_t* grp_u8 = nullptr;
    const int* grp_uc8 = nullptr;
    if (gqa == 8 && top_k_blocks <= 512 && rad_qsa_build_union8(s, top_blocks, n_sel, b, top_k_blocks, &grp_u8, &grp_uc8) == 0) {
        if (b <= 128) {
            int n_splits = (b <= 16) ? 32 : ((b <= 32) ? 16 : 8);
            size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
            if (!qsa_ensure_splitk(s, need_ml, need_ml * 256u)) return 1;
            rad_qsa_gqa_f16_union8_dh256_k<true><<<dim3(n_head_kv, n_grps, n_splits), dim3(256), 0, s>>>(
                q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                d_tree_anc, grp_u8, grp_uc8,
                g_qsa_sk_m, g_qsa_sk_l, g_qsa_sk_o, out,
                d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree, n_splits);
            rad_qsa_gqa_reduce_dh256_k<<<dim3(n_head, b), dim3(256), 0, s>>>(
                g_qsa_sk_m, g_qsa_sk_l, g_qsa_sk_o, out, n_head, n_splits);
            return 0;
        }
        rad_qsa_gqa_f16_union8_dh256_k<false><<<dim3(n_head_kv, n_grps, 1), dim3(256), 0, s>>>(
            q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
            d_tree_anc, grp_u8, grp_uc8,
            nullptr, nullptr, nullptr, out,
            d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree, 1);
        return 0;
    }
    return 1;
}
