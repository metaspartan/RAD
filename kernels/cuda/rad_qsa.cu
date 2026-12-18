#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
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

static uint16_t* g_cqsa_scores = nullptr;
static size_t g_cqsa_scores_cap = 0;
static uint32_t* g_cqsa_hist = nullptr;
static uint32_t* g_cqsa_meta = nullptr;
static uint32_t* g_cqsa_cand = nullptr;
static size_t g_cqsa_cand_cap = 0;
static uint32_t* g_cqsa_union = nullptr;
static int* g_cqsa_union_cnt = nullptr;
static size_t g_cqsa_union_grps = 0;
static float* g_cqsa_sk_m = nullptr;
static float* g_cqsa_sk_l = nullptr;
static float* g_cqsa_sk_o = nullptr;
static size_t g_cqsa_sk_cap_ml = 0;
static size_t g_cqsa_sk_cap_o = 0;

static bool cqsa_is_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}

static bool cqsa_has_sm80() {
    static int c = -1;
    if (c < 0) {
        int d = 0, m = 0;
        c = (cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess && m >= 8) ? 1 : 0;
    }
    return c != 0;
}

static bool cqsa_ensure_scores(cudaStream_t s, size_t need_elems, size_t max_pools) {
    bool ok_s = (g_cqsa_scores && g_cqsa_scores_cap >= need_elems);
    bool ok_c = (g_cqsa_hist && g_cqsa_meta && g_cqsa_cand && g_cqsa_cand_cap >= (size_t)QSA_MAX_PAR_B * max_pools);
    if (ok_s && ok_c) return true;
    if (cqsa_is_capturing(s)) return false;
    if (!ok_s) {
        if (g_cqsa_scores) (void)cudaFree(g_cqsa_scores);
        size_t alloc_n = need_elems < (512u * 32784u) ? (512u * 32784u) : need_elems;
        if (cudaMalloc(&g_cqsa_scores, alloc_n * sizeof(uint16_t)) != cudaSuccess) {
            g_cqsa_scores = nullptr; g_cqsa_scores_cap = 0; return false;
        }
        g_cqsa_scores_cap = alloc_n;
    }
    if (!g_cqsa_hist) {
        if (cudaMalloc(&g_cqsa_hist, (size_t)QSA_MAX_PAR_B * 256u * sizeof(uint32_t)) != cudaSuccess) return false;
        (void)cudaMemsetAsync(g_cqsa_hist, 0, (size_t)QSA_MAX_PAR_B * 256u * sizeof(uint32_t), s);
    }
    if (!g_cqsa_meta) {
        if (cudaMalloc(&g_cqsa_meta, (size_t)QSA_MAX_PAR_B * 8u * sizeof(uint32_t)) != cudaSuccess) return false;
    }
    size_t need_c = (size_t)QSA_MAX_PAR_B * (max_pools < 32784u ? 32784u : max_pools);
    if (!g_cqsa_cand || g_cqsa_cand_cap < need_c) {
        if (g_cqsa_cand) (void)cudaFree(g_cqsa_cand);
        if (cudaMalloc(&g_cqsa_cand, need_c * sizeof(uint32_t)) != cudaSuccess) {
            g_cqsa_cand = nullptr; g_cqsa_cand_cap = 0; return false;
        }
        g_cqsa_cand_cap = need_c;
    }
    return true;
}

static bool cqsa_ensure_union(cudaStream_t s, size_t n_grps) {
    if (g_cqsa_union && g_cqsa_union_cnt && g_cqsa_union_grps >= n_grps) return true;
    if (cqsa_is_capturing(s)) return false;
    if (g_cqsa_union) (void)cudaFree(g_cqsa_union);
    if (g_cqsa_union_cnt) (void)cudaFree(g_cqsa_union_cnt);
    size_t ag = n_grps < 2048u ? 2048u : n_grps;
    if (cudaMalloc(&g_cqsa_union, ag * 4096u * sizeof(uint32_t)) != cudaSuccess) {
        g_cqsa_union = nullptr; g_cqsa_union_cnt = nullptr; g_cqsa_union_grps = 0; return false;
    }
    if (cudaMalloc(&g_cqsa_union_cnt, ag * sizeof(int)) != cudaSuccess) {
        (void)cudaFree(g_cqsa_union);
        g_cqsa_union = nullptr; g_cqsa_union_cnt = nullptr; g_cqsa_union_grps = 0; return false;
    }
    g_cqsa_union_grps = ag;
    return true;
}

static bool cqsa_ensure_splitk(cudaStream_t s, size_t need_ml, size_t need_o) {
    if (g_cqsa_sk_m && g_cqsa_sk_l && g_cqsa_sk_o && g_cqsa_sk_cap_ml >= need_ml && g_cqsa_sk_cap_o >= need_o) return true;
    if (cqsa_is_capturing(s)) return false;
    if (need_ml > g_cqsa_sk_cap_ml) {
        if (g_cqsa_sk_m) (void)cudaFree(g_cqsa_sk_m);
        if (g_cqsa_sk_l) (void)cudaFree(g_cqsa_sk_l);
        size_t alloc_ml = need_ml < 16384u ? 16384u : need_ml;
        if (cudaMalloc(&g_cqsa_sk_m, alloc_ml * sizeof(float)) != cudaSuccess) { g_cqsa_sk_m = nullptr; g_cqsa_sk_cap_ml = 0; return false; }
        if (cudaMalloc(&g_cqsa_sk_l, alloc_ml * sizeof(float)) != cudaSuccess) { g_cqsa_sk_l = nullptr; g_cqsa_sk_cap_ml = 0; return false; }
        g_cqsa_sk_cap_ml = alloc_ml;
    }
    if (need_o > g_cqsa_sk_cap_o) {
        if (g_cqsa_sk_o) (void)cudaFree(g_cqsa_sk_o);
        size_t alloc_o = need_o < (16384u * 256u) ? (16384u * 256u) : need_o;
        if (cudaMalloc(&g_cqsa_sk_o, alloc_o * sizeof(float)) != cudaSuccess) { g_cqsa_sk_o = nullptr; g_cqsa_sk_cap_o = 0; return false; }
        g_cqsa_sk_cap_o = alloc_o;
    }
    return true;
}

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

static __device__ __forceinline__ uint16_t cqsa_f32_to_u16_nonneg(float v) {
    if (v <= 0.0f) return 0u;
    __half h = __float2half(v);
    uint16_t u = *reinterpret_cast<const uint16_t*>(&h);
    return (u & 0x7FFFu);
}

static __device__ __forceinline__ int8_t cqsa_f32_to_i8(float v) {
    int q = __float2int_rn(v);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (int8_t)q;
}

static __device__ __forceinline__ void cqsa_apply_rope_store_i8(
    float* sm_v, int8_t* dst_q, float* dst_s, int idx_dim, int rope_dim, int pos, float rope_theta, int neox, float scale, int lane
) {
    int half_r = rope_dim >> 1;
    float log_th = logf(rope_theta);
    if (neox == 2) {
        int half_dh = idx_dim >> 1;
        float inv_dim = -2.0f / (float)idx_dim;
        for (int d = lane; d < idx_dim; d += 32) sm_v[d] *= scale;
        __syncwarp();
        for (int i = lane; i < half_r; i += 32) {
            float ang = (float)pos * __expf(log_th * ((float)i * inv_dim));
            float s, c; sincosf(ang, &s, &c);
            int i0 = i, i1 = i + half_dh;
            float x0 = sm_v[i0], x1 = sm_v[i1];
            sm_v[i0] = x0 * c - x1 * s;
            sm_v[i1] = x0 * s + x1 * c;
        }
    } else {
        float inv_dim = -2.0f / (float)rope_dim;
        for (int i = lane; i < half_r; i += 32) {
            float ang = (float)pos * __expf(log_th * ((float)i * inv_dim));
            float s, c; sincosf(ang, &s, &c);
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
    amax = cqsa_warp_max32(amax);
    float s_out = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    for (int d = lane; d < idx_dim; d += 32) dst_q[d] = cqsa_f32_to_i8(sm_v[d] * inv_s);
    if (lane == 0) *dst_s = s_out;
}

__global__ void rad_cuda_qsa_store_and_q_k(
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
        sq = cqsa_warp_sum32(sq);
        if (q_norm_w != nullptr) {
            float inv = rsqrtf(sq / (float)idx_dim + eps);
            for (int d = lane; d < idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (q_norm_w[d] + norm_offset);
            __syncwarp();
        }
        float q_sc = rsqrtf((float)idx_dim);
        size_t qh_idx = (size_t)t * (size_t)n_idx_h + (size_t)h;
        cqsa_apply_rope_store_i8(sm_v, q_q + qh_idx * (size_t)idx_dim, &q_s[qh_idx], idx_dim, rope_dim, pos, rope_theta, neox, q_sc, lane);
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
                sq = cqsa_warp_sum32(sq);
                if (k_norm_w != nullptr) {
                    float inv = rsqrtf(sq / (float)idx_dim + eps);
                    for (int d = lane; d < idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
                    __syncwarp();
                }
                cqsa_apply_rope_store_i8(sm_v, kp_q + (size_t)blk * (size_t)idx_dim, &kp_s[blk], idx_dim, rope_dim, p0, rope_theta, neox, 1.0f, lane);
            }
        }
    }
}

__global__ void rad_cuda_qsa_pool_blocks_k(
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
    sq = cqsa_warp_sum32(sq);
    if (k_norm_w != nullptr) {
        float inv = rsqrtf(sq / (float)idx_dim + eps);
        for (int d = lane; d < idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
        __syncwarp();
    }
    cqsa_apply_rope_store_i8(sm_v, kp_q + (size_t)blk * (size_t)idx_dim, &kp_s[blk], idx_dim, rope_dim, p0, rope_theta, neox, 1.0f, lane);
}

__global__ void rad_cuda_qsa_score_b1_hist_k(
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

        uint32_t sub_mask = 0xFFu << (grp4 * 8);
        for (int blk = s_beg + wid * 4 + grp4; blk < s_end; blk += 16) {
            int4 kv = *reinterpret_cast<const int4*>(kp_q + (size_t)blk * 128u + d16);
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            a0 = __dp4a(q0.x, kv.x, a0); a0 = __dp4a(q0.y, kv.y, a0); a0 = __dp4a(q0.z, kv.z, a0); a0 = __dp4a(q0.w, kv.w, a0);
            a1 = __dp4a(q1.x, kv.x, a1); a1 = __dp4a(q1.y, kv.y, a1); a1 = __dp4a(q1.z, kv.z, a1); a1 = __dp4a(q1.w, kv.w, a1);
            a2 = __dp4a(q2.x, kv.x, a2); a2 = __dp4a(q2.y, kv.y, a2); a2 = __dp4a(q2.z, kv.z, a2); a2 = __dp4a(q2.w, kv.w, a2);
            a3 = __dp4a(q3.x, kv.x, a3); a3 = __dp4a(q3.y, kv.y, a3); a3 = __dp4a(q3.z, kv.z, a3); a3 = __dp4a(q3.w, kv.w, a3);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                a0 += __shfl_xor_sync(sub_mask, a0, off);
                a1 += __shfl_xor_sync(sub_mask, a1, off);
                a2 += __shfl_xor_sync(sub_mask, a2, off);
                a3 += __shfl_xor_sync(sub_mask, a3, off);
            }
            if (sub == 0) {
                float ks = kp_s[blk];
                float sc = ks * (fmaxf(0.0f, (float)a0 * qs0) + fmaxf(0.0f, (float)a1 * qs1)
                               + fmaxf(0.0f, (float)a2 * qs2) + fmaxf(0.0f, (float)a3 * qs3));
                uint16_t u16 = cqsa_f32_to_u16_nonneg(sc);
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

template <bool FUSE_HIST>
__global__ void rad_cuda_qsa_score_i8_k(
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
    int sub = lane & 7;
    int grp4 = lane >> 3;
    int d16 = sub * 16;

    int chunk = (nv_max + n_splits - 1) / n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv_max, s_beg + chunk);
    if (s_beg >= s_end) return;

    int t_sub = qblk + wid * 4 + grp4;
    int t_glob = t_off + t_sub;
    bool vq = (t_sub < sb_cur) && (t_glob < b_total);
    int nv_t = vq ? ((is_tree ? pos0 : (pos0 + t_glob + 1)) / kpool) : 0;

    int4 q0 = make_int4(0, 0, 0, 0), q1 = make_int4(0, 0, 0, 0), q2 = make_int4(0, 0, 0, 0), q3 = make_int4(0, 0, 0, 0);
    float qs0 = 0.0f, qs1 = 0.0f, qs2 = 0.0f, qs3 = 0.0f;
    if (vq) {
        size_t qbase = (size_t)t_glob * 4u;
        q0 = *reinterpret_cast<const int4*>(q_q + (qbase + 0u) * 128u + d16);
        q1 = *reinterpret_cast<const int4*>(q_q + (qbase + 1u) * 128u + d16);
        q2 = *reinterpret_cast<const int4*>(q_q + (qbase + 2u) * 128u + d16);
        q3 = *reinterpret_cast<const int4*>(q_q + (qbase + 3u) * 128u + d16);
        qs0 = q_s[qbase + 0u]; qs1 = q_s[qbase + 1u]; qs2 = q_s[qbase + 2u]; qs3 = q_s[qbase + 3u];
    }

    __shared__ int8_t sm_k[16][128];
    __shared__ float sm_ks[16];
    __shared__ uint32_t sm_h[FUSE_HIST ? (16 * 256) : 1];
    if constexpr (FUSE_HIST) {
        for (int idx = tid; idx < 16 * 256; idx += 128) sm_h[idx] = 0u;
        __syncthreads();
    }

    int load_tk = tid >> 3;
    int load_d16 = (tid & 7) * 16;

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        *reinterpret_cast<int4*>(&sm_k[load_tk][load_d16]) = (load_tk < n_kv)
            ? *reinterpret_cast<const int4*>(kp_q + (size_t)(k_base + load_tk) * 128u + load_d16)
            : make_int4(0, 0, 0, 0);
        if (tid < 16) sm_ks[tid] = (tid < n_kv) ? kp_s[k_base + tid] : 0.0f;
        __syncthreads();

        if (vq) {
            uint32_t sub_mask = 0xFFu << (grp4 * 8);
            for (int tk = 0; tk < n_kv; ++tk) {
                int4 kv = *reinterpret_cast<const int4*>(&sm_k[tk][d16]);
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                a0 = __dp4a(q0.x, kv.x, a0); a0 = __dp4a(q0.y, kv.y, a0); a0 = __dp4a(q0.z, kv.z, a0); a0 = __dp4a(q0.w, kv.w, a0);
                a1 = __dp4a(q1.x, kv.x, a1); a1 = __dp4a(q1.y, kv.y, a1); a1 = __dp4a(q1.z, kv.z, a1); a1 = __dp4a(q1.w, kv.w, a1);
                a2 = __dp4a(q2.x, kv.x, a2); a2 = __dp4a(q2.y, kv.y, a2); a2 = __dp4a(q2.z, kv.z, a2); a2 = __dp4a(q2.w, kv.w, a2);
                a3 = __dp4a(q3.x, kv.x, a3); a3 = __dp4a(q3.y, kv.y, a3); a3 = __dp4a(q3.z, kv.z, a3); a3 = __dp4a(q3.w, kv.w, a3);
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    a0 += __shfl_xor_sync(sub_mask, a0, off);
                    a1 += __shfl_xor_sync(sub_mask, a1, off);
                    a2 += __shfl_xor_sync(sub_mask, a2, off);
                    a3 += __shfl_xor_sync(sub_mask, a3, off);
                }
                if (sub == 0) {
                    int blk = k_base + tk;
                    if (blk < nv_t) {
                        float sc = sm_ks[tk] * (fmaxf(0.0f, (float)a0 * qs0) + fmaxf(0.0f, (float)a1 * qs1)
                                              + fmaxf(0.0f, (float)a2 * qs2) + fmaxf(0.0f, (float)a3 * qs3));
                        uint16_t u16 = cqsa_f32_to_u16_nonneg(sc);
                        scores[(size_t)t_sub * (size_t)score_stride + (size_t)blk] = u16;
                        if constexpr (FUSE_HIST) {
                            atomicAdd(&sm_h[(t_sub << 8) + (u16 >> 7)], 1u);
                        }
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

__global__ void rad_cuda_qsa_score_wmma_i8_pool16_k(
    const int8_t* __restrict__ q_q,
    const float* __restrict__ q_s,
    const int8_t* __restrict__ kp_q,
    const float* __restrict__ kp_s,
    uint16_t* __restrict__ scores,
    int pos0, int b_total, int g_off, int ng_cur,
    int kpool, int top_k_blocks, int score_stride, int n_splits
) {
#if __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    int gblk = blockIdx.x * 4;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int h_w = wid & 3;
    int qp_w = wid >> 2;

    int n_grps_tot = (b_total + 15) / 16;
    int g_last = min(n_grps_tot - 1, g_off + gblk + 3);
    if (g_off + gblk >= n_grps_tot) return;
    int nv_cta = (pos0 + g_last * 16) / kpool;
    if (nv_cta <= top_k_blocks) return;

    int nv_max = (pos0 + (n_grps_tot - 1) * 16) / kpool;
    int chunk = (nv_max + n_splits - 1) / n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv_cta, s_beg + chunk);
    if (s_beg >= s_end) return;

    __shared__ signed char sm_q[4][64][128];
    __shared__ signed char sm_k[16][128];
    __shared__ int sm_sc[4][32][16];
    __shared__ float sm_qs[4][64];
    __shared__ float sm_ks[16];

    int t_cta = (g_off + gblk) * 16;
    for (int idx = tid; idx < 4 * 64 * 8; idx += 256) {
        int hq = idx >> 9;
        int mq = (idx >> 3) & 63;
        int d16 = (idx & 7) * 16;
        int t_glob = t_cta + mq;
        *reinterpret_cast<int4*>(&sm_q[hq][mq][d16]) = (t_glob < b_total)
            ? *reinterpret_cast<const int4*>(q_q + ((size_t)t_glob * 4u + (size_t)hq) * 128u + d16)
            : make_int4(0, 0, 0, 0);
    }
    if (tid < 256) {
        int hq = tid >> 6;
        int mq = tid & 63;
        int t_glob = t_cta + mq;
        sm_qs[hq][mq] = (t_glob < b_total) ? q_s[(size_t)t_glob * 4u + (size_t)hq] : 0.0f;
    }
    __syncthreads();

    int load_tk = tid >> 3;
    int load_d16 = (tid & 7) * 16;
    int pair = tid >> 3;
    int sub = tid & 7;
    int qp_r = pair >> 4;
    int tk_r = pair & 15;

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        if (load_tk < 16) {
            *reinterpret_cast<int4*>(&sm_k[load_tk][load_d16]) = (load_tk < n_kv)
                ? *reinterpret_cast<const int4*>(kp_q + (size_t)(k_base + load_tk) * 128u + load_d16)
                : make_int4(0, 0, 0, 0);
        }
        if (tid < 16) sm_ks[tid] = (tid < n_kv) ? kp_s[k_base + tid] : 0.0f;
        __syncthreads();

        for (int pass = 0; pass < 2; ++pass) {
            int q_row_base = pass * 32 + qp_w * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc;
            wmma::fill_fragment(acc, 0);
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, &sm_q[h_w][q_row_base][kk], 128);
                wmma::load_matrix_sync(kb, &sm_k[0][kk], 128);
                wmma::mma_sync(acc, qa, kb, acc);
            }
            wmma::store_matrix_sync(&sm_sc[h_w][qp_w * 16][0], acc, 16, wmma::mem_row_major);
            __syncthreads();

            int lg = pass * 2 + qp_r;
            int g_sub = gblk + lg;
            int g_glob = g_off + g_sub;
            int blk = k_base + tk_r;
            int nv_g = (pos0 + g_glob * 16) / kpool;
            float m_sc = 0.0f;
            if (tk_r < n_kv && g_sub < ng_cur && g_glob < n_grps_tot && nv_g > top_k_blocks && blk < nv_g) {
                float ks = sm_ks[tk_r];
                int lm0 = qp_r * 16 + sub * 2;
                int mq0 = pass * 32 + lm0;
                if (t_cta + mq0 < b_total) {
                    float sc0 = ks * (
                        fmaxf(0.0f, (float)sm_sc[0][lm0][tk_r] * sm_qs[0][mq0]) +
                        fmaxf(0.0f, (float)sm_sc[1][lm0][tk_r] * sm_qs[1][mq0]) +
                        fmaxf(0.0f, (float)sm_sc[2][lm0][tk_r] * sm_qs[2][mq0]) +
                        fmaxf(0.0f, (float)sm_sc[3][lm0][tk_r] * sm_qs[3][mq0]));
                    m_sc = fmaxf(m_sc, sc0);
                }
                int lm1 = lm0 + 1;
                int mq1 = mq0 + 1;
                if (t_cta + mq1 < b_total) {
                    float sc1 = ks * (
                        fmaxf(0.0f, (float)sm_sc[0][lm1][tk_r] * sm_qs[0][mq1]) +
                        fmaxf(0.0f, (float)sm_sc[1][lm1][tk_r] * sm_qs[1][mq1]) +
                        fmaxf(0.0f, (float)sm_sc[2][lm1][tk_r] * sm_qs[2][mq1]) +
                        fmaxf(0.0f, (float)sm_sc[3][lm1][tk_r] * sm_qs[3][mq1]));
                    m_sc = fmaxf(m_sc, sc1);
                }
            }
            m_sc = fmaxf(m_sc, __shfl_xor_sync(0xffffffffu, m_sc, 4));
            m_sc = fmaxf(m_sc, __shfl_xor_sync(0xffffffffu, m_sc, 2));
            m_sc = fmaxf(m_sc, __shfl_xor_sync(0xffffffffu, m_sc, 1));
            if (sub == 0 && tk_r < n_kv && g_sub < ng_cur && g_glob < n_grps_tot && nv_g > top_k_blocks && blk < nv_g) {
                scores[(size_t)g_sub * (size_t)score_stride + (size_t)blk] = cqsa_f32_to_u16_nonneg(m_sc);
            }
            __syncthreads();
        }
    }
#endif
}

__global__ void rad_cuda_qsa_score_wmma_i8_q64_k(
    const int8_t* __restrict__ q_q,
    const float* __restrict__ q_s,
    const int8_t* __restrict__ kp_q,
    const float* __restrict__ kp_s,
    uint16_t* __restrict__ scores,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_total, int t_off, int sb_cur,
    int kpool, int top_k_blocks, int is_tree, int score_stride, int n_splits
) {
#if __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int nv_max = (is_tree ? pos0 : (pos0 + b_total)) / kpool;
    if (nv_max <= top_k_blocks) return;

    int qblk = blockIdx.x * 64;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int h_w = wid & 3;
    int qp_w = wid >> 2;
    int chunk = (nv_max + n_splits - 1) / n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv_max, s_beg + chunk);
    if (s_beg >= s_end) return;

    __shared__ signed char sm_q[4][64][128];
    __shared__ signed char sm_k[16][128];
    __shared__ int sm_sc[4][32][16];
    __shared__ float sm_qs[4][64];
    __shared__ float sm_ks[16];

    for (int idx = tid; idx < 4 * 64 * 8; idx += 256) {
        int hq = idx >> 9;
        int mq = (idx >> 3) & 63;
        int d16 = (idx & 7) * 16;
        int t_sub = qblk + mq;
        int t_glob = t_off + t_sub;
        *reinterpret_cast<int4*>(&sm_q[hq][mq][d16]) = (t_sub < sb_cur && t_glob < b_total)
            ? *reinterpret_cast<const int4*>(q_q + ((size_t)t_glob * 4u + (size_t)hq) * 128u + d16)
            : make_int4(0, 0, 0, 0);
    }
    if (tid < 256) {
        int hq = tid >> 6;
        int mq = tid & 63;
        int t_sub = qblk + mq;
        int t_glob = t_off + t_sub;
        sm_qs[hq][mq] = (t_sub < sb_cur && t_glob < b_total) ? q_s[(size_t)t_glob * 4u + (size_t)hq] : 0.0f;
    }
    __syncthreads();

    int load_tk = tid >> 3;
    int load_d16 = (tid & 7) * 16;

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        if (load_tk < 16) {
            *reinterpret_cast<int4*>(&sm_k[load_tk][load_d16]) = (load_tk < n_kv)
                ? *reinterpret_cast<const int4*>(kp_q + (size_t)(k_base + load_tk) * 128u + load_d16)
                : make_int4(0, 0, 0, 0);
        }
        if (tid < 16) sm_ks[tid] = (tid < n_kv) ? kp_s[k_base + tid] : 0.0f;
        __syncthreads();

        for (int pass = 0; pass < 2; ++pass) {
            int q_row_base = pass * 32 + qp_w * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc;
            wmma::fill_fragment(acc, 0);
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> qa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> kb;
                wmma::load_matrix_sync(qa, &sm_q[h_w][q_row_base][kk], 128);
                wmma::load_matrix_sync(kb, &sm_k[0][kk], 128);
                wmma::mma_sync(acc, qa, kb, acc);
            }
            wmma::store_matrix_sync(&sm_sc[h_w][qp_w * 16][0], acc, 16, wmma::mem_row_major);
            __syncthreads();

            for (int idx = tid; idx < 512; idx += 256) {
                int lm = idx >> 4;
                int tk = idx & 15;
                int mq = pass * 32 + lm;
                int t_sub = qblk + mq;
                int t_glob = t_off + t_sub;
                int blk = k_base + tk;
                if (tk < n_kv && t_sub < sb_cur && t_glob < b_total) {
                    int nv_t = (is_tree ? pos0 : (pos0 + t_glob + 1)) / kpool;
                    if (blk < nv_t) {
                        float sc = sm_ks[tk] * (
                            fmaxf(0.0f, (float)sm_sc[0][lm][tk] * sm_qs[0][mq]) +
                            fmaxf(0.0f, (float)sm_sc[1][lm][tk] * sm_qs[1][mq]) +
                            fmaxf(0.0f, (float)sm_sc[2][lm][tk] * sm_qs[2][mq]) +
                            fmaxf(0.0f, (float)sm_sc[3][lm][tk] * sm_qs[3][mq]));
                        scores[(size_t)t_sub * (size_t)score_stride + (size_t)blk] = cqsa_f32_to_u16_nonneg(sc);
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
}

template <bool FUSE_HIST, bool POOL_MAX = false>
__global__ void rad_cuda_qsa_score_wmma_i8_k(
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
#if __CUDA_ARCH__ >= 750
    using namespace nvcuda;
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int nv_max = (is_tree ? pos0 : (pos0 + b_total)) / kpool;
    if (nv_max <= top_k_blocks) return;

    int qblk = blockIdx.x * 16;
    int sp = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int chunk = (nv_max + n_splits - 1) / n_splits;
    int s_beg = sp * chunk;
    int s_end = min(nv_max, s_beg + chunk);
    if (s_beg >= s_end) return;

    __shared__ signed char sm_q[4][16][128];
    __shared__ signed char sm_k[16][128];
    __shared__ int sm_sc[4][16][16];
    __shared__ float sm_qs[4][16];
    __shared__ float sm_ks[16];
    __shared__ uint32_t sm_h[FUSE_HIST ? (POOL_MAX ? 256 : (16 * 256)) : 1];

    if constexpr (FUSE_HIST) {
        int h_n = POOL_MAX ? 256 : (16 * 256);
        for (int idx = tid; idx < h_n; idx += 128) sm_h[idx] = 0u;
    }
    for (int idx = tid; idx < 4 * 16 * 8; idx += 128) {
        int hq = idx >> 7;
        int mq = (idx >> 3) & 15;
        int d16 = (idx & 7) * 16;
        int t_sub = qblk + mq;
        int t_glob = t_off + t_sub;
        *reinterpret_cast<int4*>(&sm_q[hq][mq][d16]) = (t_sub < sb_cur && t_glob < b_total)
            ? *reinterpret_cast<const int4*>(q_q + ((size_t)t_glob * 4u + (size_t)hq) * 128u + d16)
            : make_int4(0, 0, 0, 0);
    }
    if (tid < 64) {
        int hq = tid >> 4;
        int mq = tid & 15;
        int t_sub = qblk + mq;
        int t_glob = t_off + t_sub;
        sm_qs[hq][mq] = (t_sub < sb_cur && t_glob < b_total) ? q_s[(size_t)t_glob * 4u + (size_t)hq] : 0.0f;
    }
    __syncthreads();

    int load_tk = tid >> 3;
    int load_d16 = (tid & 7) * 16;

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        *reinterpret_cast<int4*>(&sm_k[load_tk][load_d16]) = (load_tk < n_kv)
            ? *reinterpret_cast<const int4*>(kp_q + (size_t)(k_base + load_tk) * 128u + load_d16)
            : make_int4(0, 0, 0, 0);
        if (tid < 16) sm_ks[tid] = (tid < n_kv) ? kp_s[k_base + tid] : 0.0f;
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, int> acc;
        wmma::fill_fragment(acc, 0);
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> kb;
            wmma::load_matrix_sync(qa, &sm_q[wid][0][kk], 128);
            wmma::load_matrix_sync(kb, &sm_k[0][kk], 128);
            wmma::mma_sync(acc, qa, kb, acc);
        }
        wmma::store_matrix_sync(&sm_sc[wid][0][0], acc, 16, wmma::mem_row_major);
        __syncthreads();

        if constexpr (POOL_MAX) {
            if (tid < n_kv) {
                int blk = k_base + tid;
                int nv_t = pos0 / kpool;
                if (blk < nv_t) {
                    float best_sc = 0.0f;
                    int mq_lim = sb_cur < 16 ? sb_cur : 16;
                    for (int mq = 0; mq < mq_lim; ++mq) {
                        float sc =
                            fmaxf(0.0f, (float)sm_sc[0][mq][tid] * sm_qs[0][mq]) +
                            fmaxf(0.0f, (float)sm_sc[1][mq][tid] * sm_qs[1][mq]) +
                            fmaxf(0.0f, (float)sm_sc[2][mq][tid] * sm_qs[2][mq]) +
                            fmaxf(0.0f, (float)sm_sc[3][mq][tid] * sm_qs[3][mq]);
                        if (sc > best_sc) best_sc = sc;
                    }
                    uint16_t u16 = cqsa_f32_to_u16_nonneg(best_sc * sm_ks[tid]);
                    scores[(size_t)blk] = u16;
                    if constexpr (FUSE_HIST) {
                        atomicAdd(&sm_h[u16 >> 7], 1u);
                    }
                }
            }
        } else {
            for (int idx = tid; idx < 256; idx += 128) {
                int mq = idx >> 4;
                int tk = idx & 15;
                int t_sub = qblk + mq;
                int t_glob = t_off + t_sub;
                int blk = k_base + tk;
                if (tk < n_kv && t_sub < sb_cur && t_glob < b_total) {
                    int nv_t = (is_tree ? pos0 : (pos0 + t_glob + 1)) / kpool;
                    if (blk < nv_t) {
                        float sc = sm_ks[tk] * (
                            fmaxf(0.0f, (float)sm_sc[0][mq][tk] * sm_qs[0][mq]) +
                            fmaxf(0.0f, (float)sm_sc[1][mq][tk] * sm_qs[1][mq]) +
                            fmaxf(0.0f, (float)sm_sc[2][mq][tk] * sm_qs[2][mq]) +
                            fmaxf(0.0f, (float)sm_sc[3][mq][tk] * sm_qs[3][mq]));
                        uint16_t u16 = cqsa_f32_to_u16_nonneg(sc);
                        scores[(size_t)t_sub * (size_t)score_stride + (size_t)blk] = u16;
                        if constexpr (FUSE_HIST) {
                            atomicAdd(&sm_h[(t_sub << 8) + (u16 >> 7)], 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if constexpr (FUSE_HIST) {
        int h_n = POOL_MAX ? 256 : (sb_cur * 256);
        for (int idx = tid; idx < h_n; idx += 128) {
            uint32_t c = sm_h[idx];
            if (c) atomicAdd(&g_hist[idx], c);
        }
    }
#endif
}

__global__ void rad_cuda_qsa_hist_thr_k(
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
            if (acc + c >= (uint32_t)top_k_blocks) { thr = (uint32_t)k; break; }
            acc += c;
        }
        g_meta[t * 8 + 0] = thr;
        g_meta[t * 8 + 1] = acc;
        g_meta[t * 8 + 2] = 0u;
        g_meta[t * 8 + 3] = 0u;
    }
}

__global__ void rad_cuda_qsa_filter_par_k(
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
        uint16_t u16 = sc[blk]; uint32_t k1 = u16 >> 7;
        if (k1 > thr1) { uint32_t p = atomicAdd(&g_meta[t * 8 + 2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = blk; }
        else if (k1 == thr1) { uint32_t cp = atomicAdd(&g_meta[t * 8 + 3], 1u); if (cp < (uint32_t)score_stride) cdst[cp] = (((uint32_t)(u16 & 127u)) << 24) | (uint32_t)blk; }
    }
    int v_end = s_end & ~7;
    for (int blk = v_beg + tid * 8; blk < v_end; blk += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(sc + blk);
        const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint16_t u16 = u[j]; uint32_t k1 = u16 >> 7;
            if (k1 > thr1) { uint32_t p = atomicAdd(&g_meta[t * 8 + 2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = blk + j; }
            else if (k1 == thr1) { uint32_t cp = atomicAdd(&g_meta[t * 8 + 3], 1u); if (cp < (uint32_t)score_stride) cdst[cp] = (((uint32_t)(u16 & 127u)) << 24) | (uint32_t)(blk + j); }
        }
    }
    for (int blk = max(v_beg, v_end) + tid; blk < s_end; blk += 256) {
        uint16_t u16 = sc[blk]; uint32_t k1 = u16 >> 7;
        if (k1 > thr1) { uint32_t p = atomicAdd(&g_meta[t * 8 + 2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = blk; }
        else if (k1 == thr1) { uint32_t cp = atomicAdd(&g_meta[t * 8 + 3], 1u); if (cp < (uint32_t)score_stride) cdst[cp] = (((uint32_t)(u16 & 127u)) << 24) | (uint32_t)blk; }
    }
}

__global__ void rad_cuda_qsa_cand_finish_k(
    const uint32_t* __restrict__ g_cand,
    uint32_t* __restrict__ g_meta,
    int* __restrict__ out_top_blocks,
    int* __restrict__ out_n_sel,
    int b_cnt, int top_k_blocks, int score_stride
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    if (t >= b_cnt || g_meta[t * 8 + 0] >= 256u) return;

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

        for (uint32_t i = tid; i < cand_cnt; i += 256u) atomicAdd(&sm_h[csrc[i] >> 24], 1u);
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u, thr2 = 0u;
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

__global__ void rad_cuda_qsa_radix_top_pool16_k(
    const uint16_t* __restrict__ scores,
    int* __restrict__ out_top_blocks,
    int* __restrict__ out_n_sel,
    int pos0, int g_off, int ng_cur,
    int kpool, int top_k_blocks, int score_stride
) {
    int g_sub = blockIdx.x;
    if (g_sub >= ng_cur) return;
    int g_glob = g_off + g_sub;
    int tid = threadIdx.x;

    int nv = (pos0 + g_glob * 16) / kpool;
    if (nv <= top_k_blocks) {
        if (tid == 0) out_n_sel[g_glob] = -1;
        return;
    }

    const uint16_t* sc = scores + (size_t)g_sub * (size_t)score_stride;
    int* dst = out_top_blocks + (size_t)g_glob * (size_t)top_k_blocks;

    __shared__ uint32_t sm_h[256];
    __shared__ uint32_t sm_meta[5];
    __shared__ uint32_t sm_cand[2048];
    sm_h[tid] = 0u;
    if (tid < 5) sm_meta[tid] = 0u;
    __syncthreads();

    int nv8 = nv & ~7;
    uint32_t zc = 0u;
    for (int b = tid * 8; b < nv8; b += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(sc + b);
        const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) { uint16_t x = u[j]; if (x < 128u) ++zc; else atomicAdd(&sm_h[x >> 7], 1u); }
    }
    for (int b = nv8 + tid; b < nv; b += 256) { uint16_t x = sc[b]; if (x < 128u) ++zc; else atomicAdd(&sm_h[x >> 7], 1u); }
    for (int off = 16; off > 0; off >>= 1) zc += __shfl_xor_sync(0xFFFFFFFFu, zc, off);
    if ((tid & 31) == 0 && zc) atomicAdd(&sm_h[0], zc);
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u, thr = 0u;
        for (int k = 255; k >= 0; --k) { uint32_t c = sm_h[k]; if (acc + c >= (uint32_t)top_k_blocks) { thr = (uint32_t)k; break; } acc += c; }
        sm_meta[0] = thr; sm_meta[1] = acc; sm_meta[2] = 0u; sm_meta[4] = 0u;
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
            uint16_t u16 = u[j]; uint32_t k1 = u16 >> 7;
            if (k1 > thr1) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = b + j; }
            else if (k1 == thr1) { uint32_t k2 = u16 & 127u; atomicAdd(&sm_h[k2], 1u); uint32_t ci = atomicAdd(&sm_meta[4], 1u); if (ci < 2048u) sm_cand[ci] = (k2 << 24) | (uint32_t)(b + j); }
        }
    }
    for (int b = nv8 + tid; b < nv; b += 256) {
        uint16_t u16 = sc[b]; uint32_t k1 = u16 >> 7;
        if (k1 > thr1) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = b; }
        else if (k1 == thr1) { uint32_t k2 = u16 & 127u; atomicAdd(&sm_h[k2], 1u); uint32_t ci = atomicAdd(&sm_meta[4], 1u); if (ci < 2048u) sm_cand[ci] = (k2 << 24) | (uint32_t)b; }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = (uint32_t)top_k_blocks - gt1, acc = 0u, thr2 = 0u;
        for (int k = 127; k >= 0; --k) { uint32_t c = sm_h[k]; if (acc + c >= rem) { thr2 = (uint32_t)k; break; } acc += c; }
        sm_meta[3] = thr2;
    }
    __syncthreads();

    uint32_t thr2 = sm_meta[3];
    uint32_t n_cand = sm_meta[4];
    if (n_cand <= 2048u) {
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            uint32_t pack = sm_cand[i];
            if ((pack >> 24) > thr2) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = (int)(pack & 0xFFFFFFu); }
        }
        __syncthreads();
        if (sm_meta[2] < (uint32_t)top_k_blocks) {
            for (uint32_t i = tid; i < n_cand; i += 256u) {
                if (sm_meta[2] >= (uint32_t)top_k_blocks) break;
                uint32_t pack = sm_cand[i];
                if ((pack >> 24) == thr2) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = (int)(pack & 0xFFFFFFu); }
            }
        }
    } else {
        for (int b = tid * 8; b < nv8; b += 256 * 8) {
            uint4 v = *reinterpret_cast<const uint4*>(sc + b);
            const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
            for (int j = 0; j < 8; ++j) { if ((u[j] >> 7) == thr1 && (u[j] & 127u) > thr2) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = b + j; } }
        }
        for (int b = nv8 + tid; b < nv; b += 256) { if ((sc[b] >> 7) == thr1 && (sc[b] & 127u) > thr2) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = b; } }
        __syncthreads();
        if (sm_meta[2] < (uint32_t)top_k_blocks) {
            for (int b = tid; b < nv; b += 256) { if (sm_meta[2] >= (uint32_t)top_k_blocks) break; if ((sc[b] >> 7) == thr1 && (sc[b] & 127u) == thr2) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = b; } }
        }
    }
    __syncthreads();
    if (tid == 0) out_n_sel[g_glob] = top_k_blocks;
}

__global__ void rad_cuda_qsa_radix_top_k(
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
    uint32_t zc = 0u;
    for (int b = tid * 8; b < nv8; b += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(sc + b);
        const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) { uint16_t x = u[j]; if (x < 128u) ++zc; else atomicAdd(&sm_h[x >> 7], 1u); }
    }
    for (int b = nv8 + tid; b < nv; b += 256) { uint16_t x = sc[b]; if (x < 128u) ++zc; else atomicAdd(&sm_h[x >> 7], 1u); }
    for (int off = 16; off > 0; off >>= 1) zc += __shfl_xor_sync(0xFFFFFFFFu, zc, off);
    if ((tid & 31) == 0 && zc) atomicAdd(&sm_h[0], zc);
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u, thr = 0u;
        for (int k = 255; k >= 0; --k) { uint32_t c = sm_h[k]; if (acc + c >= (uint32_t)top_k_blocks) { thr = (uint32_t)k; break; } acc += c; }
        sm_meta[0] = thr; sm_meta[1] = acc; sm_meta[2] = 0u; sm_meta[4] = 0u;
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
            uint16_t u16 = u[j]; uint32_t k1 = u16 >> 7;
            if (k1 > thr1) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = b + j; }
            else if (k1 == thr1) { uint32_t k2 = u16 & 127u; atomicAdd(&sm_h[k2], 1u); uint32_t ci = atomicAdd(&sm_meta[4], 1u); if (ci < 2048u) sm_cand[ci] = (k2 << 24) | (uint32_t)(b + j); }
        }
    }
    for (int b = nv8 + tid; b < nv; b += 256) {
        uint16_t u16 = sc[b]; uint32_t k1 = u16 >> 7;
        if (k1 > thr1) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = b; }
        else if (k1 == thr1) { uint32_t k2 = u16 & 127u; atomicAdd(&sm_h[k2], 1u); uint32_t ci = atomicAdd(&sm_meta[4], 1u); if (ci < 2048u) sm_cand[ci] = (k2 << 24) | (uint32_t)b; }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = (uint32_t)top_k_blocks - gt1, acc = 0u, thr2 = 0u;
        for (int k = 127; k >= 0; --k) { uint32_t c = sm_h[k]; if (acc + c >= rem) { thr2 = (uint32_t)k; break; } acc += c; }
        sm_meta[3] = thr2;
    }
    __syncthreads();

    uint32_t thr2 = sm_meta[3];
    uint32_t n_cand = sm_meta[4];
    if (n_cand <= 2048u) {
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            uint32_t pack = sm_cand[i];
            if ((pack >> 24) > thr2) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = (int)(pack & 0xFFFFFFu); }
        }
        __syncthreads();
        if (sm_meta[2] < (uint32_t)top_k_blocks) {
            for (uint32_t i = tid; i < n_cand; i += 256u) {
                if (sm_meta[2] >= (uint32_t)top_k_blocks) break;
                uint32_t pack = sm_cand[i];
                if ((pack >> 24) == thr2) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = (int)(pack & 0xFFFFFFu); }
            }
        }
    } else {
        for (int b = tid * 8; b < nv8; b += 256 * 8) {
            uint4 v = *reinterpret_cast<const uint4*>(sc + b);
            const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
            for (int j = 0; j < 8; ++j) { if ((u[j] >> 7) == thr1 && (u[j] & 127u) > thr2) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = b + j; } }
        }
        for (int b = nv8 + tid; b < nv; b += 256) { if ((sc[b] >> 7) == thr1 && (sc[b] & 127u) > thr2) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = b; } }
        __syncthreads();
        if (sm_meta[2] < (uint32_t)top_k_blocks) {
            for (int b = tid; b < nv; b += 256) { if (sm_meta[2] >= (uint32_t)top_k_blocks) break; if ((sc[b] >> 7) == thr1 && (sc[b] & 127u) == thr2) { uint32_t p = atomicAdd(&sm_meta[2], 1u); if (p < (uint32_t)top_k_blocks) dst[p] = b; } }
        }
    }
    __syncthreads();
    if (tid == 0) out_n_sel[t_glob] = top_k_blocks;
}

template <int QG, int HT_SZ, int STRIDE>
__global__ void rad_cuda_qsa_group_union_small_k(
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    uint32_t* __restrict__ grp_union,
    int* __restrict__ grp_union_cnt,
    int b_cnt, int top_k_blocks
) {
    int grp = blockIdx.x;
    int t0 = grp * QG;
    int tid = threadIdx.x;
    if (t0 >= b_cnt) return;
    int ng = min(QG, b_cnt - t0);
    __shared__ int sm_dense;
    if (tid == 0) {
        int d = 0;
        for (int g = 0; g < ng; ++g) if (n_sel[t0 + g] <= 0) { d = 1; break; }
        sm_dense = d;
    }
    __syncthreads();
    if (sm_dense) { if (tid == 0) grp_union_cnt[grp] = -1; return; }
    __shared__ uint32_t sm_ht[HT_SZ];
    __shared__ uint32_t sm_cnt;
    for (int i = tid; i < HT_SZ; i += 256) sm_ht[i] = 0xFFFFFFFFu;
    if (tid == 0) sm_cnt = 0u;
    __syncthreads();
    for (int g = 0; g < ng; ++g) {
        int ns = n_sel[t0 + g];
        const int* src = top_blocks + (size_t)(t0 + g) * (size_t)top_k_blocks;
        uint32_t bit = 1u << (uint32_t)g;
        for (int i = tid; i < ns; i += 256) {
            uint32_t blk = (uint32_t)src[i];
            uint32_t key = blk << 8;
            uint32_t h = (blk * 2654435761u) & (uint32_t)(HT_SZ - 1);
            for (int step = 0; step < HT_SZ; ++step) {
                uint32_t slot = (h + (uint32_t)step) & (uint32_t)(HT_SZ - 1);
                uint32_t cur = sm_ht[slot];
                if ((cur & 0xFFFFFF00u) == key) { atomicOr(&sm_ht[slot], bit); break; }
                if (cur == 0xFFFFFFFFu) {
                    uint32_t old = atomicCAS(&sm_ht[slot], 0xFFFFFFFFu, key | bit);
                    if (old == 0xFFFFFFFFu) break;
                    if ((old & 0xFFFFFF00u) == key) { atomicOr(&sm_ht[slot], bit); break; }
                }
            }
        }
    }
    __syncthreads();
    uint32_t* out_u = grp_union + (size_t)grp * (size_t)STRIDE;
    for (int i = tid; i < HT_SZ; i += 256) {
        uint32_t v = sm_ht[i];
        if (v != 0xFFFFFFFFu) {
            uint32_t idx = atomicAdd(&sm_cnt, 1u);
            if (idx < (uint32_t)STRIDE) out_u[idx] = v;
        }
    }
    __syncthreads();
    if (tid == 0) grp_union_cnt[grp] = (int)(sm_cnt < (uint32_t)STRIDE ? sm_cnt : (uint32_t)STRIDE);
}

__global__ void rad_cuda_qsa_pack_shared_union_k(
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    uint32_t* __restrict__ grp_union,
    int* __restrict__ grp_union_cnt,
    int top_k_blocks
) {
    int ns = n_sel[0];
    int lim = (ns < top_k_blocks) ? ns : top_k_blocks;
    if (threadIdx.x == 0) grp_union_cnt[0] = (ns <= 0) ? -1 : lim;
    if (ns <= 0) return;
    for (int i = threadIdx.x; i < lim; i += 256) {
        grp_union[i] = (((uint32_t)top_blocks[i]) << 8) | 0xFFu;
    }
}

__global__ void rad_cuda_qsa_group_union16_k(
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    uint32_t* __restrict__ grp_union,
    int* __restrict__ grp_union_cnt,
    int b_cnt, int top_k_blocks
) {
    int grp = blockIdx.x;
    int t0 = grp * 16;
    int tid = threadIdx.x;
    if (t0 >= b_cnt) return;
    int ng = min(16, b_cnt - t0);
    __shared__ int sm_dense;
    if (tid == 0) {
        int d = 0;
        for (int g = 0; g < ng; ++g) if (n_sel[t0 + g] <= 0) { d = 1; break; }
        sm_dense = d;
    }
    __syncthreads();
    if (sm_dense) {
        if (tid == 0) grp_union_cnt[grp] = -1;
        return;
    }
    __shared__ uint32_t sm_ht[8192];
    __shared__ uint32_t sm_cnt;
    __shared__ int sm_ovf;
    for (int i = tid; i < 8192; i += 256) sm_ht[i] = 0xFFFFFFFFu;
    if (tid == 0) { sm_cnt = 0u; sm_ovf = 0; }
    __syncthreads();
    for (int g = 0; g < ng; ++g) {
        int ns = n_sel[t0 + g];
        const int* src = top_blocks + (size_t)(t0 + g) * (size_t)top_k_blocks;
        uint32_t bit = 1u << (uint32_t)g;
        for (int i = tid; i < ns; i += 256) {
            uint32_t blk = (uint32_t)src[i];
            uint32_t key = blk << 16;
            uint32_t h = (blk * 2654435761u) & 8191u;
            bool ok = false;
            for (int step = 0; step < 8192; ++step) {
                uint32_t slot = (h + (uint32_t)step) & 8191u;
                uint32_t cur = sm_ht[slot];
                if ((cur & 0xFFFF0000u) == key) { atomicOr(&sm_ht[slot], bit); ok = true; break; }
                if (cur == 0xFFFFFFFFu) {
                    uint32_t old = atomicCAS(&sm_ht[slot], 0xFFFFFFFFu, key | bit);
                    if (old == 0xFFFFFFFFu) { ok = true; break; }
                    if ((old & 0xFFFF0000u) == key) { atomicOr(&sm_ht[slot], bit); ok = true; break; }
                }
            }
            if (!ok) atomicExch(&sm_ovf, 1);
        }
    }
    __syncthreads();
    if (sm_ovf) {
        if (tid == 0) grp_union_cnt[grp] = -1;
        return;
    }
    uint32_t* out_u = grp_union + (size_t)grp * 8192u;
    for (int i = tid; i < 8192; i += 256) {
        uint32_t v = sm_ht[i];
        if (v != 0xFFFFFFFFu) {
            uint32_t idx = atomicAdd(&sm_cnt, 1u);
            if (idx < 8192u) out_u[idx] = v;
        }
    }
    __syncthreads();
    if (tid == 0) grp_union_cnt[grp] = (sm_cnt <= 8192u) ? (int)sm_cnt : -1;
}

__global__ void rad_cuda_qsa_gqa_f16_b1_dh256_k(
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
    if (kh >= n_head_kv) return;
    bool vq = (wid < gqa);
    int h = vq ? (kh * gqa + wid) : 0;

    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int end_tok = pos0 + 1;
    int nv_t = end_tok / kpool;
    int nsel = n_sel[0];
    bool use_sparse = (nsel > 0);
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : QSA_LOG2E);
    size_t stride_kv = (size_t)n_head_kv * 256u;

    float qr[8], oa[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qr[i] = vq ? (Q[(size_t)h * 256u + lane * 8 + i] * q_scale) : 0.0f;
        oa[i] = 0.0f;
    }
    float mq = -1e30f, lq = 0.0f;

    __shared__ __half sm_k[16][264];
    __shared__ int sm_tpos[16];
    __shared__ uint32_t sm_vneed;
    int d8 = lane * 8;

    auto proc_tile = [&](int n_kv) {
        if (tid == 0) sm_vneed = 0u;
        __syncthreads();
        float sc[16];
        float tmax = -1e30f;
        if (vq) {
            for (int tk = 0; tk < n_kv; ++tk) {
                int ks = sm_tpos[tk];
                if (ks >= 0) {
                    uint4 kv = *reinterpret_cast<const uint4*>(&sm_k[tk][d8]);
                    const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __half22float2(kh2[i]);
                        dot = fmaf(qr[i * 2], f.x, fmaf(qr[i * 2 + 1], f.y, dot));
                    }
                    dot = cqsa_warp_sum32(dot);
                    if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * QSA_LOG2E;
                    sc[tk] = dot;
                    tmax = fmaxf(tmax, dot);
                } else {
                    sc[tk] = -1e30f;
                }
            }
        }
        float m_new = fmaxf(mq, tmax);
        uint32_t my_need = 0u;
        if (vq && tmax > -1e29f && tmax >= m_new - 24.0f) {
            float thr = m_new - 24.0f;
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
                *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = *reinterpret_cast<const uint4*>(V_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + d8);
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
                    uint4 vv = *reinterpret_cast<const uint4*>(&sm_k[tk][d8]);
                    const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __half22float2(vh2[i]);
                        oa[i * 2] = fmaf(w, f.x, oa[i * 2]);
                        oa[i * 2 + 1] = fmaf(w, f.y, oa[i * 2 + 1]);
                    }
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
            for (int sub = 0; sub < 2; ++sub) {
                int tk = wid + sub * 8;
                if (tk < n_kv) *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = *reinterpret_cast<const uint4*>(K_cache + (size_t)(kb + tk) * stride_kv + (size_t)kh * 256u + d8);
            }
            proc_tile(n_kv);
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
            for (int sub = 0; sub < 2; ++sub) {
                int tk = wid + sub * 8;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0) *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = *reinterpret_cast<const uint4*>(K_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + d8);
            }
            proc_tile(n_kv);
        }
        if (sp == 0) {
            int tail_beg = nv_t * kpool;
            if (tail_beg < end_tok) {
                int n_kv = min(16, end_tok - tail_beg);
                if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (tail_beg + tid) : -1;
                for (int sub = 0; sub < 2; ++sub) {
                    int tk = wid + sub * 8;
                    if (tk < n_kv) *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = *reinterpret_cast<const uint4*>(K_cache + (size_t)(tail_beg + tk) * stride_kv + (size_t)kh * 256u + d8);
                }
                proc_tile(n_kv);
            }
        }
    }

    if (vq) {
        size_t sidx = (size_t)h * (size_t)n_splits + (size_t)sp;
        if (lane == 0) { sk_m[sidx] = mq; sk_l[sidx] = lq; }
        if (lq > 0.0f) {
            float* op = sk_o + sidx * 256u + d8;
#pragma unroll
            for (int i = 0; i < 8; ++i) op[i] = oa[i];
        }
    }
}

template <bool SPLIT_K>
__global__ void rad_cuda_qsa_gqa_f16_union8_dh256_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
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
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : QSA_LOG2E);
    size_t stride_q = (size_t)n_head * 256u;
    size_t stride_kv = (size_t)n_head_kv * 256u;
    int d8 = lane * 8;

    float qr[8], oa[8];
    const float* qp = vq ? (Q + (size_t)q_idx * stride_q + (size_t)h * 256u + d8) : nullptr;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qr[i] = vq ? (qp[i] * q_scale) : 0.0f;
        oa[i] = 0.0f;
    }
    float mq = -1e30f, lq = 0.0f;

    __shared__ __half sm_k[16][264];
    __shared__ int sm_tpos[16];
    __shared__ uint8_t sm_tmask[16];
    __shared__ uint32_t sm_vneed;
    uint8_t my_bit = (uint8_t)(1u << (uint32_t)wid);

    auto proc_tile = [&](int n_kv, bool check_mask) {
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
                    uint4 kv = *reinterpret_cast<const uint4*>(&sm_k[tk][d8]);
                    const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __half22float2(kh2[i]);
                        dot = fmaf(qr[i * 2], f.x, fmaf(qr[i * 2 + 1], f.y, dot));
                    }
                    dot = cqsa_warp_sum32(dot);
                    if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * QSA_LOG2E;
                    sc[tk] = dot;
                    tmax = fmaxf(tmax, dot);
                } else {
                    sc[tk] = -1e30f;
                }
            }
        }
        float m_new = fmaxf(mq, tmax);
        uint32_t my_need = 0u;
        if (vq && tmax > -1e29f && tmax >= m_new - 24.0f) {
            float thr = m_new - 24.0f;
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
                *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = *reinterpret_cast<const uint4*>(V_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + d8);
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
                    uint4 vv = *reinterpret_cast<const uint4*>(&sm_k[tk][d8]);
                    const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __half22float2(vh2[i]);
                        oa[i * 2] = fmaf(w, f.x, oa[i * 2]);
                        oa[i * 2 + 1] = fmaf(w, f.y, oa[i * 2 + 1]);
                    }
                }
            }
            lq = lq * alpha + ls;
            mq = m_new;
        }
        __syncthreads();
    };

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    if (ucnt < 0) {
        int chunk = SPLIT_K ? ((max_end_tok + n_splits - 1) / n_splits) : max_end_tok;
        int s_beg = SPLIT_K ? (sp * chunk) : 0;
        int s_end = SPLIT_K ? min(max_end_tok, s_beg + chunk) : max_end_tok;
        for (int kb = s_beg; kb < s_end; kb += 16) {
            int n_kv = min(16, s_end - kb);
            if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (kb + tid) : -1;
            for (int sub = 0; sub < 2; ++sub) {
                int tk = wid + sub * 8;
                if (tk < n_kv) *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = *reinterpret_cast<const uint4*>(K_cache + (size_t)(kb + tk) * stride_kv + (size_t)kh * 256u + d8);
            }
            proc_tile(n_kv, false);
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
                } else {
                    sm_tpos[tid] = -1; sm_tmask[tid] = 0u;
                }
            }
            __syncthreads();
            for (int sub = 0; sub < 2; ++sub) {
                int tk = wid + sub * 8;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                if (ks >= 0) *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = *reinterpret_cast<const uint4*>(K_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + d8);
            }
            proc_tile(n_kv, true);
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
                for (int sub = 0; sub < 2; ++sub) {
                    int tk = wid + sub * 8;
                    if (tk < n_kv) *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = *reinterpret_cast<const uint4*>(K_cache + (size_t)(kb + tk) * stride_kv + (size_t)kh * 256u + d8);
                }
                proc_tile(n_kv, true);
            }
        }
    }

    if (vq) {
        if (SPLIT_K) {
            size_t sidx = ((size_t)q_idx * n_head + h) * (size_t)n_splits + (size_t)sp;
            if (lane == 0) { sk_m[sidx] = mq; sk_l[sidx] = lq; }
            if (lq > 0.0f) {
                float* op = sk_o + sidx * 256u + d8;
#pragma unroll
                for (int i = 0; i < 8; ++i) op[i] = oa[i];
            }
        } else {
            float inv_l = (lq > 0.0f) ? (1.0f / lq) : 0.0f;
            float* op = out + (size_t)q_idx * stride_q + (size_t)h * 256u + d8;
#pragma unroll
            for (int i = 0; i < 8; ++i) op[i] = oa[i] * inv_l;
        }
    }
}

__global__ __launch_bounds__(256, 2) void rad_cuda_qsa_gqa8_f16_union8_splitk_dh256_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree, int n_splits
) {
#if __CUDA_ARCH__ >= 800
    int kh = blockIdx.x;
    int grp = blockIdx.y;
    int sp = blockIdx.z;
    int t_blk = grp * 8;
    if (kh >= n_head_kv || t_blk >= b_cnt || sp >= n_splits) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wd = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(8, b_cnt - t_blk);
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    size_t stride_q = (size_t)n_head * 256u;
    size_t stride_kv = (size_t)n_head_kv * 256u;
    int h_base = kh * 8;

    __shared__ __align__(16) __half smQ[64][256];
    __shared__ __align__(16) __half smKV[16][256];
    __shared__ float smS[4][16][16];
    __shared__ __align__(16) __half smP[4][16][16];
    __shared__ float smAlpha[4][16];
    __shared__ int sm_tpos[16];
    __shared__ uint8_t sm_tmask[16];
    __shared__ uint32_t sm_vneed;

    for (int idx = tid; idx < 64 * 32; idx += 256) {
        int r = idx >> 5;
        int c8 = idx & 31;
        int tg = r >> 3;
        int hq = r & 7;
        int c8_swz = c8 ^ (r & 7);
        __half2* dst2 = reinterpret_cast<__half2*>(&smQ[r][c8_swz * 8]);
        if (tg < ng) {
            const float4* qp4 = reinterpret_cast<const float4*>(Q + (size_t)(t_blk + tg) * stride_q + (size_t)(h_base + hq) * 256u + c8 * 8);
            float4 a = qp4[0], b = qp4[1];
            dst2[0] = __float22half2_rn(make_float2(a.x * 0.0625f, a.y * 0.0625f));
            dst2[1] = __float22half2_rn(make_float2(a.z * 0.0625f, a.w * 0.0625f));
            dst2[2] = __float22half2_rn(make_float2(b.x * 0.0625f, b.y * 0.0625f));
            dst2[3] = __float22half2_rn(make_float2(b.z * 0.0625f, b.w * 0.0625f));
        } else {
            *reinterpret_cast<uint4*>(dst2) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    int tok0 = wm * 2;
    int tok1 = wm * 2 + 1;
    bool vq0 = (tok0 < ng);
    bool vq1 = (tok1 < ng);
    int q_idx0 = t_blk + tok0;
    int q_idx1 = t_blk + tok1;
    int q_pos0 = pos0 + q_idx0;
    int q_pos1 = pos0 + q_idx1;
    uint64_t anc0 = (vq0 && is_tree && d_tree_anc != nullptr) ? d_tree_anc[q_idx0] : ~0ULL;
    uint64_t anc1 = (vq1 && is_tree && d_tree_anc != nullptr) ? d_tree_anc[q_idx1] : ~0ULL;
    uint8_t bit0 = (uint8_t)(1u << (uint32_t)tok0);
    uint8_t bit1 = (uint8_t)(1u << (uint32_t)tok1);
    float mq0 = -1e30f, lq0 = 0.0f;
    float mq1 = -1e30f, lq1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) { o0[j] = 0.0f; o1[j] = 0.0f; o2[j] = 0.0f; o3[j] = 0.0f; }

    auto proc_tile = [&](int n_kv, bool check_mask) {
        if (tid == 0) sm_vneed = 0u;
        __syncthreads();
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        if (vq0) {
            int qr = wm * 16 + (lane & 15);
            int kr = (lane >> 4) * 8 + (lane & 7);
            int q_sub = lane >> 4;
            int k_sub = (lane >> 3) & 1;
            int c_start = wd * 16;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int c8q = c_start + ks * 2 + q_sub;
                int c8k = c_start + ks * 2 + k_sub;
                uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(c8q ^ (qr & 7)) * 8]));
                uint32_t ka_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smKV[kr][(c8k ^ (kr & 7)) * 8]));
                uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ka_addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(s0), "=f"(s1), "=f"(s2), "=f"(s3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b10), "f"(s0), "f"(s1), "f"(s2), "f"(s3));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(s4), "=f"(s5), "=f"(s6), "=f"(s7) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b01), "r"(b11), "f"(s4), "f"(s5), "f"(s6), "f"(s7));
            }
            if (wd == 1) {
                int c0 = tid4 * 2;
                smS[wm][gid][c0] = s0; smS[wm][gid][c0 + 1] = s1;
                smS[wm][gid + 8][c0] = s2; smS[wm][gid + 8][c0 + 1] = s3;
                smS[wm][gid][8 + c0] = s4; smS[wm][gid][8 + c0 + 1] = s5;
                smS[wm][gid + 8][8 + c0] = s6; smS[wm][gid + 8][8 + c0 + 1] = s7;
            }
        }
        __syncthreads();
        if (wd == 0) {
            int c0 = tid4 * 2;
            uint32_t qm = 0xFu << (gid * 4);
            uint32_t my_need_mask = 0u;
            auto eval_row = [&](bool vq, int q_pos, uint64_t anc, uint8_t bit, int r_sm, float& mq, float& lq, float v0, float v1, float v2, float v3) {
                if (!vq) {
                    smP[wm][r_sm][c0] = __float2half(0.0f); smP[wm][r_sm][c0 + 1] = __float2half(0.0f);
                    smP[wm][r_sm][8 + c0] = __float2half(0.0f); smP[wm][r_sm][8 + c0 + 1] = __float2half(0.0f);
                    if (tid4 == 0) smAlpha[wm][r_sm] = 1.0f;
                    return;
                }
                int cs[4] = {c0, c0 + 1, 8 + c0, 8 + c0 + 1};
                float sv[4] = {v0 + smS[wm][r_sm][c0], v1 + smS[wm][r_sm][c0 + 1], v2 + smS[wm][r_sm][8 + c0], v3 + smS[wm][r_sm][8 + c0 + 1]};
                float tmax = -1e30f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int c = cs[i];
                    int ks = (c < n_kv) ? sm_tpos[c] : -1;
                    bool ok = (ks >= 0);
                    if (ok && check_mask && ((sm_tmask[c] & bit) == 0u)) ok = false;
                    if (ok) {
                        if (is_tree) { if (ks >= pos0 && (((anc >> (uint32_t)(ks - pos0)) & 1ULL) == 0ULL)) ok = false; }
                        else { if (ks > q_pos) ok = false; }
                    }
                    if (ok) {
                        float sc = sv[i];
                        if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                        sv[i] = sc * QSA_LOG2E;
                        tmax = fmaxf(tmax, sv[i]);
                    } else {
                        sv[i] = -1e30f;
                    }
                }
                tmax = fmaxf(tmax, __shfl_xor_sync(qm, tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor_sync(qm, tmax, 1));
                float new_m = fmaxf(mq, tmax);
                if (tmax > -1e29f && tmax >= new_m - 24.0f) {
                    float alpha = (mq > -1e29f) ? ((new_m > mq) ? exp2f(mq - new_m) : 1.0f) : 0.0f;
                    float thr = new_m - 24.0f;
                    float ls = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float p = 0.0f;
                        if (sv[i] >= thr) {
                            p = exp2f(sv[i] - new_m);
                            ls += p;
                            my_need_mask |= (1u << cs[i]);
                        }
                        smP[wm][r_sm][cs[i]] = __float2half(p);
                    }
                    ls += __shfl_xor_sync(qm, ls, 2);
                    ls += __shfl_xor_sync(qm, ls, 1);
                    lq = lq * alpha + ls;
                    mq = new_m;
                    if (tid4 == 0) smAlpha[wm][r_sm] = alpha;
                } else {
                    smP[wm][r_sm][c0] = __float2half(0.0f); smP[wm][r_sm][c0 + 1] = __float2half(0.0f);
                    smP[wm][r_sm][8 + c0] = __float2half(0.0f); smP[wm][r_sm][8 + c0 + 1] = __float2half(0.0f);
                    if (tid4 == 0) smAlpha[wm][r_sm] = 1.0f;
                }
            };
            eval_row(vq0, q_pos0, anc0, bit0, gid, mq0, lq0, s0, s1, s4, s5);
            eval_row(vq1, q_pos1, anc1, bit1, gid + 8, mq1, lq1, s2, s3, s6, s7);
            if (my_need_mask) atomicOr(&sm_vneed, my_need_mask);
        }
        __syncthreads();
        uint32_t vneed = sm_vneed;
        if (vneed == 0u) return;
        for (int sub = 0; sub < 2; ++sub) {
            int tk = wid + sub * 8;
            int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
            int c8_swz = lane ^ (tk & 7);
            if (ks >= 0 && ((vneed >> tk) & 1u)) {
                *reinterpret_cast<uint4*>(&smKV[tk][c8_swz * 8]) = *reinterpret_cast<const uint4*>(V_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + lane * 8);
            } else {
                *reinterpret_cast<uint4*>(&smKV[tk][c8_swz * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        if (vq0) {
            float a0 = smAlpha[wm][gid];
            float a1 = smAlpha[wm][gid + 8];
            if (a0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o0[j] *= a0; o1[j] *= a0; }
            }
            if (vq1 && a1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o2[j] *= a1; o3[j] *= a1; }
            }
            uint32_t pa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smP[wm][lane & 15][(lane >> 4) * 8]));
            uint32_t pa0, pa1, pa2, pa3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(pa0), "=r"(pa1), "=r"(pa2), "=r"(pa3) : "r"(pa_addr));
            int vr = lane & 15;
            int v_sub = lane >> 4;
            int c_start = wd * 16;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int c8v = c_start + dt * 2 + v_sub;
                uint32_t va_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smKV[vr][(c8v ^ (vr & 7)) * 8]));
                uint32_t v00, v10, v01, v11;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(v00), "=r"(v10), "=r"(v01), "=r"(v11) : "r"(va_addr));
                int j0 = dt * 2;
                int j1 = j0 + 1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(o0[j0]), "=f"(o1[j0]), "=f"(o2[j0]), "=f"(o3[j0]) : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(v00), "r"(v10), "f"(o0[j0]), "f"(o1[j0]), "f"(o2[j0]), "f"(o3[j0]));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(o0[j1]), "=f"(o1[j1]), "=f"(o2[j1]), "=f"(o3[j1]) : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(v01), "r"(v11), "f"(o0[j1]), "f"(o1[j1]), "f"(o2[j1]), "f"(o3[j1]));
            }
        }
        __syncthreads();
    };

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    if (ucnt < 0) {
        int chunk = (max_end_tok + n_splits - 1) / n_splits;
        int s_beg = sp * chunk;
        int s_end = min(max_end_tok, s_beg + chunk);
        for (int kb = s_beg; kb < s_end; kb += 16) {
            int n_kv = min(16, s_end - kb);
            if (tid < 16) sm_tpos[tid] = (tid < n_kv) ? (kb + tid) : -1;
            for (int sub = 0; sub < 2; ++sub) {
                int tk = wid + sub * 8;
                int c8_swz = lane ^ (tk & 7);
                if (tk < n_kv) *reinterpret_cast<uint4*>(&smKV[tk][c8_swz * 8]) = *reinterpret_cast<const uint4*>(K_cache + (size_t)(kb + tk) * stride_kv + (size_t)kh * 256u + lane * 8);
                else *reinterpret_cast<uint4*>(&smKV[tk][c8_swz * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
            proc_tile(n_kv, false);
        }
    } else {
        const uint32_t* usrc = grp_union + (size_t)grp * 4096u;
        int blk_chunk = (ucnt + n_splits - 1) / n_splits;
        int b_beg = sp * blk_chunk;
        int b_end = min(ucnt, b_beg + blk_chunk);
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
                } else {
                    sm_tpos[tid] = -1; sm_tmask[tid] = 0u;
                }
            }
            __syncthreads();
            for (int sub = 0; sub < 2; ++sub) {
                int tk = wid + sub * 8;
                int ks = (tk < n_kv) ? sm_tpos[tk] : -1;
                int c8_swz = lane ^ (tk & 7);
                if (ks >= 0) *reinterpret_cast<uint4*>(&smKV[tk][c8_swz * 8]) = *reinterpret_cast<const uint4*>(K_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + lane * 8);
                else *reinterpret_cast<uint4*>(&smKV[tk][c8_swz * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
            proc_tile(n_kv, true);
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
                for (int sub = 0; sub < 2; ++sub) {
                    int tk = wid + sub * 8;
                    int c8_swz = lane ^ (tk & 7);
                    if (tk < n_kv) *reinterpret_cast<uint4*>(&smKV[tk][c8_swz * 8]) = *reinterpret_cast<const uint4*>(K_cache + (size_t)(kb + tk) * stride_kv + (size_t)kh * 256u + lane * 8);
                    else *reinterpret_cast<uint4*>(&smKV[tk][c8_swz * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
                proc_tile(n_kv, true);
            }
        }
    }

    int h_out = h_base + gid;
    if (vq0) {
        size_t sidx0 = ((size_t)q_idx0 * n_head + h_out) * (size_t)n_splits + (size_t)sp;
        if (wd == 0 && tid4 == 0) { sk_m[sidx0] = mq0; sk_l[sidx0] = lq0; }
        float* op0 = sk_o + sidx0 * 256u + (size_t)(wd * 128 + tid4 * 2);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            op0[j * 8] = o0[j];
            op0[j * 8 + 1] = o1[j];
        }
    }
    if (vq1) {
        size_t sidx1 = ((size_t)q_idx1 * n_head + h_out) * (size_t)n_splits + (size_t)sp;
        if (wd == 0 && tid4 == 0) { sk_m[sidx1] = mq1; sk_l[sidx1] = lq1; }
        float* op1 = sk_o + sidx1 * 256u + (size_t)(wd * 128 + tid4 * 2);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            op1[j * 8] = o2[j];
            op1[j * 8 + 1] = o3[j];
        }
    }
#endif
}

__global__ void rad_cuda_qsa_gqa_f16_union8_wmma_dh256_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree
) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    int gqa = n_head / n_head_kv;
    int h = blockIdx.x;
    int kh = h / gqa;
    int grp = blockIdx.y;
    int t_blk = grp * 8;
    if (h >= n_head || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ng = min(8, b_cnt - t_blk);
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    float scale = 0.0625f;
    size_t stride_q = (size_t)n_head * 256u;
    size_t stride_kv = (size_t)n_head_kv * 256u;

    __shared__ __half smQ[16][256];
    __shared__ __half smKV[32][72];
    __shared__ __half smP[16][32];
    __shared__ float smO[16][256];
    __shared__ float smS0[16][32];
    __shared__ float smS1[16][32];
    __shared__ float smM[8];
    __shared__ float smL[8];
    __shared__ int sm_tpos[32];
    __shared__ uint8_t sm_tmask[32];
    __shared__ uint32_t sm_vneed;

    for (int idx = tid; idx < 16 * 64; idx += 128) {
        int m = idx >> 6;
        int d4 = idx & 63;
        __half2* dq = reinterpret_cast<__half2*>(&smQ[m][d4 * 4]);
        if (m < ng) {
            float4 qv = *reinterpret_cast<const float4*>(Q + (size_t)(t_blk + m) * stride_q + (size_t)h * 256u + d4 * 4);
            dq[0] = __float22half2_rn(make_float2(qv.x, qv.y));
            dq[1] = __float22half2_rn(make_float2(qv.z, qv.w));
        } else {
            dq[0] = __float2half2_rn(0.0f);
            dq[1] = __float2half2_rn(0.0f);
        }
    }
    for (int idx = tid; idx < 16 * 256; idx += 128) smO[idx >> 8][idx & 255] = 0.0f;
    if (tid < 8) { smM[tid] = -1e30f; smL[tid] = 0.0f; }
    __syncthreads();

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const uint32_t* usrc = grp_union + (size_t)grp * 4096u;
    int wn = wid & 1;
    int wk = (wid >> 1) * 32;
    int d0 = wid * 16;

    for (int phase = 0; phase < (has_tail ? 2 : 1); ++phase) {
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_mask = use_sparse;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * kpool;
                if (tid < 32) {
                    int bl = tid / kpool, sb = tid % kpool;
                    if (bl < nb) {
                        uint32_t e = usrc[idx + bl];
                        sm_tpos[tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sb);
                        sm_tmask[tid] = (uint8_t)(e & 0xFFu);
                    } else { sm_tpos[tid] = -1; sm_tmask[tid] = 0u; }
                }
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    int ks = (tid < n_kv) ? (idx + tid) : -1;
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
            } else {
                n_kv = min(32, l_end - idx);
                if (tid < 32) sm_tpos[tid] = (tid < n_kv) ? (idx + tid) : -1;
            }
            if (tid == 0) sm_vneed = 0u;
            __syncthreads();

            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
            wmma::fill_fragment(s_acc, 0.0f);
            for (int qd = 0; qd < 4; ++qd) {
                int d_off = qd * 64;
                for (int li = tid; li < 32 * 8; li += 128) {
                    int j = li >> 3;
                    int d8 = (li & 7) * 8;
                    int ks = (j < n_kv) ? sm_tpos[j] : -1;
                    *reinterpret_cast<uint4*>(&smKV[j][d8]) = (ks >= 0)
                        ? *reinterpret_cast<const uint4*>(K_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + d_off + d8)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
#pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> ka;
                    wmma::load_matrix_sync(qa, &smQ[0][d_off + wk + kk], 256);
                    wmma::load_matrix_sync(ka, &smKV[wn * 16][wk + kk], 72);
                    wmma::mma_sync(s_acc, qa, ka, s_acc);
                }
                __syncthreads();
            }
            if (wid < 2) wmma::store_matrix_sync(&smS0[0][wn * 16], s_acc, 32, wmma::mem_row_major);
            else wmma::store_matrix_sync(&smS1[0][wn * 16], s_acc, 32, wmma::mem_row_major);
            __syncthreads();

            for (int m = wid; m < ng; m += 4) {
                int q_idx = t_blk + m;
                int q_pos = pos0 + q_idx;
                int ks = (lane < n_kv) ? sm_tpos[lane] : -1;
                bool ok = (ks >= 0);
                if (ok && check_mask && ((sm_tmask[lane] & (uint8_t)(1u << m)) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) {
                        uint64_t anc = (d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;
                        if (ks >= pos0 && (((anc >> (ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                    } else {
                        if (ks > q_pos) ok = false;
                    }
                }
                float sc = ok ? ((smS0[m][lane] + smS1[m][lane]) * scale) : -1e30f;
                if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                float sc_l2 = ok ? (sc * QSA_LOG2E) : -1e30f;
                float row_m = cqsa_warp_max32(sc_l2);
                float old_m = smM[m];
                float new_m = fmaxf(old_m, row_m);
                bool need = (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                if (need) {
                    if (lane == 0) atomicOr(&sm_vneed, 1u);
                    float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                    float pv = (ok && sc_l2 >= new_m - 24.0f) ? exp2f(sc_l2 - new_m) : 0.0f;
                    float row_l = cqsa_warp_sum32(pv);
                    smP[m][lane] = __float2half(pv);
                    if (lane == 0) { smM[m] = new_m; smL[m] = smL[m] * alpha + row_l; }
                    if (alpha != 1.0f) {
                        for (int d = lane; d < 256; d += 32) smO[m][d] *= alpha;
                    }
                } else {
                    smP[m][lane] = __float2half(0.0f);
                }
            }
            for (int m = ng + wid; m < 16; m += 4) smP[m][lane] = __float2half(0.0f);
            __syncthreads();

            if (sm_vneed == 0u) continue;
            for (int qd = 0; qd < 4; ++qd) {
                int d_off = qd * 64;
                for (int li = tid; li < 32 * 8; li += 128) {
                    int j = li >> 3;
                    int d8 = (li & 7) * 8;
                    int ks = (j < n_kv) ? sm_tpos[j] : -1;
                    *reinterpret_cast<uint4*>(&smKV[j][d8]) = (ks >= 0)
                        ? *reinterpret_cast<const uint4*>(V_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + d_off + d8)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
                wmma::load_matrix_sync(o_acc, &smO[0][d_off + d0], 256, wmma::mem_row_major);
#pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                    wmma::load_matrix_sync(pa, &smP[0][kk], 32);
                    wmma::load_matrix_sync(vb, &smKV[kk][d0], 72);
                    wmma::mma_sync(o_acc, pa, vb, o_acc);
                }
                wmma::store_matrix_sync(&smO[0][d_off + d0], o_acc, 256, wmma::mem_row_major);
                __syncthreads();
            }
        }
    }

    for (int idx = tid; idx < ng * 256; idx += 128) {
        int m = idx >> 8;
        int d = idx & 255;
        float inv_l = (smL[m] > 0.0f) ? (1.0f / smL[m]) : 0.0f;
        out[(size_t)(t_blk + m) * stride_q + (size_t)h * 256u + d] = smO[m][d] * inv_l;
    }
#endif
}

__global__ void rad_cuda_qsa_reduce_f16_k(
    const float* __restrict__ sk_m, const float* __restrict__ sk_l, const float* __restrict__ sk_o,
    float* __restrict__ out, int n_head, int n_splits
) {
    int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    if (h >= n_head || tid >= 256) return;
    __shared__ float sm_m[64], sm_w[64], sm_inv;
    size_t base = ((size_t)t * n_head + h) * (size_t)n_splits;
    if (tid < 64) sm_m[tid] = (tid < n_splits) ? sk_m[base + tid] : -1e30f;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) { if (tid < st) sm_m[tid] = fmaxf(sm_m[tid], sm_m[tid + st]); __syncthreads(); }
    float mg = sm_m[0];
    if (tid < 64) {
        float ls = (tid < n_splits) ? sk_l[base + tid] : 0.0f;
        float mv = (tid < n_splits) ? sk_m[base + tid] : -1e30f;
        float w = (ls > 0.0f) ? exp2f(mv - mg) : 0.0f;
        sm_w[tid] = w; sm_m[tid] = ls * w;
    }
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) { if (tid < st) sm_m[tid] += sm_m[tid + st]; __syncthreads(); }
    if (tid == 0) sm_inv = (sm_m[0] > 0.0f) ? (1.0f / sm_m[0]) : 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float ws = sm_w[sp];
        if (ws > 0.0f) acc = fmaf(ws, sk_o[(base + sp) * 256u + tid], acc);
    }
    out[((size_t)t * n_head + h) * 256u + tid] = acc * sm_inv;
}


extern "C" {

int rad_cuda_qsa_gqa8_mma_dh256_qg1(void*, const float*, const __half*, const __half*, const uint64_t*, const int*, const int*, float*, const int*, int, int, int, int, int, int, int, float, int);
int rad_cuda_qsa_gqa8_mma_dh256_smallq(void*, const float*, const __half*, const __half*, const uint64_t*, const uint32_t*, const int*, float*, const int*, int, int, int, int, int, int, float, int, int);
int rad_cuda_qsa_gqa8_fp8_dh256(void*, const float*, const __half*, const __half*, const uint64_t*, const int*, const int*, uint32_t*, int*, float*, const int*, int, int, int, int, int, int, int, float, int);
int rad_cuda_qsa_gqa8_fp8_qg4_dh256(void*, const float*, const __half*, const __half*, const uint64_t*, const int*, const int*, uint32_t*, int*, float*, const int*, int, int, int, int, int, int, int, float, int);
int rad_cuda_qsa_gqa8_fp8_pool16_dh256(void*, const float*, const __half*, const __half*, const int*, const int*, float*, int, int, int, int, int, int, int, float);
int rad_cuda_qsa_gqa8_fp8_qg2_dh256(void*, const float*, const __half*, const __half*, const uint64_t*, const uint32_t*, const int*, float*, const int*, int, int, int, int, int, int, float, int);

static const int* g_cqsa_pool16_top = nullptr;
static const int* g_cqsa_pool16_nsel = nullptr;
static int g_cqsa_pool16_b = 0;
static int g_cqsa_pool16_pos0 = -1;

static bool cqsa_pool16_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_QSA_POOL16");
        if (ev && ev[0]) {
            cached = (ev[0] == '0') ? 0 : 1;
        } else {
            int dev = 0, maj = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                maj >= 12) {
                cached = 1;
            } else {
                cached = 0;
            }
        }
    }
    return cached != 0;
}

static bool cqsa_tree_pool_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_QSA_TREE_POOL");
        if (ev && ev[0]) {
            cached = (ev[0] == '0') ? 0 : 1;
        } else {
            int dev = 0, maj = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                maj >= 12) {
                cached = 1;
            } else {
                cached = 0;
            }
        }
    }
    return cached != 0;
}

int rad_cuda_qsa_gqa8_mma_dh256(
    void* s_v, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, const uint32_t* grp_union, const int* grp_union_cnt,
    float* out, const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv,
    int max_ctx, int kpool, float softcap, int is_tree);

int rad_llm_qsa_prep(
    void* s_v, const float* q_idx, const float* k_raw_in,
    const float* q_norm_w, const float* k_norm_w,
    uint16_t* k_raw_cache, uint16_t* k_pool_cache, uint16_t* q_idx_f16,
    const int* d_pos, const int* d_kv_pos,
    int b, int n_idx_h, int idx_dim, int kpool, int rope_dim, int max_ctx,
    float rope_theta, float eps, int neox, float norm_offset
) {
    if (b <= 0 || idx_dim != 128 || n_idx_h != 4 || kpool < 2 || kpool > 16) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int pool_cap = (max_ctx + kpool - 1) / kpool + 16;
    int max_pools = (pool_cap + 7) & ~7;
    int sb_lim = qsa_score_batch_for(max_pools);
    (void)cqsa_ensure_scores(s, (size_t)sb_lim * (size_t)max_pools, (size_t)max_pools);
    (void)cqsa_ensure_union(s, 2048u);
    (void)cqsa_ensure_splitk(s, 16384u, 16384u * 256u);
    int8_t* kp_q = reinterpret_cast<int8_t*>(k_pool_cache);
    float* kp_s = reinterpret_cast<float*>(kp_q + (size_t)pool_cap * 128u);
    int8_t* q_q = reinterpret_cast<int8_t*>(q_idx_f16);
    float* q_s = reinterpret_cast<float*>(q_q + (size_t)b * 512u);
    int inline_pool = (b == 1) ? 1 : 0;
    rad_cuda_qsa_store_and_q_k<<<dim3(n_idx_h + 1, b), dim3(32), 0, s>>>(
        q_idx, k_raw_in, q_norm_w, k_norm_w,
        reinterpret_cast<__half*>(k_raw_cache), kp_q, kp_s, q_q, q_s,
        d_pos, d_kv_pos, b, n_idx_h, idx_dim, kpool, rope_dim, max_ctx, rope_theta, eps, neox, norm_offset, inline_pool);
    if (!inline_pool) {
        rad_cuda_qsa_pool_blocks_k<<<dim3(b), dim3(32), 0, s>>>(
            reinterpret_cast<const __half*>(k_raw_cache), k_norm_w,
            kp_q, kp_s, d_pos, d_kv_pos, b, idx_dim, kpool, rope_dim, max_ctx, rope_theta, eps, neox, norm_offset);
    }
    return 0;
}

int rad_llm_qsa_select_top(
    void* s_v, const uint16_t* q_idx_f16, const uint16_t* k_pool_cache,
    const int* d_pos0, int pos0_imm, int b, int n_idx_h, int idx_dim,
    int kpool, int top_k_blocks, int max_ctx, int is_tree,
    int* out_top_blocks, int* out_n_sel
) {
    if (b <= 0 || idx_dim != 128 || n_idx_h != 4 || kpool < 2 || top_k_blocks <= 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int pool_cap = (max_ctx + kpool - 1) / kpool + 16;
    int max_pools = (pool_cap + 7) & ~7;
    int sb_lim = qsa_score_batch_for(max_pools);
    int sb_cap = (b < sb_lim) ? b : sb_lim;
    if (!cqsa_ensure_scores(s, (size_t)sb_cap * (size_t)max_pools, (size_t)max_pools)) return 1;

    const int8_t* kp_q = reinterpret_cast<const int8_t*>(k_pool_cache);
    const float* kp_s = reinterpret_cast<const float*>(kp_q + (size_t)pool_cap * 128u);
    const int8_t* q_q = reinterpret_cast<const int8_t*>(q_idx_f16);
    const float* q_s = reinterpret_cast<const float*>(q_q + (size_t)b * 512u);

    if (b <= QSA_MAX_PAR_B) {
        if (b >= 2 && b <= 8 && is_tree && cqsa_tree_pool_enabled()) {
            int bm_sp = (max_pools > 32768) ? 48 : 24;
            rad_cuda_qsa_score_wmma_i8_k<true, true><<<dim3(1, bm_sp), dim3(128), 0, s>>>(
                q_q, q_s, kp_q, kp_s,
                g_cqsa_scores, g_cqsa_hist, d_pos0, pos0_imm, b, 0, b,
                kpool, top_k_blocks, is_tree, max_pools, bm_sp);
            rad_cuda_qsa_hist_thr_k<<<dim3(1), dim3(32), 0, s>>>(
                g_cqsa_hist, g_cqsa_meta, out_n_sel, d_pos0, pos0_imm, 1, kpool, top_k_blocks, is_tree);
            int f_sp = (max_pools > 32768) ? 24 : 16;
            rad_cuda_qsa_filter_par_k<<<dim3(1, f_sp), dim3(256), 0, s>>>(
                g_cqsa_scores, g_cqsa_meta, g_cqsa_cand, out_top_blocks,
                d_pos0, pos0_imm, kpool, top_k_blocks, is_tree, max_pools, f_sp);
            rad_cuda_qsa_cand_finish_k<<<dim3(1), dim3(256), 0, s>>>(
                g_cqsa_cand, g_cqsa_meta, out_top_blocks, out_n_sel, 1, top_k_blocks, max_pools);
            return 0;
        }
        if (b == 1) {
            int b1_sp = (max_pools > 32768) ? 160 : 64;
            rad_cuda_qsa_score_b1_hist_k<<<dim3(b1_sp), dim3(128), 0, s>>>(
                q_q, q_s, kp_q, kp_s,
                g_cqsa_scores, g_cqsa_hist, out_n_sel, d_pos0, pos0_imm, kpool, top_k_blocks, is_tree, b1_sp);
        } else {
            int bm_sp = (max_pools > 32768) ? 96 : 32;
            rad_cuda_qsa_score_wmma_i8_k<true><<<dim3(1, bm_sp), dim3(128), 0, s>>>(
                q_q, q_s, kp_q, kp_s,
                g_cqsa_scores, g_cqsa_hist, d_pos0, pos0_imm, b, 0, b,
                kpool, top_k_blocks, is_tree, max_pools, bm_sp);
        }
        rad_cuda_qsa_hist_thr_k<<<dim3(b), dim3(32), 0, s>>>(
            g_cqsa_hist, g_cqsa_meta, out_n_sel, d_pos0, pos0_imm, b, kpool, top_k_blocks, is_tree);
        int f_sp = (b == 1) ? ((max_pools > 32768) ? 64 : 32) : ((b <= 4) ? 16 : 8);
        rad_cuda_qsa_filter_par_k<<<dim3(b, f_sp), dim3(256), 0, s>>>(
            g_cqsa_scores, g_cqsa_meta, g_cqsa_cand, out_top_blocks,
            d_pos0, pos0_imm, kpool, top_k_blocks, is_tree, max_pools, f_sp);
        rad_cuda_qsa_cand_finish_k<<<dim3(b), dim3(256), 0, s>>>(
            g_cqsa_cand, g_cqsa_meta, out_top_blocks, out_n_sel, b, top_k_blocks, max_pools);
        return 0;
    }

    g_cqsa_pool16_top = nullptr;
    g_cqsa_pool16_nsel = nullptr;
    g_cqsa_pool16_b = 0;
    g_cqsa_pool16_pos0 = -1;

    if (!is_tree && d_pos0 == nullptr && b >= 1024 && top_k_blocks <= 512 && cqsa_pool16_enabled()) {
        int n_grps16 = (b + 15) / 16;
        int sg_lim = (sb_lim >= 4) ? (sb_lim & ~3) : 4;
        int sg_cap = (n_grps16 < sg_lim) ? n_grps16 : sg_lim;
        if (cqsa_ensure_scores(s, (size_t)sg_cap * (size_t)max_pools, (size_t)max_pools)) {
            int sp_n = (max_pools > 131072) ? 64 : ((max_pools > 32768) ? 32 : ((max_pools > 8192) ? 16 : 4));
            for (int g_off = 0; g_off < n_grps16; g_off += sg_lim) {
                int ng_cur = (n_grps16 - g_off < sg_lim) ? (n_grps16 - g_off) : sg_lim;
                rad_cuda_qsa_score_wmma_i8_pool16_k<<<dim3((ng_cur + 3) / 4, sp_n), dim3(256), 0, s>>>(
                    q_q, q_s, kp_q, kp_s,
                    g_cqsa_scores, pos0_imm, b, g_off, ng_cur,
                    kpool, top_k_blocks, max_pools, sp_n);
                rad_cuda_qsa_radix_top_pool16_k<<<dim3(ng_cur), dim3(256), 0, s>>>(
                    g_cqsa_scores, out_top_blocks, out_n_sel,
                    pos0_imm, g_off, ng_cur, kpool, top_k_blocks, max_pools);
            }
            g_cqsa_pool16_top = out_top_blocks;
            g_cqsa_pool16_nsel = out_n_sel;
            g_cqsa_pool16_b = b;
            g_cqsa_pool16_pos0 = pos0_imm;
            return 0;
        }
    }

    int sp_n = (max_pools > 131072) ? 64 : ((max_pools > 32768) ? 32 : ((max_pools > 8192) ? 16 : 4));
    for (int t_off = 0; t_off < b; t_off += sb_lim) {
        int sb_cur = (b - t_off < sb_lim) ? (b - t_off) : sb_lim;
        if (sb_cur >= 32) {
            rad_cuda_qsa_score_wmma_i8_q64_k<<<dim3((sb_cur + 63) / 64, sp_n), dim3(256), 0, s>>>(
                q_q, q_s, kp_q, kp_s,
                g_cqsa_scores, d_pos0, pos0_imm, b, t_off, sb_cur,
                kpool, top_k_blocks, is_tree, max_pools, sp_n);
        } else {
            rad_cuda_qsa_score_wmma_i8_k<false><<<dim3((sb_cur + 15) / 16, sp_n), dim3(128), 0, s>>>(
                q_q, q_s, kp_q, kp_s,
                g_cqsa_scores, nullptr, d_pos0, pos0_imm, b, t_off, sb_cur,
                kpool, top_k_blocks, is_tree, max_pools, sp_n);
        }
        rad_cuda_qsa_radix_top_k<<<dim3(sb_cur), dim3(256), 0, s>>>(
            g_cqsa_scores, out_top_blocks, out_n_sel, d_pos0, pos0_imm, t_off, sb_cur,
            kpool, top_k_blocks, is_tree, max_pools);
    }
    return 0;
}

int rad_llm_gqa_qsa_f16(
    void* s_v, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel, float* out,
    const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv, int dh,
    int max_ctx, int kpool, int top_k_blocks, float softcap, int is_tree
) {
    if (dh != 256 || n_head_kv <= 0 || (n_head % n_head_kv) != 0) return 1;
    int gqa = n_head / n_head_kv;
    if (gqa < 1 || gqa > 8 || kpool < 1 || (16 % kpool) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    if (b == 1) {
        int n_splits = 32;
        size_t need_ml = (size_t)n_head * (size_t)n_splits;
        if (!cqsa_ensure_splitk(s, need_ml, need_ml * 256u)) return 1;
        rad_cuda_qsa_gqa_f16_b1_dh256_k<<<dim3(n_head_kv, n_splits), dim3(256), 0, s>>>(
            q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
            top_blocks, n_sel, g_cqsa_sk_m, g_cqsa_sk_l, g_cqsa_sk_o,
            d_pos0, pos0_imm, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, n_splits);
        rad_cuda_qsa_reduce_f16_k<<<dim3(n_head, 1), dim3(256), 0, s>>>(
            g_cqsa_sk_m, g_cqsa_sk_l, g_cqsa_sk_o, out, n_head, n_splits);
        return 0;
    }
    if (!d_pos0 && b > 16 && ((is_tree ? pos0_imm : (pos0_imm + b)) / kpool) <= top_k_blocks) {
        if (gqa == 8 && b >= 32 && (32 % kpool) == 0 &&
            rad_cuda_qsa_gqa8_fp8_dh256(
                s_v, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                d_tree_anc, nullptr, nullptr, nullptr, nullptr, out,
                d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, is_tree) == 0) {
            return 0;
        }
        if (gqa == 8 && b >= 32 && (32 % kpool) == 0 &&
            rad_cuda_qsa_gqa8_mma_dh256(
                s_v, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                d_tree_anc, nullptr, nullptr, out,
                d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, -kpool, softcap, is_tree) == 0) {
            return 0;
        }
        return 1;
    }
    if (g_cqsa_pool16_top != nullptr && g_cqsa_pool16_top == top_blocks && g_cqsa_pool16_nsel == n_sel &&
        g_cqsa_pool16_b == b && g_cqsa_pool16_pos0 == pos0_imm && !is_tree && d_pos0 == nullptr &&
        gqa == 8 && b >= 1024 && (32 % kpool) == 0 && top_k_blocks <= 512) {
        g_cqsa_pool16_top = nullptr;
        g_cqsa_pool16_nsel = nullptr;
        if (rad_cuda_qsa_gqa8_fp8_pool16_dh256(
                s_v, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                top_blocks, n_sel, out, pos0_imm, b, n_head, n_head_kv,
                max_ctx, kpool, top_k_blocks, softcap) == 0) {
            return 0;
        }
    }
    int cur_pools = ((is_tree ? pos0_imm : (pos0_imm + b)) / kpool);
    static int qsa_qg_env = -1;
    if (qsa_qg_env < 0) { const char* ev = getenv("RAD_QSA_QG"); qsa_qg_env = (ev && ev[0]) ? atoi(ev) : 0; }
    if (qsa_qg_env == 0 && gqa == 8 && b >= 32 && (32 % kpool) == 0 && top_k_blocks <= 512) {
        int end_ctx = is_tree ? pos0_imm : (pos0_imm + b);
        static int fp8_qg2_thr = -1;
        if (fp8_qg2_thr < 0) { const char* ev = getenv("RAD_QSA_FP8_QG2_CTX"); fp8_qg2_thr = (ev && ev[0]) ? atoi(ev) : 4096; }
        static int fp8_qg_env = -1;
        if (fp8_qg_env < 0) { const char* ev = getenv("RAD_QSA_FP8_QG"); fp8_qg_env = (ev && ev[0]) ? atoi(ev) : 0; }
        int fp8_qg = (fp8_qg_env > 0) ? fp8_qg_env : ((end_ctx > fp8_qg2_thr) ? 2 : 8);
        if (fp8_qg == 2) {
            int n_grps2 = (b + 1) / 2;
            if (cqsa_ensure_union(s, (size_t)n_grps2)) {
                rad_cuda_qsa_group_union_small_k<2, 2048, 1024><<<dim3(n_grps2), dim3(256), 0, s>>>(top_blocks, n_sel, g_cqsa_union, g_cqsa_union_cnt, b, top_k_blocks);
                if (rad_cuda_qsa_gqa8_fp8_qg2_dh256(s_v, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), d_tree_anc, g_cqsa_union, g_cqsa_union_cnt, out, d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree) == 0) return 0;
            }
        } else if (fp8_qg == 4) {
            int n_grps4 = (b + 3) / 4;
            if (cqsa_ensure_union(s, (size_t)n_grps4) &&
                rad_cuda_qsa_gqa8_fp8_qg4_dh256(s_v, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), d_tree_anc, top_blocks, n_sel, g_cqsa_union, g_cqsa_union_cnt, out, d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, is_tree) == 0) return 0;
        } else {
            int n_grps_fp8 = (b + 7) / 8;
            if (cqsa_ensure_union(s, (size_t)n_grps_fp8) &&
                rad_cuda_qsa_gqa8_fp8_dh256(s_v, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), d_tree_anc, top_blocks, n_sel, g_cqsa_union, g_cqsa_union_cnt, out, d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, is_tree) == 0) return 0;
        }
    }
    int eff_qg = (qsa_qg_env > 0) ? qsa_qg_env : (((is_tree ? pos0_imm : (pos0_imm + b)) <= 32768) ? 1 : 2);
    if (gqa == 8 && b >= 32 && (32 % kpool) == 0 && top_k_blocks <= 512 && eff_qg == 1) {
        if (rad_cuda_qsa_gqa8_mma_dh256_qg1(s_v, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), d_tree_anc, top_blocks, n_sel, out, d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, is_tree) == 0) return 0;
    }
    if (gqa == 8 && b >= 32 && (32 % kpool) == 0 && top_k_blocks <= 512 && (eff_qg == 4 || eff_qg == 2)) {
        int qg = eff_qg;
        int n_grps_s = (b + qg - 1) / qg;
        if (cqsa_ensure_union(s, (size_t)n_grps_s)) {
            if (qg == 4) rad_cuda_qsa_group_union_small_k<4, 4096, 2048><<<dim3(n_grps_s), dim3(256), 0, s>>>(top_blocks, n_sel, g_cqsa_union, g_cqsa_union_cnt, b, top_k_blocks);
            else rad_cuda_qsa_group_union_small_k<2, 2048, 1024><<<dim3(n_grps_s), dim3(256), 0, s>>>(top_blocks, n_sel, g_cqsa_union, g_cqsa_union_cnt, b, top_k_blocks);
            if (rad_cuda_qsa_gqa8_mma_dh256_smallq(s_v, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), d_tree_anc, g_cqsa_union, g_cqsa_union_cnt, out, d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree, qg) == 0) return 0;
        }
    }
    if (!d_pos0 && gqa == 8 && b >= 32 && (32 % kpool) == 0 && top_k_blocks <= 512 && cur_pools <= top_k_blocks) {
        int n_grps16 = (b + 15) / 16;
        if (cqsa_ensure_union(s, (size_t)n_grps16)) {
            rad_cuda_qsa_group_union16_k<<<dim3(n_grps16), dim3(256), 0, s>>>(
                top_blocks, n_sel, g_cqsa_union, g_cqsa_union_cnt, b, top_k_blocks);
            if (rad_cuda_qsa_gqa8_mma_dh256(
                    s_v, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                    d_tree_anc, g_cqsa_union, g_cqsa_union_cnt, out,
                    d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, -kpool, softcap, is_tree) == 0) {
                return 0;
            }
        }
    }
    int n_grps = (b + 7) / 8;
    if (top_k_blocks <= 512 && cqsa_ensure_union(s, (size_t)n_grps)) {
        if (b >= 2 && b <= 8 && is_tree && cqsa_tree_pool_enabled()) {
            rad_cuda_qsa_pack_shared_union_k<<<dim3(1), dim3(256), 0, s>>>(
                top_blocks, n_sel, g_cqsa_union, g_cqsa_union_cnt, top_k_blocks);
        } else {
            rad_cuda_qsa_group_union_small_k<8, 8192, 4096><<<dim3(n_grps), dim3(256), 0, s>>>(
                top_blocks, n_sel, g_cqsa_union, g_cqsa_union_cnt, b, top_k_blocks);
        }
        if (b <= 16) {
            if (cqsa_has_sm80() && gqa == 8 && (16 % kpool) == 0) {
                int n_splits = (n_head_kv == 2 && n_grps == 1) ? 24 : 16;
                size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
                if (!cqsa_ensure_splitk(s, need_ml, need_ml * 256u)) return 1;
                rad_cuda_qsa_gqa8_f16_union8_splitk_dh256_k<<<dim3(n_head_kv, n_grps, n_splits), dim3(256), 0, s>>>(
                    q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                    d_tree_anc, g_cqsa_union, g_cqsa_union_cnt,
                    g_cqsa_sk_m, g_cqsa_sk_l, g_cqsa_sk_o,
                    d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree, n_splits);
                rad_cuda_qsa_reduce_f16_k<<<dim3(n_head, b), dim3(256), 0, s>>>(
                    g_cqsa_sk_m, g_cqsa_sk_l, g_cqsa_sk_o, out, n_head, n_splits);
                return 0;
            }
            int n_splits = (b <= 4) ? 16 : 8;
            size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
            if (!cqsa_ensure_splitk(s, need_ml, need_ml * 256u)) return 1;
            rad_cuda_qsa_gqa_f16_union8_dh256_k<true><<<dim3(n_head, n_grps, n_splits), dim3(256), 0, s>>>(
                q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                d_tree_anc, g_cqsa_union, g_cqsa_union_cnt,
                g_cqsa_sk_m, g_cqsa_sk_l, g_cqsa_sk_o, out,
                d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree, n_splits);
            rad_cuda_qsa_reduce_f16_k<<<dim3(n_head, b), dim3(256), 0, s>>>(
                g_cqsa_sk_m, g_cqsa_sk_l, g_cqsa_sk_o, out, n_head, n_splits);
            return 0;
        }
        if ((32 % kpool) == 0) {
            if (gqa == 8 && b >= 32 &&
                rad_cuda_qsa_gqa8_mma_dh256(
                    s_v, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                    d_tree_anc, g_cqsa_union, g_cqsa_union_cnt, out,
                    d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree) == 0) {
                return 0;
            }
            rad_cuda_qsa_gqa_f16_union8_wmma_dh256_k<<<dim3(n_head, n_grps, 1), dim3(128), 0, s>>>(
                q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                d_tree_anc, g_cqsa_union, g_cqsa_union_cnt, out,
                d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
        } else {
            rad_cuda_qsa_gqa_f16_union8_dh256_k<false><<<dim3(n_head, n_grps, 1), dim3(256), 0, s>>>(
                q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                d_tree_anc, g_cqsa_union, g_cqsa_union_cnt,
                nullptr, nullptr, nullptr, out,
                d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree, 1);
        }
        return 0;
    }
    return 1;
}


int rad_cuda_gqa8_tree_dpos_dh256(
    void* s_v, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, float* out, const int* d_pos0, int b,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap)
{
    if (!cqsa_has_sm80() || dh != 256 || swa_window != 0 || b < 2 || b > 16 || n_head_kv <= 0 || n_head != n_head_kv * 8) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int n_grps = (b + 7) / 8;
    int n_splits = (n_head_kv == 2 && n_grps == 1) ? 24 : 16;
    size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
    if (!cqsa_ensure_splitk(s, need_ml, need_ml * 256u)) return 1;
    rad_cuda_qsa_gqa8_f16_union8_splitk_dh256_k<<<dim3(n_head_kv, n_grps, n_splits), dim3(256), 0, s>>>(
        q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
        d_tree_anc, nullptr, nullptr,
        g_cqsa_sk_m, g_cqsa_sk_l, g_cqsa_sk_o,
        d_pos0, 0, b, n_head, n_head_kv, max_ctx, 4, softcap, 1, n_splits);
    rad_cuda_qsa_reduce_f16_k<<<dim3(n_head, b), dim3(256), 0, s>>>(
        g_cqsa_sk_m, g_cqsa_sk_l, g_cqsa_sk_o, out, n_head, n_splits);
    return 0;
}

int rad_cuda_qsa_build_union8(
    cudaStream_t s, const int* top_blocks, const int* n_sel,
    int b, int top_k_blocks, const uint32_t** out_u, const int** out_ucnt
) {
    int n_grps = (b + 7) / 8;
    if (n_grps <= 0 || top_k_blocks > 512 || !cqsa_ensure_union(s, (size_t)n_grps)) return 1;
    rad_cuda_qsa_group_union_small_k<8, 8192, 4096><<<dim3(n_grps), dim3(256), 0, s>>>(
        top_blocks, n_sel, g_cqsa_union, g_cqsa_union_cnt, b, top_k_blocks);
    *out_u = g_cqsa_union;
    *out_ucnt = g_cqsa_union_cnt;
    return 0;
}

int rad_cuda_qsa_get_splitk(
    cudaStream_t s, size_t need_ml, size_t need_o,
    float** out_m, float** out_l, float** out_o
) {
    if (!cqsa_ensure_splitk(s, need_ml, need_o)) return 1;
    *out_m = g_cqsa_sk_m;
    *out_l = g_cqsa_sk_l;
    *out_o = g_cqsa_sk_o;
    return 0;
}

}
