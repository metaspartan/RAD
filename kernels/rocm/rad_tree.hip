#include "rad_q8kv_common.cuh"
#include <math.h>

extern "C" {
int rad_gemm_q4_0_wmma(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B);
int rad_gemm_q4_0_sudot4(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B);
int rad_gemm_q8_0_sudot4(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B);
int rad_moe_dn_q4_0_sudot4(hipStream_t s, const uint8_t* W, const void* act_q, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, const float* wt_sorted, float* y_out, int n_embd, int n_ff, int n_used, int B);
}

__device__ __forceinline__ float tree_bf16_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float tree_warp_sum32_all(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ void tree_store_q8_1_fast(float v, int lane, q8kv_q8_1_blk* dst) {
    float amax = __shfl(q8kv_warp_max32(fabsf(v)), 0, 32);
    float d = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(v * inv)));
    int32_t qsum = q8kv_warp_sum32_i(qi);
    int q1 = __shfl_down(qi, 1, 32);
    int q2 = __shfl_down(qi, 2, 32);
    int q3 = __shfl_down(qi, 3, 32);
    int32_t pk = q8kv_pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    int src_l = (lane >= 2 && lane < 10) ? ((lane - 2) << 2) : 0;
    int32_t w_pk = __shfl(pk, src_l, 32);
    int32_t word;
    if (lane == 0) {
        word = __float_as_int(d);
    } else if (lane == 1) {
        word = qsum;
    } else {
        word = w_pk;
    }
    if (lane < 10) {
        reinterpret_cast<int32_t*>(dst)[lane] = word;
    }
}

extern "C" __global__ void dflash2_select_tree_k(
    const int* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const float* __restrict__ h_proj,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    int* __restrict__ d_tree_toks,
    int* __restrict__ d_tree_parent,
    int* __restrict__ d_tree_depth,
    uint32_t* __restrict__ d_tree_anc,
    int* __restrict__ d_best_b,
    int K_len,
    int tree_b,
    int rank,
    float softcap,
    float evict_alpha
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float cond_s[256];
    __shared__ float scores_s[16];
    __shared__ int node_tok[32];
    __shared__ int node_par[32];
    __shared__ int node_dep[32];
    __shared__ uint32_t node_anc[32];
    __shared__ float node_lp[32];
    __shared__ float pool_lp[32][16];
    __shared__ int pool_tok[32][16];
    __shared__ float w_best_v[8];
    __shared__ int w_best_idx[8];

    float lp_scale = (evict_alpha > 1.0f) ? evict_alpha : 1.0f;
    float log_a = (evict_alpha > 0.0f && evict_alpha < 1.0f) ? logf(evict_alpha) : 0.0f;
    pool_lp[tid >> 4][tid & 15] = -1e30f;
    pool_tok[tid >> 4][tid & 15] = 0;
    pool_lp[(tid + 256) >> 4][tid & 15] = -1e30f;
    pool_tok[(tid + 256) >> 4][tid & 15] = 0;
    if (tid == 0) {
        node_tok[0] = d_tree_toks[0];
        node_par[0] = -1;
        node_dep[0] = 0;
        node_anc[0] = 1u;
        node_lp[0] = 0.0f;
    }
    __syncthreads();

    for (int step = 0; step < tree_b; ++step) {
        if (step > 0) {
            int limit = step << 4;
            int idx0 = tid;
            int idx1 = tid + 256;
            float bv = -1e30f;
            int bi = 0;
            if (idx0 < limit) {
                int u0 = idx0 >> 4;
                if (node_dep[u0] < K_len - 1) {
                    float v0 = pool_lp[u0][idx0 & 15];
                    if (v0 > bv) { bv = v0; bi = idx0; }
                }
            }
            if (idx1 < limit) {
                int u1 = idx1 >> 4;
                if (node_dep[u1] < K_len - 1) {
                    float v1 = pool_lp[u1][idx1 & 15];
                    if (v1 > bv) { bv = v1; bi = idx1; }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down(bv, off, 32);
                int oi = __shfl_down(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                w_best_v[wid] = bv;
                w_best_idx[wid] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                float best_lp = w_best_v[0];
                int best_flat = w_best_idx[0];
                for (int w = 1; w < 8; ++w) {
                    if (w_best_v[w] > best_lp || (w_best_v[w] == best_lp && w_best_idx[w] < best_flat)) {
                        best_lp = w_best_v[w];
                        best_flat = w_best_idx[w];
                    }
                }
                int best_u = best_flat >> 4;
                int best_c = best_flat & 15;
                pool_lp[best_u][best_c] = -1e30f;
                node_tok[step] = pool_tok[best_u][best_c];
                node_par[step] = best_u;
                node_dep[step] = node_dep[best_u] + 1;
                node_anc[step] = node_anc[best_u] | (1u << (uint32_t)step);
                node_lp[step] = best_lp;
            }
            __syncthreads();
        }

        if (step == tree_b - 1) break;
        int dep = node_dep[step];
        if (dep < K_len - 1) {
            int slot = dep + 1;
            int pt = node_tok[step];
            const float* hp = h_proj + (size_t)(slot - 1) * rank;
            const uint16_t* pb = pred_cb + (size_t)pt * rank;
            if (tid < rank) cond_s[tid] = tree_bf16_f32(pb[tid]) * hp[tid];
            __syncthreads();

            int cand_idx = tid >> 4;
            int lane16 = tid & 15;
            int cid = cand_ids[(slot - 1) * 16 + cand_idx];
            const uint16_t* sb = succ_cb + (size_t)cid * rank;
            float dot = 0.0f;
            for (int r = lane16; r < rank; r += 16) {
                dot = fmaf(tree_bf16_f32(sb[r]), cond_s[r], dot);
            }
            dot += __shfl_down(dot, 8, 16);
            dot += __shfl_down(dot, 4, 16);
            dot += __shfl_down(dot, 2, 16);
            dot += __shfl_down(dot, 1, 16);
            if (lane16 == 0) {
                float sc = cand_vals[(slot - 1) * 16 + cand_idx] + dot;
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                scores_s[cand_idx] = sc;
            }
            __syncthreads();

            if (tid == 0) {
                float mx = scores_s[0];
                for (int k = 1; k < 16; ++k) mx = fmaxf(mx, scores_s[k]);
                float se = 0.0f;
                for (int k = 0; k < 16; ++k) se += expf(scores_s[k] - mx);
                float lse = mx + logf(fmaxf(se, 1e-30f));
                float base_lp = node_lp[step];
                for (int k = 0; k < 16; ++k) {
                    pool_lp[step][k] = base_lp + (scores_s[k] - lse);
                    pool_tok[step][k] = cand_ids[(slot - 1) * 16 + k];
                }
            }
            __syncthreads();
        }
    }

    if (tid < tree_b) {
        d_tree_toks[tid] = node_tok[tid];
        d_tree_parent[tid] = node_par[tid];
        d_tree_depth[tid] = node_dep[tid];
        d_tree_anc[tid] = node_anc[tid];
    }
    if (tid == 0 && d_best_b != nullptr) {
        int best_b = tree_b;
        if (evict_alpha > 0.0f) {
            float e_emit = 1.0f;
            float best_rate = 0.0f;
            for (int i = 1; i < tree_b; ++i) {
                e_emit += fminf(1.0f, expf(node_lp[i] * lp_scale + (float)node_dep[i] * log_a));
                int b_now = i + 1;
                float cost = 0.0f;
                if (b_now == 2) cost = 8.4f;
                else if (b_now == 4) cost = 8.9f;
                else if (b_now == 6) cost = 9.7f;
                else if (b_now == 8) cost = 11.1f;
                else if (b_now == 10) cost = 12.2f;
                else if (b_now == 12) cost = 13.2f;
                else if (b_now == 16) cost = 14.6f;
                else if (b_now == 20) cost = 16.4f;
                else if (b_now == 24) cost = 18.0f;
                else if (b_now == 32) cost = 21.5f;
                if (cost > 0.0f) {
                    float rate = e_emit / cost;
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_b = b_now;
                    }
                }
            }
        }
        int leaf_idx = 0;
        for (int i = 1; i < tree_b; ++i) {
            if (node_dep[i] > node_dep[leaf_idx] || (node_dep[i] == node_dep[leaf_idx] && node_lp[i] > node_lp[leaf_idx])) {
                leaf_idx = i;
            }
        }
        d_best_b[0] = best_b;
        d_best_b[1] = leaf_idx;
        d_best_b[2] = __float_as_int(node_lp[leaf_idx]);
        d_best_b[3] = node_dep[leaf_idx];
    }
}

extern "C" int rad_dflash2_select_tree(
    hipStream_t s, const int* cand_ids, const float* cand_vals, const float* h_proj,
    const uint16_t* pred_cb, const uint16_t* succ_cb,
    int* d_tree_toks, int* d_tree_parent, int* d_tree_depth, uint32_t* d_tree_anc, int* d_best_b,
    int k_len, int tree_b, int rank, float softcap, float evict_alpha
) {
    dflash2_select_tree_k<<<dim3(1), dim3(256), 0, s>>>(
        cand_ids, cand_vals, h_proj, pred_cb, succ_cb,
        d_tree_toks, d_tree_parent, d_tree_depth, d_tree_anc, d_best_b,
        k_len, tree_b, rank, softcap, evict_alpha
    );
    return 0;
}

extern "C" __global__ void shortconv_res_tree_k(
    const float* __restrict__ raw,
    const float* __restrict__ conv_w,
    const float* __restrict__ hist,
    float* __restrict__ snap,
    const float* __restrict__ add_src,
    float* __restrict__ block_dst,
    float* __restrict__ out,
    const int* __restrict__ tree_parent,
    int n_embd,
    int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= n_embd || t >= B) return;
    size_t e = (size_t)n_embd;
    const float* wc = conv_w + (size_t)c * 4;
    const float* hc = hist + (size_t)c * 3;
    int p1 = tree_parent[t];
    int p2 = (p1 >= 0) ? tree_parent[p1] : -1;
    int p3 = (p2 >= 0) ? tree_parent[p2] : -1;
    float x = raw[(size_t)t * e + c];
    float h2 = (p1 >= 0) ? raw[(size_t)p1 * e + c] : hc[2];
    float h1 = (p2 >= 0) ? raw[(size_t)p2 * e + c] : ((p1 >= 0) ? hc[2] : hc[1]);
    float h0 = (p3 >= 0) ? raw[(size_t)p3 * e + c] : ((p2 >= 0) ? hc[2] : ((p1 >= 0) ? hc[1] : hc[0]));
    size_t off = (size_t)t * e + c;
    float co = (x + wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x) * 0.4472135955f;
    if (block_dst != nullptr) {
        block_dst[off] = add_src[off];
        out[off] = co;
    } else {
        out[off] = add_src[off] + co;
    }
    if (snap != nullptr) {
        float* sn = snap + (size_t)t * e * 3 + (size_t)c * 3;
        sn[0] = h1;
        sn[1] = h2;
        sn[2] = x;
    }
}

extern "C" int rad_shortconv_res_tree(
    hipStream_t s, const float* raw, const float* conv_w, const float* hist,
    float* snap, const float* add_src, float* block_dst, float* out,
    const int* tree_parent, int n_embd, int b
) {
    shortconv_res_tree_k<<<dim3((n_embd + 255) / 256, b), dim3(256), 0, s>>>(
        raw, conv_w, hist, snap, add_src, block_dst, out, tree_parent, n_embd, b
    );
    return 0;
}

extern "C" int rad_wo_conv_res_q4_tree(
    hipStream_t s, const uint8_t* w, const void* xq, float* o_raw,
    const float* conv_w, const float* hist, float* snap,
    const float* add_src, float* block_dst, float* out,
    const int* tree_parent, int n_embd, int q_dim, int b
) {
    if (b >= 12) {
        rad_gemm_q4_0_wmma(s, w, xq, o_raw, n_embd, q_dim, b);
    } else {
        rad_gemm_q4_0_sudot4(s, w, xq, o_raw, n_embd, q_dim, b);
    }
    return rad_shortconv_res_tree(s, o_raw, conv_w, hist, snap, add_src, block_dst, out, tree_parent, n_embd, b);
}

extern "C" int rad_wo_conv_res_q8_tree(
    hipStream_t s, const uint8_t* w, const void* xq, float* o_raw,
    const float* conv_w, const float* hist, float* snap,
    const float* add_src, float* block_dst, float* out,
    const int* tree_parent, int n_embd, int q_dim, int b
) {
    rad_gemm_q8_0_sudot4(s, w, xq, o_raw, n_embd, q_dim, b);
    return rad_shortconv_res_tree(s, o_raw, conv_w, hist, snap, add_src, block_dst, out, tree_parent, n_embd, b);
}

extern "C" int rad_moe_dn_conv_res_q4_tree(
    hipStream_t s, const uint8_t* w, const void* act_q,
    const int* exp_counts, const int* exp_offsets,
    const int* tok_sorted, const int* slot_sorted, const float* wt_sorted,
    float* moe_raw, const float* conv_w, const float* hist, float* snap,
    const float* add_src, float* block_dst, float* out,
    const int* tree_parent, int n_embd, int n_ff, int n_used, int b
) {
    rad_moe_dn_q4_0_sudot4(s, w, act_q, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, moe_raw, n_embd, n_ff, n_used, b);
    return rad_shortconv_res_tree(s, moe_raw, conv_w, hist, snap, add_src, block_dst, out, tree_parent, n_embd, b);
}

extern "C" __global__ void kv_conv_qkvr_store_tree_k(
    float* __restrict__ Q,
    const float* __restrict__ K_raw,
    const float* __restrict__ V_raw,
    float* __restrict__ R,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ k_dyn,
    const float* __restrict__ v_dyn,
    const float* __restrict__ k_hist,
    const float* __restrict__ v_hist,
    float* __restrict__ k_snap,
    float* __restrict__ v_snap,
    const float* __restrict__ q_clip,
    const float* __restrict__ rel_clip,
    void* __restrict__ kc,
    void* __restrict__ vc,
    __half* __restrict__ ks,
    __half* __restrict__ vs,
    const int* __restrict__ d_pos0,
    const int* __restrict__ tree_parent,
    const int* __restrict__ tree_depth,
    int B, int is_swa, int is_q8kv,
    int n_head, int n_head_kv, int dh, int d_rel, int max_ctx,
    float qk_thresh, float rel_thresh, float log_floor, float log_alpha
) {
    int bid = blockIdx.x;
    int lane = threadIdx.x;
    int q_dim = n_head * dh;
    int kv_dim = n_head_kv * dh;
    int r_dim = n_head * d_rel;
    int dyn_dim = n_head_kv * 4;
    int total_q = n_head * B;

    if (bid < total_q) {
        int h = bid / B;
        int t = bid % B;
        int pos = (*d_pos0) + tree_depth[t];
        float tau = 1.0f;
        if (!is_swa) {
            float ratio = fmaxf(1.0f, ((float)pos + 1.0f) / log_floor);
            tau = 1.0f + log_alpha * logf(ratio);
        }
        const float* qch = q_clip + (size_t)h * dh;
        float* qh = Q + (size_t)t * q_dim + (size_t)h * dh;
        float q0 = qh[lane] * qch[lane];
        float q1 = qh[lane + 32] * qch[lane + 32];
        float q2 = qh[lane + 64] * qch[lane + 64];
        float q3 = qh[lane + 96] * qch[lane + 96];
        float ss = tree_warp_sum32_all(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        float fac = fminf(1.0f, qk_thresh / (sqrtf(ss) + 1e-6f)) * tau;
        qh[lane] = q0 * fac;
        qh[lane + 32] = q1 * fac;
        qh[lane + 64] = q2 * fac;
        qh[lane + 96] = q3 * fac;

        float* rh = R + (size_t)t * r_dim + (size_t)h * d_rel;
        const float* rch = rel_clip + (size_t)h * d_rel;
        float rv = (lane < d_rel) ? (rh[lane] * rch[lane]) : 0.0f;
        float rss = tree_warp_sum32_all(rv * rv);
        float rfac = fminf(1.0f, rel_thresh / (sqrtf(rss) + 1e-6f)) * tau;
        if (lane < d_rel) rh[lane] = rv * rfac;
    } else {
        int kv_bid = bid - total_q;
        int kh_idx = kv_bid / B;
        int t = kv_bid % B;
        int pos_tmp = (*d_pos0) + t;
        int slot = is_swa ? (pos_tmp % max_ctx) : pos_tmp;
        int has_dyn = (k_dyn != nullptr && v_dyn != nullptr) ? 1 : 0;
        float sc = has_dyn ? (1.0f / 3.0f) : 0.4472135955f;
        float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
        float vd0 = 0.0f, vd1 = 0.0f, vd2 = 0.0f, vd3 = 0.0f;
        if (has_dyn) {
            const float* dk = k_dyn + (size_t)t * dyn_dim + (size_t)kh_idx * 4;
            const float* dv = v_dyn + (size_t)t * dyn_dim + (size_t)kh_idx * 4;
            kd0 = dk[0]; kd1 = dk[1]; kd2 = dk[2]; kd3 = dk[3];
            vd0 = dv[0]; vd1 = dv[1]; vd2 = dv[2]; vd3 = dv[3];
        }
        int p1 = tree_parent[t];
        int p2 = (p1 >= 0) ? tree_parent[p1] : -1;
        int p3 = (p2 >= 0) ? tree_parent[p2] : -1;
        size_t kvd = (size_t)kv_dim;
        size_t kv3 = kvd * 3;
        float kv_v[4], vv_v[4];
        float kss = 0.0f, vss = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int c = kh_idx * dh + lane + q * 32;
            const float* khc = k_hist + (size_t)c * 3;
            const float* vhc = v_hist + (size_t)c * 3;
            float kx = K_raw[(size_t)t * kvd + c];
            float kh2 = (p1 >= 0) ? K_raw[(size_t)p1 * kvd + c] : khc[2];
            float kh1 = (p2 >= 0) ? K_raw[(size_t)p2 * kvd + c] : ((p1 >= 0) ? khc[2] : khc[1]);
            float kh0 = (p3 >= 0) ? K_raw[(size_t)p3 * kvd + c] : ((p2 >= 0) ? khc[2] : ((p1 >= 0) ? khc[1] : khc[0]));
            const float* kwc = k_conv_w + (size_t)c * 4;
            float kacc = kwc[0] * kh0 + kwc[1] * kh1 + kwc[2] * kh2 + kwc[3] * kx;
            if (has_dyn) kacc += kd0 * kx + kd1 * kh2 + kd2 * kh1 + kd3 * kh0;
            float kout = (kx + kacc) * sc;
            kv_v[q] = kout;
            kss = fmaf(kout, kout, kss);

            float vx = V_raw[(size_t)t * kvd + c];
            float vh2 = (p1 >= 0) ? V_raw[(size_t)p1 * kvd + c] : vhc[2];
            float vh1 = (p2 >= 0) ? V_raw[(size_t)p2 * kvd + c] : ((p1 >= 0) ? vhc[2] : vhc[1]);
            float vh0 = (p3 >= 0) ? V_raw[(size_t)p3 * kvd + c] : ((p2 >= 0) ? vhc[2] : ((p1 >= 0) ? vhc[1] : vhc[0]));
            const float* vwc = v_conv_w + (size_t)c * 4;
            float vacc = vwc[0] * vh0 + vwc[1] * vh1 + vwc[2] * vh2 + vwc[3] * vx;
            if (has_dyn) vacc += vd0 * vx + vd1 * vh2 + vd2 * vh1 + vd3 * vh0;
            float vout = (vx + vacc) * sc;
            vv_v[q] = vout;
            vss = fmaf(vout, vout, vss);

            if (k_snap != nullptr) {
                float* ksn = k_snap + (size_t)t * kv3 + (size_t)c * 3;
                ksn[0] = kh1; ksn[1] = kh2; ksn[2] = kx;
                float* vsn = v_snap + (size_t)t * kv3 + (size_t)c * 3;
                vsn[0] = vh1; vsn[1] = vh2; vsn[2] = vx;
            }
        }
        float kfac = fminf(1.0f, qk_thresh / (sqrtf(tree_warp_sum32_all(kss)) + 1e-6f));
        float vinv = rsqrtf(tree_warp_sum32_all(vss) / (float)dh + 1e-6f);
        size_t slot_idx = (size_t)kh_idx * max_ctx + slot;
        if (is_q8kv) {
            int8_t* kcd = (int8_t*)kc + slot_idx * dh;
            int8_t* vcd = (int8_t*)vc + slot_idx * dh;
            q8kv_quantize_store_128(kv_v[0] * kfac, kv_v[1] * kfac, kv_v[2] * kfac, kv_v[3] * kfac, lane, kcd, ks + slot_idx);
            q8kv_quantize_store_128(vv_v[0] * vinv, vv_v[1] * vinv, vv_v[2] * vinv, vv_v[3] * vinv, lane, vcd, vs + slot_idx);
        } else {
            __half* kch = (__half*)kc + slot_idx * dh;
            __half* vch = (__half*)vc + slot_idx * dh;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int d = lane + q * 32;
                kch[d] = __float2half(kv_v[q] * kfac);
                vch[d] = __float2half(vv_v[q] * vinv);
            }
        }
    }
}

extern "C" int rad_kv_conv_qkvr_store_tree(
    hipStream_t s, float* q, const float* k_raw, const float* v_raw, float* r,
    const float* k_conv_w, const float* v_conv_w, const float* k_dyn, const float* v_dyn,
    const float* k_hist, const float* v_hist, float* k_snap, float* v_snap,
    const float* q_clip, const float* rel_clip, void* kc, void* vc, uint16_t* ks, uint16_t* vs,
    const int* d_pos0, const int* tree_parent, const int* tree_depth,
    int b, int is_swa, int is_q8kv, int n_head, int n_head_kv, int dh, int d_rel, int max_ctx,
    float qk_thresh, float rel_thresh, float log_floor, float log_alpha
) {
    int grid = (n_head + n_head_kv) * b;
    kv_conv_qkvr_store_tree_k<<<dim3(grid), dim3(32), 0, s>>>(
        q, k_raw, v_raw, r, k_conv_w, v_conv_w, k_dyn, v_dyn, k_hist, v_hist, k_snap, v_snap,
        q_clip, rel_clip, kc, vc, (__half*)ks, (__half*)vs, d_pos0, tree_parent, tree_depth,
        b, is_swa, is_q8kv, n_head, n_head_kv, dh, d_rel, max_ctx, qk_thresh, rel_thresh, log_floor, log_alpha
    );
    return 0;
}

__device__ __forceinline__ float4 tree_load_q8kv4(const int8_t* base, size_t slot, int lane, float sc) {
    char4 v = reinterpret_cast<const char4*>(base)[slot * 32 + lane];
    return make_float4((float)v.x * sc, (float)v.y * sc, (float)v.z * sc, (float)v.w * sc);
}

__device__ __forceinline__ float4 tree_load_f16kv4(const __half* base, size_t slot, int lane) {
    uint2 raw = reinterpret_cast<const uint2*>(base)[slot * 32 + lane];
    __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
    __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float tree_dot4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ void tree_attn_step(
    float s_log2, float4 vv, float& m, float& l, float4& o
) {
    float mn = fmaxf(m, s_log2);
    float a = exp2f(m - mn);
    float pr = exp2f(s_log2 - mn);
    l = fmaf(l, a, pr);
    m = mn;
    o.x = fmaf(pr, vv.x, o.x * a);
    o.y = fmaf(pr, vv.y, o.y * a);
    o.z = fmaf(pr, vv.z, o.z * a);
    o.w = fmaf(pr, vv.w, o.w * a);
}

template <int IS_Q8KV>
__global__ void attn_tree_k(
    const float* __restrict__ Q,
    const float* __restrict__ R,
    const float* __restrict__ sinks,
    const float* __restrict__ rel_bias,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    const float* __restrict__ gate,
    const int* __restrict__ d_pos0,
    const int* __restrict__ tree_depth,
    const uint32_t* __restrict__ tree_anc,
    void* __restrict__ out_buf,
    int n_head, int n_head_kv, int dh, int d_rel, int rel_extent,
    int swa_window, int is_swa, int out_q8, int max_ctx, int B
) {
    int h = blockIdx.x;
    int bt0 = blockIdx.y * 2;
    if (h >= n_head || bt0 >= B) return;
    int nt = min(2, B - bt0);
    int kv_h = h / (n_head / n_head_kv);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int q_dim = n_head * dh;
    int r_dim = n_head * d_rel;
    const float LOG2E = 1.4426950408889634f;
    float q_scale = rsqrtf((float)dh) * LOG2E;

    int pos0 = *d_pos0;
    int t_start = is_swa ? max(0, pos0 - swa_window + 1) : 0;
    size_t head_slot_base = (size_t)kv_h * max_ctx;

    int bt1 = bt0 + min(1, nt - 1);
    float4 qv0 = reinterpret_cast<const float4*>(Q + (size_t)bt0 * q_dim + (size_t)h * 128)[lane];
    float4 qv1 = reinterpret_cast<const float4*>(Q + (size_t)bt1 * q_dim + (size_t)h * 128)[lane];
    qv0.x *= q_scale; qv0.y *= q_scale; qv0.z *= q_scale; qv0.w *= q_scale;
    qv1.x *= q_scale; qv1.y *= q_scale; qv1.z *= q_scale; qv1.w *= q_scale;

    float rr0 = (lane < d_rel) ? (R[(size_t)bt0 * r_dim + (size_t)h * d_rel + lane] * LOG2E) : 0.0f;
    float rr1 = (lane < d_rel) ? (R[(size_t)bt1 * r_dim + (size_t)h * d_rel + lane] * LOG2E) : 0.0f;

    float sk0 = sinks[(size_t)bt0 * n_head + h] * LOG2E;
    float sk1 = sinks[(size_t)bt1 * n_head + h] * LOG2E;

    int dep0 = tree_depth[bt0];
    int dep1 = tree_depth[bt1];
    uint32_t anc0 = tree_anc[bt0];
    uint32_t anc1 = tree_anc[bt1];

    float m0 = (wid == 0) ? 0.0f : -1e30f, l0 = (wid == 0) ? 1.0f : 0.0f;
    float m1 = (wid == 0) ? 0.0f : -1e30f, l1 = (wid == 0) ? 1.0f : 0.0f;
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int8_t* kc8 = (const int8_t*)k_cache + head_slot_base * 128;
    const int8_t* vc8 = (const int8_t*)v_cache + head_slot_base * 128;
    const __half* kc16 = (const __half*)k_cache + head_slot_base * 128;
    const __half* vc16 = (const __half*)v_cache + head_slot_base * 128;
    const __half* ks_base = IS_Q8KV ? (k_scale + head_slot_base) : nullptr;
    const __half* vs_base = IS_Q8KV ? (v_scale + head_slot_base) : nullptr;

    for (int t = t_start + wid; t < pos0; t += 8) {
        int kv_slot = is_swa ? (t % max_ctx) : t;
        float4 kv, vv;
        if constexpr (IS_Q8KV) {
            kv = tree_load_q8kv4(kc8, (size_t)kv_slot, lane, __half2float(ks_base[kv_slot]));
            vv = tree_load_q8kv4(vc8, (size_t)kv_slot, lane, __half2float(vs_base[kv_slot]));
        } else {
            kv = tree_load_f16kv4(kc16, (size_t)kv_slot, lane);
            vv = tree_load_f16kv4(vc16, (size_t)kv_slot, lane);
        }

        int d0 = pos0 + dep0 - t;
        if (!is_swa || d0 < swa_window) {
            float rp = (d0 < rel_extent && lane < d_rel) ? (rel_bias[(size_t)d0 * d_rel + lane] * rr0) : 0.0f;
            float s = tree_warp_sum32_all(tree_dot4(qv0, kv) + rp) - sk0;
            tree_attn_step(s, vv, m0, l0, o0);
        }
        if (nt > 1) {
            int d1 = pos0 + dep1 - t;
            if (!is_swa || d1 < swa_window) {
                float rp = (d1 < rel_extent && lane < d_rel) ? (rel_bias[(size_t)d1 * d_rel + lane] * rr1) : 0.0f;
                float s = tree_warp_sum32_all(tree_dot4(qv1, kv) + rp) - sk1;
                tree_attn_step(s, vv, m1, l1, o1);
            }
        }
    }

    for (int j = wid; j < B; j += 8) {
        uint32_t bit = 1u << (uint32_t)j;
        int kv_slot = is_swa ? ((pos0 + j) % max_ctx) : (pos0 + j);
        int dj = tree_depth[j];
        float4 kv, vv;
        if constexpr (IS_Q8KV) {
            kv = tree_load_q8kv4(kc8, (size_t)kv_slot, lane, __half2float(ks_base[kv_slot]));
            vv = tree_load_q8kv4(vc8, (size_t)kv_slot, lane, __half2float(vs_base[kv_slot]));
        } else {
            kv = tree_load_f16kv4(kc16, (size_t)kv_slot, lane);
            vv = tree_load_f16kv4(vc16, (size_t)kv_slot, lane);
        }

        if ((anc0 & bit) != 0u) {
            int d0 = dep0 - dj;
            float rp = (d0 < rel_extent && lane < d_rel) ? (rel_bias[(size_t)d0 * d_rel + lane] * rr0) : 0.0f;
            float s = tree_warp_sum32_all(tree_dot4(qv0, kv) + rp) - sk0;
            tree_attn_step(s, vv, m0, l0, o0);
        }
        if (nt > 1 && (anc1 & bit) != 0u) {
            int d1 = dep1 - dj;
            float rp = (d1 < rel_extent && lane < d_rel) ? (rel_bias[(size_t)d1 * d_rel + lane] * rr1) : 0.0f;
            float s = tree_warp_sum32_all(tree_dot4(qv1, kv) + rp) - sk1;
            tree_attn_step(s, vv, m1, l1, o1);
        }
    }

    __shared__ float sm_m[2][8];
    __shared__ float sm_l[2][8];
    __shared__ float sm_o[2][8][128];
    if (lane == 0) {
        sm_m[0][wid] = m0; sm_l[0][wid] = l0;
        sm_m[1][wid] = m1; sm_l[1][wid] = l1;
    }
    reinterpret_cast<float4*>(sm_o[0][wid])[lane] = o0;
    reinterpret_cast<float4*>(sm_o[1][wid])[lane] = o1;
    __syncthreads();

    int q_idx = wid;
    if (q_idx < nt) {
        int bt = bt0 + q_idx;
        int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
        float gm = sm_m[q_idx][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sm_m[q_idx][w]);
        float gl = 0.0f, go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = exp2f(sm_m[q_idx][w] - gm);
            gl += sm_l[q_idx][w] * sc;
            go0 = fmaf(sm_o[q_idx][w][d0], sc, go0);
            go1 = fmaf(sm_o[q_idx][w][d1], sc, go1);
            go2 = fmaf(sm_o[q_idx][w][d2], sc, go2);
            go3 = fmaf(sm_o[q_idx][w][d3], sc, go3);
        }
        float inv_l = 1.0f / gl;
        float r0 = go0 * inv_l, r1 = go1 * inv_l, r2 = go2 * inv_l, r3 = go3 * inv_l;
        if (gate != nullptr) {
            const float* gh = gate + (size_t)bt * q_dim + (size_t)h * 128;
            r0 /= (1.0f + expf(-gh[d0]));
            r1 /= (1.0f + expf(-gh[d1]));
            r2 /= (1.0f + expf(-gh[d2]));
            r3 /= (1.0f + expf(-gh[d3]));
        }
        if (out_q8) {
            int nblk = q_dim >> 5;
            q8kv_q8_1_blk* dst = (q8kv_q8_1_blk*)out_buf + (size_t)bt * nblk + (size_t)h * 4;
            tree_store_q8_1_fast(r0, lane, dst + 0);
            tree_store_q8_1_fast(r1, lane, dst + 1);
            tree_store_q8_1_fast(r2, lane, dst + 2);
            tree_store_q8_1_fast(r3, lane, dst + 3);
        } else {
            float* oh = (float*)out_buf + (size_t)bt * q_dim + (size_t)h * 128;
            oh[d0] = r0; oh[d1] = r1; oh[d2] = r2; oh[d3] = r3;
        }
    }
}

template <int IS_Q8KV>
__global__ void attn_tree_gqa3_k(
    const float* __restrict__ Q,
    const float* __restrict__ R,
    const float* __restrict__ sinks,
    const float* __restrict__ rel_bias,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    const float* __restrict__ gate,
    const int* __restrict__ d_pos0,
    const int* __restrict__ tree_depth,
    const uint32_t* __restrict__ tree_anc,
    void* __restrict__ out_buf,
    int n_head, int n_head_kv, int dh, int d_rel, int rel_extent,
    int swa_window, int is_swa, int out_q8, int max_ctx, int B
) {
    int kv_h = blockIdx.x;
    int bt0 = blockIdx.y * 2;
    if (kv_h >= n_head_kv || bt0 >= B) return;
    int nt = min(2, B - bt0);
    int bt1 = bt0 + min(1, nt - 1);
    int h0 = kv_h * 3;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int q_dim = n_head * dh;
    int r_dim = n_head * d_rel;
    const float LOG2E = 1.4426950408889634f;
    float q_scale = rsqrtf((float)dh) * LOG2E;

    int pos0 = *d_pos0;
    int t_start = is_swa ? max(0, pos0 - swa_window + 1) : 0;
    size_t head_slot_base = (size_t)kv_h * max_ctx;

    float4 qv0[3], qv1[3];
    float rr0[3], rr1[3];
    float sk0[3], sk1[3];
    float m0[3], l0[3], m1[3], l1[3];
    float4 o0[3], o1[3];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        int h = h0 + g;
        float4 a = reinterpret_cast<const float4*>(Q + (size_t)bt0 * q_dim + (size_t)h * 128)[lane];
        float4 b = reinterpret_cast<const float4*>(Q + (size_t)bt1 * q_dim + (size_t)h * 128)[lane];
        a.x *= q_scale; a.y *= q_scale; a.z *= q_scale; a.w *= q_scale;
        b.x *= q_scale; b.y *= q_scale; b.z *= q_scale; b.w *= q_scale;
        qv0[g] = a;
        qv1[g] = b;
        rr0[g] = (lane < d_rel) ? (R[(size_t)bt0 * r_dim + (size_t)h * d_rel + lane] * LOG2E) : 0.0f;
        rr1[g] = (lane < d_rel) ? (R[(size_t)bt1 * r_dim + (size_t)h * d_rel + lane] * LOG2E) : 0.0f;
        sk0[g] = sinks[(size_t)bt0 * n_head + h] * LOG2E;
        sk1[g] = sinks[(size_t)bt1 * n_head + h] * LOG2E;
        m0[g] = (wid == 0) ? 0.0f : -1e30f;
        l0[g] = (wid == 0) ? 1.0f : 0.0f;
        m1[g] = (wid == 0) ? 0.0f : -1e30f;
        l1[g] = (wid == 0) ? 1.0f : 0.0f;
        o0[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o1[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    int dep0 = tree_depth[bt0];
    int dep1 = tree_depth[bt1];
    uint32_t anc0 = tree_anc[bt0];
    uint32_t anc1 = tree_anc[bt1];

    const int8_t* kc8 = (const int8_t*)k_cache + head_slot_base * 128;
    const int8_t* vc8 = (const int8_t*)v_cache + head_slot_base * 128;
    const __half* kc16 = (const __half*)k_cache + head_slot_base * 128;
    const __half* vc16 = (const __half*)v_cache + head_slot_base * 128;
    const __half* ks_base = IS_Q8KV ? (k_scale + head_slot_base) : nullptr;
    const __half* vs_base = IS_Q8KV ? (v_scale + head_slot_base) : nullptr;

    for (int t = t_start + wid; t < pos0; t += 8) {
        int kv_slot = is_swa ? (t % max_ctx) : t;
        float4 kv, vv;
        if constexpr (IS_Q8KV) {
            kv = tree_load_q8kv4(kc8, (size_t)kv_slot, lane, __half2float(ks_base[kv_slot]));
            vv = tree_load_q8kv4(vc8, (size_t)kv_slot, lane, __half2float(vs_base[kv_slot]));
        } else {
            kv = tree_load_f16kv4(kc16, (size_t)kv_slot, lane);
            vv = tree_load_f16kv4(vc16, (size_t)kv_slot, lane);
        }

        int d0 = pos0 + dep0 - t;
        if (!is_swa || d0 < swa_window) {
            float rb = (d0 < rel_extent && lane < d_rel) ? rel_bias[(size_t)d0 * d_rel + lane] : 0.0f;
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                float s = tree_warp_sum32_all(tree_dot4(qv0[g], kv) + rb * rr0[g]) - sk0[g];
                tree_attn_step(s, vv, m0[g], l0[g], o0[g]);
            }
        }
        if (nt > 1) {
            int d1 = pos0 + dep1 - t;
            if (!is_swa || d1 < swa_window) {
                float rb = (d1 < rel_extent && lane < d_rel) ? rel_bias[(size_t)d1 * d_rel + lane] : 0.0f;
#pragma unroll
                for (int g = 0; g < 3; ++g) {
                    float s = tree_warp_sum32_all(tree_dot4(qv1[g], kv) + rb * rr1[g]) - sk1[g];
                    tree_attn_step(s, vv, m1[g], l1[g], o1[g]);
                }
            }
        }
    }

    for (int j = wid; j < B; j += 8) {
        uint32_t bit = 1u << (uint32_t)j;
        int kv_slot = is_swa ? ((pos0 + j) % max_ctx) : (pos0 + j);
        int dj = tree_depth[j];
        float4 kv, vv;
        if constexpr (IS_Q8KV) {
            kv = tree_load_q8kv4(kc8, (size_t)kv_slot, lane, __half2float(ks_base[kv_slot]));
            vv = tree_load_q8kv4(vc8, (size_t)kv_slot, lane, __half2float(vs_base[kv_slot]));
        } else {
            kv = tree_load_f16kv4(kc16, (size_t)kv_slot, lane);
            vv = tree_load_f16kv4(vc16, (size_t)kv_slot, lane);
        }

        if ((anc0 & bit) != 0u) {
            int d0 = dep0 - dj;
            float rb = (d0 < rel_extent && lane < d_rel) ? rel_bias[(size_t)d0 * d_rel + lane] : 0.0f;
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                float s = tree_warp_sum32_all(tree_dot4(qv0[g], kv) + rb * rr0[g]) - sk0[g];
                tree_attn_step(s, vv, m0[g], l0[g], o0[g]);
            }
        }
        if (nt > 1 && (anc1 & bit) != 0u) {
            int d1 = dep1 - dj;
            float rb = (d1 < rel_extent && lane < d_rel) ? rel_bias[(size_t)d1 * d_rel + lane] : 0.0f;
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                float s = tree_warp_sum32_all(tree_dot4(qv1[g], kv) + rb * rr1[g]) - sk1[g];
                tree_attn_step(s, vv, m1[g], l1[g], o1[g]);
            }
        }
    }

    __shared__ float sm_m[6][8];
    __shared__ float sm_l[6][8];
    __shared__ float sm_o[6][8][128];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (lane == 0) {
            sm_m[g][wid] = m0[g]; sm_l[g][wid] = l0[g];
            sm_m[3 + g][wid] = m1[g]; sm_l[3 + g][wid] = l1[g];
        }
        reinterpret_cast<float4*>(sm_o[g][wid])[lane] = o0[g];
        reinterpret_cast<float4*>(sm_o[3 + g][wid])[lane] = o1[g];
    }
    __syncthreads();

    if (wid < nt * 3) {
        int q_idx = wid / 3;
        int g = wid % 3;
        int h = h0 + g;
        int bt = bt0 + q_idx;
        int d0 = lane, d1 = lane + 32, d2 = lane + 64, d3 = lane + 96;
        float gm = sm_m[wid][0];
#pragma unroll
        for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sm_m[wid][w]);
        float gl = 0.0f, go0 = 0.0f, go1 = 0.0f, go2 = 0.0f, go3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = exp2f(sm_m[wid][w] - gm);
            gl += sm_l[wid][w] * sc;
            go0 = fmaf(sm_o[wid][w][d0], sc, go0);
            go1 = fmaf(sm_o[wid][w][d1], sc, go1);
            go2 = fmaf(sm_o[wid][w][d2], sc, go2);
            go3 = fmaf(sm_o[wid][w][d3], sc, go3);
        }
        float inv_l = 1.0f / gl;
        float r0 = go0 * inv_l, r1 = go1 * inv_l, r2 = go2 * inv_l, r3 = go3 * inv_l;
        if (gate != nullptr) {
            const float* gh = gate + (size_t)bt * q_dim + (size_t)h * 128;
            r0 /= (1.0f + expf(-gh[d0]));
            r1 /= (1.0f + expf(-gh[d1]));
            r2 /= (1.0f + expf(-gh[d2]));
            r3 /= (1.0f + expf(-gh[d3]));
        }
        if (out_q8) {
            int nblk = q_dim >> 5;
            q8kv_q8_1_blk* dst = (q8kv_q8_1_blk*)out_buf + (size_t)bt * nblk + (size_t)h * 4;
            tree_store_q8_1_fast(r0, lane, dst + 0);
            tree_store_q8_1_fast(r1, lane, dst + 1);
            tree_store_q8_1_fast(r2, lane, dst + 2);
            tree_store_q8_1_fast(r3, lane, dst + 3);
        } else {
            float* oh = (float*)out_buf + (size_t)bt * q_dim + (size_t)h * 128;
            oh[d0] = r0; oh[d1] = r1; oh[d2] = r2; oh[d3] = r3;
        }
    }
}

extern "C" int rad_attn_tree(
    hipStream_t s, const float* q, const float* r, const float* sinks, const float* rel_bias,
    const void* kc, const void* vc, const uint16_t* ks, const uint16_t* vs, const float* gate,
    const int* d_pos0, const int* tree_depth, const uint32_t* tree_anc, void* out_buf,
    int n_head, int n_head_kv, int dh, int d_rel, int rel_extent, int swa_window,
    int is_swa, int is_q8kv, int out_q8, int max_ctx, int b
) {
    if (n_head == n_head_kv * 3 && dh == 128) {
        dim3 grid(n_head_kv, (b + 1) / 2);
        if (is_q8kv) {
            attn_tree_gqa3_k<1><<<grid, dim3(256), 0, s>>>(
                q, r, sinks, rel_bias, kc, vc, (const __half*)ks, (const __half*)vs, gate,
                d_pos0, tree_depth, tree_anc, out_buf,
                n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, out_q8, max_ctx, b
            );
        } else {
            attn_tree_gqa3_k<0><<<grid, dim3(256), 0, s>>>(
                q, r, sinks, rel_bias, kc, vc, nullptr, nullptr, gate,
                d_pos0, tree_depth, tree_anc, out_buf,
                n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, out_q8, max_ctx, b
            );
        }
        return 0;
    }
    dim3 grid(n_head, (b + 1) / 2);
    if (is_q8kv) {
        attn_tree_k<1><<<grid, dim3(256), 0, s>>>(
            q, r, sinks, rel_bias, kc, vc, (const __half*)ks, (const __half*)vs, gate,
            d_pos0, tree_depth, tree_anc, out_buf,
            n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, out_q8, max_ctx, b
        );
    } else {
        attn_tree_k<0><<<grid, dim3(256), 0, s>>>(
            q, r, sinks, rel_bias, kc, vc, nullptr, nullptr, gate,
            d_pos0, tree_depth, tree_anc, out_buf,
            n_head, n_head_kv, dh, d_rel, rel_extent, swa_window, is_swa, out_q8, max_ctx, b
        );
    }
    return 0;
}

extern "C" __global__ void tree_compact_kv_slot_k(
    void* __restrict__ kc,
    void* __restrict__ vc,
    __half* __restrict__ ks,
    __half* __restrict__ vs,
    const int* __restrict__ d_path,
    int pos0, int max_ctx, int n_head_kv, int dh, int is_swa, int is_q8kv, int n_acc
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= n_head_kv || d >= dh) return;
    size_t hbase = (size_t)h * max_ctx;
    for (int step = 1; step < n_acc; ++step) {
        int src_idx = d_path[step];
        if (src_idx == step) continue;
        int s_slot = is_swa ? ((pos0 + src_idx) % max_ctx) : (pos0 + src_idx);
        int d_slot = is_swa ? ((pos0 + step) % max_ctx) : (pos0 + step);
        size_t sidx = hbase + s_slot;
        size_t didx = hbase + d_slot;
        if (is_q8kv) {
            ((int8_t*)kc)[didx * dh + d] = ((int8_t*)kc)[sidx * dh + d];
            ((int8_t*)vc)[didx * dh + d] = ((int8_t*)vc)[sidx * dh + d];
            if (d == 0) {
                ks[didx] = ks[sidx];
                vs[didx] = vs[sidx];
            }
        } else {
            ((__half*)kc)[didx * dh + d] = ((__half*)kc)[sidx * dh + d];
            ((__half*)vc)[didx * dh + d] = ((__half*)vc)[sidx * dh + d];
        }
    }
}

extern "C" int rad_tree_compact_kv_slot(
    hipStream_t s, void* kc, void* vc, uint16_t* ks, uint16_t* vs,
    const int* d_path, int pos0, int max_ctx, int n_head_kv, int dh,
    int is_swa, int is_q8kv, int n_acc
) {
    tree_compact_kv_slot_k<<<dim3(n_head_kv), dim3(dh), 0, s>>>(
        kc, vc, (__half*)ks, (__half*)vs, d_path, pos0, max_ctx, n_head_kv, dh, is_swa, is_q8kv, n_acc
    );
    return 0;
}

extern "C" __global__ void dstreamer_pack_verify_meta_k(
    const int* __restrict__ d_tree_pack,
    int* __restrict__ d_verify_meta,
    int pos0,
    int b,
    int is_tree
) {
    int i = threadIdx.x;
    if (i >= b) return;
    int tok = d_tree_pack[4 + i];
    int par = is_tree ? d_tree_pack[36 + i] : (i - 1);
    int dep = is_tree ? d_tree_pack[68 + i] : i;
    uint32_t anc = is_tree
        ? reinterpret_cast<const uint32_t*>(d_tree_pack)[100 + i]
        : ((i >= 31) ? 0xFFFFFFFFu : ((1u << (i + 1)) - 1u));
    d_verify_meta[i] = tok;
    d_verify_meta[64 + i] = pos0 + dep;
    d_verify_meta[128 + i] = pos0 + i;
    d_verify_meta[192 + i] = par;
    d_verify_meta[256 + i * 2] = (int)anc;
    d_verify_meta[256 + i * 2 + 1] = 0;
}

extern "C" int rad_dstreamer_pack_verify_meta(
    hipStream_t s, const int* d_tree_pack, int* d_verify_meta,
    int pos0, int b, int is_tree
) {
    dstreamer_pack_verify_meta_k<<<dim3(1), dim3(32), 0, s>>>(
        d_tree_pack, d_verify_meta, pos0, b, is_tree
    );
    return 0;
}
