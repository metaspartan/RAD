#include "rad_wmma_common.cuh"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

static __device__ __forceinline__ float ubt_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

template <int D_LANES>
__global__ void rad_llm_gqa_tree_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap
) {
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int kh = blockIdx.x;
    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int qi = blockIdx.y * 8 + wid;
    bool active = (kh < n_head_kv && qi < total_q);
    int t = active ? (qi / gqa) : 0;
    int h = active ? (kh * gqa + (qi % gqa)) : 0;
    int end = pos0 + b_cnt;
    int start = (swa_window > 0 && end > swa_window) ? (end - swa_window) : 0;
    const float LOG2E = 1.4426950408889634f;
    float scale = rsqrtf((float)dh) * (softcap > 0.0f ? 1.0f : LOG2E);
    uint64_t anc = (active && d_tree_anc != nullptr) ? d_tree_anc[t] : ~0ULL;

    float q_reg[D_LANES];
    float o_reg[D_LANES];
#pragma unroll
    for (int i = 0; i < D_LANES; ++i) {
        int d = lane + i * 32;
        q_reg[i] = (active && d < dh) ? (q[((size_t)t * n_head + h) * dh + d] * scale) : 0.0f;
        o_reg[i] = 0.0f;
    }

    constexpr int STRIDE = D_LANES * 32;
    __shared__ __half sm_k[8 * STRIDE];
    __shared__ __half sm_v[8 * STRIDE];

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s0 = start; s0 < end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < end) {
            size_t off = ((size_t)s_load * n_head_kv + kh) * dh;
            if (D_LANES == 8 && dh == 256) {
                reinterpret_cast<uint4*>(sm_k + wid * STRIDE)[lane] = reinterpret_cast<const uint4*>(kc + off)[lane];
                reinterpret_cast<uint4*>(sm_v + wid * STRIDE)[lane] = reinterpret_cast<const uint4*>(vc + off)[lane];
            } else if (D_LANES == 4 && dh == 128) {
                reinterpret_cast<uint2*>(sm_k + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(kc + off)[lane];
                reinterpret_cast<uint2*>(sm_v + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(vc + off)[lane];
            } else {
                for (int d = lane; d < dh; d += 32) {
                    sm_k[wid * STRIDE + d] = kc[off + d];
                    sm_v[wid * STRIDE + d] = vc[off + d];
                }
            }
        }
        __syncthreads();
        if (active) {
            int tile_n = end - s0;
            if (tile_n > 8) tile_n = 8;
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s >= pos0) {
                    int j = s - pos0;
                    if (((anc >> (uint32_t)j) & 1ULL) == 0ULL) continue;
                }
                const __half* kp = sm_k + k * STRIDE;
                const __half* vp = sm_v + k * STRIDE;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < D_LANES; ++i) {
                    int d = lane + i * 32;
                    if (d < dh) dot = fmaf(q_reg[i], __half2float(kp[d]), dot);
                }
                dot = ubt_warp_sum(dot);
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                if (dot > m_loc) {
                    float eo = exp2f(m_loc - dot);
                    l_loc = fmaf(l_loc, eo, 1.0f);
                    m_loc = dot;
#pragma unroll
                    for (int i = 0; i < D_LANES; ++i) {
                        int d = lane + i * 32;
                        float vv = (d < dh) ? __half2float(vp[d]) : 0.0f;
                        o_reg[i] = fmaf(o_reg[i], eo, vv);
                    }
                } else {
                    float ec = exp2f(dot - m_loc);
                    l_loc += ec;
#pragma unroll
                    for (int i = 0; i < D_LANES; ++i) {
                        int d = lane + i * 32;
                        float vv = (d < dh) ? __half2float(vp[d]) : 0.0f;
                        o_reg[i] = fmaf(ec, vv, o_reg[i]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        float inv_l = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
        float* oh = out + ((size_t)t * n_head + h) * dh;
#pragma unroll
        for (int i = 0; i < D_LANES; ++i) {
            int d = lane + i * 32;
            if (d < dh) oh[d] = o_reg[i] * inv_l;
        }
    }
}

template <int D_LANES>
__global__ void rad_llm_gqa_tree_splitk_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int n_splits
) {
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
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
    int span = end_all - start_all;
    int chunk = (span + n_splits - 1) / n_splits;
    int s_beg = start_all + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);
    const float LOG2E = 1.4426950408889634f;
    float scale = rsqrtf((float)dh) * (softcap > 0.0f ? 1.0f : LOG2E);
    uint64_t anc = (active && d_tree_anc != nullptr) ? d_tree_anc[t] : ~0ULL;

    float q_reg[D_LANES];
    float o_reg[D_LANES];
#pragma unroll
    for (int i = 0; i < D_LANES; ++i) {
        int d = lane + i * 32;
        q_reg[i] = (active && d < dh) ? (q[((size_t)t * n_head + h) * dh + d] * scale) : 0.0f;
        o_reg[i] = 0.0f;
    }

    constexpr int STRIDE = D_LANES * 32;
    __shared__ __half sm_k[8 * STRIDE];
    __shared__ __half sm_v[8 * STRIDE];

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s0 = s_beg; s0 < s_end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < s_end) {
            size_t off = ((size_t)s_load * n_head_kv + kh) * dh;
            if (D_LANES == 8 && dh == 256) {
                reinterpret_cast<uint4*>(sm_k + wid * STRIDE)[lane] = reinterpret_cast<const uint4*>(kc + off)[lane];
                reinterpret_cast<uint4*>(sm_v + wid * STRIDE)[lane] = reinterpret_cast<const uint4*>(vc + off)[lane];
            } else if (D_LANES == 4 && dh == 128) {
                reinterpret_cast<uint2*>(sm_k + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(kc + off)[lane];
                reinterpret_cast<uint2*>(sm_v + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(vc + off)[lane];
            } else {
                for (int d = lane; d < dh; d += 32) {
                    sm_k[wid * STRIDE + d] = kc[off + d];
                    sm_v[wid * STRIDE + d] = vc[off + d];
                }
            }
        }
        __syncthreads();
        if (active) {
            int tile_n = s_end - s0;
            if (tile_n > 8) tile_n = 8;
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s >= pos0) {
                    int j = s - pos0;
                    if (((anc >> (uint32_t)j) & 1ULL) == 0ULL) continue;
                }
                const __half* kp = sm_k + k * STRIDE;
                const __half* vp = sm_v + k * STRIDE;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < D_LANES; ++i) {
                    int d = lane + i * 32;
                    if (d < dh) dot = fmaf(q_reg[i], __half2float(kp[d]), dot);
                }
                dot = ubt_warp_sum(dot);
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                if (dot > m_loc) {
                    float eo = exp2f(m_loc - dot);
                    l_loc = fmaf(l_loc, eo, 1.0f);
                    m_loc = dot;
#pragma unroll
                    for (int i = 0; i < D_LANES; ++i) {
                        int d = lane + i * 32;
                        float vv = (d < dh) ? __half2float(vp[d]) : 0.0f;
                        o_reg[i] = fmaf(o_reg[i], eo, vv);
                    }
                } else {
                    float ec = exp2f(dot - m_loc);
                    l_loc += ec;
#pragma unroll
                    for (int i = 0; i < D_LANES; ++i) {
                        int d = lane + i * 32;
                        float vv = (d < dh) ? __half2float(vp[d]) : 0.0f;
                        o_reg[i] = fmaf(ec, vv, o_reg[i]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        size_t sidx = ((size_t)t * n_head + h) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            sk_m[sidx] = m_loc;
            sk_l[sidx] = l_loc;
        }
        float* op = sk_o + sidx * (size_t)dh;
#pragma unroll
        for (int i = 0; i < D_LANES; ++i) {
            int d = lane + i * 32;
            if (d < dh) op[d] = o_reg[i];
        }
    }
}

__global__ void rad_llm_gqa_tree_splitk_reduce_k(
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    const float* __restrict__ sk_o,
    float* __restrict__ out,
    int n_head, int dh, int n_splits
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    size_t base = ((size_t)t * n_head + h) * (size_t)n_splits;
    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float ms = sk_m[base + sp];
        if (ms > m_max) m_max = ms;
    }
    float l_sum = 0.0f;
    float w_sp[16];
    for (int sp = 0; sp < n_splits; ++sp) {
        float ls = sk_l[base + sp];
        float w = (ls > 0.0f) ? exp2f(sk_m[base + sp] - m_max) : 0.0f;
        w_sp[sp] = w;
        l_sum += ls * w;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* oh = out + ((size_t)t * n_head + h) * (size_t)dh;
    for (int d = tid; d < dh; d += blockDim.x) {
        float acc = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            acc = fmaf(w_sp[sp], sk_o[(base + sp) * (size_t)dh + d], acc);
        }
        oh[d] = acc * inv_l;
    }
}

static float* g_ubt_sk_m = nullptr;
static float* g_ubt_sk_l = nullptr;
static float* g_ubt_sk_o = nullptr;
static size_t g_ubt_sk_cap_ml = 0;
static size_t g_ubt_sk_cap_o = 0;

static void ensure_ubt_splitk(size_t need_ml, size_t need_o) {
    if (need_ml > g_ubt_sk_cap_ml) {
        if (g_ubt_sk_m) (void)hipFree(g_ubt_sk_m);
        if (g_ubt_sk_l) (void)hipFree(g_ubt_sk_l);
        size_t alloc_ml = need_ml < (64ULL * 64ULL * 16ULL) ? (64ULL * 64ULL * 16ULL) : need_ml;
        (void)hipMalloc(&g_ubt_sk_m, alloc_ml * sizeof(float));
        (void)hipMalloc(&g_ubt_sk_l, alloc_ml * sizeof(float));
        g_ubt_sk_cap_ml = alloc_ml;
    }
    if (need_o > g_ubt_sk_cap_o) {
        if (g_ubt_sk_o) (void)hipFree(g_ubt_sk_o);
        size_t alloc_o = need_o < (64ULL * 64ULL * 16ULL * 256ULL) ? (64ULL * 64ULL * 16ULL * 256ULL) : need_o;
        (void)hipMalloc(&g_ubt_sk_o, alloc_o * sizeof(float));
        g_ubt_sk_cap_o = alloc_o;
    }
}

extern "C" __global__ void rad_llm_kv_compact_tree_k(
    __half* __restrict__ kc,
    __half* __restrict__ vc,
    const int* __restrict__ d_path,
    int pos0, int n_head_kv, int dh, int n_acc
) {
    int h = blockIdx.x;
    int d0 = threadIdx.x;
    if (h >= n_head_kv) return;
    for (int step = 1; step < n_acc; ++step) {
        int src = d_path[step];
        if (src == step) continue;
        size_t soff = ((size_t)(pos0 + src) * n_head_kv + h) * dh;
        size_t doff = ((size_t)(pos0 + step) * n_head_kv + h) * dh;
        for (int d = d0; d < dh; d += blockDim.x) {
            kc[doff + d] = kc[soff + d];
            vc[doff + d] = vc[soff + d];
        }
    }
}

extern "C" __global__ void rad_llm_gdn_conv_silu_tree_k(
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    const int* __restrict__ d_tree_parent,
    float* __restrict__ qkv_out,
    int conv_dim, int d_conv, int b_cnt
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= conv_dim || t >= b_cnt) return;
    int hist = d_conv - 1;
    const float* cw = conv_w + (size_t)c * d_conv;
    int nodes[8];
    int cur = t;
    for (int back = 0; back < d_conv; ++back) {
        nodes[d_conv - 1 - back] = cur;
        cur = (cur >= 0) ? d_tree_parent[cur] : (cur - 1);
    }
    float acc = 0.0f;
    for (int tap = 0; tap < d_conv; ++tap) {
        int nid = nodes[tap];
        float v;
        if (nid >= 0) {
            v = qkv[(size_t)nid * conv_dim + c];
        } else {
            int hs = hist + nid;
            v = (hs >= 0 && hs < hist) ? conv_state[(size_t)hs * conv_dim + c] : 0.0f;
        }
        acc = fmaf(v, cw[tap], acc);
    }
    qkv_out[(size_t)t * conv_dim + c] = acc / (1.0f + expf(-acc));
}

extern "C" __global__ void rad_llm_gdn_recur_tree_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_state,
    float* __restrict__ tree_ssm,
    const int* __restrict__ d_tree_parent,
    float* __restrict__ out,
    int n_k_heads, int n_v_heads, int head_dim, int b_cnt, float eps
) {
    int sg = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int hv = blockIdx.y;
    int row0 = (blockIdx.x * 4 + sg) * 4;
    if (hv >= n_v_heads || row0 >= head_dim) return;
    int r1 = min(row0 + 1, head_dim - 1);
    int r2 = min(row0 + 2, head_dim - 1);
    int r3 = min(row0 + 3, head_dim - 1);
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * head_dim;
    int v_dim = n_v_heads * head_dim;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = rsqrtf((float)head_dim);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    size_t layer_elems = (size_t)n_v_heads * head_dim * head_dim;
    size_t h_off = (size_t)hv * head_dim * head_dim;
    size_t o0 = h_off + (size_t)row0 * head_dim;
    size_t o1 = h_off + (size_t)r1 * head_dim;
    size_t o2 = h_off + (size_t)r2 * head_dim;
    size_t o3 = h_off + (size_t)r3 * head_dim;

    uint64_t need_store = 0ULL;
    for (int j = 1; j < b_cnt; ++j) {
        int p = d_tree_parent[j];
        if (p >= 0 && j != p + 1) need_store |= (1ULL << (uint32_t)p);
    }

    float4 sr0, sr1, sr2, sr3;
    int last_t = -2;
    for (int t = 0; t < b_cnt; ++t) {
        int par = d_tree_parent[t];
        if (par != last_t) {
            const float* src = (par < 0) ? ssm_state : (tree_ssm + (size_t)par * layer_elems);
            sr0 = reinterpret_cast<const float4*>(src + o0)[lane];
            sr1 = reinterpret_cast<const float4*>(src + o1)[lane];
            sr2 = reinterpret_cast<const float4*>(src + o2)[lane];
            sr3 = reinterpret_cast<const float4*>(src + o3)[lane];
        }
        const float* qt = qkv_conv + (size_t)t * conv_dim;
        const float4* qh4 = reinterpret_cast<const float4*>(qt + (size_t)hk * head_dim);
        const float4* kh4 = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * head_dim);
        const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * head_dim;
        float4 qv = qh4[lane];
        float4 kv = kh4[lane];
        float qq = ubt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        float kk = ubt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        float aeps = fabsf(eps);
        float inv_q = rsqrtf(qq + aeps) * q_scale;
        float inv_k = rsqrtf(kk + aeps);
        qv.x *= inv_q; qv.y *= inv_q; qv.z *= inv_q; qv.w *= inv_q;
        kv.x *= inv_k; kv.y *= inv_k; kv.z *= inv_k; kv.w *= inv_k;
        float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
        float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
        float decay = expf(sa * sp);
        float bv = 1.0f / (1.0f + expf(-beta[(size_t)t * n_v_heads + hv]));
        sr0.x *= decay; sr0.y *= decay; sr0.z *= decay; sr0.w *= decay;
        sr1.x *= decay; sr1.y *= decay; sr1.z *= decay; sr1.w *= decay;
        sr2.x *= decay; sr2.y *= decay; sr2.z *= decay; sr2.w *= decay;
        sr3.x *= decay; sr3.y *= decay; sr3.z *= decay; sr3.w *= decay;
        float km0 = ubt_warp_sum(sr0.x * kv.x + sr0.y * kv.y + sr0.z * kv.z + sr0.w * kv.w);
        float km1 = ubt_warp_sum(sr1.x * kv.x + sr1.y * kv.y + sr1.z * kv.z + sr1.w * kv.w);
        float km2 = ubt_warp_sum(sr2.x * kv.x + sr2.y * kv.y + sr2.z * kv.z + sr2.w * kv.w);
        float km3 = ubt_warp_sum(sr3.x * kv.x + sr3.y * kv.y + sr3.z * kv.z + sr3.w * kv.w);
        float4 v4 = (row0 + 3 < head_dim)
            ? *reinterpret_cast<const float4*>(vh + row0)
            : make_float4(vh[row0], vh[r1], vh[r2], vh[r3]);
        float d0 = (v4.x - km0) * bv, d1 = (v4.y - km1) * bv;
        float d2 = (v4.z - km2) * bv, d3 = (v4.w - km3) * bv;
        sr0.x = fmaf(kv.x, d0, sr0.x); sr0.y = fmaf(kv.y, d0, sr0.y); sr0.z = fmaf(kv.z, d0, sr0.z); sr0.w = fmaf(kv.w, d0, sr0.w);
        sr1.x = fmaf(kv.x, d1, sr1.x); sr1.y = fmaf(kv.y, d1, sr1.y); sr1.z = fmaf(kv.z, d1, sr1.z); sr1.w = fmaf(kv.w, d1, sr1.w);
        sr2.x = fmaf(kv.x, d2, sr2.x); sr2.y = fmaf(kv.y, d2, sr2.y); sr2.z = fmaf(kv.z, d2, sr2.z); sr2.w = fmaf(kv.w, d2, sr2.w);
        sr3.x = fmaf(kv.x, d3, sr3.x); sr3.y = fmaf(kv.y, d3, sr3.y); sr3.z = fmaf(kv.z, d3, sr3.z); sr3.w = fmaf(kv.w, d3, sr3.w);
        float y0 = ubt_warp_sum(sr0.x * qv.x + sr0.y * qv.y + sr0.z * qv.z + sr0.w * qv.w);
        float y1 = ubt_warp_sum(sr1.x * qv.x + sr1.y * qv.y + sr1.z * qv.z + sr1.w * qv.w);
        float y2 = ubt_warp_sum(sr2.x * qv.x + sr2.y * qv.y + sr2.z * qv.z + sr2.w * qv.w);
        float y3 = ubt_warp_sum(sr3.x * qv.x + sr3.y * qv.y + sr3.z * qv.z + sr3.w * qv.w);
        if (lane == 0) {
            size_t ob = ((size_t)t * n_v_heads + hv) * head_dim + row0;
            if (row0 + 3 < head_dim) {
                *reinterpret_cast<float4*>(out + ob) = make_float4(y0, y1, y2, y3);
            } else {
                out[ob] = y0;
                if (row0 + 1 < head_dim) out[ob + 1] = y1;
                if (row0 + 2 < head_dim) out[ob + 2] = y2;
            }
        }
        if (((need_store >> (uint32_t)t) & 1ULL) != 0ULL) {
            float* dst = tree_ssm + (size_t)t * layer_elems;
            reinterpret_cast<float4*>(dst + o0)[lane] = sr0;
            if (row0 + 1 < head_dim) reinterpret_cast<float4*>(dst + o1)[lane] = sr1;
            if (row0 + 2 < head_dim) reinterpret_cast<float4*>(dst + o2)[lane] = sr2;
            if (row0 + 3 < head_dim) reinterpret_cast<float4*>(dst + o3)[lane] = sr3;
        }
        last_t = t;
    }
}

extern "C" __global__ void rad_llm_gdn_norm_gate_tree_k(
    float* __restrict__ out, const float* __restrict__ z, const float* __restrict__ ssm_norm,
    int n_v_heads, int head_dim, int b_cnt, float eps
) {
    int hv = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (hv >= n_v_heads || t >= b_cnt) return;
    size_t base = ((size_t)t * n_v_heads + hv) * head_dim;
    float4* o4 = reinterpret_cast<float4*>(out + base);
    const float4* z4 = reinterpret_cast<const float4*>(z + base);
    const float4* w4 = reinterpret_cast<const float4*>(ssm_norm);
    float4 yv = o4[lane];
    float ss = ubt_warp_sum(yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w);
    int use_sig = (eps < 0.0f) ? 1 : 0;
    float inv = rsqrtf(ss / (float)head_dim + fabsf(eps));
    float4 zv = z4[lane];
    float4 wv = w4[lane];
    float gx = use_sig ? (1.0f / (1.0f + expf(-zv.x))) : (zv.x / (1.0f + expf(-zv.x)));
    float gy = use_sig ? (1.0f / (1.0f + expf(-zv.y))) : (zv.y / (1.0f + expf(-zv.y)));
    float gz = use_sig ? (1.0f / (1.0f + expf(-zv.z))) : (zv.z / (1.0f + expf(-zv.z)));
    float gw = use_sig ? (1.0f / (1.0f + expf(-zv.w))) : (zv.w / (1.0f + expf(-zv.w)));
    o4[lane] = make_float4(
        yv.x * inv * wv.x * gx,
        yv.y * inv * wv.y * gy,
        yv.z * inv * wv.z * gz,
        yv.w * inv * wv.w * gw);
}

extern "C" __global__ void rad_llm_gdn_commit_conv_k(
    const float* __restrict__ qkv_raw,
    const int* __restrict__ d_path,
    float* __restrict__ conv_state,
    int conv_dim, int d_conv, int n_acc
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    int hist = d_conv - 1;
    float tmp[8];
    for (int tap = 0; tap < hist; ++tap) {
        int idx = n_acc - hist + tap;
        if (idx < 0) {
            tmp[tap] = conv_state[(size_t)(idx + hist) * conv_dim + c];
        } else {
            int nid = d_path[idx];
            tmp[tap] = qkv_raw[(size_t)nid * conv_dim + c];
        }
    }
    for (int tap = 0; tap < hist; ++tap) {
        conv_state[(size_t)tap * conv_dim + c] = tmp[tap];
    }
}

extern "C" __global__ void rad_llm_gdn_commit_ssm_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const int* __restrict__ d_path,
    float* __restrict__ ssm_state,
    int n_k_heads, int n_v_heads, int head_dim, int n_acc, float eps
) {
    int sg = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int hv = blockIdx.y;
    int row0 = (blockIdx.x * 4 + sg) * 4;
    if (hv >= n_v_heads || row0 >= head_dim) return;
    int r1 = min(row0 + 1, head_dim - 1);
    int r2 = min(row0 + 2, head_dim - 1);
    int r3 = min(row0 + 3, head_dim - 1);
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * head_dim;
    int v_dim = n_v_heads * head_dim;
    int conv_dim = q_dim * 2 + v_dim;
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    size_t h_off = (size_t)hv * head_dim * head_dim;
    float4* sp0 = reinterpret_cast<float4*>(ssm_state + h_off + (size_t)row0 * head_dim);
    float4* sp1 = reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r1 * head_dim);
    float4* sp2 = reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r2 * head_dim);
    float4* sp3 = reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r3 * head_dim);
    float4 sr0 = sp0[lane], sr1 = sp1[lane], sr2 = sp2[lane], sr3 = sp3[lane];
    for (int k = 0; k < n_acc; ++k) {
        int t = d_path[k];
        const float* qt = qkv_conv + (size_t)t * conv_dim;
        const float4* kh4 = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * head_dim);
        const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * head_dim;
        float4 kv = kh4[lane];
        float kk = ubt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        float inv_k = rsqrtf(kk + fabsf(eps));
        kv.x *= inv_k; kv.y *= inv_k; kv.z *= inv_k; kv.w *= inv_k;
        float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
        float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
        float decay = expf(sa * sp);
        float bv = 1.0f / (1.0f + expf(-beta[(size_t)t * n_v_heads + hv]));
        sr0.x *= decay; sr0.y *= decay; sr0.z *= decay; sr0.w *= decay;
        sr1.x *= decay; sr1.y *= decay; sr1.z *= decay; sr1.w *= decay;
        sr2.x *= decay; sr2.y *= decay; sr2.z *= decay; sr2.w *= decay;
        sr3.x *= decay; sr3.y *= decay; sr3.z *= decay; sr3.w *= decay;
        float km0 = ubt_warp_sum(sr0.x * kv.x + sr0.y * kv.y + sr0.z * kv.z + sr0.w * kv.w);
        float km1 = ubt_warp_sum(sr1.x * kv.x + sr1.y * kv.y + sr1.z * kv.z + sr1.w * kv.w);
        float km2 = ubt_warp_sum(sr2.x * kv.x + sr2.y * kv.y + sr2.z * kv.z + sr2.w * kv.w);
        float km3 = ubt_warp_sum(sr3.x * kv.x + sr3.y * kv.y + sr3.z * kv.z + sr3.w * kv.w);
        float4 v4 = (row0 + 3 < head_dim)
            ? *reinterpret_cast<const float4*>(vh + row0)
            : make_float4(vh[row0], vh[r1], vh[r2], vh[r3]);
        float d0 = (v4.x - km0) * bv, d1 = (v4.y - km1) * bv;
        float d2 = (v4.z - km2) * bv, d3 = (v4.w - km3) * bv;
        sr0.x = fmaf(kv.x, d0, sr0.x); sr0.y = fmaf(kv.y, d0, sr0.y); sr0.z = fmaf(kv.z, d0, sr0.z); sr0.w = fmaf(kv.w, d0, sr0.w);
        sr1.x = fmaf(kv.x, d1, sr1.x); sr1.y = fmaf(kv.y, d1, sr1.y); sr1.z = fmaf(kv.z, d1, sr1.z); sr1.w = fmaf(kv.w, d1, sr1.w);
        sr2.x = fmaf(kv.x, d2, sr2.x); sr2.y = fmaf(kv.y, d2, sr2.y); sr2.z = fmaf(kv.z, d2, sr2.z); sr2.w = fmaf(kv.w, d2, sr2.w);
        sr3.x = fmaf(kv.x, d3, sr3.x); sr3.y = fmaf(kv.y, d3, sr3.y); sr3.z = fmaf(kv.z, d3, sr3.z); sr3.w = fmaf(kv.w, d3, sr3.w);
    }
    sp0[lane] = sr0;
    if (row0 + 1 < head_dim) sp1[lane] = sr1;
    if (row0 + 2 < head_dim) sp2[lane] = sr2;
    if (row0 + 3 < head_dim) sp3[lane] = sr3;
}

extern "C" __global__ void rad_llm_topk64_rows_k(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    int* __restrict__ out_ids,
    int vocab_size
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* rp = logits + (size_t)row * vocab_size;
    __shared__ float sm_v[256];
    __shared__ int sm_i[256];
    __shared__ int sm_t[256];
    __shared__ float picked_v[64];
    __shared__ int picked_i[64];
    __shared__ float sm_ovf;

    float lv[8];
    int li[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        lv[j] = -1e30f;
        li[j] = -1;
    }
    float ninth = -1e30f;
    for (int i = tid; i < vocab_size; i += 256) {
        float v = rp[i];
        if (v > lv[7]) {
            if (lv[7] > ninth) ninth = lv[7];
            int p = 7;
            while (p > 0 && (v > lv[p - 1] || (v == lv[p - 1] && i < li[p - 1]))) {
                lv[p] = lv[p - 1];
                li[p] = li[p - 1];
                --p;
            }
            lv[p] = v;
            li[p] = i;
        } else if (v > ninth) {
            ninth = v;
        }
    }
    sm_v[tid] = ninth;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st && sm_v[tid + st] > sm_v[tid]) sm_v[tid] = sm_v[tid + st];
        __syncthreads();
    }
    if (tid == 0) sm_ovf = sm_v[0];
    __syncthreads();

    int cur = 0;
    for (int k = 0; k < 64; ++k) {
        sm_v[tid] = (cur < 8) ? lv[cur] : -1e30f;
        sm_i[tid] = (cur < 8) ? li[cur] : -1;
        sm_t[tid] = tid;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                float vb = sm_v[tid + st];
                int ib = sm_i[tid + st];
                if (vb > sm_v[tid] || (vb == sm_v[tid] && ib >= 0 && (sm_i[tid] < 0 || ib < sm_i[tid]))) {
                    sm_v[tid] = vb;
                    sm_i[tid] = ib;
                    sm_t[tid] = sm_t[tid + st];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            picked_v[k] = sm_v[0];
            picked_i[k] = sm_i[0];
        }
        if (tid == sm_t[0] && cur < 8) cur += 1;
        __syncthreads();
    }

    if (sm_ovf >= picked_v[63]) {
        for (int k = 0; k < 64; ++k) {
            float bv = -1e30f;
            int bi = -1;
            for (int i = tid; i < vocab_size; i += 256) {
                float v = rp[i];
                if (v > bv) {
                    bool dup = false;
                    for (int p = 0; p < k; ++p) {
                        if (picked_i[p] == i) { dup = true; break; }
                    }
                    if (!dup) { bv = v; bi = i; }
                }
            }
            sm_v[tid] = bv;
            sm_i[tid] = bi;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) {
                    if (sm_v[tid + st] > sm_v[tid] || (sm_v[tid + st] == sm_v[tid] && sm_i[tid + st] < sm_i[tid])) {
                        sm_v[tid] = sm_v[tid + st];
                        sm_i[tid] = sm_i[tid + st];
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                picked_v[k] = sm_v[0];
                picked_i[k] = sm_i[0];
            }
            __syncthreads();
        }
    }

    if (tid < 64) {
        out_vals[(size_t)row * 64 + tid] = picked_v[tid];
        out_ids[(size_t)row * 64 + tid] = picked_i[tid];
    }
}

extern "C" __global__ void rad_llm_silu_k(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

extern "C" __global__ void rad_llm_gqa_prefill_dh256_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const int* __restrict__ d_mask,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int swa_window, float softcap, int use_mask
) {
    int kh = blockIdx.x;
    int gqa = n_head / n_head_kv;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int t_blk = blockIdx.y * 8;
    int t = t_blk + wid;
    int h = kh * gqa + blockIdx.z;
    if (kh >= n_head_kv || h >= n_head || t_blk >= b_cnt) return;
    bool active = (t < b_cnt);
    int q_pos = pos0 + t;
    int win_lo = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;
    int min_q_pos = pos0 + t_blk;
    int max_q_pos = pos0 + min(t_blk + 7, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window) ? (min_q_pos + 1 - swa_window) : 0;
    int k_end = max_q_pos + 1;

    const float LOG2E = 1.4426950408889634f;
    float scale = rsqrtf(256.0f) * (softcap > 0.0f ? 1.0f : LOG2E);
    float q_reg[8];
    float o_reg[8];
    if (active) {
        const float* qp = q + ((size_t)t * n_head + h) * 256u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_reg[i] = qp[lane + i * 32] * scale;
            o_reg[i] = 0.0f;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) { q_reg[i] = 0.0f; o_reg[i] = 0.0f; }
    }

    __shared__ __half sm_k[8][256];
    __shared__ __half sm_v[8][256];

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s0 = k_start; s0 < k_end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < k_end) {
            size_t off = ((size_t)s_load * n_head_kv + kh) * 256u;
            reinterpret_cast<uint4*>(sm_k[wid])[lane] = reinterpret_cast<const uint4*>(kc + off)[lane];
            reinterpret_cast<uint4*>(sm_v[wid])[lane] = reinterpret_cast<const uint4*>(vc + off)[lane];
        }
        __syncthreads();
        if (active) {
            int tile_n = min(8, k_end - s0);
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s > q_pos || s < win_lo) continue;
                if (use_mask && s >= pos0 && s < pos0 + b_cnt && d_mask[s - pos0] == 0) continue;
                const __half* kp = sm_k[k];
                const __half* vp = sm_v[k];
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot = fmaf(q_reg[i], __half2float(kp[lane + i * 32]), dot);
                }
                dot = ubt_warp_sum(dot);
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                if (dot > m_loc) {
                    float eo = exp2f(m_loc - dot);
                    l_loc = fmaf(l_loc, eo, 1.0f);
                    m_loc = dot;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o_reg[i] = fmaf(o_reg[i], eo, __half2float(vp[lane + i * 32]));
                    }
                } else {
                    float ec = exp2f(dot - m_loc);
                    l_loc += ec;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o_reg[i] = fmaf(ec, __half2float(vp[lane + i * 32]), o_reg[i]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        float inv_l = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
        float* oh = out + ((size_t)t * n_head + h) * 256u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            oh[lane + i * 32] = o_reg[i] * inv_l;
        }
    }
}

extern "C" __global__ void rad_llm_gqa_prefill_dh256_wmma_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const int* __restrict__ d_mask,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int swa_window, float softcap, int use_mask
) {
    int h = blockIdx.x;
    int q_blk = blockIdx.y * 64;
    if (h >= n_head || q_blk >= b_cnt) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int kh = h * n_head_kv / n_head;
    int stride_q = n_head * 256;
    int stride_kv = n_head_kv * 256;
    int q_idx = q_blk + wid * 16 + col;
    bool vq = (q_idx < b_cnt);
    int q_pos = pos0 + q_idx;
    int win_lo_q = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;

    int min_q_pos = pos0 + q_blk;
    int max_q_pos = pos0 + min(q_blk + 63, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window) ? ((min_q_pos + 1 - swa_window) & ~15) : 0;
    int k_end = max_q_pos + 1;

    float q_scale = rsqrtf(256.0f) * (softcap > 0.0f ? 1.0f : LOG2E);
    wmma_h8_v q_reg[16];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 16; ++db) {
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
        for (int db = 0; db < 16; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[16];
#pragma unroll
    for (int db = 0; db < 16; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ _Float16 sm_k[16][264];
    __shared__ _Float16 sm_vt[256][24];
    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);

    for (int k_base = k_start; k_base < k_end; k_base += 16) {
        int n_kv = min(16, k_end - k_base);
        for (int idx = tid; idx < 16 * 64; idx += 128) {
            int tk = idx >> 6;
            int d4 = (idx & 63) * 4;
            if (tk < n_kv) {
                size_t off = (size_t)(k_base + tk) * stride_kv + (size_t)kh * 256u + d4;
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

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int db = 0; db < 16; ++db) {
            wmma_h8_v kv_v;
            int dbase = db * 16 + half * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) kv_v[j] = sm_k[col][dbase + j];
            s_v = rad_wmma_f32_16x16x16_f16(kv_v, q_reg[db], s_v);
        }

        float local_max = -1e30f;
        float sc_arr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            int ks = k_base + tk;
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
            for (int db = 0; db < 16; ++db) o_acc[db] *= alpha;
        }
#pragma unroll
        for (int db = 0; db < 16; ++db) {
            wmma_h8_v vt_v;
            int d_row = db * 16 + col;
#pragma unroll
            for (int j = 0; j < 8; ++j) vt_v[j] = sm_vt[d_row][half * 8 + j];
            o_acc[db] = rad_wmma_f32_16x16x16_f16(vt_v, p_reg, o_acc[db]);
        }
        __syncthreads();
    }

    if (vq) {
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
        float* oh = out + (size_t)q_idx * stride_q + (size_t)h * 256u;
#pragma unroll
        for (int db = 0; db < 16; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                oh[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
            }
        }
    }
}

extern "C" int rad_llm_gqa_prefill_dh256(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const int* d_attn_mask, float* out, int pos0, int b, int n_head, int n_head_kv,
    int swa_window, float softcap, int use_mask
) {
    if (b >= 16) {
        rad_llm_gqa_prefill_dh256_wmma_k<<<dim3(n_head, (b + 63) / 64), dim3(128), 0, s>>>(
            q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
            d_attn_mask, out, pos0, b, n_head, n_head_kv, swa_window, softcap, use_mask
        );
        return 0;
    }
    int gqa = n_head / n_head_kv;
    rad_llm_gqa_prefill_dh256_k<<<dim3(n_head_kv, (b + 7) / 8, gqa), dim3(256), 0, s>>>(
        q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
        d_attn_mask, out, pos0, b, n_head, n_head_kv, swa_window, softcap, use_mask
    );
    return 0;
}

extern "C" {

int rad_llm_gqa_tree(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, float* out, int pos0, int b,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap
) {
    (void)max_ctx;
    int gqa = n_head / n_head_kv;
    int ny = (gqa * b + 7) / 8;
    int span = pos0 + b;
    if (swa_window > 0 && span > swa_window) span = swa_window;
    if (span >= 256 && n_head_kv * ny < 96 && dh <= 256) {
        int n_splits = (span >= 1024 && n_head_kv * ny <= 32) ? 16 : 8;
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        ensure_ubt_splitk(need_ml, need_ml * (size_t)dh);
        if (dh <= 64) {
            rad_llm_gqa_tree_splitk_k<2><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_ubt_sk_m, g_ubt_sk_l, g_ubt_sk_o,
                nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits
            );
        } else if (dh <= 128) {
            rad_llm_gqa_tree_splitk_k<4><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_ubt_sk_m, g_ubt_sk_l, g_ubt_sk_o,
                nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits
            );
        } else {
            rad_llm_gqa_tree_splitk_k<8><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_ubt_sk_m, g_ubt_sk_l, g_ubt_sk_o,
                nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits
            );
        }
        int rtpb = dh <= 64 ? 64 : (dh <= 128 ? 128 : 256);
        rad_llm_gqa_tree_splitk_reduce_k<<<dim3(n_head, b), dim3(rtpb), 0, s>>>(
            g_ubt_sk_m, g_ubt_sk_l, g_ubt_sk_o, out, n_head, dh, n_splits
        );
        return 0;
    }
    if (dh <= 64) {
        rad_llm_gqa_tree_k<2><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap
        );
    } else if (dh <= 128) {
        rad_llm_gqa_tree_k<4><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap
        );
    } else {
        rad_llm_gqa_tree_k<8><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap
        );
    }
    return 0;
}

int rad_llm_gqa_tree_dpos(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, float* out, const int* d_pos0, int b,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap
) {
    int gqa = n_head / n_head_kv;
    int ny = (gqa * b + 7) / 8;
    int max_span = (swa_window > 0 && max_ctx > swa_window) ? swa_window : max_ctx;
    if (max_span >= 256 && n_head_kv * ny < 96 && dh <= 256) {
        int n_splits = (n_head_kv * ny <= 32) ? 16 : 8;
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        size_t need_o = need_ml * (size_t)dh;
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        bool capturing = (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone);
        if (!capturing) {
            ensure_ubt_splitk(need_ml, need_o);
        }
        if (g_ubt_sk_cap_ml >= need_ml && g_ubt_sk_cap_o >= need_o && g_ubt_sk_m && g_ubt_sk_l && g_ubt_sk_o) {
            if (dh <= 64) {
                rad_llm_gqa_tree_splitk_k<2><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                    q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_ubt_sk_m, g_ubt_sk_l, g_ubt_sk_o,
                    d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits
                );
            } else if (dh <= 128) {
                rad_llm_gqa_tree_splitk_k<4><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                    q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_ubt_sk_m, g_ubt_sk_l, g_ubt_sk_o,
                    d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits
                );
            } else {
                rad_llm_gqa_tree_splitk_k<8><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                    q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_ubt_sk_m, g_ubt_sk_l, g_ubt_sk_o,
                    d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits
                );
            }
            int rtpb = dh <= 64 ? 64 : (dh <= 128 ? 128 : 256);
            rad_llm_gqa_tree_splitk_reduce_k<<<dim3(n_head, b), dim3(rtpb), 0, s>>>(
                g_ubt_sk_m, g_ubt_sk_l, g_ubt_sk_o, out, n_head, dh, n_splits
            );
            return 0;
        }
    }
    if (dh <= 64) {
        rad_llm_gqa_tree_k<2><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap
        );
    } else if (dh <= 128) {
        rad_llm_gqa_tree_k<4><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap
        );
    } else {
        rad_llm_gqa_tree_k<8><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap
        );
    }
    return 0;
}

int rad_llm_kv_compact_tree(
    hipStream_t s, uint16_t* kc, uint16_t* vc, const int* d_path,
    int pos0, int max_ctx, int n_head_kv, int dh, int n_acc
) {
    (void)max_ctx;
    int tpb = dh < 256 ? dh : 256;
    rad_llm_kv_compact_tree_k<<<dim3(n_head_kv), dim3(tpb), 0, s>>>(
        (__half*)kc, (__half*)vc, d_path, pos0, n_head_kv, dh, n_acc
    );
    return 0;
}

int rad_llm_gdn_conv_silu_tree(
    hipStream_t s, const float* qkv, const float* conv_w, const float* conv_state,
    const int* d_tree_parent, float* qkv_out, int conv_dim, int d_conv, int b
) {
    rad_llm_gdn_conv_silu_tree_k<<<dim3((conv_dim + 255) / 256, b), dim3(256), 0, s>>>(
        qkv, conv_w, conv_state, d_tree_parent, qkv_out, conv_dim, d_conv, b
    );
    return 0;
}

int rad_llm_gdn_recur_tree(
    hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* ssm_state, float* tree_ssm, const int* d_tree_parent,
    float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps
) {
    rad_llm_gdn_recur_tree_k<<<dim3((head_dim + 15) / 16, n_v_heads), dim3(128), 0, s>>>(
        qkv_conv, alpha, beta, ssm_a, ssm_dt, ssm_state, tree_ssm, d_tree_parent,
        out, n_k_heads, n_v_heads, head_dim, b, eps
    );
    rad_llm_gdn_norm_gate_tree_k<<<dim3(n_v_heads, b), dim3(32), 0, s>>>(
        out, z, ssm_norm, n_v_heads, head_dim, b, eps
    );
    return 0;
}

int rad_llm_gdn_commit_path(
    hipStream_t s, const float* qkv_raw, const float* qkv_conv, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const int* d_path,
    float* conv_state, float* ssm_state,
    int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_acc, float eps
) {
    rad_llm_gdn_commit_conv_k<<<dim3((conv_dim + 255) / 256), dim3(256), 0, s>>>(
        qkv_raw, d_path, conv_state, conv_dim, d_conv, n_acc
    );
    rad_llm_gdn_commit_ssm_k<<<dim3((head_dim + 15) / 16, n_v_heads), dim3(128), 0, s>>>(
        qkv_conv, alpha, beta, ssm_a, ssm_dt, d_path, ssm_state,
        n_k_heads, n_v_heads, head_dim, n_acc, eps
    );
    return 0;
}

int rad_llm_topk64_rows(
    hipStream_t s, const float* logits, float* out_vals, int* out_ids, int vocab_size, int n_rows
) {
    rad_llm_topk64_rows_k<<<dim3(n_rows), dim3(256), 0, s>>>(
        logits, out_vals, out_ids, vocab_size
    );
    return 0;
}

int rad_llm_silu(hipStream_t s, float* x, int n) {
    rad_llm_silu_k<<<dim3((n + 255) / 256), dim3(256), 0, s>>>(x, n);
    return 0;
}

}
