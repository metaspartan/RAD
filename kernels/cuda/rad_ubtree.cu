#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static __device__ __forceinline__ float ubt_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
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

    __shared__ __half sm_k[8 * (D_LANES * 32)];
    __shared__ __half sm_v[8 * (D_LANES * 32)];
    constexpr int STRIDE = D_LANES * 32;

    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s0 = start; s0 < end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < end) {
            size_t off = ((size_t)s_load * n_head_kv + kh) * dh;
            if constexpr (D_LANES == 8) {
                if (dh == 256) {
                    reinterpret_cast<uint4*>(sm_k + wid * STRIDE)[lane] = reinterpret_cast<const uint4*>(kc + off)[lane];
                    reinterpret_cast<uint4*>(sm_v + wid * STRIDE)[lane] = reinterpret_cast<const uint4*>(vc + off)[lane];
                } else {
                    for (int d = lane; d < dh; d += 32) {
                        sm_k[wid * STRIDE + d] = kc[off + d];
                        sm_v[wid * STRIDE + d] = vc[off + d];
                    }
                }
            } else if constexpr (D_LANES == 4) {
                if (dh == 128) {
                    reinterpret_cast<uint2*>(sm_k + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(kc + off)[lane];
                    reinterpret_cast<uint2*>(sm_v + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(vc + off)[lane];
                } else {
                    for (int d = lane; d < dh; d += 32) {
                        sm_k[wid * STRIDE + d] = kc[off + d];
                        sm_v[wid * STRIDE + d] = vc[off + d];
                    }
                }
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
            if constexpr (D_LANES == 8) {
                if (dh == 256) {
                    reinterpret_cast<uint4*>(sm_k + wid * STRIDE)[lane] = reinterpret_cast<const uint4*>(kc + off)[lane];
                    reinterpret_cast<uint4*>(sm_v + wid * STRIDE)[lane] = reinterpret_cast<const uint4*>(vc + off)[lane];
                } else {
                    for (int d = lane; d < dh; d += 32) {
                        sm_k[wid * STRIDE + d] = kc[off + d];
                        sm_v[wid * STRIDE + d] = vc[off + d];
                    }
                }
            } else if constexpr (D_LANES == 4) {
                if (dh == 128) {
                    reinterpret_cast<uint2*>(sm_k + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(kc + off)[lane];
                    reinterpret_cast<uint2*>(sm_v + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(vc + off)[lane];
                } else {
                    for (int d = lane; d < dh; d += 32) {
                        sm_k[wid * STRIDE + d] = kc[off + d];
                        sm_v[wid * STRIDE + d] = vc[off + d];
                    }
                }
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

static float* g_cu_ubt_sk_m = nullptr;
static float* g_cu_ubt_sk_l = nullptr;
static float* g_cu_ubt_sk_o = nullptr;
static size_t g_cu_ubt_sk_cap_ml = 0;
static size_t g_cu_ubt_sk_cap_o = 0;

static void ensure_cu_ubt_splitk(size_t need_ml, size_t need_o) {
    if (need_ml > g_cu_ubt_sk_cap_ml) {
        if (g_cu_ubt_sk_m) (void)cudaFree(g_cu_ubt_sk_m);
        if (g_cu_ubt_sk_l) (void)cudaFree(g_cu_ubt_sk_l);
        size_t alloc_ml = need_ml < (32ULL * 32ULL * 16ULL) ? (32ULL * 32ULL * 16ULL) : need_ml;
        (void)cudaMalloc(&g_cu_ubt_sk_m, alloc_ml * sizeof(float));
        (void)cudaMalloc(&g_cu_ubt_sk_l, alloc_ml * sizeof(float));
        g_cu_ubt_sk_cap_ml = alloc_ml;
    }
    if (need_o > g_cu_ubt_sk_cap_o) {
        if (g_cu_ubt_sk_o) (void)cudaFree(g_cu_ubt_sk_o);
        size_t alloc_o = need_o < (32ULL * 32ULL * 16ULL * 256ULL) ? (32ULL * 32ULL * 16ULL * 256ULL) : need_o;
        (void)cudaMalloc(&g_cu_ubt_sk_o, alloc_o * sizeof(float));
        g_cu_ubt_sk_cap_o = alloc_o;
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
    int n_k_heads, int n_v_heads, int head_dim_arg, int n_acc, float eps
) {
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
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * head_dim;
    int v_dim = n_v_heads * head_dim;
    int conv_dim = q_dim * 2 + v_dim;
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    size_t h_off = (size_t)hv * head_dim * head_dim;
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
    float4 sr0 = ld4(h_off + (size_t)row0 * head_dim);
    float4 sr1 = ld4(h_off + (size_t)r1 * head_dim);
    float4 sr2 = ld4(h_off + (size_t)r2 * head_dim);
    float4 sr3 = ld4(h_off + (size_t)r3 * head_dim);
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
    st4(h_off + (size_t)row0 * head_dim, sr0);
    if (row0 + 1 < head_dim) st4(h_off + (size_t)r1 * head_dim, sr1);
    if (row0 + 2 < head_dim) st4(h_off + (size_t)r2 * head_dim, sr2);
    if (row0 + 3 < head_dim) st4(h_off + (size_t)r3 * head_dim, sr3);
}

extern "C" __global__ void rad_llm_gdn_commit_ssm_128_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const int* __restrict__ d_path,
    float* __restrict__ ssm_state,
    int n_k_heads, int n_v_heads, int n_acc, float eps, int state_f16
) {
    int hv = blockIdx.x;
    if (hv >= n_v_heads) return;
    int tid = threadIdx.x;
    int sg = tid >> 5;
    int lane = tid & 31;
    int row0 = sg * 8;
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * 128;
    int v_dim = n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float aeps = fabsf(eps);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    size_t h_off = (size_t)hv * 16384u;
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
    __shared__ float4 sm_k[32];
    __shared__ float sm_sc[2];
    float4 sr[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) sr[i] = ld4(h_off + (size_t)(row0 + i) * 128u);
    for (int k = 0; k < n_acc; ++k) {
        int t = d_path[k];
        const float* qt = qkv_conv + (size_t)t * conv_dim;
        if (sg == 0) {
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float kk = ubt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float inv_k = rsqrtf(kk + aeps);
            sm_k[lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
            if (lane == 0) {
                float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
                sm_sc[0] = expf(sa * sp);
                sm_sc[1] = 1.0f / (1.0f + expf(-beta[(size_t)t * n_v_heads + hv]));
            }
        }
        __syncthreads();
        float4 kv = sm_k[lane];
        float decay = sm_sc[0];
        float bv = sm_sc[1];
        const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0;
        float4 vh0 = reinterpret_cast<const float4*>(vh)[0];
        float4 vh1 = reinterpret_cast<const float4*>(vh)[1];
        float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sr[i].x *= decay; sr[i].y *= decay; sr[i].z *= decay; sr[i].w *= decay;
            float km = ubt_warp_sum(sr[i].x * kv.x + sr[i].y * kv.y + sr[i].z * kv.z + sr[i].w * kv.w);
            float di = (v_arr[i] - km) * bv;
            sr[i].x = fmaf(kv.x, di, sr[i].x);
            sr[i].y = fmaf(kv.y, di, sr[i].y);
            sr[i].z = fmaf(kv.z, di, sr[i].z);
            sr[i].w = fmaf(kv.w, di, sr[i].w);
        }
        if (k + 1 < n_acc) __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) st4(h_off + (size_t)(row0 + i) * 128u, sr[i]);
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

extern "C" __global__ void rad_cu_softcap_argmax_batch_k(
    float* __restrict__ logits, float cap, int vocab_padded, int n_unpadded, int* __restrict__ out_toks
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float* rp = logits + (size_t)row * vocab_padded;
    float bv = -1e30f;
    int bi = 0;
    for (int i = tid; i < n_unpadded; i += 256) {
        float v = rp[i];
        if (cap > 0.0f) {
            v = cap * tanhf(v / cap);
            rp[i] = v;
        }
        if (v > bv) { bv = v; bi = i; }
    }
    __shared__ float sm_v[256];
    __shared__ int sm_i[256];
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
    if (tid == 0) out_toks[row] = sm_i[0];
}

extern "C" {

void rad_cuda_prewarm_ubt_splitk(void* s_v) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    bool capturing = (cudaStreamIsCapturing((cudaStream_t)s_v, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
    if (!capturing) {
        ensure_cu_ubt_splitk(32ULL * 32ULL * 16ULL, 32ULL * 32ULL * 16ULL * 256ULL);
    }
}

int rad_llm_gqa_tree(
    void* s_v, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, float* out, int pos0, int b,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap
) {
    (void)max_ctx;
    cudaStream_t s = (cudaStream_t)s_v;
    int gqa = n_head / n_head_kv;
    int ny = (gqa * b + 7) / 8;
    int span = pos0 + b;
    if (swa_window > 0 && span > swa_window) span = swa_window;
    if (span >= 192 && n_head_kv * ny < 48 && dh <= 256) {
        int n_splits = (span >= 768 && n_head_kv * ny <= 24) ? 16 : 8;
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        size_t need_o = need_ml * (size_t)dh;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        bool capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
        if (!capturing) ensure_cu_ubt_splitk(need_ml, need_o);
        if (g_cu_ubt_sk_cap_ml >= need_ml && g_cu_ubt_sk_cap_o >= need_o && g_cu_ubt_sk_m && g_cu_ubt_sk_l && g_cu_ubt_sk_o) {
            if (dh <= 64) {
                rad_llm_gqa_tree_splitk_k<2><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                    q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_cu_ubt_sk_m, g_cu_ubt_sk_l, g_cu_ubt_sk_o,
                    nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits);
            } else if (dh <= 128) {
                rad_llm_gqa_tree_splitk_k<4><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                    q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_cu_ubt_sk_m, g_cu_ubt_sk_l, g_cu_ubt_sk_o,
                    nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits);
            } else {
                rad_llm_gqa_tree_splitk_k<8><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                    q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_cu_ubt_sk_m, g_cu_ubt_sk_l, g_cu_ubt_sk_o,
                    nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits);
            }
            int rtpb = dh <= 64 ? 64 : (dh <= 128 ? 128 : 256);
            rad_llm_gqa_tree_splitk_reduce_k<<<dim3(n_head, b), dim3(rtpb), 0, s>>>(
                g_cu_ubt_sk_m, g_cu_ubt_sk_l, g_cu_ubt_sk_o, out, n_head, dh, n_splits);
            return 0;
        }
    }
    if (dh <= 64) {
        rad_llm_gqa_tree_k<2><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap);
    } else if (dh <= 128) {
        rad_llm_gqa_tree_k<4><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap);
    } else {
        rad_llm_gqa_tree_k<8><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            nullptr, pos0, b, n_head, n_head_kv, dh, swa_window, softcap);
    }
    return 0;
}

extern "C" int rad_cuda_gqa8_tree_dpos_dh256(
    void* s_v, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, float* out, const int* d_pos0, int b,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap);

int rad_llm_gqa_tree_dpos(
    void* s_v, const float* q, const uint16_t* kc, const uint16_t* vc,
    const uint64_t* d_tree_anc, float* out, const int* d_pos0, int b,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap
) {
    if (rad_cuda_gqa8_tree_dpos_dh256(s_v, q, kc, vc, d_tree_anc, out, d_pos0, b, n_head, n_head_kv, dh, max_ctx, swa_window, softcap) == 0) {
        return 0;
    }
    cudaStream_t s = (cudaStream_t)s_v;
    int gqa = n_head / n_head_kv;
    int ny = (gqa * b + 7) / 8;
    int max_span = (swa_window > 0 && max_ctx > swa_window) ? swa_window : max_ctx;
    if (max_span >= 192 && n_head_kv * ny < 48 && dh <= 256) {
        int n_splits = (n_head_kv * ny <= 24) ? 16 : 8;
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        size_t need_o = need_ml * (size_t)dh;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        bool capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
        if (!capturing) ensure_cu_ubt_splitk(need_ml, need_o);
        if (g_cu_ubt_sk_cap_ml >= need_ml && g_cu_ubt_sk_cap_o >= need_o && g_cu_ubt_sk_m && g_cu_ubt_sk_l && g_cu_ubt_sk_o) {
            if (dh <= 64) {
                rad_llm_gqa_tree_splitk_k<2><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                    q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_cu_ubt_sk_m, g_cu_ubt_sk_l, g_cu_ubt_sk_o,
                    d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits);
            } else if (dh <= 128) {
                rad_llm_gqa_tree_splitk_k<4><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                    q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_cu_ubt_sk_m, g_cu_ubt_sk_l, g_cu_ubt_sk_o,
                    d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits);
            } else {
                rad_llm_gqa_tree_splitk_k<8><<<dim3(n_head_kv, ny, n_splits), dim3(256), 0, s>>>(
                    q, (const __half*)kc, (const __half*)vc, d_tree_anc, g_cu_ubt_sk_m, g_cu_ubt_sk_l, g_cu_ubt_sk_o,
                    d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap, n_splits);
            }
            int rtpb = dh <= 64 ? 64 : (dh <= 128 ? 128 : 256);
            rad_llm_gqa_tree_splitk_reduce_k<<<dim3(n_head, b), dim3(rtpb), 0, s>>>(
                g_cu_ubt_sk_m, g_cu_ubt_sk_l, g_cu_ubt_sk_o, out, n_head, dh, n_splits);
            return 0;
        }
    }
    if (dh <= 64) {
        rad_llm_gqa_tree_k<2><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap);
    } else if (dh <= 128) {
        rad_llm_gqa_tree_k<4><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap);
    } else {
        rad_llm_gqa_tree_k<8><<<dim3(n_head_kv, ny), dim3(256), 0, s>>>(
            q, (const __half*)kc, (const __half*)vc, d_tree_anc, out,
            d_pos0, 0, b, n_head, n_head_kv, dh, swa_window, softcap);
    }
    return 0;
}

int rad_llm_kv_compact_tree(
    void* s_v, uint16_t* kc, uint16_t* vc, const int* d_path,
    int pos0, int max_ctx, int n_head_kv, int dh, int n_acc
) {
    (void)max_ctx;
    int tpb = dh < 256 ? dh : 256;
    rad_llm_kv_compact_tree_k<<<dim3(n_head_kv), dim3(tpb), 0, (cudaStream_t)s_v>>>(
        (__half*)kc, (__half*)vc, d_path, pos0, n_head_kv, dh, n_acc
    );
    return 0;
}

int rad_llm_gdn_conv_silu_tree(
    void* s_v, const float* qkv, const float* conv_w, const float* conv_state,
    const int* d_tree_parent, float* qkv_out, int conv_dim, int d_conv, int b
) {
    rad_llm_gdn_conv_silu_tree_k<<<dim3((conv_dim + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(
        qkv, conv_w, conv_state, d_tree_parent, qkv_out, conv_dim, d_conv, b
    );
    return 0;
}

int rad_cuda_gdn_recur_norm_gate_tree_128(
    void* s_v, const float* qkv_conv, const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* ssm_state, float* tree_ssm, const int* d_tree_parent,
    float* out, int n_k_heads, int n_v_heads, int b, float eps);

int rad_llm_gdn_recur_tree(
    void* s_v, const float* qkv_conv, const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* ssm_state, float* tree_ssm, const int* d_tree_parent,
    float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps
) {
    if (head_dim < 0) return 1;
    if (head_dim == 128) {
        return rad_cuda_gdn_recur_norm_gate_tree_128(s_v, qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, tree_ssm, d_tree_parent, out, n_k_heads, n_v_heads, b, eps);
    }
    cudaStream_t st = (cudaStream_t)s_v;
    rad_llm_gdn_recur_tree_k<<<dim3((head_dim + 15) / 16, n_v_heads), dim3(128), 0, st>>>(
        qkv_conv, alpha, beta, ssm_a, ssm_dt, ssm_state, tree_ssm, d_tree_parent,
        out, n_k_heads, n_v_heads, head_dim, b, eps
    );
    rad_llm_gdn_norm_gate_tree_k<<<dim3(n_v_heads, b), dim3(32), 0, st>>>(
        out, z, ssm_norm, n_v_heads, head_dim, b, eps
    );
    return 0;
}

static __device__ __forceinline__ float4 cu_ubt_load4_f16(const float* base_f, size_t elem_off, int lane) {
    const uint2* p = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(base_f) + elem_off);
    uint2 u = p[lane];
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

static __device__ __forceinline__ void cu_ubt_store4_f16(float* base_f, size_t elem_off, int lane, float4 v) {
    uint2* p = reinterpret_cast<uint2*>(reinterpret_cast<__half*>(base_f) + elem_off);
    __half2 a = __float22half2_rn(make_float2(v.x, v.y));
    __half2 b = __float22half2_rn(make_float2(v.z, v.w));
    p[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

__global__ void cu_gdn_conv_silu_tree_roll_k(
    const float* __restrict__ prev_qkv_raw,
    const int* __restrict__ d_prev_path,
    const int* __restrict__ d_prev_nacc,
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    const int* __restrict__ d_tree_parent,
    float* __restrict__ qkv_out,
    int conv_dim, int b_cnt
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float h0 = conv_state[(size_t)0 * conv_dim + c];
    float h1 = conv_state[(size_t)1 * conv_dim + c];
    float h2 = conv_state[(size_t)2 * conv_dim + c];
    int p_acc = (prev_qkv_raw && d_prev_nacc) ? d_prev_nacc[0] : 0;
    if (p_acc > 0) {
        for (int k = 0; k < p_acc; ++k) {
            int pid = d_prev_path ? d_prev_path[k] : k;
            float x = prev_qkv_raw[(size_t)pid * conv_dim + c];
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
        conv_state[(size_t)0 * conv_dim + c] = h0;
        conv_state[(size_t)1 * conv_dim + c] = h1;
        conv_state[(size_t)2 * conv_dim + c] = h2;
    }
    const float* cw = conv_w + (size_t)c * 4u;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    for (int t = 0; t < b_cnt; ++t) {
        int p1 = d_tree_parent[t];
        int p2 = (p1 >= 0) ? d_tree_parent[p1] : (p1 - 1);
        int p3 = (p2 >= 0) ? d_tree_parent[p2] : (p2 - 1);
        float x3 = qkv[(size_t)t * conv_dim + c];
        float x2 = (p1 >= 0) ? qkv[(size_t)p1 * conv_dim + c] : h2;
        float x1 = (p2 >= 0) ? qkv[(size_t)p2 * conv_dim + c] : ((p2 == -1) ? h2 : h1);
        float x0 = (p3 >= 0) ? qkv[(size_t)p3 * conv_dim + c] : ((p3 == -1) ? h2 : ((p3 == -2) ? h1 : h0));
        float acc = fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, x3 * w3)));
        qkv_out[(size_t)t * conv_dim + c] = acc / (1.0f + __expf(-acc));
    }
}

__global__ void cu_gdn_recur_norm_gate_tree_roll_128_k(
    const float* __restrict__ prev_qkv_conv,
    const float* __restrict__ prev_alpha,
    const float* __restrict__ prev_beta,
    const int* __restrict__ d_prev_path,
    const int* __restrict__ d_prev_nacc,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    float* __restrict__ ssm_state,
    float* __restrict__ tree_ssm,
    const int* __restrict__ d_tree_parent,
    float* __restrict__ out,
    int n_k_heads, int n_v_heads, int b_cnt, float eps, int state_f16
) {
    int hv = blockIdx.x;
    if (hv >= n_v_heads) return;
    int tid = threadIdx.x;
    int sg = tid >> 5;
    int lane = tid & 31;
    int row0 = sg * 8;
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * 128;
    int v_dim = n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = 0.08838834764831845f;
    float aeps = fabsf(eps);
    int use_sig = (eps < 0.0f) ? 1 : 0;
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    size_t layer_elems = (size_t)n_v_heads * 16384u;
    size_t h_off = (size_t)hv * 16384u;

    uint64_t need_store = 0ULL;
    uint64_t has_child = 0ULL;
    for (int j = 1; j < b_cnt; ++j) {
        int p = d_tree_parent[j];
        if (p >= 0) {
            has_child |= (1ULL << (uint32_t)p);
            if (j != p + 1) need_store |= (1ULL << (uint32_t)p);
        }
    }

    __shared__ float4 sm_q[16][32];
    __shared__ float4 sm_k[16][32];
    __shared__ float sm_y[16][128];
    __shared__ float sm_sc[16][3];

    float4 wv_norm = reinterpret_cast<const float4*>(ssm_norm)[lane];
    float4 sr[8];
    if (state_f16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = cu_ubt_load4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane];
    }

    int p_acc = (prev_qkv_conv && d_prev_nacc) ? d_prev_nacc[0] : 0;
    if (p_acc > 0) {
        for (int p0 = 0; p0 < p_acc; p0 += 16) {
            int pb = min(16, p_acc - p0);
            if (sg < pb) {
                int pid = d_prev_path ? d_prev_path[p0 + sg] : (p0 + sg);
                const float* qt = prev_qkv_conv + (size_t)pid * conv_dim;
                float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
                float kk = ubt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
                float inv_k = rsqrtf(kk + aeps);
                sm_k[sg][lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
                if (lane == 0) {
                    float a_in = prev_alpha[(size_t)pid * n_v_heads + hv] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
                    sm_sc[sg][0] = __expf(sa * sp);
                    sm_sc[sg][1] = 1.0f / (1.0f + __expf(-prev_beta[(size_t)pid * n_v_heads + hv]));
                }
            }
            __syncthreads();
            for (int pi = 0; pi < pb; ++pi) {
                int pid = d_prev_path ? d_prev_path[p0 + pi] : (p0 + pi);
                float4 kv = sm_k[pi][lane];
                float decay = sm_sc[pi][0], bv = sm_sc[pi][1];
                const float4* vh4 = reinterpret_cast<const float4*>(prev_qkv_conv + (size_t)pid * conv_dim + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0);
                for (int blk = 0; blk < 2; ++blk) {
                    int r_i = blk * 4;
                    float4 vy = vh4[blk];
                    sr[r_i].x *= decay; sr[r_i].y *= decay; sr[r_i].z *= decay; sr[r_i].w *= decay;
                    sr[r_i + 1].x *= decay; sr[r_i + 1].y *= decay; sr[r_i + 1].z *= decay; sr[r_i + 1].w *= decay;
                    sr[r_i + 2].x *= decay; sr[r_i + 2].y *= decay; sr[r_i + 2].z *= decay; sr[r_i + 2].w *= decay;
                    sr[r_i + 3].x *= decay; sr[r_i + 3].y *= decay; sr[r_i + 3].z *= decay; sr[r_i + 3].w *= decay;
                    float a0 = fmaf(sr[r_i].x, kv.x, fmaf(sr[r_i].y, kv.y, fmaf(sr[r_i].z, kv.z, sr[r_i].w * kv.w)));
                    float a1 = fmaf(sr[r_i + 1].x, kv.x, fmaf(sr[r_i + 1].y, kv.y, fmaf(sr[r_i + 1].z, kv.z, sr[r_i + 1].w * kv.w)));
                    float a2 = fmaf(sr[r_i + 2].x, kv.x, fmaf(sr[r_i + 2].y, kv.y, fmaf(sr[r_i + 2].z, kv.z, sr[r_i + 2].w * kv.w)));
                    float a3 = fmaf(sr[r_i + 3].x, kv.x, fmaf(sr[r_i + 3].y, kv.y, fmaf(sr[r_i + 3].z, kv.z, sr[r_i + 3].w * kv.w)));
#pragma unroll
                    for (int sh = 16; sh > 0; sh >>= 1) {
                        a0 += __shfl_xor_sync(0xffffffffu, a0, sh); a1 += __shfl_xor_sync(0xffffffffu, a1, sh);
                        a2 += __shfl_xor_sync(0xffffffffu, a2, sh); a3 += __shfl_xor_sync(0xffffffffu, a3, sh);
                    }
                    float d0 = (vy.x - a0) * bv, d1 = (vy.y - a1) * bv;
                    float d2 = (vy.z - a2) * bv, d3 = (vy.w - a3) * bv;
                    sr[r_i].x = fmaf(kv.x, d0, sr[r_i].x); sr[r_i].y = fmaf(kv.y, d0, sr[r_i].y); sr[r_i].z = fmaf(kv.z, d0, sr[r_i].z); sr[r_i].w = fmaf(kv.w, d0, sr[r_i].w);
                    sr[r_i + 1].x = fmaf(kv.x, d1, sr[r_i + 1].x); sr[r_i + 1].y = fmaf(kv.y, d1, sr[r_i + 1].y); sr[r_i + 1].z = fmaf(kv.z, d1, sr[r_i + 1].z); sr[r_i + 1].w = fmaf(kv.w, d1, sr[r_i + 1].w);
                    sr[r_i + 2].x = fmaf(kv.x, d2, sr[r_i + 2].x); sr[r_i + 2].y = fmaf(kv.y, d2, sr[r_i + 2].y); sr[r_i + 2].z = fmaf(kv.z, d2, sr[r_i + 2].z); sr[r_i + 2].w = fmaf(kv.w, d2, sr[r_i + 2].w);
                    sr[r_i + 3].x = fmaf(kv.x, d3, sr[r_i + 3].x); sr[r_i + 3].y = fmaf(kv.y, d3, sr[r_i + 3].y); sr[r_i + 3].z = fmaf(kv.z, d3, sr[r_i + 3].z); sr[r_i + 3].w = fmaf(kv.w, d3, sr[r_i + 3].w);
                }
            }
            if (p0 + 16 < p_acc) __syncthreads();
        }
        if (state_f16) {
#pragma unroll
            for (int i = 0; i < 8; ++i) cu_ubt_store4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i];
        }
    }

    int last_t = -1;
    for (int t0 = 0; t0 < b_cnt; t0 += 16) {
        int tb = min(16, b_cnt - t0);
        if (p_acc > 0 || t0 > 0) __syncthreads();
        if (sg < tb) {
            int t = t0 + sg;
            const float* qt = qkv_conv + (size_t)t * conv_dim;
            float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
            float qq = ubt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            float inv_q = rsqrtf(qq + aeps) * q_scale;
            float4 qn = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
            sm_q[sg][lane] = qn;
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float kk = ubt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float inv_k = rsqrtf(kk + aeps);
            float4 kn = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
            sm_k[sg][lane] = kn;
            float kq = ubt_warp_sum(fmaf(qn.x, kn.x, fmaf(qn.y, kn.y, fmaf(qn.z, kn.z, qn.w * kn.w))));
            if (lane == 0) {
                float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
                sm_sc[sg][0] = __expf(sa * sp);
                sm_sc[sg][1] = 1.0f / (1.0f + __expf(-beta[(size_t)t * n_v_heads + hv]));
                sm_sc[sg][2] = kq;
            }
        }
        __syncthreads();
        for (int ti = 0; ti < tb; ++ti) {
            int t = t0 + ti;
            int par = d_tree_parent[t];
            if (par != last_t) {
                if (state_f16) {
                    const float* src_b = (par < 0) ? ssm_state : tree_ssm;
                    size_t p_off = (par < 0) ? 0u : ((size_t)par * layer_elems);
#pragma unroll
                    for (int i = 0; i < 8; ++i) sr[i] = cu_ubt_load4_f16(src_b, p_off + h_off + (size_t)(row0 + i) * 128u, lane);
                } else {
                    const float* src = (par < 0) ? ssm_state : (tree_ssm + (size_t)par * layer_elems);
#pragma unroll
                    for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const float4*>(src + h_off + (size_t)(row0 + i) * 128u)[lane];
                }
                last_t = par;
            }
            float4 qv = sm_q[ti][lane], kv = sm_k[ti][lane];
            float decay = sm_sc[ti][0], bv = sm_sc[ti][1], kq = sm_sc[ti][2];
            bool need_up = (((has_child >> (uint32_t)t) & 1ULL) != 0ULL);
            const float4* vh4 = reinterpret_cast<const float4*>(qkv_conv + (size_t)t * conv_dim + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0);
            auto step4 = [&](int r_i, float4 vy) {
                float a0, a1, a2, a3, b0, b1, b2, b3;
                if (need_up) {
                    sr[r_i].x *= decay; sr[r_i].y *= decay; sr[r_i].z *= decay; sr[r_i].w *= decay;
                    sr[r_i + 1].x *= decay; sr[r_i + 1].y *= decay; sr[r_i + 1].z *= decay; sr[r_i + 1].w *= decay;
                    sr[r_i + 2].x *= decay; sr[r_i + 2].y *= decay; sr[r_i + 2].z *= decay; sr[r_i + 2].w *= decay;
                    sr[r_i + 3].x *= decay; sr[r_i + 3].y *= decay; sr[r_i + 3].z *= decay; sr[r_i + 3].w *= decay;
                    a0 = fmaf(sr[r_i].x, kv.x, fmaf(sr[r_i].y, kv.y, fmaf(sr[r_i].z, kv.z, sr[r_i].w * kv.w)));
                    a1 = fmaf(sr[r_i + 1].x, kv.x, fmaf(sr[r_i + 1].y, kv.y, fmaf(sr[r_i + 1].z, kv.z, sr[r_i + 1].w * kv.w)));
                    a2 = fmaf(sr[r_i + 2].x, kv.x, fmaf(sr[r_i + 2].y, kv.y, fmaf(sr[r_i + 2].z, kv.z, sr[r_i + 2].w * kv.w)));
                    a3 = fmaf(sr[r_i + 3].x, kv.x, fmaf(sr[r_i + 3].y, kv.y, fmaf(sr[r_i + 3].z, kv.z, sr[r_i + 3].w * kv.w)));
                    b0 = fmaf(sr[r_i].x, qv.x, fmaf(sr[r_i].y, qv.y, fmaf(sr[r_i].z, qv.z, sr[r_i].w * qv.w)));
                    b1 = fmaf(sr[r_i + 1].x, qv.x, fmaf(sr[r_i + 1].y, qv.y, fmaf(sr[r_i + 1].z, qv.z, sr[r_i + 1].w * qv.w)));
                    b2 = fmaf(sr[r_i + 2].x, qv.x, fmaf(sr[r_i + 2].y, qv.y, fmaf(sr[r_i + 2].z, qv.z, sr[r_i + 2].w * qv.w)));
                    b3 = fmaf(sr[r_i + 3].x, qv.x, fmaf(sr[r_i + 3].y, qv.y, fmaf(sr[r_i + 3].z, qv.z, sr[r_i + 3].w * qv.w)));
                } else {
                    a0 = fmaf(sr[r_i].x, kv.x, fmaf(sr[r_i].y, kv.y, fmaf(sr[r_i].z, kv.z, sr[r_i].w * kv.w))) * decay;
                    a1 = fmaf(sr[r_i + 1].x, kv.x, fmaf(sr[r_i + 1].y, kv.y, fmaf(sr[r_i + 1].z, kv.z, sr[r_i + 1].w * kv.w))) * decay;
                    a2 = fmaf(sr[r_i + 2].x, kv.x, fmaf(sr[r_i + 2].y, kv.y, fmaf(sr[r_i + 2].z, kv.z, sr[r_i + 2].w * kv.w))) * decay;
                    a3 = fmaf(sr[r_i + 3].x, kv.x, fmaf(sr[r_i + 3].y, kv.y, fmaf(sr[r_i + 3].z, kv.z, sr[r_i + 3].w * kv.w))) * decay;
                    b0 = fmaf(sr[r_i].x, qv.x, fmaf(sr[r_i].y, qv.y, fmaf(sr[r_i].z, qv.z, sr[r_i].w * qv.w))) * decay;
                    b1 = fmaf(sr[r_i + 1].x, qv.x, fmaf(sr[r_i + 1].y, qv.y, fmaf(sr[r_i + 1].z, qv.z, sr[r_i + 1].w * qv.w))) * decay;
                    b2 = fmaf(sr[r_i + 2].x, qv.x, fmaf(sr[r_i + 2].y, qv.y, fmaf(sr[r_i + 2].z, qv.z, sr[r_i + 2].w * qv.w))) * decay;
                    b3 = fmaf(sr[r_i + 3].x, qv.x, fmaf(sr[r_i + 3].y, qv.y, fmaf(sr[r_i + 3].z, qv.z, sr[r_i + 3].w * qv.w))) * decay;
                }
#pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) {
                    a0 += __shfl_xor_sync(0xffffffffu, a0, sh); a1 += __shfl_xor_sync(0xffffffffu, a1, sh);
                    a2 += __shfl_xor_sync(0xffffffffu, a2, sh); a3 += __shfl_xor_sync(0xffffffffu, a3, sh);
                    b0 += __shfl_xor_sync(0xffffffffu, b0, sh); b1 += __shfl_xor_sync(0xffffffffu, b1, sh);
                    b2 += __shfl_xor_sync(0xffffffffu, b2, sh); b3 += __shfl_xor_sync(0xffffffffu, b3, sh);
                }
                float d0 = (vy.x - a0) * bv, d1 = (vy.y - a1) * bv;
                float d2 = (vy.z - a2) * bv, d3 = (vy.w - a3) * bv;
                if (lane == 0) {
                    sm_y[ti][row0 + r_i] = fmaf(d0, kq, b0);
                    sm_y[ti][row0 + r_i + 1] = fmaf(d1, kq, b1);
                    sm_y[ti][row0 + r_i + 2] = fmaf(d2, kq, b2);
                    sm_y[ti][row0 + r_i + 3] = fmaf(d3, kq, b3);
                }
                if (need_up) {
                    sr[r_i].x = fmaf(kv.x, d0, sr[r_i].x); sr[r_i].y = fmaf(kv.y, d0, sr[r_i].y); sr[r_i].z = fmaf(kv.z, d0, sr[r_i].z); sr[r_i].w = fmaf(kv.w, d0, sr[r_i].w);
                    sr[r_i + 1].x = fmaf(kv.x, d1, sr[r_i + 1].x); sr[r_i + 1].y = fmaf(kv.y, d1, sr[r_i + 1].y); sr[r_i + 1].z = fmaf(kv.z, d1, sr[r_i + 1].z); sr[r_i + 1].w = fmaf(kv.w, d1, sr[r_i + 1].w);
                    sr[r_i + 2].x = fmaf(kv.x, d2, sr[r_i + 2].x); sr[r_i + 2].y = fmaf(kv.y, d2, sr[r_i + 2].y); sr[r_i + 2].z = fmaf(kv.z, d2, sr[r_i + 2].z); sr[r_i + 2].w = fmaf(kv.w, d2, sr[r_i + 2].w);
                    sr[r_i + 3].x = fmaf(kv.x, d3, sr[r_i + 3].x); sr[r_i + 3].y = fmaf(kv.y, d3, sr[r_i + 3].y); sr[r_i + 3].z = fmaf(kv.z, d3, sr[r_i + 3].z); sr[r_i + 3].w = fmaf(kv.w, d3, sr[r_i + 3].w);
                }
            };
            step4(0, vh4[0]);
            step4(4, vh4[1]);
            if (need_up) {
                if (((need_store >> (uint32_t)t) & 1ULL) != 0ULL) {
                    if (state_f16) {
                        size_t p_off = (size_t)t * layer_elems;
#pragma unroll
                        for (int i = 0; i < 8; ++i) cu_ubt_store4_f16(tree_ssm, p_off + h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
                    } else {
                        float* dst = tree_ssm + (size_t)t * layer_elems;
#pragma unroll
                        for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(dst + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i];
                    }
                }
                last_t = t;
            }
        }
        __syncthreads();
        if (sg < tb) {
            int t = t0 + sg;
            size_t base = ((size_t)t * n_v_heads + hv) * 128u;
            float4 yo = reinterpret_cast<const float4*>(sm_y[sg])[lane];
            float ss = ubt_warp_sum(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w);
            float inv = rsqrtf(ss * (1.0f / 128.0f) + aeps);
            float4 zv = reinterpret_cast<const float4*>(z + base)[lane];
            float gx = use_sig ? (1.0f / (1.0f + __expf(-zv.x))) : (zv.x / (1.0f + __expf(-zv.x)));
            float gy = use_sig ? (1.0f / (1.0f + __expf(-zv.y))) : (zv.y / (1.0f + __expf(-zv.y)));
            float gz = use_sig ? (1.0f / (1.0f + __expf(-zv.z))) : (zv.z / (1.0f + __expf(-zv.z)));
            float gw = use_sig ? (1.0f / (1.0f + __expf(-zv.w))) : (zv.w / (1.0f + __expf(-zv.w)));
            reinterpret_cast<float4*>(out + base)[lane] = make_float4(
                yo.x * inv * wv_norm.x * gx, yo.y * inv * wv_norm.y * gy,
                yo.z * inv * wv_norm.z * gz, yo.w * inv * wv_norm.w * gw);
        }
    }
}

int rad_cuda_gdn_state_f16_flag();

int rad_llm_gdn_recur_tree_roll(
    void* s_v,
    const float* prev_qkv_raw, const float* prev_qkv_conv, const float* prev_alpha, const float* prev_beta,
    const int* d_prev_path, const int* d_prev_nacc,
    const float* qkv_raw, const float* conv_w, float* qkv_conv,
    const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    float* conv_state, float* ssm_state, float* tree_ssm,
    const int* d_tree_parent, float* out,
    int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int b, float eps
) {
    if (head_dim != 128 || d_conv != 4 || b <= 0 || b > 64 || !out) return 1;
    cudaStream_t st = (cudaStream_t)s_v;
    int sf16 = rad_cuda_gdn_state_f16_flag();
    cu_gdn_conv_silu_tree_roll_k<<<dim3((conv_dim + 255) / 256), dim3(256), 0, st>>>(
        prev_qkv_raw, d_prev_path, d_prev_nacc, qkv_raw, conv_w, conv_state, d_tree_parent, qkv_conv, conv_dim, b
    );
    cu_gdn_recur_norm_gate_tree_roll_128_k<<<dim3(n_v_heads), dim3(512), 0, st>>>(
        prev_qkv_conv, prev_alpha, prev_beta, d_prev_path, d_prev_nacc,
        qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, tree_ssm, d_tree_parent,
        out, n_k_heads, n_v_heads, b, eps, sf16
    );
    return 0;
}

int rad_llm_gdn_commit_path(
    void* s_v, const float* qkv_raw, const float* qkv_conv, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const int* d_path,
    float* conv_state, float* ssm_state,
    int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_acc, float eps
) {
    cudaStream_t st = (cudaStream_t)s_v;
    rad_llm_gdn_commit_conv_k<<<dim3((conv_dim + 255) / 256), dim3(256), 0, st>>>(
        qkv_raw, d_path, conv_state, conv_dim, d_conv, n_acc
    );
    if (head_dim == 128) {
        int sf16 = rad_cuda_gdn_state_f16_flag();
        rad_llm_gdn_commit_ssm_128_k<<<dim3(n_v_heads), dim3(512), 0, st>>>(
            qkv_conv, alpha, beta, ssm_a, ssm_dt, d_path, ssm_state,
            n_k_heads, n_v_heads, n_acc, eps, sf16
        );
        return 0;
    }
    int hd_arg = (head_dim == 128 && rad_cuda_gdn_state_f16_flag()) ? -128 : head_dim;
    rad_llm_gdn_commit_ssm_k<<<dim3((head_dim + 15) / 16, n_v_heads), dim3(128), 0, st>>>(
        qkv_conv, alpha, beta, ssm_a, ssm_dt, d_path, ssm_state,
        n_k_heads, n_v_heads, hd_arg, n_acc, eps
    );
    return 0;
}

int rad_llm_topk64_rows(
    void* s_v, const float* logits, float* out_vals, int* out_ids, int vocab_size, int n_rows
) {
    rad_llm_topk64_rows_k<<<dim3(n_rows), dim3(256), 0, (cudaStream_t)s_v>>>(
        logits, out_vals, out_ids, vocab_size
    );
    return 0;
}

int rad_llm_silu(void* s_v, float* x, int n) {
    rad_llm_silu_k<<<dim3((n + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(x, n);
    return 0;
}

int rad_softcap_argmax_batch(void* s_v, float* logits, float cap, int vocab_padded, int n_unpadded, int* out_toks, int b) {
    rad_cu_softcap_argmax_batch_k<<<dim3(b), dim3(256), 0, (cudaStream_t)s_v>>>(logits, cap, vocab_padded, n_unpadded, out_toks);
    return 0;
}

}

struct ubt_q8_1_blk {
    float d;
    int32_t s;
    int32_t q[8];
};

static __device__ __forceinline__ size_t ubt_q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
}

static __device__ __forceinline__ float ubt_dot_q4_soa_q8_1(uint4 q4, float dw, const ubt_q8_1_blk& xb) {
    int32_t s0 = 0, s1 = 0;
    s0 = __dp4a((int32_t)(q4.x & 0x0F0F0F0Fu), xb.q[0], s0);
    s1 = __dp4a((int32_t)(q4.y & 0x0F0F0F0Fu), xb.q[1], s1);
    s0 = __dp4a((int32_t)(q4.z & 0x0F0F0F0Fu), xb.q[2], s0);
    s1 = __dp4a((int32_t)(q4.w & 0x0F0F0F0Fu), xb.q[3], s1);
    s0 = __dp4a((int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), xb.q[4], s0);
    s1 = __dp4a((int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), xb.q[5], s1);
    s0 = __dp4a((int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), xb.q[6], s0);
    s1 = __dp4a((int32_t)((q4.w >> 4) & 0x0F0F0F0Fu), xb.q[7], s1);
    return dw * xb.d * (float)((s0 + s1) - 8 * xb.s);
}

static __device__ __forceinline__ void ubt_store_q8_1_warp(ubt_q8_1_blk* dst, float v, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(v * inv)));
    int qsum = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    reinterpret_cast<int8_t*>(dst->q)[lane] = (int8_t)qi;
    if (lane == 0) { dst->d = d; dst->s = qsum; }
}

__global__ void ubt_gemv_f32_pair_k(
    const float* __restrict__ wa, const float* __restrict__ wb,
    const float* __restrict__ x, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k, int b_cnt)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * 8 + wid;
    int t = blockIdx.y;
    if (t >= b_cnt || g_row >= n_a + n_b) return;
    bool is_b = (g_row >= n_a);
    int row = is_b ? (g_row - n_a) : g_row;
    const float4* wr = reinterpret_cast<const float4*>((is_b ? wb : wa) + (size_t)row * k);
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)t * k);
    int k4 = k >> 2;
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 wv = wr[i], xv = xr[i];
        acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
    acc = ubt_warp_sum(acc);
    if (lane == 0) {
        if (is_b) yb[(size_t)t * n_b + row] = acc;
        else ya[(size_t)t * n_a + row] = acc;
    }
}

template <int NT>
__global__ void ubt_gu_act_q4_nt_k(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const ubt_q8_1_blk* __restrict__ xq, ubt_q8_1_blk* __restrict__ act_q8,
    int n_ff, int k_dim, int act_kind)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    if (row_base >= n_ff) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = ubt_q4_soa_row_bytes(nblk);
    const uint4* gq[4]; const __half* gd[4];
    const uint4* uq[4]; const __half* ud[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = min(row_base + wid * 4 + j, n_ff - 1);
        size_t off = (size_t)r * rbytes;
        gq[j] = reinterpret_cast<const uint4*>(wg + off);
        gd[j] = reinterpret_cast<const __half*>(wg + off + (size_t)nblk * 16u);
        uq[j] = reinterpret_cast<const uint4*>(wu + off);
        ud[j] = reinterpret_cast<const __half*>(wu + off + (size_t)nblk * 16u);
    }
    __shared__ ubt_q8_1_blk smx[NT][32];
    float ag0[NT], ag1[NT], ag2[NT], ag3[NT];
    float au0[NT], au1[NT], au2[NT], au3[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { ag0[m]=0; ag1[m]=0; ag2[m]=0; ag3[m]=0; au0[m]=0; au1[m]=0; au2[m]=0; au3[m]=0; }
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        for (int m = wid; m < NT; m += 8) {
            if (bi < nblk) smx[m][lane] = xq[(size_t)m * nblk + bi];
        }
        __syncthreads();
        if (bi < nblk) {
            uint4 g0 = gq[0][bi], u0 = uq[0][bi]; float gd0 = __half2float(gd[0][bi]), ud0 = __half2float(ud[0][bi]);
            uint4 g1 = gq[1][bi], u1 = uq[1][bi]; float gd1 = __half2float(gd[1][bi]), ud1 = __half2float(ud[1][bi]);
            uint4 g2 = gq[2][bi], u2 = uq[2][bi]; float gd2 = __half2float(gd[2][bi]), ud2 = __half2float(ud[2][bi]);
            uint4 g3 = gq[3][bi], u3 = uq[3][bi]; float gd3 = __half2float(gd[3][bi]), ud3 = __half2float(ud[3][bi]);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                ubt_q8_1_blk xb = smx[m][lane];
                ag0[m] += ubt_dot_q4_soa_q8_1(g0, gd0, xb); au0[m] += ubt_dot_q4_soa_q8_1(u0, ud0, xb);
                ag1[m] += ubt_dot_q4_soa_q8_1(g1, gd1, xb); au1[m] += ubt_dot_q4_soa_q8_1(u1, ud1, xb);
                ag2[m] += ubt_dot_q4_soa_q8_1(g2, gd2, xb); au2[m] += ubt_dot_q4_soa_q8_1(u2, ud2, xb);
                ag3[m] += ubt_dot_q4_soa_q8_1(g3, gd3, xb); au3[m] += ubt_dot_q4_soa_q8_1(u3, ud3, xb);
            }
        }
        __syncthreads();
    }
    __shared__ float sm_g[NT][32];
    __shared__ float sm_u[NT][32];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float vg0 = ubt_warp_sum(ag0[m]), vu0 = ubt_warp_sum(au0[m]);
        float vg1 = ubt_warp_sum(ag1[m]), vu1 = ubt_warp_sum(au1[m]);
        float vg2 = ubt_warp_sum(ag2[m]), vu2 = ubt_warp_sum(au2[m]);
        float vg3 = ubt_warp_sum(ag3[m]), vu3 = ubt_warp_sum(au3[m]);
        if (lane == 0) {
            sm_g[m][wid * 4 + 0] = vg0; sm_u[m][wid * 4 + 0] = vu0;
            sm_g[m][wid * 4 + 1] = vg1; sm_u[m][wid * 4 + 1] = vu1;
            sm_g[m][wid * 4 + 2] = vg2; sm_u[m][wid * 4 + 2] = vu2;
            sm_g[m][wid * 4 + 3] = vg3; sm_u[m][wid * 4 + 3] = vu3;
        }
    }
    __syncthreads();
    for (int m = wid; m < NT; m += 8) {
        float g = sm_g[m][lane], u = sm_u[m][lane];
        float yv;
        if (act_kind == 3) {
            float gc = fminf(g, 10.0f);
            float uc = fminf(fmaxf(u, -10.0f), 10.0f);
            yv = (gc / (1.0f + expf(-gc))) * uc;
        } else if (act_kind == 1) {
            yv = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
        } else {
            yv = (g / (1.0f + expf(-g))) * u;
        }
        float y = (row_base + lane < n_ff) ? yv : 0.0f;
        ubt_store_q8_1_warp(act_q8 + (size_t)m * ff_nblk + n_tile, y, lane);
    }
}

template <int NT>
__global__ void ubt_pair_q4_nt_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const ubt_q8_1_blk* __restrict__ xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k_dim)
{
    int tiles_a = (n_a + 31) >> 5;
    bool is_b = (blockIdx.x >= tiles_a);
    int n_lim = is_b ? n_b : n_a;
    int row_base = (is_b ? (blockIdx.x - tiles_a) : blockIdx.x) * 32;
    if (row_base >= n_lim) return;
    const uint8_t* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = ubt_q4_soa_row_bytes(nblk);
    const uint4* wq[4]; const __half* wd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = min(row_base + wid * 4 + j, n_lim - 1);
        const uint8_t* rp = W + (size_t)r * rbytes;
        wq[j] = reinterpret_cast<const uint4*>(rp);
        wd[j] = reinterpret_cast<const __half*>(rp + (size_t)nblk * 16u);
    }
    __shared__ ubt_q8_1_blk smx[NT][32];
    float a0[NT], a1[NT], a2[NT], a3[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { a0[m]=0; a1[m]=0; a2[m]=0; a3[m]=0; }
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        for (int m = wid; m < NT; m += 8) {
            if (bi < nblk) smx[m][lane] = xq[(size_t)m * nblk + bi];
        }
        __syncthreads();
        if (bi < nblk) {
            uint4 q0 = wq[0][bi], q1 = wq[1][bi], q2 = wq[2][bi], q3 = wq[3][bi];
            float d0 = __half2float(wd[0][bi]), d1 = __half2float(wd[1][bi]), d2 = __half2float(wd[2][bi]), d3 = __half2float(wd[3][bi]);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                ubt_q8_1_blk xb = smx[m][lane];
                a0[m] += ubt_dot_q4_soa_q8_1(q0, d0, xb);
                a1[m] += ubt_dot_q4_soa_q8_1(q1, d1, xb);
                a2[m] += ubt_dot_q4_soa_q8_1(q2, d2, xb);
                a3[m] += ubt_dot_q4_soa_q8_1(q3, d3, xb);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = ubt_warp_sum(a0[m]), v1 = ubt_warp_sum(a1[m]), v2 = ubt_warp_sum(a2[m]), v3 = ubt_warp_sum(a3[m]);
        if (lane == 0) {
            int r0 = row_base + wid * 4;
            size_t yb_off = (size_t)m * n_lim + r0;
            if (r0 + 0 < n_lim) Y[yb_off + 0] = v0;
            if (r0 + 1 < n_lim) Y[yb_off + 1] = v1;
            if (r0 + 2 < n_lim) Y[yb_off + 2] = v2;
            if (r0 + 3 < n_lim) Y[yb_off + 3] = v3;
        }
    }
}

template <int NT>
__global__ void ubt_qkv_q4_nt_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const ubt_q8_1_blk* __restrict__ xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int n_q, int n_kv, int k_dim)
{
    int tq = (n_q + 31) >> 5;
    int tk = (n_kv + 31) >> 5;
    const uint8_t* W;
    float* Y;
    int n_lim, row_base;
    if (blockIdx.x < tq) { W = wq; Y = yq; n_lim = n_q; row_base = blockIdx.x * 32; }
    else if (blockIdx.x < tq + tk) { W = wk; Y = yk; n_lim = n_kv; row_base = (blockIdx.x - tq) * 32; }
    else { W = wv; Y = yv; n_lim = n_kv; row_base = (blockIdx.x - tq - tk) * 32; }
    if (row_base >= n_lim) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = ubt_q4_soa_row_bytes(nblk);
    const uint4* wqp[4]; const __half* wdp[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = min(row_base + wid * 4 + j, n_lim - 1);
        const uint8_t* rp = W + (size_t)r * rbytes;
        wqp[j] = reinterpret_cast<const uint4*>(rp);
        wdp[j] = reinterpret_cast<const __half*>(rp + (size_t)nblk * 16u);
    }
    __shared__ ubt_q8_1_blk smx[NT][32];
    float a0[NT], a1[NT], a2[NT], a3[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) { a0[m]=0; a1[m]=0; a2[m]=0; a3[m]=0; }
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        for (int m = wid; m < NT; m += 8) {
            if (bi < nblk) smx[m][lane] = xq[(size_t)m * nblk + bi];
        }
        __syncthreads();
        if (bi < nblk) {
            uint4 q0 = wqp[0][bi], q1 = wqp[1][bi], q2 = wqp[2][bi], q3 = wqp[3][bi];
            float d0 = __half2float(wdp[0][bi]), d1 = __half2float(wdp[1][bi]), d2 = __half2float(wdp[2][bi]), d3 = __half2float(wdp[3][bi]);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                ubt_q8_1_blk xb = smx[m][lane];
                a0[m] += ubt_dot_q4_soa_q8_1(q0, d0, xb);
                a1[m] += ubt_dot_q4_soa_q8_1(q1, d1, xb);
                a2[m] += ubt_dot_q4_soa_q8_1(q2, d2, xb);
                a3[m] += ubt_dot_q4_soa_q8_1(q3, d3, xb);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = ubt_warp_sum(a0[m]), v1 = ubt_warp_sum(a1[m]), v2 = ubt_warp_sum(a2[m]), v3 = ubt_warp_sum(a3[m]);
        if (lane == 0) {
            int r0 = row_base + wid * 4;
            size_t yb_off = (size_t)m * n_lim + r0;
            if (r0 + 0 < n_lim) Y[yb_off + 0] = v0;
            if (r0 + 1 < n_lim) Y[yb_off + 1] = v1;
            if (r0 + 2 < n_lim) Y[yb_off + 2] = v2;
            if (r0 + 3 < n_lim) Y[yb_off + 3] = v3;
        }
    }
}

extern "C" {

int rad_llm_gemv_f16_pair_b1(void* s_v, const float* wa, const float* wb, const float* x, float* ya, float* yb, int n_a, int n_b, int k) {
    if ((k & 3) != 0) return 1;
    ubt_gemv_f32_pair_k<<<dim3((n_a + n_b + 7) / 8, 1), dim3(256), 0, (cudaStream_t)s_v>>>(wa, wb, x, ya, yb, n_a, n_b, k, 1);
    return 0;
}

extern "C" int rad_cuda_try_gemm_f16w_f32x_prefill(void*, const float*, const float*, const float*, float*, float*, int, int, int, int);
int rad_llm_gemv_f16_pair_b4(void* s_v, const float* wa, const float* wb, const float* x, float* ya, float* yb, int n_a, int n_b, int k, int b) {
    if (b >= 17 && rad_cuda_try_gemm_f16w_f32x_prefill(s_v, wa, wb, x, ya, yb, n_a, n_b, k, b) == 0) return 0;
    if ((k & 3) != 0 || b < 1 || b > 16) return 1;
    ubt_gemv_f32_pair_k<<<dim3((n_a + n_b + 7) / 8, b), dim3(256), 0, (cudaStream_t)s_v>>>(wa, wb, x, ya, yb, n_a, n_b, k, b);
    return 0;
}

extern "C" int rad_cu_get_q8_i8_cached(void* s_v, const uint8_t* w, int n, int k, const int8_t** out_w, const float** out_sw);
extern "C" int rad_cuda_pair_i8_smallb(void* s_v, const int8_t* wa, const float* swa, const int8_t* wb, const float* swb, const void* xq, float* ya, float* yb, int n_a, int n_b, int k, int b);
extern "C" int rad_cuda_qkv_i8_smallb(void* s_v, const int8_t* wq, const float* swq, const int8_t* wk, const float* swk, const int8_t* wv, const float* swv, const void* xq, float* q, float* k_out, float* v, int n_q, int n_kv, int k_dim, int b);
extern "C" int rad_cuda_gu_act_i8_smallb(void* s_v, const int8_t* wg, const float* swg, const int8_t* wu, const float* swu, const void* xq, void* act_q8, int n_ff, int k_dim, int b, int act_kind);
extern "C" int rad_cuda_hc_down_silu_inject_i8(void* s_v, const int8_t* w, const float* sw, const void* xq, void* q8_out, float* inject_g, int n_out, int low_rank, int k_dim, int hc_mult, int b, int fused_inject);
extern "C" int rad_cuda_hc_up_collapse_i8_smallb(void* s_v, const int8_t* w, const float* sw, const void* xq, const float* norm_buf, float* dst, void* q8_out, int n_embd, int low_rank, int hc_mult, int b, int write_q8);

extern "C" int rad_cuda_dense_q8_nvfp4_gu_act(void* s_v, const uint8_t* wg, const uint8_t* wu, const void* xq, void* act_q8, int n_ff, int k_dim, int b, int act_kind);
extern "C" int rad_cuda_hc_down_silu_inject_nvfp4(void* s_v, const uint8_t* w_down, const void* xq, void* q8_out, float* inject_g, int n_out, int low_rank, int k_dim, int hc_mult, int b, int fused_inject);
extern "C" int rad_cuda_hc_up_collapse_nvfp4(void* s_v, const uint8_t* w_up, const void* xq, const float* norm_buf, float* dst, void* q8_out, int n_embd, int low_rank, int hc_mult, int b, int write_q8);

int rad_llm_gu_act_q4_b4(void* s_v, const uint8_t* w_gate, const uint8_t* w_up, const void* xq, void* act_q8, int n_ff, int k_dim, int b, int act_kind) {
    if (k_dim < 0) {
        int ka = -k_dim;
        if (b >= 2 && b <= 32 && rad_cuda_dense_q8_nvfp4_gu_act(s_v, w_gate, w_up, xq, act_q8, n_ff, ka, b, act_kind) == 0) return 0;
        const int8_t *wg, *wu; const float *sg, *su;
        if (rad_cu_get_q8_i8_cached(s_v, w_gate, n_ff, ka, &wg, &sg) && rad_cu_get_q8_i8_cached(s_v, w_up, n_ff, ka, &wu, &su))
            return rad_cuda_gu_act_i8_smallb(s_v, wg, sg, wu, su, xq, act_q8, n_ff, ka, b, act_kind);
        return 1;
    }
    if ((n_ff & 31) != 0 || (k_dim & 31) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    dim3 g((n_ff + 31) / 32, 1), th(256);
    const ubt_q8_1_blk* xqb = reinterpret_cast<const ubt_q8_1_blk*>(xq);
    ubt_q8_1_blk* oqb = reinterpret_cast<ubt_q8_1_blk*>(act_q8);
    switch (b) {
        case 2: ubt_gu_act_q4_nt_k<2><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 3: ubt_gu_act_q4_nt_k<3><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 4: ubt_gu_act_q4_nt_k<4><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 5: ubt_gu_act_q4_nt_k<5><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 6: ubt_gu_act_q4_nt_k<6><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 7: ubt_gu_act_q4_nt_k<7><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        case 8: ubt_gu_act_q4_nt_k<8><<<g, th, 0, s>>>(w_gate, w_up, xqb, oqb, n_ff, k_dim, act_kind); return 0;
        default: return 1;
    }
}

extern "C" int rad_cuda_dense_q8_nvfp4_pair(void* s_v, const uint8_t* wa, const uint8_t* wb, const void* xq, float* ya, float* yb, int n_a, int n_b, int k, int b);
extern "C" int rad_cuda_dense_q8_nvfp4_qkv(void* s_v, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q, float* k, float* v, int n_q, int n_kv, int k_dim, int b);

int rad_llm_pair_q4_b14(void* s_v, const uint8_t* wa, const uint8_t* wb, const void* xq, float* ya, float* yb, int n_a, int n_b, int k, int b) {
    if (k < 0) {
        int ka = -k;
        if (rad_cuda_dense_q8_nvfp4_pair(s_v, wa, wb, xq, ya, yb, n_a, n_b, ka, b) == 0) return 0;
        const int8_t *ia, *ib; const float *sa, *sb;
        if (rad_cu_get_q8_i8_cached(s_v, wa, n_a, ka, &ia, &sa) && rad_cu_get_q8_i8_cached(s_v, wb, n_b, ka, &ib, &sb))
            return rad_cuda_pair_i8_smallb(s_v, ia, sa, ib, sb, xq, ya, yb, n_a, n_b, ka, b);
        return 1;
    }
    if ((k & 31) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v; dim3 g((n_a + 31) / 32 + (n_b + 31) / 32, 1), th(256);
    const ubt_q8_1_blk* xqb = reinterpret_cast<const ubt_q8_1_blk*>(xq);
    if (b == 1) { ubt_pair_q4_nt_k<1><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0; }
    if (b == 2) { ubt_pair_q4_nt_k<2><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0; }
    if (b == 3) { ubt_pair_q4_nt_k<3><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0; }
    if (b == 4) { ubt_pair_q4_nt_k<4><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0; }
    if (b == 5) { ubt_pair_q4_nt_k<5><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0; }
    if (b == 6) { ubt_pair_q4_nt_k<6><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0; }
    if (b == 7) { ubt_pair_q4_nt_k<7><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0; }
    if (b == 8) { ubt_pair_q4_nt_k<8><<<g, th, 0, s>>>(wa, wb, xqb, ya, yb, n_a, n_b, k); return 0; }
    return 1;
}

int rad_llm_qkv_q4_b4(void* s_v, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* xq, float* q, float* k, float* v, int n_q, int n_kv, int k_dim, int b) {
    if (k_dim < 0) {
        int ka = -k_dim;
        if (rad_cuda_dense_q8_nvfp4_qkv(s_v, wq, wk, wv, xq, q, k, v, n_q, n_kv, ka, b) == 0) return 0;
        const int8_t *iq, *ik, *iv; const float *sq, *sk, *sv;
        if (rad_cu_get_q8_i8_cached(s_v, wq, n_q, ka, &iq, &sq) && rad_cu_get_q8_i8_cached(s_v, wk, n_kv, ka, &ik, &sk) && rad_cu_get_q8_i8_cached(s_v, wv, n_kv, ka, &iv, &sv))
            return rad_cuda_qkv_i8_smallb(s_v, iq, sq, ik, sk, iv, sv, xq, q, k, v, n_q, n_kv, ka, b);
        return 1;
    }
    if ((k_dim & 31) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    dim3 g((n_q + 31) / 32 + 2 * ((n_kv + 31) / 32), 1), th(256);
    const ubt_q8_1_blk* xqb = reinterpret_cast<const ubt_q8_1_blk*>(xq);
    switch (b) {
        case 2: ubt_qkv_q4_nt_k<2><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 3: ubt_qkv_q4_nt_k<3><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 4: ubt_qkv_q4_nt_k<4><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 5: ubt_qkv_q4_nt_k<5><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 6: ubt_qkv_q4_nt_k<6><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 7: ubt_qkv_q4_nt_k<7><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        case 8: ubt_qkv_q4_nt_k<8><<<g, th, 0, s>>>(wq, wk, wv, xqb, q, k, v, n_q, n_kv, k_dim); return 0;
        default: return 1;
    }
}

}

template<int B>
__global__ void cuda_hc_up_fast256_q4_k(
    const uint8_t* __restrict__ w_up, const ubt_q8_1_blk* __restrict__ xq,
    const float* __restrict__ norm_buf, float* __restrict__ dst, ubt_q8_1_blk* __restrict__ q8_out,
    int n_embd, int write_q8)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ ubt_q8_1_blk smx[B][8];
    if (tid < B * 8) smx[tid >> 3][tid & 7] = xq[tid];
    __syncthreads();
    int m = lane >> 3;
    int bi = lane & 7;
    size_t rbytes = ubt_q4_soa_row_bytes(8);
    __shared__ float sm_out[B][32];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row_base + wid * 4 + r;
        const uint8_t* rp = w_up + ((size_t)m * (size_t)n_embd + (size_t)row) * rbytes;
        uint4 q4 = reinterpret_cast<const uint4*>(rp)[bi];
        float dw = __half2float(reinterpret_cast<const __half*>(rp + 128u)[bi]);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            float dot = ubt_dot_q4_soa_q8_1(q4, dw, smx[t][bi]);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            float contrib = 0.0f;
            if (bi == 0) {
                float g = 1.0f / (1.0f + __expf(-dot));
                contrib = norm_buf[((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row] * g;
            }
            contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
            contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
            if (lane == 0) sm_out[t][wid * 4 + r] = contrib * 0.25f;
        }
    }
    __syncthreads();
    if (wid < B) {
        int row_o = row_base + lane;
        float v = sm_out[wid][lane];
        dst[(size_t)wid * (size_t)n_embd + (size_t)row_o] = v;
        if (write_q8 && q8_out) {
            ubt_store_q8_1_warp(q8_out + (size_t)wid * (size_t)(n_embd >> 5) + n_tile, v, lane);
        }
    }
}

template<int B>
__global__ void cuda_hc_up_fast64_q4_k(
    const uint8_t* __restrict__ w_up, const ubt_q8_1_blk* __restrict__ xq,
    const float* __restrict__ norm_buf, float* __restrict__ dst, ubt_q8_1_blk* __restrict__ q8_out,
    int n_embd, int write_q8)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ ubt_q8_1_blk smx[B][2];
    if (tid < B * 2) smx[tid >> 1][tid & 1] = xq[tid];
    __syncthreads();
    int r_in_w = lane >> 3;
    int m = (lane >> 1) & 3;
    int bi = lane & 1;
    int row = row_base + wid * 4 + r_in_w;
    size_t rbytes = ubt_q4_soa_row_bytes(2);
    const uint8_t* rp = w_up + ((size_t)m * (size_t)n_embd + (size_t)row) * rbytes;
    uint4 q4 = reinterpret_cast<const uint4*>(rp)[bi];
    float dw = __half2float(reinterpret_cast<const __half*>(rp + 32u)[bi]);
    __shared__ float sm_out[B][32];
#pragma unroll
    for (int t = 0; t < B; ++t) {
        float dot = ubt_dot_q4_soa_q8_1(q4, dw, smx[t][bi]);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        float contrib = 0.0f;
        if (bi == 0) {
            float g = 1.0f / (1.0f + __expf(-dot));
            contrib = norm_buf[((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row] * g;
        }
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 2);
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 4);
        if ((lane & 7) == 0) sm_out[t][wid * 4 + r_in_w] = contrib * 0.25f;
    }
    __syncthreads();
    if (wid < B) {
        int row_o = row_base + lane;
        float v = sm_out[wid][lane];
        dst[(size_t)wid * (size_t)n_embd + (size_t)row_o] = v;
        if (write_q8 && q8_out) {
            ubt_store_q8_1_warp(q8_out + (size_t)wid * (size_t)(n_embd >> 5) + n_tile, v, lane);
        }
    }
}

__global__ void cuda_hc_down_silu_inject_q4_k(
    const uint8_t* __restrict__ w_down, const ubt_q8_1_blk* __restrict__ xq,
    ubt_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k_dim, int hc_mult, int b_cnt, int fused_inject)
{
    int n_tile = blockIdx.x, t = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_out || t >= b_cnt) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = ubt_q4_soa_row_bytes(nblk);
    const ubt_q8_1_blk* xqt = xq + (size_t)t * nblk;
    float acc0 = 0.0f, acc1 = 0.0f;
    int r0 = min(row_base + wid * 2, n_out - 1);
    int r1 = min(row_base + wid * 2 + 1, n_out - 1);
    const uint8_t* rp0 = w_down + (size_t)r0 * rbytes;
    const uint8_t* rp1 = w_down + (size_t)r1 * rbytes;
    const uint4* wq0 = reinterpret_cast<const uint4*>(rp0);
    const __half* wd0 = reinterpret_cast<const __half*>(rp0 + (size_t)nblk * 16u);
    const uint4* wq1 = reinterpret_cast<const uint4*>(rp1);
    const __half* wd1 = reinterpret_cast<const __half*>(rp1 + (size_t)nblk * 16u);
    for (int bi = lane; bi < nblk; bi += 32) {
        ubt_q8_1_blk xb = xqt[bi];
        acc0 += ubt_dot_q4_soa_q8_1(wq0[bi], __half2float(wd0[bi]), xb);
        acc1 += ubt_dot_q4_soa_q8_1(wq1[bi], __half2float(wd1[bi]), xb);
    }
    __shared__ float sm[32];
    float s0 = ubt_warp_sum(acc0);
    float s1 = ubt_warp_sum(acc1);
    if (lane == 0) { sm[wid * 2] = s0; sm[wid * 2 + 1] = s1; }
    __syncthreads();
    if (tid < 32) {
        int row = row_base + tid;
        float val = sm[tid] / (float)hc_mult;
        if (row_base < low_rank) {
            float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
            ubt_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, tid);
        }
        if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
            inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
        }
    }
}

__global__ void cuda_hc_up_collapse_q4_k(
    const uint8_t* __restrict__ w_up, const ubt_q8_1_blk* __restrict__ xq,
    const float* __restrict__ norm_buf, float* __restrict__ dst, ubt_q8_1_blk* __restrict__ q8_out,
    int n_embd, int low_rank, int hc_mult, int b_cnt, int write_q8)
{
    int n_tile = blockIdx.x, t = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_embd || t >= b_cnt) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = low_rank >> 5;
    size_t rbytes = ubt_q4_soa_row_bytes(nblk);
    __shared__ ubt_q8_1_blk smx[32];
    if (tid < nblk && nblk <= 32) smx[tid] = xq[(size_t)t * nblk + tid];
    __syncthreads();
    int m = lane >> 3;
    int bi0 = lane & 7;
    __shared__ float sm_out[32];
    for (int r = 0; r < 4; ++r) {
        int row = row_base + wid * 4 + r;
        float dot_m = 0.0f;
        if (row < n_embd && m < hc_mult) {
            const uint8_t* rp = w_up + ((size_t)m * n_embd + row) * rbytes;
            const uint4* wq = reinterpret_cast<const uint4*>(rp);
            const __half* wd = reinterpret_cast<const __half*>(rp + (size_t)nblk * 16u);
            for (int bi = bi0; bi < nblk; bi += 8) {
                ubt_q8_1_blk xb = (nblk <= 32) ? smx[bi] : xq[(size_t)t * nblk + bi];
                dot_m += ubt_dot_q4_soa_q8_1(wq[bi], __half2float(wd[bi]), xb);
            }
        }
        dot_m += __shfl_xor_sync(0xffffffffu, dot_m, 1);
        dot_m += __shfl_xor_sync(0xffffffffu, dot_m, 2);
        dot_m += __shfl_xor_sync(0xffffffffu, dot_m, 4);
        float contrib = 0.0f;
        if (bi0 == 0 && m < hc_mult && row < n_embd) {
            float g = 1.0f / (1.0f + __expf(-dot_m));
            contrib = norm_buf[((size_t)t * hc_mult + m) * n_embd + row] * g;
        }
        float tot = ubt_warp_sum(contrib);
        if (lane == 0) sm_out[wid * 4 + r] = tot / (float)hc_mult;
    }
    __syncthreads();
    if (tid < 32) {
        int row = row_base + tid;
        float v = (row < n_embd) ? sm_out[tid] : 0.0f;
        if (row < n_embd) dst[(size_t)t * n_embd + row] = v;
        if (write_q8 && q8_out) ubt_store_q8_1_warp(q8_out + (size_t)t * (size_t)(n_embd >> 5) + n_tile, v, tid);
    }
}

template <int B>
__global__ void cuda_hc_down_fast_q4_k(
    const uint8_t* __restrict__ w_down, const ubt_q8_1_blk* __restrict__ xq,
    ubt_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k_dim, int hc_mult, int fused_inject)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    if (row_base >= n_out) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = ubt_q4_soa_row_bytes(nblk);
    int r0 = min(row_base + wid * 2, n_out - 1);
    int r1 = min(row_base + wid * 2 + 1, n_out - 1);
    const uint8_t* rp0 = w_down + (size_t)r0 * rbytes;
    const uint8_t* rp1 = w_down + (size_t)r1 * rbytes;
    const uint4* wq0 = reinterpret_cast<const uint4*>(rp0);
    const __half* wd0 = reinterpret_cast<const __half*>(rp0 + (size_t)nblk * 16u);
    const uint4* wq1 = reinterpret_cast<const uint4*>(rp1);
    const __half* wd1 = reinterpret_cast<const __half*>(rp1 + (size_t)nblk * 16u);
    float acc0[B], acc1[B];
#pragma unroll
    for (int t = 0; t < B; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (int bi = lane; bi < nblk; bi += 32) {
        uint4 q0 = wq0[bi], q1 = wq1[bi];
        float d0 = __half2float(wd0[bi]), d1 = __half2float(wd1[bi]);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            ubt_q8_1_blk xb = xq[(size_t)t * nblk + bi];
            acc0[t] += ubt_dot_q4_soa_q8_1(q0, d0, xb);
            acc1[t] += ubt_dot_q4_soa_q8_1(q1, d1, xb);
        }
    }
    __shared__ float sm[B][32];
#pragma unroll
    for (int t = 0; t < B; ++t) {
        float s0 = ubt_warp_sum(acc0[t]);
        float s1 = ubt_warp_sum(acc1[t]);
        if (lane == 0) { sm[t][wid * 2] = s0; sm[t][wid * 2 + 1] = s1; }
    }
    __syncthreads();
    if (wid < B) {
        int t = wid;
        int row = row_base + lane;
        float val = sm[t][lane] / (float)hc_mult;
        if (row_base < low_rank) {
            float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
            ubt_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, lane);
        }
        if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
            inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
        }
    }
}

extern "C" {

int rad_llm_hc_down_silu_inject_q4(void* s_v, const uint8_t* w_down, const void* xq, void* q8_out, float* inject_g, int n_out, int low_rank, int k_dim, int hc_mult, int b, int fused_inject) {
    int is_q8 = (hc_mult < 0) ? 1 : 0; int hm = is_q8 ? -hc_mult : hc_mult;
    if (b < 1 || b > 32 || hm < 1 || hm > 4 || (low_rank & 31) != 0 || (k_dim & 31) != 0 || !q8_out) return 1;
    if (is_q8) {
        if (b >= 2 && b <= 32 && rad_cuda_hc_down_silu_inject_nvfp4(s_v, w_down, xq, q8_out, inject_g, n_out, low_rank, k_dim, hm, b, fused_inject) == 0) return 0;
        if (b > 16) return 1;
        const int8_t* wi; const float* sw;
        return rad_cu_get_q8_i8_cached(s_v, w_down, n_out, k_dim, &wi, &sw) ? rad_cuda_hc_down_silu_inject_i8(s_v, wi, sw, xq, q8_out, inject_g, n_out, low_rank, k_dim, hm, b, fused_inject) : 1;
    }
    if (b > 16) return 1;
    int n_act = fused_inject ? (low_rank + hm) : low_rank; if (n_act > n_out) n_act = n_out;
    dim3 g1((n_act + 31) / 32); auto* xqb = reinterpret_cast<const ubt_q8_1_blk*>(xq); auto* q8b = reinterpret_cast<ubt_q8_1_blk*>(q8_out); cudaStream_t cs = (cudaStream_t)s_v;
    if (b == 2) { cuda_hc_down_fast_q4_k<2><<<g1, dim3(512), 0, cs>>>(w_down, xqb, q8b, inject_g, n_out, low_rank, k_dim, hm, fused_inject); return 0; }
    if (b == 3) { cuda_hc_down_fast_q4_k<3><<<g1, dim3(512), 0, cs>>>(w_down, xqb, q8b, inject_g, n_out, low_rank, k_dim, hm, fused_inject); return 0; }
    if (b == 4) { cuda_hc_down_fast_q4_k<4><<<g1, dim3(512), 0, cs>>>(w_down, xqb, q8b, inject_g, n_out, low_rank, k_dim, hm, fused_inject); return 0; }
    if (b == 5) { cuda_hc_down_fast_q4_k<5><<<g1, dim3(512), 0, cs>>>(w_down, xqb, q8b, inject_g, n_out, low_rank, k_dim, hm, fused_inject); return 0; }
    if (b == 6) { cuda_hc_down_fast_q4_k<6><<<g1, dim3(512), 0, cs>>>(w_down, xqb, q8b, inject_g, n_out, low_rank, k_dim, hm, fused_inject); return 0; }
    if (b == 7) { cuda_hc_down_fast_q4_k<7><<<g1, dim3(512), 0, cs>>>(w_down, xqb, q8b, inject_g, n_out, low_rank, k_dim, hm, fused_inject); return 0; }
    if (b == 8) { cuda_hc_down_fast_q4_k<8><<<g1, dim3(512), 0, cs>>>(w_down, xqb, q8b, inject_g, n_out, low_rank, k_dim, hm, fused_inject); return 0; }
    cuda_hc_down_silu_inject_q4_k<<<dim3((n_act + 31) / 32, b), dim3(512), 0, cs>>>(w_down, xqb, q8b, inject_g, n_out, low_rank, k_dim, hm, b, fused_inject);
    return 0;
}

extern "C" int rad_cuda_try_hc_up_collapse_prefill(void* s_v, const uint8_t* w_up, int is_q8, const void* xq, const float* norm_buf, float* dst, void* q8_out, int n_embd, int low_rank, int hc_mult, int b, int write_q8);

int rad_llm_hc_up_collapse_q4(void* s_v, const uint8_t* w_up, const void* xq, const float* norm_buf, float* dst, void* q8_out, int n_embd, int low_rank, int hc_mult, int b, int write_q8) {
    int is_q8 = (hc_mult < 0) ? 1 : 0; int hm = is_q8 ? -hc_mult : hc_mult;
    if (is_q8 && b >= 2 && b <= 32 && hm == 4 && rad_cuda_hc_up_collapse_nvfp4(s_v, w_up, xq, norm_buf, dst, q8_out, n_embd, low_rank, hm, b, write_q8) == 0) return 0;
    if (b >= 17 && hm == 4) return rad_cuda_try_hc_up_collapse_prefill(s_v, w_up, is_q8, xq, norm_buf, dst, q8_out, n_embd, low_rank, hm, b, write_q8);
    if (b < 1 || b > 16 || hm < 1 || hm > 4 || (n_embd & 31) != 0 || (low_rank & 31) != 0) return 1;
    if (is_q8) {
        const int8_t* wi; const float* sw;
        return rad_cu_get_q8_i8_cached(s_v, w_up, n_embd * hm, low_rank, &wi, &sw) ? rad_cuda_hc_up_collapse_i8_smallb(s_v, wi, sw, xq, norm_buf, dst, q8_out, n_embd, low_rank, hm, b, write_q8) : 1;
    }
    hc_mult = hm; cudaStream_t s = (cudaStream_t)s_v; const ubt_q8_1_blk* xqp = reinterpret_cast<const ubt_q8_1_blk*>(xq); ubt_q8_1_blk* q8p = reinterpret_cast<ubt_q8_1_blk*>(q8_out);
    if (b <= 8 && hc_mult == 4 && low_rank == 256) {
        dim3 g((unsigned)(n_embd >> 5)), bk(256);
        if (b == 1) { cuda_hc_up_fast256_q4_k<1><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 2) { cuda_hc_up_fast256_q4_k<2><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 3) { cuda_hc_up_fast256_q4_k<3><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 4) { cuda_hc_up_fast256_q4_k<4><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 5) { cuda_hc_up_fast256_q4_k<5><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 6) { cuda_hc_up_fast256_q4_k<6><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 7) { cuda_hc_up_fast256_q4_k<7><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        cuda_hc_up_fast256_q4_k<8><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
    }
    if (b <= 8 && hc_mult == 4 && low_rank == 64) {
        dim3 g((unsigned)(n_embd >> 5)), bk(256);
        if (b == 1) { cuda_hc_up_fast64_q4_k<1><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 2) { cuda_hc_up_fast64_q4_k<2><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 3) { cuda_hc_up_fast64_q4_k<3><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 4) { cuda_hc_up_fast64_q4_k<4><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 5) { cuda_hc_up_fast64_q4_k<5><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 6) { cuda_hc_up_fast64_q4_k<6><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        if (b == 7) { cuda_hc_up_fast64_q4_k<7><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0; }
        cuda_hc_up_fast64_q4_k<8><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
    }
    cuda_hc_up_collapse_q4_k<<<dim3((n_embd + 31) / 32, b), dim3(256), 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, low_rank, hc_mult, b, write_q8);
    return 0;
}

}

struct F16MultiPtrs16 {
    __half* p[16];
};

struct F16MultiConstPtrs16 {
    const __half* p[16];
};

__global__ void rad_llm_kv_store_f16_multi_k(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    F16MultiPtrs16 k_ptrs,
    F16MultiPtrs16 v_ptrs,
    const int* __restrict__ d_kv_pos,
    int b_cnt, int n_head_kv, int dh, int max_ctx
) {
    int kh = blockIdx.x;
    int t = blockIdx.y;
    if (kh >= n_head_kv || t >= b_cnt) return;
    int pos = d_kv_pos[t];
    if (pos < 0 || pos >= max_ctx) return;
    size_t in_off = ((size_t)t * (size_t)n_head_kv + (size_t)kh) * (size_t)dh;
    size_t dst_off = ((size_t)pos * (size_t)n_head_kv + (size_t)kh) * (size_t)dh;
    __half* kdst = k_ptrs.p[t] + dst_off;
    __half* vdst = v_ptrs.p[t] + dst_off;
    const float* ksrc = k_in + in_off;
    const float* vsrc = v_in + in_off;
    for (int d = threadIdx.x; d < dh; d += 32) {
        kdst[d] = __float2half(ksrc[d]);
        vdst[d] = __float2half(vsrc[d]);
    }
}

template <int DL>
__global__ void rad_llm_gqa_decode_f16_multi_k(
    const float* __restrict__ q,
    F16MultiConstPtrs16 k_ptrs,
    F16MultiConstPtrs16 v_ptrs,
    float* __restrict__ out,
    const int* __restrict__ d_kv_pos,
    int b_cnt, int n_head, int n_head_kv, int dh, int max_ctx,
    int swa_window, float softcap
) {
    int h = blockIdx.x;
    int u = blockIdx.y;
    if (h >= n_head || u >= b_cnt) return;
    int seq_len = d_kv_pos[u] + 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kh = h * n_head_kv / n_head;
    int start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const float LOG2E = 1.4426950408889634f;
    float q_sc = rsqrtf((float)dh) * (softcap > 0.0f ? 1.0f : LOG2E);
    const float* qh = q + ((size_t)u * (size_t)n_head + (size_t)h) * (size_t)dh;
    float qv[DL];
    float ov[DL];
#pragma unroll
    for (int i = 0; i < DL; ++i) {
        int d = lane * DL + i;
        qv[i] = (d < dh) ? (qh[d] * q_sc) : 0.0f;
        ov[i] = 0.0f;
    }
    const __half* kc = k_ptrs.p[u];
    const __half* vc = v_ptrs.p[u];
    float m_w = -1e30f;
    float l_w = 0.0f;
    for (int pos = start + wid; pos < seq_len; pos += 4) {
        size_t off = ((size_t)pos * (size_t)n_head_kv + (size_t)kh) * (size_t)dh + (size_t)(lane * DL);
        const __half2* kp2 = reinterpret_cast<const __half2*>(kc + off);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < DL; i += 2) {
            float2 kf = __half22float2(kp2[i >> 1]);
            dot = fmaf(qv[i], kf.x, fmaf(qv[i + 1], kf.y, dot));
        }
        dot = ubt_warp_sum(dot);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
        float eo = 1.0f;
        float ec = 1.0f;
        if (dot > m_w) {
            eo = (m_w > -1e29f) ? exp2f(m_w - dot) : 0.0f;
            l_w = fmaf(l_w, eo, 1.0f);
            m_w = dot;
        } else {
            ec = exp2f(dot - m_w);
            l_w += ec;
        }
        const __half2* vp2 = reinterpret_cast<const __half2*>(vc + off);
#pragma unroll
        for (int i = 0; i < DL; i += 2) {
            float2 vf = __half22float2(vp2[i >> 1]);
            ov[i] = fmaf(ov[i], eo, ec * vf.x);
            ov[i + 1] = fmaf(ov[i + 1], eo, ec * vf.y);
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
    for (int i = 0; i < DL; ++i) sm_o[wid][lane * DL + i] = ov[i];
    __syncthreads();
    if (wid == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = exp2f(sm_m[0] - mg);
        float w1 = exp2f(sm_m[1] - mg);
        float w2 = exp2f(sm_m[2] - mg);
        float w3 = exp2f(sm_m[3] - mg);
        float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float* oh = out + ((size_t)u * (size_t)n_head + (size_t)h) * (size_t)dh;
#pragma unroll
        for (int i = 0; i < DL; ++i) {
            int d = lane * DL + i;
            if (d < dh) {
                oh[d] = (sm_o[0][d] * w0 + sm_o[1][d] * w1 + sm_o[2][d] * w2 + sm_o[3][d] * w3) * inv;
            }
        }
    }
}

__global__ void rad_llm_gqa_decode_f16_multi_gqa8_k(
    const float* __restrict__ q,
    F16MultiConstPtrs16 k_ptrs,
    F16MultiConstPtrs16 v_ptrs,
    float* __restrict__ out,
    const int* __restrict__ d_kv_pos,
    int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int swa_window, float softcap
) {
    int kh = blockIdx.x;
    int u = blockIdx.y;
    int gqa = n_head / n_head_kv;
    if (kh >= n_head_kv || u >= b_cnt) return;
    int seq_len = d_kv_pos[u] + 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int h = kh * gqa + wid;
    int start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const float LOG2E = 1.4426950408889634f;
    float q_sc = 0.0625f * (softcap > 0.0f ? 1.0f : LOG2E);
    float qv[8], ov[8];
    const float* qh = q + ((size_t)u * (size_t)n_head + (size_t)h) * 256u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = (wid < gqa) ? (qh[lane * 8 + i] * q_sc) : 0.0f;
        ov[i] = 0.0f;
    }
    const __half* kc = k_ptrs.p[u];
    const __half* vc = v_ptrs.p[u];
    float m_w = -1e30f;
    float l_w = 0.0f;
    __shared__ __half sm_k[4][256];
    __shared__ __half sm_v[4][256];
    for (int p0 = start; p0 < seq_len; p0 += 4) {
        int np = min(4, seq_len - p0);
        int pi = tid >> 6;
        int d4 = (tid & 63) * 4;
        if (pi < np) {
            size_t off = ((size_t)(p0 + pi) * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)d4;
            *reinterpret_cast<uint2*>(&sm_k[pi][d4]) = *reinterpret_cast<const uint2*>(kc + off);
            *reinterpret_cast<uint2*>(&sm_v[pi][d4]) = *reinterpret_cast<const uint2*>(vc + off);
        }
        __syncthreads();
        if (wid < gqa) {
            for (int j = 0; j < np; ++j) {
                const __half2* kp2 = reinterpret_cast<const __half2*>(&sm_k[j][lane * 8]);
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    float2 kf = __half22float2(kp2[i >> 1]);
                    dot = fmaf(qv[i], kf.x, fmaf(qv[i + 1], kf.y, dot));
                }
                dot = ubt_warp_sum(dot);
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                float eo = 1.0f, ec = 1.0f;
                if (dot > m_w) {
                    eo = (m_w > -1e29f) ? exp2f(m_w - dot) : 0.0f;
                    l_w = fmaf(l_w, eo, 1.0f);
                    m_w = dot;
                } else {
                    ec = exp2f(dot - m_w);
                    l_w += ec;
                }
                const __half2* vp2 = reinterpret_cast<const __half2*>(&sm_v[j][lane * 8]);
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    float2 vf = __half22float2(vp2[i >> 1]);
                    ov[i] = fmaf(ov[i], eo, ec * vf.x);
                    ov[i + 1] = fmaf(ov[i + 1], eo, ec * vf.y);
                }
            }
        }
        __syncthreads();
    }
    if (wid < gqa) {
        float inv = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        float* oh = out + ((size_t)u * (size_t)n_head + (size_t)h) * 256u;
#pragma unroll
        for (int i = 0; i < 8; ++i) oh[lane * 8 + i] = ov[i] * inv;
    }
}

extern "C" {

int rad_llm_kv_store_f16_multi(void* s_v, const float* k_in, const float* v_in, uint16_t* const* k_ptrs, uint16_t* const* v_ptrs, const int* d_kv_pos, int b, int n_head_kv, int dh, int max_ctx) {
    if (b <= 0 || b > 256) return -1;
    cudaStream_t s = (cudaStream_t)s_v;
    size_t kv_stride = (size_t)n_head_kv * (size_t)dh;
    for (int u0 = 0; u0 < b; u0 += 16) {
        int cnt = (b - u0 > 16) ? 16 : (b - u0);
        F16MultiPtrs16 kp{}, vp{};
        for (int i = 0; i < cnt; ++i) { kp.p[i] = reinterpret_cast<__half*>(k_ptrs[u0 + i]); vp.p[i] = reinterpret_cast<__half*>(v_ptrs[u0 + i]); }
        rad_llm_kv_store_f16_multi_k<<<dim3(n_head_kv, cnt), 32, 0, s>>>(k_in + (size_t)u0 * kv_stride, v_in + (size_t)u0 * kv_stride, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh, max_ctx);
    }
    return 0;
}

int rad_llm_gqa_decode_f16_multi(void* s_v, const float* q, const uint16_t* const* k_ptrs, const uint16_t* const* v_ptrs, float* out, const int* d_kv_pos, int b, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    if (b <= 0 || b > 256 || (dh != 64 && dh != 128 && dh != 256)) return -1;
    cudaStream_t s = (cudaStream_t)s_v;
    int gqa = (n_head_kv > 0) ? (n_head / n_head_kv) : 1;
    size_t stride = (size_t)n_head * (size_t)dh;
    for (int u0 = 0; u0 < b; u0 += 16) {
        int cnt = (b - u0 > 16) ? 16 : (b - u0);
        F16MultiConstPtrs16 kp{}, vp{};
        for (int i = 0; i < cnt; ++i) { kp.p[i] = reinterpret_cast<const __half*>(k_ptrs[u0 + i]); vp.p[i] = reinterpret_cast<const __half*>(v_ptrs[u0 + i]); }
        const float* qu = q + (size_t)u0 * stride;
        float* ou = out + (size_t)u0 * stride;
        if (dh == 256 && gqa >= 2 && gqa <= 8 && gqa * n_head_kv == n_head) {
            rad_llm_gqa_decode_f16_multi_gqa8_k<<<dim3(n_head_kv, cnt), 256, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, max_ctx, swa_window, softcap);
            continue;
        }
        dim3 g(n_head, cnt);
        if (dh == 64) rad_llm_gqa_decode_f16_multi_k<2><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
        else if (dh == 128) rad_llm_gqa_decode_f16_multi_k<4><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
        else rad_llm_gqa_decode_f16_multi_k<8><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
    }
    return 0;
}

}
