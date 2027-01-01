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

static __device__ __forceinline__ float4 ubt_load4_f16(const float* base, size_t elem_off, int lane) {
    const uint2* p = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(base) + elem_off);
    uint2 v = p[lane];
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    float2 f0 = __half22float2(h[0]);
    float2 f1 = __half22float2(h[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

static __device__ __forceinline__ void ubt_store4_f16(float* base, size_t elem_off, int lane, float4 v) {
    uint2 u;
    __half2* h = reinterpret_cast<__half2*>(&u);
    h[0] = __float22half2_rn(make_float2(v.x, v.y));
    h[1] = __float22half2_rn(make_float2(v.z, v.w));
    reinterpret_cast<uint2*>(reinterpret_cast<__half*>(base) + elem_off)[lane] = u;
}

static inline int rocm_gdn_state_f16_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* ev = getenv("RAD_GDN_STATE_F16");
        v = (ev && ev[0] == '0') ? 0 : 1;
    }
    return v;
}

extern "C" int rad_rocm_gdn_state_f16_flag() {
    return rocm_gdn_state_f16_enabled();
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
    __shared__ float w_sp[128];
    __shared__ float sm_inv_l;
    size_t base = ((size_t)t * n_head + h) * (size_t)n_splits;
    if (tid == 0) {
        float m_max = -1e30f;
        for (int sp = 0; sp < n_splits; ++sp) {
            float ms = sk_m[base + sp];
            if (ms > m_max) m_max = ms;
        }
        float l_sum = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            float ls = sk_l[base + sp];
            float w = (ls > 0.0f) ? exp2f(sk_m[base + sp] - m_max) : 0.0f;
            w_sp[sp] = w;
            l_sum += ls * w;
        }
        sm_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    __syncthreads();
    float inv_l = sm_inv_l;
    float* oh = out + ((size_t)t * n_head + h) * (size_t)dh;
    for (int d = tid; d < dh; d += blockDim.x) {
        float acc = 0.0f;
        for (int sp = 0; sp < n_splits; ++sp) {
            float w = w_sp[sp];
            if (w > 0.0f) acc = fmaf(w, sk_o[(base + sp) * (size_t)dh + d], acc);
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

static __device__ __forceinline__ void ubt_store_q8_1_lane8(void* out_q8_v, size_t blk_idx, float4 v, int lane) {
    int grp_lane = lane & 7;
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    int qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor(qsum, 1, 32);
    qsum += __shfl_xor(qsum, 2, 32);
    qsum += __shfl_xor(qsum, 4, 32);
    int32_t pk = (int32_t)(((uint32_t)(uint8_t)(int8_t)q0) | (((uint32_t)(uint8_t)(int8_t)q1) << 8) | (((uint32_t)(uint8_t)(int8_t)q2) << 16) | (((uint32_t)(uint8_t)(int8_t)q3) << 24));
    int32_t* dst = reinterpret_cast<int32_t*>(out_q8_v) + blk_idx * 10u;
    if (grp_lane == 0) {
        dst[0] = __float_as_int(d);
        dst[1] = qsum;
    }
    dst[2 + grp_lane] = pk;
}

extern "C" __global__ void rad_llm_gdn_recur_norm_gate_tree_128_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    const float* __restrict__ ssm_state,
    float* __restrict__ tree_ssm,
    const int* __restrict__ d_tree_parent,
    float* __restrict__ out,
    void* __restrict__ out_q8,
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
    for (int j = 1; j < b_cnt; ++j) {
        int p = d_tree_parent[j];
        if (p >= 0 && j != p + 1) need_store |= (1ULL << (uint32_t)p);
    }

    __shared__ float4 sm_q[16][32];
    __shared__ float4 sm_k[16][32];
    __shared__ float sm_y[16][128];
    __shared__ float sm_sc[16][2];

    float4 wv_norm = reinterpret_cast<const float4*>(ssm_norm)[lane];
    float4 sr[8];
    int last_t = -2;
    for (int t0 = 0; t0 < b_cnt; t0 += 16) {
        int tb = min(16, b_cnt - t0);
        if (sg < tb) {
            int t = t0 + sg;
            const float* qt = qkv_conv + (size_t)t * conv_dim;
            float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
            float qq = ubt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            float inv_q = rsqrtf(qq + aeps) * q_scale;
            sm_q[sg][lane] = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float kk = ubt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float inv_k = rsqrtf(kk + aeps);
            sm_k[sg][lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
            if (lane == 0) {
                float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
                sm_sc[sg][0] = __expf(sa * sp);
                sm_sc[sg][1] = 1.0f / (1.0f + __expf(-beta[(size_t)t * n_v_heads + hv]));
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
                    for (int i = 0; i < 8; ++i) sr[i] = ubt_load4_f16(src_b, p_off + h_off + (size_t)(row0 + i) * 128u, lane);
                } else {
                    const float* src = (par < 0) ? ssm_state : (tree_ssm + (size_t)par * layer_elems);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const float4*>(src + h_off + (size_t)(row0 + i) * 128u)[lane];
                }
            }
            float4 qv = sm_q[ti][lane], kv = sm_k[ti][lane];
            float decay = sm_sc[ti][0], bv = sm_sc[ti][1];
            const float* vh = qkv_conv + (size_t)t * conv_dim + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0;
            float4 vh0 = reinterpret_cast<const float4*>(vh)[0], vh1 = reinterpret_cast<const float4*>(vh)[1];
            float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
            float yv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sr[i].x *= decay; sr[i].y *= decay; sr[i].z *= decay; sr[i].w *= decay;
                float km = ubt_warp_sum(sr[i].x * kv.x + sr[i].y * kv.y + sr[i].z * kv.z + sr[i].w * kv.w);
                float di = (v_arr[i] - km) * bv;
                sr[i].x = fmaf(kv.x, di, sr[i].x); sr[i].y = fmaf(kv.y, di, sr[i].y);
                sr[i].z = fmaf(kv.z, di, sr[i].z); sr[i].w = fmaf(kv.w, di, sr[i].w);
                yv[i] = ubt_warp_sum(sr[i].x * qv.x + sr[i].y * qv.y + sr[i].z * qv.z + sr[i].w * qv.w);
            }
            if (lane == 0) {
                reinterpret_cast<float4*>(sm_y[ti] + row0)[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
                reinterpret_cast<float4*>(sm_y[ti] + row0)[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
            }
            if (((need_store >> (uint32_t)t) & 1ULL) != 0ULL) {
                if (state_f16) {
                    size_t p_off = (size_t)t * layer_elems;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) ubt_store4_f16(tree_ssm, p_off + h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
                } else {
                    float* dst = tree_ssm + (size_t)t * layer_elems;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(dst + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i];
                }
            }
            last_t = t;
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
            float4 ov = make_float4(
                yo.x * inv * wv_norm.x * gx, yo.y * inv * wv_norm.y * gy,
                yo.z * inv * wv_norm.z * gz, yo.w * inv * wv_norm.w * gw);
            if (out_q8) {
                size_t blk_idx = ((size_t)t * (size_t)n_v_heads + (size_t)hv) * 4u + (size_t)(lane >> 3);
                ubt_store_q8_1_lane8(out_q8, blk_idx, ov, lane);
            } else {
                reinterpret_cast<float4*>(out + base)[lane] = ov;
            }
        }
        if (t0 + 16 < b_cnt) __syncthreads();
    }
}

struct UbtGdnMultiPtrs16 {
    float* p[16];
};

extern "C" __global__ void rad_llm_gdn_recur_norm_gate_b1_128_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int n_k_heads, int n_v_heads, float eps, int state_f16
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
    float aeps = fabsf(eps);
    int use_sig = (eps < 0.0f) ? 1 : 0;

    __shared__ float4 sm_q[32];
    __shared__ float4 sm_k[32];
    __shared__ float sm_y[128];
    __shared__ float sm_sc[2];

    if (sg == 0) {
        float4 qv = reinterpret_cast<const float4*>(qkv_conv + (size_t)hk * 128u)[lane];
        float qq = ubt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        float inv_q = rsqrtf(qq + aeps) * 0.08838834764831845f;
        sm_q[lane] = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
        if (lane == 0) {
            float a_in = alpha[hv] + ssm_dt[hv];
            float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
            sm_sc[0] = expf(ssm_a[hv] * sp);
            sm_sc[1] = 1.0f / (1.0f + expf(-beta[hv]));
        }
    } else if (sg == 1) {
        float4 kv = reinterpret_cast<const float4*>(qkv_conv + (size_t)q_dim + (size_t)hk * 128u)[lane];
        float kk = ubt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        float inv_k = rsqrtf(kk + aeps);
        sm_k[lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
    }
    __syncthreads();

    float4 qv = sm_q[lane];
    float4 kv = sm_k[lane];
    float decay = sm_sc[0];
    float bv = sm_sc[1];
    const float* vh = qkv_conv + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0;
    float4 vh0 = reinterpret_cast<const float4*>(vh)[0];
    float4 vh1 = reinterpret_cast<const float4*>(vh)[1];
    float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
    size_t h_off = (size_t)hv * 16384u;
    float yv[8];
    float4 sr_cur = state_f16 ? ubt_load4_f16(ssm_state, h_off + (size_t)row0 * 128u, lane) : reinterpret_cast<float4*>(ssm_state + h_off + (size_t)row0 * 128u)[lane];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        size_t e_off = h_off + (size_t)(row0 + i) * 128u;
        float4 sr_nxt = sr_cur;
        if (i + 1 < 8) {
            size_t n_off = h_off + (size_t)(row0 + i + 1) * 128u;
            sr_nxt = state_f16 ? ubt_load4_f16(ssm_state, n_off, lane) : reinterpret_cast<float4*>(ssm_state + n_off)[lane];
        }
        float4 sr = sr_cur;
        sr.x *= decay; sr.y *= decay; sr.z *= decay; sr.w *= decay;
        float km = ubt_warp_sum(sr.x * kv.x + sr.y * kv.y + sr.z * kv.z + sr.w * kv.w);
        float di = (v_arr[i] - km) * bv;
        sr.x = fmaf(kv.x, di, sr.x);
        sr.y = fmaf(kv.y, di, sr.y);
        sr.z = fmaf(kv.z, di, sr.z);
        sr.w = fmaf(kv.w, di, sr.w);
        if (state_f16) ubt_store4_f16(ssm_state, e_off, lane, sr);
        else reinterpret_cast<float4*>(ssm_state + e_off)[lane] = sr;
        yv[i] = ubt_warp_sum(sr.x * qv.x + sr.y * qv.y + sr.z * qv.z + sr.w * qv.w);
        sr_cur = sr_nxt;
    }
    if (lane == 0) {
        reinterpret_cast<float4*>(sm_y + row0)[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
        reinterpret_cast<float4*>(sm_y + row0)[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
    }
    __syncthreads();

    if (sg == 0) {
        size_t base = (size_t)hv * 128u;
        float4 yo = reinterpret_cast<const float4*>(sm_y)[lane];
        float ss = ubt_warp_sum(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const float4*>(z + base)[lane];
        float4 wv = reinterpret_cast<const float4*>(ssm_norm)[lane];
        float gx = use_sig ? (1.0f / (1.0f + __expf(-zv.x))) : (zv.x / (1.0f + __expf(-zv.x)));
        float gy = use_sig ? (1.0f / (1.0f + __expf(-zv.y))) : (zv.y / (1.0f + __expf(-zv.y)));
        float gz = use_sig ? (1.0f / (1.0f + __expf(-zv.z))) : (zv.z / (1.0f + __expf(-zv.z)));
        float gw = use_sig ? (1.0f / (1.0f + __expf(-zv.w))) : (zv.w / (1.0f + __expf(-zv.w)));
        reinterpret_cast<float4*>(out + base)[lane] = make_float4(
            yo.x * inv * wv.x * gx,
            yo.y * inv * wv.y * gy,
            yo.z * inv * wv.z * gz,
            yo.w * inv * wv.w * gw);
    }
}

extern "C" __global__ void rad_llm_gdn_recur_norm_gate_multi_128_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    UbtGdnMultiPtrs16 ssm_ptrs,
    float* __restrict__ out,
    int n_k_heads, int n_v_heads, int b_cnt, float eps, int state_f16
) {
    int hv = blockIdx.x;
    int u = blockIdx.y;
    if (hv >= n_v_heads || u >= b_cnt) return;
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
    int use_sig = (eps < 0.0f) ? 1 : 0;

    __shared__ float4 sm_q[32];
    __shared__ float4 sm_k[32];
    __shared__ float sm_y[128];
    __shared__ float sm_sc[2];

    const float* qt = qkv_conv + (size_t)u * conv_dim;
    if (sg == 0) {
        float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
        float qq = ubt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        float inv_q = rsqrtf(qq + aeps) * 0.08838834764831845f;
        sm_q[lane] = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
        if (lane == 0) {
            float a_in = alpha[(size_t)u * n_v_heads + hv] + ssm_dt[hv];
            float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
            sm_sc[0] = expf(ssm_a[hv] * sp);
            sm_sc[1] = 1.0f / (1.0f + expf(-beta[(size_t)u * n_v_heads + hv]));
        }
    } else if (sg == 1) {
        float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
        float kk = ubt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        float inv_k = rsqrtf(kk + aeps);
        sm_k[lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
    }
    __syncthreads();

    float4 qv = sm_q[lane];
    float4 kv = sm_k[lane];
    float decay = sm_sc[0];
    float bv = sm_sc[1];
    const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0;
    float4 vh0 = reinterpret_cast<const float4*>(vh)[0];
    float4 vh1 = reinterpret_cast<const float4*>(vh)[1];
    float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
    float* ssm_state = ssm_ptrs.p[u];
    size_t h_off = (size_t)hv * 16384u;
    float yv[8];
    float4 sr_cur = state_f16 ? ubt_load4_f16(ssm_state, h_off + (size_t)row0 * 128u, lane) : reinterpret_cast<float4*>(ssm_state + h_off + (size_t)row0 * 128u)[lane];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        size_t e_off = h_off + (size_t)(row0 + i) * 128u;
        float4 sr_nxt = sr_cur;
        if (i + 1 < 8) {
            size_t n_off = h_off + (size_t)(row0 + i + 1) * 128u;
            sr_nxt = state_f16 ? ubt_load4_f16(ssm_state, n_off, lane) : reinterpret_cast<float4*>(ssm_state + n_off)[lane];
        }
        float4 sr = sr_cur;
        sr.x *= decay; sr.y *= decay; sr.z *= decay; sr.w *= decay;
        float km = ubt_warp_sum(sr.x * kv.x + sr.y * kv.y + sr.z * kv.z + sr.w * kv.w);
        float di = (v_arr[i] - km) * bv;
        sr.x = fmaf(kv.x, di, sr.x);
        sr.y = fmaf(kv.y, di, sr.y);
        sr.z = fmaf(kv.z, di, sr.z);
        sr.w = fmaf(kv.w, di, sr.w);
        if (state_f16) ubt_store4_f16(ssm_state, e_off, lane, sr);
        else reinterpret_cast<float4*>(ssm_state + e_off)[lane] = sr;
        yv[i] = ubt_warp_sum(sr.x * qv.x + sr.y * qv.y + sr.z * qv.z + sr.w * qv.w);
        sr_cur = sr_nxt;
    }
    if (lane == 0) {
        reinterpret_cast<float4*>(sm_y + row0)[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
        reinterpret_cast<float4*>(sm_y + row0)[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
    }
    __syncthreads();

    if (sg == 0) {
        size_t base = ((size_t)u * n_v_heads + hv) * 128u;
        float4 yo = reinterpret_cast<const float4*>(sm_y)[lane];
        float ss = ubt_warp_sum(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const float4*>(z + base)[lane];
        float4 wv = reinterpret_cast<const float4*>(ssm_norm)[lane];
        float gx = use_sig ? (1.0f / (1.0f + __expf(-zv.x))) : (zv.x / (1.0f + __expf(-zv.x)));
        float gy = use_sig ? (1.0f / (1.0f + __expf(-zv.y))) : (zv.y / (1.0f + __expf(-zv.y)));
        float gz = use_sig ? (1.0f / (1.0f + __expf(-zv.z))) : (zv.z / (1.0f + __expf(-zv.z)));
        float gw = use_sig ? (1.0f / (1.0f + __expf(-zv.w))) : (zv.w / (1.0f + __expf(-zv.w)));
        reinterpret_cast<float4*>(out + base)[lane] = make_float4(
            yo.x * inv * wv.x * gx,
            yo.y * inv * wv.y * gy,
            yo.z * inv * wv.z * gz,
            yo.w * inv * wv.w * gw);
    }
}

extern "C" int rad_rocm_gdn_recur_norm_gate_b1_128(
    hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* ssm_state, float* out,
    int n_k_heads, int n_v_heads, float eps
) {
    int sf16 = rocm_gdn_state_f16_enabled();
    rad_llm_gdn_recur_norm_gate_b1_128_k<<<dim3(n_v_heads), dim3(512), 0, s>>>(
        qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, out, n_k_heads, n_v_heads, eps, sf16);
    return 1;
}

extern "C" int rad_rocm_gdn_recur_norm_gate_multi_128(
    hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* const* ssm_ptrs, float* out,
    int n_k_heads, int n_v_heads, int b, float eps
) {
    int sf16 = rocm_gdn_state_f16_enabled();
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int conv_dim = nk * 256 + n_v_heads * 128;
    int v_dim = n_v_heads * 128;
    int off = 0;
    while (off < b) {
        int cnt = (b - off > 16) ? 16 : (b - off);
        UbtGdnMultiPtrs16 mp{};
        for (int i = 0; i < cnt; ++i) mp.p[i] = ssm_ptrs[off + i];
        rad_llm_gdn_recur_norm_gate_multi_128_k<<<dim3(n_v_heads, cnt), dim3(512), 0, s>>>(
            qkv_conv + (size_t)off * conv_dim, z + (size_t)off * v_dim,
            alpha + (size_t)off * n_v_heads, beta + (size_t)off * n_v_heads,
            ssm_a, ssm_dt, ssm_norm, mp, out + (size_t)off * v_dim,
            n_k_heads, n_v_heads, cnt, eps, sf16);
        off += cnt;
    }
    return 1;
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
    float4 sr0 = state_f16 ? ubt_load4_f16(ssm_state, h_off + (size_t)row0 * head_dim, lane) : reinterpret_cast<float4*>(ssm_state + h_off + (size_t)row0 * head_dim)[lane];
    float4 sr1 = state_f16 ? ubt_load4_f16(ssm_state, h_off + (size_t)r1 * head_dim, lane) : reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r1 * head_dim)[lane];
    float4 sr2 = state_f16 ? ubt_load4_f16(ssm_state, h_off + (size_t)r2 * head_dim, lane) : reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r2 * head_dim)[lane];
    float4 sr3 = state_f16 ? ubt_load4_f16(ssm_state, h_off + (size_t)r3 * head_dim, lane) : reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r3 * head_dim)[lane];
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
    if (state_f16) {
        ubt_store4_f16(ssm_state, h_off + (size_t)row0 * head_dim, lane, sr0);
        if (row0 + 1 < head_dim) ubt_store4_f16(ssm_state, h_off + (size_t)r1 * head_dim, lane, sr1);
        if (row0 + 2 < head_dim) ubt_store4_f16(ssm_state, h_off + (size_t)r2 * head_dim, lane, sr2);
        if (row0 + 3 < head_dim) ubt_store4_f16(ssm_state, h_off + (size_t)r3 * head_dim, lane, sr3);
    } else {
        reinterpret_cast<float4*>(ssm_state + h_off + (size_t)row0 * head_dim)[lane] = sr0;
        if (row0 + 1 < head_dim) reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r1 * head_dim)[lane] = sr1;
        if (row0 + 2 < head_dim) reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r2 * head_dim)[lane] = sr2;
        if (row0 + 3 < head_dim) reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r3 * head_dim)[lane] = sr3;
    }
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
    __shared__ float4 sm_k[32];
    __shared__ float sm_sc[2];
    float4 sr[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        size_t off = h_off + (size_t)(row0 + i) * 128u;
        sr[i] = state_f16 ? ubt_load4_f16(ssm_state, off, lane) : reinterpret_cast<float4*>(ssm_state + off)[lane];
    }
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
    for (int i = 0; i < 8; ++i) {
        size_t off = h_off + (size_t)(row0 + i) * 128u;
        if (state_f16) ubt_store4_f16(ssm_state, off, lane, sr[i]);
        else reinterpret_cast<float4*>(ssm_state + off)[lane] = sr[i];
    }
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

extern "C" void rad_rocm_prealloc_dpos_splitk(hipStream_t s);
extern "C" int rad_rocm_gqa_tree_splitk_dh256_wmma(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, float* sk_m, float* sk_l, float* sk_o,
    const int* d_pos0, int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int n_splits
);
extern "C" int rad_rocm_gqa_prefill_dh256_wmma256(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const int* d_mask, float* out, int pos0, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int use_mask
);
extern "C" int rad_rocm_gqa_prefill_dh256_fast(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const int* d_mask, float* out, int pos0, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int use_mask
);
extern "C" int rad_rocm_gqa_tree_splitk_dh256_fast(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, float* sk_m, float* sk_l, float* sk_o, float* out,
    const int* d_pos0, int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int n_splits
);
extern "C" int rad_rocm_gqa_tree_splitk_dh128_fast(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, float* sk_m, float* sk_l, float* sk_o, float* out,
    const int* d_pos0, int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int n_splits
);

extern "C" int rad_llm_gqa_prefill_dh256(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    const int* d_attn_mask, float* out, int pos0, int b, int n_head, int n_head_kv,
    int swa_window, float softcap, int use_mask
) {
    rad_rocm_prealloc_dpos_splitk(s);
    if (g_ubt_sk_cap_ml < 65536u || !g_ubt_sk_m) {
        ensure_ubt_splitk(65536u, 65536u * 256u);
    }
    if (b >= 16 && n_head_kv > 0 && (n_head % n_head_kv) == 0) {
        int gqa = n_head / n_head_kv;
        if (gqa == 2 || gqa == 4 || gqa == 8) {
            return rad_rocm_gqa_prefill_dh256_fast(
                s, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
                d_attn_mask, out, pos0, b, n_head, n_head_kv, swa_window, softcap, use_mask
            );
        }
        return rad_rocm_gqa_prefill_dh256_wmma256(
            s, q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
            d_attn_mask, out, pos0, b, n_head, n_head_kv, swa_window, softcap, use_mask
        );
    }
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
    if (dh == 256 && b >= 2 && span >= 256 && (n_head % n_head_kv) == 0) {
        int n_qblk = (gqa * b + 63) / 64;
        int n_splits = (span >= 32768 && b <= 8 && n_head_kv * n_qblk <= 16) ? 256
            : ((span >= 8192 && n_head_kv * n_qblk <= 16) ? 128
            : ((span >= 2048 && n_head_kv * n_qblk <= 16) ? 64
            : ((span >= 512 && n_head_kv * n_qblk <= 16) ? 16 : 8)));
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        ensure_ubt_splitk(need_ml, need_ml * 256u);
        rad_rocm_gqa_tree_splitk_dh256_fast(
            s, q, (const __half*)kc, (const __half*)vc, d_tree_anc,
            g_ubt_sk_m, g_ubt_sk_l, g_ubt_sk_o, out, nullptr, pos0, b, n_head, n_head_kv,
            swa_window, softcap, n_splits
        );
        return 0;
    }
    if (span >= 256 && n_head_kv * ny < 96 && dh <= 256) {
        int n_splits = (span >= 16384 && n_head_kv * ny <= 32) ? 64 : ((span >= 4096 && n_head_kv * ny <= 32) ? 32 : ((span >= 1024 && n_head_kv * ny <= 32) ? 16 : 8));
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
    bool want_q8 = (dh == -128 || dh == -256);
    int adh = want_q8 ? -dh : dh;
    if (adh <= 0) return 1;
    int gqa = n_head / n_head_kv;
    int ny = (gqa * b + 7) / 8;
    int max_span = (swa_window > 0 && max_ctx > swa_window) ? swa_window : max_ctx;
    if (adh == 256 && b >= 2 && max_span >= 256 && (n_head % n_head_kv) == 0) {
        int n_qblk = (gqa * b + 63) / 64;
        int n_splits = (max_span >= 32768 && b <= 8 && n_head_kv * n_qblk <= 16) ? 256
            : ((max_span >= 8192 && n_head_kv * n_qblk <= 16) ? 128
            : ((max_span >= 2048 && n_head_kv * n_qblk <= 16) ? 64
            : ((n_head_kv * n_qblk <= 16) ? 16 : 8)));
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        size_t need_o = need_ml * 256u;
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        bool capturing = (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone);
        if (!capturing) {
            ensure_ubt_splitk(need_ml, need_o);
        }
        if (g_ubt_sk_cap_ml >= need_ml && g_ubt_sk_cap_o >= need_o && g_ubt_sk_m && g_ubt_sk_l && g_ubt_sk_o) {
            rad_rocm_gqa_tree_splitk_dh256_fast(
                s, q, (const __half*)kc, (const __half*)vc, d_tree_anc,
                g_ubt_sk_m, g_ubt_sk_l, g_ubt_sk_o, out, d_pos0, 0, b, n_head, n_head_kv,
                swa_window, softcap, want_q8 ? -n_splits : n_splits
            );
            return 0;
        }
    }
    if (adh == 128 && b >= 2 && max_span >= 256 && (n_head % n_head_kv) == 0) {
        int n_qblk = (gqa * b + 63) / 64;
        int n_splits = (max_span >= 16384 && n_head_kv * n_qblk <= 32) ? 128
            : ((max_span >= 4096 && n_head_kv * n_qblk <= 32) ? 64
            : ((max_span >= 1024 && n_head_kv * n_qblk <= 32) ? 32
            : ((n_head_kv * n_qblk >= 8) ? 8 : 16)));
        size_t need_ml = (size_t)b * (size_t)n_head * (size_t)n_splits;
        size_t need_o = need_ml * 128u;
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        bool capturing = (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone);
        if (!capturing) {
            ensure_ubt_splitk(need_ml, need_o);
        }
        if (g_ubt_sk_cap_ml >= need_ml && g_ubt_sk_cap_o >= need_o && g_ubt_sk_m && g_ubt_sk_l && g_ubt_sk_o) {
            rad_rocm_gqa_tree_splitk_dh128_fast(
                s, q, (const __half*)kc, (const __half*)vc, d_tree_anc,
                g_ubt_sk_m, g_ubt_sk_l, g_ubt_sk_o, out, d_pos0, 0, b, n_head, n_head_kv,
                swa_window, softcap, want_q8 ? -n_splits : n_splits
            );
            return 0;
        }
    }
    if (want_q8) return 1;
    dh = adh;
    if (max_span >= 256 && n_head_kv * ny <= 256 && dh <= 256) {
        int n_splits = (max_span >= 16384 && n_head_kv * ny <= 32) ? 64 : ((max_span >= 4096 && n_head_kv * ny <= 64) ? 32 : ((n_head_kv * ny <= 64) ? 16 : 8));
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

void rad_rocm_invalidate_xi8(const void* xq);

extern "C" __global__ void rad_llm_gdn_conv_silu_tree_roll_k(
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

extern "C" __global__ void rad_llm_gdn_recur_norm_gate_tree_roll_128_k(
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
    void* __restrict__ out_q8,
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
        for (int i = 0; i < 8; ++i) sr[i] = ubt_load4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane);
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
                        a0 += __shfl_xor(a0, sh, 32); a1 += __shfl_xor(a1, sh, 32);
                        a2 += __shfl_xor(a2, sh, 32); a3 += __shfl_xor(a3, sh, 32);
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
            for (int i = 0; i < 8; ++i) ubt_store4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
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
                    for (int i = 0; i < 8; ++i) sr[i] = ubt_load4_f16(src_b, p_off + h_off + (size_t)(row0 + i) * 128u, lane);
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
                    a0 += __shfl_xor(a0, sh, 32); a1 += __shfl_xor(a1, sh, 32);
                    a2 += __shfl_xor(a2, sh, 32); a3 += __shfl_xor(a3, sh, 32);
                    b0 += __shfl_xor(b0, sh, 32); b1 += __shfl_xor(b1, sh, 32);
                    b2 += __shfl_xor(b2, sh, 32); b3 += __shfl_xor(b3, sh, 32);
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
                        for (int i = 0; i < 8; ++i) ubt_store4_f16(tree_ssm, p_off + h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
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
            float4 ov = make_float4(
                yo.x * inv * wv_norm.x * gx, yo.y * inv * wv_norm.y * gy,
                yo.z * inv * wv_norm.z * gz, yo.w * inv * wv_norm.w * gw);
            if (out_q8) {
                size_t blk_idx = ((size_t)t * (size_t)n_v_heads + (size_t)hv) * 4u + (size_t)(lane >> 3);
                ubt_store_q8_1_lane8(out_q8, blk_idx, ov, lane);
            } else {
                reinterpret_cast<float4*>(out + base)[lane] = ov;
            }
        }
    }
}

extern "C" __global__ void rad_llm_gdn_conv_silu_tree_roll_f4_k(
    const float* __restrict__ prev_qkv_raw,
    const int* __restrict__ d_prev_path,
    const int* __restrict__ d_prev_nacc,
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    const int* __restrict__ d_tree_parent,
    float* __restrict__ qkv_out,
    int conv_dim4, int b_cnt
) {
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= conv_dim4) return;
    float4* cs4 = reinterpret_cast<float4*>(conv_state);
    const float4* pq4 = reinterpret_cast<const float4*>(prev_qkv_raw);
    const float4* q4 = reinterpret_cast<const float4*>(qkv);
    float4* qo4 = reinterpret_cast<float4*>(qkv_out);
    float4 h0 = cs4[(size_t)0 * conv_dim4 + c4];
    float4 h1 = cs4[(size_t)1 * conv_dim4 + c4];
    float4 h2 = cs4[(size_t)2 * conv_dim4 + c4];
    int p_acc = (prev_qkv_raw && d_prev_nacc) ? d_prev_nacc[0] : 0;
    if (p_acc > 0) {
        for (int k = 0; k < p_acc; ++k) {
            int pid = d_prev_path ? d_prev_path[k] : k;
            float4 x = pq4[(size_t)pid * conv_dim4 + c4];
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
        cs4[(size_t)0 * conv_dim4 + c4] = h0;
        cs4[(size_t)1 * conv_dim4 + c4] = h1;
        cs4[(size_t)2 * conv_dim4 + c4] = h2;
    }
    const float4* cw4 = reinterpret_cast<const float4*>(conv_w) + (size_t)c4 * 4u;
    float4 w0v = cw4[0], w1v = cw4[1], w2v = cw4[2], w3v = cw4[3];
    for (int t = 0; t < b_cnt; ++t) {
        int p1 = d_tree_parent[t];
        int p2 = (p1 >= 0) ? d_tree_parent[p1] : (p1 - 1);
        int p3 = (p2 >= 0) ? d_tree_parent[p2] : (p2 - 1);
        float4 x3 = q4[(size_t)t * conv_dim4 + c4];
        float4 x2 = (p1 >= 0) ? q4[(size_t)p1 * conv_dim4 + c4] : h2;
        float4 x1 = (p2 >= 0) ? q4[(size_t)p2 * conv_dim4 + c4] : ((p2 == -1) ? h2 : h1);
        float4 x0 = (p3 >= 0) ? q4[(size_t)p3 * conv_dim4 + c4] : ((p3 == -1) ? h2 : ((p3 == -2) ? h1 : h0));
        float a0 = fmaf(x0.x, w0v.x, fmaf(x1.x, w0v.y, fmaf(x2.x, w0v.z, x3.x * w0v.w)));
        float a1 = fmaf(x0.y, w1v.x, fmaf(x1.y, w1v.y, fmaf(x2.y, w1v.z, x3.y * w1v.w)));
        float a2 = fmaf(x0.z, w2v.x, fmaf(x1.z, w2v.y, fmaf(x2.z, w2v.z, x3.z * w2v.w)));
        float a3 = fmaf(x0.w, w3v.x, fmaf(x1.w, w3v.y, fmaf(x2.w, w3v.z, x3.w * w3v.w)));
        qo4[(size_t)t * conv_dim4 + c4] = make_float4(
            a0 / (1.0f + __expf(-a0)),
            a1 / (1.0f + __expf(-a1)),
            a2 / (1.0f + __expf(-a2)),
            a3 / (1.0f + __expf(-a3))
        );
    }
}

static float* g_gdn_y_tmp = nullptr;
static size_t g_gdn_y_tmp_cap = 0;

static void ensure_gdn_y_tmp(size_t need) {
    if (need <= g_gdn_y_tmp_cap && g_gdn_y_tmp) return;
    if (g_gdn_y_tmp) (void)hipFree(g_gdn_y_tmp);
    size_t alloc = need < (1ULL << 20) ? (1ULL << 20) : need;
    if (hipMalloc(&g_gdn_y_tmp, alloc * sizeof(float)) == hipSuccess) {
        g_gdn_y_tmp_cap = alloc;
    } else {
        g_gdn_y_tmp = nullptr;
        g_gdn_y_tmp_cap = 0;
    }
}

extern "C++" {
template <int SPLIT_Y>
__global__ void rad_llm_gdn_recur_tree_roll_128_sy_k(
    const float* __restrict__ prev_qkv_conv,
    const float* __restrict__ prev_alpha,
    const float* __restrict__ prev_beta,
    const int* __restrict__ d_prev_path,
    const int* __restrict__ d_prev_nacc,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    float* __restrict__ ssm_state,
    float* __restrict__ tree_ssm,
    const int* __restrict__ d_tree_parent,
    float* __restrict__ y_tmp,
    int n_k_heads, int n_v_heads, int b_cnt, float eps, int state_f16
) {
    constexpr int N_WARPS = 16 / SPLIT_Y;
    constexpr int ROWS_PER_BLK = 128 / SPLIT_Y;
    int hv = blockIdx.x;
    int by = blockIdx.y;
    if (hv >= n_v_heads) return;
    int tid = threadIdx.x;
    int sg = tid >> 5;
    int lane = tid & 31;
    int row0 = by * ROWS_PER_BLK + sg * 8;
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * 128;
    int v_dim = n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = 0.08838834764831845f;
    float aeps = fabsf(eps);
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
    __shared__ float sm_sc[16][3];

    float4 sr[8];
    if (state_f16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = ubt_load4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane];
    }

    int p_acc = (prev_qkv_conv && d_prev_nacc) ? d_prev_nacc[0] : 0;
    if (p_acc > 0) {
        for (int p0 = 0; p0 < p_acc; p0 += 16) {
            int pb = min(16, p_acc - p0);
            for (int sgi = sg; sgi < pb; sgi += N_WARPS) {
                int pid = d_prev_path ? d_prev_path[p0 + sgi] : (p0 + sgi);
                const float* qt = prev_qkv_conv + (size_t)pid * conv_dim;
                float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
                float kk = ubt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
                float inv_k = rsqrtf(kk + aeps);
                sm_k[sgi][lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
                if (lane == 0) {
                    float a_in = prev_alpha[(size_t)pid * n_v_heads + hv] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
                    sm_sc[sgi][0] = __expf(sa * sp);
                    sm_sc[sgi][1] = 1.0f / (1.0f + __expf(-prev_beta[(size_t)pid * n_v_heads + hv]));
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
                        a0 += __shfl_xor(a0, sh, 32); a1 += __shfl_xor(a1, sh, 32);
                        a2 += __shfl_xor(a2, sh, 32); a3 += __shfl_xor(a3, sh, 32);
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
            for (int i = 0; i < 8; ++i) ubt_store4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i];
        }
    }

    int last_t = -1;
    for (int t0 = 0; t0 < b_cnt; t0 += 16) {
        int tb = min(16, b_cnt - t0);
        if (p_acc > 0 || t0 > 0) __syncthreads();
        for (int sgi = sg; sgi < tb; sgi += N_WARPS) {
            int t = t0 + sgi;
            const float* qt = qkv_conv + (size_t)t * conv_dim;
            float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
            float qq = ubt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            float inv_q = rsqrtf(qq + aeps) * q_scale;
            float4 qn = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
            sm_q[sgi][lane] = qn;
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float kk = ubt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float inv_k = rsqrtf(kk + aeps);
            float4 kn = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
            sm_k[sgi][lane] = kn;
            float kq = ubt_warp_sum(fmaf(qn.x, kn.x, fmaf(qn.y, kn.y, fmaf(qn.z, kn.z, qn.w * kn.w))));
            if (lane == 0) {
                float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
                sm_sc[sgi][0] = __expf(sa * sp);
                sm_sc[sgi][1] = 1.0f / (1.0f + __expf(-beta[(size_t)t * n_v_heads + hv]));
                sm_sc[sgi][2] = kq;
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
                    for (int i = 0; i < 8; ++i) sr[i] = ubt_load4_f16(src_b, p_off + h_off + (size_t)(row0 + i) * 128u, lane);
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
            float* yd = y_tmp + ((size_t)t * n_v_heads + hv) * 128u + row0;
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
                    a0 += __shfl_xor(a0, sh, 32); a1 += __shfl_xor(a1, sh, 32);
                    a2 += __shfl_xor(a2, sh, 32); a3 += __shfl_xor(a3, sh, 32);
                    b0 += __shfl_xor(b0, sh, 32); b1 += __shfl_xor(b1, sh, 32);
                    b2 += __shfl_xor(b2, sh, 32); b3 += __shfl_xor(b3, sh, 32);
                }
                float d0 = (vy.x - a0) * bv, d1 = (vy.y - a1) * bv;
                float d2 = (vy.z - a2) * bv, d3 = (vy.w - a3) * bv;
                if (lane == 0) {
                    *reinterpret_cast<float4*>(yd + r_i) = make_float4(
                        fmaf(d0, kq, b0), fmaf(d1, kq, b1), fmaf(d2, kq, b2), fmaf(d3, kq, b3)
                    );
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
                        for (int i = 0; i < 8; ++i) ubt_store4_f16(tree_ssm, p_off + h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
                    } else {
                        float* dst = tree_ssm + (size_t)t * layer_elems;
#pragma unroll
                        for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(dst + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i];
                    }
                }
                last_t = t;
            }
        }
    }
}
}

extern "C" __global__ void rad_llm_gdn_norm_gate_q8_128_k(
    const float* __restrict__ y_tmp,
    const float* __restrict__ z,
    const float* __restrict__ ssm_norm,
    float* __restrict__ out,
    void* __restrict__ out_q8,
    int n_v_heads, float eps
) {
    int hv = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    float aeps = fabsf(eps);
    int use_sig = (eps < 0.0f) ? 1 : 0;
    size_t base = ((size_t)t * n_v_heads + hv) * 128u;
    float4 yo = reinterpret_cast<const float4*>(y_tmp + base)[lane];
    float ss = ubt_warp_sum(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + aeps);
    float4 wv_norm = reinterpret_cast<const float4*>(ssm_norm)[lane];
    float4 zv = reinterpret_cast<const float4*>(z + base)[lane];
    float gx = use_sig ? (1.0f / (1.0f + __expf(-zv.x))) : (zv.x / (1.0f + __expf(-zv.x)));
    float gy = use_sig ? (1.0f / (1.0f + __expf(-zv.y))) : (zv.y / (1.0f + __expf(-zv.y)));
    float gz = use_sig ? (1.0f / (1.0f + __expf(-zv.z))) : (zv.z / (1.0f + __expf(-zv.z)));
    float gw = use_sig ? (1.0f / (1.0f + __expf(-zv.w))) : (zv.w / (1.0f + __expf(-zv.w)));
    float4 ov = make_float4(
        yo.x * inv * wv_norm.x * gx, yo.y * inv * wv_norm.y * gy,
        yo.z * inv * wv_norm.z * gz, yo.w * inv * wv_norm.w * gw);
    if (out_q8) {
        size_t blk_idx = ((size_t)t * (size_t)n_v_heads + (size_t)hv) * 4u + (size_t)(lane >> 3);
        ubt_store_q8_1_lane8(out_q8, blk_idx, ov, lane);
    } else {
        reinterpret_cast<float4*>(out + base)[lane] = ov;
    }
}

int rad_llm_gdn_recur_tree_roll(
    hipStream_t s,
    const float* prev_qkv_raw, const float* prev_qkv_conv, const float* prev_alpha, const float* prev_beta,
    const int* d_prev_path, const int* d_prev_nacc,
    const float* qkv_raw, const float* conv_w, float* qkv_conv,
    const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    float* conv_state, float* ssm_state, float* tree_ssm,
    const int* d_tree_parent, float* out,
    int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int b, float eps
) {
    bool want_q8 = (head_dim == -128);
    int hd = want_q8 ? 128 : head_dim;
    if (hd != 128 || d_conv != 4 || b <= 0 || b > 64 || !out) return 1;
    rad_rocm_invalidate_xi8(out);
    int sf16 = rocm_gdn_state_f16_enabled();
    if ((conv_dim & 3) == 0) {
        int cd4 = conv_dim >> 2;
        rad_llm_gdn_conv_silu_tree_roll_f4_k<<<dim3((cd4 + 127) / 128), dim3(128), 0, s>>>(
            prev_qkv_raw, d_prev_path, d_prev_nacc, qkv_raw, conv_w, conv_state, d_tree_parent, qkv_conv, cd4, b
        );
    } else {
        rad_llm_gdn_conv_silu_tree_roll_k<<<dim3((conv_dim + 255) / 256), dim3(256), 0, s>>>(
            prev_qkv_raw, d_prev_path, d_prev_nacc, qkv_raw, conv_w, conv_state, d_tree_parent, qkv_conv, conv_dim, b
        );
    }
    static int split_y = -1;
    if (split_y < 0) {
        const char* ev = getenv("RAD_GDN_SPLIT_Y");
        split_y = (ev && ev[0]) ? atoi(ev) : 1;
    }
    if (split_y == 2 || split_y == 4) {
        size_t need = (size_t)b * (size_t)n_v_heads * 128u;
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        bool capturing = (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone);
        if (!capturing) ensure_gdn_y_tmp(need);
        if (g_gdn_y_tmp && g_gdn_y_tmp_cap >= need) {
            if (split_y == 4) {
                rad_llm_gdn_recur_tree_roll_128_sy_k<4><<<dim3(n_v_heads, 4), dim3(128), 0, s>>>(
                    prev_qkv_conv, prev_alpha, prev_beta, d_prev_path, d_prev_nacc,
                    qkv_conv, alpha, beta, ssm_a, ssm_dt, ssm_state, tree_ssm, d_tree_parent,
                    g_gdn_y_tmp, n_k_heads, n_v_heads, b, eps, sf16
                );
            } else {
                rad_llm_gdn_recur_tree_roll_128_sy_k<2><<<dim3(n_v_heads, 2), dim3(256), 0, s>>>(
                    prev_qkv_conv, prev_alpha, prev_beta, d_prev_path, d_prev_nacc,
                    qkv_conv, alpha, beta, ssm_a, ssm_dt, ssm_state, tree_ssm, d_tree_parent,
                    g_gdn_y_tmp, n_k_heads, n_v_heads, b, eps, sf16
                );
            }
            rad_llm_gdn_norm_gate_q8_128_k<<<dim3(n_v_heads, b), dim3(32), 0, s>>>(
                g_gdn_y_tmp, z, ssm_norm, out, want_q8 ? reinterpret_cast<void*>(out) : nullptr, n_v_heads, eps
            );
            return 0;
        }
    }
    rad_llm_gdn_recur_norm_gate_tree_roll_128_k<<<dim3(n_v_heads), dim3(512), 0, s>>>(
        prev_qkv_conv, prev_alpha, prev_beta, d_prev_path, d_prev_nacc,
        qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, tree_ssm, d_tree_parent,
        out, want_q8 ? reinterpret_cast<void*>(out) : nullptr, n_k_heads, n_v_heads, b, eps, sf16
    );
    return 0;
}

int rad_llm_gdn_recur_tree(
    hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* ssm_state, float* tree_ssm, const int* d_tree_parent,
    float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps
) {
    if (head_dim == -128) {
        if (!out) return 1;
        rad_rocm_invalidate_xi8(out);
        int sf16 = rocm_gdn_state_f16_enabled();
        rad_llm_gdn_recur_norm_gate_tree_128_k<<<dim3(n_v_heads), dim3(512), 0, s>>>(
            qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, tree_ssm, d_tree_parent,
            out, reinterpret_cast<void*>(out), n_k_heads, n_v_heads, b, eps, sf16
        );
        return 0;
    }
    if (head_dim == 128) {
        if (out) rad_rocm_invalidate_xi8(out);
        int sf16 = rocm_gdn_state_f16_enabled();
        rad_llm_gdn_recur_norm_gate_tree_128_k<<<dim3(n_v_heads), dim3(512), 0, s>>>(
            qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, tree_ssm, d_tree_parent,
            out, nullptr, n_k_heads, n_v_heads, b, eps, sf16
        );
        return 0;
    }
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
    if (head_dim == 128) {
        int sf16 = rocm_gdn_state_f16_enabled();
        rad_llm_gdn_commit_ssm_128_k<<<dim3(n_v_heads), dim3(512), 0, s>>>(
            qkv_conv, alpha, beta, ssm_a, ssm_dt, d_path, ssm_state,
            n_k_heads, n_v_heads, n_acc, eps, sf16
        );
        return 0;
    }
    int hd_arg = (head_dim == 128 && rocm_gdn_state_f16_enabled()) ? -128 : head_dim;
    rad_llm_gdn_commit_ssm_k<<<dim3((head_dim + 15) / 16, n_v_heads), dim3(128), 0, s>>>(
        qkv_conv, alpha, beta, ssm_a, ssm_dt, d_path, ssm_state,
        n_k_heads, n_v_heads, hd_arg, n_acc, eps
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
        if (dot < m_w - 26.0f) continue;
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

extern "C" {

int rad_llm_kv_store_f16_multi(
    hipStream_t s, const float* k_in, const float* v_in,
    uint16_t* const* k_ptrs, uint16_t* const* v_ptrs, const int* d_kv_pos,
    int b, int n_head_kv, int dh, int max_ctx
) {
    if (b <= 0 || b > 256) return -1;
    size_t kv_stride = (size_t)n_head_kv * (size_t)dh;
    for (int u0 = 0; u0 < b; u0 += 16) {
        int cnt = (b - u0 > 16) ? 16 : (b - u0);
        F16MultiPtrs16 kp{}, vp{};
        for (int i = 0; i < cnt; ++i) {
            kp.p[i] = reinterpret_cast<__half*>(k_ptrs[u0 + i]);
            vp.p[i] = reinterpret_cast<__half*>(v_ptrs[u0 + i]);
        }
        rad_llm_kv_store_f16_multi_k<<<dim3(n_head_kv, cnt), 32, 0, s>>>(
            k_in + (size_t)u0 * kv_stride, v_in + (size_t)u0 * kv_stride, kp, vp, d_kv_pos + u0, cnt, n_head_kv, dh, max_ctx
        );
    }
    return 0;
}

int rad_llm_gqa_decode_dpos(
    hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc,
    float* out, const int* d_pos, int n_head, int n_head_kv, int dh,
    int max_ctx, int swa_window, float softcap
);

int rad_llm_gqa_decode_f16_multi(
    hipStream_t s, const float* q,
    const uint16_t* const* k_ptrs, const uint16_t* const* v_ptrs,
    float* out, const int* d_kv_pos, int b,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap
) {
    if (b <= 0 || b > 256 || (dh != 64 && dh != 128 && dh != 256)) return -1;
    size_t stride = (size_t)n_head * (size_t)dh;
    if (b <= 4 && dh == 256) {
        for (int u = 0; u < b; ++u) {
            rad_llm_gqa_decode_dpos(
                s, q + (size_t)u * stride, k_ptrs[u], v_ptrs[u],
                out + (size_t)u * stride, d_kv_pos + u,
                n_head, n_head_kv, dh, max_ctx, swa_window, softcap
            );
        }
        return 0;
    }
    for (int u0 = 0; u0 < b; u0 += 16) {
        int cnt = (b - u0 > 16) ? 16 : (b - u0);
        F16MultiConstPtrs16 kp{}, vp{};
        for (int i = 0; i < cnt; ++i) {
            kp.p[i] = reinterpret_cast<const __half*>(k_ptrs[u0 + i]);
            vp.p[i] = reinterpret_cast<const __half*>(v_ptrs[u0 + i]);
        }
        dim3 g(n_head, cnt);
        const float* qu = q + (size_t)u0 * stride;
        float* ou = out + (size_t)u0 * stride;
        if (dh == 64) {
            rad_llm_gqa_decode_f16_multi_k<2><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
        } else if (dh == 128) {
            rad_llm_gqa_decode_f16_multi_k<4><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
        } else {
            rad_llm_gqa_decode_f16_multi_k<8><<<g, 128, 0, s>>>(qu, kp, vp, ou, d_kv_pos + u0, cnt, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
        }
    }
    return 0;
}

static const float* g_rocm_hc_bf16_src = nullptr;
static uint16_t* g_rocm_hc_bf16_buf = nullptr;
static size_t g_rocm_hc_bf16_cap = 0;

static __device__ __forceinline__ uint16_t hip_f32_to_bf16_u16(float v) {
    uint32_t u = __float_as_uint(v);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static __device__ __forceinline__ float hip_bf16_u16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t)h << 16);
}

__global__ void hip_hc_f32_to_bf16_k(const float* __restrict__ src, uint2* __restrict__ dst, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = reinterpret_cast<const float4*>(src)[i];
    uint32_t lo = (uint32_t)hip_f32_to_bf16_u16(v.x) | ((uint32_t)hip_f32_to_bf16_u16(v.y) << 16);
    uint32_t hi = (uint32_t)hip_f32_to_bf16_u16(v.z) | ((uint32_t)hip_f32_to_bf16_u16(v.w) << 16);
    dst[i] = make_uint2(lo, hi);
}

__global__ void hip_hc_bf16_to_f32_k(const uint2* __restrict__ src, float* __restrict__ dst, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    uint2 p = src[i];
    float4 v = make_float4(
        hip_bf16_u16_to_f32((uint16_t)(p.x & 0xFFFFu)),
        hip_bf16_u16_to_f32((uint16_t)(p.x >> 16)),
        hip_bf16_u16_to_f32((uint16_t)(p.y & 0xFFFFu)),
        hip_bf16_u16_to_f32((uint16_t)(p.y >> 16)));
    reinterpret_cast<float4*>(dst)[i] = v;
}

static const float* g_rocm_hc_norm_bf16_src = nullptr;

extern "C" void rad_rocm_set_hc_norm_bf16(const float* p) {
    g_rocm_hc_norm_bf16_src = p;
}

extern "C" int rad_rocm_get_hc_norm_bf16(const float* p) {
    return (p != nullptr && p == g_rocm_hc_norm_bf16_src) ? 1 : 0;
}

extern "C" void* rad_rocm_get_hc_streams_bf16(const float* p) {
    return (p != nullptr && p == g_rocm_hc_bf16_src) ? (void*)g_rocm_hc_bf16_buf : nullptr;
}

int rad_llm_hc_streams_bf16(void* s_v, float* streams, int n_elems, int enable) {
    hipStream_t s = (hipStream_t)s_v;
    if (!enable) {
        if (streams && streams == g_rocm_hc_bf16_src && g_rocm_hc_bf16_buf && n_elems > 0 && (n_elems & 3) == 0) {
            size_t n4 = (size_t)(n_elems >> 2);
            hip_hc_bf16_to_f32_k<<<(unsigned)((n4 + 255u) / 256u), 256, 0, s>>>(reinterpret_cast<const uint2*>(g_rocm_hc_bf16_buf), streams, n4);
        }
        g_rocm_hc_bf16_src = nullptr;
        g_rocm_hc_norm_bf16_src = nullptr;
        return 0;
    }
    if (!streams || n_elems <= 0 || (n_elems & 3) != 0) return 1;
    hipStreamCaptureStatus cstat = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cstat) == hipSuccess && cstat != hipStreamCaptureStatusNone) return 1;
    size_t need = (size_t)n_elems;
    if (need > g_rocm_hc_bf16_cap) {
        if (g_rocm_hc_bf16_buf) (void)hipFree(g_rocm_hc_bf16_buf);
        if (hipMalloc(&g_rocm_hc_bf16_buf, need * sizeof(uint16_t)) != hipSuccess) {
            g_rocm_hc_bf16_buf = nullptr;
            g_rocm_hc_bf16_cap = 0;
            return 1;
        }
        g_rocm_hc_bf16_cap = need;
    }
    size_t n4 = need >> 2;
    hip_hc_f32_to_bf16_k<<<(unsigned)((n4 + 255u) / 256u), 256, 0, s>>>(streams, reinterpret_cast<uint2*>(g_rocm_hc_bf16_buf), n4);
    g_rocm_hc_bf16_src = streams;
    return 0;
}

}
