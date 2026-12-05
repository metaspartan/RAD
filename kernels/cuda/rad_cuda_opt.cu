#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

using namespace nvcuda;

namespace {

static __device__ __forceinline__ float opt_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float opt_bf16_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

static __device__ __forceinline__ float4 opt_load4_f16(const float* base, size_t elem_off, int lane) {
    const uint2* p = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(base) + elem_off);
    uint2 v = p[lane];
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    float2 f0 = __half22float2(h[0]);
    float2 f1 = __half22float2(h[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

static __device__ __forceinline__ void opt_store4_f16(float* base, size_t elem_off, int lane, float4 v) {
    uint2 u;
    __half2* h = reinterpret_cast<__half2*>(&u);
    h[0] = __float22half2_rn(make_float2(v.x, v.y));
    h[1] = __float22half2_rn(make_float2(v.z, v.w));
    reinterpret_cast<uint2*>(reinterpret_cast<__half*>(base) + elem_off)[lane] = u;
}

static inline int cu_gdn_state_f16_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* ev = getenv("RAD_GDN_STATE_F16");
        v = (ev && ev[0] == '0') ? 0 : 1;
    }
    return v;
}

__global__ void cu_opt_f32_to_f16_k(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

template <int NT>
__global__ void cu_opt_gemm_f16w_f32x_nt_k(
    const __half* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int n, int k)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    if (row >= n) return;
    int k8 = k >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)row * k);
    float acc[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) acc[m] = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 wv = w8[i];
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 w0 = __half22float2(wh[0]);
        float2 w1 = __half22float2(wh[1]);
        float2 w2 = __half22float2(wh[2]);
        float2 w3 = __half22float2(wh[3]);
        int col = i * 8;
#pragma unroll
        for (int m = 0; m < NT; ++m) {
            const float4* xm = reinterpret_cast<const float4*>(X + (size_t)m * k + col);
            float4 x0 = xm[0];
            float4 x1 = xm[1];
            acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[m]))));
            acc[m] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[m]))));
        }
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float s = opt_warp_sum(acc[m]);
        if (lane == 0) Y[(size_t)m * n + row] = s;
    }
}

struct CuF16WCacheEntry {
    const float* src;
    __half* dst;
    int n;
    int k;
};

static CuF16WCacheEntry g_cu_f16w[512];
static int g_cu_f16w_cnt = 0;

static __half* cu_f16w_get(cudaStream_t s, const float* w, int n, int k) {
    for (int i = 0; i < g_cu_f16w_cnt; ++i) {
        if (g_cu_f16w[i].src == w && g_cu_f16w[i].n == n && g_cu_f16w[i].k == k) {
            return g_cu_f16w[i].dst;
        }
    }
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    if (g_cu_f16w_cnt >= 512) return nullptr;
    size_t tot = (size_t)n * (size_t)k;
    __half* dst = nullptr;
    if (cudaMalloc(&dst, tot * sizeof(__half)) != cudaSuccess || !dst) return nullptr;
    cu_opt_f32_to_f16_k<<<(unsigned int)((tot + 255u) / 256u), 256, 0, s>>>(w, dst, tot);
    g_cu_f16w[g_cu_f16w_cnt++] = {w, dst, n, k};
    return dst;
}

struct CuGdnMultiPtrs16 {
    float* p[16];
};

__global__ void cu_gdn_recur_norm_gate_b1_128_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int n_k_heads, int n_v_heads, float eps, int state_f16)
{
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
        float qq = opt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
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
        float kk = opt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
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
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        size_t e_off = h_off + (size_t)(row0 + i) * 128u;
        float4 sr = state_f16 ? opt_load4_f16(ssm_state, e_off, lane) : reinterpret_cast<float4*>(ssm_state + e_off)[lane];
        sr.x *= decay; sr.y *= decay; sr.z *= decay; sr.w *= decay;
        float km = opt_warp_sum(sr.x * kv.x + sr.y * kv.y + sr.z * kv.z + sr.w * kv.w);
        float di = (v_arr[i] - km) * bv;
        sr.x = fmaf(kv.x, di, sr.x);
        sr.y = fmaf(kv.y, di, sr.y);
        sr.z = fmaf(kv.z, di, sr.z);
        sr.w = fmaf(kv.w, di, sr.w);
        if (state_f16) opt_store4_f16(ssm_state, e_off, lane, sr);
        else reinterpret_cast<float4*>(ssm_state + e_off)[lane] = sr;
        yv[i] = opt_warp_sum(sr.x * qv.x + sr.y * qv.y + sr.z * qv.z + sr.w * qv.w);
    }
    if (lane == 0) {
        reinterpret_cast<float4*>(sm_y + row0)[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
        reinterpret_cast<float4*>(sm_y + row0)[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
    }
    __syncthreads();

    if (sg == 0) {
        size_t base = (size_t)hv * 128u;
        float4 yo = reinterpret_cast<const float4*>(sm_y)[lane];
        float ss = opt_warp_sum(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const float4*>(z + base)[lane];
        float4 wv = reinterpret_cast<const float4*>(ssm_norm)[lane];
        float gx = use_sig ? (1.0f / (1.0f + expf(-zv.x))) : (zv.x / (1.0f + expf(-zv.x)));
        float gy = use_sig ? (1.0f / (1.0f + expf(-zv.y))) : (zv.y / (1.0f + expf(-zv.y)));
        float gz = use_sig ? (1.0f / (1.0f + expf(-zv.z))) : (zv.z / (1.0f + expf(-zv.z)));
        float gw = use_sig ? (1.0f / (1.0f + expf(-zv.w))) : (zv.w / (1.0f + expf(-zv.w)));
        reinterpret_cast<float4*>(out + base)[lane] = make_float4(
            yo.x * inv * wv.x * gx,
            yo.y * inv * wv.y * gy,
            yo.z * inv * wv.z * gz,
            yo.w * inv * wv.w * gw);
    }
}

__global__ void cu_gdn_recur_norm_gate_tree_128_k(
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
    int n_k_heads, int n_v_heads, int b_cnt, float eps, int state_f16)
{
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

    __shared__ float4 sm_q[32];
    __shared__ float4 sm_k[32];
    __shared__ float sm_y[128];
    __shared__ float sm_sc[2];

    float4 wv_norm = (sg == 0) ? reinterpret_cast<const float4*>(ssm_norm)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 sr[8];
    int last_t = -2;
    for (int t = 0; t < b_cnt; ++t) {
        int par = d_tree_parent[t];
        if (par != last_t) {
            if (state_f16) {
                const float* src_b = (par < 0) ? ssm_state : tree_ssm;
                size_t p_off = (par < 0) ? 0u : ((size_t)par * layer_elems);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sr[i] = opt_load4_f16(src_b, p_off + h_off + (size_t)(row0 + i) * 128u, lane);
                }
            } else {
                const float* src = (par < 0) ? ssm_state : (tree_ssm + (size_t)par * layer_elems);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sr[i] = reinterpret_cast<const float4*>(src + h_off + (size_t)(row0 + i) * 128u)[lane];
                }
            }
        }
        const float* qt = qkv_conv + (size_t)t * conv_dim;
        if (sg == 0) {
            float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
            float qq = opt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            float inv_q = rsqrtf(qq + aeps) * 0.08838834764831845f;
            sm_q[lane] = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
            if (lane == 0) {
                float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
                sm_sc[0] = expf(sa * sp);
                sm_sc[1] = 1.0f / (1.0f + expf(-beta[(size_t)t * n_v_heads + hv]));
            }
        } else if (sg == 1) {
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float kk = opt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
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
        float yv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sr[i].x *= decay; sr[i].y *= decay; sr[i].z *= decay; sr[i].w *= decay;
            float km = opt_warp_sum(sr[i].x * kv.x + sr[i].y * kv.y + sr[i].z * kv.z + sr[i].w * kv.w);
            float di = (v_arr[i] - km) * bv;
            sr[i].x = fmaf(kv.x, di, sr[i].x);
            sr[i].y = fmaf(kv.y, di, sr[i].y);
            sr[i].z = fmaf(kv.z, di, sr[i].z);
            sr[i].w = fmaf(kv.w, di, sr[i].w);
            yv[i] = opt_warp_sum(sr[i].x * qv.x + sr[i].y * qv.y + sr[i].z * qv.z + sr[i].w * qv.w);
        }
        if (lane == 0) {
            reinterpret_cast<float4*>(sm_y + row0)[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
            reinterpret_cast<float4*>(sm_y + row0)[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
        }
        if (((need_store >> (uint32_t)t) & 1ULL) != 0ULL) {
            if (state_f16) {
                size_t p_off = (size_t)t * layer_elems;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    opt_store4_f16(tree_ssm, p_off + h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
                }
            } else {
                float* dst = tree_ssm + (size_t)t * layer_elems;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    reinterpret_cast<float4*>(dst + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i];
                }
            }
        }
        __syncthreads();

        if (sg == 0) {
            size_t base = ((size_t)t * n_v_heads + hv) * 128u;
            float4 yo = reinterpret_cast<const float4*>(sm_y)[lane];
            float ss = opt_warp_sum(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w);
            float inv = rsqrtf(ss * (1.0f / 128.0f) + aeps);
            float4 zv = reinterpret_cast<const float4*>(z + base)[lane];
            float gx = use_sig ? (1.0f / (1.0f + expf(-zv.x))) : (zv.x / (1.0f + expf(-zv.x)));
            float gy = use_sig ? (1.0f / (1.0f + expf(-zv.y))) : (zv.y / (1.0f + expf(-zv.y)));
            float gz = use_sig ? (1.0f / (1.0f + expf(-zv.z))) : (zv.z / (1.0f + expf(-zv.z)));
            float gw = use_sig ? (1.0f / (1.0f + expf(-zv.w))) : (zv.w / (1.0f + expf(-zv.w)));
            reinterpret_cast<float4*>(out + base)[lane] = make_float4(
                yo.x * inv * wv_norm.x * gx,
                yo.y * inv * wv_norm.y * gy,
                yo.z * inv * wv_norm.z * gz,
                yo.w * inv * wv_norm.w * gw);
        }
        if (t + 1 < b_cnt) __syncthreads();
        last_t = t;
    }
}

__global__ void cu_gdn_recur_norm_gate_multi_128_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    CuGdnMultiPtrs16 ssm_ptrs,
    float* __restrict__ out,
    int n_k_heads, int n_v_heads, int b_cnt, float eps, int state_f16)
{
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
        float qq = opt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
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
        float kk = opt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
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
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        size_t e_off = h_off + (size_t)(row0 + i) * 128u;
        float4 sr = state_f16 ? opt_load4_f16(ssm_state, e_off, lane) : reinterpret_cast<float4*>(ssm_state + e_off)[lane];
        sr.x *= decay; sr.y *= decay; sr.z *= decay; sr.w *= decay;
        float km = opt_warp_sum(sr.x * kv.x + sr.y * kv.y + sr.z * kv.z + sr.w * kv.w);
        float di = (v_arr[i] - km) * bv;
        sr.x = fmaf(kv.x, di, sr.x);
        sr.y = fmaf(kv.y, di, sr.y);
        sr.z = fmaf(kv.z, di, sr.z);
        sr.w = fmaf(kv.w, di, sr.w);
        if (state_f16) opt_store4_f16(ssm_state, e_off, lane, sr);
        else reinterpret_cast<float4*>(ssm_state + e_off)[lane] = sr;
        yv[i] = opt_warp_sum(sr.x * qv.x + sr.y * qv.y + sr.z * qv.z + sr.w * qv.w);
    }
    if (lane == 0) {
        reinterpret_cast<float4*>(sm_y + row0)[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
        reinterpret_cast<float4*>(sm_y + row0)[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
    }
    __syncthreads();

    if (sg == 0) {
        size_t base = ((size_t)u * n_v_heads + hv) * 128u;
        float4 yo = reinterpret_cast<const float4*>(sm_y)[lane];
        float ss = opt_warp_sum(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + aeps);
        float4 zv = reinterpret_cast<const float4*>(z + base)[lane];
        float4 wv = reinterpret_cast<const float4*>(ssm_norm)[lane];
        float gx = use_sig ? (1.0f / (1.0f + expf(-zv.x))) : (zv.x / (1.0f + expf(-zv.x)));
        float gy = use_sig ? (1.0f / (1.0f + expf(-zv.y))) : (zv.y / (1.0f + expf(-zv.y)));
        float gz = use_sig ? (1.0f / (1.0f + expf(-zv.z))) : (zv.z / (1.0f + expf(-zv.z)));
        float gw = use_sig ? (1.0f / (1.0f + expf(-zv.w))) : (zv.w / (1.0f + expf(-zv.w)));
        reinterpret_cast<float4*>(out + base)[lane] = make_float4(
            yo.x * inv * wv.x * gx,
            yo.y * inv * wv.y * gy,
            yo.z * inv * wv.z * gz,
            yo.w * inv * wv.w * gw);
    }
}

__global__ void cu_gdn_chunk32_prep_wmma_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    __half* __restrict__ W_buf,
    __half* __restrict__ U_buf,
    __half* __restrict__ Q_buf,
    __half* __restrict__ K_buf,
    __half* __restrict__ M_buf,
    float* __restrict__ decay_buf,
    int n_k_heads, int n_v_heads, int b_cnt, int n_chunks, float eps)
{
    int c = blockIdx.x;
    int hv = blockIdx.y;
    if (c >= n_chunks || hv >= n_v_heads) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;
    int wn = wid & 1;

    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * 128;
    int v_dim = n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = 0.08838834764831845f;
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    int t0 = c * 32;
    int ct = min(32, b_cnt - t0);

    __shared__ __align__(16) __half sm_q[32][128];
    __shared__ __align__(16) __half sm_k[32][128];
    __shared__ float sm_A[32][32];
    __shared__ float sm_T[32][32];
    __shared__ __half sm_Th[32][32];
    __shared__ float sm_tile[4][256];
    __shared__ float sm_g[32];
    __shared__ float sm_G[32];
    __shared__ float sm_beta[32];
    __shared__ float sm_eg[32];
    __shared__ float sm_beg[32];
    __shared__ float sm_eg_k[32];

    for (int i = wid; i < 32; i += 4) {
        if (i < ct) {
            const float* qt = qkv_conv + (size_t)(t0 + i) * conv_dim;
            float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float qq = opt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            float kk = opt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float inv_q = rsqrtf(qq + eps) * q_scale;
            float inv_k = rsqrtf(kk + eps);
            __half* qp = sm_q[i] + lane * 4;
            __half* kp = sm_k[i] + lane * 4;
            qp[0] = __float2half(qv.x * inv_q); qp[1] = __float2half(qv.y * inv_q);
            qp[2] = __float2half(qv.z * inv_q); qp[3] = __float2half(qv.w * inv_q);
            kp[0] = __float2half(kv.x * inv_k); kp[1] = __float2half(kv.y * inv_k);
            kp[2] = __float2half(kv.z * inv_k); kp[3] = __float2half(kv.w * inv_k);
            if (lane == 0) {
                float a_in = alpha[(size_t)(t0 + i) * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : logf(1.0f + __expf(a_in));
                sm_g[i] = sa * sp;
                sm_beta[i] = 1.0f / (1.0f + __expf(-beta[(size_t)(t0 + i) * n_v_heads + hv]));
            }
        } else {
            __half* qp = sm_q[i] + lane * 4;
            __half* kp = sm_k[i] + lane * 4;
            qp[0] = __float2half(0.0f); qp[1] = __float2half(0.0f);
            qp[2] = __float2half(0.0f); qp[3] = __float2half(0.0f);
            kp[0] = __float2half(0.0f); kp[1] = __float2half(0.0f);
            kp[2] = __float2half(0.0f); kp[3] = __float2half(0.0f);
            if (lane == 0) { sm_g[i] = 0.0f; sm_beta[i] = 0.0f; }
        }
    }
    __syncthreads();

    if (wid == 0) {
        float acc = sm_g[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xffffffffu, acc, off);
            if (lane >= off) acc += up;
        }
        sm_G[lane] = acc;
        float G_end = __shfl_sync(0xffffffffu, acc, ct - 1);
        if (lane == 0) decay_buf[(size_t)hv * n_chunks + c] = __expf(G_end);
        float eg = (lane < ct) ? __expf(acc) : 0.0f;
        sm_eg[lane] = eg;
        sm_beg[lane] = sm_beta[lane] * eg;
        sm_eg_k[lane] = (lane < ct) ? __expf(G_end - acc) : 0.0f;
    }
    __syncthreads();

    int m0 = wm * 16;
    int n0 = wn * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> ak_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> mq_frag;
    wmma::fill_fragment(ak_frag, 0.0f);
    wmma::fill_fragment(mq_frag, 0.0f);
    for (int kk = 0; kk < 128; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ka;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
        wmma::load_matrix_sync(ka, &sm_k[m0][kk], 128);
        wmma::load_matrix_sync(qa, &sm_q[m0][kk], 128);
        wmma::load_matrix_sync(kb, &sm_k[n0][kk], 128);
        wmma::mma_sync(ak_frag, ka, kb, ak_frag);
        wmma::mma_sync(mq_frag, qa, kb, mq_frag);
    }
    size_t ch_idx = (size_t)hv * n_chunks + c;
    __half* M_out = M_buf + ch_idx * 1024u;
    wmma::store_matrix_sync(sm_tile[wid], ak_frag, 16, wmma::mem_row_major);
    for (int idx = lane; idx < 256; idx += 32) {
        int i = m0 + (idx >> 4);
        int j = n0 + (idx & 15);
        if (j < i && i < ct) {
            float eg = __expf(sm_G[i] - sm_G[j]);
            sm_A[i][j] = sm_beta[i] * eg * sm_tile[wid][idx];
        } else {
            sm_A[i][j] = 0.0f;
        }
    }
    __syncwarp();
    wmma::store_matrix_sync(sm_tile[wid], mq_frag, 16, wmma::mem_row_major);
    for (int idx = lane; idx < 256; idx += 32) {
        int i = m0 + (idx >> 4);
        int j = n0 + (idx & 15);
        if (j <= i && i < ct) {
            float eg = __expf(sm_G[i] - sm_G[j]);
            M_out[i * 32 + j] = __float2half(eg * sm_tile[wid][idx]);
        } else {
            M_out[i * 32 + j] = __float2half(0.0f);
        }
    }
    __syncthreads();

    if (wid == 0) {
        int j = lane;
        for (int i = 0; i < 32; ++i) {
            float tv = 0.0f;
            if (i == j) tv = 1.0f;
            else if (i > j) {
                float s = 0.0f;
                for (int m = j; m < i; ++m) s = fmaf(sm_A[i][m], sm_T[m][j], s);
                tv = -s;
            }
            sm_T[i][j] = tv;
            sm_Th[i][j] = __float2half(tv);
        }
    }
    __syncthreads();

    __half* W_out = W_buf + ch_idx * 4096u;
    __half* U_out = U_buf + ch_idx * 4096u;
    __half* Q_out = Q_buf + ch_idx * 4096u;
    __half* K_out = K_buf + ch_idx * 4096u;

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 128 + tid;
        int r = idx >> 4;
        int c8 = (idx & 15) << 3;
        float egi = sm_eg[r];
        float egki = sm_eg_k[r];
        float begi = sm_beg[r];
        __half q8[8], k8[8], bk8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            q8[j] = __float2half(__half2float(sm_q[r][c8 + j]) * egi);
            float kv_f = __half2float(sm_k[r][c8 + j]);
            k8[j] = __float2half(kv_f * egki);
            bk8[j] = __float2half(kv_f * begi);
        }
        reinterpret_cast<uint4*>(Q_out)[idx] = *reinterpret_cast<const uint4*>(q8);
        reinterpret_cast<uint4*>(K_out)[idx] = *reinterpret_cast<const uint4*>(k8);
        *reinterpret_cast<uint4*>(&sm_k[r][c8]) = *reinterpret_cast<const uint4*>(bk8);
    }
    __syncthreads();

    for (int d0 = wn * 64; d0 < wn * 64 + 64; d0 += 16) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> wa;
        wmma::fill_fragment(wa, 0.0f);
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
            wmma::load_matrix_sync(a, &sm_Th[m0][kk], 32);
            wmma::load_matrix_sync(b, &sm_k[kk][d0], 128);
            wmma::mma_sync(wa, a, b, wa);
        }
        wmma::store_matrix_sync(sm_tile[wid], wa, 16, wmma::mem_row_major);
        for (int idx = lane; idx < 256; idx += 32) {
            W_out[(m0 + (idx >> 4)) * 128 + d0 + (idx & 15)] = __float2half(sm_tile[wid][idx]);
        }
    }
    __syncthreads();

    for (int i = wid; i < 32; i += 4) {
        if (i < ct) {
            const float* vh = qkv_conv + (size_t)(t0 + i) * conv_dim + (size_t)(q_dim * 2) + (size_t)hv * 128u;
            float4 vv = reinterpret_cast<const float4*>(vh)[lane];
            float bi = sm_beta[i];
            __half* vp = sm_q[i] + lane * 4;
            vp[0] = __float2half(vv.x * bi); vp[1] = __float2half(vv.y * bi);
            vp[2] = __float2half(vv.z * bi); vp[3] = __float2half(vv.w * bi);
        } else {
            __half* vp = sm_q[i] + lane * 4;
            vp[0] = __float2half(0.0f); vp[1] = __float2half(0.0f);
            vp[2] = __float2half(0.0f); vp[3] = __float2half(0.0f);
        }
    }
    __syncthreads();

    for (int d0 = wn * 64; d0 < wn * 64 + 64; d0 += 16) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> ua;
        wmma::fill_fragment(ua, 0.0f);
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
            wmma::load_matrix_sync(a, &sm_Th[m0][kk], 32);
            wmma::load_matrix_sync(b, &sm_q[kk][d0], 128);
            wmma::mma_sync(ua, a, b, ua);
        }
        wmma::store_matrix_sync(sm_tile[wid], ua, 16, wmma::mem_row_major);
        for (int idx = lane; idx < 256; idx += 32) {
            U_out[(m0 + (idx >> 4)) * 128 + d0 + (idx & 15)] = __float2half(sm_tile[wid][idx]);
        }
    }
}

__global__ void cu_gdn_chunk32_state_wmma_k(
    const __half* __restrict__ W_buf,
    const __half* __restrict__ U_buf,
    const __half* __restrict__ Q_buf,
    const __half* __restrict__ K_buf,
    const __half* __restrict__ M_buf,
    const float* __restrict__ decay_buf,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int n_v_heads, int b_cnt, int n_chunks, int state_f16)
{
    int r_blk = blockIdx.x;
    int hv = blockIdx.y;
    int row0 = r_blk * 32;
    if (hv >= n_v_heads || row0 >= 128) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;
    int wn = wid & 1;

    __shared__ float sm_S[32][128];
    __shared__ __half sm_Sh[32][128];
    __shared__ __align__(16) __half sm_X[32][128];
    __shared__ __half sm_Ut[32][32];
    __shared__ __align__(16) __half sm_M[32][32];
    __shared__ float sm_tile[4][256];

    size_t h_off = (size_t)hv * 16384u;
    if (state_f16) {
        const __half* ssm_h = reinterpret_cast<const __half*>(ssm_state);
        for (int r = 0; r < 32; ++r) {
            __half sh = ssm_h[h_off + (size_t)(row0 + r) * 128u + tid];
            sm_S[r][tid] = __half2float(sh);
            sm_Sh[r][tid] = sh;
        }
    } else {
        for (int r = 0; r < 32; ++r) {
            float sv = ssm_state[h_off + (size_t)(row0 + r) * 128u + tid];
            sm_S[r][tid] = sv;
            sm_Sh[r][tid] = __float2half(sv);
        }
    }
    __syncthreads();

    int m0 = wm * 16;
    int n0 = wn * 16;
    int ut = tid >> 2;
    int uc8 = (tid & 3) << 3;
    float (*sm_O)[32] = reinterpret_cast<float (*)[32]>(sm_X);

    for (int c = 0; c < n_chunks; ++c) {
        size_t ch_idx = (size_t)hv * n_chunks + c;
        const __half* Wc = W_buf + ch_idx * 4096u;
        const __half* Uc = U_buf + ch_idx * 4096u;
        const __half* Qc = Q_buf + ch_idx * 4096u;
        const __half* Kc = K_buf + ch_idx * 4096u;
        const __half* Mc = M_buf + ch_idx * 1024u;
        float dec = decay_buf[ch_idx];
        int t0 = c * 32;
        int ct = min(32, b_cnt - t0);

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 128 + tid;
            *reinterpret_cast<uint4*>(&sm_X[idx >> 4][(idx & 15) << 3]) = reinterpret_cast<const uint4*>(Wc)[idx];
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> ws_acc;
        wmma::fill_fragment(ws_acc, 0.0f);
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, &sm_Sh[m0][kk], 128);
            wmma::load_matrix_sync(b, &sm_X[n0][kk], 128);
            wmma::mma_sync(ws_acc, a, b, ws_acc);
        }
        wmma::store_matrix_sync(sm_tile[wid], ws_acc, 16, wmma::mem_row_major);
        __syncthreads();
        *reinterpret_cast<uint4*>(&sm_X[ut][uc8]) = *reinterpret_cast<const uint4*>(Uc + ut * 128 + row0 + uc8);
        __syncthreads();
        for (int idx = lane; idx < 256; idx += 32) {
            int r = m0 + (idx >> 4);
            int tk = n0 + (idx & 15);
            float uval = __half2float(sm_X[tk][r]) - sm_tile[wid][idx];
            sm_Ut[r][tk] = __float2half(uval);
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 128 + tid;
            *reinterpret_cast<uint4*>(&sm_X[idx >> 4][(idx & 15) << 3]) = reinterpret_cast<const uint4*>(Qc)[idx];
        }
        *reinterpret_cast<uint4*>(&sm_M[ut][uc8]) = reinterpret_cast<const uint4*>(Mc)[tid];
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
        wmma::fill_fragment(o_acc, 0.0f);
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, &sm_Sh[m0][kk], 128);
            wmma::load_matrix_sync(b, &sm_X[n0][kk], 128);
            wmma::mma_sync(o_acc, a, b, o_acc);
        }
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, &sm_Ut[m0][kk], 32);
            wmma::load_matrix_sync(b, &sm_M[n0][kk], 32);
            wmma::mma_sync(o_acc, a, b, o_acc);
        }
        wmma::store_matrix_sync(sm_tile[wid], o_acc, 16, wmma::mem_row_major);
        __syncthreads();
        for (int idx = lane; idx < 256; idx += 32) {
            sm_O[n0 + (idx & 15)][m0 + (idx >> 4)] = sm_tile[wid][idx];
        }
        __syncthreads();
        if (ut < ct) {
            float* od = out + ((size_t)(t0 + ut) * n_v_heads + hv) * 128u + row0 + uc8;
            reinterpret_cast<float4*>(od)[0] = *reinterpret_cast<const float4*>(&sm_O[ut][uc8]);
            reinterpret_cast<float4*>(od)[1] = *reinterpret_cast<const float4*>(&sm_O[ut][uc8 + 4]);
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 128 + tid;
            *reinterpret_cast<uint4*>(&sm_X[idx >> 4][(idx & 15) << 3]) = reinterpret_cast<const uint4*>(Kc)[idx];
        }
        __syncthreads();

        int d_off = wn * 64;
        for (int ds = 0; ds < 64; ds += 16) {
            int d0 = d_off + ds;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> su;
            wmma::fill_fragment(su, 0.0f);
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
                wmma::load_matrix_sync(a, &sm_Ut[m0][kk], 32);
                wmma::load_matrix_sync(b, &sm_X[kk][d0], 128);
                wmma::mma_sync(su, a, b, su);
            }
            wmma::store_matrix_sync(sm_tile[wid], su, 16, wmma::mem_row_major);
            for (int idx = lane; idx < 256; idx += 32) {
                int r = m0 + (idx >> 4);
                int dc = d0 + (idx & 15);
                float nv = fmaf(sm_S[r][dc], dec, sm_tile[wid][idx]);
                sm_S[r][dc] = nv;
                sm_Sh[r][dc] = __float2half(nv);
            }
        }
        __syncthreads();
    }

    if (state_f16) {
        __half* ssm_h = reinterpret_cast<__half*>(ssm_state);
        for (int r = 0; r < 32; ++r) {
            ssm_h[h_off + (size_t)(row0 + r) * 128u + tid] = __float2half(sm_S[r][tid]);
        }
    } else {
        for (int r = 0; r < 32; ++r) {
            ssm_state[h_off + (size_t)(row0 + r) * 128u + tid] = sm_S[r][tid];
        }
    }
}

static __half* g_cu_gdn_w = nullptr;
static __half* g_cu_gdn_u = nullptr;
static __half* g_cu_gdn_q = nullptr;
static __half* g_cu_gdn_k = nullptr;
static __half* g_cu_gdn_m = nullptr;
static float* g_cu_gdn_dec = nullptr;
static size_t g_cu_gdn_cap = 0;

static bool cu_ensure_gdn_scratch(size_t n_hv_chunks) {
    if (n_hv_chunks <= g_cu_gdn_cap) return true;
    if (g_cu_gdn_w) cudaFree(g_cu_gdn_w);
    if (g_cu_gdn_u) cudaFree(g_cu_gdn_u);
    if (g_cu_gdn_q) cudaFree(g_cu_gdn_q);
    if (g_cu_gdn_k) cudaFree(g_cu_gdn_k);
    if (g_cu_gdn_m) cudaFree(g_cu_gdn_m);
    if (g_cu_gdn_dec) cudaFree(g_cu_gdn_dec);
    g_cu_gdn_w = g_cu_gdn_u = g_cu_gdn_q = g_cu_gdn_k = g_cu_gdn_m = nullptr;
    g_cu_gdn_dec = nullptr;
    g_cu_gdn_cap = 0;
    if (cudaMalloc(&g_cu_gdn_w, n_hv_chunks * 4096u * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_u, n_hv_chunks * 4096u * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_q, n_hv_chunks * 4096u * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_k, n_hv_chunks * 4096u * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_m, n_hv_chunks * 1024u * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_dec, n_hv_chunks * sizeof(float)) != cudaSuccess) return false;
    g_cu_gdn_cap = n_hv_chunks;
    return true;
}

}

extern "C" int rad_cuda_try_gemm_f32_w16(void* s_v, const float* w, const float* x, float* y, int n, int k, int b) {
    if (b < 1 || b > 16 || (k & 7) != 0 || (size_t)n * (size_t)k < 32768u) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    __half* wh = cu_f16w_get(s, w, n, k);
    if (!wh) return 1;
    dim3 g((n + 7) / 8);
    dim3 th(256);
    switch (b) {
        case 1: cu_opt_gemm_f16w_f32x_nt_k<1><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 2: cu_opt_gemm_f16w_f32x_nt_k<2><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 3: cu_opt_gemm_f16w_f32x_nt_k<3><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 4: cu_opt_gemm_f16w_f32x_nt_k<4><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 5: cu_opt_gemm_f16w_f32x_nt_k<5><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 6: cu_opt_gemm_f16w_f32x_nt_k<6><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 7: cu_opt_gemm_f16w_f32x_nt_k<7><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 8: cu_opt_gemm_f16w_f32x_nt_k<8><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 9: cu_opt_gemm_f16w_f32x_nt_k<9><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 10: cu_opt_gemm_f16w_f32x_nt_k<10><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 11: cu_opt_gemm_f16w_f32x_nt_k<11><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 12: cu_opt_gemm_f16w_f32x_nt_k<12><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 13: cu_opt_gemm_f16w_f32x_nt_k<13><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 14: cu_opt_gemm_f16w_f32x_nt_k<14><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 15: cu_opt_gemm_f16w_f32x_nt_k<15><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        case 16: cu_opt_gemm_f16w_f32x_nt_k<16><<<g, th, 0, s>>>(wh, x, y, n, k); return 0;
        default: return 1;
    }
}

extern "C" int rad_cuda_gdn_recur_norm_gate_b1_128(
    void* s_v, const float* qkv_conv, const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* ssm_state,
    float* out, int n_k_heads, int n_v_heads, float eps)
{
    int sf16 = cu_gdn_state_f16_enabled();
    cu_gdn_recur_norm_gate_b1_128_k<<<dim3(n_v_heads), dim3(512), 0, (cudaStream_t)s_v>>>(
        qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, out, n_k_heads, n_v_heads, eps, sf16);
    return 0;
}

extern "C" int rad_cuda_gdn_recur_norm_gate_tree_128(
    void* s_v, const float* qkv_conv, const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* ssm_state, float* tree_ssm, const int* d_tree_parent,
    float* out, int n_k_heads, int n_v_heads, int b, float eps)
{
    int sf16 = cu_gdn_state_f16_enabled();
    cu_gdn_recur_norm_gate_tree_128_k<<<dim3(n_v_heads), dim3(512), 0, (cudaStream_t)s_v>>>(
        qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_state, tree_ssm, d_tree_parent,
        out, n_k_heads, n_v_heads, b, eps, sf16);
    return 0;
}

extern "C" int rad_cuda_gdn_recur_norm_gate_multi_128(
    void* s_v, const float* qkv_conv, const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* const* ssm_ptrs,
    float* out, int n_k_heads, int n_v_heads, int b, float eps)
{
    cudaStream_t s = (cudaStream_t)s_v;
    int sf16 = cu_gdn_state_f16_enabled();
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int conv_dim = nk * 256 + n_v_heads * 128;
    int v_dim = n_v_heads * 128;
    int off = 0;
    while (off < b) {
        int cnt = (b - off > 16) ? 16 : (b - off);
        CuGdnMultiPtrs16 mp{};
        for (int i = 0; i < cnt; ++i) mp.p[i] = ssm_ptrs[off + i];
        cu_gdn_recur_norm_gate_multi_128_k<<<dim3(n_v_heads, cnt), dim3(512), 0, s>>>(
            qkv_conv + (size_t)off * conv_dim, z + (size_t)off * v_dim,
            alpha + (size_t)off * n_v_heads, beta + (size_t)off * n_v_heads,
            ssm_a, ssm_dt, ssm_norm, mp, out + (size_t)off * v_dim,
            n_k_heads, n_v_heads, cnt, eps, sf16);
        off += cnt;
    }
    return 0;
}

extern "C" int rad_cuda_gdn_recur_chunk32(
    void* s_v, const float* qkv_conv, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, float* ssm_state, float* out,
    int n_k_heads, int n_v_heads, int head_dim, int b, float eps)
{
    if (head_dim != 128 || b < 32) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return 1;
    int n_chunks = (b + 31) / 32;
    if (!cu_ensure_gdn_scratch((size_t)n_v_heads * (size_t)n_chunks)) return 1;
    int sf16 = cu_gdn_state_f16_enabled();
    cu_gdn_chunk32_prep_wmma_k<<<dim3(n_chunks, n_v_heads), dim3(128), 0, s>>>(
        qkv_conv, alpha, beta, ssm_a, ssm_dt,
        g_cu_gdn_w, g_cu_gdn_u, g_cu_gdn_q, g_cu_gdn_k, g_cu_gdn_m, g_cu_gdn_dec,
        n_k_heads, n_v_heads, b, n_chunks, fabsf(eps));
    cu_gdn_chunk32_state_wmma_k<<<dim3(4, n_v_heads), dim3(128), 0, s>>>(
        g_cu_gdn_w, g_cu_gdn_u, g_cu_gdn_q, g_cu_gdn_k, g_cu_gdn_m, g_cu_gdn_dec,
        ssm_state, out, n_v_heads, b, n_chunks, sf16);
    return 0;
}

namespace {

__global__ void cu_dflash2_conv_k(
    const float* __restrict__ hidden,
    const float* __restrict__ dynamic,
    const float* __restrict__ base_kernel,
    float* __restrict__ out,
    int n_embd, int block_size, int group_size, int side)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y;
    if (c >= n_embd) return;
    int pos_in_blk = bt % block_size;
    int n_groups = n_embd / group_size;
    int g = c / group_size;
    const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[(size_t)bt * n_embd + c];
    float v1 = (pos_in_blk > 0) ? hidden[(size_t)(bt - 1) * n_embd + c] : 0.0f;
    out[(size_t)bt * n_embd + c] = w0 * v0 + w1 * v1;
}

__global__ void cu_dflash2_conv_add_k(
    const float* __restrict__ hidden,
    const float* __restrict__ dynamic,
    const float* __restrict__ base_kernel,
    float* __restrict__ x_inout,
    int n_embd, int block_size, int group_size, int side)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y;
    if (c >= n_embd) return;
    int pos_in_blk = bt % block_size;
    int n_groups = n_embd / group_size;
    int g = c / group_size;
    const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[(size_t)bt * n_embd + c];
    float v1 = (pos_in_blk > 0) ? hidden[(size_t)(bt - 1) * n_embd + c] : 0.0f;
    x_inout[(size_t)bt * n_embd + c] += w0 * v0 + w1 * v1;
}

__global__ void cu_dflash2_select_path_k(
    const int* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const float* __restrict__ h_proj,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    int* __restrict__ d_draft_toks,
    int* __restrict__ d_best_b,
    int K_len, int rank, float softcap, float evict_alpha)
{
    int tid = threadIdx.x;
    int u = blockIdx.x;
    int* out_toks = d_draft_toks + u * K_len;
    const int* cids = cand_ids + u * (K_len - 1) * 16;
    const float* cvals = cand_vals + u * (K_len - 1) * 16;
    const float* hp_base = h_proj + (size_t)u * (K_len - 1) * rank;

    __shared__ float cond_s[256];
    __shared__ float scores_s[16];
    __shared__ int prev_tok;
    __shared__ float p_cum;
    __shared__ float e_emit;
    __shared__ float e2;
    __shared__ float e3;
    __shared__ float e4;
    __shared__ float e6;

    if (tid == 0) {
        prev_tok = out_toks[0];
        p_cum = 1.0f;
        e_emit = 1.0f;
        e2 = 1.0f;
        e3 = 1.0f;
        e4 = 1.0f;
        e6 = 1.0f;
    }
    __syncthreads();

    for (int slot = 1; slot < K_len; ++slot) {
        int pt = prev_tok;
        const float* hp = hp_base + (size_t)(slot - 1) * rank;
        const uint16_t* pb = pred_cb + (size_t)pt * rank;
        if (tid < rank) {
            cond_s[tid] = opt_bf16_f32(pb[tid]) * hp[tid];
        }
        __syncthreads();

        int cand_idx = tid >> 4;
        int lane16 = tid & 15;
        int cid = cids[(slot - 1) * 16 + cand_idx];
        const uint16_t* sb = succ_cb + (size_t)cid * rank;
        float dot = 0.0f;
        if ((rank & 3) == 0) {
            const uint2* sb2 = reinterpret_cast<const uint2*>(sb);
            const float4* cs4 = reinterpret_cast<const float4*>(cond_s);
            int rank4 = rank >> 2;
            for (int r4 = lane16; r4 < rank4; r4 += 16) {
                uint2 w = sb2[r4];
                float4 c = cs4[r4];
                dot = fmaf(opt_bf16_f32((uint16_t)(w.x & 0xFFFFu)), c.x, dot);
                dot = fmaf(opt_bf16_f32((uint16_t)(w.x >> 16)), c.y, dot);
                dot = fmaf(opt_bf16_f32((uint16_t)(w.y & 0xFFFFu)), c.z, dot);
                dot = fmaf(opt_bf16_f32((uint16_t)(w.y >> 16)), c.w, dot);
            }
        } else {
            for (int r = lane16; r < rank; r += 16) {
                dot = fmaf(opt_bf16_f32(sb[r]), cond_s[r], dot);
            }
        }
        uint32_t m16 = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_down_sync(m16, dot, off, 16);
        }
        if (lane16 == 0) {
            float sc = cvals[(slot - 1) * 16 + cand_idx] + dot;
            if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
            scores_s[cand_idx] = sc;
        }
        __syncthreads();

        if (tid < 16) {
            float my_s = scores_s[tid];
            float bv = my_s;
            int bi = tid;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0x0000ffffu, bv, off, 16);
                int oi = __shfl_down_sync(0x0000ffffu, bi, off, 16);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            float max_s = __shfl_sync(0x0000ffffu, bv, 0, 16);
            float se = exp2f((my_s - max_s) * 1.4426950408889634f);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                se += __shfl_down_sync(0x0000ffffu, se, off, 16);
            }
            if (tid == 0) {
                int chosen = cids[(slot - 1) * 16 + bi];
                out_toks[slot] = chosen;
                prev_tok = chosen;
                if (d_best_b && u == 0 && evict_alpha > 0.0f) {
                    float p_slot = fminf(1.0f, (1.0f / fmaxf(se, 1.0f)) * evict_alpha);
                    p_cum *= p_slot;
                    e_emit += p_cum;
                    if (slot == 1) e2 = e_emit;
                    if (slot == 2) e3 = e_emit;
                    if (slot == 3) e4 = e_emit;
                    if (slot == 5) e6 = e_emit;
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && d_best_b && u == 0) {
        int best_b = K_len;
        if (evict_alpha > 0.0f && K_len == 8) {
            float r2 = e2 / 12.6f;
            float r3 = e3 / 14.0f;
            float r4 = e4 / 15.2f;
            float r6 = e6 / 18.0f;
            float r8 = e_emit / 20.4f;
            float br = r2;
            best_b = 2;
            if (r3 > br) { br = r3; best_b = 3; }
            if (r4 > br) { br = r4; best_b = 4; }
            if (r6 > br) { br = r6; best_b = 6; }
            if (r8 > br) { best_b = 8; }
        }
        d_best_b[0] = best_b;
    }
}

__global__ void cu_dflash2_select_tree_k(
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
    int K_len, int tree_b, int rank, float softcap, float evict_alpha)
{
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

    float log_a = (evict_alpha > 0.0f) ? logf(fminf(evict_alpha, 1.0f)) : 0.0f;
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
                float ov = __shfl_down_sync(0xffffffffu, bv, off);
                int oi = __shfl_down_sync(0xffffffffu, bi, off);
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
            if (tid < rank) cond_s[tid] = opt_bf16_f32(pb[tid]) * hp[tid];
            __syncthreads();
            int cand_idx = tid >> 4;
            int lane16 = tid & 15;
            int cid = cand_ids[(slot - 1) * 16 + cand_idx];
            const uint16_t* sb = succ_cb + (size_t)cid * rank;
            float dot = 0.0f;
            for (int r = lane16; r < rank; r += 16) {
                dot = fmaf(opt_bf16_f32(sb[r]), cond_s[r], dot);
            }
            uint32_t m16 = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
            dot += __shfl_down_sync(m16, dot, 8, 16);
            dot += __shfl_down_sync(m16, dot, 4, 16);
            dot += __shfl_down_sync(m16, dot, 2, 16);
            dot += __shfl_down_sync(m16, dot, 1, 16);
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
                e_emit += fminf(1.0f, expf(node_lp[i] + (float)node_dep[i] * log_a));
                int b_now = i + 1;
                float cost = 0.0f;
                if (b_now == 2) cost = 11.0f;
                else if (b_now == 4) cost = 11.8f;
                else if (b_now == 6) cost = 12.6f;
                else if (b_now == 8) cost = 13.4f;
                else if (b_now == 12) cost = 14.8f;
                else if (b_now == 16) cost = 16.2f;
                else if (b_now == 20) cost = 18.0f;
                else if (b_now == 24) cost = 19.6f;
                else if (b_now == 32) cost = 23.0f;
                if (cost > 0.0f) {
                    float rate = e_emit / cost;
                    if (rate > best_rate) {
                        best_rate = rate;
                        best_b = b_now;
                    }
                }
            }
        }
        d_best_b[0] = best_b;
    }
}

struct q8_1_blk_opt {
    float d;
    int s;
    int32_t q[8];
};

static __device__ __forceinline__ size_t opt_q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
}

static __device__ __forceinline__ float opt_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ int opt_warp_isum(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ void opt_store_q8_1_warp(q8_1_blk_opt* dst, float v, int lane) {
    float amax = opt_warp_max(fabsf(v));
    float d = amax / 127.0f;
    float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv_q);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    int qsum = opt_warp_isum(qi);
    reinterpret_cast<int8_t*>(dst->q)[lane] = (int8_t)qi;
    if (lane == 0) {
        dst->d = d;
        dst->s = qsum;
    }
}

__global__ void cu_moe_gu_act_wmma_q4_0_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const q8_1_blk_opt* __restrict__ xq,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    q8_1_blk_opt* __restrict__ act_q8,
    int n_ff, int k_dim, int topk, int act_kind)
{
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 64;
    if (row_base >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_ld = tid >> 2;
    int c_ld = tid & 3;
    int nblk = k_dim >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = opt_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg_e = w_gate_exps + (size_t)eid * ebytes;
    const uint8_t* wu_e = w_up_exps + (size_t)eid * ebytes;
    const uint8_t* wg_r0 = wg_e + (size_t)(row_base + r_ld) * rbytes;
    const uint8_t* wu_r0 = wu_e + (size_t)(row_base + r_ld) * rbytes;
    const uint8_t* wg_r1 = wg_e + (size_t)(row_base + r_ld + 32) * rbytes;
    const uint8_t* wu_r1 = wu_e + (size_t)(row_base + r_ld + 32) * rbytes;
    const __half* gd_r0 = reinterpret_cast<const __half*>(wg_r0 + (size_t)nblk * 16u);
    const __half* ud_r0 = reinterpret_cast<const __half*>(wu_r0 + (size_t)nblk * 16u);
    const __half* gd_r1 = reinterpret_cast<const __half*>(wg_r1 + (size_t)nblk * 16u);
    const __half* ud_r1 = reinterpret_cast<const __half*>(wu_r1 + (size_t)nblk * 16u);

    __shared__ __half sm_x[16][40];
    __shared__ __half sm_wg[64][40];
    __shared__ __half sm_wu[64][40];
    __shared__ float sm_g[16][64];
    __shared__ float sm_u[16][64];
    __shared__ int sm_pairs[16];

    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_u;
        wmma::fill_fragment(acc_g, 0.0f);
        wmma::fill_fragment(acc_u, 0.0f);
        int tok_ld = (r_ld < cnt) ? (sm_pairs[r_ld] / topk) : 0;

        for (int bi = 0; bi < nblk; ++bi) {
            uint32_t pg0 = reinterpret_cast<const uint32_t*>(wg_r0 + (size_t)bi * 16u)[c_ld];
            uint32_t pu0 = reinterpret_cast<const uint32_t*>(wu_r0 + (size_t)bi * 16u)[c_ld];
            float dg0 = __half2float(gd_r0[bi]), du0 = __half2float(ud_r0[bi]);
            uint32_t pg1 = reinterpret_cast<const uint32_t*>(wg_r1 + (size_t)bi * 16u)[c_ld];
            uint32_t pu1 = reinterpret_cast<const uint32_t*>(wu_r1 + (size_t)bi * 16u)[c_ld];
            float dg1 = __half2float(gd_r1[bi]), du1 = __half2float(ud_r1[bi]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t bg0 = (uint8_t)((pg0 >> (j * 8)) & 0xFFu);
                uint8_t bu0 = (uint8_t)((pu0 >> (j * 8)) & 0xFFu);
                sm_wg[r_ld][c_ld * 4 + j] = __float2half((float)((int)(bg0 & 0xFu) - 8) * dg0);
                sm_wg[r_ld][16 + c_ld * 4 + j] = __float2half((float)((int)(bg0 >> 4) - 8) * dg0);
                sm_wu[r_ld][c_ld * 4 + j] = __float2half((float)((int)(bu0 & 0xFu) - 8) * du0);
                sm_wu[r_ld][16 + c_ld * 4 + j] = __float2half((float)((int)(bu0 >> 4) - 8) * du0);
                uint8_t bg1 = (uint8_t)((pg1 >> (j * 8)) & 0xFFu);
                uint8_t bu1 = (uint8_t)((pu1 >> (j * 8)) & 0xFFu);
                sm_wg[r_ld + 32][c_ld * 4 + j] = __float2half((float)((int)(bg1 & 0xFu) - 8) * dg1);
                sm_wg[r_ld + 32][16 + c_ld * 4 + j] = __float2half((float)((int)(bg1 >> 4) - 8) * dg1);
                sm_wu[r_ld + 32][c_ld * 4 + j] = __float2half((float)((int)(bu1 & 0xFu) - 8) * du1);
                sm_wu[r_ld + 32][16 + c_ld * 4 + j] = __float2half((float)((int)(bu1 >> 4) - 8) * du1);
            }
            if (r_ld < 16) {
                if (r_ld < cnt) {
                    const q8_1_blk_opt& xb = xq[(size_t)tok_ld * nblk + bi];
                    float xd = xb.d;
                    int32_t qlo = xb.q[c_ld];
                    int32_t qhi = xb.q[4 + c_ld];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sm_x[r_ld][c_ld * 4 + j] = __float2half(xd * (float)(int8_t)((qlo >> (j * 8)) & 0xFF));
                        sm_x[r_ld][16 + c_ld * 4 + j] = __float2half(xd * (float)(int8_t)((qhi >> (j * 8)) & 0xFF));
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sm_x[r_ld][c_ld * 4 + j] = __float2half(0.0f);
                        sm_x[r_ld][16 + c_ld * 4 + j] = __float2half(0.0f);
                    }
                }
            }
            __syncthreads();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fbg;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fbu;
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::load_matrix_sync(fa, &sm_x[0][kk], 40);
                wmma::load_matrix_sync(fbg, &sm_wg[wid * 16][kk], 40);
                wmma::load_matrix_sync(fbu, &sm_wu[wid * 16][kk], 40);
                wmma::mma_sync(acc_g, fa, fbg, acc_g);
                wmma::mma_sync(acc_u, fa, fbu, acc_u);
            }
            __syncthreads();
        }
        wmma::store_matrix_sync(&sm_g[0][wid * 16], acc_g, 64, wmma::mem_row_major);
        wmma::store_matrix_sync(&sm_u[0][wid * 16], acc_u, 64, wmma::mem_row_major);
        __syncthreads();
        for (int m = wid; m < cnt; m += 4) {
            int pr = sm_pairs[m];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int col = h * 32 + lane;
                float g = sm_g[m][col];
                float u = sm_u[m][col];
                float act = (act_kind == 1)
                    ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + expf(-g)));
                opt_store_q8_1_warp(act_q8 + (size_t)pr * ff_nblk + (size_t)n_tile * 2u + h, act * u, lane);
            }
        }
        __syncthreads();
    }
}

__global__ void cu_moe_dn_wmma_q4_0_k(
    const uint8_t* __restrict__ w_down_exps,
    const q8_1_blk_opt* __restrict__ act_q8,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk)
{
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 64;
    if (row_base >= n_embd || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_ld = tid >> 2;
    int c_ld = tid & 3;
    int nblk = n_ff >> 5;
    size_t rbytes = opt_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_embd * rbytes;
    const uint8_t* wd_e = w_down_exps + (size_t)eid * ebytes;
    const uint8_t* wd_r0 = wd_e + (size_t)(row_base + r_ld) * rbytes;
    const uint8_t* wd_r1 = wd_e + (size_t)(row_base + r_ld + 32) * rbytes;
    const __half* dd_r0 = reinterpret_cast<const __half*>(wd_r0 + (size_t)nblk * 16u);
    const __half* dd_r1 = reinterpret_cast<const __half*>(wd_r1 + (size_t)nblk * 16u);

    __shared__ __half sm_x[16][40];
    __shared__ __half sm_w[64][40];
    __shared__ float sm_out[16][64];
    __shared__ int sm_pairs[16];

    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        int pr_ld = (r_ld < cnt) ? sm_pairs[r_ld] : 0;

        for (int bi = 0; bi < nblk; ++bi) {
            uint32_t pw0 = reinterpret_cast<const uint32_t*>(wd_r0 + (size_t)bi * 16u)[c_ld];
            float dw0 = __half2float(dd_r0[bi]);
            uint32_t pw1 = reinterpret_cast<const uint32_t*>(wd_r1 + (size_t)bi * 16u)[c_ld];
            float dw1 = __half2float(dd_r1[bi]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t bw0 = (uint8_t)((pw0 >> (j * 8)) & 0xFFu);
                sm_w[r_ld][c_ld * 4 + j] = __float2half((float)((int)(bw0 & 0xFu) - 8) * dw0);
                sm_w[r_ld][16 + c_ld * 4 + j] = __float2half((float)((int)(bw0 >> 4) - 8) * dw0);
                uint8_t bw1 = (uint8_t)((pw1 >> (j * 8)) & 0xFFu);
                sm_w[r_ld + 32][c_ld * 4 + j] = __float2half((float)((int)(bw1 & 0xFu) - 8) * dw1);
                sm_w[r_ld + 32][16 + c_ld * 4 + j] = __float2half((float)((int)(bw1 >> 4) - 8) * dw1);
            }
            if (r_ld < 16) {
                if (r_ld < cnt) {
                    const q8_1_blk_opt& xb = act_q8[(size_t)pr_ld * nblk + bi];
                    float xd = xb.d;
                    int32_t qlo = xb.q[c_ld];
                    int32_t qhi = xb.q[4 + c_ld];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sm_x[r_ld][c_ld * 4 + j] = __float2half(xd * (float)(int8_t)((qlo >> (j * 8)) & 0xFF));
                        sm_x[r_ld][16 + c_ld * 4 + j] = __float2half(xd * (float)(int8_t)((qhi >> (j * 8)) & 0xFF));
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sm_x[r_ld][c_ld * 4 + j] = __float2half(0.0f);
                        sm_x[r_ld][16 + c_ld * 4 + j] = __float2half(0.0f);
                    }
                }
            }
            __syncthreads();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::load_matrix_sync(fa, &sm_x[0][kk], 40);
                wmma::load_matrix_sync(fb, &sm_w[wid * 16][kk], 40);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            __syncthreads();
        }
        wmma::store_matrix_sync(&sm_out[0][wid * 16], acc, 64, wmma::mem_row_major);
        __syncthreads();
        for (int m = wid; m < cnt; m += 4) {
            int pr = sm_pairs[m];
            float wt = d_wtop[pr];
            if (slots_f16 != nullptr) {
                __half* dst = slots_f16 + (size_t)pr * n_embd + row_base;
                dst[lane] = __float2half(wt * sm_out[m][lane]);
                dst[lane + 32] = __float2half(wt * sm_out[m][lane + 32]);
            } else {
                float* dst = out_f32 + (size_t)(pr / topk) * n_embd + row_base;
                atomicAdd(&dst[lane], wt * sm_out[m][lane]);
                atomicAdd(&dst[lane + 32], wt * sm_out[m][lane + 32]);
            }
        }
        __syncthreads();
    }
}

__global__ void cu_moe_slot_reduce_f16_k(
    const __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    int n_embd, int topk, int b_cnt)
{
    int idx4 = blockIdx.x * 256 + threadIdx.x;
    int tok = blockIdx.y;
    int n4 = n_embd >> 2;
    if (idx4 >= n4 || tok >= b_cnt) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t base_p = (size_t)tok * (size_t)topk;
    for (int k = 0; k < topk; ++k) {
        uint2 v = reinterpret_cast<const uint2*>(slots_f16 + (base_p + (size_t)k) * (size_t)n_embd)[idx4];
        const __half2* h = reinterpret_cast<const __half2*>(&v);
        float2 f0 = __half22float2(h[0]);
        float2 f1 = __half22float2(h[1]);
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
    }
    reinterpret_cast<float4*>(out_f32 + (size_t)tok * (size_t)n_embd)[idx4] = make_float4(s0, s1, s2, s3);
}

static __half* g_cu_moe_slots_f16 = nullptr;
static size_t g_cu_moe_slots_cap = 0;

static __device__ __forceinline__ float opt_warp_sum_fa(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void cu_gqa_prefill_tc_dh256_k(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
    const int* __restrict__ d_mask, float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int swa_window, float softcap, int use_mask)
{
    int h = blockIdx.x;
    int q0 = blockIdx.y * 16;
    if (h >= n_head || q0 >= b_cnt) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kh = h * n_head_kv / n_head;
    int stride_q = n_head * 256;
    int stride_kv = n_head_kv * 256;
    const float LOG2E = 1.4426950408889634f;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : LOG2E);

    __shared__ __half sm_q[16][256];
    __shared__ __half sm_kv[32][256];
    __shared__ float sm_o[16][256];
    __shared__ float sm_s0[16][32];
    __shared__ float sm_s1[16][32];
    __shared__ __half sm_p[16][32];
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_eo[16];

    for (int idx4 = tid; idx4 < 16 * 64; idx4 += 128) {
        int r = idx4 >> 6;
        int d = (idx4 & 63) * 4;
        int gt = q0 + r;
        if (gt < b_cnt) {
            float4 fv = *reinterpret_cast<const float4*>(q + (size_t)gt * stride_q + (size_t)h * 256 + d);
            sm_q[r][d + 0] = __float2half(fv.x * q_scale);
            sm_q[r][d + 1] = __float2half(fv.y * q_scale);
            sm_q[r][d + 2] = __float2half(fv.z * q_scale);
            sm_q[r][d + 3] = __float2half(fv.w * q_scale);
        } else {
            sm_q[r][d + 0] = __float2half(0.0f);
            sm_q[r][d + 1] = __float2half(0.0f);
            sm_q[r][d + 2] = __float2half(0.0f);
            sm_q[r][d + 3] = __float2half(0.0f);
        }
        sm_o[r][d + 0] = 0.0f;
        sm_o[r][d + 1] = 0.0f;
        sm_o[r][d + 2] = 0.0f;
        sm_o[r][d + 3] = 0.0f;
    }
    if (tid < 16) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
    }
    __syncthreads();

    int min_q_pos = pos0 + q0;
    int max_q_pos = pos0 + min(q0 + 15, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window) ? ((min_q_pos + 1 - swa_window) & ~31) : 0;
    int k_end = max_q_pos + 1;
    int kc_tile = wid >> 1;
    int dh_half = wid & 1;

    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        int klim = min(32, k_end - k0);
        for (int idx8 = tid; idx8 < 32 * 32; idx8 += 128) {
            int r = idx8 >> 5;
            int d = (idx8 & 31) * 8;
            if (r < klim) {
                size_t off = (size_t)(k0 + r) * stride_kv + (size_t)kh * 256 + d;
                *reinterpret_cast<uint4*>(&sm_kv[r][d]) = *reinterpret_cast<const uint4*>(kc + off);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv[r][d]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        int db_beg = dh_half * 8;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d_off = (db_beg + db) * 16;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> k_frag;
            wmma::load_matrix_sync(q_frag, &sm_q[0][d_off], 256);
            wmma::load_matrix_sync(k_frag, &sm_kv[kc_tile * 16][d_off], 256);
            wmma::mma_sync(s_frag, q_frag, k_frag, s_frag);
        }
        if (dh_half == 0) wmma::store_matrix_sync(&sm_s0[0][kc_tile * 16], s_frag, 32, wmma::mem_row_major);
        else wmma::store_matrix_sync(&sm_s1[0][kc_tile * 16], s_frag, 32, wmma::mem_row_major);
        __syncthreads();

        for (int idx8 = tid; idx8 < 32 * 32; idx8 += 128) {
            int r = idx8 >> 5;
            int d = (idx8 & 31) * 8;
            if (r < klim) {
                size_t off = (size_t)(k0 + r) * stride_kv + (size_t)kh * 256 + d;
                *reinterpret_cast<uint4*>(&sm_kv[r][d]) = *reinterpret_cast<const uint4*>(vc + off);
            } else {
                *reinterpret_cast<uint4*>(&sm_kv[r][d]) = make_uint4(0, 0, 0, 0);
            }
        }

        int ks = k0 + lane;
        bool k_ok = (lane < klim);
        if (k_ok && use_mask && ks >= pos0 && ks < pos0 + b_cnt && d_mask[ks - pos0] == 0) k_ok = false;

        int rbase = wid * 4;
        for (int r = 0; r < 4; ++r) {
            int row = rbase + r;
            int gt = q0 + row;
            int qpos = pos0 + gt;
            int win_lo = (swa_window > 0 && qpos + 1 > swa_window) ? (qpos + 1 - swa_window) : 0;
            bool valid = (gt < b_cnt) && k_ok && (ks <= qpos) && (ks >= win_lo);
            float sc = -1e30f;
            if (valid) {
                sc = sm_s0[row][lane] + sm_s1[row][lane];
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * LOG2E;
            }
            float mt = opt_warp_max(sc);
            float m_old = sm_m[row];
            float m_new = fmaxf(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2f(m_old - m_new) : 1.0f) : 0.0f;
            float pv = (valid && m_new > -1e29f) ? exp2f(sc - m_new) : 0.0f;
            float lsum = opt_warp_sum_fa(pv);
            sm_p[row][lane] = __float2half(pv);
            if (lane == 0) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        __syncthreads();

        for (int idx4 = tid; idx4 < 16 * 64; idx4 += 128) {
            int r = idx4 >> 6;
            int d = (idx4 & 63) * 4;
            float eo = sm_eo[r];
            if (eo != 1.0f) {
                sm_o[r][d + 0] *= eo;
                sm_o[r][d + 1] *= eo;
                sm_o[r][d + 2] *= eo;
                sm_o[r][d + 3] *= eo;
            }
        }
        __syncthreads();

        int col_base = wid * 64;
#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
            int c_off = col_base + cb * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
            wmma::load_matrix_sync(o_frag, &sm_o[0][c_off], 256, wmma::mem_row_major);
#pragma unroll
            for (int ks_i = 0; ks_i < 2; ++ks_i) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> p_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> v_frag;
                wmma::load_matrix_sync(p_frag, &sm_p[0][ks_i * 16], 32);
                wmma::load_matrix_sync(v_frag, &sm_kv[ks_i * 16][c_off], 256);
                wmma::mma_sync(o_frag, p_frag, v_frag, o_frag);
            }
            wmma::store_matrix_sync(&sm_o[0][c_off], o_frag, 256, wmma::mem_row_major);
        }
        __syncthreads();
    }

    for (int idx4 = tid; idx4 < 16 * 64; idx4 += 128) {
        int r = idx4 >> 6;
        int d = (idx4 & 63) * 4;
        int gt = q0 + r;
        if (gt < b_cnt) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            float4 ov = make_float4(
                sm_o[r][d + 0] * inv_l, sm_o[r][d + 1] * inv_l,
                sm_o[r][d + 2] * inv_l, sm_o[r][d + 3] * inv_l);
            *reinterpret_cast<float4*>(out + (size_t)gt * stride_q + (size_t)h * 256 + d) = ov;
        }
    }
}

}

extern "C" int rad_cuda_gqa_prefill_tc_dh256(
    void* s_v, const float* q, const uint16_t* kc, const uint16_t* vc,
    const int* d_attn_mask, float* out, int pos0, int b, int n_head, int n_head_kv,
    int swa_window, float softcap, int use_mask)
{
    cu_gqa_prefill_tc_dh256_k<<<dim3(n_head, (b + 15) / 16), dim3(128), 0, (cudaStream_t)s_v>>>(
        q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
        d_attn_mask, out, pos0, b, n_head, n_head_kv, swa_window, softcap, use_mask);
    return 0;
}

extern "C" int rad_cuda_moe_gu_act_wmma_q4_0(
    void* s_v, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    void* act_q8, int n_ff, int k_dim, int topk, int gy, int act_kind)
{
    cu_moe_gu_act_wmma_q4_0_k<<<dim3((n_ff + 63) / 64, gy), dim3(128), 0, (cudaStream_t)s_v>>>(
        w_gate_exps, w_up_exps, reinterpret_cast<const q8_1_blk_opt*>(xq),
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        reinterpret_cast<q8_1_blk_opt*>(act_q8), n_ff, k_dim, topk, act_kind);
    return 0;
}

extern "C" int rad_cuda_moe_dn_wmma_q4_0(
    void* s_v, const uint8_t* w_down_exps, const void* act_q8, const float* d_wtop,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    float* out_f32, int n_embd, int n_ff, int topk, int gy, int total_pairs)
{
    cudaStream_t s = (cudaStream_t)s_v;
    size_t need = (size_t)total_pairs * (size_t)n_embd;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    bool capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
    if (!capturing && need > g_cu_moe_slots_cap) {
        if (g_cu_moe_slots_f16) (void)cudaFree(g_cu_moe_slots_f16);
        size_t alloc_n = need < (4096ULL * 2048ULL) ? (4096ULL * 2048ULL) : need;
        (void)cudaMalloc(&g_cu_moe_slots_f16, alloc_n * sizeof(__half));
        g_cu_moe_slots_cap = alloc_n;
    }
    __half* slots_ptr = ((n_embd & 3) == 0 && topk > 0 && (total_pairs % topk) == 0 && g_cu_moe_slots_cap >= need) ? g_cu_moe_slots_f16 : nullptr;
    cu_moe_dn_wmma_q4_0_k<<<dim3((n_embd + 63) / 64, gy), dim3(128), 0, s>>>(
        w_down_exps, reinterpret_cast<const q8_1_blk_opt*>(act_q8), d_wtop,
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk);
    if (slots_ptr != nullptr) {
        int b_cnt = total_pairs / topk;
        int n4 = n_embd >> 2;
        cu_moe_slot_reduce_f16_k<<<dim3((n4 + 255) / 256, b_cnt), dim3(256), 0, s>>>(
            slots_ptr, out_f32, n_embd, topk, b_cnt);
    }
    return 0;
}

extern "C" int rad_dflash2_conv(void* s_v, const float* hidden, const float* dynamic, const float* base_kernel, float* out, int n_embd, int block_size, int group_size, int side, int b_total) {
    cu_dflash2_conv_k<<<dim3((n_embd + 255) / 256, b_total), dim3(256), 0, (cudaStream_t)s_v>>>(
        hidden, dynamic, base_kernel, out, n_embd, block_size, group_size, side);
    return 0;
}

extern "C" int rad_dflash2_conv_add(void* s_v, const float* hidden, const float* dynamic, const float* base_kernel, float* x_inout, int n_embd, int block_size, int group_size, int side, int b_total) {
    cu_dflash2_conv_add_k<<<dim3((n_embd + 255) / 256, b_total), dim3(256), 0, (cudaStream_t)s_v>>>(
        hidden, dynamic, base_kernel, x_inout, n_embd, block_size, group_size, side);
    return 0;
}

extern "C" int rad_dflash2_select_path(void* s_v, const int* cand_ids, const float* cand_vals, const float* h_proj, const uint16_t* pred_cb, const uint16_t* succ_cb, int* d_draft_toks, int* d_best_b, int n_users, int K_len, int rank, float softcap, float evict_alpha) {
    cu_dflash2_select_path_k<<<dim3(n_users), dim3(256), 0, (cudaStream_t)s_v>>>(
        cand_ids, cand_vals, h_proj, pred_cb, succ_cb, d_draft_toks, d_best_b, K_len, rank, softcap, evict_alpha);
    return 0;
}

extern "C" int rad_dflash2_select_tree(void* s_v, const int* cand_ids, const float* cand_vals, const float* h_proj, const uint16_t* pred_cb, const uint16_t* succ_cb, int* d_tree_toks, int* d_tree_parent, int* d_tree_depth, uint32_t* d_tree_anc, int* d_best_b, int k_len, int tree_b, int rank, float softcap, float evict_alpha) {
    cu_dflash2_select_tree_k<<<dim3(1), dim3(256), 0, (cudaStream_t)s_v>>>(
        cand_ids, cand_vals, h_proj, pred_cb, succ_cb, d_tree_toks, d_tree_parent, d_tree_depth, d_tree_anc, d_best_b, k_len, tree_b, rank, softcap, evict_alpha);
    return 0;
}

__global__ void cu_gdn_conv_silu_d4_tile16_k(
    const float* __restrict__ qkv, const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    float* __restrict__ qkv_out, int conv_dim, int b_cnt)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * 16;
    if (c >= conv_dim || t0 >= b_cnt) return;
    float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
    size_t cd = (size_t)conv_dim;
    size_t cu = (size_t)c;
    float v0 = (t0 >= 3) ? qkv[(size_t)(t0 - 3) * cd + cu] : conv_state[(size_t)t0 * cd + cu];
    float v1 = (t0 >= 2) ? qkv[(size_t)(t0 - 2) * cd + cu] : conv_state[(size_t)(t0 + 1) * cd + cu];
    float v2 = (t0 >= 1) ? qkv[(size_t)(t0 - 1) * cd + cu] : conv_state[(size_t)(t0 + 2) * cd + cu];
    int tend = min(t0 + 16, b_cnt);
    for (int t = t0; t < tend; ++t) {
        float v3 = qkv[(size_t)t * cd + cu];
        float acc = fmaf(v0, w4.x, fmaf(v1, w4.y, fmaf(v2, w4.z, v3 * w4.w)));
        qkv_out[(size_t)t * cd + cu] = acc / (1.0f + __expf(-acc));
        v0 = v1; v1 = v2; v2 = v3;
    }
}

extern "C" int rad_cuda_gdn_conv_silu_d4_tile16(void* s_v, const float* qkv, const float* conv_w, const float* conv_state, float* qkv_out, int conv_dim, int b) {
    cu_gdn_conv_silu_d4_tile16_k<<<dim3((conv_dim + 255) / 256, (b + 15) / 16), dim3(256), 0, (cudaStream_t)s_v>>>(qkv, conv_w, conv_state, qkv_out, conv_dim, b);
    return 0;
}

extern "C" int rad_cuda_gdn_state_f16_flag() {
    return cu_gdn_state_f16_enabled();
}
