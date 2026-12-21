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
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
static __device__ __forceinline__ float opt_bf16_f32(uint16_t b) { return __uint_as_float(((uint32_t)b) << 16); }
static __device__ __forceinline__ float4 opt_load4_f16(const float* base, size_t elem_off, int lane) {
    uint2 v = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(base) + elem_off)[lane];
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}
static __device__ __forceinline__ void opt_store4_f16(float* base, size_t elem_off, int lane, float4 v) {
    uint2 u; __half2* h = reinterpret_cast<__half2*>(&u);
    h[0] = __float22half2_rn(make_float2(v.x, v.y)); h[1] = __float22half2_rn(make_float2(v.z, v.w));
    reinterpret_cast<uint2*>(reinterpret_cast<__half*>(base) + elem_off)[lane] = u;
}
static inline int cu_gdn_state_f16_enabled() {
    static int v = -1;
    if (v < 0) { const char* ev = getenv("RAD_GDN_STATE_F16"); v = (ev && ev[0] == '0') ? 0 : 1; }
    return v;
}
__global__ void cu_opt_f32_to_f16_k(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
template <int NT>
__global__ void cu_opt_gemm_f32w_f32x_nt_k(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int n, int k) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= n) return;
    int k4 = k >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * k);
    float acc[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) acc[m] = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 wv = w4[i]; int col = i * 4;
#pragma unroll
        for (int m = 0; m < NT; ++m) {
            float4 xv = reinterpret_cast<const float4*>(X + (size_t)m * k + col)[0];
            acc[m] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[m]))));
        }
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) { float s = opt_warp_sum(acc[m]); if (lane == 0) Y[(size_t)m * n + row] = s; }
}
template <int NT>
__global__ void cu_opt_gemm_f16w_f32x_nt_k(const __half* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int n, int k) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= n) return;
    int k8 = k >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)row * k);
    float acc[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) acc[m] = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 wv = w8[i]; const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]), w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
        int col = i * 8;
#pragma unroll
        for (int m = 0; m < NT; ++m) {
            const float4* xm = reinterpret_cast<const float4*>(X + (size_t)m * k + col);
            float4 x0 = xm[0], x1 = xm[1];
            acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[m]))));
            acc[m] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[m]))));
        }
    }
#pragma unroll
    for (int m = 0; m < NT; ++m) { float s = opt_warp_sum(acc[m]); if (lane == 0) Y[(size_t)m * n + row] = s; }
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
    int dev = 0, integ = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) (void)cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
    size_t free_b = 0, tot_b = 0;
    if (!integ && cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < tot * sizeof(__half) + (512ULL << 20)) return nullptr;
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
            float qq = opt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            float inv_q = rsqrtf(qq + aeps) * 0.08838834764831845f;
            sm_q[sg][lane] = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float kk = opt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float inv_k = rsqrtf(kk + aeps);
            sm_k[sg][lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
            if (lane == 0) {
                float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
                sm_sc[sg][0] = expf(sa * sp);
                sm_sc[sg][1] = 1.0f / (1.0f + expf(-beta[(size_t)t * n_v_heads + hv]));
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
                    for (int i = 0; i < 8; ++i) sr[i] = opt_load4_f16(src_b, p_off + h_off + (size_t)(row0 + i) * 128u, lane);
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
                float km = opt_warp_sum(sr[i].x * kv.x + sr[i].y * kv.y + sr[i].z * kv.z + sr[i].w * kv.w);
                float di = (v_arr[i] - km) * bv;
                sr[i].x = fmaf(kv.x, di, sr[i].x); sr[i].y = fmaf(kv.y, di, sr[i].y);
                sr[i].z = fmaf(kv.z, di, sr[i].z); sr[i].w = fmaf(kv.w, di, sr[i].w);
                yv[i] = opt_warp_sum(sr[i].x * qv.x + sr[i].y * qv.y + sr[i].z * qv.z + sr[i].w * qv.w);
            }
            if (lane == 0) {
                reinterpret_cast<float4*>(sm_y[ti] + row0)[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
                reinterpret_cast<float4*>(sm_y[ti] + row0)[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
            }
            if (((need_store >> (uint32_t)t) & 1ULL) != 0ULL) {
                if (state_f16) {
                    size_t p_off = (size_t)t * layer_elems;
#pragma unroll
                    for (int i = 0; i < 8; ++i) opt_store4_f16(tree_ssm, p_off + h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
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
            float ss = opt_warp_sum(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w);
            float inv = rsqrtf(ss * (1.0f / 128.0f) + aeps);
            float4 zv = reinterpret_cast<const float4*>(z + base)[lane];
            float gx = use_sig ? (1.0f / (1.0f + expf(-zv.x))) : (zv.x / (1.0f + expf(-zv.x)));
            float gy = use_sig ? (1.0f / (1.0f + expf(-zv.y))) : (zv.y / (1.0f + expf(-zv.y)));
            float gz = use_sig ? (1.0f / (1.0f + expf(-zv.z))) : (zv.z / (1.0f + expf(-zv.z)));
            float gw = use_sig ? (1.0f / (1.0f + expf(-zv.w))) : (zv.w / (1.0f + expf(-zv.w)));
            reinterpret_cast<float4*>(out + base)[lane] = make_float4(
                yo.x * inv * wv_norm.x * gx, yo.y * inv * wv_norm.y * gy,
                yo.z * inv * wv_norm.z * gz, yo.w * inv * wv_norm.w * gw);
        }
        if (t0 + 16 < b_cnt) __syncthreads();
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

static __device__ __forceinline__ float4 opt_ld4_raw_or_st(
    const uint16_t* __restrict__ raw_bf16,
    const float* __restrict__ conv_state,
    int st, size_t conv_dim, size_t ch_off, int lane)
{
    if (st < 0) {
        return reinterpret_cast<const float4*>(conv_state + (size_t)(st + 3) * conv_dim + ch_off)[lane];
    }
    uint2 u = reinterpret_cast<const uint2*>(raw_bf16 + (size_t)st * conv_dim + ch_off)[lane];
    return make_float4(
        opt_bf16_f32((uint16_t)(u.x & 0xffffu)),
        opt_bf16_f32((uint16_t)(u.x >> 16)),
        opt_bf16_f32((uint16_t)(u.y & 0xffffu)),
        opt_bf16_f32((uint16_t)(u.y >> 16)));
}

static __device__ __forceinline__ float4 opt_conv4_silu_step(
    float4 v0, float4 v1, float4 v2, float4 v3,
    float4 cw0, float4 cw1, float4 cw2, float4 cw3)
{
    float a0 = fmaf(v0.x, cw0.x, fmaf(v1.x, cw0.y, fmaf(v2.x, cw0.z, v3.x * cw0.w)));
    float a1 = fmaf(v0.y, cw1.x, fmaf(v1.y, cw1.y, fmaf(v2.y, cw1.z, v3.y * cw1.w)));
    float a2 = fmaf(v0.z, cw2.x, fmaf(v1.z, cw2.y, fmaf(v2.z, cw2.z, v3.z * cw2.w)));
    float a3 = fmaf(v0.w, cw3.x, fmaf(v1.w, cw3.y, fmaf(v2.w, cw3.z, v3.w * cw3.w)));
    return make_float4(
        a0 / (1.0f + __expf(-a0)),
        a1 / (1.0f + __expf(-a1)),
        a2 / (1.0f + __expf(-a2)),
        a3 / (1.0f + __expf(-a3)));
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
    int n_k_heads, int n_v_heads, int b_cnt, int n_chunks, float eps, int qkv_bf16,
    const uint16_t* __restrict__ raw_qkv_bf16,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    int t_global_off)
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

    __shared__ __align__(16) __half sm_q[32][136];
    __shared__ __align__(16) __half sm_k[32][136];
    __shared__ union {
        float A[32][32];
        float tile[4][256];
    } sm_u;
    __shared__ __align__(16) __half sm_Th[32][40];
    __shared__ float sm_g[32];
    __shared__ float sm_G[32];
    __shared__ float sm_beta[32];
    __shared__ float sm_eg[32], sm_inv_eg[32], sm_beg[32], sm_eg_k[32];
    __shared__ int sm_fast_exp;

    if (raw_qkv_bf16 != nullptr) {
        size_t q_off = (size_t)hk * 128u;
        size_t k_off = (size_t)q_dim + q_off;
        const float4* cw4 = reinterpret_cast<const float4*>(conv_w);
        size_t qc0 = q_off + (size_t)(lane * 4);
        size_t kc0 = k_off + (size_t)(lane * 4);
        float4 qcw0 = cw4[qc0], qcw1 = cw4[qc0 + 1], qcw2 = cw4[qc0 + 2], qcw3 = cw4[qc0 + 3];
        float4 kcw0 = cw4[kc0], kcw1 = cw4[kc0 + 1], kcw2 = cw4[kc0 + 2], kcw3 = cw4[kc0 + 3];
        int i_beg = wid * 8;
        int g_beg = t_global_off + t0 + i_beg;
        float4 q0 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 3, (size_t)conv_dim, q_off, lane);
        float4 q1 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 2, (size_t)conv_dim, q_off, lane);
        float4 q2 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 1, (size_t)conv_dim, q_off, lane);
        float4 k0 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 3, (size_t)conv_dim, k_off, lane);
        float4 k1 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 2, (size_t)conv_dim, k_off, lane);
        float4 k2 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 1, (size_t)conv_dim, k_off, lane);
        for (int ii = 0; ii < 8; ++ii) {
            int i = i_beg + ii;
            __half2* qp2 = reinterpret_cast<__half2*>(sm_q[i] + lane * 4);
            __half2* kp2 = reinterpret_cast<__half2*>(sm_k[i] + lane * 4);
            if (i < ct) {
                int tg = g_beg + ii;
                float4 q3 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, tg, (size_t)conv_dim, q_off, lane);
                float4 k3 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, tg, (size_t)conv_dim, k_off, lane);
                float4 qv = opt_conv4_silu_step(q0, q1, q2, q3, qcw0, qcw1, qcw2, qcw3);
                float4 kv = opt_conv4_silu_step(k0, k1, k2, k3, kcw0, kcw1, kcw2, kcw3);
                q0 = q1; q1 = q2; q2 = q3;
                k0 = k1; k1 = k2; k2 = k3;
                float qq = opt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
                float kk = opt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
                float inv_q = rsqrtf(qq + eps) * q_scale;
                float inv_k = rsqrtf(kk + eps);
                qp2[0] = __float22half2_rn(make_float2(qv.x * inv_q, qv.y * inv_q));
                qp2[1] = __float22half2_rn(make_float2(qv.z * inv_q, qv.w * inv_q));
                kp2[0] = __float22half2_rn(make_float2(kv.x * inv_k, kv.y * inv_k));
                kp2[1] = __float22half2_rn(make_float2(kv.z * inv_k, kv.w * inv_k));
                if (lane == 0) {
                    float a_in = alpha[(size_t)(t0 + i) * n_v_heads + hv] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : logf(1.0f + __expf(a_in));
                    sm_g[i] = sa * sp;
                    sm_beta[i] = 1.0f / (1.0f + __expf(-beta[(size_t)(t0 + i) * n_v_heads + hv]));
                }
            } else {
                __half2 z2 = __float2half2_rn(0.0f);
                qp2[0] = z2; qp2[1] = z2; kp2[0] = z2; kp2[1] = z2;
                if (lane == 0) { sm_g[i] = 0.0f; sm_beta[i] = 0.0f; }
            }
        }
    } else {
    for (int i = wid; i < 32; i += 4) {
        __half2* qp2 = reinterpret_cast<__half2*>(sm_q[i] + lane * 4);
        __half2* kp2 = reinterpret_cast<__half2*>(sm_k[i] + lane * 4);
        if (i < ct) {
            float4 qv, kv;
            if (qkv_bf16) {
                const uint16_t* qb = reinterpret_cast<const uint16_t*>(qkv_conv) + (size_t)(t0 + i) * conv_dim;
                uint2 q2 = reinterpret_cast<const uint2*>(qb + (size_t)hk * 128u)[lane], k2 = reinterpret_cast<const uint2*>(qb + (size_t)q_dim + (size_t)hk * 128u)[lane];
                qv = make_float4(opt_bf16_f32((uint16_t)(q2.x & 0xffffu)), opt_bf16_f32((uint16_t)(q2.x >> 16)), opt_bf16_f32((uint16_t)(q2.y & 0xffffu)), opt_bf16_f32((uint16_t)(q2.y >> 16)));
                kv = make_float4(opt_bf16_f32((uint16_t)(k2.x & 0xffffu)), opt_bf16_f32((uint16_t)(k2.x >> 16)), opt_bf16_f32((uint16_t)(k2.y & 0xffffu)), opt_bf16_f32((uint16_t)(k2.y >> 16)));
            } else { const float* qt = qkv_conv + (size_t)(t0 + i) * conv_dim; qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane]; kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane]; }
            float qq = opt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            float kk = opt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float inv_q = rsqrtf(qq + eps) * q_scale;
            float inv_k = rsqrtf(kk + eps);
            qp2[0] = __float22half2_rn(make_float2(qv.x * inv_q, qv.y * inv_q));
            qp2[1] = __float22half2_rn(make_float2(qv.z * inv_q, qv.w * inv_q));
            kp2[0] = __float22half2_rn(make_float2(kv.x * inv_k, kv.y * inv_k));
            kp2[1] = __float22half2_rn(make_float2(kv.z * inv_k, kv.w * inv_k));
            if (lane == 0) {
                float a_in = alpha[(size_t)(t0 + i) * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : logf(1.0f + __expf(a_in));
                sm_g[i] = sa * sp;
                sm_beta[i] = 1.0f / (1.0f + __expf(-beta[(size_t)(t0 + i) * n_v_heads + hv]));
            }
        } else {
            __half2 z2 = __float2half2_rn(0.0f);
            qp2[0] = z2; qp2[1] = z2; kp2[0] = z2; kp2[1] = z2;
            if (lane == 0) { sm_g[i] = 0.0f; sm_beta[i] = 0.0f; }
        }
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
        if (lane == 0) { decay_buf[(size_t)hv * n_chunks + c] = __expf(G_end); sm_fast_exp = (G_end > -40.0f) ? 1 : 0; }
        float eg = (lane < ct) ? __expf(acc) : 0.0f;
        sm_eg[lane] = eg;
        sm_inv_eg[lane] = (lane < ct && G_end > -40.0f) ? __expf(-acc) : 0.0f;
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
        wmma::load_matrix_sync(ka, &sm_k[m0][kk], 136);
        wmma::load_matrix_sync(qa, &sm_q[m0][kk], 136);
        wmma::load_matrix_sync(kb, &sm_k[n0][kk], 136);
        wmma::mma_sync(ak_frag, ka, kb, ak_frag);
        wmma::mma_sync(mq_frag, qa, kb, mq_frag);
    }
    size_t ch_idx = (size_t)hv * n_chunks + c;
    __half* M_out = M_buf + ch_idx * 1024u;
    wmma::store_matrix_sync(sm_u.tile[wid], mq_frag, 16, wmma::mem_row_major);
    {
        int rr = lane >> 1;
        int cc = (lane & 1) << 3;
        int i = m0 + rr;
        int j0 = n0 + cc;
        __half h8[8];
        if (i < ct) {
            float gi = sm_G[i], egi = sm_eg[i]; int fe = sm_fast_exp;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int j = j0 + k;
                h8[k] = (j <= i) ? __float2half((fe ? (egi * sm_inv_eg[j]) : __expf(gi - sm_G[j])) * sm_u.tile[wid][rr * 16 + cc + k]) : __float2half(0.0f);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) h8[k] = __float2half(0.0f);
        }
        *reinterpret_cast<uint4*>(M_out + i * 32 + j0) = *reinterpret_cast<const uint4*>(h8);
    }
    __syncthreads();
    wmma::store_matrix_sync(&sm_u.A[m0][n0], ak_frag, 32, wmma::mem_row_major);
    { int fe = sm_fast_exp;
    for (int idx = lane; idx < 256; idx += 32) {
        int i = m0 + (idx >> 4);
        int j = n0 + (idx & 15);
        sm_u.A[i][j] = (j < i && i < ct) ? (sm_beta[i] * (fe ? (sm_eg[i] * sm_inv_eg[j]) : __expf(sm_G[i] - sm_G[j])) * sm_u.A[i][j]) : 0.0f;
    } }
    __syncthreads();

    if (wid < 2 && lane < 16) {
        int blk = wid * 16;
        int j = lane;
        for (int i = 0; i < 16; ++i) {
            float tv = 0.0f;
            if (i == j) tv = 1.0f;
            else if (i > j) {
                float s = 0.0f;
                for (int m = j; m < i; ++m) s = fmaf(sm_u.A[blk + i][blk + m], sm_u.A[blk + m][blk + j], s);
                tv = -s;
            }
            __syncwarp(0x0000ffffu);
            sm_u.A[blk + i][blk + j] = tv;
            sm_Th[blk + i][blk + j] = __float2half(tv);
            if (wid == 0) sm_Th[i][16 + j] = __float2half(0.0f);
            __syncwarp(0x0000ffffu);
        }
    }
    __syncthreads();
    {
        int r0 = tid >> 4;
        int c0 = tid & 15;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r = r0 + pass * 8;
            float s = 0.0f;
            for (int m = c0; m < 16; ++m) s = fmaf(sm_u.A[16 + r][m], sm_u.A[m][c0], s);
            sm_u.A[r][16 + c0] = s;
        }
    }
    __syncthreads();
    {
        int r0 = tid >> 4;
        int c0 = tid & 15;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r = r0 + pass * 8;
            float s = 0.0f;
            for (int m = 0; m <= r; ++m) s = fmaf(sm_u.A[16 + r][16 + m], sm_u.A[m][16 + c0], s);
            sm_Th[16 + r][c0] = __float2half(-s);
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
        __half2 egi2 = __float2half2_rn(sm_eg[r]);
        __half2 egki2 = __float2half2_rn(sm_eg_k[r]);
        __half2 begi2 = __float2half2_rn(sm_beg[r]);
        uint4 qv = *reinterpret_cast<const uint4*>(&sm_q[r][c8]);
        uint4 kv = *reinterpret_cast<const uint4*>(&sm_k[r][c8]);
        const __half2* qh = reinterpret_cast<const __half2*>(&qv);
        const __half2* kh = reinterpret_cast<const __half2*>(&kv);
        __half2 qo[4], ko[4], bko[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qo[j] = __hmul2(qh[j], egi2);
            ko[j] = __hmul2(kh[j], egki2);
            bko[j] = __hmul2(kh[j], begi2);
        }
        reinterpret_cast<uint4*>(Q_out)[idx] = *reinterpret_cast<const uint4*>(qo);
        reinterpret_cast<uint4*>(K_out)[idx] = *reinterpret_cast<const uint4*>(ko);
        *reinterpret_cast<uint4*>(&sm_k[r][c8]) = *reinterpret_cast<const uint4*>(bko);
    }
    __syncthreads();

    for (int d0 = wn * 64; d0 < wn * 64 + 64; d0 += 16) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> wa;
        wmma::fill_fragment(wa, 0.0f);
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
            wmma::load_matrix_sync(a, &sm_Th[m0][kk], 40);
            wmma::load_matrix_sync(b, &sm_k[kk][d0], 136);
            wmma::mma_sync(wa, a, b, wa);
        }
        wmma::store_matrix_sync(sm_u.tile[wid], wa, 16, wmma::mem_row_major);
        {
            int rr = lane >> 1, cc = (lane & 1) << 3; __half h8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) h8[j] = __float2half(sm_u.tile[wid][rr * 16 + cc + j]);
            *reinterpret_cast<uint4*>(W_out + (m0 + rr) * 128 + d0 + cc) = *reinterpret_cast<const uint4*>(h8);
        }
    }
    __syncthreads();

    if (raw_qkv_bf16 != nullptr) {
        size_t v_off = (size_t)(q_dim * 2) + (size_t)hv * 128u;
        const float4* cw4 = reinterpret_cast<const float4*>(conv_w);
        size_t vc0 = v_off + (size_t)(lane * 4);
        float4 vcw0 = cw4[vc0], vcw1 = cw4[vc0 + 1], vcw2 = cw4[vc0 + 2], vcw3 = cw4[vc0 + 3];
        int i_beg = wid * 8;
        int g_beg = t_global_off + t0 + i_beg;
        float4 v0 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 3, (size_t)conv_dim, v_off, lane);
        float4 v1 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 2, (size_t)conv_dim, v_off, lane);
        float4 v2 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 1, (size_t)conv_dim, v_off, lane);
        for (int ii = 0; ii < 8; ++ii) {
            int i = i_beg + ii;
            __half2* vp2 = reinterpret_cast<__half2*>(sm_q[i] + lane * 4);
            if (i < ct) {
                float4 v3 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg + ii, (size_t)conv_dim, v_off, lane);
                float4 vv = opt_conv4_silu_step(v0, v1, v2, v3, vcw0, vcw1, vcw2, vcw3);
                v0 = v1; v1 = v2; v2 = v3;
                float bi = sm_beta[i];
                vp2[0] = __float22half2_rn(make_float2(vv.x * bi, vv.y * bi));
                vp2[1] = __float22half2_rn(make_float2(vv.z * bi, vv.w * bi));
            } else {
                __half2 z2 = __float2half2_rn(0.0f);
                vp2[0] = z2; vp2[1] = z2;
            }
        }
    } else {
    for (int i = wid; i < 32; i += 4) {
        __half2* vp2 = reinterpret_cast<__half2*>(sm_q[i] + lane * 4);
        if (i < ct) {
            float4 vv;
            if (qkv_bf16) { uint2 v2 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(qkv_conv) + (size_t)(t0 + i) * conv_dim + (size_t)(q_dim * 2) + (size_t)hv * 128u)[lane]; vv = make_float4(opt_bf16_f32((uint16_t)(v2.x & 0xffffu)), opt_bf16_f32((uint16_t)(v2.x >> 16)), opt_bf16_f32((uint16_t)(v2.y & 0xffffu)), opt_bf16_f32((uint16_t)(v2.y >> 16))); }
            else { vv = reinterpret_cast<const float4*>(qkv_conv + (size_t)(t0 + i) * conv_dim + (size_t)(q_dim * 2) + (size_t)hv * 128u)[lane]; }
            float bi = sm_beta[i];
            vp2[0] = __float22half2_rn(make_float2(vv.x * bi, vv.y * bi));
            vp2[1] = __float22half2_rn(make_float2(vv.z * bi, vv.w * bi));
        } else {
            __half2 z2 = __float2half2_rn(0.0f);
            vp2[0] = z2; vp2[1] = z2;
        }
    }
    }
    __syncthreads();

    for (int d0 = wn * 64; d0 < wn * 64 + 64; d0 += 16) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> ua;
        wmma::fill_fragment(ua, 0.0f);
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
            wmma::load_matrix_sync(a, &sm_Th[m0][kk], 40);
            wmma::load_matrix_sync(b, &sm_q[kk][d0], 136);
            wmma::mma_sync(ua, a, b, ua);
        }
        wmma::store_matrix_sync(sm_u.tile[wid], ua, 16, wmma::mem_row_major);
        {
            int rr = lane >> 1, cc = (lane & 1) << 3; __half h8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) h8[j] = __float2half(sm_u.tile[wid][rr * 16 + cc + j]);
            *reinterpret_cast<uint4*>(U_out + (m0 + rr) * 128 + d0 + cc) = *reinterpret_cast<const uint4*>(h8);
        }
    }
}

__global__ __launch_bounds__(128, 3) void cu_gdn_chunk32_prep_wmma_gqa2_k(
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
    float* __restrict__ eg_buf,
    __half* __restrict__ egk_buf,
    int n_k_heads, int n_v_heads, int b_cnt, int n_chunks, float eps, int qkv_bf16,
    const uint16_t* __restrict__ raw_qkv_bf16,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    int t_global_off)
{
    int c = blockIdx.x;
    int hk = blockIdx.y;
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    if (c >= n_chunks || hk >= nk) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;
    int wn = wid & 1;

    int hv0 = (n_k_heads < 0) ? (hk * 2) : hk;
    int hv1 = (n_k_heads < 0) ? (hk * 2 + 1) : (hk + nk);
    int hvs[2] = {hv0, hv1};
    int q_dim = nk * 128;
    int v_dim = n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = 0.08838834764831845f;
    int t0 = c * 32;
    int ct = min(32, b_cnt - t0);

    __shared__ __align__(16) __half sm_q[32][136];
    __shared__ __align__(16) __half sm_k[32][136];
    __shared__ __align__(16) union {
        float A[32][33];
        float tile[4][256];
    } sm_u;
    __shared__ __align__(16) __half sm_Th[32][40];
    __shared__ float sm_G[2][32];
    __shared__ float sm_beta[2][32];
    __shared__ float sm_eg[2][32], sm_inv_eg[2][32], sm_beg[2][32];
    __shared__ int sm_fast_exp[2];

    if (raw_qkv_bf16 != nullptr) {
        size_t q_off = (size_t)hk * 128u;
        size_t k_off = (size_t)q_dim + q_off;
        const float4* cw4 = reinterpret_cast<const float4*>(conv_w);
        size_t qc0 = q_off + (size_t)(lane * 4);
        size_t kc0 = k_off + (size_t)(lane * 4);
        float4 qcw0 = cw4[qc0], qcw1 = cw4[qc0 + 1], qcw2 = cw4[qc0 + 2], qcw3 = cw4[qc0 + 3];
        float4 kcw0 = cw4[kc0], kcw1 = cw4[kc0 + 1], kcw2 = cw4[kc0 + 2], kcw3 = cw4[kc0 + 3];
        int i_beg = wid * 8;
        int g_beg = t_global_off + t0 + i_beg;
        float4 q0 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 3, (size_t)conv_dim, q_off, lane);
        float4 q1 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 2, (size_t)conv_dim, q_off, lane);
        float4 q2 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 1, (size_t)conv_dim, q_off, lane);
        float4 k0 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 3, (size_t)conv_dim, k_off, lane);
        float4 k1 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 2, (size_t)conv_dim, k_off, lane);
        float4 k2 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 1, (size_t)conv_dim, k_off, lane);
        for (int ii = 0; ii < 8; ++ii) {
            int i = i_beg + ii;
            __half2* qp2 = reinterpret_cast<__half2*>(sm_q[i] + lane * 4);
            __half2* kp2 = reinterpret_cast<__half2*>(sm_k[i] + lane * 4);
            if (i < ct) {
                int tg = g_beg + ii;
                float4 q3 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, tg, (size_t)conv_dim, q_off, lane);
                float4 k3 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, tg, (size_t)conv_dim, k_off, lane);
                float4 qv = opt_conv4_silu_step(q0, q1, q2, q3, qcw0, qcw1, qcw2, qcw3);
                float4 kv = opt_conv4_silu_step(k0, k1, k2, k3, kcw0, kcw1, kcw2, kcw3);
                q0 = q1; q1 = q2; q2 = q3;
                k0 = k1; k1 = k2; k2 = k3;
                float qq = opt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
                float kk = opt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
                float inv_q = rsqrtf(qq + eps) * q_scale;
                float inv_k = rsqrtf(kk + eps);
                qp2[0] = __float22half2_rn(make_float2(qv.x * inv_q, qv.y * inv_q));
                qp2[1] = __float22half2_rn(make_float2(qv.z * inv_q, qv.w * inv_q));
                kp2[0] = __float22half2_rn(make_float2(kv.x * inv_k, kv.y * inv_k));
                kp2[1] = __float22half2_rn(make_float2(kv.z * inv_k, kv.w * inv_k));
            } else {
                __half2 z2 = __float2half2_rn(0.0f);
                qp2[0] = z2; qp2[1] = z2; kp2[0] = z2; kp2[1] = z2;
            }
        }
    } else {
        for (int i = wid; i < 32; i += 4) {
            __half2* qp2 = reinterpret_cast<__half2*>(sm_q[i] + lane * 4);
            __half2* kp2 = reinterpret_cast<__half2*>(sm_k[i] + lane * 4);
            if (i < ct) {
                float4 qv, kv;
                if (qkv_bf16) {
                    const uint16_t* qb = reinterpret_cast<const uint16_t*>(qkv_conv) + (size_t)(t0 + i) * conv_dim;
                    uint2 q2 = reinterpret_cast<const uint2*>(qb + (size_t)hk * 128u)[lane], k2 = reinterpret_cast<const uint2*>(qb + (size_t)q_dim + (size_t)hk * 128u)[lane];
                    qv = make_float4(opt_bf16_f32((uint16_t)(q2.x & 0xffffu)), opt_bf16_f32((uint16_t)(q2.x >> 16)), opt_bf16_f32((uint16_t)(q2.y & 0xffffu)), opt_bf16_f32((uint16_t)(q2.y >> 16)));
                    kv = make_float4(opt_bf16_f32((uint16_t)(k2.x & 0xffffu)), opt_bf16_f32((uint16_t)(k2.x >> 16)), opt_bf16_f32((uint16_t)(k2.y & 0xffffu)), opt_bf16_f32((uint16_t)(k2.y >> 16)));
                } else {
                    const float* qt = qkv_conv + (size_t)(t0 + i) * conv_dim;
                    qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
                    kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
                }
                float qq = opt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
                float kk = opt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
                float inv_q = rsqrtf(qq + eps) * q_scale;
                float inv_k = rsqrtf(kk + eps);
                qp2[0] = __float22half2_rn(make_float2(qv.x * inv_q, qv.y * inv_q));
                qp2[1] = __float22half2_rn(make_float2(qv.z * inv_q, qv.w * inv_q));
                kp2[0] = __float22half2_rn(make_float2(kv.x * inv_k, kv.y * inv_k));
                kp2[1] = __float22half2_rn(make_float2(kv.z * inv_k, kv.w * inv_k));
            } else {
                __half2 z2 = __float2half2_rn(0.0f);
                qp2[0] = z2; qp2[1] = z2; kp2[0] = z2; kp2[1] = z2;
            }
        }
    }
    if (wid < 2) {
        int hv = hvs[wid];
        float sa = ssm_a[hv];
        float dt_b = ssm_dt[hv];
        float gv = 0.0f, bv = 0.0f;
        if (lane < ct) {
            float a_in = alpha[(size_t)(t0 + lane) * n_v_heads + hv] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : logf(1.0f + __expf(a_in));
            gv = sa * sp;
            bv = 1.0f / (1.0f + __expf(-beta[(size_t)(t0 + lane) * n_v_heads + hv]));
        }
        sm_beta[wid][lane] = bv;
        float acc = gv;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xffffffffu, acc, off);
            if (lane >= off) acc += up;
        }
        sm_G[wid][lane] = acc;
        float G_end = __shfl_sync(0xffffffffu, acc, ct - 1);
        if (lane == 0) { decay_buf[(size_t)hv * n_chunks + c] = __expf(G_end); sm_fast_exp[wid] = (G_end > -40.0f) ? 1 : 0; }
        float eg = (lane < ct) ? __expf(acc) : 0.0f;
        sm_eg[wid][lane] = eg;
        sm_inv_eg[wid][lane] = (lane < ct && G_end > -40.0f) ? __expf(-acc) : 0.0f;
        sm_beg[wid][lane] = bv * eg;
        float egk = (lane < ct) ? __expf(G_end - acc) : 0.0f;
        size_t ch_w = (size_t)hv * n_chunks + c;
        eg_buf[ch_w * 32u + lane] = eg;
        egk_buf[ch_w * 32u + lane] = __float2half(egk);
    }
    __syncthreads();

    int m0 = wm * 16;
    int n0 = wn * 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int gid = lane >> 2;
    int tid4 = lane & 3;
    float ak0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ak1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mq0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mq1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
        uint32_t ka_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_k[m0 + (lane & 15)][kk + (lane >> 4) * 8]));
        uint32_t qa_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_q[m0 + (lane & 15)][kk + (lane >> 4) * 8]));
        uint32_t k0, k1, k2, k3, q0r, q1r, q2r, q3r;
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(k0), "=r"(k1), "=r"(k2), "=r"(k3) : "r"(ka_a));
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(q0r), "=r"(q1r), "=r"(q2r), "=r"(q3r) : "r"(qa_a));
        uint32_t kb0_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_k[n0 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]));
        uint32_t b00, b01;
        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b00), "=r"(b01) : "r"(kb0_a));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(ak0[0]), "+f"(ak0[1]), "+f"(ak0[2]), "+f"(ak0[3]) : "r"(k0), "r"(k1), "r"(k2), "r"(k3), "r"(b00), "r"(b01));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(mq0[0]), "+f"(mq0[1]), "+f"(mq0[2]), "+f"(mq0[3]) : "r"(q0r), "r"(q1r), "r"(q2r), "r"(q3r), "r"(b00), "r"(b01));
        uint32_t kb1_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_k[n0 + 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]));
        uint32_t b10, b11;
        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b10), "=r"(b11) : "r"(kb1_a));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(ak1[0]), "+f"(ak1[1]), "+f"(ak1[2]), "+f"(ak1[3]) : "r"(k0), "r"(k1), "r"(k2), "r"(k3), "r"(b10), "r"(b11));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(mq1[0]), "+f"(mq1[1]), "+f"(mq1[2]), "+f"(mq1[3]) : "r"(q0r), "r"(q1r), "r"(q2r), "r"(q3r), "r"(b10), "r"(b11));
    }
#else
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> ak_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> mq_frag;
    wmma::fill_fragment(ak_frag, 0.0f);
    wmma::fill_fragment(mq_frag, 0.0f);
    for (int kk = 0; kk < 128; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ka;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
        wmma::load_matrix_sync(ka, &sm_k[m0][kk], 136);
        wmma::load_matrix_sync(qa, &sm_q[m0][kk], 136);
        wmma::load_matrix_sync(kb, &sm_k[n0][kk], 136);
        wmma::mma_sync(ak_frag, ka, kb, ak_frag);
        wmma::mma_sync(mq_frag, qa, kb, mq_frag);
    }
#endif

    __half* Q_out = Q_buf + ((size_t)hk * n_chunks + c) * 4096u;
    __half* K_out = K_buf + ((size_t)hk * n_chunks + c) * 4096u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 128 + tid;
        int r = idx >> 4;
        int c8 = (idx & 15) << 3;
        reinterpret_cast<uint4*>(Q_out)[idx] = *reinterpret_cast<const uint4*>(&sm_q[r][c8]);
        reinterpret_cast<uint4*>(K_out)[idx] = *reinterpret_cast<const uint4*>(&sm_k[r][c8]);
    }
    __syncthreads();

    for (int sub = 0; sub < 2; ++sub) {
        int hv = hvs[sub];
        size_t ch_idx = (size_t)hv * n_chunks + c;
        __half* M_out = M_buf + ch_idx * 1024u;
        __half* W_out = W_buf + ch_idx * 4096u;
        __half* U_out = U_buf + ch_idx * 4096u;
        int fe = sm_fast_exp[sub];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        {
            int r0 = m0 + gid;
            int r1 = r0 + 8;
            int c0 = n0 + tid4 * 2;
            int c1 = c0 + 8;
            float g_r0 = sm_G[sub][r0], eg_r0 = sm_eg[sub][r0], b_r0 = sm_beta[sub][r0];
            float g_r1 = sm_G[sub][r1], eg_r1 = sm_eg[sub][r1], b_r1 = sm_beta[sub][r1];
            auto dsc = [&](int ri, float gi, float egi, int ci) -> float {
                return fe ? (egi * sm_inv_eg[sub][ci]) : __expf(gi - sm_G[sub][ci]);
            };
            float m00 = (r0 < ct && c0 <= r0) ? (dsc(r0, g_r0, eg_r0, c0) * mq0[0]) : 0.0f;
            float m01 = (r0 < ct && (c0 + 1) <= r0) ? (dsc(r0, g_r0, eg_r0, c0 + 1) * mq0[1]) : 0.0f;
            float m10 = (r1 < ct && c0 <= r1) ? (dsc(r1, g_r1, eg_r1, c0) * mq0[2]) : 0.0f;
            float m11 = (r1 < ct && (c0 + 1) <= r1) ? (dsc(r1, g_r1, eg_r1, c0 + 1) * mq0[3]) : 0.0f;
            float m02 = (r0 < ct && c1 <= r0) ? (dsc(r0, g_r0, eg_r0, c1) * mq1[0]) : 0.0f;
            float m03 = (r0 < ct && (c1 + 1) <= r0) ? (dsc(r0, g_r0, eg_r0, c1 + 1) * mq1[1]) : 0.0f;
            float m12 = (r1 < ct && c1 <= r1) ? (dsc(r1, g_r1, eg_r1, c1) * mq1[2]) : 0.0f;
            float m13 = (r1 < ct && (c1 + 1) <= r1) ? (dsc(r1, g_r1, eg_r1, c1 + 1) * mq1[3]) : 0.0f;
            *reinterpret_cast<__half2*>(M_out + r0 * 32 + c0) = __float22half2_rn(make_float2(m00, m01));
            *reinterpret_cast<__half2*>(M_out + r1 * 32 + c0) = __float22half2_rn(make_float2(m10, m11));
            *reinterpret_cast<__half2*>(M_out + r0 * 32 + c1) = __float22half2_rn(make_float2(m02, m03));
            *reinterpret_cast<__half2*>(M_out + r1 * 32 + c1) = __float22half2_rn(make_float2(m12, m13));
            sm_u.A[r0][c0] = (r0 < ct && c0 < r0) ? (b_r0 * dsc(r0, g_r0, eg_r0, c0) * ak0[0]) : 0.0f;
            sm_u.A[r0][c0 + 1] = (r0 < ct && (c0 + 1) < r0) ? (b_r0 * dsc(r0, g_r0, eg_r0, c0 + 1) * ak0[1]) : 0.0f;
            sm_u.A[r1][c0] = (r1 < ct && c0 < r1) ? (b_r1 * dsc(r1, g_r1, eg_r1, c0) * ak0[2]) : 0.0f;
            sm_u.A[r1][c0 + 1] = (r1 < ct && (c0 + 1) < r1) ? (b_r1 * dsc(r1, g_r1, eg_r1, c0 + 1) * ak0[3]) : 0.0f;
            sm_u.A[r0][c1] = (r0 < ct && c1 < r0) ? (b_r0 * dsc(r0, g_r0, eg_r0, c1) * ak1[0]) : 0.0f;
            sm_u.A[r0][c1 + 1] = (r0 < ct && (c1 + 1) < r0) ? (b_r0 * dsc(r0, g_r0, eg_r0, c1 + 1) * ak1[1]) : 0.0f;
            sm_u.A[r1][c1] = (r1 < ct && c1 < r1) ? (b_r1 * dsc(r1, g_r1, eg_r1, c1) * ak1[2]) : 0.0f;
            sm_u.A[r1][c1 + 1] = (r1 < ct && (c1 + 1) < r1) ? (b_r1 * dsc(r1, g_r1, eg_r1, c1 + 1) * ak1[3]) : 0.0f;
        }
        __syncthreads();
#else
        wmma::store_matrix_sync(sm_u.tile[wid], mq_frag, 16, wmma::mem_row_major);
        {
            int rr = lane >> 1;
            int cc = (lane & 1) << 3;
            int i = m0 + rr;
            int j0 = n0 + cc;
            __half h8[8];
            if (i < ct) {
                float gi = sm_G[sub][i], egi = sm_eg[sub][i];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int j = j0 + k;
                    h8[k] = (j <= i) ? __float2half((fe ? (egi * sm_inv_eg[sub][j]) : __expf(gi - sm_G[sub][j])) * sm_u.tile[wid][rr * 16 + cc + k]) : __float2half(0.0f);
                }
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) h8[k] = __float2half(0.0f);
            }
            *reinterpret_cast<uint4*>(M_out + i * 32 + j0) = *reinterpret_cast<const uint4*>(h8);
        }
        __syncthreads();
        wmma::store_matrix_sync(&sm_u.A[m0][n0], ak_frag, 33, wmma::mem_row_major);
        for (int idx = lane; idx < 256; idx += 32) {
            int i = m0 + (idx >> 4);
            int j = n0 + (idx & 15);
            sm_u.A[i][j] = (j < i && i < ct) ? (sm_beta[sub][i] * (fe ? (sm_eg[sub][i] * sm_inv_eg[sub][j]) : __expf(sm_G[sub][i] - sm_G[sub][j])) * sm_u.A[i][j]) : 0.0f;
        }
        __syncthreads();
#endif
        if (wid < 2 && lane < 16) {
            int blk = wid * 16;
            int j = lane;
            for (int i = 0; i < 16; ++i) {
                float tv = 0.0f;
                if (i == j) tv = 1.0f;
                else if (i > j) {
                    float s = 0.0f;
                    for (int m = j; m < i; ++m) s = fmaf(sm_u.A[blk + i][blk + m], sm_u.A[blk + m][blk + j], s);
                    tv = -s;
                }
                __syncwarp(0x0000ffffu);
                sm_u.A[blk + i][blk + j] = tv;
                sm_Th[blk + i][blk + j] = __float2half(tv);
                if (wid == 0) sm_Th[i][16 + j] = __float2half(0.0f);
                __syncwarp(0x0000ffffu);
            }
        }
        __syncthreads();
        {
            int r0 = tid >> 4;
            int c0 = tid & 15;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int r = r0 + pass * 8;
                float s = 0.0f;
                for (int m = c0; m < 16; ++m) s = fmaf(sm_u.A[16 + r][m], sm_u.A[m][c0], s);
                sm_u.A[r][16 + c0] = s;
            }
        }
        __syncthreads();
        {
            int r0 = tid >> 4;
            int c0 = tid & 15;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int r = r0 + pass * 8;
                float s = 0.0f;
                for (int m = 0; m <= r; ++m) s = fmaf(sm_u.A[16 + r][16 + m], sm_u.A[m][16 + c0], s);
                sm_Th[16 + r][c0] = __float2half(-s);
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 128 + tid;
            int r = idx >> 4;
            int c8 = (idx & 15) << 3;
            __half2 begi2 = __float2half2_rn(sm_beg[sub][r]);
            uint4 kv = *reinterpret_cast<const uint4*>(&sm_k[r][c8]);
            const __half2* kh = reinterpret_cast<const __half2*>(&kv);
            __half2 bko[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) bko[j] = __hmul2(kh[j], begi2);
            *reinterpret_cast<uint4*>(&sm_q[r][c8]) = *reinterpret_cast<const uint4*>(bko);
        }
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        {
            float wa[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) { wa[j][0] = 0.0f; wa[j][1] = 0.0f; wa[j][2] = 0.0f; wa[j][3] = 0.0f; }
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_Th[m0 + (lane & 15)][kk + (lane >> 4) * 8]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
#pragma unroll
                for (int jp = 0; jp < 4; ++jp) {
                    int d0 = wn * 64 + jp * 16;
                    uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_q[kk + (lane & 15)][d0 + (lane >> 4) * 8]));
                    uint32_t b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(ba));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(wa[jp * 2][0]), "+f"(wa[jp * 2][1]), "+f"(wa[jp * 2][2]), "+f"(wa[jp * 2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(wa[jp * 2 + 1][0]), "+f"(wa[jp * 2 + 1][1]), "+f"(wa[jp * 2 + 1][2]), "+f"(wa[jp * 2 + 1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
                }
            }
            __syncthreads();
            int r0 = m0 + gid;
            int r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int dc = wn * 64 + j * 8 + tid4 * 2;
                *reinterpret_cast<__half2*>(&sm_q[r0][dc]) = __float22half2_rn(make_float2(wa[j][0], wa[j][1]));
                *reinterpret_cast<__half2*>(&sm_q[r1][dc]) = __float22half2_rn(make_float2(wa[j][2], wa[j][3]));
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int idx = k * 128 + tid;
                reinterpret_cast<uint4*>(W_out)[idx] = *reinterpret_cast<const uint4*>(&sm_q[idx >> 4][(idx & 15) << 3]);
            }
        }
#else
        for (int d0 = wn * 64; d0 < wn * 64 + 64; d0 += 16) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> wa;
            wmma::fill_fragment(wa, 0.0f);
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
                wmma::load_matrix_sync(a, &sm_Th[m0][kk], 40);
                wmma::load_matrix_sync(b, &sm_q[kk][d0], 136);
                wmma::mma_sync(wa, a, b, wa);
            }
            wmma::store_matrix_sync(sm_u.tile[wid], wa, 16, wmma::mem_row_major);
            {
                int rr = lane >> 1, cc = (lane & 1) << 3; __half h8[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) h8[j] = __float2half(sm_u.tile[wid][rr * 16 + cc + j]);
                *reinterpret_cast<uint4*>(W_out + (m0 + rr) * 128 + d0 + cc) = *reinterpret_cast<const uint4*>(h8);
            }
        }
#endif
        __syncthreads();
        if (raw_qkv_bf16 != nullptr) {
            size_t v_off = (size_t)(q_dim * 2) + (size_t)hv * 128u;
            const float4* cw4 = reinterpret_cast<const float4*>(conv_w);
            size_t vc0 = v_off + (size_t)(lane * 4);
            float4 vcw0 = cw4[vc0], vcw1 = cw4[vc0 + 1], vcw2 = cw4[vc0 + 2], vcw3 = cw4[vc0 + 3];
            int i_beg = wid * 8;
            int g_beg = t_global_off + t0 + i_beg;
            float4 v0 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 3, (size_t)conv_dim, v_off, lane);
            float4 v1 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 2, (size_t)conv_dim, v_off, lane);
            float4 v2 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg - 1, (size_t)conv_dim, v_off, lane);
            for (int ii = 0; ii < 8; ++ii) {
                int i = i_beg + ii;
                __half2* vp2 = reinterpret_cast<__half2*>(sm_q[i] + lane * 4);
                if (i < ct) {
                    float4 v3 = opt_ld4_raw_or_st(raw_qkv_bf16, conv_state, g_beg + ii, (size_t)conv_dim, v_off, lane);
                    float4 vv = opt_conv4_silu_step(v0, v1, v2, v3, vcw0, vcw1, vcw2, vcw3);
                    v0 = v1; v1 = v2; v2 = v3;
                    float bi = sm_beta[sub][i];
                    vp2[0] = __float22half2_rn(make_float2(vv.x * bi, vv.y * bi));
                    vp2[1] = __float22half2_rn(make_float2(vv.z * bi, vv.w * bi));
                } else {
                    __half2 z2 = __float2half2_rn(0.0f);
                    vp2[0] = z2; vp2[1] = z2;
                }
            }
        } else {
            for (int i = wid; i < 32; i += 4) {
                __half2* vp2 = reinterpret_cast<__half2*>(sm_q[i] + lane * 4);
                if (i < ct) {
                    float4 vv;
                    if (qkv_bf16) { uint2 v2 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(qkv_conv) + (size_t)(t0 + i) * conv_dim + (size_t)(q_dim * 2) + (size_t)hv * 128u)[lane]; vv = make_float4(opt_bf16_f32((uint16_t)(v2.x & 0xffffu)), opt_bf16_f32((uint16_t)(v2.x >> 16)), opt_bf16_f32((uint16_t)(v2.y & 0xffffu)), opt_bf16_f32((uint16_t)(v2.y >> 16))); }
                    else { vv = reinterpret_cast<const float4*>(qkv_conv + (size_t)(t0 + i) * conv_dim + (size_t)(q_dim * 2) + (size_t)hv * 128u)[lane]; }
                    float bi = sm_beta[sub][i];
                    vp2[0] = __float22half2_rn(make_float2(vv.x * bi, vv.y * bi));
                    vp2[1] = __float22half2_rn(make_float2(vv.z * bi, vv.w * bi));
                } else {
                    __half2 z2 = __float2half2_rn(0.0f);
                    vp2[0] = z2; vp2[1] = z2;
                }
            }
        }
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        {
            float ua[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) { ua[j][0] = 0.0f; ua[j][1] = 0.0f; ua[j][2] = 0.0f; ua[j][3] = 0.0f; }
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_Th[m0 + (lane & 15)][kk + (lane >> 4) * 8]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
#pragma unroll
                for (int jp = 0; jp < 4; ++jp) {
                    int d0 = wn * 64 + jp * 16;
                    uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_q[kk + (lane & 15)][d0 + (lane >> 4) * 8]));
                    uint32_t b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(ba));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(ua[jp * 2][0]), "+f"(ua[jp * 2][1]), "+f"(ua[jp * 2][2]), "+f"(ua[jp * 2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(ua[jp * 2 + 1][0]), "+f"(ua[jp * 2 + 1][1]), "+f"(ua[jp * 2 + 1][2]), "+f"(ua[jp * 2 + 1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
                }
            }
            __syncthreads();
            int r0 = m0 + gid;
            int r1 = r0 + 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int dc = wn * 64 + j * 8 + tid4 * 2;
                *reinterpret_cast<__half2*>(&sm_q[r0][dc]) = __float22half2_rn(make_float2(ua[j][0], ua[j][1]));
                *reinterpret_cast<__half2*>(&sm_q[r1][dc]) = __float22half2_rn(make_float2(ua[j][2], ua[j][3]));
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int idx = k * 128 + tid;
                reinterpret_cast<uint4*>(U_out)[idx] = *reinterpret_cast<const uint4*>(&sm_q[idx >> 4][(idx & 15) << 3]);
            }
        }
#else
        for (int d0 = wn * 64; d0 < wn * 64 + 64; d0 += 16) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> ua;
            wmma::fill_fragment(ua, 0.0f);
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
                wmma::load_matrix_sync(a, &sm_Th[m0][kk], 40);
                wmma::load_matrix_sync(b, &sm_q[kk][d0], 136);
                wmma::mma_sync(ua, a, b, ua);
            }
            wmma::store_matrix_sync(sm_u.tile[wid], ua, 16, wmma::mem_row_major);
            {
                int rr = lane >> 1, cc = (lane & 1) << 3; __half h8[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) h8[j] = __float2half(sm_u.tile[wid][rr * 16 + cc + j]);
                *reinterpret_cast<uint4*>(U_out + (m0 + rr) * 128 + d0 + cc) = *reinterpret_cast<const uint4*>(h8);
            }
        }
#endif
        if (sub == 0) __syncthreads();
    }
}

__global__ __launch_bounds__(128, 3) void cu_gdn_chunk32_state_wmma_k(
    const __half* __restrict__ W_buf,
    const __half* __restrict__ U_buf,
    const __half* __restrict__ Q_buf,
    const __half* __restrict__ K_buf,
    const __half* __restrict__ M_buf,
    const float* __restrict__ decay_buf,
    const float* __restrict__ eg_buf,
    const __half* __restrict__ egk_buf,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int n_k_heads, int n_v_heads, int b_cnt, int n_chunks, int state_f16)
{
    int r_blk = blockIdx.x;
    int hv = blockIdx.y;
    int row0 = r_blk * 32;
    if (hv >= n_v_heads || row0 >= 128) return;
    int nk = (n_k_heads < 0) ? -n_k_heads : n_k_heads;
    int qk_h = (eg_buf != nullptr) ? ((n_k_heads < 0) ? (hv / (n_v_heads / nk)) : (hv % nk)) : hv;
    __shared__ float sm_eg[32];
    __shared__ __half sm_egk[32];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 1;
    int wn = wid & 1;

    extern __shared__ char dyn_sm[];
    __half (*sm_Sh)[136] = reinterpret_cast<__half (*)[136]>(dyn_sm);
    __half (*sm_X)[136] = reinterpret_cast<__half (*)[136]>(dyn_sm + 8704u);
    __half (*sm_X1)[136] = reinterpret_cast<__half (*)[136]>(dyn_sm + 17408u);
    __half (*sm_Ut)[40] = reinterpret_cast<__half (*)[40]>(dyn_sm + 26112u);
    __half (*sm_M)[40] = reinterpret_cast<__half (*)[40]>(dyn_sm + 28672u);

    size_t h_off = (size_t)hv * 16384u;
    int m0 = wm * 16;
    int n0 = wn * 16;
    int d_off = wn * 64;
    int ut = tid >> 2;
    int uc8 = (tid & 3) << 3;
    float (*sm_O)[32] = reinterpret_cast<float (*)[32]>(sm_X);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_a0 = m0 + gid;
    int r_a1 = r_a0 + 8;
    float r_S[8][4];
    if (state_f16) {
        const __half* ssm_h = reinterpret_cast<const __half*>(ssm_state);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int dc = d_off + j * 8 + tid4 * 2;
            __half2 h0 = *reinterpret_cast<const __half2*>(ssm_h + h_off + (size_t)(row0 + r_a0) * 128u + dc);
            __half2 h1 = *reinterpret_cast<const __half2*>(ssm_h + h_off + (size_t)(row0 + r_a1) * 128u + dc);
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            r_S[j][0] = f0.x; r_S[j][1] = f0.y; r_S[j][2] = f1.x; r_S[j][3] = f1.y;
            *reinterpret_cast<__half2*>(&sm_Sh[r_a0][dc]) = h0;
            *reinterpret_cast<__half2*>(&sm_Sh[r_a1][dc]) = h1;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int dc = d_off + j * 8 + tid4 * 2;
            float2 f0 = *reinterpret_cast<const float2*>(ssm_state + h_off + (size_t)(row0 + r_a0) * 128u + dc);
            float2 f1 = *reinterpret_cast<const float2*>(ssm_state + h_off + (size_t)(row0 + r_a1) * 128u + dc);
            r_S[j][0] = f0.x; r_S[j][1] = f0.y; r_S[j][2] = f1.x; r_S[j][3] = f1.y;
            *reinterpret_cast<__half2*>(&sm_Sh[r_a0][dc]) = __float22half2_rn(f0);
            *reinterpret_cast<__half2*>(&sm_Sh[r_a1][dc]) = __float22half2_rn(f1);
        }
    }
    __syncthreads();

    if (n_chunks > 0) {
        const __half* W0 = W_buf + ((size_t)hv * n_chunks) * 4096u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 128 + tid;
            uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_X[idx >> 4][(idx & 15) << 3]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(reinterpret_cast<const uint4*>(W0) + idx));
        }
        asm volatile("cp.async.commit_group;\n");
    }

    for (int c = 0; c < n_chunks; ++c) {
        size_t ch_idx = (size_t)hv * n_chunks + c;
        size_t qk_idx = (size_t)qk_h * n_chunks + c;
        const __half* Uc = U_buf + ch_idx * 4096u;
        const __half* Qc = Q_buf + qk_idx * 4096u;
        const __half* Kc = K_buf + qk_idx * 4096u;
        const __half* Mc = M_buf + ch_idx * 1024u;
        float dec = decay_buf[ch_idx];
        int t0 = c * 32;
        int ct = min(32, b_cnt - t0);
        if (eg_buf != nullptr && tid < 32) {
            sm_eg[tid] = eg_buf[ch_idx * 32u + tid];
            sm_egk[tid] = egk_buf[ch_idx * 32u + tid];
        }

        {
            uint32_t du = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_X1[ut][uc8]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(du), "l"(Uc + ut * 128 + row0 + uc8));
            uint32_t dm = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_M[tid >> 2][(tid & 3) << 3]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dm), "l"(reinterpret_cast<const uint4*>(Mc) + tid));
            asm volatile("cp.async.commit_group;\n cp.async.wait_group 1;\n");
        }
        __syncthreads();

        float ws0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ws1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_Sh[m0 + (lane & 15)][kk + (lane >> 4) * 8]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
            uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_X[n0 + (lane >> 4) * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]));
            uint32_t b00, b01, b10, b11;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(ba));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(ws0[0]), "+f"(ws0[1]), "+f"(ws0[2]), "+f"(ws0[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(ws1[0]), "+f"(ws1[1]), "+f"(ws1[2]), "+f"(ws1[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 128 + tid;
            uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_X[idx >> 4][(idx & 15) << 3]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(reinterpret_cast<const uint4*>(Qc) + idx));
        }
        asm volatile("cp.async.commit_group;\n cp.async.wait_group 1;\n");
        __syncthreads();
        {
            int tk0 = n0 + tid4 * 2;
            int tk1 = tk0 + 8;
            *reinterpret_cast<__half2*>(&sm_Ut[r_a0][tk0]) = __float22half2_rn(make_float2(__half2float(sm_X1[tk0][r_a0]) - ws0[0], __half2float(sm_X1[tk0 + 1][r_a0]) - ws0[1]));
            *reinterpret_cast<__half2*>(&sm_Ut[r_a1][tk0]) = __float22half2_rn(make_float2(__half2float(sm_X1[tk0][r_a1]) - ws0[2], __half2float(sm_X1[tk0 + 1][r_a1]) - ws0[3]));
            *reinterpret_cast<__half2*>(&sm_Ut[r_a0][tk1]) = __float22half2_rn(make_float2(__half2float(sm_X1[tk1][r_a0]) - ws1[0], __half2float(sm_X1[tk1 + 1][r_a0]) - ws1[1]));
            *reinterpret_cast<__half2*>(&sm_Ut[r_a1][tk1]) = __float22half2_rn(make_float2(__half2float(sm_X1[tk1][r_a1]) - ws1[2], __half2float(sm_X1[tk1 + 1][r_a1]) - ws1[3]));
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 128 + tid;
            uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_X1[idx >> 4][(idx & 15) << 3]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(reinterpret_cast<const uint4*>(Kc) + idx));
        }
        asm volatile("cp.async.commit_group;\n cp.async.wait_group 1;\n");
        __syncthreads();

        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_Sh[m0 + (lane & 15)][kk + (lane >> 4) * 8]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
            uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_X[n0 + (lane >> 4) * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]));
            uint32_t b00, b01, b10, b11;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(ba));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(o0[0]), "+f"(o0[1]), "+f"(o0[2]), "+f"(o0[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(o1[0]), "+f"(o1[1]), "+f"(o1[2]), "+f"(o1[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
        }
        if (eg_buf != nullptr) {
            int tk0 = n0 + tid4 * 2;
            int tk1 = tk0 + 8;
            float e0 = sm_eg[tk0], e1 = sm_eg[tk0 + 1], e2 = sm_eg[tk1], e3 = sm_eg[tk1 + 1];
            o0[0] *= e0; o0[1] *= e1; o0[2] *= e0; o0[3] *= e1;
            o1[0] *= e2; o1[1] *= e3; o1[2] *= e2; o1[3] *= e3;
        }
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_Ut[m0 + (lane & 15)][kk + (lane >> 4) * 8]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
            uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_M[n0 + (lane >> 4) * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]));
            uint32_t b00, b01, b10, b11;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(ba));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(o0[0]), "+f"(o0[1]), "+f"(o0[2]), "+f"(o0[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(o1[0]), "+f"(o1[1]), "+f"(o1[2]), "+f"(o1[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
        }
        __syncthreads();
        {
            int tk0 = n0 + tid4 * 2;
            int tk1 = tk0 + 8;
            sm_O[tk0][r_a0] = o0[0]; sm_O[tk0 + 1][r_a0] = o0[1];
            sm_O[tk0][r_a1] = o0[2]; sm_O[tk0 + 1][r_a1] = o0[3];
            sm_O[tk1][r_a0] = o1[0]; sm_O[tk1 + 1][r_a0] = o1[1];
            sm_O[tk1][r_a1] = o1[2]; sm_O[tk1 + 1][r_a1] = o1[3];
        }
        __syncthreads();
        if (ut < ct) {
            float* od = out + ((size_t)(t0 + ut) * n_v_heads + hv) * 128u + row0 + uc8;
            reinterpret_cast<float4*>(od)[0] = *reinterpret_cast<const float4*>(&sm_O[ut][uc8]);
            reinterpret_cast<float4*>(od)[1] = *reinterpret_cast<const float4*>(&sm_O[ut][uc8 + 4]);
        }
        __syncthreads();

        if (c + 1 < n_chunks) {
            const __half* Wn = W_buf + (ch_idx + 1u) * 4096u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int idx = k * 128 + tid;
                uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_X[idx >> 4][(idx & 15) << 3]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(reinterpret_cast<const uint4*>(Wn) + idx));
            }
            asm volatile("cp.async.commit_group;\n cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        if (egk_buf != nullptr) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int idx = k * 128 + tid;
                int r = idx >> 4;
                int c8 = (idx & 15) << 3;
                __half2 ek = __half2half2(sm_egk[r]);
                __half2* p = reinterpret_cast<__half2*>(&sm_X1[r][c8]);
                p[0] = __hmul2(p[0], ek); p[1] = __hmul2(p[1], ek);
                p[2] = __hmul2(p[2], ek); p[3] = __hmul2(p[3], ek);
            }
            __syncthreads();
        }

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            r_S[j][0] *= dec; r_S[j][1] *= dec; r_S[j][2] *= dec; r_S[j][3] *= dec;
        }
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_Ut[m0 + (lane & 15)][kk + (lane >> 4) * 8]));
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aa));
#pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                int d0 = d_off + jp * 16;
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_X1[kk + (lane & 15)][d0 + (lane >> 4) * 8]));
                uint32_t b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(ba));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(r_S[jp * 2][0]), "+f"(r_S[jp * 2][1]), "+f"(r_S[jp * 2][2]), "+f"(r_S[jp * 2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(r_S[jp * 2 + 1][0]), "+f"(r_S[jp * 2 + 1][1]), "+f"(r_S[jp * 2 + 1][2]), "+f"(r_S[jp * 2 + 1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int dc = d_off + j * 8 + tid4 * 2;
            *reinterpret_cast<__half2*>(&sm_Sh[r_a0][dc]) = __float22half2_rn(make_float2(r_S[j][0], r_S[j][1]));
            *reinterpret_cast<__half2*>(&sm_Sh[r_a1][dc]) = __float22half2_rn(make_float2(r_S[j][2], r_S[j][3]));
        }
        __syncthreads();
    }

    if (state_f16) {
        __half* ssm_h = reinterpret_cast<__half*>(ssm_state);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int dc = d_off + j * 8 + tid4 * 2;
            *reinterpret_cast<__half2*>(ssm_h + h_off + (size_t)(row0 + r_a0) * 128u + dc) = __float22half2_rn(make_float2(r_S[j][0], r_S[j][1]));
            *reinterpret_cast<__half2*>(ssm_h + h_off + (size_t)(row0 + r_a1) * 128u + dc) = __float22half2_rn(make_float2(r_S[j][2], r_S[j][3]));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int dc = d_off + j * 8 + tid4 * 2;
            *reinterpret_cast<float2*>(ssm_state + h_off + (size_t)(row0 + r_a0) * 128u + dc) = make_float2(r_S[j][0], r_S[j][1]);
            *reinterpret_cast<float2*>(ssm_state + h_off + (size_t)(row0 + r_a1) * 128u + dc) = make_float2(r_S[j][2], r_S[j][3]);
        }
    }
#else
    float (*sm_tile)[256] = reinterpret_cast<float (*)[256]>(dyn_sm + 31232u);
    float r_S[4][8];
    if (state_f16) {
        const __half* ssm_h = reinterpret_cast<const __half*>(ssm_state);
#pragma unroll
        for (int ds_i = 0; ds_i < 4; ++ds_i) {
            int d0 = d_off + ds_i * 16;
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int idx = lane + ki * 32;
                int r = m0 + (idx >> 4);
                int dc = d0 + (idx & 15);
                __half sh = ssm_h[h_off + (size_t)(row0 + r) * 128u + dc];
                r_S[ds_i][ki] = __half2float(sh);
                sm_Sh[r][dc] = sh;
            }
        }
    } else {
#pragma unroll
        for (int ds_i = 0; ds_i < 4; ++ds_i) {
            int d0 = d_off + ds_i * 16;
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int idx = lane + ki * 32;
                int r = m0 + (idx >> 4);
                int dc = d0 + (idx & 15);
                float sv = ssm_state[h_off + (size_t)(row0 + r) * 128u + dc];
                r_S[ds_i][ki] = sv;
                sm_Sh[r][dc] = __float2half(sv);
            }
        }
    }
    __syncthreads();
    for (int c = 0; c < n_chunks; ++c) {
        size_t ch_idx = (size_t)hv * n_chunks + c;
        size_t qk_idx = (size_t)qk_h * n_chunks + c;
        const __half* Wc = W_buf + ch_idx * 4096u;
        const __half* Uc = U_buf + ch_idx * 4096u;
        const __half* Qc = Q_buf + qk_idx * 4096u;
        const __half* Kc = K_buf + qk_idx * 4096u;
        const __half* Mc = M_buf + ch_idx * 1024u;
        float dec = decay_buf[ch_idx];
        int t0 = c * 32;
        int ct = min(32, b_cnt - t0);
        if (eg_buf != nullptr && tid < 32) {
            sm_eg[tid] = eg_buf[ch_idx * 32u + tid];
            sm_egk[tid] = egk_buf[ch_idx * 32u + tid];
        }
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
            wmma::load_matrix_sync(a, &sm_Sh[m0][kk], 136);
            wmma::load_matrix_sync(b, &sm_X[n0][kk], 136);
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
        *reinterpret_cast<uint4*>(&sm_M[tid >> 2][(tid & 3) << 3]) = reinterpret_cast<const uint4*>(Mc)[tid];
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
        wmma::fill_fragment(o_acc, 0.0f);
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, &sm_Sh[m0][kk], 136);
            wmma::load_matrix_sync(b, &sm_X[n0][kk], 136);
            wmma::mma_sync(o_acc, a, b, o_acc);
        }
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, &sm_Ut[m0][kk], 40);
            wmma::load_matrix_sync(b, &sm_M[n0][kk], 40);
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
        for (int ds_i = 0; ds_i < 4; ++ds_i) {
            int d0 = d_off + ds_i * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> su;
            wmma::fill_fragment(su, 0.0f);
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
                wmma::load_matrix_sync(a, &sm_Ut[m0][kk], 40);
                wmma::load_matrix_sync(b, &sm_X[kk][d0], 136);
                wmma::mma_sync(su, a, b, su);
            }
            wmma::store_matrix_sync(sm_tile[wid], su, 16, wmma::mem_row_major);
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int idx = lane + ki * 32;
                int r = m0 + (idx >> 4);
                int dc = d0 + (idx & 15);
                float nv = fmaf(r_S[ds_i][ki], dec, sm_tile[wid][idx]);
                r_S[ds_i][ki] = nv;
                sm_Sh[r][dc] = __float2half(nv);
            }
        }
        __syncthreads();
    }
    if (state_f16) {
        __half* ssm_h = reinterpret_cast<__half*>(ssm_state);
#pragma unroll
        for (int ds_i = 0; ds_i < 4; ++ds_i) {
            int d0 = d_off + ds_i * 16;
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int idx = lane + ki * 32;
                int r = m0 + (idx >> 4);
                int dc = d0 + (idx & 15);
                ssm_h[h_off + (size_t)(row0 + r) * 128u + dc] = __float2half(r_S[ds_i][ki]);
            }
        }
    } else {
#pragma unroll
        for (int ds_i = 0; ds_i < 4; ++ds_i) {
            int d0 = d_off + ds_i * 16;
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int idx = lane + ki * 32;
                int r = m0 + (idx >> 4);
                int dc = d0 + (idx & 15);
                ssm_state[h_off + (size_t)(row0 + r) * 128u + dc] = r_S[ds_i][ki];
            }
        }
    }
#endif
}

static __half* g_cu_gdn_w = nullptr;
static __half* g_cu_gdn_u = nullptr;
static __half* g_cu_gdn_q = nullptr;
static __half* g_cu_gdn_k = nullptr;
static __half* g_cu_gdn_m = nullptr;
static float* g_cu_gdn_dec = nullptr;
static float* g_cu_gdn_eg = nullptr;
static __half* g_cu_gdn_egk = nullptr;
static size_t g_cu_gdn_cap = 0;
static uint16_t* g_cu_gdn_qkv_tile = nullptr;
static size_t g_cu_gdn_qkv_tile_cap = 0;
static float* g_cu_gdn_out_tile = nullptr;
static size_t g_cu_gdn_out_tile_cap = 0;

static bool cu_ensure_gdn_tile_bufs(size_t qkv_elems, size_t out_elems) {
    if (qkv_elems > g_cu_gdn_qkv_tile_cap) {
        if (g_cu_gdn_qkv_tile) cudaFree(g_cu_gdn_qkv_tile);
        g_cu_gdn_qkv_tile = nullptr; g_cu_gdn_qkv_tile_cap = 0;
        if (cudaMalloc(&g_cu_gdn_qkv_tile, qkv_elems * sizeof(uint16_t)) != cudaSuccess) return false;
        g_cu_gdn_qkv_tile_cap = qkv_elems;
    }
    if (out_elems > g_cu_gdn_out_tile_cap) {
        if (g_cu_gdn_out_tile) cudaFree(g_cu_gdn_out_tile);
        g_cu_gdn_out_tile = nullptr; g_cu_gdn_out_tile_cap = 0;
        if (cudaMalloc(&g_cu_gdn_out_tile, out_elems * sizeof(float)) != cudaSuccess) return false;
        g_cu_gdn_out_tile_cap = out_elems;
    }
    return true;
}

static bool cu_ensure_gdn_scratch(size_t n_hv_chunks) {
    if (n_hv_chunks <= g_cu_gdn_cap) return true;
    if (g_cu_gdn_w) cudaFree(g_cu_gdn_w); if (g_cu_gdn_u) cudaFree(g_cu_gdn_u);
    if (g_cu_gdn_q) cudaFree(g_cu_gdn_q); if (g_cu_gdn_k) cudaFree(g_cu_gdn_k);
    if (g_cu_gdn_m) cudaFree(g_cu_gdn_m); if (g_cu_gdn_dec) cudaFree(g_cu_gdn_dec);
    if (g_cu_gdn_eg) cudaFree(g_cu_gdn_eg); if (g_cu_gdn_egk) cudaFree(g_cu_gdn_egk);
    g_cu_gdn_w = g_cu_gdn_u = g_cu_gdn_q = g_cu_gdn_k = g_cu_gdn_m = nullptr; g_cu_gdn_dec = nullptr; g_cu_gdn_eg = nullptr; g_cu_gdn_egk = nullptr; g_cu_gdn_cap = 0;
    if (cudaMalloc(&g_cu_gdn_w, n_hv_chunks * 4096u * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_u, n_hv_chunks * 4096u * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_q, n_hv_chunks * 4096u * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_k, n_hv_chunks * 4096u * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_m, n_hv_chunks * 1024u * sizeof(__half)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_dec, n_hv_chunks * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_eg, n_hv_chunks * 32u * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc(&g_cu_gdn_egk, n_hv_chunks * 32u * sizeof(__half)) != cudaSuccess) return false;
    g_cu_gdn_cap = n_hv_chunks;
    return true;
}

}

#define RAD_OPT_DISP16(KN, WP) do { switch (cur) { \
    case 1: KN<1><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; case 2: KN<2><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; \
    case 3: KN<3><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; case 4: KN<4><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; \
    case 5: KN<5><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; case 6: KN<6><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; \
    case 7: KN<7><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; case 8: KN<8><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; \
    case 9: KN<9><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; case 10: KN<10><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; \
    case 11: KN<11><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; case 12: KN<12><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; \
    case 13: KN<13><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; case 14: KN<14><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; \
    case 15: KN<15><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; default: KN<16><<<g, th, 0, s>>>(WP, xp, yp, n, k); break; } } while (0)

extern "C" int rad_cuda_try_gemm_f32_w16(void* s_v, const float* w, const float* x, float* y, int n, int k, int b) {
    if (b < 2 || b > 64 || n < 128 || (k & 7) != 0 || (size_t)n * (size_t)k < 32768u) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    static int router_f16 = -1;
    if (router_f16 < 0) {
        const char* ev = getenv("RAD_ROUTER_F16");
        router_f16 = (ev && ev[0] == '1') ? 1 : 0;
    }
    if (!router_f16 && n <= 512 && b <= 16) {
        dim3 g((n + 3) / 4), th(128);
        int cur = b; const float* xp = x; float* yp = y;
        RAD_OPT_DISP16(cu_opt_gemm_f32w_f32x_nt_k, w);
        return 0;
    }
    __half* wh = cu_f16w_get(s, w, n, k);
    if (!wh) {
        if (n <= 512 && b <= 16) {
            dim3 g((n + 3) / 4), th(128);
            int cur = b; const float* xp = x; float* yp = y;
            RAD_OPT_DISP16(cu_opt_gemm_f32w_f32x_nt_k, w);
            return 0;
        }
        return 1;
    }
    bool narrow = (n <= 512);
    dim3 g(narrow ? ((n + 3) / 4) : ((n + 7) / 8)), th(narrow ? 128 : 256);
    for (int off = 0; off < b; off += 16) {
        int cur = (b - off > 16) ? 16 : (b - off);
        const float* xp = x + (size_t)off * (size_t)k; float* yp = y + (size_t)off * (size_t)n;
        RAD_OPT_DISP16(cu_opt_gemm_f16w_f32x_nt_k, wh);
    }
    return 0;
}
#undef RAD_OPT_DISP16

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

extern "C" void rad_cu_bf16_allow(const void* p); extern "C" int rad_cu_bf16_consume(const void* p);
extern "C" void rad_cuda_gdn_conv_allow(const void* qkv_out);
extern "C" int rad_cuda_gdn_conv_consume_deferred(const void* qkv_out, const void** raw_out, const float** w_out, float** st_out, int* dim_out, int b);
extern "C" void rad_cuda_gdn_conv_tile_bf16(void* s_v, const void* qkv_raw_bf16, const float* conv_w, const float* conv_state, void* qkv_tile_bf16, int conv_dim, int t_start, int cur_b);
extern "C" void rad_cuda_gdn_conv_state_upd_bf16(void* s_v, const void* qkv_raw_bf16, float* conv_state, int conv_dim, int d_conv, int b);
extern "C" int rad_cuda_gdn_norm_gate_begin(void* s_v, float* out_f32_dst, int n_v_heads, int head_dim, int b, uint8_t** out_xf, uint8_t** out_sxf, int* out_k_sf_pad, int* out_wf);
extern "C" void rad_cuda_gdn_norm_gate_tile(void* s_v, const float* out_tile, float* out_f32_dst, const void* z_bf16, const float* ssm_norm, uint8_t* xf, uint8_t* sxf, int k_sf_pad, int n_v_heads, int head_dim, int t_start, int cur_b, float eps, int wf);

extern "C" int rad_cuda_gdn_recur_norm_gate_fused_l2(
    void* s_v, const float* qkv_conv, const void* z_bf16, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* ssm_state, float* out,
    int n_k_heads, int n_v_heads, int head_dim, int b, float eps)
{
    if (head_dim != 128 || b < 128) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return 1;
    rad_cuda_gdn_conv_allow(qkv_conv);
    const void* raw_qkv = nullptr;
    const float* conv_w = nullptr;
    float* conv_st = nullptr;
    int conv_dim_def = 0;
    int has_def_conv = rad_cuda_gdn_conv_consume_deferred(qkv_conv, &raw_qkv, &conv_w, &conv_st, &conv_dim_def, b);
    int qkv_bf16 = has_def_conv ? 1 : 0;
    if (!has_def_conv) {
        rad_cu_bf16_allow(qkv_conv);
        qkv_bf16 = rad_cu_bf16_consume(qkv_conv);
    }
    uint8_t* xf = nullptr; uint8_t* sxf = nullptr; int k_sf_pad = 0, wf = 1;
    if (!rad_cuda_gdn_norm_gate_begin(s_v, out, n_v_heads, head_dim, b, &xf, &sxf, &k_sf_pad, &wf)) {
        if (has_def_conv) {
            rad_cuda_gdn_conv_tile_bf16(s_v, raw_qkv, conv_w, conv_st, const_cast<float*>(qkv_conv), conv_dim_def, 0, b);
            rad_cuda_gdn_conv_state_upd_bf16(s_v, raw_qkv, conv_st, conv_dim_def, 4, b);
        }
        return 1;
    }
    static int l2_tile = -1;
    if (l2_tile < 0) {
        const char* e = getenv("RAD_GDN_L2_TILE");
        int v = (e && e[0]) ? atoi(e) : 512;
        l2_tile = (v >= 64) ? (v & ~31) : 512;
    }
    int step_b = (b > l2_tile) ? l2_tile : b;
    int max_nc = (step_b + 31) / 32;
    int nk_abs = (n_k_heads < 0) ? -n_k_heads : n_k_heads;
    size_t cdim = (size_t)(nk_abs * 2 + n_v_heads) * 128u;
    size_t vdim = (size_t)n_v_heads * 128u;
    if (!cu_ensure_gdn_scratch((size_t)n_v_heads * (size_t)max_nc) ||
        !cu_ensure_gdn_tile_bufs((size_t)step_b * cdim, (size_t)step_b * vdim)) {
        if (has_def_conv) {
            rad_cuda_gdn_conv_tile_bf16(s_v, raw_qkv, conv_w, conv_st, const_cast<float*>(qkv_conv), conv_dim_def, 0, b);
            rad_cuda_gdn_conv_state_upd_bf16(s_v, raw_qkv, conv_st, conv_dim_def, 4, b);
        }
        return 1;
    }
    int sf16 = cu_gdn_state_f16_enabled();
    for (int off = 0; off < b; off += step_b) {
        int cur = (b - off < step_b) ? (b - off) : step_b;
        int nc = (cur + 31) / 32;
        const float* qp = has_def_conv ? nullptr
            : (qkv_bf16 ? reinterpret_cast<const float*>(reinterpret_cast<const uint16_t*>(qkv_conv) + (size_t)off * cdim)
                        : (qkv_conv + (size_t)off * cdim));
        bool gqa2 = (n_v_heads == nk_abs * 2);
        if (gqa2) {
            cu_gdn_chunk32_prep_wmma_gqa2_k<<<dim3(nc, nk_abs), dim3(128), 0, s>>>(
                qp, alpha + (size_t)off * n_v_heads, beta + (size_t)off * n_v_heads,
                ssm_a, ssm_dt, g_cu_gdn_w, g_cu_gdn_u, g_cu_gdn_q, g_cu_gdn_k, g_cu_gdn_m, g_cu_gdn_dec,
                g_cu_gdn_eg, g_cu_gdn_egk,
                n_k_heads, n_v_heads, cur, nc, fabsf(eps), qkv_bf16,
                has_def_conv ? reinterpret_cast<const uint16_t*>(raw_qkv) : nullptr,
                has_def_conv ? conv_w : nullptr,
                has_def_conv ? conv_st : nullptr,
                off);
        } else {
            cu_gdn_chunk32_prep_wmma_k<<<dim3(nc, n_v_heads), dim3(128), 0, s>>>(
                qp, alpha + (size_t)off * n_v_heads, beta + (size_t)off * n_v_heads,
                ssm_a, ssm_dt, g_cu_gdn_w, g_cu_gdn_u, g_cu_gdn_q, g_cu_gdn_k, g_cu_gdn_m, g_cu_gdn_dec,
                n_k_heads, n_v_heads, cur, nc, fabsf(eps), qkv_bf16,
                has_def_conv ? reinterpret_cast<const uint16_t*>(raw_qkv) : nullptr,
                has_def_conv ? conv_w : nullptr,
                has_def_conv ? conv_st : nullptr,
                off);
        }
        cu_gdn_chunk32_state_wmma_k<<<dim3(4, n_v_heads), dim3(128), 31232, s>>>(
            g_cu_gdn_w, g_cu_gdn_u, g_cu_gdn_q, g_cu_gdn_k, g_cu_gdn_m, g_cu_gdn_dec,
            gqa2 ? g_cu_gdn_eg : nullptr, gqa2 ? g_cu_gdn_egk : nullptr,
            ssm_state, g_cu_gdn_out_tile, n_k_heads, n_v_heads, cur, nc, sf16);
        rad_cuda_gdn_norm_gate_tile(
            s_v, g_cu_gdn_out_tile, out, z_bf16, ssm_norm,
            xf, sxf, k_sf_pad, n_v_heads, head_dim, off, cur, eps, wf);
    }
    if (has_def_conv) {
        rad_cuda_gdn_conv_state_upd_bf16(s_v, raw_qkv, conv_st, conv_dim_def, 4, b);
    }
    return 0;
}

extern "C" int rad_cuda_gdn_recur_chunk32(void* s_v, const float* qkv_conv, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, float* ssm_state, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps) {
    if (head_dim != 128 || b < 32) return 1;
    cudaStream_t s = (cudaStream_t)s_v; cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return 1;
    if (b >= 128) rad_cu_bf16_allow(qkv_conv); int qkv_bf16 = rad_cu_bf16_consume(qkv_conv);
    static int l2_tile = -1;
    if (l2_tile < 0) { const char* e = getenv("RAD_GDN_L2_TILE"); int v = (e && e[0]) ? atoi(e) : 512; l2_tile = (v >= 64) ? (v & ~31) : 4096; }
    int step_b = (b > l2_tile) ? l2_tile : b;
    int max_nc = (step_b + 31) / 32; if (!cu_ensure_gdn_scratch((size_t)n_v_heads * (size_t)max_nc)) return 1;
    int sf16 = cu_gdn_state_f16_enabled(); int nk_abs = (n_k_heads < 0) ? -n_k_heads : n_k_heads; size_t cdim = (size_t)(nk_abs * 2 + n_v_heads) * 128u;
    for (int off = 0; off < b; off += step_b) {
        int cur = (b - off < step_b) ? (b - off) : step_b; int nc = (cur + 31) / 32;
        const float* qp = qkv_bf16 ? reinterpret_cast<const float*>(reinterpret_cast<const uint16_t*>(qkv_conv) + (size_t)off * cdim) : (qkv_conv + (size_t)off * cdim);
        cu_gdn_chunk32_prep_wmma_k<<<dim3(nc, n_v_heads), dim3(128), 0, s>>>(qp, alpha + (size_t)off * n_v_heads, beta + (size_t)off * n_v_heads, ssm_a, ssm_dt, g_cu_gdn_w, g_cu_gdn_u, g_cu_gdn_q, g_cu_gdn_k, g_cu_gdn_m, g_cu_gdn_dec, n_k_heads, n_v_heads, cur, nc, fabsf(eps), qkv_bf16, nullptr, nullptr, nullptr, 0);
        cu_gdn_chunk32_state_wmma_k<<<dim3(4, n_v_heads), dim3(128), 31232, s>>>(g_cu_gdn_w, g_cu_gdn_u, g_cu_gdn_q, g_cu_gdn_k, g_cu_gdn_m, g_cu_gdn_dec, nullptr, nullptr, ssm_state, out + (size_t)off * (size_t)(n_v_heads * 128), n_k_heads, n_v_heads, cur, nc, sf16);
    }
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
    int K_len, int rank, float softcap, float evict_alpha, float moe_slope)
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
                if (d_best_b && evict_alpha > 0.0f) {
                    float eff_a = (evict_alpha > 1.0f) ? (evict_alpha - 1.0f) : evict_alpha;
                    float p_slot = fminf(1.0f, (1.0f / fmaxf(se, 1.0f)) * eff_a);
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

    if (tid == 0 && d_best_b) {
        int best_b = K_len;
        if (evict_alpha > 0.0f && K_len == 8) {
            bool moe_c = (evict_alpha > 1.0f);
            float c2 = moe_c ? 14.5f : 12.6f;
            float c3 = moe_c ? (moe_slope > 0.0f ? (14.5f + 1.0f * moe_slope) : 18.8f) : 14.0f;
            float c4 = moe_c ? (moe_slope > 0.0f ? (14.5f + 2.0f * moe_slope) : 23.0f) : 15.2f;
            float c6 = moe_c ? (moe_slope > 0.0f ? (14.5f + 4.0f * moe_slope) : 31.0f) : 18.0f;
            float c8 = moe_c ? (moe_slope > 0.0f ? (14.5f + 6.0f * moe_slope) : 38.5f) : 20.4f;
            float r2 = e2 / c2;
            float r3 = e3 / c3;
            float r4 = e4 / c4;
            float r6 = e6 / c6;
            float r8 = e_emit / c8;
            float br = r2;
            best_b = 2;
            if (r3 > br) { br = r3; best_b = 3; }
            if (r4 > br) { br = r4; best_b = 4; }
            if (r6 > br) { br = r6; best_b = 6; }
            if (r8 > br) { best_b = 8; }
        }
        d_best_b[u] = best_b;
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
                e_emit += fminf(1.0f, expf(node_lp[i] * lp_scale + (float)node_dep[i] * log_a));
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

static __device__ __forceinline__ float opt_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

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
    static float moe_slope = -1.0f;
    if (moe_slope < 0.0f) {
        const char* ev = getenv("RAD_DFLASH_MOE_SLOPE");
        if (ev && ev[0]) {
            moe_slope = strtof(ev, nullptr);
        } else {
            int dev = 0, maj = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                maj >= 12) {
                moe_slope = 1.5f;
            } else {
                moe_slope = 0.0f;
            }
        }
    }
    cu_dflash2_select_path_k<<<dim3(n_users), dim3(256), 0, (cudaStream_t)s_v>>>(
        cand_ids, cand_vals, h_proj, pred_cb, succ_cb, d_draft_toks, d_best_b, K_len, rank, softcap, evict_alpha, moe_slope);
    return 0;
}

extern "C" int rad_dflash2_select_tree(void* s_v, const int* cand_ids, const float* cand_vals, const float* h_proj, const uint16_t* pred_cb, const uint16_t* succ_cb, int* d_tree_toks, int* d_tree_parent, int* d_tree_depth, uint32_t* d_tree_anc, int* d_best_b, int k_len, int tree_b, int rank, float softcap, float evict_alpha) {
    cu_dflash2_select_tree_k<<<dim3(1), dim3(256), 0, (cudaStream_t)s_v>>>(
        cand_ids, cand_vals, h_proj, pred_cb, succ_cb, d_tree_toks, d_tree_parent, d_tree_depth, d_tree_anc, d_best_b, k_len, tree_b, rank, softcap, evict_alpha);
    return 0;
}

__global__ void cu_dstreamer_pack_verify_meta_k(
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

extern "C" int rad_dstreamer_pack_verify_meta(void* s_v, const int* d_tree_pack, int* d_verify_meta, int pos0, int b, int is_tree) {
    cu_dstreamer_pack_verify_meta_k<<<dim3(1), dim3(32), 0, (cudaStream_t)s_v>>>(
        d_tree_pack, d_verify_meta, pos0, b, is_tree
    );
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

namespace {

struct CuGdnChainArgs16 {
    float* conv[16];
    float* ssm[16];
    int off[16];
    int len[16];
};

__global__ void cu_gdn_conv_silu_chain_multi_k(
    const float* __restrict__ qkv_raw,
    const float* __restrict__ conv_w,
    CuGdnChainArgs16 args,
    float* __restrict__ qkv_out,
    int conv_dim, int d_conv, int n_users)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int u = blockIdx.y;
    if (c >= conv_dim || u >= n_users) return;
    int ku = args.len[u];
    if (ku <= 0) return;
    int off = args.off[u];
    const float* cs = args.conv[u];
    const float* qr = qkv_raw + (size_t)off * (size_t)conv_dim;
    float* qo = qkv_out + (size_t)off * (size_t)conv_dim;
    int hist = d_conv - 1;
    const float* wc = conv_w + (size_t)c * (size_t)d_conv;
    float h0 = (hist >= 1) ? cs[(size_t)0 * conv_dim + c] : 0.0f;
    float h1 = (hist >= 2) ? cs[(size_t)1 * conv_dim + c] : 0.0f;
    float h2 = (hist >= 3) ? cs[(size_t)2 * conv_dim + c] : 0.0f;
    float w0 = wc[0], w1 = (d_conv > 1) ? wc[1] : 0.0f, w2 = (d_conv > 2) ? wc[2] : 0.0f, w3 = (d_conv > 3) ? wc[3] : 0.0f;
    for (int t = 0; t < ku; ++t) {
        float x = qr[(size_t)t * conv_dim + c];
        float acc = (d_conv == 4) ? fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))) : (x * w0);
        qo[(size_t)t * conv_dim + c] = acc / (1.0f + __expf(-acc));
        h0 = h1; h1 = h2; h2 = x;
    }
}

__global__ void cu_gdn_recur_chain_multi_128_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    CuGdnChainArgs16 args,
    float* __restrict__ out,
    int n_k_heads, int n_v_heads, int n_users, float eps, int state_f16)
{
    int hv = blockIdx.x;
    int u = blockIdx.y;
    if (hv >= n_v_heads || u >= n_users) return;
    int ku = args.len[u];
    if (ku <= 0) return;
    int off = args.off[u];
    const float* ssm_state = args.ssm[u];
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
    size_t h_off = (size_t)hv * 16384u;

    __shared__ float4 sm_q[32];
    __shared__ float4 sm_k[32];
    __shared__ float sm_y[128];
    __shared__ float sm_sc[2];

    float4 wv_norm = (sg == 0) ? reinterpret_cast<const float4*>(ssm_norm)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 sr[8];
    if (state_f16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = opt_load4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane];
    }

    const float* qkv_u = qkv_conv + (size_t)off * (size_t)conv_dim;
    const float* z_u = z + (size_t)off * (size_t)v_dim;
    const float* a_u = alpha + (size_t)off * (size_t)n_v_heads;
    const float* b_u = beta + (size_t)off * (size_t)n_v_heads;
    float* out_u = out + (size_t)off * (size_t)v_dim;

    for (int t = 0; t < ku; ++t) {
        const float* qt = qkv_u + (size_t)t * (size_t)conv_dim;
        if (sg == 0) {
            float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
            float qq = opt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            float inv_q = rsqrtf(qq + aeps) * 0.08838834764831845f;
            sm_q[lane] = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
            if (lane == 0) {
                float a_in = a_u[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
                sm_sc[0] = expf(sa * sp);
                sm_sc[1] = 1.0f / (1.0f + expf(-b_u[(size_t)t * n_v_heads + hv]));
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
        __syncthreads();
        if (sg == 0) {
            size_t base = ((size_t)t * n_v_heads + hv) * 128u;
            float4 yo = reinterpret_cast<const float4*>(sm_y)[lane];
            float ss = opt_warp_sum(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w);
            float inv = rsqrtf(ss * (1.0f / 128.0f) + aeps);
            float4 zv = reinterpret_cast<const float4*>(z_u + base)[lane];
            float gx = use_sig ? (1.0f / (1.0f + expf(-zv.x))) : (zv.x / (1.0f + expf(-zv.x)));
            float gy = use_sig ? (1.0f / (1.0f + expf(-zv.y))) : (zv.y / (1.0f + expf(-zv.y)));
            float gz = use_sig ? (1.0f / (1.0f + expf(-zv.z))) : (zv.z / (1.0f + expf(-zv.z)));
            float gw = use_sig ? (1.0f / (1.0f + expf(-zv.w))) : (zv.w / (1.0f + expf(-zv.w)));
            reinterpret_cast<float4*>(out_u + base)[lane] = make_float4(
                yo.x * inv * wv_norm.x * gx,
                yo.y * inv * wv_norm.y * gy,
                yo.z * inv * wv_norm.z * gz,
                yo.w * inv * wv_norm.w * gw);
        }
        if (t + 1 < ku) __syncthreads();
    }
}

__global__ void cu_gdn_commit_conv_multi_k(
    const float* __restrict__ qkv_raw,
    CuGdnChainArgs16 args,
    int conv_dim, int d_conv, int n_users)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int u = blockIdx.y;
    if (c >= conv_dim || u >= n_users) return;
    int n_acc = args.len[u];
    if (n_acc <= 0) return;
    const float* qr = qkv_raw + (size_t)args.off[u] * (size_t)conv_dim;
    float* cs = args.conv[u];
    int hist = d_conv - 1;
    float tmp[8];
    for (int tap = 0; tap < hist; ++tap) {
        int idx = n_acc - hist + tap;
        tmp[tap] = (idx < 0) ? cs[(size_t)(idx + hist) * conv_dim + c] : qr[(size_t)idx * conv_dim + c];
    }
    for (int tap = 0; tap < hist; ++tap) cs[(size_t)tap * conv_dim + c] = tmp[tap];
}

__global__ void cu_gdn_commit_ssm_multi_128_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    CuGdnChainArgs16 args,
    int n_k_heads, int n_v_heads, int n_users, float eps, int state_f16)
{
    int hv = blockIdx.x;
    int u = blockIdx.y;
    if (hv >= n_v_heads || u >= n_users) return;
    int n_acc = args.len[u];
    if (n_acc <= 0) return;
    int off = args.off[u];
    float* ssm_state = args.ssm[u];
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
    if (state_f16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = opt_load4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane];
    }
    const float* qkv_u = qkv_conv + (size_t)off * (size_t)conv_dim;
    const float* a_u = alpha + (size_t)off * (size_t)n_v_heads;
    const float* b_u = beta + (size_t)off * (size_t)n_v_heads;
    for (int t = 0; t < n_acc; ++t) {
        const float* qt = qkv_u + (size_t)t * (size_t)conv_dim;
        if (sg == 0) {
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float kk = opt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            float inv_k = rsqrtf(kk + aeps);
            sm_k[lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
            if (lane == 0) {
                float a_in = a_u[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
                sm_sc[0] = expf(sa * sp);
                sm_sc[1] = 1.0f / (1.0f + expf(-b_u[(size_t)t * n_v_heads + hv]));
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
            float km = opt_warp_sum(sr[i].x * kv.x + sr[i].y * kv.y + sr[i].z * kv.z + sr[i].w * kv.w);
            float di = (v_arr[i] - km) * bv;
            sr[i].x = fmaf(kv.x, di, sr[i].x);
            sr[i].y = fmaf(kv.y, di, sr[i].y);
            sr[i].z = fmaf(kv.z, di, sr[i].z);
            sr[i].w = fmaf(kv.w, di, sr[i].w);
        }
        if (t + 1 < n_acc) __syncthreads();
    }
    if (state_f16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) opt_store4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i];
    }
}

}

extern "C" int rad_llm_gdn_recur_chain_multi(
    void* s_v, const float* qkv_raw, const float* conv_w, float* qkv_conv,
    const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    float* const* conv_ptrs, float* const* ssm_ptrs, const int* offsets, const int* lengths,
    float* out, int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_users, float eps)
{
    if (head_dim != 128 || d_conv != 4 || n_users <= 0 || n_users > 256) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int sf16 = cu_gdn_state_f16_enabled();
    for (int u0 = 0; u0 < n_users; u0 += 16) {
        int cnt = (n_users - u0 > 16) ? 16 : (n_users - u0);
        CuGdnChainArgs16 args{};
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            args.conv[i] = conv_ptrs[u];
            args.ssm[i] = ssm_ptrs[u];
            args.off[i] = offsets[u];
            args.len[i] = lengths[u];
        }
        cu_gdn_conv_silu_chain_multi_k<<<dim3((conv_dim + 255) / 256, cnt), dim3(256), 0, s>>>(
            qkv_raw, conv_w, args, qkv_conv, conv_dim, d_conv, cnt);
        cu_gdn_recur_chain_multi_128_k<<<dim3(n_v_heads, cnt), dim3(512), 0, s>>>(
            qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, args, out, n_k_heads, n_v_heads, cnt, eps, sf16);
    }
    return 0;
}

extern "C" int rad_llm_gdn_commit_path_multi(
    void* s_v, const float* qkv_raw, const float* qkv_conv, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt,
    float* const* conv_ptrs, float* const* ssm_ptrs, const int* offsets, const int* acc_lens,
    int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_users, float eps)
{
    if (head_dim != 128 || d_conv > 8 || n_users <= 0 || n_users > 256) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int sf16 = cu_gdn_state_f16_enabled();
    for (int u0 = 0; u0 < n_users; u0 += 16) {
        int cnt = (n_users - u0 > 16) ? 16 : (n_users - u0);
        CuGdnChainArgs16 args{};
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            args.conv[i] = conv_ptrs[u];
            args.ssm[i] = ssm_ptrs[u];
            args.off[i] = offsets[u];
            args.len[i] = acc_lens[u];
        }
        cu_gdn_commit_conv_multi_k<<<dim3((conv_dim + 255) / 256, cnt), dim3(256), 0, s>>>(
            qkv_raw, args, conv_dim, d_conv, cnt);
        cu_gdn_commit_ssm_multi_128_k<<<dim3(n_v_heads, cnt), dim3(512), 0, s>>>(
            qkv_conv, alpha, beta, ssm_a, ssm_dt, args, n_k_heads, n_v_heads, cnt, eps, sf16);
    }
    return 0;
}

struct cu_df2_q8_1_blk {
    float d;
    int32_t s;
    uint32_t q[8];
};

static __device__ __forceinline__ uint32_t cu_df2_pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return ((uint32_t)(uint8_t)a) | (((uint32_t)(uint8_t)b) << 8) | (((uint32_t)(uint8_t)c) << 16) | (((uint32_t)(uint8_t)d) << 24);
}

__global__ void cu_dflash2_conv_packed_k(
    const float* __restrict__ hidden,
    const float* __restrict__ dynamic,
    const float* __restrict__ base_kernel,
    const int* __restrict__ d_is_anchor,
    float* __restrict__ out,
    int n_embd, int group_size, int side, int add_mode)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y;
    if (c >= n_embd) return;
    int not_anchor = (d_is_anchor[bt] == 0);
    int n_groups = n_embd / group_size;
    int g = c / group_size;
    const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[(size_t)bt * n_embd + c];
    float v1 = not_anchor ? hidden[(size_t)(bt - 1) * n_embd + c] : 0.0f;
    float res = w0 * v0 + w1 * v1;
    if (add_mode) out[(size_t)bt * n_embd + c] += res;
    else out[(size_t)bt * n_embd + c] = res;
}

__global__ void cu_dflash2_conv_packed_q8_k(
    const float* __restrict__ hidden,
    const float* __restrict__ dynamic,
    const float* __restrict__ base_kernel,
    const int* __restrict__ d_is_anchor,
    cu_df2_q8_1_blk* __restrict__ out_q8,
    int n_embd, int group_size, int side)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nblk = n_embd >> 5;
    int b = blockIdx.x * 4 + wid;
    if (b >= nblk) return;
    int bt = blockIdx.y;
    int c = (b << 5) + lane;
    int not_anchor = (d_is_anchor[bt] == 0);
    int n_groups = n_embd / group_size;
    int g = c / group_size;
    const float* dyn_t = dynamic + (size_t)bt * (size_t)(4 * n_groups) + (size_t)(side * 2 * n_groups);
    const float* base_s = base_kernel + (size_t)(side * 2 * n_embd);
    float w0 = base_s[c] + dyn_t[g];
    float w1 = base_s[n_embd + c] + dyn_t[n_groups + g];
    float v0 = hidden[(size_t)bt * n_embd + c];
    float v1 = not_anchor ? hidden[(size_t)(bt - 1) * n_embd + c] : 0.0f;
    float v = w0 * v0 + w1 * v1;
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    int32_t qsum = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    int q1 = __shfl_down_sync(0xffffffffu, qi, 1);
    int q2 = __shfl_down_sync(0xffffffffu, qi, 2);
    int q3 = __shfl_down_sync(0xffffffffu, qi, 3);
    cu_df2_q8_1_blk* dst = out_q8 + (size_t)bt * nblk + b;
    if (lane == 0) {
        dst->d = d;
        dst->s = qsum;
    }
    if ((lane & 3) == 0) {
        dst->q[lane >> 2] = cu_df2_pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    }
}

__global__ void cu_dflash2_gather_pred_f32_k(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const int* __restrict__ d_idx,
    int n_embd)
{
    int j4 = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    int n4 = n_embd >> 2;
    if (j4 >= n4) return;
    int srow = d_idx[row];
    reinterpret_cast<float4*>(dst + (size_t)row * n_embd)[j4] =
        reinterpret_cast<const float4*>(src + (size_t)srow * n_embd)[j4];
}

__global__ void cu_dflash2_select_path_packed_k(
    const int* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    const float* __restrict__ h_proj,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    const int* __restrict__ d_u_off,
    const int* __restrict__ d_u_len,
    const int* __restrict__ d_p_off,
    int* __restrict__ d_draft_toks,
    int rank, float softcap)
{
    int tid = threadIdx.x;
    int u = blockIdx.x;
    int uoff = d_u_off[u];
    int K_len = d_u_len[u];
    int poff = d_p_off[u];
    if (K_len <= 1) return;
    int* out_toks = d_draft_toks + uoff;
    const int* cids = cand_ids + poff * 16;
    const float* cvals = cand_vals + poff * 16;
    const float* hp_base = h_proj + (size_t)poff * rank;

    __shared__ float cond_s[256];
    __shared__ float scores_s[16];
    __shared__ int prev_tok;

    if (tid == 0) prev_tok = out_toks[0];
    __syncthreads();

    for (int slot = 1; slot < K_len; ++slot) {
        int pt = prev_tok;
        const float* hp = hp_base + (size_t)(slot - 1) * rank;
        const uint16_t* pb = pred_cb + (size_t)pt * rank;
        if (tid < rank) cond_s[tid] = opt_bf16_f32(pb[tid]) * hp[tid];
        __syncthreads();

        int cand_idx = tid >> 4;
        int lane16 = tid & 15;
        int cid = cids[(slot - 1) * 16 + cand_idx];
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
            float sc = cvals[(slot - 1) * 16 + cand_idx] + dot;
            if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
            scores_s[cand_idx] = sc;
        }
        __syncthreads();

        if (tid < 16) {
            float bv = scores_s[tid];
            int bi = tid;
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0x0000ffffu, bv, off, 16);
                int oi = __shfl_down_sync(0x0000ffffu, bi, off, 16);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (tid == 0) {
                int chosen = cids[(slot - 1) * 16 + bi];
                out_toks[slot] = chosen;
                prev_tok = chosen;
            }
        }
        __syncthreads();
    }
}

extern "C" int rad_dflash2_conv_packed(void* s_v, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, float* out, int n_embd, int group_size, int side, int b) {
    cu_dflash2_conv_packed_k<<<dim3((n_embd + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(hidden, dynamic, base_kernel, d_is_anchor, out, n_embd, group_size, side, 0);
    return 0;
}

extern "C" void rad_cu_invalidate_xi8(const void* xq);

extern "C" int rad_dflash2_conv_packed_q8(void* s_v, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, void* out_q8, int n_embd, int group_size, int side, int b) {
    if ((n_embd & 31) != 0 || b <= 0) return 1;
    rad_cu_invalidate_xi8(out_q8);
    int nblk = n_embd >> 5;
    cu_dflash2_conv_packed_q8_k<<<dim3((nblk + 3) / 4, b), dim3(128), 0, (cudaStream_t)s_v>>>(hidden, dynamic, base_kernel, d_is_anchor, reinterpret_cast<cu_df2_q8_1_blk*>(out_q8), n_embd, group_size, side);
    return 0;
}

extern "C" int rad_dflash2_conv_add_packed(void* s_v, const float* hidden, const float* dynamic, const float* base_kernel, const int* d_is_anchor, float* x_inout, int n_embd, int group_size, int side, int b) {
    cu_dflash2_conv_packed_k<<<dim3((n_embd + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(hidden, dynamic, base_kernel, d_is_anchor, x_inout, n_embd, group_size, side, 1);
    return 0;
}

extern "C" int rad_dflash2_gather_pred_f32(void* s_v, const float* src, float* dst, const int* d_idx, int n_embd, int n_pred) {
    if ((n_embd & 3) != 0 || n_pred <= 0) return 1;
    int n4 = n_embd >> 2;
    cu_dflash2_gather_pred_f32_k<<<dim3((n4 + 255) / 256, n_pred), dim3(256), 0, (cudaStream_t)s_v>>>(src, dst, d_idx, n_embd);
    return 0;
}

extern "C" int rad_dflash2_select_path_packed(void* s_v, const int* cand_ids, const float* cand_vals, const float* h_proj, const uint16_t* pred_cb, const uint16_t* succ_cb, const int* d_u_off, const int* d_u_len, const int* d_p_off, int* d_draft_toks, int n_users, int rank, float softcap) {
    cu_dflash2_select_path_packed_k<<<dim3(n_users), dim3(256), 0, (cudaStream_t)s_v>>>(cand_ids, cand_vals, h_proj, pred_cb, succ_cb, d_u_off, d_u_len, d_p_off, d_draft_toks, rank, softcap);
    return 0;
}
