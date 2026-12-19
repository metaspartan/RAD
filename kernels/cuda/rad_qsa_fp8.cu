#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <unordered_map>

namespace {

struct Qfp8KmxShadow {
    uint8_t* k8;
    uint8_t* ksf;
    int max_ctx;
    int n_head_kv;
    int valid_n;
};

static std::unordered_map<const __half*, Qfp8KmxShadow> g_qfp8_kmx;

struct Qfp8VmxShadow {
    uint8_t* v8;
    float* vsc;
    int max_ctx;
    int n_head_kv;
    int valid_n;
};

static std::unordered_map<const __half*, Qfp8VmxShadow> g_qfp8_vmx;

static bool qfp8_vfp8_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_QSA_VFP8");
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

static bool qfp8_kmx_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_QSA_KMX");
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
static __device__ __forceinline__ float qfp8_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ float qfp8_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ uint16_t qfp8_cvt_e4m3x2(float a, float b) {
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ void qfp8_ue8m0_from_amax(float amax, uint8_t& sf, float& inv_sf) {
    float e_raw = amax * (1.0f / 448.0f);
    if (e_raw <= 1e-30f) {
        sf = 127u;
        inv_sf = 0.0f;
        return;
    }
    uint32_t bits = __float_as_uint(e_raw);
    int exp_u = (int)((bits >> 23) & 0xffu) - 127;
    if ((bits & 0x7fffffu) != 0u) exp_u += 1;
    int ue8 = exp_u + 127;
    if (ue8 < 1) ue8 = 1;
    if (ue8 > 254) ue8 = 254;
    sf = (uint8_t)ue8;
    inv_sf = __uint_as_float((uint32_t)(254 - ue8) << 23);
}

static __device__ __forceinline__ void qfp8_mma_m16n8k32(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

__global__ void cu_qsa_k_f16_to_mxfp8_k(
    const __half* __restrict__ K_cache,
    uint8_t* __restrict__ K_mxfp8,
    uint8_t* __restrict__ K_sf,
    int s0, int n_new, int n_head_kv)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int kh = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int li = blockIdx.y * 4 + wid;
    if (kh >= n_head_kv || li >= n_new) return;
    int ks = s0 + li;
    size_t row = (size_t)ks * (size_t)n_head_kv + (size_t)kh;
    uint4 kv = *reinterpret_cast<const uint4*>(K_cache + row * 256u + lane * 8);
    const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
    float2 f0 = __half22float2(kh2[0]);
    float2 f1 = __half22float2(kh2[1]);
    float2 f2 = __half22float2(kh2[2]);
    float2 f3 = __half22float2(kh2[3]);
    float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                     fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    uint8_t sf;
    float inv_sf;
    qfp8_ue8m0_from_amax(am, sf, inv_sf);
    uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(f0.x * inv_sf, f0.y * inv_sf)
                | ((uint32_t)qfp8_cvt_e4m3x2(f1.x * inv_sf, f1.y * inv_sf) << 16);
    uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(f2.x * inv_sf, f2.y * inv_sf)
                | ((uint32_t)qfp8_cvt_e4m3x2(f3.x * inv_sf, f3.y * inv_sf) << 16);
    *reinterpret_cast<uint2*>(K_mxfp8 + row * 256u + lane * 8) = make_uint2(p0, p1);
    if ((lane & 3) == 0) K_sf[row * 8u + (lane >> 2)] = sf;
#endif
}

static bool qfp8_prepare_kmx(
    cudaStream_t s, const __half* kc, int pos0, int b, int n_head_kv, int max_ctx,
    const uint8_t** out_k8, const uint8_t** out_ksf)
{
    *out_k8 = nullptr;
    *out_ksf = nullptr;
    if (!qfp8_kmx_enabled() || !kc || n_head_kv <= 0 || max_ctx <= 0) return false;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool capturing = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    auto it = g_qfp8_kmx.find(kc);
    if (it == g_qfp8_kmx.end() || it->second.max_ctx < max_ctx || it->second.n_head_kv != n_head_kv) {
        if (capturing) return false;
        size_t need_k8 = (size_t)max_ctx * (size_t)n_head_kv * 256u;
        size_t need_ksf = (size_t)max_ctx * (size_t)n_head_kv * 8u;
        int dev = 0, integ = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            (void)cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
        }
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
            if (tot_b < (32ULL << 30)) return false;
            if (!integ && free_b < need_k8 + need_ksf + (16ULL << 30)) return false;
        }
        if (it != g_qfp8_kmx.end()) {
            if (it->second.k8) (void)cudaFree(it->second.k8);
            if (it->second.ksf) (void)cudaFree(it->second.ksf);
        }
        uint8_t* k8 = nullptr;
        uint8_t* ksf = nullptr;
        if (cudaMalloc(&k8, need_k8) != cudaSuccess) return false;
        if (cudaMalloc(&ksf, need_ksf) != cudaSuccess) {
            (void)cudaFree(k8);
            return false;
        }
        Qfp8KmxShadow sh{k8, ksf, max_ctx, n_head_kv, 0};
        g_qfp8_kmx[kc] = sh;
        it = g_qfp8_kmx.find(kc);
    }
    Qfp8KmxShadow& sh = it->second;
    int end_tok = pos0 + b;
    if (end_tok > max_ctx) end_tok = max_ctx;
    int start_q = (pos0 == 0 || pos0 < sh.valid_n) ? pos0 : sh.valid_n;
    if (start_q < end_tok) {
        int n_new = end_tok - start_q;
        cu_qsa_k_f16_to_mxfp8_k<<<dim3(n_head_kv, (n_new + 3) / 4), dim3(128), 0, s>>>(
            kc, sh.k8, sh.ksf, start_q, n_new, n_head_kv);
        sh.valid_n = end_tok;
    }
    *out_k8 = sh.k8;
    *out_ksf = sh.ksf;
    return true;
}

__global__ void cu_qsa_v_f16_to_fp8_k(
    const __half* __restrict__ V_cache,
    uint8_t* __restrict__ V_fp8,
    float* __restrict__ V_sc,
    int s0, int n_new, int n_head_kv)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int kh = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int li = blockIdx.y * 4 + wid;
    if (kh >= n_head_kv || li >= n_new) return;
    int ks = s0 + li;
    size_t row = (size_t)ks * (size_t)n_head_kv + (size_t)kh;
    uint4 vv = *reinterpret_cast<const uint4*>(V_cache + row * 256u + lane * 8);
    const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
    float2 f0 = __half22float2(vh2[0]);
    float2 f1 = __half22float2(vh2[1]);
    float2 f2 = __half22float2(vh2[2]);
    float2 f3 = __half22float2(vh2[3]);
    float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                     fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    am = qfp8_warp_max(am);
    float vsc = am * (1.0f / 448.0f);
    float inv = (vsc > 1e-30f) ? (1.0f / vsc) : 0.0f;
    uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(f0.x * inv, f0.y * inv)
                | ((uint32_t)qfp8_cvt_e4m3x2(f1.x * inv, f1.y * inv) << 16);
    uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(f2.x * inv, f2.y * inv)
                | ((uint32_t)qfp8_cvt_e4m3x2(f3.x * inv, f3.y * inv) << 16);
    *reinterpret_cast<uint2*>(V_fp8 + row * 256u + lane * 8) = make_uint2(p0, p1);
    if (lane == 0) V_sc[row] = vsc;
#endif
}

static bool qfp8_prepare_vmx(
    cudaStream_t s, const __half* vc, int pos0, int b, int n_head_kv, int max_ctx,
    const uint8_t** out_v8, const float** out_vsc)
{
    *out_v8 = nullptr;
    *out_vsc = nullptr;
    if (!qfp8_vfp8_enabled() || !vc || n_head_kv <= 0 || max_ctx <= 0) return false;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool capturing = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    auto it = g_qfp8_vmx.find(vc);
    if (it == g_qfp8_vmx.end() || it->second.max_ctx < max_ctx || it->second.n_head_kv != n_head_kv) {
        if (capturing) return false;
        size_t need_v8 = (size_t)max_ctx * (size_t)n_head_kv * 256u;
        size_t need_vsc = (size_t)max_ctx * (size_t)n_head_kv * sizeof(float);
        int dev = 0, integ = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            (void)cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
        }
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
            if (tot_b < (32ULL << 30)) return false;
            if (!integ && free_b < need_v8 + need_vsc + (16ULL << 30)) return false;
        }
        if (it != g_qfp8_vmx.end()) {
            if (it->second.v8) (void)cudaFree(it->second.v8);
            if (it->second.vsc) (void)cudaFree(it->second.vsc);
        }
        uint8_t* v8 = nullptr;
        float* vsc = nullptr;
        if (cudaMalloc(&v8, need_v8) != cudaSuccess) return false;
        if (cudaMalloc(&vsc, need_vsc) != cudaSuccess) {
            (void)cudaFree(v8);
            return false;
        }
        Qfp8VmxShadow sh{v8, vsc, max_ctx, n_head_kv, 0};
        g_qfp8_vmx[vc] = sh;
        it = g_qfp8_vmx.find(vc);
    }
    Qfp8VmxShadow& sh = it->second;
    int end_tok = pos0 + b;
    if (end_tok > max_ctx) end_tok = max_ctx;
    int start_q = (pos0 == 0 || pos0 < sh.valid_n) ? pos0 : sh.valid_n;
    if (start_q < end_tok) {
        int n_new = end_tok - start_q;
        cu_qsa_v_f16_to_fp8_k<<<dim3(n_head_kv, (n_new + 3) / 4), dim3(128), 0, s>>>(
            vc, sh.v8, sh.vsc, start_q, n_new, n_head_kv);
        sh.valid_n = end_tok;
    }
    *out_v8 = sh.v8;
    *out_vsc = sh.vsc;
    return true;
}

__global__ void cu_qsa_group_union4_sorted_k(
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    uint32_t* __restrict__ grp_union,
    int* __restrict__ grp_union_cnt,
    int b_cnt, int top_k_blocks)
{
    int grp = blockIdx.x;
    int t0 = grp * 4;
    if (t0 >= b_cnt) return;
    int ng = min(4, b_cnt - t0);
    int tid = threadIdx.x;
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
    __shared__ uint32_t sm_ht[4096];
    __shared__ uint32_t sm_bkt[4];
    __shared__ uint32_t sm_off[4];
    __shared__ uint32_t sm_tot;
    __shared__ int sm_ovf;
    for (int i = tid; i < 4096; i += 256) sm_ht[i] = 0xFFFFFFFFu;
    if (tid < 4) sm_bkt[tid] = 0u;
    if (tid == 0) sm_ovf = 0;
    __syncthreads();
    for (int g = 0; g < ng; ++g) {
        int ns = n_sel[t0 + g];
        const int* src = top_blocks + (size_t)(t0 + g) * (size_t)top_k_blocks;
        uint32_t bit = 1u << (uint32_t)g;
        for (int i = tid; i < ns; i += 256) {
            uint32_t blk = (uint32_t)src[i];
            uint32_t key = blk << 8;
            uint32_t h = (blk * 2654435761u) & 4095u;
            bool ok = false;
            for (int step = 0; step < 4096; ++step) {
                uint32_t slot = (h + (uint32_t)step) & 4095u;
                uint32_t cur = sm_ht[slot];
                if ((cur & 0xFFFFFF00u) == key) { atomicOr(&sm_ht[slot], bit); ok = true; break; }
                if (cur == 0xFFFFFFFFu) {
                    uint32_t old = atomicCAS(&sm_ht[slot], 0xFFFFFFFFu, key | bit);
                    if (old == 0xFFFFFFFFu) { ok = true; break; }
                    if ((old & 0xFFFFFF00u) == key) { atomicOr(&sm_ht[slot], bit); ok = true; break; }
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
    for (int i = tid; i < 4096; i += 256) {
        uint32_t v = sm_ht[i];
        if (v != 0xFFFFFFFFu) {
            uint32_t m = v & 0xFu;
            uint32_t b = ((m & 0x3u) ? 1u : 0u) | ((m & 0xCu) ? 2u : 0u);
            atomicAdd(&sm_bkt[b], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int b = 3; b >= 0; --b) {
            sm_off[b] = acc;
            acc += sm_bkt[b];
        }
        sm_tot = acc;
    }
    __syncthreads();
    if (sm_tot > 2048u) {
        if (tid == 0) grp_union_cnt[grp] = -1;
        return;
    }
    uint32_t* out_u = grp_union + (size_t)grp * 2048u;
    for (int i = tid; i < 4096; i += 256) {
        uint32_t v = sm_ht[i];
        if (v != 0xFFFFFFFFu) {
            uint32_t m = v & 0xFu;
            uint32_t b = ((m & 0x3u) ? 1u : 0u) | ((m & 0xCu) ? 2u : 0u);
            uint32_t idx = atomicAdd(&sm_off[b], 1u);
            if (idx < 2048u) out_u[idx] = v;
        }
    }
    __syncthreads();
    if (tid == 0) grp_union_cnt[grp] = (int)sm_tot;
}

__global__ void cu_qsa_group_union8_sorted_k(
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    uint32_t* __restrict__ grp_union,
    int* __restrict__ grp_union_cnt,
    int b_cnt, int top_k_blocks)
{
    int grp = blockIdx.x;
    int t0 = grp * 8;
    if (t0 >= b_cnt) return;
    int ng = min(8, b_cnt - t0);
    int tid = threadIdx.x;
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
    __shared__ uint32_t sm_bkt[16];
    __shared__ uint32_t sm_off[16];
    __shared__ uint32_t sm_tot;
    __shared__ int sm_ovf;
    for (int i = tid; i < 8192; i += 256) sm_ht[i] = 0xFFFFFFFFu;
    if (tid < 16) sm_bkt[tid] = 0u;
    if (tid == 0) sm_ovf = 0;
    __syncthreads();
    for (int g = 0; g < ng; ++g) {
        int ns = n_sel[t0 + g];
        const int* src = top_blocks + (size_t)(t0 + g) * (size_t)top_k_blocks;
        uint32_t bit = 1u << (uint32_t)g;
        for (int i = tid; i < ns; i += 256) {
            uint32_t blk = (uint32_t)src[i];
            uint32_t key = blk << 8;
            uint32_t h = (blk * 2654435761u) & 8191u;
            bool ok = false;
            for (int step = 0; step < 8192; ++step) {
                uint32_t slot = (h + (uint32_t)step) & 8191u;
                uint32_t cur = sm_ht[slot];
                if ((cur & 0xFFFFFF00u) == key) { atomicOr(&sm_ht[slot], bit); ok = true; break; }
                if (cur == 0xFFFFFFFFu) {
                    uint32_t old = atomicCAS(&sm_ht[slot], 0xFFFFFFFFu, key | bit);
                    if (old == 0xFFFFFFFFu) { ok = true; break; }
                    if ((old & 0xFFFFFF00u) == key) { atomicOr(&sm_ht[slot], bit); ok = true; break; }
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
    for (int i = tid; i < 8192; i += 256) {
        uint32_t v = sm_ht[i];
        if (v != 0xFFFFFFFFu) {
            uint32_t m = v & 0xFFu;
            uint32_t b = ((m & 0x03u) ? 1u : 0u) | ((m & 0x0Cu) ? 2u : 0u) | ((m & 0x30u) ? 4u : 0u) | ((m & 0xC0u) ? 8u : 0u);
            atomicAdd(&sm_bkt[b], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int b = 15; b >= 0; --b) {
            sm_off[b] = acc;
            acc += sm_bkt[b];
        }
        sm_tot = acc;
    }
    __syncthreads();
    if (sm_tot > 4096u) {
        if (tid == 0) grp_union_cnt[grp] = -1;
        return;
    }
    uint32_t* out_u = grp_union + (size_t)grp * 4096u;
    for (int i = tid; i < 8192; i += 256) {
        uint32_t v = sm_ht[i];
        if (v != 0xFFFFFFFFu) {
            uint32_t m = v & 0xFFu;
            uint32_t b = ((m & 0x03u) ? 1u : 0u) | ((m & 0x0Cu) ? 2u : 0u) | ((m & 0x30u) ? 4u : 0u) | ((m & 0xC0u) ? 8u : 0u);
            uint32_t idx = atomicAdd(&sm_off[b], 1u);
            if (idx < 4096u) out_u[idx] = v;
        }
    }
    __syncthreads();
    if (tid == 0) grp_union_cnt[grp] = (int)sm_tot;
}

__global__ void cu_qsa_gqa8_fp8_dh256_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const uint8_t* __restrict__ K_mxfp8,
    const uint8_t* __restrict__ K_sf,
    const __half* __restrict__ V_cache,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    constexpr int QG = 8;
    constexpr int QR = 64;
    constexpr int NTH = 256;
    int kh = blockIdx.x;
    int grp = (!is_tree && grp_union == nullptr) ? ((gridDim.y - 1) - blockIdx.y) : blockIdx.y;
    int t_blk = grp * QG;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wd = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(QG, b_cnt - t_blk);
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;
    size_t stride_kv = (size_t)n_head_kv * 256u;

    __shared__ __align__(16) uint8_t smQ[QR][256];
    __shared__ uint8_t smQ_sf[QR][8];
    __shared__ __align__(16) union {
        struct {
            uint8_t k[32][256];
            uint8_t k_sf[32][8];
        } kf;
        __half v[64][128];
        float s0[QR][32];
    } sm_u;
    __shared__ __align__(16) __half smP[QR][32];
    __shared__ float smM[QR];
    __shared__ float smL[QR];
    __shared__ float smAlpha[QR];
    __shared__ int sm_tpos[32];
    __shared__ uint16_t sm_tmask[32];
    __shared__ uint32_t sm_vneed;
    __shared__ uint32_t sm_tile_mask;

    int bk = lane >> 2;
    int ch_l = lane >> 1;
    int sub8 = lane & 1;
    for (int r = wid; r < QR; r += 8) {
        int m = r >> 3;
        int hl = r & 7;
        uint2* dq = reinterpret_cast<uint2*>(&smQ[r][((ch_l ^ (r & 7)) << 4) + (sub8 << 3)]);
        if (m < ng) {
            const float4* qp = reinterpret_cast<const float4*>(
                Q + (size_t)(t_blk + m) * stride_q + (size_t)(kh * 8 + hl) * 256u + lane * 8);
            float4 q0 = qp[0], q1 = qp[1];
            float am = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                             fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t sf;
            float inv_sf;
            qfp8_ue8m0_from_amax(am, sf, inv_sf);
            uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(q0.x * inv_sf, q0.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q0.z * inv_sf, q0.w * inv_sf) << 16);
            uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(q1.x * inv_sf, q1.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q1.z * inv_sf, q1.w * inv_sf) << 16);
            *dq = make_uint2(p0, p1);
            if ((lane & 3) == 0) smQ_sf[r][bk] = sf;
        } else {
            *dq = make_uint2(0u, 0u);
            if ((lane & 3) == 0) smQ_sf[r][bk] = 127u;
        }
    }
    if (tid < QR) {
        smM[tid] = -1e30f;
        smL[tid] = 0.0f;
        smAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const uint32_t* usrc = (grp_union != nullptr) ? (grp_union + (size_t)grp * 4096u) : nullptr;
    int r0 = wm * 16 + gid;
    int r1 = r0 + 8;
    uint32_t warp_q_mask = 0x3u << (wm * 2);

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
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
                    uint16_t tm = 0u;
                    if (bl < nb) {
                        uint32_t e = usrc[idx + bl];
                        sm_tpos[tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sb);
                        tm = (uint16_t)(e & 0xFFu);
                    } else {
                        sm_tpos[tid] = -1;
                    }
                    sm_tmask[tid] = tm;
                    uint32_t or_m = tm;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
                    if (tid == 0) sm_tile_mask = or_m;
                }
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    int ks = (tid < n_kv) ? (idx + tid) : -1;
                    sm_tpos[tid] = ks;
                    uint16_t m = 0u;
                    if (is_tree) m = 0xFFu;
                    else if (ks >= 0) {
                        for (int g = 0; g < ng; ++g) {
                            int nv_g = (pos0 + t_blk + g + 1) / kpool;
                            if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) m |= (uint16_t)(1u << g);
                        }
                    }
                    sm_tmask[tid] = m;
                    uint32_t or_m = m;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
                    if (tid == 0) sm_tile_mask = or_m;
                }
            } else {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    sm_tpos[tid] = (tid < n_kv) ? (idx + tid) : -1;
                    if (tid == 0) sm_tile_mask = 0xFFu;
                }
            }
            if (tid == 0) sm_vneed = 0u;
            __syncthreads();

            uint32_t tile_mask = sm_tile_mask;
            if (check_mask && tile_mask == 0u) continue;
            bool warp_need = (!check_mask) || ((tile_mask & warp_q_mask) != 0u);

            if (K_mxfp8 != nullptr) {
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c16 = li & 15;
                    int ks = (j < n_kv) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.kf.k[j][(c16 ^ (j & 7)) << 4]));
                    if (ks >= 0) {
                        const void* sp = K_mxfp8 + ((size_t)ks * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_u.kf.k[j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (tid < 32) {
                    int ks_s = (tid < n_kv) ? sm_tpos[tid] : -1;
                    uint2 sf2 = (ks_s >= 0) ? *reinterpret_cast<const uint2*>(K_sf + ((size_t)ks_s * (size_t)n_head_kv + (size_t)kh) * 8u) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
                    *reinterpret_cast<uint2*>(sm_u.kf.k_sf[tid]) = sf2;
                }
                asm volatile("cp.async.commit_group;\n");
                asm volatile("cp.async.wait_group 0;\n");
            } else {
#pragma unroll
                for (int j = wid; j < 32; j += 8) {
                    int ks = (j < n_kv) ? sm_tpos[j] : -1;
                    uint2* dk = reinterpret_cast<uint2*>(&sm_u.kf.k[j][((ch_l ^ (j & 7)) << 4) + (sub8 << 3)]);
                    if (ks >= 0) {
                        uint4 kv = *reinterpret_cast<const uint4*>(K_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + lane * 8);
                        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
                        float2 f0 = __half22float2(kh2[0]);
                        float2 f1 = __half22float2(kh2[1]);
                        float2 f2 = __half22float2(kh2[2]);
                        float2 f3 = __half22float2(kh2[3]);
                        float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                         fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                        uint8_t sf;
                        float inv_sf;
                        qfp8_ue8m0_from_amax(am, sf, inv_sf);
                        uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(f0.x * inv_sf, f0.y * inv_sf)
                                    | ((uint32_t)qfp8_cvt_e4m3x2(f1.x * inv_sf, f1.y * inv_sf) << 16);
                        uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(f2.x * inv_sf, f2.y * inv_sf)
                                    | ((uint32_t)qfp8_cvt_e4m3x2(f3.x * inv_sf, f3.y * inv_sf) << 16);
                        *dk = make_uint2(p0, p1);
                        if ((lane & 3) == 0) sm_u.kf.k_sf[j][bk] = sf;
                    } else {
                        *dk = make_uint2(0u, 0u);
                        if ((lane & 3) == 0) sm_u.kf.k_sf[j][bk] = 127u;
                    }
                }
            }
            __syncthreads();

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (warp_need) {
                int qr = wm * 16 + (lane & 15);
                int kr = wd * 16 + ((lane >> 4) * 8) + (lane & 7);
                int k0_sf = wd * 16 + gid;
                int k1_sf = k0_sf + 8;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    int qch = kk * 2 + (lane >> 4);
                    uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qch ^ (qr & 7)) << 4]));
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                    int kch = kk * 2 + ((lane >> 3) & 1);
                    uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.kf.k[kr][(kch ^ (kr & 7)) << 4]));
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(kb_addr));
                    uint32_t sfa = (tid4 == 0) ? (uint32_t)smQ_sf[r0][kk] : ((tid4 == 1) ? (uint32_t)smQ_sf[r1][kk] : 0u);
                    uint32_t sfb0 = (tid4 == 0) ? (uint32_t)sm_u.kf.k_sf[k0_sf][kk] : 0u;
                    uint32_t sfb1 = (tid4 == 0) ? (uint32_t)sm_u.kf.k_sf[k1_sf][kk] : 0u;
                    qfp8_mma_m16n8k32(s0, a0, a1, a2, a3, b0_0, b1_0, sfa, sfb0);
                    qfp8_mma_m16n8k32(s1, a0, a1, a2, a3, b0_1, b1_1, sfa, sfb1);
                }
            }
            __syncthreads();

            if (warp_need) {
                sm_u.s0[r0][wd * 16 + tid4 * 2] = s0[0];
                sm_u.s0[r0][wd * 16 + tid4 * 2 + 1] = s0[1];
                sm_u.s0[r1][wd * 16 + tid4 * 2] = s0[2];
                sm_u.s0[r1][wd * 16 + tid4 * 2 + 1] = s0[3];
                sm_u.s0[r0][wd * 16 + 8 + tid4 * 2] = s1[0];
                sm_u.s0[r0][wd * 16 + 8 + tid4 * 2 + 1] = s1[1];
                sm_u.s0[r1][wd * 16 + 8 + tid4 * 2] = s1[2];
                sm_u.s0[r1][wd * 16 + 8 + tid4 * 2 + 1] = s1[3];
            }
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[lane] : -1;
            uint16_t tmsk = (lane < n_kv) ? sm_tmask[lane] : 0u;
            int m_soft = wm * 2 + wd;
            bool m_active = (m_soft < ng) && (!check_mask || ((tile_mask & (1u << m_soft)) != 0u));
            int r_base = m_soft * 8;
            if (m_active) {
                int q_idx = t_blk + m_soft;
                int q_pos = pos0 + q_idx;
                bool ok = (ks >= 0);
                if (ok && check_mask && ((tmsk & (uint16_t)(1u << m_soft)) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) {
                        uint64_t anc = (d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;
                        if (ks >= pos0 && (((anc >> (ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                    } else {
                        if (ks > q_pos) ok = false;
                    }
                }
#pragma unroll
                for (int hl = 0; hl < 8; ++hl) {
                    int r = r_base + hl;
                    float sc = ok ? (sm_u.s0[r][lane] * scale) : -1e30f;
                    if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                    float sc_l2 = ok ? (sc * log2e) : -1e30f;
                    float row_m = qfp8_warp_max(sc_l2);
                    float old_m = smM[r];
                    float new_m = fmaxf(old_m, row_m);
                    bool need = (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                    if (need) {
                        float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                        bool keep_k = (ok && sc_l2 >= new_m - 24.0f);
                        uint32_t kmask = __ballot_sync(0xffffffffu, keep_k);
                        if (lane == 0 && kmask) atomicOr(&sm_vneed, kmask);
                        float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                        float row_l = qfp8_warp_sum(pv);
                        smP[r][lane] = __float2half(pv);
                        if (lane == 0) {
                            smM[r] = new_m;
                            smL[r] = smL[r] * alpha + row_l;
                            smAlpha[r] = alpha;
                        }
                    } else {
                        smP[r][lane] = __float2half(0.0f);
                        if (lane == 0) smAlpha[r] = 1.0f;
                    }
                }
            } else if (warp_need) {
#pragma unroll
                for (int hl = 0; hl < 8; ++hl) {
                    int r = r_base + hl;
                    smP[r][lane] = __float2half(0.0f);
                    if (lane == 0) smAlpha[r] = 1.0f;
                }
            }
            __syncthreads();

            uint32_t vneed = sm_vneed;
            if (vneed == 0u) continue;

            uint32_t pa0_0 = 0u, pa1_0 = 0u, pa2_0 = 0u, pa3_0 = 0u;
            uint32_t pa0_1 = 0u, pa1_1 = 0u, pa2_1 = 0u, pa3_1 = 0u;
            if (warp_need) {
                float al0 = smAlpha[r0];
                float al1 = smAlpha[r1];
                if (al0 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
                }
                if (al1 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
                }
                pa0_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][tid4 * 2]);
                pa1_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][tid4 * 2]);
                pa2_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][8 + tid4 * 2]);
                pa3_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][8 + tid4 * 2]);
                pa0_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][16 + tid4 * 2]);
                pa1_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][16 + tid4 * 2]);
                pa2_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][24 + tid4 * 2]);
                pa3_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][24 + tid4 * 2]);
            }
            __syncthreads();
#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                int d_off = hd * 128;
                __half (*sm_v)[128] = sm_u.v + hd * 32;
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c8 = li & 15, ks_v = (j < n_kv && ((vneed >> j) & 1u)) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[j][(c8 ^ (j & 7)) * 8]));
                    if (ks_v >= 0) {
                        const void* sp = V_cache + (size_t)ks_v * stride_kv + (size_t)kh * 256u + d_off + c8 * 8;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_v[j][(c8 ^ (j & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                asm volatile("cp.async.commit_group;\n");
            }
#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                __half (*sm_v)[128] = sm_u.v + hd * 32;
                if (hd == 0) asm volatile("cp.async.wait_group 1;\n"); else asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                if (warp_need) {
                    int vr0 = lane & 15;
                    int vr1 = 16 + (lane & 15);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int vc8 = wd * 8 + j;
                        uint32_t sm_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr0][(vc8 ^ (vr0 & 7)) * 8])), vb0, vb1;
                        asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(sm_a0));
                        int oi = hd * 8 + j;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(o[oi][0]), "=f"(o[oi][1]), "=f"(o[oi][2]), "=f"(o[oi][3])
                            : "r"(pa0_0), "r"(pa1_0), "r"(pa2_0), "r"(pa3_0), "r"(vb0), "r"(vb1), "f"(o[oi][0]), "f"(o[oi][1]), "f"(o[oi][2]), "f"(o[oi][3]));
                        uint32_t sm_a1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr1][(vc8 ^ (vr1 & 7)) * 8])), vb2, vb3;
                        asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb2), "=r"(vb3) : "r"(sm_a1));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(o[oi][0]), "=f"(o[oi][1]), "=f"(o[oi][2]), "=f"(o[oi][3])
                            : "r"(pa0_1), "r"(pa1_1), "r"(pa2_1), "r"(pa3_1), "r"(vb2), "r"(vb3), "f"(o[oi][0]), "f"(o[oi][1]), "f"(o[oi][2]), "f"(o[oi][3]));
                    }
                }
            }
            __syncthreads();
        }
    }

    int m0 = r0 >> 3, hl0 = r0 & 7;
    if (m0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)(t_blk + m0) * stride_q + (size_t)(kh * 8 + hl0) * 256u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d0 = wd * 64 + j * 8 + tid4 * 2;
            dst0[d0] = o[j][0] * inv0;
            dst0[d0 + 1] = o[j][1] * inv0;
            dst0[128 + d0] = o[8 + j][0] * inv0;
            dst0[128 + d0 + 1] = o[8 + j][1] * inv0;
        }
    }
    int m1 = r1 >> 3, hl1 = r1 & 7;
    if (m1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + m1) * stride_q + (size_t)(kh * 8 + hl1) * 256u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d0 = wd * 64 + j * 8 + tid4 * 2;
            dst1[d0] = o[j][2] * inv1;
            dst1[d0 + 1] = o[j][3] * inv1;
            dst1[128 + d0] = o[8 + j][2] * inv1;
            dst1[128 + d0 + 1] = o[8 + j][3] * inv1;
        }
    }
#endif
}

__global__ void cu_qsa_gqa8_fp8_qg4_dh256_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const uint8_t* __restrict__ K_mxfp8,
    const uint8_t* __restrict__ K_sf,
    const __half* __restrict__ V_cache,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    constexpr int QG = 4;
    constexpr int QR = 32;
    constexpr int NTH = 256;
    int kh = blockIdx.x;
    int grp = (!is_tree && grp_union == nullptr) ? ((gridDim.y - 1) - blockIdx.y) : blockIdx.y;
    int t_blk = grp * QG;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 1;
    int wd = wid >> 1;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(QG, b_cnt - t_blk);
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;
    size_t stride_kv = (size_t)n_head_kv * 256u;

    __shared__ __align__(16) uint8_t smQ[QR][256];
    __shared__ uint8_t smQ_sf[QR][8];
    __shared__ __align__(16) union {
        struct {
            uint8_t k[32][256];
            uint8_t k_sf[32][8];
        } kf;
        __half v[64][128];
        float s0[QR][32];
    } sm_u;
    __shared__ __align__(16) __half smP[QR][32];
    __shared__ float smM[QR];
    __shared__ float smL[QR];
    __shared__ float smAlpha[QR];
    __shared__ int sm_tpos[32];
    __shared__ uint16_t sm_tmask[32];
    __shared__ uint32_t sm_vneed;
    __shared__ uint32_t sm_tile_mask;

    int bk = lane >> 2;
    int ch_l = lane >> 1;
    int sub8 = lane & 1;
    for (int r = wid; r < QR; r += 8) {
        int m = r >> 3;
        int hl = r & 7;
        uint2* dq = reinterpret_cast<uint2*>(&smQ[r][((ch_l ^ (r & 7)) << 4) + (sub8 << 3)]);
        if (m < ng) {
            const float4* qp = reinterpret_cast<const float4*>(
                Q + (size_t)(t_blk + m) * stride_q + (size_t)(kh * 8 + hl) * 256u + lane * 8);
            float4 q0 = qp[0], q1 = qp[1];
            float am = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                             fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t sf;
            float inv_sf;
            qfp8_ue8m0_from_amax(am, sf, inv_sf);
            uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(q0.x * inv_sf, q0.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q0.z * inv_sf, q0.w * inv_sf) << 16);
            uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(q1.x * inv_sf, q1.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q1.z * inv_sf, q1.w * inv_sf) << 16);
            *dq = make_uint2(p0, p1);
            if ((lane & 3) == 0) smQ_sf[r][bk] = sf;
        } else {
            *dq = make_uint2(0u, 0u);
            if ((lane & 3) == 0) smQ_sf[r][bk] = 127u;
        }
    }
    if (tid < QR) {
        smM[tid] = -1e30f;
        smL[tid] = 0.0f;
        smAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const uint32_t* usrc = (grp_union != nullptr) ? (grp_union + (size_t)grp * 2048u) : nullptr;
    int r0 = wm * 16 + gid;
    int r1 = r0 + 8;
    uint32_t warp_q_mask = 0x3u << (wm * 2);

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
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
                    uint16_t tm = 0u;
                    if (bl < nb) {
                        uint32_t e = usrc[idx + bl];
                        sm_tpos[tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sb);
                        tm = (uint16_t)(e & 0xFu);
                    } else {
                        sm_tpos[tid] = -1;
                    }
                    sm_tmask[tid] = tm;
                    uint32_t or_m = tm;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
                    if (tid == 0) sm_tile_mask = or_m;
                }
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    int ks = (tid < n_kv) ? (idx + tid) : -1;
                    sm_tpos[tid] = ks;
                    uint16_t m = 0u;
                    if (is_tree) m = 0xFu;
                    else if (ks >= 0) {
                        for (int g = 0; g < ng; ++g) {
                            int nv_g = (pos0 + t_blk + g + 1) / kpool;
                            if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) m |= (uint16_t)(1u << g);
                        }
                    }
                    sm_tmask[tid] = m;
                    uint32_t or_m = m;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
                    if (tid == 0) sm_tile_mask = or_m;
                }
            } else {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    sm_tpos[tid] = (tid < n_kv) ? (idx + tid) : -1;
                    if (tid == 0) sm_tile_mask = 0xFu;
                }
            }
            if (tid == 0) sm_vneed = 0u;
            __syncthreads();

            uint32_t tile_mask = sm_tile_mask;
            if (check_mask && tile_mask == 0u) continue;
            bool warp_need = (!check_mask) || ((tile_mask & warp_q_mask) != 0u);

            if (K_mxfp8 != nullptr) {
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c16 = li & 15;
                    int ks = (j < n_kv) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.kf.k[j][(c16 ^ (j & 7)) << 4]));
                    if (ks >= 0) {
                        const void* sp = K_mxfp8 + ((size_t)ks * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_u.kf.k[j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (tid < 32) {
                    int ks_s = (tid < n_kv) ? sm_tpos[tid] : -1;
                    uint2 sf2 = (ks_s >= 0) ? *reinterpret_cast<const uint2*>(K_sf + ((size_t)ks_s * (size_t)n_head_kv + (size_t)kh) * 8u) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
                    *reinterpret_cast<uint2*>(sm_u.kf.k_sf[tid]) = sf2;
                }
                asm volatile("cp.async.commit_group;\n");
                asm volatile("cp.async.wait_group 0;\n");
            } else {
#pragma unroll
                for (int j = wid; j < 32; j += 8) {
                    int ks = (j < n_kv) ? sm_tpos[j] : -1;
                    uint2* dk = reinterpret_cast<uint2*>(&sm_u.kf.k[j][((ch_l ^ (j & 7)) << 4) + (sub8 << 3)]);
                    if (ks >= 0) {
                        uint4 kv = *reinterpret_cast<const uint4*>(K_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + lane * 8);
                        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
                        float2 f0 = __half22float2(kh2[0]);
                        float2 f1 = __half22float2(kh2[1]);
                        float2 f2 = __half22float2(kh2[2]);
                        float2 f3 = __half22float2(kh2[3]);
                        float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                         fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                        uint8_t sf;
                        float inv_sf;
                        qfp8_ue8m0_from_amax(am, sf, inv_sf);
                        uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(f0.x * inv_sf, f0.y * inv_sf)
                                    | ((uint32_t)qfp8_cvt_e4m3x2(f1.x * inv_sf, f1.y * inv_sf) << 16);
                        uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(f2.x * inv_sf, f2.y * inv_sf)
                                    | ((uint32_t)qfp8_cvt_e4m3x2(f3.x * inv_sf, f3.y * inv_sf) << 16);
                        *dk = make_uint2(p0, p1);
                        if ((lane & 3) == 0) sm_u.kf.k_sf[j][bk] = sf;
                    } else {
                        *dk = make_uint2(0u, 0u);
                        if ((lane & 3) == 0) sm_u.kf.k_sf[j][bk] = 127u;
                    }
                }
            }
            __syncthreads();

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (warp_need) {
                int qr = wm * 16 + (lane & 15);
                int kr = wd * 8 + (lane & 7);
                int k_sf_idx = wd * 8 + gid;
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    int qch = kk * 2 + (lane >> 4);
                    uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qch ^ (qr & 7)) << 4]));
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                    int kch = kk * 2 + ((lane >> 3) & 1);
                    uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.kf.k[kr][(kch ^ (kr & 7)) << 4]));
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(kb_addr));
                    uint32_t sfa = (tid4 == 0) ? (uint32_t)smQ_sf[r0][kk] : ((tid4 == 1) ? (uint32_t)smQ_sf[r1][kk] : 0u);
                    uint32_t sfb = (tid4 == 0) ? (uint32_t)sm_u.kf.k_sf[k_sf_idx][kk] : 0u;
                    qfp8_mma_m16n8k32(s0, a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
            __syncthreads();

            if (warp_need) {
                sm_u.s0[r0][wd * 8 + tid4 * 2] = s0[0];
                sm_u.s0[r0][wd * 8 + tid4 * 2 + 1] = s0[1];
                sm_u.s0[r1][wd * 8 + tid4 * 2] = s0[2];
                sm_u.s0[r1][wd * 8 + tid4 * 2 + 1] = s0[3];
            }
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[lane] : -1;
            uint16_t tmsk = (lane < n_kv) ? sm_tmask[lane] : 0u;
            int m_soft = wid >> 1;
            int hl_base = (wid & 1) * 4;
            bool m_active = (m_soft < ng) && (!check_mask || ((tile_mask & (1u << m_soft)) != 0u));
            int r_base = m_soft * 8 + hl_base;
            if (m_active) {
                int q_idx = t_blk + m_soft;
                int q_pos = pos0 + q_idx;
                bool ok = (ks >= 0);
                if (ok && check_mask && ((tmsk & (uint16_t)(1u << m_soft)) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) {
                        uint64_t anc = (d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;
                        if (ks >= pos0 && (((anc >> (ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                    } else {
                        if (ks > q_pos) ok = false;
                    }
                }
#pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    int r = r_base + hi;
                    float sc = ok ? (sm_u.s0[r][lane] * scale) : -1e30f;
                    if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                    float sc_l2 = ok ? (sc * log2e) : -1e30f;
                    float row_m = qfp8_warp_max(sc_l2);
                    float old_m = smM[r];
                    float new_m = fmaxf(old_m, row_m);
                    bool need = (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                    if (need) {
                        float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                        bool keep_k = (ok && sc_l2 >= new_m - 24.0f);
                        uint32_t kmask = __ballot_sync(0xffffffffu, keep_k);
                        if (lane == 0 && kmask) atomicOr(&sm_vneed, kmask);
                        float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                        float row_l = qfp8_warp_sum(pv);
                        smP[r][lane] = __float2half(pv);
                        if (lane == 0) {
                            smM[r] = new_m;
                            smL[r] = smL[r] * alpha + row_l;
                            smAlpha[r] = alpha;
                        }
                    } else {
                        smP[r][lane] = __float2half(0.0f);
                        if (lane == 0) smAlpha[r] = 1.0f;
                    }
                }
            } else {
#pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    int r = r_base + hi;
                    smP[r][lane] = __float2half(0.0f);
                    if (lane == 0) smAlpha[r] = 1.0f;
                }
            }
            __syncthreads();

            uint32_t vneed = sm_vneed;
            if (vneed == 0u) continue;

            uint32_t pa0_0 = 0u, pa1_0 = 0u, pa2_0 = 0u, pa3_0 = 0u;
            uint32_t pa0_1 = 0u, pa1_1 = 0u, pa2_1 = 0u, pa3_1 = 0u;
            if (warp_need) {
                float al0 = smAlpha[r0];
                float al1 = smAlpha[r1];
                if (al0 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
                }
                if (al1 != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
                }
                pa0_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][tid4 * 2]);
                pa1_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][tid4 * 2]);
                pa2_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][8 + tid4 * 2]);
                pa3_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][8 + tid4 * 2]);
                pa0_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][16 + tid4 * 2]);
                pa1_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][16 + tid4 * 2]);
                pa2_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][24 + tid4 * 2]);
                pa3_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][24 + tid4 * 2]);
            }
            __syncthreads();

#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                int d_off = hd * 128;
                __half (*sm_v)[128] = sm_u.v + hd * 32;
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c8 = li & 15, ks_v = (j < n_kv && ((vneed >> j) & 1u)) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[j][(c8 ^ (j & 7)) * 8]));
                    if (ks_v >= 0) {
                        const void* sp = V_cache + (size_t)ks_v * stride_kv + (size_t)kh * 256u + d_off + c8 * 8;
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_v[j][(c8 ^ (j & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            if (warp_need) {
                __half (*sm_v)[128] = sm_u.v + (wd >> 1) * 32;
                int vr0 = lane & 15;
                int vr1 = 16 + (lane & 15);
                int wd_sub = wd & 1;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int vc8 = wd_sub * 8 + j;
                    uint32_t sm_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr0][(vc8 ^ (vr0 & 7)) * 8])), vb0, vb1;
                    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(sm_a0));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(o[j][0]), "=f"(o[j][1]), "=f"(o[j][2]), "=f"(o[j][3])
                        : "r"(pa0_0), "r"(pa1_0), "r"(pa2_0), "r"(pa3_0), "r"(vb0), "r"(vb1), "f"(o[j][0]), "f"(o[j][1]), "f"(o[j][2]), "f"(o[j][3]));
                    uint32_t sm_a1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr1][(vc8 ^ (vr1 & 7)) * 8])), vb2, vb3;
                    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb2), "=r"(vb3) : "r"(sm_a1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(o[j][0]), "=f"(o[j][1]), "=f"(o[j][2]), "=f"(o[j][3])
                        : "r"(pa0_1), "r"(pa1_1), "r"(pa2_1), "r"(pa3_1), "r"(vb2), "r"(vb3), "f"(o[j][0]), "f"(o[j][1]), "f"(o[j][2]), "f"(o[j][3]));
                }
            }
            __syncthreads();
        }
    }

    int d_base = wd * 64;
    int m0 = r0 >> 3, hl0 = r0 & 7;
    if (m0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)(t_blk + m0) * stride_q + (size_t)(kh * 8 + hl0) * 256u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d0 = d_base + j * 8 + tid4 * 2;
            dst0[d0] = o[j][0] * inv0;
            dst0[d0 + 1] = o[j][1] * inv0;
        }
    }
    int m1 = r1 >> 3, hl1 = r1 & 7;
    if (m1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + m1) * stride_q + (size_t)(kh * 8 + hl1) * 256u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d0 = d_base + j * 8 + tid4 * 2;
            dst1[d0] = o[j][2] * inv1;
            dst1[d0 + 1] = o[j][3] * inv1;
        }
    }
#endif
}

template <bool USE_VFP8>
__global__ void cu_qsa_gqa8_fp8_qg2_dh256_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const uint8_t* __restrict__ K_mxfp8,
    const uint8_t* __restrict__ K_sf,
    const __half* __restrict__ V_cache,
    const uint8_t* __restrict__ V_fp8,
    const float* __restrict__ V_sc,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    constexpr int QG = 2;
    constexpr int QR = 16;
    constexpr int NTH = 128;
    int kh = blockIdx.x;
    int grp = (!is_tree && grp_union == nullptr) ? ((gridDim.y - 1) - blockIdx.y) : blockIdx.y;
    int t_blk = grp * QG;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(QG, b_cnt - t_blk);
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;
    size_t stride_kv = (size_t)n_head_kv * 256u;

    __shared__ __align__(16) uint8_t smQ[QR][256];
    __shared__ uint8_t smQ_sf[QR][8];
    __shared__ __align__(16) union {
        struct {
            uint8_t k[32][256];
            uint8_t k_sf[32][8];
        } kf;
        uint8_t v8[USE_VFP8 ? 32 : 1][USE_VFP8 ? 256 : 1];
        __half v[USE_VFP8 ? 1 : 64][USE_VFP8 ? 1 : 128];
        float s0[QR][32];
    } sm_u;
    __shared__ __align__(16) __half smP[USE_VFP8 ? 1 : QR][USE_VFP8 ? 1 : 32];
    __shared__ __align__(16) uint8_t smP8[USE_VFP8 ? QR : 1][USE_VFP8 ? 32 : 1];
    __shared__ uint8_t smP_sf[USE_VFP8 ? QR : 1];
    __shared__ float sm_vsc[USE_VFP8 ? 32 : 1];
    __shared__ float smM[QR];
    __shared__ float smL[QR];
    __shared__ float smAlpha[QR];
    __shared__ int sm_tpos[32];
    __shared__ uint16_t sm_tmask[32];
    __shared__ uint32_t sm_vneed;
    __shared__ uint32_t sm_tile_mask;

    int bk = lane >> 2;
    int ch_l = lane >> 1;
    int sub8 = lane & 1;
    for (int r = wid; r < QR; r += 4) {
        int m = r >> 3;
        int hl = r & 7;
        uint2* dq = reinterpret_cast<uint2*>(&smQ[r][((ch_l ^ (r & 7)) << 4) + (sub8 << 3)]);
        if (m < ng) {
            const float4* qp = reinterpret_cast<const float4*>(
                Q + (size_t)(t_blk + m) * stride_q + (size_t)(kh * 8 + hl) * 256u + lane * 8);
            float4 q0 = qp[0], q1 = qp[1];
            float am = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                             fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t sf;
            float inv_sf;
            qfp8_ue8m0_from_amax(am, sf, inv_sf);
            uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(q0.x * inv_sf, q0.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q0.z * inv_sf, q0.w * inv_sf) << 16);
            uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(q1.x * inv_sf, q1.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q1.z * inv_sf, q1.w * inv_sf) << 16);
            *dq = make_uint2(p0, p1);
            if ((lane & 3) == 0) smQ_sf[r][bk] = sf;
        } else {
            *dq = make_uint2(0u, 0u);
            if ((lane & 3) == 0) smQ_sf[r][bk] = 127u;
        }
    }
    if (tid < QR) {
        smM[tid] = -1e30f;
        smL[tid] = 0.0f;
        smAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const uint32_t* usrc = (grp_union != nullptr) ? (grp_union + (size_t)grp * 1024u) : nullptr;
    int r0 = gid;
    int r1 = gid + 8;

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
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
                    uint16_t tm = 0u;
                    if (bl < nb) {
                        uint32_t e = usrc[idx + bl];
                        sm_tpos[tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sb);
                        tm = (uint16_t)(e & 0x3u);
                    } else {
                        sm_tpos[tid] = -1;
                    }
                    sm_tmask[tid] = tm;
                    uint32_t or_m = tm;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
                    if (tid == 0) sm_tile_mask = or_m;
                }
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    int ks = (tid < n_kv) ? (idx + tid) : -1;
                    sm_tpos[tid] = ks;
                    uint16_t m = 0u;
                    if (is_tree) m = 0x3u;
                    else if (ks >= 0) {
                        for (int g = 0; g < ng; ++g) {
                            int nv_g = (pos0 + t_blk + g + 1) / kpool;
                            if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) m |= (uint16_t)(1u << g);
                        }
                    }
                    sm_tmask[tid] = m;
                    uint32_t or_m = m;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
                    if (tid == 0) sm_tile_mask = or_m;
                }
            } else {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    sm_tpos[tid] = (tid < n_kv) ? (idx + tid) : -1;
                    if (tid == 0) sm_tile_mask = 0x3u;
                }
            }
            if constexpr (USE_VFP8) {
                if (tid < 32) {
                    int ks_vs = sm_tpos[tid];
                    sm_vsc[tid] = (ks_vs >= 0) ? V_sc[(size_t)ks_vs * (size_t)n_head_kv + (size_t)kh] : 0.0f;
                }
            }
            if (tid == 0) sm_vneed = 0u;
            __syncthreads();

            uint32_t tile_mask = sm_tile_mask;
            if (check_mask && tile_mask == 0u) continue;

            if (K_mxfp8 != nullptr) {
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c16 = li & 15;
                    int ks = (j < n_kv) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.kf.k[j][(c16 ^ (j & 7)) << 4]));
                    if (ks >= 0) {
                        const void* sp = K_mxfp8 + ((size_t)ks * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_u.kf.k[j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (tid < 32) {
                    int ks_s = (tid < n_kv) ? sm_tpos[tid] : -1;
                    uint2 sf2 = (ks_s >= 0) ? *reinterpret_cast<const uint2*>(K_sf + ((size_t)ks_s * (size_t)n_head_kv + (size_t)kh) * 8u) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
                    *reinterpret_cast<uint2*>(sm_u.kf.k_sf[tid]) = sf2;
                }
                asm volatile("cp.async.commit_group;\n");
                asm volatile("cp.async.wait_group 0;\n");
            } else {
#pragma unroll
                for (int j = wid; j < 32; j += 4) {
                    int ks = (j < n_kv) ? sm_tpos[j] : -1;
                    uint2* dk = reinterpret_cast<uint2*>(&sm_u.kf.k[j][((ch_l ^ (j & 7)) << 4) + (sub8 << 3)]);
                    if (ks >= 0) {
                        uint4 kv = *reinterpret_cast<const uint4*>(K_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + lane * 8);
                        const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
                        float2 f0 = __half22float2(kh2[0]);
                        float2 f1 = __half22float2(kh2[1]);
                        float2 f2 = __half22float2(kh2[2]);
                        float2 f3 = __half22float2(kh2[3]);
                        float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                                         fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                        uint8_t sf;
                        float inv_sf;
                        qfp8_ue8m0_from_amax(am, sf, inv_sf);
                        uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(f0.x * inv_sf, f0.y * inv_sf)
                                    | ((uint32_t)qfp8_cvt_e4m3x2(f1.x * inv_sf, f1.y * inv_sf) << 16);
                        uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(f2.x * inv_sf, f2.y * inv_sf)
                                    | ((uint32_t)qfp8_cvt_e4m3x2(f3.x * inv_sf, f3.y * inv_sf) << 16);
                        *dk = make_uint2(p0, p1);
                        if ((lane & 3) == 0) sm_u.kf.k_sf[j][bk] = sf;
                    } else {
                        *dk = make_uint2(0u, 0u);
                        if ((lane & 3) == 0) sm_u.kf.k_sf[j][bk] = 127u;
                    }
                }
            }
            __syncthreads();

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int qr = lane & 15;
            int kr = wid * 8 + (lane & 7);
            int k_sf_idx = wid * 8 + gid;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int qch = kk * 2 + (lane >> 4);
                uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qch ^ (qr & 7)) << 4]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                int kch = kk * 2 + ((lane >> 3) & 1);
                uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.kf.k[kr][(kch ^ (kr & 7)) << 4]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(kb_addr));
                uint32_t sfa = (tid4 == 0) ? (uint32_t)smQ_sf[r0][kk] : ((tid4 == 1) ? (uint32_t)smQ_sf[r1][kk] : 0u);
                uint32_t sfb = (tid4 == 0) ? (uint32_t)sm_u.kf.k_sf[k_sf_idx][kk] : 0u;
                qfp8_mma_m16n8k32(s0, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
            __syncthreads();

            sm_u.s0[r0][wid * 8 + tid4 * 2] = s0[0];
            sm_u.s0[r0][wid * 8 + tid4 * 2 + 1] = s0[1];
            sm_u.s0[r1][wid * 8 + tid4 * 2] = s0[2];
            sm_u.s0[r1][wid * 8 + tid4 * 2 + 1] = s0[3];
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[lane] : -1;
            uint16_t tmsk = (lane < n_kv) ? sm_tmask[lane] : 0u;
            int m_soft = wid >> 1;
            int hl_base = (wid & 1) * 4;
            bool m_active = (m_soft < ng) && (!check_mask || ((tile_mask & (1u << m_soft)) != 0u));
            int r_base = m_soft * 8 + hl_base;
            if (m_active) {
                int q_idx = t_blk + m_soft;
                int q_pos = pos0 + q_idx;
                bool ok = (ks >= 0);
                if (ok && check_mask && ((tmsk & (uint16_t)(1u << m_soft)) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) {
                        uint64_t anc = (d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;
                        if (ks >= pos0 && (((anc >> (ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                    } else {
                        if (ks > q_pos) ok = false;
                    }
                }
#pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    int r = r_base + hi;
                    float sc = ok ? (sm_u.s0[r][lane] * scale) : -1e30f;
                    if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                    float sc_l2 = ok ? (sc * log2e) : -1e30f;
                    float row_m = qfp8_warp_max(sc_l2);
                    float old_m = smM[r];
                    float new_m = fmaxf(old_m, row_m);
                    bool need = (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                    if (need) {
                        float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                        bool keep_k = (ok && sc_l2 >= new_m - 24.0f);
                        uint32_t kmask = __ballot_sync(0xffffffffu, keep_k);
                        if (lane == 0 && kmask) atomicOr(&sm_vneed, kmask);
                        float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                        float row_l = qfp8_warp_sum(pv);
                        if constexpr (USE_VFP8) {
                            float pv_s = pv * sm_vsc[lane];
                            float row_pm = qfp8_warp_max(pv_s);
                            uint8_t psf;
                            float inv_psf;
                            qfp8_ue8m0_from_amax(row_pm, psf, inv_psf);
                            int k_slot = (lane & 17) | ((lane & 6) << 1) | ((lane & 8) >> 2);
                            smP8[r][k_slot] = (uint8_t)(qfp8_cvt_e4m3x2(pv_s * inv_psf, 0.0f) & 0xffu);
                            if (lane == 0) smP_sf[r] = psf;
                        } else {
                            smP[r][lane] = __float2half(pv);
                        }
                        if (lane == 0) {
                            smM[r] = new_m;
                            smL[r] = smL[r] * alpha + row_l;
                            smAlpha[r] = alpha;
                        }
                    } else {
                        if constexpr (USE_VFP8) {
                            smP8[r][lane] = 0u;
                            if (lane == 0) smP_sf[r] = 127u;
                        } else {
                            smP[r][lane] = __float2half(0.0f);
                        }
                        if (lane == 0) smAlpha[r] = 1.0f;
                    }
                }
            } else {
#pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    int r = r_base + hi;
                    if constexpr (USE_VFP8) {
                        smP8[r][lane] = 0u;
                        if (lane == 0) smP_sf[r] = 127u;
                    } else {
                        smP[r][lane] = __float2half(0.0f);
                    }
                    if (lane == 0) smAlpha[r] = 1.0f;
                }
            }
            __syncthreads();

            uint32_t vneed = sm_vneed;
            if (vneed == 0u) continue;

            float al0 = smAlpha[r0];
            float al1 = smAlpha[r1];
            if (al0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
            }
            if (al1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
            }
            if constexpr (USE_VFP8) {
                uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP8[r0][tid4 * 4]);
                uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP8[r1][tid4 * 4]);
                uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP8[r0][16 + tid4 * 4]);
                uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP8[r1][16 + tid4 * 4]);
                uint32_t sfa = (tid4 == 0) ? (uint32_t)smP_sf[r0] : ((tid4 == 1) ? (uint32_t)smP_sf[r1] : 0u);
                uint32_t sfb = (tid4 == 0) ? 127u : 0u;
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c16 = li & 15;
                    int ks_v = (j < n_kv && ((vneed >> j) & 1u)) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[j][(c16 ^ (j & 7)) << 4]));
                    if (ks_v >= 0) {
                        const void* sp = V_fp8 + ((size_t)ks_v * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_u.v8[j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                asm volatile("cp.async.commit_group;\n");
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
#pragma unroll
                for (int jp = 0; jp < 4; ++jp) {
                    int vc16 = wid * 4 + jp;
                    uint32_t va = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[lane][(vc16 ^ (lane & 7)) << 4]));
                    uint32_t u0, u1, u2, u3;
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3) : "r"(va));
                    uint32_t b0_e = __byte_perm(u0, u1, 0x6420u);
                    uint32_t b1_e = __byte_perm(u2, u3, 0x6420u);
                    uint32_t b0_o = __byte_perm(u0, u1, 0x7531u);
                    uint32_t b1_o = __byte_perm(u2, u3, 0x7531u);
                    qfp8_mma_m16n8k32(o[jp * 2], pa0, pa1, pa2, pa3, b0_e, b1_e, sfa, sfb);
                    qfp8_mma_m16n8k32(o[jp * 2 + 1], pa0, pa1, pa2, pa3, b0_o, b1_o, sfa, sfb);
                }
                __syncthreads();
            } else {
                uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][tid4 * 2]);
                uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][tid4 * 2]);
                uint32_t pa2_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][8 + tid4 * 2]);
                uint32_t pa3_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][8 + tid4 * 2]);
                uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][16 + tid4 * 2]);
                uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][16 + tid4 * 2]);
                uint32_t pa2_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][24 + tid4 * 2]);
                uint32_t pa3_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][24 + tid4 * 2]);
                __syncthreads();

#pragma unroll
                for (int hd = 0; hd < 2; ++hd) {
                    int d_off = hd * 128;
                    __half (*sm_v)[128] = sm_u.v + hd * 32;
#pragma unroll
                    for (int li = tid; li < 32 * 16; li += NTH) {
                        int j = li >> 4, c8 = li & 15, ks_v = (j < n_kv && ((vneed >> j) & 1u)) ? sm_tpos[j] : -1;
                        uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[j][(c8 ^ (j & 7)) * 8]));
                        if (ks_v >= 0) {
                            const void* sp = V_cache + (size_t)ks_v * stride_kv + (size_t)kh * 256u + d_off + c8 * 8;
                            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                        } else {
                            *reinterpret_cast<uint4*>(&sm_v[j][(c8 ^ (j & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                asm volatile("cp.async.commit_group;\n");
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();

                __half (*sm_v)[128] = sm_u.v + (wid >> 1) * 32;
                int vr0 = lane & 15;
                int vr1 = 16 + (lane & 15);
                int wd_sub = wid & 1;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int vc8 = wd_sub * 8 + j;
                    uint32_t sm_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr0][(vc8 ^ (vr0 & 7)) * 8])), vb0, vb1;
                    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(sm_a0));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(o[j][0]), "=f"(o[j][1]), "=f"(o[j][2]), "=f"(o[j][3])
                        : "r"(pa0_0), "r"(pa1_0), "r"(pa2_0), "r"(pa3_0), "r"(vb0), "r"(vb1), "f"(o[j][0]), "f"(o[j][1]), "f"(o[j][2]), "f"(o[j][3]));
                    uint32_t sm_a1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr1][(vc8 ^ (vr1 & 7)) * 8])), vb2, vb3;
                    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb2), "=r"(vb3) : "r"(sm_a1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(o[j][0]), "=f"(o[j][1]), "=f"(o[j][2]), "=f"(o[j][3])
                        : "r"(pa0_1), "r"(pa1_1), "r"(pa2_1), "r"(pa3_1), "r"(vb2), "r"(vb3), "f"(o[j][0]), "f"(o[j][1]), "f"(o[j][2]), "f"(o[j][3]));
                }
                __syncthreads();
            }
        }
    }

    int d_base = wid * 64;
    if (0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)t_blk * stride_q + (size_t)(kh * 8 + gid) * 256u;
        if constexpr (USE_VFP8) {
#pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                int d0 = d_base + jp * 16 + tid4 * 4;
                *reinterpret_cast<float4*>(dst0 + d0) = make_float4(
                    o[jp * 2][0] * inv0, o[jp * 2 + 1][0] * inv0,
                    o[jp * 2][1] * inv0, o[jp * 2 + 1][1] * inv0);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int d0 = d_base + j * 8 + tid4 * 2;
                dst0[d0] = o[j][0] * inv0;
                dst0[d0 + 1] = o[j][1] * inv0;
            }
        }
    }
    if (1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + 1) * stride_q + (size_t)(kh * 8 + gid) * 256u;
        if constexpr (USE_VFP8) {
#pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                int d0 = d_base + jp * 16 + tid4 * 4;
                *reinterpret_cast<float4*>(dst1 + d0) = make_float4(
                    o[jp * 2][2] * inv1, o[jp * 2 + 1][2] * inv1,
                    o[jp * 2][3] * inv1, o[jp * 2 + 1][3] * inv1);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int d0 = d_base + j * 8 + tid4 * 2;
                dst1[d0] = o[j][2] * inv1;
                dst1[d0 + 1] = o[j][3] * inv1;
            }
        }
    }
#endif
}

__global__ void cu_qsa_gqa8_fp8_qg4_vfp8_pipe_dh256_k(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K_mxfp8,
    const uint8_t* __restrict__ K_sf,
    const uint8_t* __restrict__ V_fp8,
    const float* __restrict__ V_sc,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    constexpr int QG = 4;
    constexpr int QR = 32;
    constexpr int NTH = 256;
    int kh = blockIdx.x;
    int grp = (!is_tree && grp_union == nullptr) ? ((gridDim.y - 1) - blockIdx.y) : blockIdx.y;
    int t_blk = grp * QG;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid >> 2;
    int wd = wid & 3;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(QG, b_cnt - t_blk);
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;

    __shared__ __align__(16) uint8_t smQ[QR][256];
    __shared__ uint8_t smQ_sf[QR][8];
    __shared__ __align__(16) uint8_t smK[32][256];
    __shared__ uint8_t smK_sf[32][8];
    __shared__ __align__(16) union {
        uint8_t v8[32][256];
        float s0[QR][33];
    } sm_u;
    __shared__ __align__(16) uint8_t smP8[QR][32];
    __shared__ uint8_t smP_sf[QR];
    __shared__ float smM[QR];
    __shared__ float smL[QR];
    __shared__ float smAlpha[QR];
    __shared__ int sm_tpos[2][32];
    __shared__ uint16_t sm_tmask[2][32];
    __shared__ float sm_vsc[2][32];
    __shared__ uint32_t sm_tile_mask[2];
    __shared__ int sm_nkv[2];
    __shared__ uint32_t sm_vneed;

    int bk = lane >> 2;
    int ch_l = lane >> 1;
    int sub8 = lane & 1;
    for (int r = wid; r < QR; r += 8) {
        int m = r >> 3;
        int hl = r & 7;
        uint2* dq = reinterpret_cast<uint2*>(&smQ[r][((ch_l ^ (r & 7)) << 4) + (sub8 << 3)]);
        if (m < ng) {
            const float4* qp = reinterpret_cast<const float4*>(
                Q + (size_t)(t_blk + m) * stride_q + (size_t)(kh * 8 + hl) * 256u + lane * 8);
            float4 q0 = qp[0], q1 = qp[1];
            float am = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                             fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t sf;
            float inv_sf;
            qfp8_ue8m0_from_amax(am, sf, inv_sf);
            uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(q0.x * inv_sf, q0.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q0.z * inv_sf, q0.w * inv_sf) << 16);
            uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(q1.x * inv_sf, q1.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q1.z * inv_sf, q1.w * inv_sf) << 16);
            *dq = make_uint2(p0, p1);
            if ((lane & 3) == 0) smQ_sf[r][bk] = sf;
        } else {
            *dq = make_uint2(0u, 0u);
            if ((lane & 3) == 0) smQ_sf[r][bk] = 127u;
        }
    }
    if (tid < QR) {
        smM[tid] = -1e30f;
        smL[tid] = 0.0f;
        smAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const uint32_t* usrc = (grp_union != nullptr) ? (grp_union + (size_t)grp * 2048u) : nullptr;
    int r0 = wm * 16 + gid;
    int r1 = r0 + 8;
    int qr = wm * 16 + (lane & 15);
    int kr = wd * 8 + (lane & 7);
    int k_sf_idx = wd * 8 + gid;
    int k_slot = (lane & 17) | ((lane & 6) << 1) | ((lane & 8) >> 2);
    uint32_t warp_q_mask = 0x3u << (wm * 2);

    auto prep_tile = [&](int slot, int phase, int idx_t, int l_end, int l_step) {
        if (tid < 32) {
            int n_kv;
            int ks = -1;
            uint16_t tm = 0u;
            uint32_t or_m = 0xFu;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx_t);
                n_kv = nb * kpool;
                int bl = tid / kpool, sb = tid % kpool;
                if (bl < nb) {
                    uint32_t e = usrc[idx_t + bl];
                    ks = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sb);
                    tm = (uint16_t)(e & 0xFu);
                }
                or_m = tm;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx_t);
                ks = (tid < n_kv) ? (idx_t + tid) : -1;
                if (is_tree) tm = 0xFu;
                else if (ks >= 0) {
                    for (int g = 0; g < ng; ++g) {
                        int nv_g = (pos0 + t_blk + g + 1) / kpool;
                        if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) tm |= (uint16_t)(1u << g);
                    }
                }
                or_m = tm;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
            } else {
                n_kv = min(32, l_end - idx_t);
                ks = (tid < n_kv) ? (idx_t + tid) : -1;
                tm = 0xFu;
                or_m = 0xFu;
            }
            sm_tpos[slot][tid] = ks;
            sm_tmask[slot][tid] = tm;
            sm_vsc[slot][tid] = (ks >= 0) ? V_sc[(size_t)ks * (size_t)n_head_kv + (size_t)kh] : 0.0f;
            if (tid == 0) {
                sm_tile_mask[slot] = or_m;
                sm_nkv[slot] = n_kv;
            }
        }
    };

    auto issue_k = [&](int slot) {
        int n_kv = sm_nkv[slot];
#pragma unroll
        for (int li = tid; li < 32 * 16; li += NTH) {
            int j = li >> 4, c16 = li & 15;
            int ks = (j < n_kv) ? sm_tpos[slot][j] : -1;
            uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[j][(c16 ^ (j & 7)) << 4]));
            if (ks >= 0) {
                const void* sp = K_mxfp8 + ((size_t)ks * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
            } else {
                *reinterpret_cast<uint4*>(&smK[j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 32) {
            int ks_s = (tid < n_kv) ? sm_tpos[slot][tid] : -1;
            uint2 sf2 = (ks_s >= 0) ? *reinterpret_cast<const uint2*>(K_sf + ((size_t)ks_s * (size_t)n_head_kv + (size_t)kh) * 8u) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
            *reinterpret_cast<uint2*>(smK_sf[tid]) = sf2;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_mask = use_sparse;
        if (l_beg >= l_end) continue;
        prep_tile(0, phase, l_beg, l_end, l_step);
        __syncthreads();
        bool k_loaded = (!check_mask || sm_tile_mask[0] != 0u);
        if (k_loaded) issue_k(0);
        int iter = 0;
        for (int idx = l_beg; idx < l_end; idx += l_step, ++iter) {
            int cur = iter & 1;
            int nxt = cur ^ 1;
            int next_idx = idx + l_step;
            bool has_next = (next_idx < l_end);
            if (k_loaded) {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
            uint32_t tile_mask = sm_tile_mask[cur];
            int n_kv = sm_nkv[cur];
            if (check_mask && tile_mask == 0u) {
                if (has_next) {
                    prep_tile(nxt, phase, next_idx, l_end, l_step);
                    __syncthreads();
                    k_loaded = (sm_tile_mask[nxt] != 0u);
                    if (k_loaded) issue_k(nxt);
                } else {
                    k_loaded = false;
                }
                continue;
            }
            bool warp_need = (!check_mask) || ((tile_mask & warp_q_mask) != 0u);
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (warp_need) {
#pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    int qch = kk * 2 + (lane >> 4);
                    uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qch ^ (qr & 7)) << 4]));
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                    int kch = kk * 2 + ((lane >> 3) & 1);
                    uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[kr][(kch ^ (kr & 7)) << 4]));
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(kb_addr));
                    uint32_t sfa = (tid4 == 0) ? (uint32_t)smQ_sf[r0][kk] : ((tid4 == 1) ? (uint32_t)smQ_sf[r1][kk] : 0u);
                    uint32_t sfb = (tid4 == 0) ? (uint32_t)smK_sf[k_sf_idx][kk] : 0u;
                    qfp8_mma_m16n8k32(s0, a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
                sm_u.s0[r0][wd * 8 + tid4 * 2] = s0[0];
                sm_u.s0[r0][wd * 8 + tid4 * 2 + 1] = s0[1];
                sm_u.s0[r1][wd * 8 + tid4 * 2] = s0[2];
                sm_u.s0[r1][wd * 8 + tid4 * 2 + 1] = s0[3];
            }
            if (tid == 0) sm_vneed = 0u;
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[cur][lane] : -1;
            uint16_t tmsk = (lane < n_kv) ? sm_tmask[cur][lane] : 0u;
            float vsc_l = (lane < n_kv) ? sm_vsc[cur][lane] : 0.0f;
            int m_soft = wid >> 1;
            int hl_base = (wid & 1) * 4;
            bool m_active = (m_soft < ng) && (!check_mask || ((tile_mask & (1u << m_soft)) != 0u));
            int r_base = m_soft * 8 + hl_base;
            if (m_active) {
                int q_idx = t_blk + m_soft;
                int q_pos = pos0 + q_idx;
                bool ok = (ks >= 0);
                if (ok && check_mask && ((tmsk & (uint16_t)(1u << m_soft)) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) {
                        uint64_t anc = (d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;
                        if (ks >= pos0 && (((anc >> (ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                    } else {
                        if (ks > q_pos) ok = false;
                    }
                }
#pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    int r = r_base + hi;
                    float sc = ok ? (sm_u.s0[r][lane] * scale) : -1e30f;
                    if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                    float sc_l2 = ok ? (sc * log2e) : -1e30f;
                    float row_m = qfp8_warp_max(sc_l2);
                    float old_m = smM[r];
                    float new_m = fmaxf(old_m, row_m);
                    bool need = (row_m > -1e29f) && (row_m >= new_m - 18.0f);
                    if (need) {
                        float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                        bool keep_k = (ok && sc_l2 >= new_m - 18.0f);
                        uint32_t kmask = __ballot_sync(0xffffffffu, keep_k);
                        if (lane == 0 && kmask) atomicOr(&sm_vneed, kmask);
                        float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                        float row_l = qfp8_warp_sum(pv);
                        float pv_s = pv * vsc_l;
                        float row_pm = qfp8_warp_max(pv_s);
                        uint8_t psf;
                        float inv_psf;
                        qfp8_ue8m0_from_amax(row_pm, psf, inv_psf);
                        smP8[r][k_slot] = (uint8_t)(qfp8_cvt_e4m3x2(pv_s * inv_psf, 0.0f) & 0xffu);
                        if (lane == 0) {
                            smP_sf[r] = psf;
                            smM[r] = new_m;
                            smL[r] = smL[r] * alpha + row_l;
                            smAlpha[r] = alpha;
                        }
                    } else {
                        smP8[r][lane] = 0u;
                        if (lane == 0) { smP_sf[r] = 127u; smAlpha[r] = 1.0f; }
                    }
                }
            } else {
#pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    int r = r_base + hi;
                    smP8[r][lane] = 0u;
                    if (lane == 0) { smP_sf[r] = 127u; smAlpha[r] = 1.0f; }
                }
            }
            if (has_next) {
                prep_tile(nxt, phase, next_idx, l_end, l_step);
            }
            __syncthreads();

            uint32_t vneed = sm_vneed;
            bool load_next_k = has_next && (!check_mask || sm_tile_mask[nxt] != 0u);
            if (vneed != 0u) {
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c16 = li & 15;
                    int ks_v = (j < n_kv && ((vneed >> j) & 1u)) ? sm_tpos[cur][j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[j][(c16 ^ (j & 7)) << 4]));
                    if (ks_v >= 0) {
                        const void* sp = V_fp8 + ((size_t)ks_v * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_u.v8[j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                asm volatile("cp.async.commit_group;\n");
            }
            if (load_next_k) {
                issue_k(nxt);
                k_loaded = true;
            } else {
                k_loaded = false;
            }
            if (vneed == 0u) continue;

            float al0 = smAlpha[r0];
            float al1 = smAlpha[r1];
            if (al0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
            }
            if (al1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
            }
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP8[r0][tid4 * 4]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP8[r1][tid4 * 4]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP8[r0][16 + tid4 * 4]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP8[r1][16 + tid4 * 4]);
            uint32_t sfa = (tid4 == 0) ? (uint32_t)smP_sf[r0] : ((tid4 == 1) ? (uint32_t)smP_sf[r1] : 0u);
            uint32_t sfb = (tid4 == 0) ? 127u : 0u;
            if (load_next_k) {
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
            if (warp_need) {
#pragma unroll
                for (int jp = 0; jp < 4; ++jp) {
                    int vc16 = wd * 4 + jp;
                    uint32_t va = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[lane][(vc16 ^ (lane & 7)) << 4]));
                    uint32_t u0, u1, u2, u3;
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3) : "r"(va));
                    uint32_t b0_e = __byte_perm(u0, u1, 0x6420u);
                    uint32_t b1_e = __byte_perm(u2, u3, 0x6420u);
                    uint32_t b0_o = __byte_perm(u0, u1, 0x7531u);
                    uint32_t b1_o = __byte_perm(u2, u3, 0x7531u);
                    qfp8_mma_m16n8k32(o[jp * 2], pa0, pa1, pa2, pa3, b0_e, b1_e, sfa, sfb);
                    qfp8_mma_m16n8k32(o[jp * 2 + 1], pa0, pa1, pa2, pa3, b0_o, b1_o, sfa, sfb);
                }
            }
        }
        __syncthreads();
    }

    int d_base = wd * 64;
    int m0 = wm * 2;
    int m1 = m0 + 1;
    if (m0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)(t_blk + m0) * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
            int d0 = d_base + jp * 16 + tid4 * 4;
            *reinterpret_cast<float4*>(dst0 + d0) = make_float4(
                o[jp * 2][0] * inv0, o[jp * 2 + 1][0] * inv0,
                o[jp * 2][1] * inv0, o[jp * 2 + 1][1] * inv0);
        }
    }
    if (m1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + m1) * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
            int d0 = d_base + jp * 16 + tid4 * 4;
            *reinterpret_cast<float4*>(dst1 + d0) = make_float4(
                o[jp * 2][2] * inv1, o[jp * 2 + 1][2] * inv1,
                o[jp * 2][3] * inv1, o[jp * 2 + 1][3] * inv1);
        }
    }
#endif
}

__global__ void cu_qsa_gqa8_fp8_qg2_vfp8_pipe_dh256_k(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K_mxfp8,
    const uint8_t* __restrict__ K_sf,
    const uint8_t* __restrict__ V_fp8,
    const float* __restrict__ V_sc,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    constexpr int QG = 2;
    constexpr int QR = 16;
    constexpr int NTH = 128;
    int kh = blockIdx.x;
    int grp = (!is_tree && grp_union == nullptr) ? ((gridDim.y - 1) - blockIdx.y) : blockIdx.y;
    int t_blk = grp * QG;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(QG, b_cnt - t_blk);
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;

    __shared__ __align__(16) uint8_t smQ[QR][256];
    __shared__ uint8_t smQ_sf[QR][8];
    __shared__ __align__(16) uint8_t smK[32][256];
    __shared__ uint8_t smK_sf[32][8];
    __shared__ __align__(16) union {
        uint8_t v8[32][256];
        float s0[QR][33];
    } sm_u;
    __shared__ __align__(16) uint8_t smP8[QR][32];
    __shared__ uint8_t smP_sf[QR];
    __shared__ float smM[QR];
    __shared__ float smL[QR];
    __shared__ float smAlpha[QR];
    __shared__ int sm_tpos[2][32];
    __shared__ uint16_t sm_tmask[2][32];
    __shared__ float sm_vsc[2][32];
    __shared__ uint32_t sm_tile_mask[2];
    __shared__ int sm_nkv[2];
    __shared__ uint32_t sm_vneed;

    int bk = lane >> 2;
    int ch_l = lane >> 1;
    int sub8 = lane & 1;
    for (int r = wid; r < QR; r += 4) {
        int m = r >> 3;
        int hl = r & 7;
        uint2* dq = reinterpret_cast<uint2*>(&smQ[r][((ch_l ^ (r & 7)) << 4) + (sub8 << 3)]);
        if (m < ng) {
            const float4* qp = reinterpret_cast<const float4*>(
                Q + (size_t)(t_blk + m) * stride_q + (size_t)(kh * 8 + hl) * 256u + lane * 8);
            float4 q0 = qp[0], q1 = qp[1];
            float am = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                             fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t sf;
            float inv_sf;
            qfp8_ue8m0_from_amax(am, sf, inv_sf);
            uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(q0.x * inv_sf, q0.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q0.z * inv_sf, q0.w * inv_sf) << 16);
            uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(q1.x * inv_sf, q1.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q1.z * inv_sf, q1.w * inv_sf) << 16);
            *dq = make_uint2(p0, p1);
            if ((lane & 3) == 0) smQ_sf[r][bk] = sf;
        } else {
            *dq = make_uint2(0u, 0u);
            if ((lane & 3) == 0) smQ_sf[r][bk] = 127u;
        }
    }
    if (tid < QR) {
        smM[tid] = -1e30f;
        smL[tid] = 0.0f;
        smAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const uint32_t* usrc = (grp_union != nullptr) ? (grp_union + (size_t)grp * 1024u) : nullptr;
    int r0 = gid;
    int r1 = gid + 8;
    int qr = lane & 15;
    int kr = wid * 8 + (lane & 7);
    int k_sf_idx = wid * 8 + gid;
    int k_slot = (lane & 17) | ((lane & 6) << 1) | ((lane & 8) >> 2);

    auto prep_tile = [&](int slot, int phase, int idx_t, int l_end, int l_step) {
        if (tid < 32) {
            int n_kv;
            int ks = -1;
            uint16_t tm = 0u;
            uint32_t or_m = 0x3u;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx_t);
                n_kv = nb * kpool;
                int bl = tid / kpool, sb = tid % kpool;
                if (bl < nb) {
                    uint32_t e = usrc[idx_t + bl];
                    ks = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sb);
                    tm = (uint16_t)(e & 0x3u);
                }
                or_m = tm;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx_t);
                ks = (tid < n_kv) ? (idx_t + tid) : -1;
                if (is_tree) tm = 0x3u;
                else if (ks >= 0) {
                    for (int g = 0; g < ng; ++g) {
                        int nv_g = (pos0 + t_blk + g + 1) / kpool;
                        if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) tm |= (uint16_t)(1u << g);
                    }
                }
                or_m = tm;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) or_m |= __shfl_xor_sync(0xffffffffu, or_m, off);
            } else {
                n_kv = min(32, l_end - idx_t);
                ks = (tid < n_kv) ? (idx_t + tid) : -1;
                tm = 0x3u;
                or_m = 0x3u;
            }
            sm_tpos[slot][tid] = ks;
            sm_tmask[slot][tid] = tm;
            sm_vsc[slot][tid] = (ks >= 0) ? V_sc[(size_t)ks * (size_t)n_head_kv + (size_t)kh] : 0.0f;
            if (tid == 0) {
                sm_tile_mask[slot] = or_m;
                sm_nkv[slot] = n_kv;
            }
        }
    };

    auto issue_k = [&](int slot) {
        int n_kv = sm_nkv[slot];
#pragma unroll
        for (int li = tid; li < 32 * 16; li += NTH) {
            int j = li >> 4, c16 = li & 15;
            int ks = (j < n_kv) ? sm_tpos[slot][j] : -1;
            uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[j][(c16 ^ (j & 7)) << 4]));
            if (ks >= 0) {
                const void* sp = K_mxfp8 + ((size_t)ks * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
            } else {
                *reinterpret_cast<uint4*>(&smK[j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 32) {
            int ks_s = (tid < n_kv) ? sm_tpos[slot][tid] : -1;
            uint2 sf2 = (ks_s >= 0) ? *reinterpret_cast<const uint2*>(K_sf + ((size_t)ks_s * (size_t)n_head_kv + (size_t)kh) * 8u) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
            *reinterpret_cast<uint2*>(smK_sf[tid]) = sf2;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_mask = use_sparse;
        if (l_beg >= l_end) continue;
        prep_tile(0, phase, l_beg, l_end, l_step);
        __syncthreads();
        bool k_loaded = (!check_mask || sm_tile_mask[0] != 0u);
        if (k_loaded) issue_k(0);
        int iter = 0;
        for (int idx = l_beg; idx < l_end; idx += l_step, ++iter) {
            int cur = iter & 1;
            int nxt = cur ^ 1;
            int next_idx = idx + l_step;
            bool has_next = (next_idx < l_end);
            if (k_loaded) {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
            uint32_t tile_mask = sm_tile_mask[cur];
            int n_kv = sm_nkv[cur];
            if (check_mask && tile_mask == 0u) {
                if (has_next) {
                    prep_tile(nxt, phase, next_idx, l_end, l_step);
                    __syncthreads();
                    k_loaded = (sm_tile_mask[nxt] != 0u);
                    if (k_loaded) issue_k(nxt);
                } else {
                    k_loaded = false;
                }
                continue;
            }
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int qch = kk * 2 + (lane >> 4);
                uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qch ^ (qr & 7)) << 4]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                int kch = kk * 2 + ((lane >> 3) & 1);
                uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[kr][(kch ^ (kr & 7)) << 4]));
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(kb_addr));
                uint32_t sfa = (tid4 == 0) ? (uint32_t)smQ_sf[r0][kk] : ((tid4 == 1) ? (uint32_t)smQ_sf[r1][kk] : 0u);
                uint32_t sfb = (tid4 == 0) ? (uint32_t)smK_sf[k_sf_idx][kk] : 0u;
                qfp8_mma_m16n8k32(s0, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
            sm_u.s0[r0][wid * 8 + tid4 * 2] = s0[0];
            sm_u.s0[r0][wid * 8 + tid4 * 2 + 1] = s0[1];
            sm_u.s0[r1][wid * 8 + tid4 * 2] = s0[2];
            sm_u.s0[r1][wid * 8 + tid4 * 2 + 1] = s0[3];
            if (tid == 0) sm_vneed = 0u;
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[cur][lane] : -1;
            uint16_t tmsk = (lane < n_kv) ? sm_tmask[cur][lane] : 0u;
            float vsc_l = (lane < n_kv) ? sm_vsc[cur][lane] : 0.0f;
            int m_soft = wid >> 1;
            int hl_base = (wid & 1) * 4;
            bool m_active = (m_soft < ng) && (!check_mask || ((tile_mask & (1u << m_soft)) != 0u));
            int r_base = m_soft * 8 + hl_base;
            if (m_active) {
                int q_idx = t_blk + m_soft;
                int q_pos = pos0 + q_idx;
                bool ok = (ks >= 0);
                if (ok && check_mask && ((tmsk & (uint16_t)(1u << m_soft)) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) {
                        uint64_t anc = (d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;
                        if (ks >= pos0 && (((anc >> (ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                    } else {
                        if (ks > q_pos) ok = false;
                    }
                }
#pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    int r = r_base + hi;
                    float sc = ok ? (sm_u.s0[r][lane] * scale) : -1e30f;
                    if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                    float sc_l2 = ok ? (sc * log2e) : -1e30f;
                    float row_m = qfp8_warp_max(sc_l2);
                    float old_m = smM[r];
                    float new_m = fmaxf(old_m, row_m);
                    bool need = (row_m > -1e29f) && (row_m >= new_m - 18.0f);
                    if (need) {
                        float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                        bool keep_k = (ok && sc_l2 >= new_m - 18.0f);
                        uint32_t kmask = __ballot_sync(0xffffffffu, keep_k);
                        if (lane == 0 && kmask) atomicOr(&sm_vneed, kmask);
                        float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                        float row_l = qfp8_warp_sum(pv);
                        float pv_s = pv * vsc_l;
                        float row_pm = qfp8_warp_max(pv_s);
                        uint8_t psf;
                        float inv_psf;
                        qfp8_ue8m0_from_amax(row_pm, psf, inv_psf);
                        smP8[r][k_slot] = (uint8_t)(qfp8_cvt_e4m3x2(pv_s * inv_psf, 0.0f) & 0xffu);
                        if (lane == 0) {
                            smP_sf[r] = psf;
                            smM[r] = new_m;
                            smL[r] = smL[r] * alpha + row_l;
                            smAlpha[r] = alpha;
                        }
                    } else {
                        smP8[r][lane] = 0u;
                        if (lane == 0) { smP_sf[r] = 127u; smAlpha[r] = 1.0f; }
                    }
                }
            } else {
#pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    int r = r_base + hi;
                    smP8[r][lane] = 0u;
                    if (lane == 0) { smP_sf[r] = 127u; smAlpha[r] = 1.0f; }
                }
            }
            if (has_next) {
                prep_tile(nxt, phase, next_idx, l_end, l_step);
            }
            __syncthreads();

            uint32_t vneed = sm_vneed;
            bool load_next_k = has_next && (!check_mask || sm_tile_mask[nxt] != 0u);
            if (vneed != 0u) {
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c16 = li & 15;
                    int ks_v = (j < n_kv && ((vneed >> j) & 1u)) ? sm_tpos[cur][j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[j][(c16 ^ (j & 7)) << 4]));
                    if (ks_v >= 0) {
                        const void* sp = V_fp8 + ((size_t)ks_v * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_u.v8[j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                asm volatile("cp.async.commit_group;\n");
            }
            if (load_next_k) {
                issue_k(nxt);
                k_loaded = true;
            } else {
                k_loaded = false;
            }
            if (vneed == 0u) continue;

            float al0 = smAlpha[r0];
            float al1 = smAlpha[r1];
            if (al0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
            }
            if (al1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
            }
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP8[r0][tid4 * 4]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP8[r1][tid4 * 4]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP8[r0][16 + tid4 * 4]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP8[r1][16 + tid4 * 4]);
            uint32_t sfa = (tid4 == 0) ? (uint32_t)smP_sf[r0] : ((tid4 == 1) ? (uint32_t)smP_sf[r1] : 0u);
            uint32_t sfb = (tid4 == 0) ? 127u : 0u;
            if (load_next_k) {
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
#pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                int vc16 = wid * 4 + jp;
                uint32_t va = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[lane][(vc16 ^ (lane & 7)) << 4]));
                uint32_t u0, u1, u2, u3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3) : "r"(va));
                uint32_t b0_e = __byte_perm(u0, u1, 0x6420u);
                uint32_t b1_e = __byte_perm(u2, u3, 0x6420u);
                uint32_t b0_o = __byte_perm(u0, u1, 0x7531u);
                uint32_t b1_o = __byte_perm(u2, u3, 0x7531u);
                qfp8_mma_m16n8k32(o[jp * 2], pa0, pa1, pa2, pa3, b0_e, b1_e, sfa, sfb);
                qfp8_mma_m16n8k32(o[jp * 2 + 1], pa0, pa1, pa2, pa3, b0_o, b1_o, sfa, sfb);
            }
        }
        __syncthreads();
    }

    int d_base = wid * 64;
    if (0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)t_blk * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
            int d0 = d_base + jp * 16 + tid4 * 4;
            *reinterpret_cast<float4*>(dst0 + d0) = make_float4(
                o[jp * 2][0] * inv0, o[jp * 2 + 1][0] * inv0,
                o[jp * 2][1] * inv0, o[jp * 2 + 1][1] * inv0);
        }
    }
    if (1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + 1) * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
            int d0 = d_base + jp * 16 + tid4 * 4;
            *reinterpret_cast<float4*>(dst1 + d0) = make_float4(
                o[jp * 2][2] * inv1, o[jp * 2 + 1][2] * inv1,
                o[jp * 2][3] * inv1, o[jp * 2 + 1][3] * inv1);
        }
    }
#endif
}

__global__ __launch_bounds__(256, 2) void cu_qsa_gqa8_fp8_pool16_vfp8_pipe_dh256_k(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K_mxfp8,
    const uint8_t* __restrict__ K_sf,
    const uint8_t* __restrict__ V_fp8,
    const float* __restrict__ V_sc,
    const int* __restrict__ top_blocks,
    const int* __restrict__ top_n_sel,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, int top_k_blocks, float softcap)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    constexpr int QG = 8;
    constexpr int QR = 64;
    constexpr int NTH = 256;
    int kh = blockIdx.x;
    int grp8 = blockIdx.y;
    int t_blk = grp8 * QG;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int g16 = grp8 >> 1;
    int t16_base = g16 * 16;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wd = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(QG, b_cnt - t_blk);
    int max_end_tok = pos0 + t_blk + ng;
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;

    __shared__ __align__(16) uint8_t smQ[QR][256];
    __shared__ uint8_t smQ_sf[QR][8];
    __shared__ __align__(16) uint8_t smK[32][256];
    __shared__ uint8_t smK_sf[32][8];
    __shared__ __align__(16) union {
        uint8_t v8[32][256];
        float s0[QR][33];
    } sm_u;
    __shared__ __align__(16) uint8_t smP8[QR][32];
    __shared__ uint8_t smP_sf[QR];
    __shared__ float smM[QR];
    __shared__ float smL[QR];
    __shared__ float smAlpha[QR];
    __shared__ int sm_tpos[2][32];
    __shared__ float sm_vsc[2][32];
    __shared__ int sm_nkv[2];
    __shared__ uint32_t sm_vneed;

    int bk = lane >> 2;
    int ch_l = lane >> 1;
    int sub8 = lane & 1;
    for (int r = wid; r < QR; r += 8) {
        int m = r >> 3;
        int hl = r & 7;
        uint2* dq = reinterpret_cast<uint2*>(&smQ[r][((ch_l ^ (r & 7)) << 4) + (sub8 << 3)]);
        if (m < ng) {
            const float4* qp = reinterpret_cast<const float4*>(
                Q + (size_t)(t_blk + m) * stride_q + (size_t)(kh * 8 + hl) * 256u + lane * 8);
            float4 q0 = qp[0], q1 = qp[1];
            float am = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                             fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t sf;
            float inv_sf;
            qfp8_ue8m0_from_amax(am, sf, inv_sf);
            uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(q0.x * inv_sf, q0.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q0.z * inv_sf, q0.w * inv_sf) << 16);
            uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(q1.x * inv_sf, q1.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q1.z * inv_sf, q1.w * inv_sf) << 16);
            *dq = make_uint2(p0, p1);
            if ((lane & 3) == 0) smQ_sf[r][bk] = sf;
        } else {
            *dq = make_uint2(0u, 0u);
            if ((lane & 3) == 0) smQ_sf[r][bk] = 127u;
        }
    }
    if (tid < QR) {
        smM[tid] = -1e30f;
        smL[tid] = 0.0f;
        smAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    int ucnt = (top_n_sel != nullptr) ? top_n_sel[g16] : -1;
    bool use_sparse = (ucnt > 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = ((pos0 + t16_base) / kpool) * kpool;
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const int* bsrc = (top_blocks != nullptr) ? (top_blocks + (size_t)g16 * (size_t)top_k_blocks) : nullptr;
    int r0 = wm * 16 + gid;
    int r1 = r0 + 8;
    int qr = wm * 16 + (lane & 15);
    int k_sf0 = wd * 16 + gid;
    int k_sf1 = k_sf0 + 8;
    int k_slot = (lane & 17) | ((lane & 6) << 1) | ((lane & 8) >> 2);

    auto prep_tile = [&](int slot, int phase, int idx_t, int l_end, int l_step) {
        if (tid < 32) {
            int n_kv;
            int ks = -1;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx_t);
                n_kv = nb * kpool;
                int bl = tid / kpool, sb = tid % kpool;
                if (bl < nb) ks = bsrc[idx_t + bl] * kpool + sb;
            } else {
                n_kv = min(32, l_end - idx_t);
                ks = (tid < n_kv) ? (idx_t + tid) : -1;
            }
            sm_tpos[slot][tid] = ks;
            sm_vsc[slot][tid] = (ks >= 0) ? V_sc[(size_t)ks * (size_t)n_head_kv + (size_t)kh] : 0.0f;
            if (tid == 0) sm_nkv[slot] = n_kv;
        }
    };

    auto issue_k = [&](int slot) {
        int n_kv = sm_nkv[slot];
#pragma unroll
        for (int li = tid; li < 32 * 16; li += NTH) {
            int j = li >> 4, c16 = li & 15;
            int ks = (j < n_kv) ? sm_tpos[slot][j] : -1;
            uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[j][(c16 ^ (j & 7)) << 4]));
            if (ks >= 0) {
                const void* sp = K_mxfp8 + ((size_t)ks * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
            } else {
                *reinterpret_cast<uint4*>(&smK[j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 32) {
            int ks_s = (tid < n_kv) ? sm_tpos[slot][tid] : -1;
            uint2 sf2 = (ks_s >= 0) ? *reinterpret_cast<const uint2*>(K_sf + ((size_t)ks_s * (size_t)n_head_kv + (size_t)kh) * 8u) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
            *reinterpret_cast<uint2*>(smK_sf[tid]) = sf2;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_causal = (phase == 1 || !use_sparse);
        if (l_beg >= l_end) continue;
        prep_tile(0, phase, l_beg, l_end, l_step);
        __syncthreads();
        issue_k(0);
        int iter = 0;
        for (int idx = l_beg; idx < l_end; idx += l_step, ++iter) {
            int cur = iter & 1;
            int nxt = cur ^ 1;
            int next_idx = idx + l_step;
            bool has_next = (next_idx < l_end);
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            int n_kv = sm_nkv[cur];
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int qch = kk * 2 + (lane >> 4);
                uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qch ^ (qr & 7)) << 4]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                uint32_t sfa = (tid4 == 0) ? (uint32_t)smQ_sf[r0][kk] : ((tid4 == 1) ? (uint32_t)smQ_sf[r1][kk] : 0u);
                int kch = kk * 2 + ((lane >> 3) & 1);
                int kr = wd * 16 + (lane >> 4) * 8 + (lane & 7);
                uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[kr][(kch ^ (kr & 7)) << 4]));
                uint32_t b00, b01, b10, b11;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(kb_addr));
                uint32_t sfb0 = (tid4 == 0) ? (uint32_t)smK_sf[k_sf0][kk] : 0u;
                qfp8_mma_m16n8k32(s0, a0, a1, a2, a3, b00, b01, sfa, sfb0);
                uint32_t sfb1 = (tid4 == 0) ? (uint32_t)smK_sf[k_sf1][kk] : 0u;
                qfp8_mma_m16n8k32(s1, a0, a1, a2, a3, b10, b11, sfa, sfb1);
            }
            int kcol0 = wd * 16 + tid4 * 2;
            sm_u.s0[r0][kcol0] = s0[0];
            sm_u.s0[r0][kcol0 + 1] = s0[1];
            sm_u.s0[r1][kcol0] = s0[2];
            sm_u.s0[r1][kcol0 + 1] = s0[3];
            sm_u.s0[r0][kcol0 + 8] = s1[0];
            sm_u.s0[r0][kcol0 + 9] = s1[1];
            sm_u.s0[r1][kcol0 + 8] = s1[2];
            sm_u.s0[r1][kcol0 + 9] = s1[3];
            if (tid == 0) sm_vneed = 0u;
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[cur][lane] : -1;
            float vsc_l = (lane < n_kv) ? sm_vsc[cur][lane] : 0.0f;
            int m_soft = wid;
            int r_base = m_soft * 8;
            const float scale_l2 = scale * log2e;
            const bool has_cap = (softcap > 0.0f);
            if (m_soft < ng) {
                int q_pos = pos0 + t_blk + m_soft;
                bool ok = (ks >= 0) && (!check_causal || ks <= q_pos);
                uint32_t w_vneed = 0u;
#pragma unroll
                for (int hi = 0; hi < 8; ++hi) {
                    int r = r_base + hi;
                    float sc_l2;
                    if (ok) {
                        if (has_cap) {
                            float sc = sm_u.s0[r][lane] * scale;
                            sc_l2 = softcap * tanhf(sc / softcap) * log2e;
                        } else {
                            sc_l2 = sm_u.s0[r][lane] * scale_l2;
                        }
                    } else {
                        sc_l2 = -1e30f;
                    }
                    float row_m = qfp8_warp_max(sc_l2);
                    float old_m = smM[r];
                    float new_m = fmaxf(old_m, row_m);
                    bool need = (row_m > -1e29f) && (row_m >= new_m - 18.0f);
                    if (need) {
                        float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                        bool keep_k = (ok && sc_l2 >= new_m - 18.0f);
                        w_vneed |= __ballot_sync(0xffffffffu, keep_k);
                        float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                        float pv_s = pv * vsc_l;
                        float row_l = pv;
                        float row_pm = pv_s;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            row_l += __shfl_xor_sync(0xffffffffu, row_l, off);
                            row_pm = fmaxf(row_pm, __shfl_xor_sync(0xffffffffu, row_pm, off));
                        }
                        uint8_t psf;
                        float inv_psf;
                        qfp8_ue8m0_from_amax(row_pm, psf, inv_psf);
                        smP8[r][k_slot] = (uint8_t)(qfp8_cvt_e4m3x2(pv_s * inv_psf, 0.0f) & 0xffu);
                        if (lane == 0) {
                            smP_sf[r] = psf;
                            smM[r] = new_m;
                            smL[r] = smL[r] * alpha + row_l;
                            smAlpha[r] = alpha;
                        }
                    } else {
                        smP8[r][lane] = 0u;
                        if (lane == 0) { smP_sf[r] = 127u; smAlpha[r] = 1.0f; }
                    }
                }
                if (lane == 0 && w_vneed) atomicOr(&sm_vneed, w_vneed);
            } else {
#pragma unroll
                for (int hi = 0; hi < 8; ++hi) {
                    int r = r_base + hi;
                    smP8[r][lane] = 0u;
                    if (lane == 0) { smP_sf[r] = 127u; smAlpha[r] = 1.0f; }
                }
            }
            if (has_next) prep_tile(nxt, phase, next_idx, l_end, l_step);
            __syncthreads();

            uint32_t vneed = sm_vneed;
            if (vneed != 0u) {
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c16 = li & 15;
                    int ks_v = (j < n_kv && ((vneed >> j) & 1u)) ? sm_tpos[cur][j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[j][(c16 ^ (j & 7)) << 4]));
                    if (ks_v >= 0) {
                        const void* sp = V_fp8 + ((size_t)ks_v * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_u.v8[j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                asm volatile("cp.async.commit_group;\n");
            }
            if (has_next) issue_k(nxt);
            if (vneed == 0u) continue;

            float al0 = smAlpha[r0];
            float al1 = smAlpha[r1];
            if (al0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
            }
            if (al1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
            }
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP8[r0][tid4 * 4]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP8[r1][tid4 * 4]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP8[r0][16 + tid4 * 4]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP8[r1][16 + tid4 * 4]);
            uint32_t sfa = (tid4 == 0) ? (uint32_t)smP_sf[r0] : ((tid4 == 1) ? (uint32_t)smP_sf[r1] : 0u);
            uint32_t sfb = (tid4 == 0) ? 127u : 0u;
            if (has_next) {
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
#pragma unroll
            for (int jp = 0; jp < 8; ++jp) {
                int vc16 = wd * 8 + jp;
                uint32_t va = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[lane][(vc16 ^ (lane & 7)) << 4]));
                uint32_t u0, u1, u2, u3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3) : "r"(va));
                uint32_t b0_e = __byte_perm(u0, u1, 0x6420u);
                uint32_t b1_e = __byte_perm(u2, u3, 0x6420u);
                uint32_t b0_o = __byte_perm(u0, u1, 0x7531u);
                uint32_t b1_o = __byte_perm(u2, u3, 0x7531u);
                qfp8_mma_m16n8k32(o[jp * 2], pa0, pa1, pa2, pa3, b0_e, b1_e, sfa, sfb);
                qfp8_mma_m16n8k32(o[jp * 2 + 1], pa0, pa1, pa2, pa3, b0_o, b1_o, sfa, sfb);
            }
        }
        __syncthreads();
    }

    int d_base = wd * 128;
    int m0 = r0 >> 3;
    int m1 = r1 >> 3;
    if (m0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)(t_blk + m0) * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
            int d0 = d_base + jp * 16 + tid4 * 4;
            *reinterpret_cast<float4*>(dst0 + d0) = make_float4(
                o[jp * 2][0] * inv0, o[jp * 2 + 1][0] * inv0,
                o[jp * 2][1] * inv0, o[jp * 2 + 1][1] * inv0);
        }
    }
    if (m1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + m1) * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
            int d0 = d_base + jp * 16 + tid4 * 4;
            *reinterpret_cast<float4*>(dst1 + d0) = make_float4(
                o[jp * 2][2] * inv1, o[jp * 2 + 1][2] * inv1,
                o[jp * 2][3] * inv1, o[jp * 2 + 1][3] * inv1);
        }
    }
#endif
}

__global__ __launch_bounds__(256, 2) void cu_qsa_gqa8_fp8_pool16_kv64_vfp8_pipe_dh256_k(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K_mxfp8,
    const uint8_t* __restrict__ K_sf,
    const uint8_t* __restrict__ V_fp8,
    const float* __restrict__ V_sc,
    const int* __restrict__ top_blocks,
    const int* __restrict__ top_n_sel,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, int top_k_blocks, float softcap)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    constexpr int QG = 8;
    constexpr int QR = 64;
    constexpr int NTH = 256;
    int kh = blockIdx.x;
    int grp8 = blockIdx.y;
    int t_blk = grp8 * QG;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int g16 = grp8 >> 1;
    int t16_base = g16 * 16;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wd = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(QG, b_cnt - t_blk);
    int max_end_tok = pos0 + t_blk + ng;
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;

    __shared__ __align__(16) uint8_t smQ[QR][256];
    __shared__ uint8_t smQ_sf[QR][8];
    __shared__ __align__(16) union {
        struct {
            uint8_t k[64][256];
            uint8_t k_sf[64][8];
        } kf;
        uint8_t v8[2][32][256];
        float s0[QR][65];
    } sm_u;
    __shared__ __align__(16) uint8_t smP8[QR][64];
    __shared__ uint8_t smP_sf[QR][2];
    __shared__ float smM[QR];
    __shared__ float smL[QR];
    __shared__ float smAlpha[QR];
    __shared__ int sm_tpos[64];
    __shared__ float sm_vsc[64];
    __shared__ uint32_t sm_vneed_lo;
    __shared__ uint32_t sm_vneed_hi;

    int bk = lane >> 2;
    int ch_l = lane >> 1;
    int sub8 = lane & 1;
    for (int r = wid; r < QR; r += 8) {
        int m = r >> 3;
        int hl = r & 7;
        uint2* dq = reinterpret_cast<uint2*>(&smQ[r][((ch_l ^ (r & 7)) << 4) + (sub8 << 3)]);
        if (m < ng) {
            const float4* qp = reinterpret_cast<const float4*>(
                Q + (size_t)(t_blk + m) * stride_q + (size_t)(kh * 8 + hl) * 256u + lane * 8);
            float4 q0 = qp[0], q1 = qp[1];
            float am = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                             fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t sf;
            float inv_sf;
            qfp8_ue8m0_from_amax(am, sf, inv_sf);
            uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(q0.x * inv_sf, q0.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q0.z * inv_sf, q0.w * inv_sf) << 16);
            uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(q1.x * inv_sf, q1.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q1.z * inv_sf, q1.w * inv_sf) << 16);
            *dq = make_uint2(p0, p1);
            if ((lane & 3) == 0) smQ_sf[r][bk] = sf;
        } else {
            *dq = make_uint2(0u, 0u);
            if ((lane & 3) == 0) smQ_sf[r][bk] = 127u;
        }
    }
    if (tid < QR) {
        smM[tid] = -1e30f;
        smL[tid] = 0.0f;
        smAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    int ucnt = (top_n_sel != nullptr) ? top_n_sel[g16] : -1;
    bool use_sparse = (ucnt > 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (64 / kpool) : 64;
    int tail_beg = ((pos0 + t16_base) / kpool) * kpool;
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const int* bsrc = (top_blocks != nullptr) ? (top_blocks + (size_t)g16 * (size_t)top_k_blocks) : nullptr;
    int r0 = wm * 16 + gid;
    int r1 = r0 + 8;
    int qr = wm * 16 + (lane & 15);
    int kr_base = wd * 32;
    int kr0 = kr_base + (lane >> 4) * 8 + (lane & 7);
    int kr1 = kr0 + 16;
    int k_sf0 = kr_base + gid;
    int k_sf1 = k_sf0 + 8;
    int k_sf2 = k_sf0 + 16;
    int k_sf3 = k_sf0 + 24;
    int k_slot = (lane & 17) | ((lane & 6) << 1) | ((lane & 8) >> 2);
    const float scale_l2 = scale * log2e;
    const bool has_cap = (softcap > 0.0f);

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 64;
        bool check_causal = (phase == 1 || !use_sparse);
        if (l_beg >= l_end) continue;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * kpool;
                if (tid < 64) {
                    int bl = tid / kpool, sb = tid % kpool;
                    int ks = (bl < nb) ? (bsrc[idx + bl] * kpool + sb) : -1;
                    sm_tpos[tid] = ks;
                    sm_vsc[tid] = (ks >= 0) ? V_sc[(size_t)ks * (size_t)n_head_kv + (size_t)kh] : 0.0f;
                }
            } else {
                n_kv = min(64, l_end - idx);
                if (tid < 64) {
                    int ks = (tid < n_kv) ? (idx + tid) : -1;
                    sm_tpos[tid] = ks;
                    sm_vsc[tid] = (ks >= 0) ? V_sc[(size_t)ks * (size_t)n_head_kv + (size_t)kh] : 0.0f;
                }
            }
            if (tid == 0) {
                sm_vneed_lo = 0u;
                sm_vneed_hi = 0u;
            }
            __syncthreads();

#pragma unroll
            for (int li = tid; li < 64 * 16; li += NTH) {
                int j = li >> 4, c16 = li & 15;
                int ks = (j < n_kv) ? sm_tpos[j] : -1;
                uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.kf.k[j][(c16 ^ (j & 7)) << 4]));
                if (ks >= 0) {
                    const void* sp = K_mxfp8 + ((size_t)ks * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                } else {
                    *reinterpret_cast<uint4*>(&sm_u.kf.k[j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 64) {
                int ks_s = (tid < n_kv) ? sm_tpos[tid] : -1;
                uint2 sf2 = (ks_s >= 0) ? *reinterpret_cast<const uint2*>(K_sf + ((size_t)ks_s * (size_t)n_head_kv + (size_t)kh) * 8u) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
                *reinterpret_cast<uint2*>(sm_u.kf.k_sf[tid]) = sf2;
            }
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int qch = kk * 2 + (lane >> 4);
                uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qch ^ (qr & 7)) << 4]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                uint32_t sfa = (tid4 == 0) ? (uint32_t)smQ_sf[r0][kk] : ((tid4 == 1) ? (uint32_t)smQ_sf[r1][kk] : 0u);
                int kch = kk * 2 + ((lane >> 3) & 1);
                uint32_t kb0_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.kf.k[kr0][(kch ^ (kr0 & 7)) << 4]));
                uint32_t b00, b01, b10, b11;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(kb0_addr));
                uint32_t sfb0 = (tid4 == 0) ? (uint32_t)sm_u.kf.k_sf[k_sf0][kk] : 0u;
                qfp8_mma_m16n8k32(s0, a0, a1, a2, a3, b00, b01, sfa, sfb0);
                uint32_t sfb1 = (tid4 == 0) ? (uint32_t)sm_u.kf.k_sf[k_sf1][kk] : 0u;
                qfp8_mma_m16n8k32(s1, a0, a1, a2, a3, b10, b11, sfa, sfb1);
                uint32_t kb1_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.kf.k[kr1][(kch ^ (kr1 & 7)) << 4]));
                uint32_t b20, b21, b30, b31;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b20), "=r"(b21), "=r"(b30), "=r"(b31) : "r"(kb1_addr));
                uint32_t sfb2 = (tid4 == 0) ? (uint32_t)sm_u.kf.k_sf[k_sf2][kk] : 0u;
                qfp8_mma_m16n8k32(s2, a0, a1, a2, a3, b20, b21, sfa, sfb2);
                uint32_t sfb3 = (tid4 == 0) ? (uint32_t)sm_u.kf.k_sf[k_sf3][kk] : 0u;
                qfp8_mma_m16n8k32(s3, a0, a1, a2, a3, b30, b31, sfa, sfb3);
            }
            __syncthreads();

            int kcol0 = wd * 32 + tid4 * 2;
            sm_u.s0[r0][kcol0] = s0[0];
            sm_u.s0[r0][kcol0 + 1] = s0[1];
            sm_u.s0[r1][kcol0] = s0[2];
            sm_u.s0[r1][kcol0 + 1] = s0[3];
            sm_u.s0[r0][kcol0 + 8] = s1[0];
            sm_u.s0[r0][kcol0 + 9] = s1[1];
            sm_u.s0[r1][kcol0 + 8] = s1[2];
            sm_u.s0[r1][kcol0 + 9] = s1[3];
            sm_u.s0[r0][kcol0 + 16] = s2[0];
            sm_u.s0[r0][kcol0 + 17] = s2[1];
            sm_u.s0[r1][kcol0 + 16] = s2[2];
            sm_u.s0[r1][kcol0 + 17] = s2[3];
            sm_u.s0[r0][kcol0 + 24] = s3[0];
            sm_u.s0[r0][kcol0 + 25] = s3[1];
            sm_u.s0[r1][kcol0 + 24] = s3[2];
            sm_u.s0[r1][kcol0 + 25] = s3[3];
            __syncthreads();

            int ks0 = (lane < n_kv) ? sm_tpos[lane] : -1;
            int ks1 = (lane + 32 < n_kv) ? sm_tpos[lane + 32] : -1;
            float vsc0 = (lane < n_kv) ? sm_vsc[lane] : 0.0f;
            float vsc1 = (lane + 32 < n_kv) ? sm_vsc[lane + 32] : 0.0f;
            int m_soft = wid;
            int r_base = m_soft * 8;
            if (m_soft < ng) {
                int q_pos = pos0 + t_blk + m_soft;
                bool ok0 = (ks0 >= 0) && (!check_causal || ks0 <= q_pos);
                bool ok1 = (ks1 >= 0) && (!check_causal || ks1 <= q_pos);
                uint32_t w_vneed_lo = 0u;
                uint32_t w_vneed_hi = 0u;
#pragma unroll
                for (int hi = 0; hi < 8; ++hi) {
                    int r = r_base + hi;
                    float sc0, sc1;
                    if (ok0) {
                        if (has_cap) {
                            float sc = sm_u.s0[r][lane] * scale;
                            sc0 = softcap * tanhf(sc / softcap) * log2e;
                        } else {
                            sc0 = sm_u.s0[r][lane] * scale_l2;
                        }
                    } else {
                        sc0 = -1e30f;
                    }
                    if (ok1) {
                        if (has_cap) {
                            float sc = sm_u.s0[r][lane + 32] * scale;
                            sc1 = softcap * tanhf(sc / softcap) * log2e;
                        } else {
                            sc1 = sm_u.s0[r][lane + 32] * scale_l2;
                        }
                    } else {
                        sc1 = -1e30f;
                    }
                    float row_m = qfp8_warp_max(fmaxf(sc0, sc1));
                    float old_m = smM[r];
                    float new_m = fmaxf(old_m, row_m);
                    bool need = (row_m > -1e29f) && (row_m >= new_m - 18.0f);
                    if (need) {
                        float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                        bool keep0 = (ok0 && sc0 >= new_m - 18.0f);
                        bool keep1 = (ok1 && sc1 >= new_m - 18.0f);
                        w_vneed_lo |= __ballot_sync(0xffffffffu, keep0);
                        w_vneed_hi |= __ballot_sync(0xffffffffu, keep1);
                        float pv0 = keep0 ? exp2f(sc0 - new_m) : 0.0f;
                        float pv1 = keep1 ? exp2f(sc1 - new_m) : 0.0f;
                        float pv0_s = pv0 * vsc0;
                        float pv1_s = pv1 * vsc1;
                        float row_l = pv0 + pv1;
                        float pm0 = pv0_s;
                        float pm1 = pv1_s;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            row_l += __shfl_xor_sync(0xffffffffu, row_l, off);
                            pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, off));
                            pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, off));
                        }
                        uint8_t psf0, psf1;
                        float inv0, inv1;
                        qfp8_ue8m0_from_amax(pm0, psf0, inv0);
                        qfp8_ue8m0_from_amax(pm1, psf1, inv1);
                        smP8[r][k_slot] = (uint8_t)(qfp8_cvt_e4m3x2(pv0_s * inv0, 0.0f) & 0xffu);
                        smP8[r][32 + k_slot] = (uint8_t)(qfp8_cvt_e4m3x2(pv1_s * inv1, 0.0f) & 0xffu);
                        if (lane == 0) {
                            smP_sf[r][0] = psf0;
                            smP_sf[r][1] = psf1;
                            smM[r] = new_m;
                            smL[r] = smL[r] * alpha + row_l;
                            smAlpha[r] = alpha;
                        }
                    } else {
                        smP8[r][lane] = 0u;
                        smP8[r][32 + lane] = 0u;
                        if (lane == 0) {
                            smP_sf[r][0] = 127u;
                            smP_sf[r][1] = 127u;
                            smAlpha[r] = 1.0f;
                        }
                    }
                }
                if (lane == 0) {
                    if (w_vneed_lo) atomicOr(&sm_vneed_lo, w_vneed_lo);
                    if (w_vneed_hi) atomicOr(&sm_vneed_hi, w_vneed_hi);
                }
            } else {
#pragma unroll
                for (int hi = 0; hi < 8; ++hi) {
                    int r = r_base + hi;
                    smP8[r][lane] = 0u;
                    smP8[r][32 + lane] = 0u;
                    if (lane == 0) {
                        smP_sf[r][0] = 127u;
                        smP_sf[r][1] = 127u;
                        smAlpha[r] = 1.0f;
                    }
                }
            }
            __syncthreads();

            uint32_t vlo = sm_vneed_lo;
            uint32_t vhi = sm_vneed_hi;
            if ((vlo | vhi) == 0u) continue;

            if (vlo != 0u) {
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c16 = li & 15;
                    int ks_v = (j < n_kv && ((vlo >> j) & 1u)) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[0][j][(c16 ^ (j & 7)) << 4]));
                    if (ks_v >= 0) {
                        const void* sp = V_fp8 + ((size_t)ks_v * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_u.v8[0][j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                asm volatile("cp.async.commit_group;\n");
            }
            if (vhi != 0u) {
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c16 = li & 15;
                    int ks_v = (32 + j < n_kv && ((vhi >> j) & 1u)) ? sm_tpos[32 + j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[1][j][(c16 ^ (j & 7)) << 4]));
                    if (ks_v >= 0) {
                        const void* sp = V_fp8 + ((size_t)ks_v * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16 << 4);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                    } else {
                        *reinterpret_cast<uint4*>(&sm_u.v8[1][j][(c16 ^ (j & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                asm volatile("cp.async.commit_group;\n");
            }

            float al0 = smAlpha[r0];
            float al1 = smAlpha[r1];
            if (al0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
            }
            if (al1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
            }
            uint32_t sfb = (tid4 == 0) ? 127u : 0u;

            if (vlo != 0u) {
                uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP8[r0][tid4 * 4]);
                uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP8[r1][tid4 * 4]);
                uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP8[r0][16 + tid4 * 4]);
                uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP8[r1][16 + tid4 * 4]);
                uint32_t sfa = (tid4 == 0) ? (uint32_t)smP_sf[r0][0] : ((tid4 == 1) ? (uint32_t)smP_sf[r1][0] : 0u);
                if (vhi != 0u) {
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
                __syncthreads();
#pragma unroll
                for (int jp = 0; jp < 8; ++jp) {
                    int vc16 = wd * 8 + jp;
                    uint32_t va = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[0][lane][(vc16 ^ (lane & 7)) << 4]));
                    uint32_t u0, u1, u2, u3;
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3) : "r"(va));
                    uint32_t b0_e = __byte_perm(u0, u1, 0x6420u);
                    uint32_t b1_e = __byte_perm(u2, u3, 0x6420u);
                    uint32_t b0_o = __byte_perm(u0, u1, 0x7531u);
                    uint32_t b1_o = __byte_perm(u2, u3, 0x7531u);
                    qfp8_mma_m16n8k32(o[jp * 2], pa0, pa1, pa2, pa3, b0_e, b1_e, sfa, sfb);
                    qfp8_mma_m16n8k32(o[jp * 2 + 1], pa0, pa1, pa2, pa3, b0_o, b1_o, sfa, sfb);
                }
            }
            if (vhi != 0u) {
                uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP8[r0][32 + tid4 * 4]);
                uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP8[r1][32 + tid4 * 4]);
                uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP8[r0][48 + tid4 * 4]);
                uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP8[r1][48 + tid4 * 4]);
                uint32_t sfa = (tid4 == 0) ? (uint32_t)smP_sf[r0][1] : ((tid4 == 1) ? (uint32_t)smP_sf[r1][1] : 0u);
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
#pragma unroll
                for (int jp = 0; jp < 8; ++jp) {
                    int vc16 = wd * 8 + jp;
                    uint32_t va = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_u.v8[1][lane][(vc16 ^ (lane & 7)) << 4]));
                    uint32_t u0, u1, u2, u3;
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3) : "r"(va));
                    uint32_t b0_e = __byte_perm(u0, u1, 0x6420u);
                    uint32_t b1_e = __byte_perm(u2, u3, 0x6420u);
                    uint32_t b0_o = __byte_perm(u0, u1, 0x7531u);
                    uint32_t b1_o = __byte_perm(u2, u3, 0x7531u);
                    qfp8_mma_m16n8k32(o[jp * 2], pa0, pa1, pa2, pa3, b0_e, b1_e, sfa, sfb);
                    qfp8_mma_m16n8k32(o[jp * 2 + 1], pa0, pa1, pa2, pa3, b0_o, b1_o, sfa, sfb);
                }
            }
            __syncthreads();
        }
    }

    int d_base = wd * 128;
    int m0 = r0 >> 3;
    int m1 = r1 >> 3;
    if (m0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)(t_blk + m0) * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
            int d0 = d_base + jp * 16 + tid4 * 4;
            *reinterpret_cast<float4*>(dst0 + d0) = make_float4(
                o[jp * 2][0] * inv0, o[jp * 2 + 1][0] * inv0,
                o[jp * 2][1] * inv0, o[jp * 2 + 1][1] * inv0);
        }
    }
    if (m1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + m1) * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
            int d0 = d_base + jp * 16 + tid4 * 4;
            *reinterpret_cast<float4*>(dst1 + d0) = make_float4(
                o[jp * 2][2] * inv1, o[jp * 2 + 1][2] * inv1,
                o[jp * 2][3] * inv1, o[jp * 2 + 1][3] * inv1);
        }
    }
#endif
}

__global__ __launch_bounds__(512, 1) void cu_qsa_gqa8_fp8_pool16_qg16_vfp8_pipe_dh256_k(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K_mxfp8,
    const uint8_t* __restrict__ K_sf,
    const uint8_t* __restrict__ V_fp8,
    const float* __restrict__ V_sc,
    const int* __restrict__ top_blocks,
    const int* __restrict__ top_n_sel,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, int top_k_blocks, float softcap)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    constexpr int QG = 16;
    constexpr int QR = 128;
    int kh = blockIdx.x;
    int g16 = blockIdx.y;
    int t_blk = g16 * QG;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 7;
    int wd = wid >> 3;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(QG, b_cnt - t_blk);
    int max_end_tok = pos0 + t_blk + ng;
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;

    extern __shared__ uint8_t sm_raw[];
    uint8_t (*smQ)[256] = reinterpret_cast<uint8_t (*)[256]>(sm_raw + 0);
    uint8_t (*smK)[256] = reinterpret_cast<uint8_t (*)[256]>(sm_raw + 32768);
    uint8_t (*smV)[256] = reinterpret_cast<uint8_t (*)[256]>(sm_raw + 40960);
    float (*smS0)[32] = reinterpret_cast<float (*)[32]>(sm_raw + 40960);
    uint8_t (*smP8)[32] = reinterpret_cast<uint8_t (*)[32]>(sm_raw + 57344);
    uint8_t (*smQ_sf)[8] = reinterpret_cast<uint8_t (*)[8]>(sm_raw + 61440);
    uint8_t (*smK_sf)[8] = reinterpret_cast<uint8_t (*)[8]>(sm_raw + 62464);
    uint8_t* smP_sf = sm_raw + 62720;
    float* smM = reinterpret_cast<float*>(sm_raw + 62848);
    float* smL = reinterpret_cast<float*>(sm_raw + 63360);
    float* smAlpha = reinterpret_cast<float*>(sm_raw + 63872);
    int (*sm_tpos)[32] = reinterpret_cast<int (*)[32]>(sm_raw + 64384);
    float (*sm_vsc)[32] = reinterpret_cast<float (*)[32]>(sm_raw + 64640);
    int* sm_nkv = reinterpret_cast<int*>(sm_raw + 64896);
    uint32_t* sm_vneed = reinterpret_cast<uint32_t*>(sm_raw + 64912);

    int bk = lane >> 2;
    int ch_l = lane >> 1;
    int sub8 = lane & 1;
    for (int r = wid; r < QR; r += 16) {
        int m = r >> 3;
        int hl = r & 7;
        uint2* dq = reinterpret_cast<uint2*>(&smQ[r][((ch_l ^ (r & 7)) << 4) + (sub8 << 3)]);
        if (m < ng) {
            const float4* qp = reinterpret_cast<const float4*>(
                Q + (size_t)(t_blk + m) * stride_q + (size_t)(kh * 8 + hl) * 256u + lane * 8);
            float4 q0 = qp[0], q1 = qp[1];
            float am = fmaxf(fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q0.z), fabsf(q0.w))),
                             fmaxf(fmaxf(fabsf(q1.x), fabsf(q1.y)), fmaxf(fabsf(q1.z), fabsf(q1.w))));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t sf;
            float inv_sf;
            qfp8_ue8m0_from_amax(am, sf, inv_sf);
            uint32_t p0 = (uint32_t)qfp8_cvt_e4m3x2(q0.x * inv_sf, q0.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q0.z * inv_sf, q0.w * inv_sf) << 16);
            uint32_t p1 = (uint32_t)qfp8_cvt_e4m3x2(q1.x * inv_sf, q1.y * inv_sf)
                        | ((uint32_t)qfp8_cvt_e4m3x2(q1.z * inv_sf, q1.w * inv_sf) << 16);
            *dq = make_uint2(p0, p1);
            if ((lane & 3) == 0) smQ_sf[r][bk] = sf;
        } else {
            *dq = make_uint2(0u, 0u);
            if ((lane & 3) == 0) smQ_sf[r][bk] = 127u;
        }
    }
    if (tid < QR) {
        smM[tid] = -1e30f;
        smL[tid] = 0.0f;
        smAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    int ucnt = (top_n_sel != nullptr) ? top_n_sel[g16] : -1;
    bool use_sparse = (ucnt > 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = ((pos0 + t_blk) / kpool) * kpool;
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const int* bsrc = (top_blocks != nullptr) ? (top_blocks + (size_t)g16 * (size_t)top_k_blocks) : nullptr;
    int r0 = wm * 16 + gid;
    int r1 = r0 + 8;
    int qr = wm * 16 + (lane & 15);
    int k_sf0 = wd * 16 + gid;
    int k_sf1 = k_sf0 + 8;
    int k_slot = (lane & 17) | ((lane & 6) << 1) | ((lane & 8) >> 2);
    int j_t = tid >> 4;
    int c16_t = tid & 15;

    auto prep_tile = [&](int slot, int phase, int idx_t, int l_end, int l_step) {
        if (tid < 32) {
            int n_kv;
            int ks = -1;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx_t);
                n_kv = nb * kpool;
                int bl = tid / kpool, sb = tid % kpool;
                if (bl < nb) ks = bsrc[idx_t + bl] * kpool + sb;
            } else {
                n_kv = min(32, l_end - idx_t);
                ks = (tid < n_kv) ? (idx_t + tid) : -1;
            }
            sm_tpos[slot][tid] = ks;
            sm_vsc[slot][tid] = (ks >= 0) ? V_sc[(size_t)ks * (size_t)n_head_kv + (size_t)kh] : 0.0f;
            if (tid == 0) sm_nkv[slot] = n_kv;
        }
    };

    auto issue_k = [&](int slot) {
        int n_kv = sm_nkv[slot];
        int ks = (j_t < n_kv) ? sm_tpos[slot][j_t] : -1;
        uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[j_t][(c16_t ^ (j_t & 7)) << 4]));
        if (ks >= 0) {
            const void* sp = K_mxfp8 + ((size_t)ks * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16_t << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
        } else {
            *reinterpret_cast<uint4*>(&smK[j_t][(c16_t ^ (j_t & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 32) {
            int ks_s = (tid < n_kv) ? sm_tpos[slot][tid] : -1;
            uint2 sf2 = (ks_s >= 0) ? *reinterpret_cast<const uint2*>(K_sf + ((size_t)ks_s * (size_t)n_head_kv + (size_t)kh) * 8u) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
            *reinterpret_cast<uint2*>(smK_sf[tid]) = sf2;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_causal = (phase == 1 || !use_sparse);
        if (l_beg >= l_end) continue;
        prep_tile(0, phase, l_beg, l_end, l_step);
        __syncthreads();
        issue_k(0);
        int iter = 0;
        for (int idx = l_beg; idx < l_end; idx += l_step, ++iter) {
            int cur = iter & 1;
            int nxt = cur ^ 1;
            int next_idx = idx + l_step;
            bool has_next = (next_idx < l_end);
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            int n_kv = sm_nkv[cur];
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int qch = kk * 2 + (lane >> 4);
                uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qch ^ (qr & 7)) << 4]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                uint32_t sfa = (tid4 == 0) ? (uint32_t)smQ_sf[r0][kk] : ((tid4 == 1) ? (uint32_t)smQ_sf[r1][kk] : 0u);
                int kch = kk * 2 + ((lane >> 3) & 1);
                int kr = wd * 16 + (lane >> 4) * 8 + (lane & 7);
                uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smK[kr][(kch ^ (kr & 7)) << 4]));
                uint32_t b00, b01, b10, b11;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(kb_addr));
                uint32_t sfb0 = (tid4 == 0) ? (uint32_t)smK_sf[k_sf0][kk] : 0u;
                qfp8_mma_m16n8k32(s0, a0, a1, a2, a3, b00, b01, sfa, sfb0);
                uint32_t sfb1 = (tid4 == 0) ? (uint32_t)smK_sf[k_sf1][kk] : 0u;
                qfp8_mma_m16n8k32(s1, a0, a1, a2, a3, b10, b11, sfa, sfb1);
            }
            int kcol0 = wd * 16 + tid4 * 2;
            smS0[r0][kcol0] = s0[0];
            smS0[r0][kcol0 + 1] = s0[1];
            smS0[r1][kcol0] = s0[2];
            smS0[r1][kcol0 + 1] = s0[3];
            smS0[r0][kcol0 + 8] = s1[0];
            smS0[r0][kcol0 + 9] = s1[1];
            smS0[r1][kcol0 + 8] = s1[2];
            smS0[r1][kcol0 + 9] = s1[3];
            if (tid == 0) *sm_vneed = 0u;
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[cur][lane] : -1;
            float vsc_l = (lane < n_kv) ? sm_vsc[cur][lane] : 0.0f;
            int m_soft = wid;
            int r_base = m_soft * 8;
            if (m_soft < ng) {
                int q_pos = pos0 + t_blk + m_soft;
                bool ok = (ks >= 0) && (!check_causal || ks <= q_pos);
#pragma unroll
                for (int hi = 0; hi < 8; ++hi) {
                    int r = r_base + hi;
                    float sc = ok ? (smS0[r][lane] * scale) : -1e30f;
                    if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                    float sc_l2 = ok ? (sc * log2e) : -1e30f;
                    float row_m = qfp8_warp_max(sc_l2);
                    float old_m = smM[r];
                    float new_m = fmaxf(old_m, row_m);
                    bool need = (row_m > -1e29f) && (row_m >= new_m - 16.0f);
                    if (need) {
                        float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                        bool keep_k = (ok && sc_l2 >= new_m - 16.0f);
                        uint32_t kmask = __ballot_sync(0xffffffffu, keep_k);
                        if (lane == 0 && kmask) atomicOr(sm_vneed, kmask);
                        float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                        float row_l = qfp8_warp_sum(pv);
                        float pv_s = pv * vsc_l;
                        float row_pm = qfp8_warp_max(pv_s);
                        uint8_t psf;
                        float inv_psf;
                        qfp8_ue8m0_from_amax(row_pm, psf, inv_psf);
                        smP8[r][k_slot] = (uint8_t)(qfp8_cvt_e4m3x2(pv_s * inv_psf, 0.0f) & 0xffu);
                        if (lane == 0) {
                            smP_sf[r] = psf;
                            smM[r] = new_m;
                            smL[r] = smL[r] * alpha + row_l;
                            smAlpha[r] = alpha;
                        }
                    } else {
                        smP8[r][lane] = 0u;
                        if (lane == 0) { smP_sf[r] = 127u; smAlpha[r] = 1.0f; }
                    }
                }
            } else {
#pragma unroll
                for (int hi = 0; hi < 8; ++hi) {
                    int r = r_base + hi;
                    smP8[r][lane] = 0u;
                    if (lane == 0) { smP_sf[r] = 127u; smAlpha[r] = 1.0f; }
                }
            }
            if (has_next) prep_tile(nxt, phase, next_idx, l_end, l_step);
            __syncthreads();

            uint32_t vneed = *sm_vneed;
            if (vneed != 0u) {
                int ks_v = (j_t < n_kv && ((vneed >> j_t) & 1u)) ? sm_tpos[cur][j_t] : -1;
                uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&smV[j_t][(c16_t ^ (j_t & 7)) << 4]));
                if (ks_v >= 0) {
                    const void* sp = V_fp8 + ((size_t)ks_v * (size_t)n_head_kv + (size_t)kh) * 256u + (size_t)(c16_t << 4);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp));
                } else {
                    *reinterpret_cast<uint4*>(&smV[j_t][(c16_t ^ (j_t & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
                }
                asm volatile("cp.async.commit_group;\n");
            }
            if (has_next) issue_k(nxt);
            if (vneed == 0u) continue;

            float al0 = smAlpha[r0];
            float al1 = smAlpha[r1];
            if (al0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
            }
            if (al1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
            }
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP8[r0][tid4 * 4]);
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP8[r1][tid4 * 4]);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP8[r0][16 + tid4 * 4]);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP8[r1][16 + tid4 * 4]);
            uint32_t sfa = (tid4 == 0) ? (uint32_t)smP_sf[r0] : ((tid4 == 1) ? (uint32_t)smP_sf[r1] : 0u);
            uint32_t sfb = (tid4 == 0) ? 127u : 0u;
            if (has_next) {
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
#pragma unroll
            for (int jp = 0; jp < 8; ++jp) {
                int vc16 = wd * 8 + jp;
                uint32_t va = static_cast<uint32_t>(__cvta_generic_to_shared(&smV[lane][(vc16 ^ (lane & 7)) << 4]));
                uint32_t u0, u1, u2, u3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3) : "r"(va));
                uint32_t b0_e = __byte_perm(u0, u1, 0x6420u);
                uint32_t b1_e = __byte_perm(u2, u3, 0x6420u);
                uint32_t b0_o = __byte_perm(u0, u1, 0x7531u);
                uint32_t b1_o = __byte_perm(u2, u3, 0x7531u);
                qfp8_mma_m16n8k32(o[jp * 2], pa0, pa1, pa2, pa3, b0_e, b1_e, sfa, sfb);
                qfp8_mma_m16n8k32(o[jp * 2 + 1], pa0, pa1, pa2, pa3, b0_o, b1_o, sfa, sfb);
            }
        }
        __syncthreads();
    }

    int d_base = wd * 128;
    int m0 = r0 >> 3;
    int m1 = r1 >> 3;
    if (m0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)(t_blk + m0) * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
            int d0 = d_base + jp * 16 + tid4 * 4;
            *reinterpret_cast<float4*>(dst0 + d0) = make_float4(
                o[jp * 2][0] * inv0, o[jp * 2 + 1][0] * inv0,
                o[jp * 2][1] * inv0, o[jp * 2 + 1][1] * inv0);
        }
    }
    if (m1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + m1) * stride_q + (size_t)(kh * 8 + gid) * 256u;
#pragma unroll
        for (int jp = 0; jp < 8; ++jp) {
            int d0 = d_base + jp * 16 + tid4 * 4;
            *reinterpret_cast<float4*>(dst1 + d0) = make_float4(
                o[jp * 2][2] * inv1, o[jp * 2 + 1][2] * inv1,
                o[jp * 2][3] * inv1, o[jp * 2 + 1][3] * inv1);
        }
    }
#endif
}

static bool qfp8_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_CUDA_QSA_FP8");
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

struct Qfp8MultiGqa16 { const __half* kc[16]; const __half* vc[16]; const __half* const* d_kc; const __half* const* d_vc; int off[16]; int len[16]; int pos0[16]; };

static __device__ __forceinline__ float qfp8_warp_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int D_LANES>
__global__ void cu_gqa_tree_multi_k(
    const float* __restrict__ q,
    Qfp8MultiGqa16 args,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ out,
    const int* __restrict__ d_kv_pos,
    int n_users, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int use_dpos)
{
    int u = blockIdx.z;
    if (u >= n_users) return;
    int kh = blockIdx.x;
    int ku = args.len[u];
    int uoff = args.off[u];
    int gqa = n_head / n_head_kv;
    int total_q = gqa * ku;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int qi = blockIdx.y * 8 + wid;
    bool active = (kh < n_head_kv && qi < total_q);
    int t = active ? (qi / gqa) : 0;
    int h = active ? (kh * gqa + (qi % gqa)) : 0;
    int pos0 = (use_dpos && d_kv_pos != nullptr) ? d_kv_pos[uoff] : args.pos0[u];
    int end_all = pos0 + ku;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    const __half* kc = args.d_kc ? args.d_kc[u] : args.kc[u];
    const __half* vc = args.d_vc ? args.d_vc[u] : args.vc[u];
    const float LOG2E = 1.4426950408889634f;
    float scale = rsqrtf((float)dh) * (softcap > 0.0f ? 1.0f : LOG2E);
    uint64_t anc = (active && d_tree_anc != nullptr) ? d_tree_anc[t] : ~0ULL;

    float q_reg[D_LANES], o_reg[D_LANES];
#pragma unroll
    for (int i = 0; i < D_LANES; ++i) {
        int d = lane + i * 32;
        q_reg[i] = (active && d < dh) ? (q[((size_t)(uoff + t) * n_head + h) * dh + d] * scale) : 0.0f;
        o_reg[i] = 0.0f;
    }
    constexpr int STRIDE = D_LANES * 32;
    __shared__ __half sm_k[8 * STRIDE];
    __shared__ __half sm_v[8 * STRIDE];
    float m_loc = -1e30f, l_loc = 0.0f;
    for (int s0 = start_all; s0 < end_all; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < end_all) {
            size_t off = ((size_t)s_load * n_head_kv + kh) * dh;
            if constexpr (D_LANES == 8) {
                if (dh == 256) {
                    reinterpret_cast<uint4*>(sm_k + wid * STRIDE)[lane] = reinterpret_cast<const uint4*>(kc + off)[lane];
                    reinterpret_cast<uint4*>(sm_v + wid * STRIDE)[lane] = reinterpret_cast<const uint4*>(vc + off)[lane];
                } else { for (int d = lane; d < dh; d += 32) { sm_k[wid * STRIDE + d] = kc[off + d]; sm_v[wid * STRIDE + d] = vc[off + d]; } }
            } else if constexpr (D_LANES == 4) {
                if (dh == 128) {
                    reinterpret_cast<uint2*>(sm_k + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(kc + off)[lane];
                    reinterpret_cast<uint2*>(sm_v + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(vc + off)[lane];
                } else { for (int d = lane; d < dh; d += 32) { sm_k[wid * STRIDE + d] = kc[off + d]; sm_v[wid * STRIDE + d] = vc[off + d]; } }
            } else {
                for (int d = lane; d < dh; d += 32) { sm_k[wid * STRIDE + d] = kc[off + d]; sm_v[wid * STRIDE + d] = vc[off + d]; }
            }
        }
        __syncthreads();
        if (active) {
            int tile_n = end_all - s0;
            if (tile_n > 8) tile_n = 8;
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s >= pos0 && (((anc >> (uint32_t)(s - pos0)) & 1ULL) == 0ULL)) continue;
                const __half* kp = sm_k + k * STRIDE;
                const __half* vp = sm_v + k * STRIDE;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < D_LANES; ++i) { int d = lane + i * 32; if (d < dh) dot = fmaf(q_reg[i], __half2float(kp[d]), dot); }
                dot = qfp8_warp_sum32(dot);
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                if (dot > m_loc) {
                    float eo = exp2f(m_loc - dot);
                    l_loc = fmaf(l_loc, eo, 1.0f);
                    m_loc = dot;
#pragma unroll
                    for (int i = 0; i < D_LANES; ++i) { int d = lane + i * 32; o_reg[i] = fmaf(o_reg[i], eo, (d < dh) ? __half2float(vp[d]) : 0.0f); }
                } else {
                    float ec = exp2f(dot - m_loc);
                    l_loc += ec;
#pragma unroll
                    for (int i = 0; i < D_LANES; ++i) { int d = lane + i * 32; o_reg[i] = fmaf(ec, (d < dh) ? __half2float(vp[d]) : 0.0f, o_reg[i]); }
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        float inv_l = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
        float* oh = out + ((size_t)(uoff + t) * n_head + h) * dh;
#pragma unroll
        for (int i = 0; i < D_LANES; ++i) { int d = lane + i * 32; if (d < dh) oh[d] = o_reg[i] * inv_l; }
    }
}

static float* g_mgqa_sk_m = nullptr;
static float* g_mgqa_sk_l = nullptr;
static float* g_mgqa_sk_o = nullptr;
static size_t g_mgqa_sk_ml_cap = 0;
static size_t g_mgqa_sk_o_cap = 0;

static bool mgqa_ensure_splitk(cudaStream_t s, size_t need_ml, size_t need_o) {
    if (need_ml <= g_mgqa_sk_ml_cap && need_o <= g_mgqa_sk_o_cap && g_mgqa_sk_m && g_mgqa_sk_l && g_mgqa_sk_o) return true;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return false;
    size_t ml_c = (need_ml > 65536u) ? need_ml : 65536u;
    size_t o_c = (need_o > (65536u * 128u)) ? need_o : (65536u * 128u);
    if (g_mgqa_sk_m) cudaFree(g_mgqa_sk_m);
    if (g_mgqa_sk_l) cudaFree(g_mgqa_sk_l);
    if (g_mgqa_sk_o) cudaFree(g_mgqa_sk_o);
    g_mgqa_sk_m = nullptr; g_mgqa_sk_l = nullptr; g_mgqa_sk_o = nullptr;
    g_mgqa_sk_ml_cap = 0; g_mgqa_sk_o_cap = 0;
    if (cudaMalloc(&g_mgqa_sk_m, ml_c * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_mgqa_sk_l, ml_c * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&g_mgqa_sk_o, o_c * sizeof(float)) != cudaSuccess) {
        if (g_mgqa_sk_m) cudaFree(g_mgqa_sk_m);
        if (g_mgqa_sk_l) cudaFree(g_mgqa_sk_l);
        if (g_mgqa_sk_o) cudaFree(g_mgqa_sk_o);
        g_mgqa_sk_m = nullptr; g_mgqa_sk_l = nullptr; g_mgqa_sk_o = nullptr;
        return false;
    }
    g_mgqa_sk_ml_cap = ml_c;
    g_mgqa_sk_o_cap = o_c;
    return true;
}

template <int D_LANES>
__global__ void cu_gqa_tree_multi_splitk_k(
    const float* __restrict__ q,
    Qfp8MultiGqa16 args,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    const int* __restrict__ d_kv_pos,
    int n_users, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int use_dpos, int n_splits)
{
    int u = blockIdx.z;
    if (u >= n_users) return;
    int kh = blockIdx.x / n_splits;
    int sp = blockIdx.x % n_splits;
    int ku = args.len[u];
    int uoff = args.off[u];
    int gqa = n_head / n_head_kv;
    int total_q = gqa * ku;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int qi = blockIdx.y * 8 + wid;
    bool active = (kh < n_head_kv && qi < total_q);
    int t = active ? (qi / gqa) : 0;
    int h = active ? (kh * gqa + (qi % gqa)) : 0;
    int pos0 = (use_dpos && d_kv_pos != nullptr) ? d_kv_pos[uoff] : args.pos0[u];
    int end_all = pos0 + ku;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int total_len = end_all - start_all;
    int chunk = (total_len + n_splits - 1) / n_splits;
    int s_beg = start_all + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);
    const __half* kc = args.d_kc ? args.d_kc[u] : args.kc[u];
    const __half* vc = args.d_vc ? args.d_vc[u] : args.vc[u];
    const float LOG2E = 1.4426950408889634f;
    float scale = rsqrtf((float)dh) * (softcap > 0.0f ? 1.0f : LOG2E);
    uint64_t anc = (active && d_tree_anc != nullptr) ? d_tree_anc[t] : ~0ULL;

    float q_reg[D_LANES], o_reg[D_LANES];
#pragma unroll
    for (int i = 0; i < D_LANES; ++i) {
        int d = lane + i * 32;
        q_reg[i] = (active && d < dh) ? (q[((size_t)(uoff + t) * n_head + h) * dh + d] * scale) : 0.0f;
        o_reg[i] = 0.0f;
    }
    constexpr int STRIDE = D_LANES * 32;
    __shared__ __half sm_k[8 * STRIDE];
    __shared__ __half sm_v[8 * STRIDE];
    float m_loc = -1e30f, l_loc = 0.0f;
    for (int s0 = s_beg; s0 < s_end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < s_end) {
            size_t off = ((size_t)s_load * n_head_kv + kh) * dh;
            if constexpr (D_LANES == 4) {
                if (dh == 128) {
                    reinterpret_cast<uint2*>(sm_k + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(kc + off)[lane];
                    reinterpret_cast<uint2*>(sm_v + wid * STRIDE)[lane] = reinterpret_cast<const uint2*>(vc + off)[lane];
                } else { for (int d = lane; d < dh; d += 32) { sm_k[wid * STRIDE + d] = kc[off + d]; sm_v[wid * STRIDE + d] = vc[off + d]; } }
            } else {
                for (int d = lane; d < dh; d += 32) { sm_k[wid * STRIDE + d] = kc[off + d]; sm_v[wid * STRIDE + d] = vc[off + d]; }
            }
        }
        __syncthreads();
        if (active) {
            int tile_n = s_end - s0;
            if (tile_n > 8) tile_n = 8;
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s >= pos0 && (((anc >> (uint32_t)(s - pos0)) & 1ULL) == 0ULL)) continue;
                const __half* kp = sm_k + k * STRIDE;
                const __half* vp = sm_v + k * STRIDE;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < D_LANES; ++i) { int d = lane + i * 32; if (d < dh) dot = fmaf(q_reg[i], __half2float(kp[d]), dot); }
                dot = qfp8_warp_sum32(dot);
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                if (dot > m_loc) {
                    float eo = exp2f(m_loc - dot);
                    l_loc = fmaf(l_loc, eo, 1.0f);
                    m_loc = dot;
#pragma unroll
                    for (int i = 0; i < D_LANES; ++i) { int d = lane + i * 32; o_reg[i] = fmaf(o_reg[i], eo, (d < dh) ? __half2float(vp[d]) : 0.0f); }
                } else {
                    float ec = exp2f(dot - m_loc);
                    l_loc += ec;
#pragma unroll
                    for (int i = 0; i < D_LANES; ++i) { int d = lane + i * 32; o_reg[i] = fmaf(ec, (d < dh) ? __half2float(vp[d]) : 0.0f, o_reg[i]); }
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        size_t slot = ((size_t)(uoff + t) * (size_t)n_head + (size_t)h) * (size_t)n_splits + (size_t)sp;
        if (lane == 0) {
            sk_m[slot] = m_loc;
            sk_l[slot] = l_loc;
        }
        float* od = sk_o + slot * (size_t)dh;
#pragma unroll
        for (int i = 0; i < D_LANES; ++i) { int d = lane + i * 32; if (d < dh) od[d] = o_reg[i]; }
    }
}

template <int D_LANES>
__global__ void cu_gqa_tree_multi_reduce_k(
    Qfp8MultiGqa16 args,
    const float* __restrict__ sk_m,
    const float* __restrict__ sk_l,
    const float* __restrict__ sk_o,
    float* __restrict__ out,
    int n_users, int n_head, int dh, int n_splits)
{
    int u = blockIdx.z;
    if (u >= n_users) return;
    int t = blockIdx.y;
    if (t >= args.len[u]) return;
    int h = blockIdx.x;
    if (h >= n_head) return;
    int lane = threadIdx.x & 31;
    int row = args.off[u] + t;
    size_t base = ((size_t)row * (size_t)n_head + (size_t)h) * (size_t)n_splits;
    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float ms = sk_m[base + sp];
        if (ms > m_max) m_max = ms;
    }
    float l_tot = 0.0f;
    float o_acc[D_LANES];
#pragma unroll
    for (int i = 0; i < D_LANES; ++i) o_acc[i] = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float ls = sk_l[base + sp];
        if (ls <= 0.0f) continue;
        float ms = sk_m[base + sp];
        float w = exp2f(ms - m_max);
        l_tot = fmaf(ls, w, l_tot);
        const float* op = sk_o + (base + (size_t)sp) * (size_t)dh;
#pragma unroll
        for (int i = 0; i < D_LANES; ++i) {
            int d = lane + i * 32;
            if (d < dh) o_acc[i] = fmaf(op[d], w, o_acc[i]);
        }
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float* oh = out + ((size_t)row * (size_t)n_head + (size_t)h) * (size_t)dh;
#pragma unroll
    for (int i = 0; i < D_LANES; ++i) {
        int d = lane + i * 32;
        if (d < dh) oh[d] = o_acc[i] * inv_l;
    }
}

}

extern "C" {

int rad_llm_gqa_tree_dpos_multi(
    void* s_v, const float* q, const uint16_t* const* kc_ptrs, const uint16_t* const* vc_ptrs,
    const int* offsets, const int* lengths, const int* pos0_imms, const uint64_t* d_tree_anc,
    float* out, const int* d_kv_pos, int n_users, int max_ku, int n_head, int n_head_kv,
    int dh, int swa_window, float softcap, int use_dpos)
{
    bool dp = (n_users < 0); int nu = dp ? -n_users : n_users;
    if (nu < 1 || nu > 256 || max_ku <= 0 || dh <= 0 || dh > 256 || n_head_kv <= 0) return 1;
    int ny = ((n_head / n_head_kv) * max_ku + 7) / 8;
    cudaStream_t s = (cudaStream_t)s_v;
    int total_b = 0;
    for (int u = 0; u < nu; ++u) { int e = offsets[u] + lengths[u]; if (e > total_b) total_b = e; }
    int n_splits = 1;
    if (use_dpos != 2 && nu <= 16 && dh <= 128 && swa_window >= 256) {
        int want_sp = (nu <= 4) ? 16 : 8;
        size_t need_ml = (size_t)total_b * (size_t)n_head * (size_t)want_sp;
        size_t need_o = need_ml * (size_t)dh;
        if (mgqa_ensure_splitk(s, need_ml, need_o)) n_splits = want_sp;
    }
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        Qfp8MultiGqa16 args{};
        if (dp) {
            args.d_kc = reinterpret_cast<const __half* const*>(kc_ptrs) + u0;
            args.d_vc = reinterpret_cast<const __half* const*>(vc_ptrs) + u0;
        }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) { args.kc[i] = reinterpret_cast<const __half*>(kc_ptrs[u]); args.vc[i] = reinterpret_cast<const __half*>(vc_ptrs[u]); }
            args.off[i] = offsets[u]; args.len[i] = lengths[u]; args.pos0[i] = pos0_imms ? pos0_imms[u] : 0;
        }
        if (n_splits > 1) {
            if (dh <= 64) {
                cu_gqa_tree_multi_splitk_k<2><<<dim3(n_head_kv * n_splits, ny, cnt), dim3(256), 0, s>>>(q, args, d_tree_anc, g_mgqa_sk_m, g_mgqa_sk_l, g_mgqa_sk_o, d_kv_pos, cnt, n_head, n_head_kv, dh, swa_window, softcap, use_dpos, n_splits);
                cu_gqa_tree_multi_reduce_k<2><<<dim3(n_head, max_ku, cnt), dim3(32), 0, s>>>(args, g_mgqa_sk_m, g_mgqa_sk_l, g_mgqa_sk_o, out, cnt, n_head, dh, n_splits);
            } else {
                cu_gqa_tree_multi_splitk_k<4><<<dim3(n_head_kv * n_splits, ny, cnt), dim3(256), 0, s>>>(q, args, d_tree_anc, g_mgqa_sk_m, g_mgqa_sk_l, g_mgqa_sk_o, d_kv_pos, cnt, n_head, n_head_kv, dh, swa_window, softcap, use_dpos, n_splits);
                cu_gqa_tree_multi_reduce_k<4><<<dim3(n_head, max_ku, cnt), dim3(32), 0, s>>>(args, g_mgqa_sk_m, g_mgqa_sk_l, g_mgqa_sk_o, out, cnt, n_head, dh, n_splits);
            }
        } else {
            if (dh <= 64) cu_gqa_tree_multi_k<2><<<dim3(n_head_kv, ny, cnt), dim3(256), 0, s>>>(q, args, d_tree_anc, out, d_kv_pos, cnt, n_head, n_head_kv, dh, swa_window, softcap, use_dpos);
            else if (dh <= 128) cu_gqa_tree_multi_k<4><<<dim3(n_head_kv, ny, cnt), dim3(256), 0, s>>>(q, args, d_tree_anc, out, d_kv_pos, cnt, n_head, n_head_kv, dh, swa_window, softcap, use_dpos);
            else cu_gqa_tree_multi_k<8><<<dim3(n_head_kv, ny, cnt), dim3(256), 0, s>>>(q, args, d_tree_anc, out, d_kv_pos, cnt, n_head, n_head_kv, dh, swa_window, softcap, use_dpos);
        }
    }
    return 0;
}

void rad_llm_qsa_kmx_invalidate(const void* kc) {
    if (kc == nullptr) {
        for (auto& kv : g_qfp8_kmx) kv.second.valid_n = 0;
        for (auto& kv : g_qfp8_vmx) kv.second.valid_n = 0;
        return;
    }
    auto it = g_qfp8_kmx.find(reinterpret_cast<const __half*>(kc));
    if (it != g_qfp8_kmx.end()) it->second.valid_n = 0;
    auto itv = g_qfp8_vmx.find(reinterpret_cast<const __half*>(kc));
    if (itv != g_qfp8_vmx.end()) itv->second.valid_n = 0;
}

int rad_cuda_qsa_gqa8_fp8_dh256(
    void* s_v, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel,
    uint32_t* grp_union, int* grp_union_cnt,
    float* out, const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv,
    int max_ctx, int kpool, int top_k_blocks, float softcap, int is_tree)
{
    if (!qfp8_enabled() || n_head_kv <= 0 || n_head != n_head_kv * 8 || b < 32 || (32 % kpool) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int n_grps = (b + 7) / 8;
    const uint32_t* u_ptr = nullptr;
    const int* ucnt_ptr = nullptr;
    if (top_blocks != nullptr && n_sel != nullptr && grp_union != nullptr && grp_union_cnt != nullptr && top_k_blocks <= 512) {
        cu_qsa_group_union8_sorted_k<<<dim3(n_grps), dim3(256), 0, s>>>(
            top_blocks, n_sel, grp_union, grp_union_cnt, b, top_k_blocks);
        u_ptr = grp_union;
        ucnt_ptr = grp_union_cnt;
    }
    const uint8_t* k8 = nullptr;
    const uint8_t* ksf = nullptr;
    if (!is_tree && d_pos0 == nullptr) {
        (void)qfp8_prepare_kmx(s, kc, pos0_imm, b, n_head_kv, max_ctx, &k8, &ksf);
    }
    cu_qsa_gqa8_fp8_dh256_k<<<dim3(n_head_kv, n_grps), dim3(256), 0, s>>>(
        q, kc, k8, ksf, vc, d_tree_anc, u_ptr, ucnt_ptr, out,
        d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
    return 0;
}

int rad_cuda_qsa_gqa8_fp8_qg4_dh256(
    void* s_v, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel,
    uint32_t* grp_union, int* grp_union_cnt,
    float* out, const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv,
    int max_ctx, int kpool, int top_k_blocks, float softcap, int is_tree)
{
    if (!qfp8_enabled() || n_head_kv <= 0 || n_head != n_head_kv * 8 || b < 32 || (32 % kpool) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int n_grps = (b + 3) / 4;
    const uint32_t* u_ptr = nullptr;
    const int* ucnt_ptr = nullptr;
    if (top_blocks != nullptr && n_sel != nullptr && grp_union != nullptr && grp_union_cnt != nullptr && top_k_blocks <= 512) {
        cu_qsa_group_union4_sorted_k<<<dim3(n_grps), dim3(256), 0, s>>>(
            top_blocks, n_sel, grp_union, grp_union_cnt, b, top_k_blocks);
        u_ptr = grp_union;
        ucnt_ptr = grp_union_cnt;
    }
    const uint8_t* k8 = nullptr;
    const uint8_t* ksf = nullptr;
    const uint8_t* v8 = nullptr;
    const float* vsc = nullptr;
    if (!is_tree && d_pos0 == nullptr) {
        (void)qfp8_prepare_kmx(s, kc, pos0_imm, b, n_head_kv, max_ctx, &k8, &ksf);
        (void)qfp8_prepare_vmx(s, vc, pos0_imm, b, n_head_kv, max_ctx, &v8, &vsc);
    }
    if (k8 != nullptr && ksf != nullptr && v8 != nullptr && vsc != nullptr) {
        cu_qsa_gqa8_fp8_qg4_vfp8_pipe_dh256_k<<<dim3(n_head_kv, n_grps), dim3(256), 0, s>>>(
            q, k8, ksf, v8, vsc, d_tree_anc, u_ptr, ucnt_ptr, out,
            d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
    } else {
        cu_qsa_gqa8_fp8_qg4_dh256_k<<<dim3(n_head_kv, n_grps), dim3(256), 0, s>>>(
            q, kc, k8, ksf, vc, d_tree_anc, u_ptr, ucnt_ptr, out,
            d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
    }
    return 0;
}

int rad_cuda_qsa_gqa8_fp8_pool16_dh256(
    void* s_v, const float* q, const __half* kc, const __half* vc,
    const int* top_blocks, const int* top_n_sel,
    float* out, int pos0_imm, int b, int n_head, int n_head_kv,
    int max_ctx, int kpool, int top_k_blocks, float softcap)
{
    if (!qfp8_enabled() || n_head_kv <= 0 || n_head != n_head_kv * 8 || b < 32 || (32 % kpool) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    const uint8_t* k8 = nullptr;
    const uint8_t* ksf = nullptr;
    const uint8_t* v8 = nullptr;
    const float* vsc = nullptr;
    (void)qfp8_prepare_kmx(s, kc, pos0_imm, b, n_head_kv, max_ctx, &k8, &ksf);
    (void)qfp8_prepare_vmx(s, vc, pos0_imm, b, n_head_kv, max_ctx, &v8, &vsc);
    if (k8 == nullptr || ksf == nullptr || v8 == nullptr || vsc == nullptr) return 1;
    static int qg16_ok = -1;
    if (qg16_ok < 0) {
        const char* ev = getenv("RAD_QSA_QG16");
        if (ev && ev[0] == '1') {
            cudaError_t err = cudaFuncSetAttribute(
                cu_qsa_gqa8_fp8_pool16_qg16_vfp8_pipe_dh256_k,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                65536);
            qg16_ok = (err == cudaSuccess) ? 1 : 0;
        } else {
            qg16_ok = 0;
        }
    }
    if (qg16_ok == 1 && b >= 128) {
        int n_grps16 = (b + 15) / 16;
        cu_qsa_gqa8_fp8_pool16_qg16_vfp8_pipe_dh256_k<<<dim3(n_head_kv, n_grps16), dim3(512), 65536, s>>>(
            q, k8, ksf, v8, vsc, top_blocks, top_n_sel, out,
            pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap);
        return 0;
    }
    int n_grps8 = (b + 7) / 8;
    static int kv64_ok = -1;
    if (kv64_ok < 0) {
        const char* ev = getenv("RAD_QSA_KV64");
        kv64_ok = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (kv64_ok == 1 && (64 % kpool) == 0) {
        cu_qsa_gqa8_fp8_pool16_kv64_vfp8_pipe_dh256_k<<<dim3(n_head_kv, n_grps8), dim3(256), 0, s>>>(
            q, k8, ksf, v8, vsc, top_blocks, top_n_sel, out,
            pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap);
        return 0;
    }
    cu_qsa_gqa8_fp8_pool16_vfp8_pipe_dh256_k<<<dim3(n_head_kv, n_grps8), dim3(256), 0, s>>>(
        q, k8, ksf, v8, vsc, top_blocks, top_n_sel, out,
        pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap);
    return 0;
}

int rad_cuda_qsa_gqa8_fp8_qg2_dh256(
    void* s_v, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, const uint32_t* grp_union, const int* grp_union_cnt,
    float* out, const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv,
    int max_ctx, int kpool, float softcap, int is_tree)
{
    if (!qfp8_enabled() || n_head_kv <= 0 || n_head != n_head_kv * 8 || b < 32 || (32 % kpool) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int n_grps = (b + 1) / 2;
    const uint8_t* k8 = nullptr;
    const uint8_t* ksf = nullptr;
    const uint8_t* v8 = nullptr;
    const float* vsc = nullptr;
    if (!is_tree && d_pos0 == nullptr) {
        (void)qfp8_prepare_kmx(s, kc, pos0_imm, b, n_head_kv, max_ctx, &k8, &ksf);
        (void)qfp8_prepare_vmx(s, vc, pos0_imm, b, n_head_kv, max_ctx, &v8, &vsc);
    }
    if (k8 != nullptr && ksf != nullptr && v8 != nullptr && vsc != nullptr) {
        cu_qsa_gqa8_fp8_qg2_vfp8_pipe_dh256_k<<<dim3(n_head_kv, n_grps), dim3(128), 0, s>>>(
            q, k8, ksf, v8, vsc, d_tree_anc, grp_union, grp_union_cnt, out,
            d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
    } else if (v8 != nullptr && vsc != nullptr) {
        cu_qsa_gqa8_fp8_qg2_dh256_k<true><<<dim3(n_head_kv, n_grps), dim3(128), 0, s>>>(
            q, kc, k8, ksf, vc, v8, vsc, d_tree_anc, grp_union, grp_union_cnt, out,
            d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
    } else {
        cu_qsa_gqa8_fp8_qg2_dh256_k<false><<<dim3(n_head_kv, n_grps), dim3(128), 0, s>>>(
            q, kc, k8, ksf, vc, nullptr, nullptr, d_tree_anc, grp_union, grp_union_cnt, out,
            d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
    }
    return 0;
}

struct CuPleCommitMulti16 {
    float* conv[16];
    int off[16];
    int acc[16];
};

__global__ void cu_ple_conv_commit_multi_k(
    const float* __restrict__ gv_normed, const int* __restrict__ d_path,
    CuPleCommitMulti16 args, int hc_dim, int hist, int n_users)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int u = blockIdx.y;
    if (c >= hc_dim || u >= n_users) return;
    int n_acc = args.acc[u];
    if (n_acc <= 0) return;
    const float* gv = gv_normed + (size_t)args.off[u] * (size_t)hc_dim;
    float* cs = args.conv[u];
    float ns[16];
    for (int h = 0; h < hist; ++h) {
        int pos = n_acc + h - hist;
        ns[h] = (pos >= 0) ? gv[(size_t)d_path[pos] * (size_t)hc_dim + c]
                           : cs[(size_t)(hist + pos) * (size_t)hc_dim + c];
    }
    for (int h = 0; h < hist; ++h) cs[(size_t)h * (size_t)hc_dim + c] = ns[h];
}

int rad_llm_ple_conv_commit_multi(
    void* s_v, const float* gv_normed, const int* d_path,
    float* const* conv_ptrs, const int* offs, const int* accs,
    int hc_dim, int hist, int n_users)
{
    if (n_users <= 0 || n_users > 256 || hist <= 0 || hist > 16 || hc_dim <= 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    for (int u0 = 0; u0 < n_users; u0 += 16) {
        int cnt = (n_users - u0 > 16) ? 16 : (n_users - u0);
        CuPleCommitMulti16 args{};
        for (int i = 0; i < cnt; ++i) { int u = u0 + i; args.conv[i] = conv_ptrs[u]; args.off[i] = offs[u]; args.acc[i] = accs[u]; }
        cu_ple_conv_commit_multi_k<<<dim3((hc_dim + 255) / 256, cnt), dim3(256), 0, s>>>(
            gv_normed, d_path, args, hc_dim, hist, cnt);
    }
    return 0;
}

struct CuPleTreeMulti16 { const float* conv[16]; const float* const* d_conv; int off[16]; int len[16]; };

__global__ void cu_ple_conv_add_tree_multi_k(
    const float* __restrict__ gv, const float* __restrict__ gv_normed,
    const float* __restrict__ conv_w, CuPleTreeMulti16 args, const int* __restrict__ d_parent,
    float* __restrict__ streams, int hc_dim, int kern, int dil, int n_users)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, u = blockIdx.z;
    if (c >= hc_dim || u >= n_users || t >= args.len[u]) return;
    int hist = (kern - 1) * dil, taps[8], cur = t;
    taps[kern - 1] = cur;
    for (int step = 1; step <= hist; ++step) {
        cur = (cur >= 0) ? d_parent[cur] : (cur - 1);
        if ((step % dil) == 0) taps[kern - 1 - (step / dil)] = cur;
    }
    const float* cs = args.d_conv ? args.d_conv[u] : args.conv[u];
    const float* cw = conv_w + (size_t)c * (size_t)kern;
    size_t off_e = (size_t)args.off[u] * (size_t)hc_dim;
    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        int nid = taps[k];
        float v = (nid >= 0) ? gv_normed[off_e + (size_t)nid * (size_t)hc_dim + c]
                             : ((hist + nid >= 0 && hist + nid < hist) ? cs[(size_t)(hist + nid) * (size_t)hc_dim + c] : 0.0f);
        acc = fmaf(v, cw[k], acc);
    }
    size_t idx = off_e + (size_t)t * (size_t)hc_dim + c;
    streams[idx] += gv[idx] + acc / (1.0f + expf(-acc));
}

int rad_llm_ple_conv_add_tree_multi(
    void* s_v, const float* gv, const float* gv_normed, const float* conv_w,
    const float* const* conv_ptrs, const int* offs, const int* lens, const int* d_parent,
    float* streams, int hc_dim, int kern, int dil, int n_users, int max_ku)
{
    bool dp = (n_users < 0); int nu = dp ? -n_users : n_users;
    if (nu < 1 || nu > 256 || max_ku <= 0 || kern <= 0 || kern > 8 || hc_dim <= 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        CuPleTreeMulti16 args{};
        if (dp) args.d_conv = conv_ptrs + u0;
        for (int i = 0; i < cnt; ++i) { int u = u0 + i; if (!dp) args.conv[i] = conv_ptrs[u]; args.off[i] = offs[u]; args.len[i] = lens[u]; }
        cu_ple_conv_add_tree_multi_k<<<dim3((hc_dim + 255) / 256, max_ku, cnt), dim3(256), 0, s>>>(
            gv, gv_normed, conv_w, args, d_parent, streams, hc_dim, kern, dil, cnt);
    }
    return 0;
}

struct CuQsaPrepKMulti16 { uint16_t* kr[16]; uint16_t* kp[16]; uint16_t* const* d_kr; uint16_t* const* d_kp; int off[16]; int len[16]; };

__global__ void cu_qsa_prep_k_multi_k(
    const float* __restrict__ k_raw_in, const float* __restrict__ k_norm_w,
    CuQsaPrepKMulti16 args, const int* __restrict__ d_pos, const int* __restrict__ d_kv_pos,
    int n_users, int idx_dim, int kpool, int rope_dim, int max_ctx, float rope_theta, float eps, int neox, float norm_offset)
{
    int u = blockIdx.x, lane = threadIdx.x;
    if (u >= n_users) return;
    int ku = args.len[u], off = args.off[u], pool_cap = (max_ctx + kpool - 1) / kpool + 16;
    __half* k_raw = reinterpret_cast<__half*>(args.d_kr ? args.d_kr[u] : args.kr[u]);
    int8_t* kp_q = reinterpret_cast<int8_t*>(args.d_kp ? args.d_kp[u] : args.kp[u]);
    float* kp_s = reinterpret_cast<float*>(kp_q + (size_t)pool_cap * (size_t)idx_dim);
    __shared__ float sm_v[128];
    float log_th = logf(rope_theta), inv_kp = 1.0f / (float)kpool;
    for (int lt = 0; lt < ku; ++lt) {
        int t = off + lt, kv_pos = d_kv_pos[t];
        if (kv_pos < 0 || kv_pos >= max_ctx) continue;
        const float* kin = k_raw_in + (size_t)t * (size_t)idx_dim;
        __half* kdst = k_raw + (size_t)(kv_pos & 4095) * (size_t)idx_dim;
        for (int d = lane; d < idx_dim; d += 32) kdst[d] = __float2half(kin[d]);
        if (((kv_pos + 1) % kpool) == 0) {
            __syncwarp();
            int blk = kv_pos / kpool, base_kv = blk * kpool, p0 = max(0, d_pos[t] - (kpool - 1));
            float sq = 0.0f;
            for (int d = lane; d < idx_dim; d += 32) {
                float acc = kin[d];
                for (int m = 0; m < kpool - 1; ++m) acc += __half2float(k_raw[(size_t)((base_kv + m) & 4095) * (size_t)idx_dim + d]);
                float v = acc * inv_kp; sm_v[d] = v; sq = fmaf(v, v, sq);
            }
            sq = qfp8_warp_sum32(sq);
            if (k_norm_w != nullptr) {
                float inv = rsqrtf(sq / (float)idx_dim + eps);
                for (int d = lane; d < idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
                __syncwarp();
            }
            int half_r = rope_dim >> 1, half_dh = idx_dim >> 1;
            float inv_d = -2.0f / (float)(neox == 2 ? idx_dim : rope_dim);
            for (int i = lane; i < half_r; i += 32) {
                float s_v, c_v; sincosf((float)p0 * __expf(log_th * ((float)i * inv_d)), &s_v, &c_v);
                int i0 = (neox == 2) ? i : (neox ? i : (2 * i));
                int i1 = (neox == 2) ? (i + half_dh) : (neox ? (i + half_r) : (2 * i + 1));
                float x0 = sm_v[i0], x1 = sm_v[i1];
                sm_v[i0] = x0 * c_v - x1 * s_v; sm_v[i1] = x0 * s_v + x1 * c_v;
            }
            __syncwarp();
            float am = 0.0f;
            for (int d = lane; d < idx_dim; d += 32) am = fmaxf(am, fabsf(sm_v[d]));
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            float so = (am > 1e-12f) ? (am / 127.0f) : 0.0f, is = (am > 1e-12f) ? (127.0f / am) : 0.0f;
            int8_t* dq = kp_q + (size_t)blk * (size_t)idx_dim;
            for (int d = lane; d < idx_dim; d += 32) {
                int qv = __float2int_rn(sm_v[d] * is);
                dq[d] = (int8_t)(qv > 127 ? 127 : (qv < -127 ? -127 : qv));
            }
            if (lane == 0) kp_s[blk] = so;
        }
    }
}

int rad_llm_qsa_prep_k_multi(
    void* s_v, const float* k_raw_in, const float* k_norm_w,
    uint16_t* const* kr_ptrs, uint16_t* const* kp_ptrs, const int* offs, const int* lens,
    const int* d_pos, const int* d_kv_pos, int n_users, int idx_dim, int kpool,
    int rope_dim, int max_ctx, float rope_theta, float eps, int neox, float norm_offset)
{
    bool dp = (n_users < 0); int nu = dp ? -n_users : n_users;
    if (nu < 1 || nu > 256 || idx_dim != 128 || kpool < 2 || kpool > 16) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        CuQsaPrepKMulti16 args{};
        if (dp) { args.d_kr = kr_ptrs + u0; args.d_kp = kp_ptrs + u0; }
        for (int i = 0; i < cnt; ++i) { int u = u0 + i; if (!dp) { args.kr[i] = kr_ptrs[u]; args.kp[i] = kp_ptrs[u]; } args.off[i] = offs[u]; args.len[i] = lens[u]; }
        cu_qsa_prep_k_multi_k<<<dim3(cnt), dim3(32), 0, s>>>(
            k_raw_in, k_norm_w, args, d_pos, d_kv_pos, cnt, idx_dim, kpool, rope_dim, max_ctx, rope_theta, eps, neox, norm_offset);
    }
    return 0;
}

int rad_llm_multi_dev_ptrs_supported() { return 1; }
int rad_llm_gemm_q4_f32_try(void*, const uint8_t*, const float*, float*, int, int, int) { return 1; }
int rad_llm_gemm_q8_f32_try(void*, const uint8_t*, const float*, float*, int, int, int) { return 1; }
int rad_llm_tq_store_kv_multi_dev(void*, const float*, const float*, uint32_t* const*, uint32_t* const*, const int*, const int*, const int*, int, int, int, int, int) { return 1; }
int rad_llm_gqa_batch_tq_dpos_multi(void*, const float*, const uint32_t* const*, const uint32_t* const*, const int*, const int*, const int*, const uint64_t*, float*, const int*, int, int, int, int, int, int, float, int, int) { return 1; }
int rad_llm_qsa_prep_k_multi_caps(void*, const float*, const float*, uint16_t* const*, uint16_t* const*, const int*, const int*, const uint64_t*, const int*, const int*, int, int, int, int, float, float, int, float) { return 1; }
void rad_llm_moe_defer_reduce(const float*, int) {}
int rad_llm_moe_gu_act_grouped_sh_q4_0(void*, const uint8_t*, const uint8_t*, const void*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int, const uint8_t*, const uint8_t*, void*, int) { return 1; }
int rad_llm_moe_dn_grouped_sh_q4_0(void*, const uint8_t*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, const uint8_t*, const void*, float*, int) { return 1; }
int rad_llm_lm_head_screen_sample_multi(void*, const uint8_t*, int, const void*, int, int, float, const int*, const float*, const int*, const float*, const float*, const uint64_t*, int, int*) { return 1; }

}
