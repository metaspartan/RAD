#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <unordered_map>

namespace {

struct __align__(8) q8_1_blk_mx {
    float d;
    float s;
    int8_t q[32];
};

struct LtWeightEntry {
    uint8_t* w;
    uint8_t* sf;
    int is_fp4;
    int n;
    int k;
};

struct LtAlgoEntry {
    cublasLtMatmulAlgo_t algo;
    int valid;
};

struct LtPlanEntry {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t lA;
    cublasLtMatrixLayout_t lB;
    cublasLtMatrixLayout_t lC;
};

static constexpr float kLtGwFp4 = 16.0f;
static constexpr float kLtGxFp4 = 2.0f;
static constexpr float kLtAlphaFp4 = 1.0f / (kLtGwFp4 * kLtGxFp4);

static cublasLtHandle_t g_lt_h = nullptr;
static void* g_lt_ws = nullptr;
static constexpr size_t kLtWsBytes = 32ULL << 20;
static std::unordered_map<const uint8_t*, LtWeightEntry> g_mx_w_cache;
static std::unordered_map<const uint8_t*, LtWeightEntry> g_mx_w4_cache;
static std::unordered_map<const uint8_t*, LtWeightEntry> g_hc_mx_wd_cache;
static std::unordered_map<const uint8_t*, __half*> g_hc_mx_winj_cache;
static std::unordered_map<const uint8_t*, LtWeightEntry> g_hc_mx_wu_cache;
static uint8_t* g_hc_ring_x8 = nullptr; static size_t g_hc_ring_x8_cap = 0;
static uint8_t* g_hc_ring_x4 = nullptr; static size_t g_hc_ring_x4_cap = 0;
static uint8_t* g_hc_ring_xsf = nullptr; static size_t g_hc_ring_xsf_cap = 0;
static uint8_t* g_hc_ring_xsfl = nullptr; static size_t g_hc_ring_xsfl_cap = 0;
static uint8_t* g_hc_ring_y16 = nullptr; static size_t g_hc_ring_y16_cap = 0;
static uint8_t* g_hc_ring_lr8 = nullptr; static size_t g_hc_ring_lr8_cap = 0;
static uint8_t* g_hc_ring_lrsf = nullptr; static size_t g_hc_ring_lrsf_cap = 0;
static std::unordered_map<uint64_t, LtAlgoEntry> g_lt_algo_cache;
static std::unordered_map<uint64_t, LtPlanEntry> g_lt_plan_cache;
static size_t g_mx_w_bytes = 0; static bool g_mx_w_full = false;

static uint8_t* g_mx_x8 = nullptr; static size_t g_mx_x8_cap = 0;
static uint8_t* g_mx_sx8 = nullptr; static size_t g_mx_sx8_cap = 0;
static const void* g_mx_x8_tag = nullptr; static int g_mx_x8_k = 0; static int g_mx_x8_b = 0;
static const float* g_mx_lazy_f32 = nullptr; static const void* g_mx_lazy_xq = nullptr; static int g_mx_lazy_k = 0; static int g_mx_lazy_b = 0;
static const float* g_mx_pre_f32 = nullptr; static int g_mx_pre_k = 0; static int g_mx_pre_b = 0;
static std::unordered_map<const float*, __half*> g_lt_f16w_cache;
static const void* g_mx_nvfp4_allow[512] = {};
static int g_mx_nvfp4_allow_n = 0;

static bool mx_small_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_MXFP8_SMALL");
        cached = (ev && ev[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool mx_q8_nvfp4_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_NVFP4_GDN_INTERIOR");
        cached = (ev && ev[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static float* g_mx_sh_gate = nullptr;
static size_t g_mx_sh_gate_cap = 0;
static const float* g_mx_sh_gate_norm = nullptr;
static const float* g_mx_sh_gate_w = nullptr;
static int g_mx_sh_gate_b = 0;

static bool mx_router_for_b(int b) {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_MXFP8_ROUTER");
        cached = (ev && ev[0] == '1') ? 1 : ((ev && ev[0] == '0') ? 0 : 2);
    }
    return (cached == 1) || (cached == 2 && b >= 1024);
}

static bool mx_ptr_has128(const void* const* arr, int n, const void* p) {
    if (!p) return false;
    for (int i = 0; i < n; ++i) if (arr[i] == p) return true;
    return false;
}

static uint8_t* g_mx_x4 = nullptr; static size_t g_mx_x4_cap = 0;
static uint8_t* g_mx_sx4 = nullptr; static size_t g_mx_sx4_cap = 0;
static uint8_t* g_mx_ypad = nullptr; static size_t g_mx_ypad_cap = 0;
static const void* g_mx_x4_tag = nullptr; static int g_mx_x4_k = 0; static int g_mx_x4_b = 0;

static const void* g_lt_bf16_allow[16] = {};
static int g_lt_bf16_allow_n = 0;
static const void* g_lt_bf16_live[16] = {};
static int g_lt_bf16_live_n = 0;
static const void* g_lt_moe_allow[8] = {};
static int g_lt_moe_allow_n = 0;
static const void* g_lt_moe_live_dst = nullptr;
static const __half* g_lt_moe_live_slots = nullptr;
static int g_lt_moe_live_topk = 0;
static const void* g_lt_gdn_conv_allow[8] = {};
static int g_lt_gdn_conv_allow_n = 0;
static const void* g_lt_gdn_conv_dst = nullptr;
static const void* g_lt_gdn_conv_raw = nullptr;
static const float* g_lt_gdn_conv_w = nullptr;
static float* g_lt_gdn_conv_st = nullptr;
static int g_lt_gdn_conv_dim = 0;
static int g_lt_gdn_conv_b = 0;
static int g_lt_bf16_suppress = 0;
static const void* g_lt_qgate_src = nullptr;
static const float* g_lt_qgate_q = nullptr;
static const float* g_lt_qgate_g = nullptr;
static int g_lt_qgate_nh = 0;
static int g_lt_qgate_dh = 0;
static int g_lt_qgate_b = 0;

static bool lt_bf16_out_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_CUDA_LT_BF16");
        cached = (ev && ev[0] == '0') ? 0 : 1;
    }
    return cached != 0 && !g_lt_bf16_suppress;
}

static bool lt_ptr_has(const void* const* arr, int n, const void* p) {
    if (!p) return false;
    for (int i = 0; i < n; ++i) if (arr[i] == p) return true;
    return false;
}

static void lt_ptr_add(const void** arr, int& n, const void* p) {
    if (!p || lt_ptr_has(arr, n, p)) return;
    if (n < 16) arr[n++] = p;
}

static int lt_ptr_del(const void** arr, int& n, const void* p) {
    if (!p) { n = 0; return 0; }
    for (int i = 0; i < n; ++i) {
        if (arr[i] == p) {
            arr[i] = arr[--n];
            return 1;
        }
    }
    return 0;
}

static int mx_sm_major() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            cached = maj;
        } else {
            cached = 0;
        }
    }
    return cached;
}

static bool mx_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_CUDA_MXFP8");
        if (ev && ev[0]) cached = (ev[0] == '0') ? 0 : 1;
        else cached = (mx_sm_major() >= 12) ? 1 : 0;
    }
    return cached != 0;
}

static bool mx_use_q4_fp4() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_CUDA_LT_Q4_FP4");
        cached = (ev && ev[0] == '1') ? 1 : 0;
    }
    return cached != 0;
}

static bool mx_is_integrated() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0, ig = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&ig, cudaDevAttrIntegrated, dev) == cudaSuccess) {
            cached = ig ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached != 0;
}

static uint8_t* mx_grow_u8(uint8_t*& ptr, size_t& cap, size_t need, size_t min_alloc) {
    if (need <= cap) return ptr;
    size_t alloc = need > min_alloc ? need : min_alloc;
    if (ptr) (void)cudaFree(ptr);
    if (cudaMalloc(&ptr, alloc) == cudaSuccess) {
        cap = alloc;
        return ptr;
    }
    ptr = nullptr;
    cap = 0;
    return nullptr;
}

static bool lt_ensure_handle() {
    if (!g_lt_h) {
        if (cublasLtCreate(&g_lt_h) != CUBLAS_STATUS_SUCCESS) {
            g_lt_h = nullptr;
            return false;
        }
    }
    if (!g_lt_ws) {
        if (cudaMalloc(&g_lt_ws, kLtWsBytes) != cudaSuccess) {
            g_lt_ws = nullptr;
            return false;
        }
    }
    return true;
}

static __device__ __forceinline__ size_t lt_sf_swizzle_idx(int row, int col_sf, int k_sf_pad) {
    int r_tile = row >> 7;
    int r_in = row & 127;
    int c_tile = col_sf >> 2;
    int c_in = col_sf & 3;
    int r_grp = r_in & 31;
    int r_sub = r_in >> 5;
    int n_c_tiles = k_sf_pad >> 2;
    return (size_t)(r_tile * n_c_tiles + c_tile) * 512u + (size_t)r_grp * 16u + (size_t)r_sub * 4u + (size_t)c_in;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
static __device__ __forceinline__ uint16_t lt_cvt_e4m3x2(float a, float b) {
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ uint32_t lt_e4m3x2_to_f16x2(uint16_t u) {
    uint32_t r;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(u));
    return r;
}

static __device__ __forceinline__ uint8_t lt_cvt_e2m1x2(float a, float b) {
    uint32_t r;
    asm volatile("{\n.reg .b8 t;\ncvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\ncvt.u32.u8 %0, t;\n}" : "=r"(r) : "f"(a), "f"(b));
    return (uint8_t)(r & 0xffu);
}

static __device__ __forceinline__ uint8_t lt_cvt_ue4m3(float v) {
    uint32_t r;
    asm volatile("{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, %1, %1;\ncvt.u32.u16 %0, t;\n}" : "=r"(r) : "f"(v));
    uint8_t b = (uint8_t)(r & 0x7fu);
    return (b == 0x7fu) ? 0x7eu : b;
}

static __device__ __forceinline__ float lt_e4m3_to_f32(uint8_t b) {
    int exp = (b >> 3) & 0x0f;
    int mant = b & 0x07;
    if (exp == 15 && mant == 7) return 0.0f;
    if (exp == 0) return (float)mant * (1.0f / 512.0f);
    return (1.0f + (float)mant * 0.125f) * ldexpf(1.0f, exp - 7);
}

static __device__ __forceinline__ void lt_ue8m0_from_amax(float amax, uint8_t& sf, float& inv_sf) {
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
#endif

__global__ void cu_q8_0_to_mxfp8_swz_k(
    const uint8_t* __restrict__ W,
    uint8_t* __restrict__ W_fp8,
    uint8_t* __restrict__ W_sf,
    int n, int k, int k_sf_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int row = blockIdx.x;
    if (row >= n) return;
    int nblk = k >> 5;
    size_t row_bytes = (size_t)nblk * 34u;
    const uint8_t* rsrc = W + (size_t)row * row_bytes;
    uint16_t* dst2 = reinterpret_cast<uint16_t*>(W_fp8 + (size_t)row * (size_t)k);
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const uint8_t* bp = rsrc + (size_t)bi * 34u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        int imax = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            int a = (int)qs[j];
            if (a < 0) a = -a;
            if (a > imax) imax = a;
        }
        uint8_t sf;
        float inv_sf;
        lt_ue8m0_from_amax(fabsf(d) * (float)imax, sf, inv_sf);
        W_sf[(k_sf_pad > 0) ? lt_sf_swizzle_idx(row, bi, k_sf_pad) : ((size_t)row * (size_t)nblk + (size_t)bi)] = sf;
        float sc = d * inv_sf;
        uint16_t* o2 = dst2 + (size_t)bi * 16u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            o2[j] = lt_cvt_e4m3x2((float)qs[j * 2] * sc, (float)qs[j * 2 + 1] * sc);
        }
    }
#endif
}

__global__ void cu_q4_soa_to_mxfp8_swz_k(
    const uint8_t* __restrict__ W,
    uint8_t* __restrict__ W_fp8,
    uint8_t* __restrict__ W_sf,
    int n, int k, int k_sf_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int row = blockIdx.x;
    if (row >= n) return;
    int nblk = k >> 5;
    size_t row_bytes = (size_t)nblk * 18u;
    const uint8_t* rsrc = W + (size_t)row * row_bytes;
    const __half* scales = reinterpret_cast<const __half*>(rsrc + (size_t)nblk * 16u);
    uint16_t* dst2 = reinterpret_cast<uint16_t*>(W_fp8 + (size_t)row * (size_t)k);
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        float d = __half2float(scales[bi]);
        const uint8_t* qp = rsrc + (size_t)bi * 16u;
        uint8_t sf;
        float inv_sf;
        lt_ue8m0_from_amax(fabsf(d) * 8.0f, sf, inv_sf);
        W_sf[(k_sf_pad > 0) ? lt_sf_swizzle_idx(row, bi, k_sf_pad) : ((size_t)row * (size_t)nblk + (size_t)bi)] = sf;
        float sc = d * inv_sf;
        uint16_t* o2 = dst2 + (size_t)bi * 16u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t b0 = qp[j * 2];
            uint8_t b1 = qp[j * 2 + 1];
            float v0 = (float)((int)(b0 & 15u) - 8) * sc;
            float v1 = (float)((int)(b1 & 15u) - 8) * sc;
            float v2 = (float)((int)(b0 >> 4) - 8) * sc;
            float v3 = (float)((int)(b1 >> 4) - 8) * sc;
            o2[j] = lt_cvt_e4m3x2(v0, v1);
            o2[8 + j] = lt_cvt_e4m3x2(v2, v3);
        }
    }
#endif
}

__global__ void cu_q4_soa_to_nvfp4_swz_k(
    const uint8_t* __restrict__ W,
    uint8_t* __restrict__ W_fp4,
    uint8_t* __restrict__ W_sf,
    int n, int k, int k_sf_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int row = blockIdx.x;
    if (row >= n) return;
    int nblk = k >> 5;
    size_t row_bytes = (size_t)nblk * 18u;
    const uint8_t* rsrc = W + (size_t)row * row_bytes;
    const __half* scales = reinterpret_cast<const __half*>(rsrc + (size_t)nblk * 16u);
    uint8_t* dst = W_fp4 + (size_t)row * (size_t)(k >> 1);
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        float d = __half2float(scales[bi]);
        float ad = fabsf(d);
        const uint8_t* qp = rsrc + (size_t)bi * 16u;
        int imax0 = 0, imax1 = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t b = qp[j];
            int q0 = (int)(b & 15u) - 8;
            int q1 = (int)(b >> 4) - 8;
            int a0 = q0 < 0 ? -q0 : q0;
            int a1 = q1 < 0 ? -q1 : q1;
            if (a0 > imax0) imax0 = a0;
            if (a1 > imax1) imax1 = a1;
        }
        uint8_t sb0 = lt_cvt_ue4m3(ad * (float)imax0 * (kLtGwFp4 / 6.0f));
        uint8_t sb1 = lt_cvt_ue4m3(ad * (float)imax1 * (kLtGwFp4 / 6.0f));
        float sf0 = lt_e4m3_to_f32(sb0);
        float sf1 = lt_e4m3_to_f32(sb1);
        float sc0 = (sf0 > 0.0f) ? (d * kLtGwFp4 / sf0) : 0.0f;
        float sc1 = (sf1 > 0.0f) ? (d * kLtGwFp4 / sf1) : 0.0f;
        W_sf[(k_sf_pad > 0) ? lt_sf_swizzle_idx(row, bi * 2, k_sf_pad) : ((size_t)row * (size_t)(nblk * 2) + (size_t)(bi * 2))] = sb0;
        W_sf[(k_sf_pad > 0) ? lt_sf_swizzle_idx(row, bi * 2 + 1, k_sf_pad) : ((size_t)row * (size_t)(nblk * 2) + (size_t)(bi * 2 + 1))] = sb1;
        uint8_t* o = dst + (size_t)bi * 16u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t b0 = qp[j * 2];
            uint8_t b1 = qp[j * 2 + 1];
            float v0 = (float)((int)(b0 & 15u) - 8) * sc0;
            float v1 = (float)((int)(b1 & 15u) - 8) * sc0;
            float v2 = (float)((int)(b0 >> 4) - 8) * sc1;
            float v3 = (float)((int)(b1 >> 4) - 8) * sc1;
            o[j] = lt_cvt_e2m1x2(v0, v1);
            o[8 + j] = lt_cvt_e2m1x2(v2, v3);
        }
    }
#endif
}

__global__ void cu_q8_1_to_mxfp8_swz_k(
    const q8_1_blk_mx* __restrict__ Xq,
    uint8_t* __restrict__ X_fp8,
    uint8_t* __restrict__ X_sf,
    int k, int b_cnt, int k_sf_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int bi = blockIdx.x * 4 + wid;
    int tok = blockIdx.y;
    int nblk = k >> 5;
    if (bi >= nblk || tok >= b_cnt) return;
    const q8_1_blk_mx& blk = Xq[(size_t)tok * (size_t)nblk + (size_t)bi];
    float v = (float)blk.q[lane] * blk.d;
    float am = fabsf(v);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
    uint8_t sf;
    float inv_sf;
    lt_ue8m0_from_amax(am, sf, inv_sf);
    if (lane == 0) X_sf[lt_sf_swizzle_idx(tok, bi, k_sf_pad)] = sf;
    float vs = v * inv_sf;
    float vs_hi = __shfl_down_sync(0xffffffffu, vs, 1);
    uint16_t p0 = lt_cvt_e4m3x2(vs, vs_hi);
    uint16_t p1 = __shfl_down_sync(0xffffffffu, p0, 2);
    if ((lane & 3) == 0) {
        uint32_t* o4 = reinterpret_cast<uint32_t*>(X_fp8 + (size_t)tok * (size_t)k + (size_t)bi * 32u);
        o4[lane >> 2] = (uint32_t)p0 | ((uint32_t)p1 << 16);
    }
#endif
}

__global__ void cu_f32_to_mxfp8_swz_k(
    const float* __restrict__ X,
    uint8_t* __restrict__ X_fp8,
    uint8_t* __restrict__ X_sf,
    int k, int b_cnt, int k_sf_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int bi = blockIdx.x * 4 + wid;
    int tok = blockIdx.y;
    int nblk = k >> 5;
    if (bi >= nblk || tok >= b_cnt) return;
    float v = X[(size_t)tok * (size_t)k + (size_t)bi * 32u + (size_t)lane];
    float am = fabsf(v);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
    uint8_t sf;
    float inv_sf;
    lt_ue8m0_from_amax(am, sf, inv_sf);
    if (lane == 0) X_sf[lt_sf_swizzle_idx(tok, bi, k_sf_pad)] = sf;
    float vs = v * inv_sf;
    float vs_hi = __shfl_down_sync(0xffffffffu, vs, 1);
    uint16_t p0 = lt_cvt_e4m3x2(vs, vs_hi);
    uint16_t p1 = __shfl_down_sync(0xffffffffu, p0, 2);
    if ((lane & 3) == 0) {
        uint32_t* o4 = reinterpret_cast<uint32_t*>(X_fp8 + (size_t)tok * (size_t)k + (size_t)bi * 32u);
        o4[lane >> 2] = (uint32_t)p0 | ((uint32_t)p1 << 16);
    }
#endif
}

__global__ void cu_f32_to_nvfp4_swz_k(
    const float* __restrict__ X,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_sf,
    int k, int b_cnt, int k_sf_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int tok = blockIdx.x;
    if (tok >= b_cnt) return;
    int tid = threadIdx.x, hw = tid >> 4, sub = tid & 15;
    int nblk16 = k >> 4;
    const float* xrow = X + (size_t)tok * (size_t)k;
    uint2* q2 = reinterpret_cast<uint2*>(X_fp4 + (size_t)tok * (size_t)(k >> 1));
    for (int bi = hw; bi < nblk16; bi += 16) {
        float v = xrow[bi * 16 + sub];
        float am = fabsf(v);
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        uint8_t sb = lt_cvt_ue4m3(fminf(am * (kLtGxFp4 / 6.0f), 448.0f));
        float sf = lt_e4m3_to_f32(sb);
        float inv = (sf > 0.0f) ? (kLtGxFp4 / sf) : 0.0f;
        float vs = v * inv;
        float vs_hi = __shfl_down_sync(0xffffffffu, vs, 1);
        uint32_t b2 = (uint32_t)lt_cvt_e2m1x2(vs, vs_hi);
        uint32_t b2_2 = __shfl_down_sync(0xffffffffu, b2, 2);
        uint32_t b2_4 = __shfl_down_sync(0xffffffffu, b2, 4);
        uint32_t b2_6 = __shfl_down_sync(0xffffffffu, b2, 6);
        uint32_t w32 = b2 | (b2_2 << 8) | (b2_4 << 16) | (b2_6 << 24);
        uint32_t w32_hi = __shfl_down_sync(0xffffffffu, w32, 8);
        if (sub == 0) {
            q2[bi] = make_uint2(w32, w32_hi);
            X_sf[lt_sf_swizzle_idx(tok, bi, k_sf_pad)] = sb;
        }
    }
#endif
}

__global__ void cu_q8_0_to_nvfp4_swz_k(
    const uint8_t* __restrict__ W,
    uint8_t* __restrict__ W_fp4,
    uint8_t* __restrict__ W_sf,
    int n, int k, int k_sf_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int row = blockIdx.x;
    if (row >= n) return;
    int nblk = k >> 5;
    size_t row_bytes = (size_t)nblk * 34u;
    const uint8_t* rsrc = W + (size_t)row * row_bytes;
    uint8_t* dst = W_fp4 + (size_t)row * (size_t)(k >> 1);
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const uint8_t* bp = rsrc + (size_t)bi * 34u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        float ad = fabsf(d);
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        int imax0 = 0, imax1 = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int a0 = (int)qs[j]; if (a0 < 0) a0 = -a0;
            int a1 = (int)qs[16 + j]; if (a1 < 0) a1 = -a1;
            if (a0 > imax0) imax0 = a0;
            if (a1 > imax1) imax1 = a1;
        }
        uint8_t sb0 = lt_cvt_ue4m3(fminf(ad * (float)imax0 * (kLtGwFp4 / 6.0f), 448.0f));
        uint8_t sb1 = lt_cvt_ue4m3(fminf(ad * (float)imax1 * (kLtGwFp4 / 6.0f), 448.0f));
        float sf0 = lt_e4m3_to_f32(sb0);
        float sf1 = lt_e4m3_to_f32(sb1);
        float sc0 = (sf0 > 0.0f) ? (d * kLtGwFp4 / sf0) : 0.0f;
        float sc1 = (sf1 > 0.0f) ? (d * kLtGwFp4 / sf1) : 0.0f;
        W_sf[(k_sf_pad > 0) ? lt_sf_swizzle_idx(row, bi * 2, k_sf_pad) : ((size_t)row * (size_t)(nblk * 2) + (size_t)(bi * 2))] = sb0;
        W_sf[(k_sf_pad > 0) ? lt_sf_swizzle_idx(row, bi * 2 + 1, k_sf_pad) : ((size_t)row * (size_t)(nblk * 2) + (size_t)(bi * 2 + 1))] = sb1;
        uint8_t* o = dst + (size_t)bi * 16u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o[j] = lt_cvt_e2m1x2((float)qs[j * 2] * sc0, (float)qs[j * 2 + 1] * sc0);
            o[8 + j] = lt_cvt_e2m1x2((float)qs[16 + j * 2] * sc1, (float)qs[16 + j * 2 + 1] * sc1);
        }
    }
#endif
}

__global__ void cu_f32_pair_to_mxfp8_swz_k(
    const float* __restrict__ wa, const float* __restrict__ wb,
    uint8_t* __restrict__ W_fp8, uint8_t* __restrict__ W_sf,
    int n_a, int n_b, int k, int k_sf_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int row = blockIdx.x;
    if (row >= n_a + n_b) return;
    const float* rsrc = (row < n_a) ? (wa + (size_t)row * (size_t)k) : (wb + (size_t)(row - n_a) * (size_t)k);
    uint16_t* dst2 = reinterpret_cast<uint16_t*>(W_fp8 + (size_t)row * (size_t)k);
    int nblk = k >> 5;
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const float4* src4 = reinterpret_cast<const float4*>(rsrc + (size_t)bi * 32u);
        float4 v[8];
        float am = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = src4[j];
            am = fmaxf(am, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
        }
        uint8_t sf; float inv_sf;
        lt_ue8m0_from_amax(am, sf, inv_sf);
        W_sf[(k_sf_pad > 0) ? lt_sf_swizzle_idx(row, bi, k_sf_pad) : ((size_t)row * (size_t)nblk + (size_t)bi)] = sf;
        uint16_t* o2 = dst2 + (size_t)bi * 16u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o2[j * 2] = lt_cvt_e4m3x2(v[j].x * inv_sf, v[j].y * inv_sf);
            o2[j * 2 + 1] = lt_cvt_e4m3x2(v[j].z * inv_sf, v[j].w * inv_sf);
        }
    }
#endif
}

__global__ void cu_split_pair_f32_k(
    const float* __restrict__ src, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int b_cnt)
{
    int n_tot4 = (n_a + n_b) >> 2;
    int na4 = n_a >> 2;
    int nb4 = n_b >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)b_cnt * (size_t)n_tot4;
    if (idx >= tot) return;
    int t = (int)(idx / (size_t)n_tot4);
    int c4 = (int)(idx - (size_t)t * (size_t)n_tot4);
    float4 v = reinterpret_cast<const float4*>(src)[idx];
    if (c4 < na4) reinterpret_cast<float4*>(ya)[(size_t)t * (size_t)na4 + (size_t)c4] = v;
    else reinterpret_cast<float4*>(yb)[(size_t)t * (size_t)nb4 + (size_t)(c4 - na4)] = v;
}

__global__ void cu_mxfp8_to_nvfp4_swz_k(
    const uint8_t* __restrict__ X_fp8, const uint8_t* __restrict__ X8_sf,
    uint8_t* __restrict__ X_fp4, uint8_t* __restrict__ X4_sf,
    int k, int b_cnt, int k_sf8_pad, int k_sf4_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int tok = blockIdx.x;
    if (tok >= b_cnt) return;
    int tid = threadIdx.x;
    int nblk16 = k >> 4;
    const uint4* xrow16 = reinterpret_cast<const uint4*>(X_fp8 + (size_t)tok * (size_t)k);
    uint2* q2 = reinterpret_cast<uint2*>(X_fp4 + (size_t)tok * (size_t)(k >> 1));
    for (int bi = tid; bi < nblk16; bi += blockDim.x) {
        float sc8 = __uint_as_float((uint32_t)X8_sf[lt_sf_swizzle_idx(tok, bi >> 1, k_sf8_pad)] << 23);
        uint4 u4 = xrow16[bi];
        uint32_t ws[4] = {u4.x, u4.y, u4.z, u4.w};
        float4 fv[4];
        float am = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t h0 = lt_e4m3x2_to_f16x2((uint16_t)(ws[j] & 0xffffu));
            uint32_t h1 = lt_e4m3x2_to_f16x2((uint16_t)(ws[j] >> 16));
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            fv[j] = make_float4(f0.x * sc8, f0.y * sc8, f1.x * sc8, f1.y * sc8);
            am = fmaxf(am, fmaxf(fmaxf(fabsf(fv[j].x), fabsf(fv[j].y)), fmaxf(fabsf(fv[j].z), fabsf(fv[j].w))));
        }
        uint8_t sb = lt_cvt_ue4m3(fminf(am * (kLtGxFp4 / 6.0f), 448.0f));
        float sf = lt_e4m3_to_f32(sb);
        float inv = (sf > 0.0f) ? (kLtGxFp4 / sf) : 0.0f;
        uint32_t w0 = (uint32_t)lt_cvt_e2m1x2(fv[0].x * inv, fv[0].y * inv)
                    | ((uint32_t)lt_cvt_e2m1x2(fv[0].z * inv, fv[0].w * inv) << 8)
                    | ((uint32_t)lt_cvt_e2m1x2(fv[1].x * inv, fv[1].y * inv) << 16)
                    | ((uint32_t)lt_cvt_e2m1x2(fv[1].z * inv, fv[1].w * inv) << 24);
        uint32_t w1 = (uint32_t)lt_cvt_e2m1x2(fv[2].x * inv, fv[2].y * inv)
                    | ((uint32_t)lt_cvt_e2m1x2(fv[2].z * inv, fv[2].w * inv) << 8)
                    | ((uint32_t)lt_cvt_e2m1x2(fv[3].x * inv, fv[3].y * inv) << 16)
                    | ((uint32_t)lt_cvt_e2m1x2(fv[3].z * inv, fv[3].w * inv) << 24);
        q2[bi] = make_uint2(w0, w1);
        X4_sf[lt_sf_swizzle_idx(tok, bi, k_sf4_pad)] = sb;
    }
#endif
}

__global__ void cu_q8_1_to_nvfp4_swz_k(
    const q8_1_blk_mx* __restrict__ Xq,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_sf,
    int k, int b_cnt, int k_sf_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int tok = blockIdx.x;
    if (tok >= b_cnt) return;
    int nblk = k >> 5;
    const q8_1_blk_mx* xrow = Xq + (size_t)tok * (size_t)nblk;
    uint8_t* dst = X_fp4 + (size_t)tok * (size_t)(k >> 1);
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const q8_1_blk_mx& blk = xrow[bi];
        float d = blk.d;
        float ad = fabsf(d);
        int imax0 = 0, imax1 = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int a0 = (int)blk.q[j];
            int a1 = (int)blk.q[16 + j];
            if (a0 < 0) a0 = -a0;
            if (a1 < 0) a1 = -a1;
            if (a0 > imax0) imax0 = a0;
            if (a1 > imax1) imax1 = a1;
        }
        uint8_t sb0 = lt_cvt_ue4m3(ad * (float)imax0 * (kLtGxFp4 / 6.0f));
        uint8_t sb1 = lt_cvt_ue4m3(ad * (float)imax1 * (kLtGxFp4 / 6.0f));
        float sf0 = lt_e4m3_to_f32(sb0);
        float sf1 = lt_e4m3_to_f32(sb1);
        float sc0 = (sf0 > 0.0f) ? (d * kLtGxFp4 / sf0) : 0.0f;
        float sc1 = (sf1 > 0.0f) ? (d * kLtGxFp4 / sf1) : 0.0f;
        X_sf[lt_sf_swizzle_idx(tok, bi * 2, k_sf_pad)] = sb0;
        X_sf[lt_sf_swizzle_idx(tok, bi * 2 + 1, k_sf_pad)] = sb1;
        uint8_t* o = dst + (size_t)bi * 16u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o[j] = lt_cvt_e2m1x2((float)blk.q[j * 2] * sc0, (float)blk.q[j * 2 + 1] * sc0);
            o[8 + j] = lt_cvt_e2m1x2((float)blk.q[16 + j * 2] * sc1, (float)blk.q[16 + j * 2 + 1] * sc1);
        }
    }
#endif
}

static bool get_lt_w(cudaStream_t s, const uint8_t* w, int n, int k, bool is_q8, int b, LtWeightEntry& out) {
    bool use_fp4 = ((!is_q8) && mx_use_q4_fp4()) || (is_q8 && b >= 2048 && mx_q8_nvfp4_enabled() && mx_ptr_has128(g_mx_nvfp4_allow, g_mx_nvfp4_allow_n, w));
    auto& cache = use_fp4 ? g_mx_w4_cache : g_mx_w_cache;
    auto it = cache.find(w);
    if (it != cache.end()) {
        out = it->second;
        return true;
    }
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) {
        return false;
    }
    int n_pad = (n + 127) & ~127;
    int k_sf = use_fp4 ? (k >> 4) : (k >> 5);
    int k_sf_pad = (k_sf + 3) & ~3;
    size_t w_bytes = use_fp4 ? ((size_t)n * (size_t)(k >> 1)) : ((size_t)n * (size_t)k);
    size_t sf_bytes = (size_t)n_pad * (size_t)k_sf_pad;
    size_t free_b = 0, tot_b = 0;
    bool mem_ok = (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess);
    size_t cap = mem_ok ? (tot_b / 4u) : (16ULL << 30);
    if (cap > (16ULL << 30)) cap = (16ULL << 30);
    if (cap < (4ULL << 30)) cap = (4ULL << 30);
    bool room_ok = mx_is_integrated() || !mem_ok || free_b >= w_bytes + sf_bytes + (2048ULL << 20);
    if (g_mx_w_bytes + w_bytes + sf_bytes > cap || !room_ok) { g_mx_w_full = true; return false; }
    uint8_t* wf = nullptr; uint8_t* sf = nullptr;
    if (cudaMalloc(&wf, w_bytes) != cudaSuccess) { g_mx_w_full = true; return false; }
    if (cudaMalloc(&sf, sf_bytes) != cudaSuccess) { cudaFree(wf); g_mx_w_full = true; return false; }
    cudaMemsetAsync(sf, use_fp4 ? 0x00 : 127, sf_bytes, s);
    if (is_q8 && use_fp4) {
        cu_q8_0_to_nvfp4_swz_k<<<n, 128, 0, s>>>(w, wf, sf, n, k, k_sf_pad);
    } else if (is_q8) {
        cu_q8_0_to_mxfp8_swz_k<<<n, 128, 0, s>>>(w, wf, sf, n, k, k_sf_pad);
    } else if (use_fp4) {
        cu_q4_soa_to_nvfp4_swz_k<<<n, 128, 0, s>>>(w, wf, sf, n, k, k_sf_pad);
    } else {
        cu_q4_soa_to_mxfp8_swz_k<<<n, 128, 0, s>>>(w, wf, sf, n, k, k_sf_pad);
    }
    out = LtWeightEntry{wf, sf, use_fp4 ? 1 : 0, n, k};
    cache[w] = out;
    g_mx_w_bytes += w_bytes + sf_bytes;
    return true;
}

static int run_lt_gemm(
    cudaStream_t s, const void* w_ptr, const void* sw_ptr,
    const void* x_ptr, const void* sx_ptr, void* y_ptr,
    int n, int k, int b, bool is_fp4, bool out_bf16)
{
    if (!lt_ensure_handle()) return 1;
    uint64_t pkey = ((uint64_t)(is_fp4 ? 1 : 0) << 62) | ((uint64_t)(out_bf16 ? 1 : 0) << 61)
        | ((uint64_t)(n & 0xfffff) << 40) | ((uint64_t)(k & 0xfffff) << 20) | (uint64_t)(b & 0xfffff);
    auto pit = g_lt_plan_cache.find(pkey);
    LtPlanEntry plan;
    if (pit != g_lt_plan_cache.end()) {
        plan = pit->second;
    } else {
        if (g_lt_plan_cache.size() >= 256) {
            for (auto& kv : g_lt_plan_cache) {
                cublasLtMatrixLayoutDestroy(kv.second.lA); cublasLtMatrixLayoutDestroy(kv.second.lB);
                cublasLtMatrixLayoutDestroy(kv.second.lC); cublasLtMatmulDescDestroy(kv.second.desc);
            }
            g_lt_plan_cache.clear();
        }
        if (cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return 1;
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t sm = is_fp4 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        cudaDataType_t in_dt = is_fp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
        cudaDataType_t out_dt = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
        cublasLtMatrixLayoutCreate(&plan.lA, in_dt, k, n, k);
        cublasLtMatrixLayoutCreate(&plan.lB, in_dt, k, b, k);
        cublasLtMatrixLayoutCreate(&plan.lC, out_dt, n, b, n);
        g_lt_plan_cache[pkey] = plan;
    }
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw_ptr, sizeof(sw_ptr));
    cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx_ptr, sizeof(sx_ptr));

    int b_key = (b >= 1024) ? 4096 : ((b >= 256) ? 512 : 128);
    uint64_t key = ((uint64_t)(is_fp4 ? 1 : 0) << 62) | ((uint64_t)(out_bf16 ? 1 : 0) << 61)
        | ((uint64_t)(n & 0xfffff) << 40) | ((uint64_t)(k & 0xfffff) << 20) | (uint64_t)(b_key & 0xfffff);
    auto it = g_lt_algo_cache.find(key);
    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    if (it != g_lt_algo_cache.end()) {
        if (!it->second.valid) return 1;
        algo = it->second.algo;
        have_algo = true;
    } else {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_b = kLtWsBytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_b, sizeof(ws_b));
        cublasLtMatmulHeuristicResult_t res[4];
        int ret = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(g_lt_h, plan.desc, plan.lA, plan.lB, plan.lC, plan.lC, pref, 4, res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs == CUBLAS_STATUS_SUCCESS && ret > 0) {
            int best_idx = 0;
            if (ret > 1 && b >= 1024) {
                float alpha_t = is_fp4 ? kLtAlphaFp4 : 1.0f, beta_t = 0.0f, best_ms = 1e30f;
                cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                for (int a = 0; a < ret; ++a) {
                    if (cublasLtMatmul(g_lt_h, plan.desc, &alpha_t, w_ptr, plan.lA, x_ptr, plan.lB, &beta_t, y_ptr, plan.lC, y_ptr, plan.lC, &res[a].algo, g_lt_ws, kLtWsBytes, s) != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(e0, s);
                    cublasLtMatmul(g_lt_h, plan.desc, &alpha_t, w_ptr, plan.lA, x_ptr, plan.lB, &beta_t, y_ptr, plan.lC, y_ptr, plan.lC, &res[a].algo, g_lt_ws, kLtWsBytes, s);
                    cudaEventRecord(e1, s); cudaEventSynchronize(e1);
                    float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                    if (ms < best_ms) { best_ms = ms; best_idx = a; }
                }
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            algo = res[best_idx].algo;
            have_algo = true;
            g_lt_algo_cache[key] = LtAlgoEntry{algo, 1};
        } else {
            g_lt_algo_cache[key] = LtAlgoEntry{{}, 0};
        }
    }
    if (!have_algo) return 1;
    float alpha = is_fp4 ? kLtAlphaFp4 : 1.0f, beta = 0.0f;
    return (cublasLtMatmul(g_lt_h, plan.desc, &alpha, w_ptr, plan.lA, x_ptr, plan.lB, &beta, y_ptr, plan.lC, y_ptr, plan.lC, &algo, g_lt_ws, kLtWsBytes, s) == CUBLAS_STATUS_SUCCESS) ? 0 : 1;
}

__global__ void cu_gdn_conv_silu_d4_bf16_k(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    void* __restrict__ qkv_out, int conv_dim, int b_cnt, int out_bf16)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * 16;
    if (c >= conv_dim || t0 >= b_cnt) return;
    float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
    size_t cd = (size_t)conv_dim;
    size_t cu = (size_t)c;
    float v0 = (t0 >= 3) ? __bfloat162float(qkv[(size_t)(t0 - 3) * cd + cu]) : conv_state[(size_t)t0 * cd + cu];
    float v1 = (t0 >= 2) ? __bfloat162float(qkv[(size_t)(t0 - 2) * cd + cu]) : conv_state[(size_t)(t0 + 1) * cd + cu];
    float v2 = (t0 >= 1) ? __bfloat162float(qkv[(size_t)(t0 - 1) * cd + cu]) : conv_state[(size_t)(t0 + 2) * cd + cu];
    int tend = min(t0 + 16, b_cnt);
    if (out_bf16) {
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(qkv_out);
        for (int t = t0; t < tend; ++t) {
            float v3 = __bfloat162float(qkv[(size_t)t * cd + cu]);
            float acc = fmaf(v0, w4.x, fmaf(v1, w4.y, fmaf(v2, w4.z, v3 * w4.w)));
            ob[(size_t)t * cd + cu] = __float2bfloat16(acc / (1.0f + __expf(-acc)));
            v0 = v1; v1 = v2; v2 = v3;
        }
    } else {
        float* of = reinterpret_cast<float*>(qkv_out);
        for (int t = t0; t < tend; ++t) {
            float v3 = __bfloat162float(qkv[(size_t)t * cd + cu]);
            float acc = fmaf(v0, w4.x, fmaf(v1, w4.y, fmaf(v2, w4.z, v3 * w4.w)));
            of[(size_t)t * cd + cu] = acc / (1.0f + __expf(-acc));
            v0 = v1; v1 = v2; v2 = v3;
        }
    }
}

__global__ void cu_gdn_conv_state_upd_bf16_k(
    const __nv_bfloat16* __restrict__ qkv, float* __restrict__ conv_state, int conv_dim, int d_conv, int b_cnt)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    int hist = d_conv - 1;
    float tmp[8];
    for (int tap = 0; tap < hist; ++tap) {
        int st = b_cnt - hist + tap;
        tmp[tap] = (st < 0)
            ? conv_state[(size_t)(st + hist) * (size_t)conv_dim + (size_t)c]
            : __bfloat162float(qkv[(size_t)st * (size_t)conv_dim + (size_t)c]);
    }
    for (int tap = 0; tap < hist; ++tap) {
        conv_state[(size_t)tap * (size_t)conv_dim + (size_t)c] = tmp[tap];
    }
}

__global__ void cu_gdn_conv_silu_d4_bf16_tile_k(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ qkv_tile, int conv_dim, int t_start, int cur_b)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int lt0 = blockIdx.y * 16;
    if (c >= conv_dim || lt0 >= cur_b) return;
    float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
    size_t cd = (size_t)conv_dim;
    size_t cu = (size_t)c;
    int g0 = t_start + lt0;
    float v0 = (g0 >= 3) ? __bfloat162float(qkv[(size_t)(g0 - 3) * cd + cu]) : conv_state[(size_t)g0 * cd + cu];
    float v1 = (g0 >= 2) ? __bfloat162float(qkv[(size_t)(g0 - 2) * cd + cu]) : conv_state[(size_t)(g0 + 1) * cd + cu];
    float v2 = (g0 >= 1) ? __bfloat162float(qkv[(size_t)(g0 - 1) * cd + cu]) : conv_state[(size_t)(g0 + 2) * cd + cu];
    int lt_end = min(lt0 + 16, cur_b);
    for (int lt = lt0; lt < lt_end; ++lt) {
        float v3 = __bfloat162float(qkv[(size_t)(t_start + lt) * cd + cu]);
        float acc = fmaf(v0, w4.x, fmaf(v1, w4.y, fmaf(v2, w4.z, v3 * w4.w)));
        qkv_tile[(size_t)lt * cd + cu] = __float2bfloat16(acc / (1.0f + __expf(-acc)));
        v0 = v1; v1 = v2; v2 = v3;
    }
}

__global__ void cu_gdn_norm_gate_bf16z_tile_k(
    const float* __restrict__ out_tile, float* __restrict__ out_f32_dst,
    const __nv_bfloat16* __restrict__ z, const float* __restrict__ ssm_norm,
    uint8_t* __restrict__ X_fp8, uint8_t* __restrict__ X_sf, int k_sf_pad,
    int n_v_heads, int head_dim, int t_start, int cur_b, float eps, int write_f32)
{
    int hv = blockIdx.x * 4 + (threadIdx.x >> 5), lt = blockIdx.y, lane = threadIdx.x & 31;
    if (hv >= n_v_heads || lt >= cur_b) return;
    int tg = t_start + lt;
    size_t lbase = ((size_t)lt * (size_t)n_v_heads + (size_t)hv) * (size_t)head_dim;
    size_t gbase = ((size_t)tg * (size_t)n_v_heads + (size_t)hv) * (size_t)head_dim;
    float4 yv = reinterpret_cast<const float4*>(out_tile + lbase)[lane];
    uint2 z2 = reinterpret_cast<const uint2*>(z + gbase)[lane];
    float2 zf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&z2.x));
    float2 zf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&z2.y));
    float4 wv = reinterpret_cast<const float4*>(ssm_norm)[lane];
    float ss = yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    float inv = rsqrtf(ss / (float)head_dim + fabsf(eps));
    float m0 = (eps < 0.0f) ? 1.0f : zf0.x, m1 = (eps < 0.0f) ? 1.0f : zf0.y;
    float m2 = (eps < 0.0f) ? 1.0f : zf1.x, m3 = (eps < 0.0f) ? 1.0f : zf1.y;
    float4 res = make_float4(
        yv.x * inv * wv.x * (m0 / (1.0f + __expf(-zf0.x))),
        yv.y * inv * wv.y * (m1 / (1.0f + __expf(-zf0.y))),
        yv.z * inv * wv.z * (m2 / (1.0f + __expf(-zf1.x))),
        yv.w * inv * wv.w * (m3 / (1.0f + __expf(-zf1.y))));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    if (X_fp8 != nullptr) {
        float am = fmaxf(fmaxf(fabsf(res.x), fabsf(res.y)), fmaxf(fabsf(res.z), fabsf(res.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        uint8_t sf; float inv_sf;
        lt_ue8m0_from_amax(am, sf, inv_sf);
        if ((lane & 7) == 0) X_sf[lt_sf_swizzle_idx(tg, hv * 4 + (lane >> 3), k_sf_pad)] = sf;
        uint16_t p0 = lt_cvt_e4m3x2(res.x * inv_sf, res.y * inv_sf);
        uint16_t p1 = lt_cvt_e4m3x2(res.z * inv_sf, res.w * inv_sf);
        reinterpret_cast<uint32_t*>(X_fp8 + gbase)[lane] = (uint32_t)p0 | ((uint32_t)p1 << 16);
        if (!write_f32) return;
    }
#endif
    reinterpret_cast<float4*>(out_f32_dst + gbase)[lane] = res;
}

__global__ void cu_gdn_norm_gate_bf16z_k(
    float* __restrict__ out, const __nv_bfloat16* __restrict__ z, const float* __restrict__ ssm_norm,
    uint8_t* __restrict__ X_fp8, uint8_t* __restrict__ X_sf, int k_sf_pad,
    int n_v_heads, int head_dim, int b_cnt, float eps, int write_f32)
{
    int hv = blockIdx.x * 4 + (threadIdx.x >> 5), t = blockIdx.y, lane = threadIdx.x & 31;
    if (hv >= n_v_heads || t >= b_cnt) return;
    size_t base = ((size_t)t * (size_t)n_v_heads + (size_t)hv) * (size_t)head_dim;
    float4* o4 = reinterpret_cast<float4*>(out + base);
    float4 yv = o4[lane];
    uint2 z2 = reinterpret_cast<const uint2*>(z + base)[lane];
    float2 zf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&z2.x));
    float2 zf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&z2.y));
    float4 wv = reinterpret_cast<const float4*>(ssm_norm)[lane];
    float ss = yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    float inv = rsqrtf(ss / (float)head_dim + fabsf(eps));
    float m0 = (eps < 0.0f) ? 1.0f : zf0.x, m1 = (eps < 0.0f) ? 1.0f : zf0.y;
    float m2 = (eps < 0.0f) ? 1.0f : zf1.x, m3 = (eps < 0.0f) ? 1.0f : zf1.y;
    float4 res = make_float4(
        yv.x * inv * wv.x * (m0 / (1.0f + __expf(-zf0.x))),
        yv.y * inv * wv.y * (m1 / (1.0f + __expf(-zf0.y))),
        yv.z * inv * wv.z * (m2 / (1.0f + __expf(-zf1.x))),
        yv.w * inv * wv.w * (m3 / (1.0f + __expf(-zf1.y))));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    if (X_fp8 != nullptr) {
        float am = fmaxf(fmaxf(fabsf(res.x), fabsf(res.y)), fmaxf(fabsf(res.z), fabsf(res.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        uint8_t sf; float inv_sf;
        lt_ue8m0_from_amax(am, sf, inv_sf);
        if ((lane & 7) == 0) X_sf[lt_sf_swizzle_idx(t, hv * 4 + (lane >> 3), k_sf_pad)] = sf;
        uint16_t p0 = lt_cvt_e4m3x2(res.x * inv_sf, res.y * inv_sf);
        uint16_t p1 = lt_cvt_e4m3x2(res.z * inv_sf, res.w * inv_sf);
        reinterpret_cast<uint32_t*>(X_fp8 + base)[lane] = (uint32_t)p0 | ((uint32_t)p1 << 16);
        if (!write_f32) return;
    }
#endif
    o4[lane] = res;
}

__global__ void cu_elem_gate_mul_mxfp8_k(
    float* __restrict__ attn_out, const float* __restrict__ gate,
    const __nv_bfloat16* __restrict__ gate_bf16_full, int gate_dh,
    uint8_t* __restrict__ X_fp8, uint8_t* __restrict__ X_sf, int k_sf_pad,
    int n, int b_cnt, int write_f32)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int idx4 = blockIdx.x * 128 + tid, t = blockIdx.y;
    if (idx4 * 4 >= n || t >= b_cnt) return;
    size_t off4 = (size_t)t * (size_t)(n >> 2) + (size_t)idx4;
    float4 a = reinterpret_cast<const float4*>(attn_out)[off4];
    float4 g;
    if (gate_bf16_full != nullptr) {
        int dh4 = gate_dh >> 2;
        int n_head = n / gate_dh;
        int h = idx4 / dh4;
        int d4 = idx4 - h * dh4;
        size_t g_off = ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)(gate_dh * 2) + (size_t)gate_dh + (size_t)(d4 * 4);
        uint2 g2 = *reinterpret_cast<const uint2*>(gate_bf16_full + g_off);
        float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2.x));
        float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2.y));
        g = make_float4(gf0.x, gf0.y, gf1.x, gf1.y);
    } else {
        g = reinterpret_cast<const float4*>(gate)[off4];
    }
    float4 res = make_float4(
        a.x / (1.0f + __expf(-g.x)), a.y / (1.0f + __expf(-g.y)),
        a.z / (1.0f + __expf(-g.z)), a.w / (1.0f + __expf(-g.w)));
    if (write_f32) reinterpret_cast<float4*>(attn_out)[off4] = res;
    float am = fmaxf(fmaxf(fabsf(res.x), fabsf(res.y)), fmaxf(fabsf(res.z), fabsf(res.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    uint8_t sf; float inv_sf;
    lt_ue8m0_from_amax(am, sf, inv_sf);
    if ((lane & 7) == 0) X_sf[lt_sf_swizzle_idx(t, blockIdx.x * 16 + wid * 4 + (lane >> 3), k_sf_pad)] = sf;
    uint16_t p0 = lt_cvt_e4m3x2(res.x * inv_sf, res.y * inv_sf);
    uint16_t p1 = lt_cvt_e4m3x2(res.z * inv_sf, res.w * inv_sf);
    reinterpret_cast<uint32_t*>(X_fp8)[off4] = (uint32_t)p0 | ((uint32_t)p1 << 16);
#endif
}

__global__ void cu_q_gate_split_bf16_k(
    const __nv_bfloat16* __restrict__ q_full, float* __restrict__ q_out, float* __restrict__ gate_out,
    int n_head, int dh, int b_cnt)
{
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int dh4 = dh >> 2;
    int tot4 = n_head * dh4;
    if (idx4 >= tot4 || t >= b_cnt) return;
    int h = idx4 / dh4;
    int d4 = idx4 - h * dh4;
    size_t in_base = ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)(dh * 2) + (size_t)(d4 * 4);
    uint2 q2 = *reinterpret_cast<const uint2*>(q_full + in_base);
    uint2 g2 = *reinterpret_cast<const uint2*>(q_full + in_base + (size_t)dh);
    float2 qf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q2.x));
    float2 qf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q2.y));
    float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2.x));
    float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2.y));
    size_t out_off4 = (size_t)t * (size_t)tot4 + (size_t)idx4;
    reinterpret_cast<float4*>(q_out)[out_off4] = make_float4(qf0.x, qf0.y, qf1.x, qf1.y);
    reinterpret_cast<float4*>(gate_out)[out_off4] = make_float4(gf0.x, gf0.y, gf1.x, gf1.y);
}

__global__ void cu_act_mul_q8_bf16_k(
    const void* __restrict__ gate_p, const void* __restrict__ up_p,
    float* __restrict__ out_f32, q8_1_blk_mx* __restrict__ out_q8,
    uint8_t* __restrict__ mx_x, uint8_t* __restrict__ mx_sx, int k_sf_pad,
    int n, int b_cnt, int act_kind, int write_q8, int g_bf16, int u_bf16)
{
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, bi = blockIdx.x * 4 + wid, tok = blockIdx.y, nblk = n >> 5;
    if (bi >= nblk || tok >= b_cnt) return;
    size_t off = (size_t)tok * (size_t)n + (size_t)(bi * 32 + lane);
    float g = g_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(gate_p)[off]) : reinterpret_cast<const float*>(gate_p)[off];
    float u = u_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(up_p)[off]) : reinterpret_cast<const float*>(up_p)[off];
    float a = (act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)))) : (g / (1.0f + __expf(-g)));
    float v = a * u;
    if (out_f32) out_f32[off] = v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    if (mx_x != nullptr) {
        float am = fabsf(v);
        for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
        uint8_t sf; float inv_sf; lt_ue8m0_from_amax(am, sf, inv_sf);
        if (lane == 0) mx_sx[lt_sf_swizzle_idx(tok, bi, k_sf_pad)] = sf;
        float vh = __shfl_xor_sync(0xffffffffu, v, 1);
        if ((lane & 1) == 0) reinterpret_cast<uint16_t*>(mx_x + (size_t)tok * (size_t)n)[bi * 16 + (lane >> 1)] = lt_cvt_e4m3x2(v * inv_sf, vh * inv_sf);
        return;
    }
#endif
    if (write_q8 && out_q8) {
        float am = fabsf(v);
        for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
        float d = am * (1.0f / 127.0f), inv_d = (d > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(v * inv_d); q = q < -127 ? -127 : (q > 127 ? 127 : q);
        float qs = (float)q;
        for (int s = 16; s > 0; s >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, s);
        q8_1_blk_mx& dst = out_q8[(size_t)tok * (size_t)nblk + (size_t)bi];
        if (lane == 0) { dst.d = d; dst.s = qs * d; }
        dst.q[lane] = (int8_t)q;
    }
}

__global__ void cu_lt_f32_to_f16_w_k(const float* __restrict__ src, __half* __restrict__ dst, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
        __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
        reinterpret_cast<uint2*>(dst)[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

static __half* lt_get_f16w(cudaStream_t s, const float* w, int n, int k) {
    if (!w) return nullptr;
    auto it = g_lt_f16w_cache.find(w);
    if (it != g_lt_f16w_cache.end()) return it->second;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return nullptr;
    size_t elems = (size_t)n * (size_t)k, free_b = 0, tot_b = 0;
    if (!mx_is_integrated() && cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < elems * sizeof(__half) + (512ULL << 20)) return nullptr;
    __half* wh = nullptr;
    if (cudaMalloc(&wh, elems * sizeof(__half)) != cudaSuccess) return nullptr;
    size_t n4 = elems >> 2;
    cu_lt_f32_to_f16_w_k<<<(unsigned int)((n4 + 255u) / 256u), 256, 0, s>>>(w, wh, n4);
    g_lt_f16w_cache[w] = wh;
    return wh;
}

__global__ void cu_gemm_f16w_f32x_n256_k(
    const __half* __restrict__ wa, const __half* __restrict__ wb,
    const float* __restrict__ x, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k_dim, int b_cnt)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int n_tot = n_a + n_b;
    int tok_base = blockIdx.x * 64;
    if (tok_base >= b_cnt) return;
    int cnt_b = min(64, b_cnt - tok_base);
    int n_tiles = (n_tot + 63) >> 6;
    if (n_tiles > 4) n_tiles = 4;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;

    __shared__ __half sm_w[64][72];
    __shared__ __half sm_x[64][72];

    float c0[4][4], c1[4][4], c2[4][4], c3[4][4];
#pragma unroll
    for (int rt = 0; rt < 4; ++rt) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            c0[rt][ti] = 0.0f; c1[rt][ti] = 0.0f; c2[rt][ti] = 0.0f; c3[rt][ti] = 0.0f;
        }
    }
    bool x_ok = (tok_base + r_l < b_cnt);
    const float* xp = x_ok ? (x + (size_t)(tok_base + r_l) * (size_t)k_dim) : nullptr;
    bool active_w = (wn == 0 || cnt_b > 32);

    for (int k0 = 0; k0 < k_dim; k0 += 64) {
        __half2* dx2 = reinterpret_cast<__half2*>(&sm_x[r_l][c_l * 16]);
        if (xp != nullptr) {
            const float4* x4 = reinterpret_cast<const float4*>(xp + k0 + c_l * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 fv = x4[j];
                dx2[j * 2] = __float22half2_rn(make_float2(fv.x, fv.y));
                dx2[j * 2 + 1] = __float22half2_rn(make_float2(fv.z, fv.w));
            }
        } else {
            __half2 z = __float2half2_rn(0.0f);
#pragma unroll
            for (int j = 0; j < 8; ++j) dx2[j] = z;
        }
        for (int rt = 0; rt < n_tiles; ++rt) {
            int gr = rt * 64 + r_l;
            const __half* wp = nullptr;
            if (gr < n_a) wp = wa + (size_t)gr * (size_t)k_dim;
            else if (wb != nullptr && gr < n_tot) wp = wb + (size_t)(gr - n_a) * (size_t)k_dim;
            if (wp != nullptr) {
                const uint4* w4 = reinterpret_cast<const uint4*>(wp + k0 + c_l * 16);
                uint4* dw = reinterpret_cast<uint4*>(&sm_w[r_l][c_l * 16]);
                dw[0] = w4[0];
                dw[1] = w4[1];
            } else {
                uint4* dw = reinterpret_cast<uint4*>(&sm_w[r_l][c_l * 16]);
                dw[0] = make_uint4(0u, 0u, 0u, 0u);
                dw[1] = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
            if (active_w) {
#pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    uint32_t wa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_w[wm * 16 + (lane & 15)][ks + ((lane >> 4) * 8)]));
                    uint32_t a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wa_addr));
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti) {
                        int tb = wn * 32 + ti * 8;
                        uint32_t xb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_x[tb + (lane & 7)][ks + (((lane >> 3) & 1) * 8)]));
                        uint32_t b0, b1;
                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(xb_addr));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=f"(c0[rt][ti]), "=f"(c1[rt][ti]), "=f"(c2[rt][ti]), "=f"(c3[rt][ti])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                              "f"(c0[rt][ti]), "f"(c1[rt][ti]), "f"(c2[rt][ti]), "f"(c3[rt][ti]));
                    }
                }
            }
            __syncthreads();
        }
    }
    if (active_w) {
        for (int rt = 0; rt < n_tiles; ++rt) {
            int r_out0 = rt * 64 + wr0;
            int r_out1 = rt * 64 + wr1;
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int t0 = wn * 32 + ti * 8 + tid4 * 2;
                int t1 = t0 + 1;
                if (t0 < cnt_b) {
                    int tg0 = tok_base + t0;
                    if (r_out0 < n_a) ya[(size_t)tg0 * n_a + r_out0] = c0[rt][ti];
                    else if (yb && r_out0 < n_tot) yb[(size_t)tg0 * n_b + (r_out0 - n_a)] = c0[rt][ti];
                    if (r_out1 < n_a) ya[(size_t)tg0 * n_a + r_out1] = c2[rt][ti];
                    else if (yb && r_out1 < n_tot) yb[(size_t)tg0 * n_b + (r_out1 - n_a)] = c2[rt][ti];
                }
                if (t1 < cnt_b) {
                    int tg1 = tok_base + t1;
                    if (r_out0 < n_a) ya[(size_t)tg1 * n_a + r_out0] = c1[rt][ti];
                    else if (yb && r_out0 < n_tot) yb[(size_t)tg1 * n_b + (r_out0 - n_a)] = c1[rt][ti];
                    if (r_out1 < n_a) ya[(size_t)tg1 * n_a + r_out1] = c3[rt][ti];
                    else if (yb && r_out1 < n_tot) yb[(size_t)tg1 * n_b + (r_out1 - n_a)] = c3[rt][ti];
                }
            }
        }
    }
#endif
}

__global__ void cu_gemm_f16w_f32x_wmma_k(
    const __half* __restrict__ wa, const __half* __restrict__ wb,
    const float* __restrict__ x, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k_dim, int b_cnt)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int n_tot = n_a + n_b;
    int row_base = blockIdx.x * 64;
    int tok_base = blockIdx.y * 64;
    if (row_base >= n_tot || tok_base >= b_cnt) return;
    int cnt_b = min(64, b_cnt - tok_base);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;

    __shared__ __half sm_w[64][72];
    __shared__ __half sm_x[64][72];

    float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
    int gr = row_base + r_l;
    const __half* wp = nullptr;
    if (gr < n_a) wp = wa + (size_t)gr * (size_t)k_dim;
    else if (wb != nullptr && gr < n_tot) wp = wb + (size_t)(gr - n_a) * (size_t)k_dim;
    bool x_ok = (tok_base + r_l < b_cnt);
    const float* xp = x_ok ? (x + (size_t)(tok_base + r_l) * (size_t)k_dim) : nullptr;
    bool active_w = (wn == 0 || cnt_b > 32);

    for (int k0 = 0; k0 < k_dim; k0 += 64) {
        if (wp != nullptr) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wp + k0 + c_l * 16);
            uint4* dw = reinterpret_cast<uint4*>(&sm_w[r_l][c_l * 16]);
            dw[0] = w4[0];
            dw[1] = w4[1];
        } else {
            uint4* dw = reinterpret_cast<uint4*>(&sm_w[r_l][c_l * 16]);
            dw[0] = make_uint4(0u, 0u, 0u, 0u);
            dw[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        __half2* dx2 = reinterpret_cast<__half2*>(&sm_x[r_l][c_l * 16]);
        if (xp != nullptr) {
            const float4* x4 = reinterpret_cast<const float4*>(xp + k0 + c_l * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 fv = x4[j];
                dx2[j * 2] = __float22half2_rn(make_float2(fv.x, fv.y));
                dx2[j * 2 + 1] = __float22half2_rn(make_float2(fv.z, fv.w));
            }
        } else {
            __half2 z = __float2half2_rn(0.0f);
#pragma unroll
            for (int j = 0; j < 8; ++j) dx2[j] = z;
        }
        __syncthreads();
        if (active_w) {
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                uint32_t wa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_w[wm * 16 + (lane & 15)][ks + ((lane >> 4) * 8)]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wa_addr));
#pragma unroll
                for (int ti = 0; ti < 4; ++ti) {
                    int tb = wn * 32 + ti * 8;
                    uint32_t xb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_x[tb + (lane & 7)][ks + (((lane >> 3) & 1) * 8)]));
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(xb_addr));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(c0[ti]), "=f"(c1[ti]), "=f"(c2[ti]), "=f"(c3[ti])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                          "f"(c0[ti]), "f"(c1[ti]), "f"(c2[ti]), "f"(c3[ti]));
                }
            }
        }
        __syncthreads();
    }
    if (active_w) {
        int r_out0 = row_base + wr0;
        int r_out1 = row_base + wr1;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            int t0 = wn * 32 + ti * 8 + tid4 * 2;
            int t1 = t0 + 1;
            if (t0 < cnt_b) {
                int tg0 = tok_base + t0;
                if (r_out0 < n_a) ya[(size_t)tg0 * n_a + r_out0] = c0[ti];
                else if (yb && r_out0 < n_tot) yb[(size_t)tg0 * n_b + (r_out0 - n_a)] = c0[ti];
                if (r_out1 < n_a) ya[(size_t)tg0 * n_a + r_out1] = c2[ti];
                else if (yb && r_out1 < n_tot) yb[(size_t)tg0 * n_b + (r_out1 - n_a)] = c2[ti];
            }
            if (t1 < cnt_b) {
                int tg1 = tok_base + t1;
                if (r_out0 < n_a) ya[(size_t)tg1 * n_a + r_out0] = c1[ti];
                else if (yb && r_out0 < n_tot) yb[(size_t)tg1 * n_b + (r_out0 - n_a)] = c1[ti];
                if (r_out1 < n_a) ya[(size_t)tg1 * n_a + r_out1] = c3[ti];
                else if (yb && r_out1 < n_tot) yb[(size_t)tg1 * n_b + (r_out1 - n_a)] = c3[ti];
            }
        }
    }
#endif
}

static __device__ __forceinline__ float lt_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float lt_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ float lt_block_sum128(float v, float* sm) {
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    v = lt_warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 4) ? sm[lane] : 0.0f;
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        if (lane == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

static __device__ __forceinline__ float lt_block_max128(float v, float* sm) {
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    v = lt_warp_max(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 4) ? sm[lane] : 0.0f;
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
        if (lane == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

static __device__ __forceinline__ uint32_t lt_pack_i8x4(float a, float b, float c, float d, float inv_q) {
    int q0 = max(-127, min(127, __float2int_rn(a * inv_q)));
    int q1 = max(-127, min(127, __float2int_rn(b * inv_q)));
    int q2 = max(-127, min(127, __float2int_rn(c * inv_q)));
    int q3 = max(-127, min(127, __float2int_rn(d * inv_q)));
    return ((uint32_t)(uint8_t)(int8_t)q0) | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
        | (((uint32_t)(uint8_t)(int8_t)q2) << 16) | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
}

static __device__ __forceinline__ void lt_load4x4_bf16(const void* base, size_t r4, int tid, float4 out[4]) {
    const uint2* p = reinterpret_cast<const uint2*>(base) + r4 + (size_t)tid;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 u = p[j * 128];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        out[j] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

static __device__ __forceinline__ void lt_store4x4_bf16(void* base, size_t r4, int tid, const float4 in[4]) {
    uint2* p = reinterpret_cast<uint2*>(base) + r4 + (size_t)tid;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(in[j].x, in[j].y));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(in[j].z, in[j].w));
        p[j * 128] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }
}

static __device__ __forceinline__ void lt_load4x4_f32(const float* base, size_t r4, int tid, float4 out[4]) {
    const float4* p = reinterpret_cast<const float4*>(base) + r4 + (size_t)tid;
#pragma unroll
    for (int j = 0; j < 4; ++j) out[j] = p[j * 128];
}

static __device__ __forceinline__ void lt_store4x4_f32(float* base, size_t r4, int tid, const float4 in[4]) {
    float4* p = reinterpret_cast<float4*>(base) + r4 + (size_t)tid;
#pragma unroll
    for (int j = 0; j < 4; ++j) p[j * 128] = in[j];
}

static __device__ __forceinline__ void lt_load4x4_fp8(const uint8_t* fp8_base, const uint8_t* sf_base, size_t r4, size_t r_sf, int tid, float4 out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    const uint32_t* p = reinterpret_cast<const uint32_t*>(fp8_base) + r4 + (size_t)tid;
    int g8 = tid >> 3;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = p[j * 128];
        float sc = __uint_as_float((uint32_t)sf_base[r_sf + (size_t)(j * 16 + g8)] << 23);
        uint32_t h0 = lt_e4m3x2_to_f16x2((uint16_t)(u & 0xffffu));
        uint32_t h1 = lt_e4m3x2_to_f16x2((uint16_t)(u >> 16));
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        out[j] = make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
    }
#endif
}

static __device__ __forceinline__ void lt_store4x4_fp8(uint8_t* fp8_base, uint8_t* sf_base, size_t r4, size_t r_sf, int tid, const float4 in[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    uint32_t* p = reinterpret_cast<uint32_t*>(fp8_base) + r4 + (size_t)tid;
    int g8 = tid >> 3;
    int sub8 = tid & 7;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float am = fmaxf(fmaxf(fabsf(in[j].x), fabsf(in[j].y)), fmaxf(fabsf(in[j].z), fabsf(in[j].w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        uint8_t sf; float inv_sf;
        lt_ue8m0_from_amax(am, sf, inv_sf);
        if (sub8 == 0) sf_base[r_sf + (size_t)(j * 16 + g8)] = sf;
        uint16_t p0 = lt_cvt_e4m3x2(in[j].x * inv_sf, in[j].y * inv_sf);
        uint16_t p1 = lt_cvt_e4m3x2(in[j].z * inv_sf, in[j].w * inv_sf);
        p[j * 128] = (uint32_t)p0 | ((uint32_t)p1 << 16);
    }
#endif
}

static __device__ __forceinline__ void lt_load4x4_mxfp8_row(const uint8_t* x_fp8, const uint8_t* x_sf, int t, int k_sf_pad, int tid, float4 out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    const uint32_t* p = reinterpret_cast<const uint32_t*>(x_fp8) + (size_t)t * 512u + (size_t)tid;
    int g8 = tid >> 3;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t u = p[j * 128];
        float sc = __uint_as_float((uint32_t)x_sf[lt_sf_swizzle_idx(t, j * 16 + g8, k_sf_pad)] << 23);
        uint32_t h0 = lt_e4m3x2_to_f16x2((uint16_t)(u & 0xffffu));
        uint32_t h1 = lt_e4m3x2_to_f16x2((uint16_t)(u >> 16));
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        out[j] = make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
    }
#endif
}

static __device__ __forceinline__ void lt_hc_inject_norm_fast2048_body(
    float* __restrict__ streams, void* __restrict__ streams_bf16,
    uint8_t* __restrict__ streams_fp8, uint8_t* __restrict__ streams_sf,
    const float4 dv[4],
    const float* __restrict__ inject_g, const float* __restrict__ w_norm,
    __half* __restrict__ norm_f16, int8_t* __restrict__ xi8_out, float* __restrict__ sx_out,
    float* sm, int t, int t_out, int tid, float eps)
{
    __shared__ uint2 sm_norm[4][512];
    float row_am = 0.0f;
    for (int m = 0; m < 4; ++m) {
        size_t r4 = ((size_t)t * 4u + (size_t)m) * 512u;
        size_t r_sf = ((size_t)t * 4u + (size_t)m) * 64u;
        float4 x[4], v[4], w[4];
        if (streams_fp8) lt_load4x4_fp8(streams_fp8, streams_sf, r4, r_sf, tid, x);
        else if (streams_bf16) lt_load4x4_bf16(streams_bf16, r4, tid, x);
        else lt_load4x4_f32(streams, r4, tid, x);
        float ig = inject_g[(size_t)t * 4u + (size_t)m], ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = make_float4(fmaf(ig, dv[j].x, x[j].x), fmaf(ig, dv[j].y, x[j].y), fmaf(ig, dv[j].z, x[j].z), fmaf(ig, dv[j].w, x[j].w));
            ss = fmaf(v[j].x, v[j].x, fmaf(v[j].y, v[j].y, fmaf(v[j].z, v[j].z, fmaf(v[j].w, v[j].w, ss))));
        }
        if (streams_fp8) lt_store4x4_fp8(streams_fp8, streams_sf, r4, r_sf, tid, v);
        else if (streams_bf16) lt_store4x4_bf16(streams_bf16, r4, tid, v);
        else lt_store4x4_f32(streams, r4, tid, v);
        float inv = rsqrtf(lt_block_sum128(ss, sm) * (1.0f / 2048.0f) + eps);
        lt_load4x4_f32(w_norm, (size_t)m * 512u, tid, w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o0 = v[j].x * inv * w[j].x, o1 = v[j].y * inv * w[j].y, o2 = v[j].z * inv * w[j].z, o3 = v[j].w * inv * w[j].w;
            row_am = fmaxf(row_am, fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
            __half2 h0 = __float22half2_rn(make_float2(o0, o1)), h1 = __float22half2_rn(make_float2(o2, o3));
            uint2 u = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
            if (norm_f16 != nullptr) reinterpret_cast<uint2*>(norm_f16)[r4 + (size_t)(j * 128 + tid)] = u;
            sm_norm[m][j * 128 + tid] = u;
        }
    }
    float gm = lt_block_max128(row_am, sm);
    float inv_q = (gm > 1e-8f) ? (127.0f / gm) : 0.0f;
    if (tid == 0) sx_out[t_out] = gm * (1.0f / 127.0f);
    for (int m = 0; m < 4; ++m) {
        size_t r4 = ((size_t)t_out * 4u + (size_t)m) * 512u;
        uint32_t* xp = reinterpret_cast<uint32_t*>(xi8_out) + r4 + (size_t)tid;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 u = sm_norm[m][j * 128 + tid];
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
            xp[j * 128] = lt_pack_i8x4(f0.x, f0.y, f1.x, f1.y, inv_q);
        }
    }
}

__global__ void cu_hc_inject_norm_fast2048_k(
    float* __restrict__ streams, void* __restrict__ streams_bf16,
    uint8_t* __restrict__ streams_fp8, uint8_t* __restrict__ streams_sf,
    const void* __restrict__ delta, int delta_bf16,
    const float* __restrict__ inject_g, const float* __restrict__ w_norm,
    __half* __restrict__ norm_f16, int8_t* __restrict__ xi8_out, float* __restrict__ sx_out,
    int b_cnt, int tok_off, float eps)
{
    int t_loc = blockIdx.x;
    if (t_loc >= b_cnt) return;
    int t = tok_off + t_loc;
    int tid = threadIdx.x;
    size_t r4 = (size_t)t * 512u;
    float4 dv[4];
    if (delta_bf16) lt_load4x4_bf16(delta, r4, tid, dv);
    else lt_load4x4_f32(reinterpret_cast<const float*>(delta), r4, tid, dv);
    __shared__ float sm[4];
    lt_hc_inject_norm_fast2048_body(streams, streams_bf16, streams_fp8, streams_sf, dv, inject_g, w_norm, norm_f16, xi8_out, sx_out, sm, t, t_loc, tid, eps);
}

__global__ void cu_precompute_shared_gate_mxfp8_k(
    const uint8_t* __restrict__ norm_mx8, const uint8_t* __restrict__ norm_mxsf, int norm_ksf_pad,
    const float* __restrict__ gate_w, float* __restrict__ gate_out, int b_cnt)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x;
    float4 nr[4], gw[4];
    lt_load4x4_mxfp8_row(norm_mx8, norm_mxsf, t, norm_ksf_pad, tid, nr);
    lt_load4x4_f32(gate_w, 0u, tid, gw);
    float gacc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) gacc = fmaf(nr[j].x, gw[j].x, fmaf(nr[j].y, gw[j].y, fmaf(nr[j].z, gw[j].z, fmaf(nr[j].w, gw[j].w, gacc))));
    __shared__ float sm[4];
    float g = 1.0f / (1.0f + __expf(-lt_block_sum128(gacc, sm)));
    if (tid == 0) gate_out[t] = g;
#endif
}

__global__ void cu_shared_gate_hc_inject_norm_fast2048_k(
    const float* __restrict__ norm_in, const uint8_t* __restrict__ norm_mx8, const uint8_t* __restrict__ norm_mxsf, int norm_ksf_pad,
    const float* __restrict__ pre_gate,
    const float* __restrict__ gate_w,
    const void* __restrict__ sh_out, int sh_bf16,
    const float* __restrict__ moe_accum, const __half* __restrict__ slots_f16, const float* __restrict__ slots_wtop, int topk,
    float* __restrict__ streams, void* __restrict__ streams_bf16,
    uint8_t* __restrict__ streams_fp8, uint8_t* __restrict__ streams_sf,
    const float* __restrict__ inject_g, const float* __restrict__ w_next,
    __half* __restrict__ next_norm_f16, int8_t* __restrict__ xi8_out, float* __restrict__ sx_out,
    int b_cnt, int tok_off, float eps)
{
    int t_loc = blockIdx.x;
    if (t_loc >= b_cnt) return;
    int t = tok_off + t_loc;
    int tid = threadIdx.x;
    size_t r4 = (size_t)t * 512u;
    __shared__ float sm[4];
    float g;
    if (pre_gate != nullptr) {
        g = pre_gate[t];
    } else {
        float4 nr[4], gw[4];
        if (norm_mx8 != nullptr) lt_load4x4_mxfp8_row(norm_mx8, norm_mxsf, t, norm_ksf_pad, tid, nr);
        else lt_load4x4_f32(norm_in, r4, tid, nr);
        lt_load4x4_f32(gate_w, 0u, tid, gw);
        float gacc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) gacc = fmaf(nr[j].x, gw[j].x, fmaf(nr[j].y, gw[j].y, fmaf(nr[j].z, gw[j].z, fmaf(nr[j].w, gw[j].w, gacc))));
        g = 1.0f / (1.0f + __expf(-lt_block_sum128(gacc, sm)));
    }
    float4 sh[4], ma[4];
    if (sh_bf16) lt_load4x4_bf16(sh_out, r4, tid, sh);
    else lt_load4x4_f32(reinterpret_cast<const float*>(sh_out), r4, tid, sh);
    if (slots_f16 != nullptr) {
        if (topk == -100) {
            lt_load4x4_bf16(slots_f16, r4, tid, ma);
        } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) ma[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        if (topk < 0) {
            int tk = -topk;
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(slots_f16) + ((size_t)t * (size_t)tk * 512u) + (size_t)tid;
            for (int e = 0; e < tk; ++e) {
                if (slots_wtop != nullptr && slots_wtop[(size_t)t * (size_t)tk + (size_t)e] == 0.0f) continue;
                const uint32_t* spe = sp + (size_t)e * 512u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t w = spe[j * 128];
                    uint16_t lo = (uint16_t)(w & 0xffffu), hi = (uint16_t)(w >> 16);
                    uint32_t h0, h1;
                    asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h0) : "h"(lo));
                    asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h1) : "h"(hi));
                    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                    ma[j].x += f0.x; ma[j].y += f0.y; ma[j].z += f1.x; ma[j].w += f1.y;
                }
            }
        } else
#endif
        {
            const uint2* sp = reinterpret_cast<const uint2*>(slots_f16) + ((size_t)t * (size_t)topk * 512u) + (size_t)tid;
            for (int e = 0; e < topk; ++e) {
                if (slots_wtop != nullptr && slots_wtop[(size_t)t * (size_t)topk + (size_t)e] == 0.0f) continue;
                const uint2* spe = sp + (size_t)e * 512u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint2 u = spe[j * 128];
                    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                    ma[j].x += f0.x; ma[j].y += f0.y; ma[j].z += f1.x; ma[j].w += f1.y;
                }
            }
        }
        }
    } else {
        lt_load4x4_f32(moe_accum, r4, tid, ma);
    }
    float4 dv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) dv[j] = make_float4(fmaf(g, sh[j].x, ma[j].x), fmaf(g, sh[j].y, ma[j].y), fmaf(g, sh[j].z, ma[j].z), fmaf(g, sh[j].w, ma[j].w));
    lt_hc_inject_norm_fast2048_body(streams, streams_bf16, streams_fp8, streams_sf, dv, inject_g, w_next, next_norm_f16, xi8_out, sx_out, sm, t, t_loc, tid, eps);
}

__global__ void cu_shared_gate_hc_inject_only_fast_k(
    const float* __restrict__ norm_in, const float* __restrict__ pre_gate, const float* __restrict__ gate_w,
    const void* __restrict__ sh_out, int sh_bf16,
    const float* __restrict__ moe_accum, const __half* __restrict__ slots_f16, const float* __restrict__ slots_wtop, int topk,
    float* __restrict__ streams, const float* __restrict__ inject_g,
    int n_embd, int hc_mult, int b_cnt)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x, n4 = n_embd >> 2;
    __shared__ float sm[4];
    float g;
    if (pre_gate != nullptr) {
        g = pre_gate[t];
    } else {
        const float4* nr4 = reinterpret_cast<const float4*>(norm_in + (size_t)t * (size_t)n_embd);
        const float4* gw4 = reinterpret_cast<const float4*>(gate_w);
        float gacc = 0.0f;
        for (int i = tid; i < n4; i += 128) {
            float4 a = nr4[i], b = gw4[i];
            gacc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, gacc))));
        }
        g = 1.0f / (1.0f + __expf(-lt_block_sum128(gacc, sm)));
    }
    const float* gs = inject_g + (size_t)t * (size_t)hc_mult;
    float ig0 = gs[0], ig1 = hc_mult > 1 ? gs[1] : 0.0f, ig2 = hc_mult > 2 ? gs[2] : 0.0f, ig3 = hc_mult > 3 ? gs[3] : 0.0f;
    float* st = streams + (size_t)t * (size_t)(hc_mult * n_embd);
    float4* s0 = reinterpret_cast<float4*>(st);
    float4* s1 = reinterpret_cast<float4*>(st + n_embd);
    float4* s2 = reinterpret_cast<float4*>(st + (size_t)n_embd * 2u);
    float4* s3 = reinterpret_cast<float4*>(st + (size_t)n_embd * 3u);
    const uint2* sh2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(sh_out) + (size_t)t * (size_t)n_embd);
    const float4* sh4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sh_out) + (size_t)t * (size_t)n_embd);
    const float4* ma4 = reinterpret_cast<const float4*>(moe_accum + (size_t)t * (size_t)n_embd);
    for (int i = tid; i < n4; i += 128) {
        float4 shv;
        if (sh_bf16) {
            uint2 u = sh2[i];
            float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            shv = make_float4(fa.x, fa.y, fb.x, fb.y);
        } else {
            shv = sh4[i];
        }
        float4 mav = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (slots_f16 != nullptr) {
            if (topk == -100) {
                uint2 u = reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(slots_f16) + (size_t)t * (size_t)n_embd)[i];
                float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                mav = make_float4(fa.x, fa.y, fb.x, fb.y);
            } else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            if (topk < 0) {
                int tk = -topk;
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(slots_f16) + (size_t)t * (size_t)tk * (size_t)n_embd);
                for (int e = 0; e < tk; ++e) {
                    if (slots_wtop != nullptr && slots_wtop[(size_t)t * (size_t)tk + (size_t)e] == 0.0f) continue;
                    uint32_t u = sp[(size_t)e * (size_t)n4 + (size_t)i];
                    uint32_t ha, hb;
                    asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(ha) : "h"((uint16_t)(u & 0xffffu)));
                    asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(hb) : "h"((uint16_t)(u >> 16)));
                    float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&ha));
                    float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&hb));
                    mav.x += fa.x; mav.y += fa.y; mav.z += fb.x; mav.w += fb.y;
                }
            } else
#endif
            {
                const uint2* sp = reinterpret_cast<const uint2*>(slots_f16 + (size_t)t * (size_t)topk * (size_t)n_embd);
                for (int e = 0; e < topk; ++e) {
                    if (slots_wtop != nullptr && slots_wtop[(size_t)t * (size_t)topk + (size_t)e] == 0.0f) continue;
                    uint2 u = sp[(size_t)e * (size_t)n4 + (size_t)i];
                    float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                    float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                    mav.x += fa.x; mav.y += fa.y; mav.z += fb.x; mav.w += fb.y;
                }
            }
        } else {
            mav = ma4[i];
        }
        float4 dv = make_float4(fmaf(g, shv.x, mav.x), fmaf(g, shv.y, mav.y), fmaf(g, shv.z, mav.z), fmaf(g, shv.w, mav.w));
        float4 v0 = s0[i]; s0[i] = make_float4(fmaf(ig0, dv.x, v0.x), fmaf(ig0, dv.y, v0.y), fmaf(ig0, dv.z, v0.z), fmaf(ig0, dv.w, v0.w));
        if (hc_mult > 1) { float4 v1 = s1[i]; s1[i] = make_float4(fmaf(ig1, dv.x, v1.x), fmaf(ig1, dv.y, v1.y), fmaf(ig1, dv.z, v1.z), fmaf(ig1, dv.w, v1.w)); }
        if (hc_mult > 2) { float4 v2 = s2[i]; s2[i] = make_float4(fmaf(ig2, dv.x, v2.x), fmaf(ig2, dv.y, v2.y), fmaf(ig2, dv.z, v2.z), fmaf(ig2, dv.w, v2.w)); }
        if (hc_mult > 3) { float4 v3 = s3[i]; s3[i] = make_float4(fmaf(ig3, dv.x, v3.x), fmaf(ig3, dv.y, v3.y), fmaf(ig3, dv.z, v3.z), fmaf(ig3, dv.w, v3.w)); }
    }
}

__global__ void cu_qk_norm_rope_kv_bf16_k(
    float* __restrict__ q, const __nv_bfloat16* __restrict__ q_full_bf16,
    const void* __restrict__ k, const void* __restrict__ v,
    int k_bf16, int v_bf16,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    __half* __restrict__ kc, __half* __restrict__ vc,
    const int* __restrict__ d_pos, const int* __restrict__ d_kv_pos,
    int b_cnt, int n_head, int n_head_kv, int dh, int rope_dim, int max_ctx,
    float rope_theta, float eps, int neox, float norm_offset)
{
    int h = blockIdx.x, t = blockIdx.y;
    if (t >= b_cnt) return;
    int lane = threadIdx.x;
    int pos = d_pos[t], kv_pos = d_kv_pos[t], half_r = rope_dim >> 1;
    __shared__ float sm_v[256];
    if (h < n_head) {
        float* qh = q + ((size_t)t * n_head + h) * dh;
        float sq = 0.0f;
        if (q_full_bf16 != nullptr) {
            const __nv_bfloat16* qsh = q_full_bf16 + ((size_t)t * n_head + h) * (size_t)(dh * 2);
            for (int d = lane; d < dh; d += 32) { float val = __bfloat162float(qsh[d]); sm_v[d] = val; sq += val * val; }
        } else {
            for (int d = lane; d < dh; d += 32) { float val = qh[d]; sm_v[d] = val; sq += val * val; }
        }
        sq = lt_warp_sum(sq);
        if (q_norm_w != nullptr) {
            float inv = rsqrtf(sq / (float)dh + eps);
            for (int d = lane; d < dh; d += 32) sm_v[d] = sm_v[d] * inv * (q_norm_w[d] + norm_offset);
            __syncwarp();
        }
        if (neox == 2) {
            int half_dh = dh >> 1;
            float lstep = -2.0f * log2f(rope_theta) / (float)dh;
            for (int d = lane; d < dh; d += 32) qh[d] = sm_v[d];
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * exp2f(lstep * (float)i);
                float s, c;
                __sincosf(ang, &s, &c);
                float x0 = sm_v[i], x1 = sm_v[i + half_dh];
                qh[i] = x0 * c - x1 * s; qh[i + half_dh] = x0 * s + x1 * c;
            }
        } else {
            float lstep = -2.0f * log2f(rope_theta) / (float)rope_dim;
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * exp2f(lstep * (float)i);
                float s, c;
                __sincosf(ang, &s, &c);
                int i0 = neox ? i : (2 * i), i1 = neox ? (i + half_r) : (2 * i + 1);
                float x0 = sm_v[i0], x1 = sm_v[i1];
                qh[i0] = x0 * c - x1 * s; qh[i1] = x0 * s + x1 * c;
            }
            for (int d = rope_dim + lane; d < dh; d += 32) qh[d] = sm_v[d];
        }
    } else {
        int kh_idx = h - n_head;
        if (kh_idx >= n_head_kv) return;
        size_t base = ((size_t)t * n_head_kv + kh_idx) * dh;
        float sq = 0.0f;
        for (int d = lane; d < dh; d += 32) {
            float val = k_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(k)[base + d])
                               : reinterpret_cast<const float*>(k)[base + d];
            sm_v[d] = val; sq += val * val;
        }
        sq = lt_warp_sum(sq);
        if (k_norm_w != nullptr) {
            float inv = rsqrtf(sq / (float)dh + eps);
            for (int d = lane; d < dh; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
            __syncwarp();
        }
        if (neox == 2) {
            int half_dh = dh >> 1;
            float lstep = -2.0f * log2f(rope_theta) / (float)dh;
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * exp2f(lstep * (float)i);
                float s, c;
                __sincosf(ang, &s, &c);
                float x0 = sm_v[i], x1 = sm_v[i + half_dh];
                sm_v[i] = x0 * c - x1 * s; sm_v[i + half_dh] = x0 * s + x1 * c;
            }
        } else {
            float lstep = -2.0f * log2f(rope_theta) / (float)rope_dim;
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * exp2f(lstep * (float)i);
                float s, c;
                __sincosf(ang, &s, &c);
                int i0 = neox ? i : (2 * i), i1 = neox ? (i + half_r) : (2 * i + 1);
                float x0 = sm_v[i0], x1 = sm_v[i1];
                sm_v[i0] = x0 * c - x1 * s; sm_v[i1] = x0 * s + x1 * c;
            }
        }
        __syncwarp();
        if (kv_pos >= 0 && kv_pos < max_ctx) {
            size_t off = ((size_t)kv_pos * n_head_kv + kh_idx) * dh;
            for (int d = lane; d < dh; d += 32) {
                float vv = v_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(v)[base + d])
                                  : reinterpret_cast<const float*>(v)[base + d];
                kc[off + d] = __float2half(sm_v[d]);
                vc[off + d] = __float2half(vv);
            }
        }
    }
}

struct LtKvMultiArgs16 {
    __half* kc[16]; __half* vc[16];
    __half* const* d_kc; __half* const* d_vc;
    int off[16]; int len[16]; int cap[16];
};

__global__ void cu_qk_norm_rope_kv_multi_k(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    LtKvMultiArgs16 args,
    const int* __restrict__ d_pos, const int* __restrict__ d_kv_pos,
    int n_users, int n_head, int n_head_kv, int dh, int rope_dim,
    float rope_theta, float eps, int neox, float norm_offset, int store_kv)
{
    int h = blockIdx.x;
    int lt = blockIdx.y;
    int u = blockIdx.z;
    if (u >= n_users || lt >= args.len[u]) return;
    int t = args.off[u] + lt;
    int lane = threadIdx.x;
    int pos = d_pos[t];
    int kv_pos = d_kv_pos[t];
    int max_ctx = args.cap[u];
    int half_r = rope_dim >> 1;
    __shared__ float sm_v[256];
    if (h < n_head) {
        float* qh = q + ((size_t)t * n_head + h) * dh;
        float sq = 0.0f;
        for (int d = lane; d < dh; d += 32) { float val = qh[d]; sm_v[d] = val; sq += val * val; }
        sq = lt_warp_sum(sq);
        if (q_norm_w != nullptr) {
            float inv = rsqrtf(sq / (float)dh + eps);
            for (int d = lane; d < dh; d += 32) sm_v[d] = sm_v[d] * inv * (q_norm_w[d] + norm_offset);
            __syncwarp();
        }
        if (neox == 2) {
            int half_dh = dh >> 1;
            for (int d = lane; d < dh; d += 32) qh[d] = sm_v[d];
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)dh);
                float c = cosf(ang), s = sinf(ang);
                float x0 = sm_v[i], x1 = sm_v[i + half_dh];
                qh[i] = x0 * c - x1 * s; qh[i + half_dh] = x0 * s + x1 * c;
            }
        } else {
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
                float c = cosf(ang), s = sinf(ang);
                int i0 = neox ? i : (2 * i), i1 = neox ? (i + half_r) : (2 * i + 1);
                float x0 = sm_v[i0], x1 = sm_v[i1];
                qh[i0] = x0 * c - x1 * s; qh[i1] = x0 * s + x1 * c;
            }
            for (int d = rope_dim + lane; d < dh; d += 32) qh[d] = sm_v[d];
        }
    } else {
        int kh_idx = h - n_head;
        if (kh_idx >= n_head_kv) return;
        float* kh = k + ((size_t)t * n_head_kv + kh_idx) * dh;
        const float* vh = v + ((size_t)t * n_head_kv + kh_idx) * dh;
        float sq = 0.0f;
        for (int d = lane; d < dh; d += 32) { float val = kh[d]; sm_v[d] = val; sq += val * val; }
        sq = lt_warp_sum(sq);
        if (k_norm_w != nullptr) {
            float inv = rsqrtf(sq / (float)dh + eps);
            for (int d = lane; d < dh; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
            __syncwarp();
        }
        if (neox == 2) {
            int half_dh = dh >> 1;
            for (int d = lane; d < dh; d += 32) kh[d] = sm_v[d];
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)dh);
                float c = cosf(ang), s = sinf(ang);
                float x0 = sm_v[i], x1 = sm_v[i + half_dh];
                float r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
                kh[i] = r0; kh[i + half_dh] = r1; sm_v[i] = r0; sm_v[i + half_dh] = r1;
            }
        } else {
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
                float c = cosf(ang), s = sinf(ang);
                int i0 = neox ? i : (2 * i), i1 = neox ? (i + half_r) : (2 * i + 1);
                float x0 = sm_v[i0], x1 = sm_v[i1];
                float r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
                kh[i0] = r0; kh[i1] = r1; sm_v[i0] = r0; sm_v[i1] = r1;
            }
            for (int d = rope_dim + lane; d < dh; d += 32) kh[d] = sm_v[d];
        }
        __syncwarp();
        if (store_kv && kv_pos >= 0 && kv_pos < max_ctx) {
            __half* kc = args.d_kc ? args.d_kc[u] : args.kc[u];
            __half* vc = args.d_vc ? args.d_vc[u] : args.vc[u];
            size_t off = ((size_t)kv_pos * n_head_kv + kh_idx) * dh;
            for (int d = lane; d < dh; d += 32) {
                kc[off + d] = __float2half(sm_v[d]);
                vc[off + d] = __float2half(vh[d]);
            }
        }
    }
}

struct LtGdnRollArgs16 {
    float* conv[16]; float* ssm[16];
    float* const* d_conv; float* const* d_ssm;
    int off[16]; int len[16];
};

static __device__ __forceinline__ float4 lt_load4_f16(const float* base, size_t elem_off, int lane) {
    const uint2* p = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(base) + elem_off);
    uint2 v = p[lane];
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

static __device__ __forceinline__ void lt_store4_f16(float* base, size_t elem_off, int lane, float4 v) {
    uint2* p = reinterpret_cast<uint2*>(reinterpret_cast<__half*>(base) + elem_off);
    __half2 a = __float22half2_rn(make_float2(v.x, v.y));
    __half2 b = __float22half2_rn(make_float2(v.z, v.w));
    p[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

__global__ void cu_gdn_conv_silu_chain_multi_roll_k(
    const float* __restrict__ prev_qkv_raw,
    const int* __restrict__ d_prev_offs,
    const int* __restrict__ d_prev_accs,
    const float* __restrict__ qkv_raw,
    const float* __restrict__ conv_w,
    LtGdnRollArgs16 args,
    float* __restrict__ qkv_out,
    int conv_dim, int d_conv, int n_users)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int u = blockIdx.y;
    if (c >= conv_dim || u >= n_users) return;
    int ku = args.len[u];
    if (ku <= 0) return;
    float* cs = args.d_conv ? args.d_conv[u] : args.conv[u];
    int hist = d_conv - 1;
    float h0 = (hist >= 1) ? cs[(size_t)0 * conv_dim + c] : 0.0f;
    float h1 = (hist >= 2) ? cs[(size_t)1 * conv_dim + c] : 0.0f;
    float h2 = (hist >= 3) ? cs[(size_t)2 * conv_dim + c] : 0.0f;
    int p_acc = (prev_qkv_raw && d_prev_accs) ? d_prev_accs[u] : 0;
    if (p_acc > 0) {
        int p_off = d_prev_offs[u];
        const float* pqr = prev_qkv_raw + (size_t)p_off * (size_t)conv_dim;
        for (int t = 0; t < p_acc; ++t) {
            float x = pqr[(size_t)t * conv_dim + c];
            h0 = h1; h1 = h2; h2 = x;
        }
        if (hist >= 1) cs[(size_t)0 * conv_dim + c] = h0;
        if (hist >= 2) cs[(size_t)1 * conv_dim + c] = h1;
        if (hist >= 3) cs[(size_t)2 * conv_dim + c] = h2;
    }
    int off = args.off[u];
    const float* qr = qkv_raw + (size_t)off * (size_t)conv_dim;
    float* qo = qkv_out + (size_t)off * (size_t)conv_dim;
    const float* wc = conv_w + (size_t)c * (size_t)d_conv;
    float w0 = wc[0], w1 = (d_conv > 1) ? wc[1] : 0.0f, w2 = (d_conv > 2) ? wc[2] : 0.0f, w3 = (d_conv > 3) ? wc[3] : 0.0f;
    for (int t = 0; t < ku; ++t) {
        float x = qr[(size_t)t * conv_dim + c];
        float acc = (d_conv == 4) ? fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))) : (x * w0);
        qo[(size_t)t * conv_dim + c] = acc / (1.0f + __expf(-acc));
        h0 = h1; h1 = h2; h2 = x;
    }
}

__global__ void cu_gdn_recur_chain_multi_roll_128_k(
    const float* __restrict__ prev_qkv_conv,
    const float* __restrict__ prev_alpha,
    const float* __restrict__ prev_beta,
    const int* __restrict__ d_prev_offs,
    const int* __restrict__ d_prev_accs,
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    LtGdnRollArgs16 args,
    float* __restrict__ out,
    int n_k_heads, int n_v_heads, int n_users, float eps, int state_f16)
{
    int hv = blockIdx.x;
    int u = blockIdx.y;
    if (hv >= n_v_heads || u >= n_users) return;
    int ku = args.len[u];
    if (ku <= 0) return;
    float* ssm_state = args.d_ssm ? args.d_ssm[u] : args.ssm[u];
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

    __shared__ float4 sm_q[16][32];
    __shared__ float4 sm_k[16][32];
    __shared__ float sm_y[16][128];
    __shared__ float sm_sc[16][2];

    float4 wv_norm = reinterpret_cast<const float4*>(ssm_norm)[lane];
    float4 sr[8];
    if (state_f16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = lt_load4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane];
    }

    int p_acc = (prev_qkv_conv && d_prev_accs) ? d_prev_accs[u] : 0;
    if (p_acc > 0) {
        int p_off = d_prev_offs[u];
        const float* pqkv = prev_qkv_conv + (size_t)p_off * (size_t)conv_dim;
        const float* pa_u = prev_alpha + (size_t)p_off * (size_t)n_v_heads;
        const float* pb_u = prev_beta + (size_t)p_off * (size_t)n_v_heads;
        for (int p0 = 0; p0 < p_acc; p0 += 16) {
            int pblk = min(16, p_acc - p0);
            if (sg < pblk) {
                int t = p0 + sg;
                const float* qt = pqkv + (size_t)t * (size_t)conv_dim;
                float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
                float inv_k = rsqrtf(lt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + aeps);
                sm_k[sg][lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
                if (lane == 0) {
                    float a_in = pa_u[(size_t)t * n_v_heads + hv] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
                    sm_sc[sg][0] = expf(sa * sp);
                    sm_sc[sg][1] = 1.0f / (1.0f + expf(-pb_u[(size_t)t * n_v_heads + hv]));
                }
            }
            __syncthreads();
            for (int j = 0; j < pblk; ++j) {
                const float* qt = pqkv + (size_t)(p0 + j) * (size_t)conv_dim;
                float4 kv = sm_k[j][lane];
                float decay = sm_sc[j][0];
                float bv = sm_sc[j][1];
                const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0;
                float4 vh0 = reinterpret_cast<const float4*>(vh)[0];
                float4 vh1 = reinterpret_cast<const float4*>(vh)[1];
                float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sr[i].x *= decay; sr[i].y *= decay; sr[i].z *= decay; sr[i].w *= decay;
                    float km = lt_warp_sum(sr[i].x * kv.x + sr[i].y * kv.y + sr[i].z * kv.z + sr[i].w * kv.w);
                    float di = (v_arr[i] - km) * bv;
                    sr[i].x = fmaf(kv.x, di, sr[i].x); sr[i].y = fmaf(kv.y, di, sr[i].y);
                    sr[i].z = fmaf(kv.z, di, sr[i].z); sr[i].w = fmaf(kv.w, di, sr[i].w);
                }
            }
            if (p0 + 16 < p_acc) __syncthreads();
        }
        if (state_f16) {
#pragma unroll
            for (int i = 0; i < 8; ++i) lt_store4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i];
        }
    }

    int off = args.off[u];
    const float* qkv_u = qkv_conv + (size_t)off * (size_t)conv_dim;
    const float* z_u = z + (size_t)off * (size_t)v_dim;
    const float* a_u = alpha + (size_t)off * (size_t)n_v_heads;
    const float* b_u = beta + (size_t)off * (size_t)n_v_heads;
    float* out_u = out + (size_t)off * (size_t)v_dim;

    for (int t0 = 0; t0 < ku; t0 += 16) {
        int tblk = min(16, ku - t0);
        if (p_acc > 0 || t0 > 0) __syncthreads();
        if (sg < tblk) {
            int t = t0 + sg;
            const float* qt = qkv_u + (size_t)t * (size_t)conv_dim;
            float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
            float inv_q = rsqrtf(lt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + aeps) * 0.08838834764831845f;
            sm_q[sg][lane] = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float inv_k = rsqrtf(lt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + aeps);
            sm_k[sg][lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
            if (lane == 0) {
                float a_in = a_u[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
                sm_sc[sg][0] = expf(sa * sp);
                sm_sc[sg][1] = 1.0f / (1.0f + expf(-b_u[(size_t)t * n_v_heads + hv]));
            }
        }
        __syncthreads();
        for (int j = 0; j < tblk; ++j) {
            const float* qt = qkv_u + (size_t)(t0 + j) * (size_t)conv_dim;
            float4 qv = sm_q[j][lane];
            float4 kv = sm_k[j][lane];
            float decay = sm_sc[j][0];
            float bv = sm_sc[j][1];
            const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0;
            float4 vh0 = reinterpret_cast<const float4*>(vh)[0];
            float4 vh1 = reinterpret_cast<const float4*>(vh)[1];
            float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
            float yv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sr[i].x *= decay; sr[i].y *= decay; sr[i].z *= decay; sr[i].w *= decay;
                float km = lt_warp_sum(sr[i].x * kv.x + sr[i].y * kv.y + sr[i].z * kv.z + sr[i].w * kv.w);
                float di = (v_arr[i] - km) * bv;
                sr[i].x = fmaf(kv.x, di, sr[i].x); sr[i].y = fmaf(kv.y, di, sr[i].y);
                sr[i].z = fmaf(kv.z, di, sr[i].z); sr[i].w = fmaf(kv.w, di, sr[i].w);
                yv[i] = lt_warp_sum(sr[i].x * qv.x + sr[i].y * qv.y + sr[i].z * qv.z + sr[i].w * qv.w);
            }
            if (lane == 0) {
                reinterpret_cast<float4*>(sm_y[j] + row0)[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
                reinterpret_cast<float4*>(sm_y[j] + row0)[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
            }
        }
        __syncthreads();
        if (sg < tblk) {
            size_t base = ((size_t)(t0 + sg) * n_v_heads + hv) * 128u;
            float4 yo = reinterpret_cast<const float4*>(sm_y[sg])[lane];
            float inv = rsqrtf(lt_warp_sum(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w) * (1.0f / 128.0f) + aeps);
            float4 zv = reinterpret_cast<const float4*>(z_u + base)[lane];
            float gx = use_sig ? (1.0f / (1.0f + expf(-zv.x))) : (zv.x / (1.0f + expf(-zv.x)));
            float gy = use_sig ? (1.0f / (1.0f + expf(-zv.y))) : (zv.y / (1.0f + expf(-zv.y)));
            float gz = use_sig ? (1.0f / (1.0f + expf(-zv.z))) : (zv.z / (1.0f + expf(-zv.z)));
            float gw = use_sig ? (1.0f / (1.0f + expf(-zv.w))) : (zv.w / (1.0f + expf(-zv.w)));
            reinterpret_cast<float4*>(out_u + base)[lane] = make_float4(
                yo.x * inv * wv_norm.x * gx, yo.y * inv * wv_norm.y * gy,
                yo.z * inv * wv_norm.z * gz, yo.w * inv * wv_norm.w * gw);
        }
    }
}

static bool hc_ring_mxfp8_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_HC_RING_MXFP8");
        cached = (ev && ev[0] == '0') ? 0 : 1;
    }
    return cached != 0 && mx_enabled();
}

static bool hc_wd_split_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_HC_WD_SPLIT");
        cached = (ev && ev[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool hc_up_m128_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_HC_UP_M128");
        cached = (ev && ev[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool hc_up_nvfp4_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_HC_UP_NVFP4");
        cached = (ev && ev[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

__global__ void cu_q8_0_rows_to_f16_k(const uint8_t* __restrict__ w_q8, __half* __restrict__ dst, int n_rows, int k) {
    int row = blockIdx.x;
    if (row >= n_rows) return;
    int nblk = k >> 5;
    const uint8_t* rp = w_q8 + (size_t)row * (size_t)nblk * 34u;
    __half* dp = dst + (size_t)row * (size_t)k;
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const uint8_t* bp = rp + (size_t)bi * 34u;
        uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(__ushort_as_half(dh));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
        __half* o = dp + (size_t)bi * 32u;
#pragma unroll
        for (int j = 0; j < 32; ++j) o[j] = __float2half((float)qs[j] * d);
    }
}

static bool get_hc_mx_wd(cudaStream_t s, const uint8_t* w, int down_n_out, bool is_q8, LtWeightEntry& out, const __half** winj_out) {
    bool split_inj = is_q8 && down_n_out >= 260 && hc_wd_split_enabled();
    int eff_rows = split_inj ? 256 : down_n_out;
    int n_pad = (eff_rows + 127) & ~127;
    bool use_fp4 = is_q8 && mx_q8_nvfp4_enabled() && mx_ptr_has128(g_mx_nvfp4_allow, g_mx_nvfp4_allow_n, w);
    auto it = g_hc_mx_wd_cache.find(w);
    if (it != g_hc_mx_wd_cache.end() && it->second.n == n_pad && it->second.is_fp4 == (use_fp4 ? 1 : 0)) {
        out = it->second;
        if (winj_out) {
            auto iit = split_inj ? g_hc_mx_winj_cache.find(w) : g_hc_mx_winj_cache.end();
            *winj_out = (iit != g_hc_mx_winj_cache.end()) ? iit->second : nullptr;
        }
        return true;
    }
    int k_sf_pad = use_fp4 ? 512 : 256;
    size_t w_bytes = (size_t)n_pad * (use_fp4 ? 4096u : 8192u);
    size_t sf_bytes = (size_t)n_pad * (size_t)k_sf_pad;
    uint8_t* wf = nullptr; uint8_t* sf = nullptr;
    if (cudaMalloc(&wf, w_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&sf, sf_bytes) != cudaSuccess) { cudaFree(wf); return false; }
    if (n_pad > eff_rows) cudaMemsetAsync(wf + (size_t)eff_rows * (use_fp4 ? 4096u : 8192u), 0, (size_t)(n_pad - eff_rows) * (use_fp4 ? 4096u : 8192u), s);
    cudaMemsetAsync(sf, use_fp4 ? 0x00 : 127, sf_bytes, s);
    if (use_fp4) cu_q8_0_to_nvfp4_swz_k<<<eff_rows, 128, 0, s>>>(w, wf, sf, eff_rows, 8192, k_sf_pad);
    else if (is_q8) cu_q8_0_to_mxfp8_swz_k<<<eff_rows, 128, 0, s>>>(w, wf, sf, eff_rows, 8192, k_sf_pad);
    else cu_q4_soa_to_mxfp8_swz_k<<<eff_rows, 128, 0, s>>>(w, wf, sf, eff_rows, 8192, k_sf_pad);
    __half* winj = nullptr;
    if (split_inj) {
        if (cudaMalloc(&winj, (size_t)4u * 8192u * sizeof(__half)) != cudaSuccess) {
            cudaFree(wf); cudaFree(sf); return false;
        }
        cu_q8_0_rows_to_f16_k<<<4, 256, 0, s>>>(w + (size_t)256u * 256u * 34u, winj, 4, 8192);
    }
    if (it != g_hc_mx_wd_cache.end()) { if (it->second.w) cudaFree(it->second.w); if (it->second.sf) cudaFree(it->second.sf); }
    auto iit = g_hc_mx_winj_cache.find(w);
    if (iit != g_hc_mx_winj_cache.end()) { if (iit->second) cudaFree(iit->second); g_hc_mx_winj_cache.erase(iit); }
    if (winj) g_hc_mx_winj_cache[w] = winj;
    out = LtWeightEntry{wf, sf, use_fp4 ? 1 : 0, n_pad, 8192};
    g_hc_mx_wd_cache[w] = out;
    if (winj_out) *winj_out = winj;
    return true;
}

static bool get_hc_mx_wu(cudaStream_t s, const uint8_t* w, int low_rank, bool is_q8, LtWeightEntry& out) {
    bool use_fp4 = hc_up_nvfp4_enabled();
    auto it = g_hc_mx_wu_cache.find(w);
    if (it != g_hc_mx_wu_cache.end() && it->second.k == low_rank && it->second.is_fp4 == (use_fp4 ? 1 : 0)) {
        out = it->second;
        return true;
    }
    int n = 8192;
    size_t w_bytes = use_fp4 ? ((size_t)n * (size_t)(low_rank >> 1)) : ((size_t)n * (size_t)low_rank);
    size_t sf_bytes = use_fp4 ? ((size_t)n * (size_t)(low_rank >> 4)) : ((size_t)n * (size_t)(low_rank >> 5));
    uint8_t* wf = nullptr; uint8_t* sf = nullptr;
    if (cudaMalloc(&wf, w_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&sf, sf_bytes) != cudaSuccess) { cudaFree(wf); return false; }
    if (use_fp4) {
        if (is_q8) cu_q8_0_to_nvfp4_swz_k<<<n, 128, 0, s>>>(w, wf, sf, n, low_rank, 0);
        else cu_q4_soa_to_nvfp4_swz_k<<<n, 128, 0, s>>>(w, wf, sf, n, low_rank, 0);
    } else {
        if (is_q8) cu_q8_0_to_mxfp8_swz_k<<<n, 128, 0, s>>>(w, wf, sf, n, low_rank, 0);
        else cu_q4_soa_to_mxfp8_swz_k<<<n, 128, 0, s>>>(w, wf, sf, n, low_rank, 0);
    }
    if (it != g_hc_mx_wu_cache.end()) { if (it->second.w) cudaFree(it->second.w); if (it->second.sf) cudaFree(it->second.sf); }
    out = LtWeightEntry{wf, sf, use_fp4 ? 1 : 0, n, low_rank};
    g_hc_mx_wu_cache[w] = out;
    return true;
}

static __device__ __forceinline__ void lt_load16_bf16_c(const void* base, size_t r4, int tid, float4 out[4]) {
    const uint4* p = reinterpret_cast<const uint4*>(reinterpret_cast<const uint2*>(base) + r4) + (size_t)tid * 2u;
    uint4 u0 = p[0], u1 = p[1];
    uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j * 2]));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[j * 2 + 1]));
        out[j] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

static __device__ __forceinline__ void lt_store16_bf16_c(void* base, size_t r4, int tid, const float4 in[4]) {
    uint4* p = reinterpret_cast<uint4*>(reinterpret_cast<uint2*>(base) + r4) + (size_t)tid * 2u;
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(in[j].x, in[j].y));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(in[j].z, in[j].w));
        w[j * 2] = *reinterpret_cast<const uint32_t*>(&b0);
        w[j * 2 + 1] = *reinterpret_cast<const uint32_t*>(&b1);
    }
    p[0] = make_uint4(w[0], w[1], w[2], w[3]);
    p[1] = make_uint4(w[4], w[5], w[6], w[7]);
}

static __device__ __forceinline__ void lt_load16_f32_c(const float* base, size_t r4, int tid, float4 out[4]) {
    const float4* p = reinterpret_cast<const float4*>(base) + r4 + (size_t)tid * 4u;
#pragma unroll
    for (int j = 0; j < 4; ++j) out[j] = p[j];
}

static __device__ __forceinline__ void lt_store16_f32_c(float* base, size_t r4, int tid, const float4 in[4]) {
    float4* p = reinterpret_cast<float4*>(base) + r4 + (size_t)tid * 4u;
#pragma unroll
    for (int j = 0; j < 4; ++j) p[j] = in[j];
}

static __device__ __forceinline__ void lt_load16_fp8_c(const uint8_t* fp8_base, const uint8_t* sf_base, size_t r4, size_t r_sf, int tid, float4 out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    uint4 u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint32_t*>(fp8_base) + r4)[tid];
    float sc = __uint_as_float((uint32_t)sf_base[r_sf + (size_t)(tid >> 1)] << 23);
    uint32_t w[4] = {u4.x, u4.y, u4.z, u4.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t h0 = lt_e4m3x2_to_f16x2((uint16_t)(w[j] & 0xffffu));
        uint32_t h1 = lt_e4m3x2_to_f16x2((uint16_t)(w[j] >> 16));
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        out[j] = make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
    }
#endif
}

static __device__ __forceinline__ void lt_store16_fp8_c(uint8_t* fp8_base, uint8_t* sf_base, size_t r4, size_t r_sf, int tid, const float4 in[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        am = fmaxf(am, fmaxf(fmaxf(fabsf(in[j].x), fabsf(in[j].y)), fmaxf(fabsf(in[j].z), fabsf(in[j].w))));
    }
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    uint8_t sf; float inv_sf;
    lt_ue8m0_from_amax(am, sf, inv_sf);
    uint32_t sf_u = (uint32_t)sf;
    uint32_t sf1 = __shfl_down_sync(0xffffffffu, sf_u, 2);
    uint32_t sf2 = __shfl_down_sync(0xffffffffu, sf_u, 4);
    uint32_t sf3 = __shfl_down_sync(0xffffffffu, sf_u, 6);
    if ((tid & 7) == 0) reinterpret_cast<uint32_t*>(sf_base + r_sf)[tid >> 3] = sf_u | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint16_t p0 = lt_cvt_e4m3x2(in[j].x * inv_sf, in[j].y * inv_sf);
        uint16_t p1 = lt_cvt_e4m3x2(in[j].z * inv_sf, in[j].w * inv_sf);
        w[j] = (uint32_t)p0 | ((uint32_t)p1 << 16);
    }
    reinterpret_cast<uint4*>(reinterpret_cast<uint32_t*>(fp8_base) + r4)[tid] = make_uint4(w[0], w[1], w[2], w[3]);
#endif
}

static __device__ __forceinline__ void lt_load16_mxfp8_row_c(const uint8_t* x_fp8, const uint8_t* x_sf, int t, int k_sf_pad, int tid, float4 out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    uint4 u4 = reinterpret_cast<const uint4*>(x_fp8 + (size_t)t * 2048u)[tid];
    float sc = __uint_as_float((uint32_t)x_sf[lt_sf_swizzle_idx(t, tid >> 1, k_sf_pad)] << 23);
    uint32_t w[4] = {u4.x, u4.y, u4.z, u4.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t h0 = lt_e4m3x2_to_f16x2((uint16_t)(w[j] & 0xffffu));
        uint32_t h1 = lt_e4m3x2_to_f16x2((uint16_t)(w[j] >> 16));
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        out[j] = make_float4(f0.x * sc, f0.y * sc, f1.x * sc, f1.y * sc);
    }
#endif
}

static __device__ __forceinline__ void lt_hc_inject_norm_mxfp8_body(
    float* __restrict__ streams, void* __restrict__ streams_bf16,
    uint8_t* __restrict__ streams_fp8, uint8_t* __restrict__ streams_sf,
    const float4 dv[4],
    float* __restrict__ inject_g, const float* __restrict__ w_norm, const __half* __restrict__ w_inj,
    uint8_t* __restrict__ x_fp8, uint8_t* __restrict__ x_fp4, uint8_t* __restrict__ x_sf_swz, uint8_t* __restrict__ x_sf_lin,
    float* sm, int t, int t_loc, int tid, float eps)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int bi_m = tid >> 1;
    int sub2 = tid & 1;
    int wid_b = tid >> 5;
    int lane_b = tid & 31;
    __shared__ float sm_ss[4][4];
    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int m = 0; m < 4; ++m) {
        size_t r4 = ((size_t)t * 4u + (size_t)m) * 512u;
        size_t r_sf = ((size_t)t * 4u + (size_t)m) * 64u;
        float4 x[4], v[4], w[4];
        if (streams_fp8) lt_load16_fp8_c(streams_fp8, streams_sf, r4, r_sf, tid, x);
        else if (streams_bf16) lt_load16_bf16_c(streams_bf16, r4, tid, x);
        else lt_load16_f32_c(streams, r4, tid, x);
        float ig = inject_g[(size_t)t * 4u + (size_t)m], ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = make_float4(fmaf(ig, dv[j].x, x[j].x), fmaf(ig, dv[j].y, x[j].y), fmaf(ig, dv[j].z, x[j].z), fmaf(ig, dv[j].w, x[j].w));
            ss = fmaf(v[j].x, v[j].x, fmaf(v[j].y, v[j].y, fmaf(v[j].z, v[j].z, fmaf(v[j].w, v[j].w, ss))));
        }
        if (streams_fp8) lt_store16_fp8_c(streams_fp8, streams_sf, r4, r_sf, tid, v);
        else if (streams_bf16) lt_store16_bf16_c(streams_bf16, r4, tid, v);
        else lt_store16_f32_c(streams, r4, tid, v);
        float ws_ss = lt_warp_sum(ss);
        if (lane_b == 0) sm_ss[m][wid_b] = ws_ss;
        __syncthreads();
        float tot_ss = sm_ss[m][0] + sm_ss[m][1] + sm_ss[m][2] + sm_ss[m][3];
        float inv = rsqrtf(tot_ss * (1.0f / 2048.0f) + eps);
        lt_load16_f32_c(w_norm, (size_t)m * 512u, tid, w);
        float4 ov[4];
        float am = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ov[j] = make_float4(v[j].x * inv * w[j].x, v[j].y * inv * w[j].y, v[j].z * inv * w[j].z, v[j].w * inv * w[j].w);
            am = fmaxf(am, fmaxf(fmaxf(fabsf(ov[j].x), fabsf(ov[j].y)), fmaxf(fabsf(ov[j].z), fabsf(ov[j].w))));
        }
        if (w_inj != nullptr) {
            size_t ioff = (size_t)m * 2048u + (size_t)tid * 16u;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4* wp = reinterpret_cast<const uint4*>(w_inj + (size_t)r * 8192u + ioff);
                uint4 u0 = wp[0], u1 = wp[1];
                uint32_t hw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
                float acc_r = inj_acc[r];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&hw[j * 2]));
                    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&hw[j * 2 + 1]));
                    acc_r = fmaf(ov[j].x, f0.x, fmaf(ov[j].y, f0.y, fmaf(ov[j].z, f1.x, fmaf(ov[j].w, f1.y, acc_r))));
                }
                inj_acc[r] = acc_r;
            }
        }
        float am16 = am;
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        uint8_t sf; float inv_sf;
        lt_ue8m0_from_amax(am, sf, inv_sf);
        uint32_t pw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint16_t p0 = lt_cvt_e4m3x2(ov[j].x * inv_sf, ov[j].y * inv_sf);
            uint16_t p1 = lt_cvt_e4m3x2(ov[j].z * inv_sf, ov[j].w * inv_sf);
            pw[j] = (uint32_t)p0 | ((uint32_t)p1 << 16);
        }
        reinterpret_cast<uint4*>(x_fp8 + ((size_t)t_loc * 4u + (size_t)m) * 2048u)[tid] = make_uint4(pw[0], pw[1], pw[2], pw[3]);
        uint32_t sfu = (uint32_t)sf;
        uint32_t sfu1 = __shfl_down_sync(0xffffffffu, sfu, 2);
        uint32_t sfu2 = __shfl_down_sync(0xffffffffu, sfu, 4);
        uint32_t sfu3 = __shfl_down_sync(0xffffffffu, sfu, 6);
        if ((tid & 7) == 0) {
            reinterpret_cast<uint32_t*>(x_sf_lin + ((size_t)t_loc * 4u + (size_t)m) * 64u)[tid >> 3] = sfu | (sfu1 << 8) | (sfu2 << 16) | (sfu3 << 24);
        }
        if (sub2 == 0 && x_fp4 == nullptr) {
            x_sf_swz[lt_sf_swizzle_idx(t_loc, m * 64 + bi_m, 256)] = sf;
        }
        if (x_fp4 != nullptr) {
            uint8_t sb4 = lt_cvt_ue4m3(fminf(am16 * (kLtGxFp4 / 6.0f), 448.0f));
            float sf4 = lt_e4m3_to_f32(sb4);
            float inv4 = (sf4 > 0.0f) ? (kLtGxFp4 / sf4) : 0.0f;
            uint32_t w0 = (uint32_t)lt_cvt_e2m1x2(ov[0].x * inv4, ov[0].y * inv4)
                        | ((uint32_t)lt_cvt_e2m1x2(ov[0].z * inv4, ov[0].w * inv4) << 8)
                        | ((uint32_t)lt_cvt_e2m1x2(ov[1].x * inv4, ov[1].y * inv4) << 16)
                        | ((uint32_t)lt_cvt_e2m1x2(ov[1].z * inv4, ov[1].w * inv4) << 24);
            uint32_t w1 = (uint32_t)lt_cvt_e2m1x2(ov[2].x * inv4, ov[2].y * inv4)
                        | ((uint32_t)lt_cvt_e2m1x2(ov[2].z * inv4, ov[2].w * inv4) << 8)
                        | ((uint32_t)lt_cvt_e2m1x2(ov[3].x * inv4, ov[3].y * inv4) << 16)
                        | ((uint32_t)lt_cvt_e2m1x2(ov[3].z * inv4, ov[3].w * inv4) << 24);
            reinterpret_cast<uint2*>(x_fp4 + ((size_t)t_loc * 4u + (size_t)m) * 1024u)[tid] = make_uint2(w0, w1);
            x_sf_swz[lt_sf_swizzle_idx(t_loc, m * 128 + tid, 512)] = sb4;
        }
    }
    if (w_inj != nullptr) {
        int wid = tid >> 5, lane = tid & 31;
        __shared__ float sm_inj[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float s_w = lt_warp_sum(inj_acc[r]);
            if (lane == 0) sm_inj[r][wid] = s_w;
        }
        __syncthreads();
        if (tid < 4) {
            float d = (sm_inj[tid][0] + sm_inj[tid][1] + sm_inj[tid][2] + sm_inj[tid][3]) * 0.25f;
            inject_g[(size_t)t * 4u + (size_t)tid] = 2.0f / (1.0f + __expf(-d));
        }
    }
#endif
}

__global__ void cu_hc_inject_norm_mxfp8_k(
    float* __restrict__ streams, void* __restrict__ streams_bf16,
    uint8_t* __restrict__ streams_fp8, uint8_t* __restrict__ streams_sf,
    const void* __restrict__ delta, int delta_bf16,
    float* __restrict__ inject_g, const float* __restrict__ w_norm, const __half* __restrict__ w_inj,
    uint8_t* __restrict__ x_fp8, uint8_t* __restrict__ x_fp4, uint8_t* __restrict__ x_sf_swz, uint8_t* __restrict__ x_sf_lin,
    int cur, int cur_pad, int tok_off, float eps)
{
    int t_loc = blockIdx.x;
    if (t_loc >= cur_pad) return;
    int tid = threadIdx.x;
    if (t_loc >= cur) {
        if (x_fp4 != nullptr) {
            uint2* xp4 = reinterpret_cast<uint2*>(x_fp4 + (size_t)t_loc * 4096u) + (size_t)tid;
            for (int j = 0; j < 4; ++j) xp4[j * 128] = make_uint2(0u, 0u);
            for (int m = 0; m < 4; ++m) x_sf_swz[lt_sf_swizzle_idx(t_loc, m * 128 + tid, 512)] = 0u;
        } else {
            uint4* xp = reinterpret_cast<uint4*>(x_fp8 + (size_t)t_loc * 8192u) + (size_t)tid;
            for (int j = 0; j < 4; ++j) xp[j * 128] = make_uint4(0u, 0u, 0u, 0u);
            x_sf_swz[lt_sf_swizzle_idx(t_loc, tid, 256)] = 127u;
            x_sf_swz[lt_sf_swizzle_idx(t_loc, tid + 128, 256)] = 127u;
        }
        return;
    }
    int t = tok_off + t_loc;
    size_t r4 = (size_t)t * 512u;
    float4 dv[4];
    if (delta_bf16) lt_load16_bf16_c(delta, r4, tid, dv);
    else lt_load16_f32_c(reinterpret_cast<const float*>(delta), r4, tid, dv);
    __shared__ float sm[4];
    lt_hc_inject_norm_mxfp8_body(streams, streams_bf16, streams_fp8, streams_sf, dv, inject_g, w_norm, w_inj, x_fp8, x_fp4, x_sf_swz, x_sf_lin, sm, t, t_loc, tid, eps);
}

__global__ void cu_shared_gate_hc_inject_norm_mxfp8_k(
    const float* __restrict__ norm_in, const uint8_t* __restrict__ norm_mx8, const uint8_t* __restrict__ norm_mxsf, int norm_ksf_pad,
    const float* __restrict__ pre_gate, const float* __restrict__ gate_w,
    const void* __restrict__ sh_out, int sh_bf16,
    const float* __restrict__ moe_accum, const __half* __restrict__ slots_f16, const float* __restrict__ slots_wtop, int topk,
    float* __restrict__ streams, void* __restrict__ streams_bf16,
    uint8_t* __restrict__ streams_fp8, uint8_t* __restrict__ streams_sf,
    float* __restrict__ inject_g, const float* __restrict__ w_next, const __half* __restrict__ w_inj,
    uint8_t* __restrict__ x_fp8, uint8_t* __restrict__ x_fp4, uint8_t* __restrict__ x_sf_swz, uint8_t* __restrict__ x_sf_lin,
    int cur, int cur_pad, int tok_off, float eps)
{
    int t_loc = blockIdx.x;
    if (t_loc >= cur_pad) return;
    int tid = threadIdx.x;
    if (t_loc >= cur) {
        if (x_fp4 != nullptr) {
            uint2* xp4 = reinterpret_cast<uint2*>(x_fp4 + (size_t)t_loc * 4096u) + (size_t)tid;
            for (int j = 0; j < 4; ++j) xp4[j * 128] = make_uint2(0u, 0u);
            for (int m = 0; m < 4; ++m) x_sf_swz[lt_sf_swizzle_idx(t_loc, m * 128 + tid, 512)] = 0u;
        } else {
            uint4* xp = reinterpret_cast<uint4*>(x_fp8 + (size_t)t_loc * 8192u) + (size_t)tid;
            for (int j = 0; j < 4; ++j) xp[j * 128] = make_uint4(0u, 0u, 0u, 0u);
            x_sf_swz[lt_sf_swizzle_idx(t_loc, tid, 256)] = 127u;
            x_sf_swz[lt_sf_swizzle_idx(t_loc, tid + 128, 256)] = 127u;
        }
        return;
    }
    int t = tok_off + t_loc;
    size_t r4 = (size_t)t * 512u;
    __shared__ float sm[4];
    float g;
    if (pre_gate != nullptr) {
        g = pre_gate[t];
    } else {
        float4 nr[4], gw[4];
        if (norm_mx8 != nullptr) lt_load16_mxfp8_row_c(norm_mx8, norm_mxsf, t, norm_ksf_pad, tid, nr);
        else lt_load16_f32_c(norm_in, r4, tid, nr);
        lt_load16_f32_c(gate_w, 0u, tid, gw);
        float gacc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) gacc = fmaf(nr[j].x, gw[j].x, fmaf(nr[j].y, gw[j].y, fmaf(nr[j].z, gw[j].z, fmaf(nr[j].w, gw[j].w, gacc))));
        g = 1.0f / (1.0f + __expf(-lt_block_sum128(gacc, sm)));
    }
    float4 sh[4], ma[4];
    if (sh_bf16) lt_load16_bf16_c(sh_out, r4, tid, sh);
    else lt_load16_f32_c(reinterpret_cast<const float*>(sh_out), r4, tid, sh);
    if (slots_f16 != nullptr) {
        if (topk == -100) {
            lt_load16_bf16_c(slots_f16, r4, tid, ma);
        } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) ma[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        if (topk < 0) {
            int tk = -topk;
            const uint4* sp = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(slots_f16) + (size_t)t * (size_t)tk * 2048u) + (size_t)tid;
            uint32_t nz_mask = 0xffffffffu;
            if (slots_wtop != nullptr) {
                __shared__ uint32_t sm_nz;
                if (tid < 32) {
                    int act = (tid < tk && slots_wtop[(size_t)t * (size_t)tk + (size_t)tid] != 0.0f) ? 1 : 0;
                    uint32_t m = __ballot_sync(0xffffffffu, act);
                    if (tid == 0) sm_nz = m;
                }
                __syncthreads();
                nz_mask = sm_nz;
            }
            if (tk == 8 && (nz_mask & 0xffu) == 0xffu) {
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    uint4 u4a = sp[(size_t)e * 128u];
                    uint4 u4b = sp[(size_t)(e + 1) * 128u];
                    uint32_t wa[4] = {u4a.x, u4a.y, u4a.z, u4a.w};
                    uint32_t wb[4] = {u4b.x, u4b.y, u4b.z, u4b.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t ha0, ha1, hb0, hb1;
                        asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(ha0) : "h"((uint16_t)(wa[j] & 0xffffu)));
                        asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(ha1) : "h"((uint16_t)(wa[j] >> 16)));
                        asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(hb0) : "h"((uint16_t)(wb[j] & 0xffffu)));
                        asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(hb1) : "h"((uint16_t)(wb[j] >> 16)));
                        __half2 s0 = __hadd2(*reinterpret_cast<const __half2*>(&ha0), *reinterpret_cast<const __half2*>(&hb0));
                        __half2 s1 = __hadd2(*reinterpret_cast<const __half2*>(&ha1), *reinterpret_cast<const __half2*>(&hb1));
                        float2 f0 = __half22float2(s0);
                        float2 f1 = __half22float2(s1);
                        ma[j].x += f0.x; ma[j].y += f0.y; ma[j].z += f1.x; ma[j].w += f1.y;
                    }
                }
            } else {
                for (int e = 0; e < tk; ++e) {
                    if (((nz_mask >> e) & 1u) == 0u) continue;
                    uint4 u4 = sp[(size_t)e * 128u];
                    uint32_t ws[4] = {u4.x, u4.y, u4.z, u4.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint32_t h0, h1;
                        asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h0) : "h"((uint16_t)(ws[j] & 0xffffu)));
                        asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h1) : "h"((uint16_t)(ws[j] >> 16)));
                        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                        ma[j].x += f0.x; ma[j].y += f0.y; ma[j].z += f1.x; ma[j].w += f1.y;
                    }
                }
            }
        } else
#endif
        {
            const uint4* sp = reinterpret_cast<const uint4*>(slots_f16 + (size_t)t * (size_t)topk * 2048u) + (size_t)tid * 2u;
            for (int e = 0; e < topk; ++e) {
                if (slots_wtop != nullptr && slots_wtop[(size_t)t * (size_t)topk + (size_t)e] == 0.0f) continue;
                const uint4* spe = sp + (size_t)e * 256u;
                uint4 u0 = spe[0], u1 = spe[1];
                uint32_t ws[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&ws[j * 2]));
                    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&ws[j * 2 + 1]));
                    ma[j].x += f0.x; ma[j].y += f0.y; ma[j].z += f1.x; ma[j].w += f1.y;
                }
            }
        }
        }
    } else {
        lt_load16_f32_c(moe_accum, r4, tid, ma);
    }
    float4 dv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) dv[j] = make_float4(fmaf(g, sh[j].x, ma[j].x), fmaf(g, sh[j].y, ma[j].y), fmaf(g, sh[j].z, ma[j].z), fmaf(g, sh[j].w, ma[j].w));
    lt_hc_inject_norm_mxfp8_body(streams, streams_bf16, streams_fp8, streams_sf, dv, inject_g, w_next, w_inj, x_fp8, x_fp4, x_sf_swz, x_sf_lin, sm, t, t_loc, tid, eps);
}

__global__ void cu_hc_bf16_silu_inject_mxfp8_k(
    const __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ inject_g,
    uint8_t* __restrict__ lr_fp8,
    uint8_t* __restrict__ lr_sf,
    int y_stride, int low_rank, int cur)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int t = blockIdx.x;
    if (t >= cur) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const __nv_bfloat16* inp = y_bf16 + (size_t)t * (size_t)y_stride;
    if (tid < low_rank) {
        float v = __bfloat162float(inp[tid]) * 0.25f;
        v = v / (1.0f + __expf(-v));
        float am = lt_warp_max(fabsf(v));
        uint8_t sf; float inv_sf;
        lt_ue8m0_from_amax(am, sf, inv_sf);
        float vs = v * inv_sf;
        float vs_hi = __shfl_down_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) {
            reinterpret_cast<uint16_t*>(lr_fp8 + (size_t)t * (size_t)low_rank)[tid >> 1] = lt_cvt_e4m3x2(vs, vs_hi);
        }
        if (lane == 0) lr_sf[(size_t)t * (size_t)(low_rank >> 5) + (size_t)wid] = sf;
    }
    if (inject_g != nullptr && tid < 4) {
        float d = __bfloat162float(inp[low_rank + tid]) * 0.25f;
        inject_g[(size_t)t * 4u + (size_t)tid] = 2.0f / (1.0f + __expf(-d));
    }
#endif
}

__global__ void cu_hc_bf16_silu_inject_nvfp4_k(
    const __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ inject_g,
    uint8_t* __restrict__ lr_fp4,
    uint8_t* __restrict__ lr_sf,
    int y_stride, int low_rank, int cur)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int t = blockIdx.x;
    if (t >= cur) return;
    int tid = threadIdx.x;
    int hw = tid >> 4;
    int sub = tid & 15;
    const __nv_bfloat16* inp = y_bf16 + (size_t)t * (size_t)y_stride;
    if (tid < low_rank) {
        float v = __bfloat162float(inp[tid]) * 0.25f;
        v = v / (1.0f + __expf(-v));
        float am = fabsf(v);
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        uint8_t sb = lt_cvt_ue4m3(fminf(am * (kLtGxFp4 / 6.0f), 448.0f));
        float sf = lt_e4m3_to_f32(sb);
        float inv = (sf > 0.0f) ? (kLtGxFp4 / sf) : 0.0f;
        float vs = v * inv;
        float vs_hi = __shfl_down_sync(0xffffffffu, vs, 1);
        uint32_t b2 = (uint32_t)lt_cvt_e2m1x2(vs, vs_hi);
        uint32_t b2_2 = __shfl_down_sync(0xffffffffu, b2, 2);
        uint32_t b2_4 = __shfl_down_sync(0xffffffffu, b2, 4);
        uint32_t b2_6 = __shfl_down_sync(0xffffffffu, b2, 6);
        uint32_t w32 = b2 | (b2_2 << 8) | (b2_4 << 16) | (b2_6 << 24);
        uint32_t w32_hi = __shfl_down_sync(0xffffffffu, w32, 8);
        if (sub == 0) {
            reinterpret_cast<uint2*>(lr_fp4 + (size_t)t * (size_t)(low_rank >> 1))[hw] = make_uint2(w32, w32_hi);
            lr_sf[(size_t)t * (size_t)(low_rank >> 4) + (size_t)hw] = sb;
        }
    }
    if (inject_g != nullptr && tid < 4) {
        float d = __bfloat162float(inp[low_rank + tid]) * 0.25f;
        inject_g[(size_t)t * 4u + (size_t)tid] = 2.0f / (1.0f + __expf(-d));
    }
#endif
}

__global__ __launch_bounds__(256, 3) void cu_hc_up_collapse_mxfp8_k(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ W_sf,
    const uint8_t* __restrict__ X, const uint8_t* __restrict__ X_sf,
    const uint8_t* __restrict__ N8, const uint8_t* __restrict__ N_sf,
    float* __restrict__ dst, uint8_t* __restrict__ mx_x8, uint8_t* __restrict__ mx_sx8,
    int k_sf_pad, int cur)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int j_base = blockIdx.x * 64;
    int tok_base = blockIdx.y * 64;
    if (j_base >= 2048 || tok_base >= cur) return;
    int cnt_b = min(64, cur - tok_base);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;
    int bi0 = j_base >> 5;

    __shared__ __align__(16) union {
        struct {
            uint8_t x[64][256];
            uint8_t w[2][64][64];
            uint8_t n8[64][64];
            uint8_t x_sf[64][8];
            uint8_t w_sf[64][8];
            uint8_t n_sf[64][2];
        } st;
        float acc[64][65];
    } sm;

    bool x_ok = (tok_base + r_l < cur);
    const uint4* xp_base = reinterpret_cast<const uint4*>(X + (size_t)(tok_base + r_l) * 256u);
#pragma unroll
    for (int k0 = 0; k0 < 16; k0 += 4) {
        int c16 = k0 + c_l;
        uint32_t dx_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.x[r_l][(c16 ^ (r_l & 7)) << 4]));
        if (x_ok) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx_a), "l"(xp_base + c16));
        } else {
            *reinterpret_cast<uint4*>(&sm.st.x[r_l][(c16 ^ (r_l & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (c_l == 0) {
        *reinterpret_cast<uint2*>(sm.st.x_sf[r_l]) = x_ok ? *reinterpret_cast<const uint2*>(X_sf + (size_t)(tok_base + r_l) * 8u) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
    }
    asm volatile("cp.async.commit_group;\n");

    bool active_w = (wn == 0 || cnt_b > 32);
    float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0}, a3[4] = {0, 0, 0, 0};
    int swz_w = (c_l ^ (r_l & 3)) << 4;

    for (int m = 0; m < 4; ++m) {
        int row_base = m * 2048 + j_base;
        const uint4* wp_base = reinterpret_cast<const uint4*>(W + (size_t)(row_base + r_l) * 256u);
        if (c_l == 0) {
            *reinterpret_cast<uint2*>(sm.st.w_sf[r_l]) = *reinterpret_cast<const uint2*>(W_sf + (size_t)(row_base + r_l) * 8u);
        }
        if (r_l < cnt_b && c_l == 1) {
            *reinterpret_cast<uint16_t*>(sm.st.n_sf[r_l]) = *reinterpret_cast<const uint16_t*>(N_sf + ((size_t)(tok_base + r_l) * 4u + (size_t)m) * 64u + (size_t)bi0);
        }
        {
            uint32_t dw_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[0][r_l][swz_w]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw_a), "l"(wp_base + c_l));
            asm volatile("cp.async.commit_group;\n");
        }
        float c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            int cur_st = st & 1;
            if (st < 3) {
                uint32_t dw_n = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[cur_st ^ 1][r_l][swz_w]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw_n), "l"(wp_base + (st + 1) * 4 + c_l));
                if (st == 1 && r_l < cnt_b) {
                    size_t nb = ((size_t)(tok_base + r_l) * 4u + (size_t)m) * 2048u + (size_t)j_base + (size_t)c_l * 16u;
                    uint32_t dn_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.n8[r_l][c_l * 16]));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dn_a), "l"(N8 + nb));
                }
                asm volatile("cp.async.commit_group;\n");
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
            if (active_w) {
                int ar = wm * 16 + (lane & 15);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int kk = st * 2 + ks;
                    int ac = ks * 2 + (lane >> 4);
                    uint32_t wa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[cur_st][ar][(ac ^ (ar & 3)) << 4]));
                    uint32_t ma0, ma1, ma2, ma3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(ma0), "=r"(ma1), "=r"(ma2), "=r"(ma3) : "r"(wa));
                    uint32_t sfa = (tid4 == 0) ? (uint32_t)sm.st.w_sf[wr0][kk] : ((tid4 == 1) ? (uint32_t)sm.st.w_sf[wr1][kk] : 0u);
#pragma unroll
                    for (int ti = 0; ti < 4; ti += 2) {
                        int br = wn * 32 + (ti + (lane >> 4)) * 8 + (lane & 7);
                        int bc = kk * 2 + ((lane >> 3) & 1);
                        uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.x[br][(bc ^ (br & 7)) << 4]));
                        uint32_t b00, b10, b01, b11;
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                        int tb0 = wn * 32 + ti * 8 + gid;
                        uint32_t sfb0 = (tid4 == 0) ? (uint32_t)sm.st.x_sf[tb0][kk] : 0u;
                        uint32_t sfb1 = (tid4 == 0) ? (uint32_t)sm.st.x_sf[tb0 + 8][kk] : 0u;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(c0[ti]), "+f"(c1[ti]), "+f"(c2[ti]), "+f"(c3[ti]) : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b00), "r"(b10), "r"(sfa), "r"(sfb0));
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(c0[ti + 1]), "+f"(c1[ti + 1]), "+f"(c2[ti + 1]), "+f"(c3[ti + 1]) : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b01), "r"(b11), "r"(sfa), "r"(sfb1));
                    }
                }
            }
            if (st < 3) __syncthreads();
        }
        if (active_w) {
            int hb = wm >> 1;
            const float nlog2e = -1.4426950408889634f;
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int t0 = wn * 32 + ti * 8 + tid4 * 2;
                int t1 = t0 + 1;
                if (t0 < cnt_b) {
                    uint16_t e2 = (uint16_t)sm.st.n8[t0][wr0] | ((uint16_t)sm.st.n8[t0][wr1] << 8);
                    uint32_t h2 = lt_e4m3x2_to_f16x2(e2);
                    float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                    float ns = __uint_as_float((uint32_t)sm.st.n_sf[t0][hb] << 23);
                    a0[ti] = fmaf(fv.x * ns, __frcp_rn(1.0f + exp2f(c0[ti] * nlog2e)), a0[ti]);
                    a2[ti] = fmaf(fv.y * ns, __frcp_rn(1.0f + exp2f(c2[ti] * nlog2e)), a2[ti]);
                }
                if (t1 < cnt_b) {
                    uint16_t e2 = (uint16_t)sm.st.n8[t1][wr0] | ((uint16_t)sm.st.n8[t1][wr1] << 8);
                    uint32_t h2 = lt_e4m3x2_to_f16x2(e2);
                    float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                    float ns = __uint_as_float((uint32_t)sm.st.n_sf[t1][hb] << 23);
                    a1[ti] = fmaf(fv.x * ns, __frcp_rn(1.0f + exp2f(c1[ti] * nlog2e)), a1[ti]);
                    a3[ti] = fmaf(fv.y * ns, __frcp_rn(1.0f + exp2f(c3[ti] * nlog2e)), a3[ti]);
                }
            }
        }
        __syncthreads();
    }
    if (active_w) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            int t0 = wn * 32 + ti * 8 + tid4 * 2, t1 = t0 + 1;
            if (t0 < cnt_b) { sm.acc[t0][wr0] = a0[ti]; sm.acc[t0][wr1] = a2[ti]; }
            if (t1 < cnt_b) { sm.acc[t1][wr0] = a1[ti]; sm.acc[t1][wr1] = a3[ti]; }
        }
    }
    __syncthreads();
    for (int t_loc = wid; t_loc < cnt_b; t_loc += 8) {
        int tg = tok_base + t_loc;
        float v0 = 0.25f * sm.acc[t_loc][lane];
        float v1 = 0.25f * sm.acc[t_loc][32 + lane];
        if (dst != nullptr) {
            float* dp = dst + (size_t)tg * 2048u + (size_t)j_base;
            dp[lane] = v0;
            dp[32 + lane] = v1;
        }
        if (mx_x8 != nullptr) {
            float am0 = lt_warp_max(fabsf(v0));
            uint8_t sf0; float inv0;
            lt_ue8m0_from_amax(am0, sf0, inv0);
            float s0 = v0 * inv0;
            float s0_hi = __shfl_down_sync(0xffffffffu, s0, 1);
            if ((lane & 1) == 0) reinterpret_cast<uint16_t*>(mx_x8 + (size_t)tg * 2048u + (size_t)j_base)[lane >> 1] = lt_cvt_e4m3x2(s0, s0_hi);
            if (lane == 0) mx_sx8[lt_sf_swizzle_idx(tg, bi0, k_sf_pad)] = sf0;
            float am1 = lt_warp_max(fabsf(v1));
            uint8_t sf1; float inv1;
            lt_ue8m0_from_amax(am1, sf1, inv1);
            float s1 = v1 * inv1;
            float s1_hi = __shfl_down_sync(0xffffffffu, s1, 1);
            if ((lane & 1) == 0) reinterpret_cast<uint16_t*>(mx_x8 + (size_t)tg * 2048u + (size_t)(j_base + 32))[lane >> 1] = lt_cvt_e4m3x2(s1, s1_hi);
            if (lane == 0) mx_sx8[lt_sf_swizzle_idx(tg, bi0 + 1, k_sf_pad)] = sf1;
        }
    }
#endif
}

__global__ __launch_bounds__(256, 2) void cu_hc_up_collapse_mxfp8_m128_k(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ W_sf,
    const uint8_t* __restrict__ X, const uint8_t* __restrict__ X_sf,
    const uint8_t* __restrict__ N8, const uint8_t* __restrict__ N_sf,
    float* __restrict__ dst, uint8_t* __restrict__ mx_x8, uint8_t* __restrict__ mx_sx8,
    uint8_t* __restrict__ mx_x4, uint8_t* __restrict__ mx_sx4,
    int k_sf_pad, int cur)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int j_base = blockIdx.x * 128;
    int tok_base = blockIdx.y * 64;
    if (j_base >= 2048 || tok_base >= cur) return;
    int cnt_b = min(64, cur - tok_base);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;
    int bi0 = j_base >> 5;

    __shared__ __align__(16) union {
        struct {
            uint8_t x[64][256];
            uint8_t w[2][128][64];
            uint8_t n8[64][128];
            uint8_t x_sf[64][8];
            uint8_t w_sf[128][8];
            uint8_t n_sf[64][4];
        } st;
        float acc[64][129];
    } sm;

    bool x_ok = (tok_base + r_l < cur);
    const uint4* xp_base = reinterpret_cast<const uint4*>(X + (size_t)(tok_base + r_l) * 256u);
#pragma unroll
    for (int k0 = 0; k0 < 16; k0 += 4) {
        int c16 = k0 + c_l;
        uint32_t dx_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.x[r_l][(c16 ^ (r_l & 7)) << 4]));
        if (x_ok) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx_a), "l"(xp_base + c16));
        } else {
            *reinterpret_cast<uint4*>(&sm.st.x[r_l][(c16 ^ (r_l & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (c_l == 0) {
        *reinterpret_cast<uint2*>(sm.st.x_sf[r_l]) = x_ok ? *reinterpret_cast<const uint2*>(X_sf + (size_t)(tok_base + r_l) * 8u) : make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
    }
    asm volatile("cp.async.commit_group;\n");

    bool active_w = (wn == 0 || cnt_b > 32);
    float a0[2][4] = {{0,0,0,0},{0,0,0,0}}, a1[2][4] = {{0,0,0,0},{0,0,0,0}};
    float a2[2][4] = {{0,0,0,0},{0,0,0,0}}, a3[2][4] = {{0,0,0,0},{0,0,0,0}};
    int swz_w = (c_l ^ (r_l & 3)) << 4;

    for (int m = 0; m < 4; ++m) {
        int row_base = m * 2048 + j_base;
        const uint4* wp0 = reinterpret_cast<const uint4*>(W + (size_t)(row_base + r_l) * 256u);
        const uint4* wp1 = reinterpret_cast<const uint4*>(W + (size_t)(row_base + 64 + r_l) * 256u);
        if (c_l == 0) {
            *reinterpret_cast<uint2*>(sm.st.w_sf[r_l]) = *reinterpret_cast<const uint2*>(W_sf + (size_t)(row_base + r_l) * 8u);
        } else if (c_l == 1) {
            *reinterpret_cast<uint2*>(sm.st.w_sf[64 + r_l]) = *reinterpret_cast<const uint2*>(W_sf + (size_t)(row_base + 64 + r_l) * 8u);
        } else if (c_l == 2 && r_l < cnt_b) {
            *reinterpret_cast<uint32_t*>(sm.st.n_sf[r_l]) = *reinterpret_cast<const uint32_t*>(N_sf + ((size_t)(tok_base + r_l) * 4u + (size_t)m) * 64u + (size_t)bi0);
        }
        {
            uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[0][r_l][swz_w]));
            uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[0][64 + r_l][swz_w]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wp0 + c_l));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wp1 + c_l));
            asm volatile("cp.async.commit_group;\n");
        }
        float c0[2][4] = {{0,0,0,0},{0,0,0,0}}, c1[2][4] = {{0,0,0,0},{0,0,0,0}};
        float c2[2][4] = {{0,0,0,0},{0,0,0,0}}, c3[2][4] = {{0,0,0,0},{0,0,0,0}};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            int cur_st = st & 1;
            if (st < 3) {
                uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[cur_st ^ 1][r_l][swz_w]));
                uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[cur_st ^ 1][64 + r_l][swz_w]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wp0 + (st + 1) * 4 + c_l));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wp1 + (st + 1) * 4 + c_l));
                if (st == 1 && r_l < cnt_b) {
                    size_t nb = ((size_t)(tok_base + r_l) * 4u + (size_t)m) * 2048u + (size_t)j_base + (size_t)c_l * 16u;
                    uint32_t dn0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.n8[r_l][c_l * 16]));
                    uint32_t dn1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.n8[r_l][64 + c_l * 16]));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dn0), "l"(N8 + nb));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dn1), "l"(N8 + nb + 64u));
                }
                asm volatile("cp.async.commit_group;\n");
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads();
            if (active_w) {
                int ar0 = wm * 16 + (lane & 15);
                int ar1 = 64 + ar0;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int kk = st * 2 + ks;
                    int ac = ks * 2 + (lane >> 4);
                    uint32_t wa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[cur_st][ar0][(ac ^ (ar0 & 3)) << 4]));
                    uint32_t wa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[cur_st][ar1][(ac ^ (ar1 & 3)) << 4]));
                    uint32_t ma00, ma01, ma02, ma03, ma10, ma11, ma12, ma13;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(ma00), "=r"(ma01), "=r"(ma02), "=r"(ma03) : "r"(wa0));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(ma10), "=r"(ma11), "=r"(ma12), "=r"(ma13) : "r"(wa1));
                    uint32_t sfa0 = (tid4 == 0) ? (uint32_t)sm.st.w_sf[wr0][kk] : ((tid4 == 1) ? (uint32_t)sm.st.w_sf[wr1][kk] : 0u);
                    uint32_t sfa1 = (tid4 == 0) ? (uint32_t)sm.st.w_sf[64 + wr0][kk] : ((tid4 == 1) ? (uint32_t)sm.st.w_sf[64 + wr1][kk] : 0u);
#pragma unroll
                    for (int ti = 0; ti < 4; ti += 2) {
                        int br = wn * 32 + (ti + (lane >> 4)) * 8 + (lane & 7);
                        int bc = kk * 2 + ((lane >> 3) & 1);
                        uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.x[br][(bc ^ (br & 7)) << 4]));
                        uint32_t b00, b10, b01, b11;
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                        int tb0 = wn * 32 + ti * 8 + gid;
                        uint32_t sfb0 = (tid4 == 0) ? (uint32_t)sm.st.x_sf[tb0][kk] : 0u;
                        uint32_t sfb1 = (tid4 == 0) ? (uint32_t)sm.st.x_sf[tb0 + 8][kk] : 0u;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(c0[0][ti]), "+f"(c1[0][ti]), "+f"(c2[0][ti]), "+f"(c3[0][ti]) : "r"(ma00), "r"(ma01), "r"(ma02), "r"(ma03), "r"(b00), "r"(b10), "r"(sfa0), "r"(sfb0));
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(c0[1][ti]), "+f"(c1[1][ti]), "+f"(c2[1][ti]), "+f"(c3[1][ti]) : "r"(ma10), "r"(ma11), "r"(ma12), "r"(ma13), "r"(b00), "r"(b10), "r"(sfa1), "r"(sfb0));
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(c0[0][ti + 1]), "+f"(c1[0][ti + 1]), "+f"(c2[0][ti + 1]), "+f"(c3[0][ti + 1]) : "r"(ma00), "r"(ma01), "r"(ma02), "r"(ma03), "r"(b01), "r"(b11), "r"(sfa0), "r"(sfb1));
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(c0[1][ti + 1]), "+f"(c1[1][ti + 1]), "+f"(c2[1][ti + 1]), "+f"(c3[1][ti + 1]) : "r"(ma10), "r"(ma11), "r"(ma12), "r"(ma13), "r"(b01), "r"(b11), "r"(sfa1), "r"(sfb1));
                    }
                }
            }
            if (st < 3) __syncthreads();
        }
        if (active_w) {
            int hb0 = wm >> 1;
            int hb1 = hb0 + 2;
            const float nlog2e = -1.4426950408889634f;
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int t0 = wn * 32 + ti * 8 + tid4 * 2;
                int t1 = t0 + 1;
                if (t0 < cnt_b) {
                    uint16_t e0 = (uint16_t)sm.st.n8[t0][wr0] | ((uint16_t)sm.st.n8[t0][wr1] << 8);
                    uint32_t h0 = lt_e4m3x2_to_f16x2(e0);
                    float2 fv0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                    float ns0 = __uint_as_float((uint32_t)sm.st.n_sf[t0][hb0] << 23);
                    a0[0][ti] = fmaf(fv0.x * ns0, __frcp_rn(1.0f + exp2f(c0[0][ti] * nlog2e)), a0[0][ti]);
                    a2[0][ti] = fmaf(fv0.y * ns0, __frcp_rn(1.0f + exp2f(c2[0][ti] * nlog2e)), a2[0][ti]);
                    uint16_t e1 = (uint16_t)sm.st.n8[t0][64 + wr0] | ((uint16_t)sm.st.n8[t0][64 + wr1] << 8);
                    uint32_t h1 = lt_e4m3x2_to_f16x2(e1);
                    float2 fv1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                    float ns1 = __uint_as_float((uint32_t)sm.st.n_sf[t0][hb1] << 23);
                    a0[1][ti] = fmaf(fv1.x * ns1, __frcp_rn(1.0f + exp2f(c0[1][ti] * nlog2e)), a0[1][ti]);
                    a2[1][ti] = fmaf(fv1.y * ns1, __frcp_rn(1.0f + exp2f(c2[1][ti] * nlog2e)), a2[1][ti]);
                }
                if (t1 < cnt_b) {
                    uint16_t e0 = (uint16_t)sm.st.n8[t1][wr0] | ((uint16_t)sm.st.n8[t1][wr1] << 8);
                    uint32_t h0 = lt_e4m3x2_to_f16x2(e0);
                    float2 fv0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                    float ns0 = __uint_as_float((uint32_t)sm.st.n_sf[t1][hb0] << 23);
                    a1[0][ti] = fmaf(fv0.x * ns0, __frcp_rn(1.0f + exp2f(c1[0][ti] * nlog2e)), a1[0][ti]);
                    a3[0][ti] = fmaf(fv0.y * ns0, __frcp_rn(1.0f + exp2f(c3[0][ti] * nlog2e)), a3[0][ti]);
                    uint16_t e1 = (uint16_t)sm.st.n8[t1][64 + wr0] | ((uint16_t)sm.st.n8[t1][64 + wr1] << 8);
                    uint32_t h1 = lt_e4m3x2_to_f16x2(e1);
                    float2 fv1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                    float ns1 = __uint_as_float((uint32_t)sm.st.n_sf[t1][hb1] << 23);
                    a1[1][ti] = fmaf(fv1.x * ns1, __frcp_rn(1.0f + exp2f(c1[1][ti] * nlog2e)), a1[1][ti]);
                    a3[1][ti] = fmaf(fv1.y * ns1, __frcp_rn(1.0f + exp2f(c3[1][ti] * nlog2e)), a3[1][ti]);
                }
            }
        }
        __syncthreads();
    }
    if (active_w) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            int t0 = wn * 32 + ti * 8 + tid4 * 2, t1 = t0 + 1;
            if (t0 < cnt_b) {
                sm.acc[t0][wr0] = a0[0][ti]; sm.acc[t0][wr1] = a2[0][ti];
                sm.acc[t0][64 + wr0] = a0[1][ti]; sm.acc[t0][64 + wr1] = a2[1][ti];
            }
            if (t1 < cnt_b) {
                sm.acc[t1][wr0] = a1[0][ti]; sm.acc[t1][wr1] = a3[0][ti];
                sm.acc[t1][64 + wr0] = a1[1][ti]; sm.acc[t1][64 + wr1] = a3[1][ti];
            }
        }
    }
    __syncthreads();
    for (int t_loc = wid; t_loc < cnt_b; t_loc += 8) {
        int tg = tok_base + t_loc;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float v = 0.25f * sm.acc[t_loc][p * 32 + lane];
            if (dst != nullptr) {
                dst[(size_t)tg * 2048u + (size_t)(j_base + p * 32 + lane)] = v;
            }
            if (mx_x8 != nullptr) {
                float am = lt_warp_max(fabsf(v));
                uint8_t sf; float inv;
                lt_ue8m0_from_amax(am, sf, inv);
                float sv = v * inv;
                float sv_hi = __shfl_down_sync(0xffffffffu, sv, 1);
                if ((lane & 1) == 0) reinterpret_cast<uint16_t*>(mx_x8 + (size_t)tg * 2048u + (size_t)(j_base + p * 32))[lane >> 1] = lt_cvt_e4m3x2(sv, sv_hi);
                if (lane == 0) mx_sx8[lt_sf_swizzle_idx(tg, bi0 + p, k_sf_pad)] = sf;
            }
            if (mx_x4 != nullptr) {
                float am4 = fabsf(v);
                am4 = fmaxf(am4, __shfl_xor_sync(0xffffffffu, am4, 8));
                am4 = fmaxf(am4, __shfl_xor_sync(0xffffffffu, am4, 4));
                am4 = fmaxf(am4, __shfl_xor_sync(0xffffffffu, am4, 2));
                am4 = fmaxf(am4, __shfl_xor_sync(0xffffffffu, am4, 1));
                uint8_t sb4 = lt_cvt_ue4m3(fminf(am4 * (kLtGxFp4 / 6.0f), 448.0f));
                float sf4 = lt_e4m3_to_f32(sb4);
                float inv4 = (sf4 > 0.0f) ? (kLtGxFp4 / sf4) : 0.0f;
                float sv4 = v * inv4;
                float sv4_hi = __shfl_down_sync(0xffffffffu, sv4, 1);
                uint32_t b2 = (uint32_t)lt_cvt_e2m1x2(sv4, sv4_hi);
                uint32_t b2_2 = __shfl_down_sync(0xffffffffu, b2, 2);
                uint32_t b2_4 = __shfl_down_sync(0xffffffffu, b2, 4);
                uint32_t b2_6 = __shfl_down_sync(0xffffffffu, b2, 6);
                uint32_t w32 = b2 | (b2_2 << 8) | (b2_4 << 16) | (b2_6 << 24);
                uint32_t w32_hi = __shfl_down_sync(0xffffffffu, w32, 8);
                if ((lane & 15) == 0) {
                    int h4 = p * 2 + (lane >> 4);
                    reinterpret_cast<uint2*>(mx_x4 + (size_t)tg * 1024u + (size_t)(j_base >> 1))[h4] = make_uint2(w32, w32_hi);
                    mx_sx4[lt_sf_swizzle_idx(tg, (j_base >> 4) + h4, 128)] = sb4;
                }
            }
        }
    }
#endif
}

__global__ __launch_bounds__(256, 2) void cu_hc_up_collapse_nvfp4_m128_k(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ W_sf,
    const uint8_t* __restrict__ X, const uint8_t* __restrict__ X_sf,
    const uint8_t* __restrict__ N8, const uint8_t* __restrict__ N_sf,
    float* __restrict__ dst, uint8_t* __restrict__ mx_x8, uint8_t* __restrict__ mx_sx8,
    uint8_t* __restrict__ mx_x4, uint8_t* __restrict__ mx_sx4,
    int k_sf_pad, int cur)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    int j_base = blockIdx.x * 128;
    int tok_base = blockIdx.y * 64;
    if (j_base >= 2048 || tok_base >= cur) return;
    int cnt_b = min(64, cur - tok_base);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;
    int bi0 = j_base >> 5;

    __shared__ __align__(16) union {
        struct {
            uint8_t x[64][128];
            uint8_t w[128][128];
            uint8_t n8[64][128];
            uint8_t x_sf[64][16];
            uint8_t w_sf[128][16];
            uint8_t n_sf[64][4];
        } st;
        float acc[64][129];
    } sm;

    bool x_ok = (tok_base + r_l < cur);
    const uint4* xp_base = reinterpret_cast<const uint4*>(X + (size_t)(tok_base + r_l) * 128u);
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 4) {
        int c16 = k0 + c_l;
        uint32_t dx_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.x[r_l][(c16 ^ (r_l & 7)) << 4]));
        if (x_ok) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx_a), "l"(xp_base + c16));
        } else {
            *reinterpret_cast<uint4*>(&sm.st.x[r_l][(c16 ^ (r_l & 7)) << 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (c_l == 0) {
        *reinterpret_cast<uint4*>(sm.st.x_sf[r_l]) = x_ok ? *reinterpret_cast<const uint4*>(X_sf + (size_t)(tok_base + r_l) * 16u) : make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("cp.async.commit_group;\n");

    bool active_w = (wn == 0 || cnt_b > 32);
    float a0[2][4] = {{0,0,0,0},{0,0,0,0}}, a1[2][4] = {{0,0,0,0},{0,0,0,0}};
    float a2[2][4] = {{0,0,0,0},{0,0,0,0}}, a3[2][4] = {{0,0,0,0},{0,0,0,0}};
    const float nlog2e_fp4 = -1.4426950408889634f * kLtAlphaFp4;

    for (int m = 0; m < 4; ++m) {
        int row_base = m * 2048 + j_base;
        const uint4* wp0 = reinterpret_cast<const uint4*>(W + (size_t)(row_base + r_l) * 128u);
        const uint4* wp1 = reinterpret_cast<const uint4*>(W + (size_t)(row_base + 64 + r_l) * 128u);
        if (c_l == 0) {
            *reinterpret_cast<uint4*>(sm.st.w_sf[r_l]) = *reinterpret_cast<const uint4*>(W_sf + (size_t)(row_base + r_l) * 16u);
        } else if (c_l == 1) {
            *reinterpret_cast<uint4*>(sm.st.w_sf[64 + r_l]) = *reinterpret_cast<const uint4*>(W_sf + (size_t)(row_base + 64 + r_l) * 16u);
        } else if (c_l == 2 && r_l < cnt_b) {
            *reinterpret_cast<uint32_t*>(sm.st.n_sf[r_l]) = *reinterpret_cast<const uint32_t*>(N_sf + ((size_t)(tok_base + r_l) * 4u + (size_t)m) * 64u + (size_t)bi0);
        }
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 4) {
            int c16 = k0 + c_l;
            uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[r_l][(c16 ^ (r_l & 7)) << 4]));
            uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[64 + r_l][(c16 ^ (r_l & 7)) << 4]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wp0 + c16));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wp1 + c16));
        }
        if (r_l < cnt_b) {
            size_t nb = ((size_t)(tok_base + r_l) * 4u + (size_t)m) * 2048u + (size_t)j_base + (size_t)c_l * 16u;
            uint32_t dn0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.n8[r_l][c_l * 16]));
            uint32_t dn1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.n8[r_l][64 + c_l * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dn0), "l"(N8 + nb));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dn1), "l"(N8 + nb + 64u));
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        float c0[2][4] = {{0,0,0,0},{0,0,0,0}}, c1[2][4] = {{0,0,0,0},{0,0,0,0}};
        float c2[2][4] = {{0,0,0,0},{0,0,0,0}}, c3[2][4] = {{0,0,0,0},{0,0,0,0}};
        if (active_w) {
            int ar0 = wm * 16 + (lane & 15);
            int ar1 = 64 + ar0;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int so = ks * 4;
                int ac = ks * 2 + (lane >> 4);
                uint32_t wa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[ar0][(ac ^ (ar0 & 7)) << 4]));
                uint32_t wa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.w[ar1][(ac ^ (ar1 & 7)) << 4]));
                uint32_t ma00, ma01, ma02, ma03, ma10, ma11, ma12, ma13;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(ma00), "=r"(ma01), "=r"(ma02), "=r"(ma03) : "r"(wa0));
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(ma10), "=r"(ma11), "=r"(ma12), "=r"(ma13) : "r"(wa1));
                uint32_t sfa0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.st.w_sf[wr0][so])
                              : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.st.w_sf[wr1][so]) : 0u);
                uint32_t sfa1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.st.w_sf[64 + wr0][so])
                              : ((tid4 == 1) ? *reinterpret_cast<const uint32_t*>(&sm.st.w_sf[64 + wr1][so]) : 0u);
#pragma unroll
                for (int ti = 0; ti < 4; ti += 2) {
                    int br = wn * 32 + (ti + (lane >> 4)) * 8 + (lane & 7);
                    int bc = ks * 2 + ((lane >> 3) & 1);
                    uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.x[br][(bc ^ (br & 7)) << 4]));
                    uint32_t b00, b10, b01, b11;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b00), "=r"(b10), "=r"(b01), "=r"(b11) : "r"(ba));
                    int tb0 = wn * 32 + ti * 8 + gid;
                    uint32_t sfb0 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.st.x_sf[tb0][so]) : 0u;
                    uint32_t sfb1 = (tid4 == 0) ? *reinterpret_cast<const uint32_t*>(&sm.st.x_sf[tb0 + 8][so]) : 0u;
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(c0[0][ti]), "+f"(c1[0][ti]), "+f"(c2[0][ti]), "+f"(c3[0][ti]) : "r"(ma00), "r"(ma01), "r"(ma02), "r"(ma03), "r"(b00), "r"(b10), "r"(sfa0), "r"(sfb0));
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(c0[1][ti]), "+f"(c1[1][ti]), "+f"(c2[1][ti]), "+f"(c3[1][ti]) : "r"(ma10), "r"(ma11), "r"(ma12), "r"(ma13), "r"(b00), "r"(b10), "r"(sfa1), "r"(sfb0));
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(c0[0][ti + 1]), "+f"(c1[0][ti + 1]), "+f"(c2[0][ti + 1]), "+f"(c3[0][ti + 1]) : "r"(ma00), "r"(ma01), "r"(ma02), "r"(ma03), "r"(b01), "r"(b11), "r"(sfa0), "r"(sfb1));
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(c0[1][ti + 1]), "+f"(c1[1][ti + 1]), "+f"(c2[1][ti + 1]), "+f"(c3[1][ti + 1]) : "r"(ma10), "r"(ma11), "r"(ma12), "r"(ma13), "r"(b01), "r"(b11), "r"(sfa1), "r"(sfb1));
                }
            }
            int hb0 = wm >> 1;
            int hb1 = hb0 + 2;
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int t0 = wn * 32 + ti * 8 + tid4 * 2;
                int t1 = t0 + 1;
                if (t0 < cnt_b) {
                    uint16_t e0 = (uint16_t)sm.st.n8[t0][wr0] | ((uint16_t)sm.st.n8[t0][wr1] << 8);
                    uint32_t h0 = lt_e4m3x2_to_f16x2(e0);
                    float2 fv0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                    float ns0 = __uint_as_float((uint32_t)sm.st.n_sf[t0][hb0] << 23);
                    a0[0][ti] = fmaf(fv0.x * ns0, __frcp_rn(1.0f + exp2f(c0[0][ti] * nlog2e_fp4)), a0[0][ti]);
                    a2[0][ti] = fmaf(fv0.y * ns0, __frcp_rn(1.0f + exp2f(c2[0][ti] * nlog2e_fp4)), a2[0][ti]);
                    uint16_t e1 = (uint16_t)sm.st.n8[t0][64 + wr0] | ((uint16_t)sm.st.n8[t0][64 + wr1] << 8);
                    uint32_t h1 = lt_e4m3x2_to_f16x2(e1);
                    float2 fv1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                    float ns1 = __uint_as_float((uint32_t)sm.st.n_sf[t0][hb1] << 23);
                    a0[1][ti] = fmaf(fv1.x * ns1, __frcp_rn(1.0f + exp2f(c0[1][ti] * nlog2e_fp4)), a0[1][ti]);
                    a2[1][ti] = fmaf(fv1.y * ns1, __frcp_rn(1.0f + exp2f(c2[1][ti] * nlog2e_fp4)), a2[1][ti]);
                }
                if (t1 < cnt_b) {
                    uint16_t e0 = (uint16_t)sm.st.n8[t1][wr0] | ((uint16_t)sm.st.n8[t1][wr1] << 8);
                    uint32_t h0 = lt_e4m3x2_to_f16x2(e0);
                    float2 fv0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                    float ns0 = __uint_as_float((uint32_t)sm.st.n_sf[t1][hb0] << 23);
                    a1[0][ti] = fmaf(fv0.x * ns0, __frcp_rn(1.0f + exp2f(c1[0][ti] * nlog2e_fp4)), a1[0][ti]);
                    a3[0][ti] = fmaf(fv0.y * ns0, __frcp_rn(1.0f + exp2f(c3[0][ti] * nlog2e_fp4)), a3[0][ti]);
                    uint16_t e1 = (uint16_t)sm.st.n8[t1][64 + wr0] | ((uint16_t)sm.st.n8[t1][64 + wr1] << 8);
                    uint32_t h1 = lt_e4m3x2_to_f16x2(e1);
                    float2 fv1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                    float ns1 = __uint_as_float((uint32_t)sm.st.n_sf[t1][hb1] << 23);
                    a1[1][ti] = fmaf(fv1.x * ns1, __frcp_rn(1.0f + exp2f(c1[1][ti] * nlog2e_fp4)), a1[1][ti]);
                    a3[1][ti] = fmaf(fv1.y * ns1, __frcp_rn(1.0f + exp2f(c3[1][ti] * nlog2e_fp4)), a3[1][ti]);
                }
            }
        }
        __syncthreads();
    }
    if (active_w) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            int t0 = wn * 32 + ti * 8 + tid4 * 2, t1 = t0 + 1;
            if (t0 < cnt_b) {
                sm.acc[t0][wr0] = a0[0][ti]; sm.acc[t0][wr1] = a2[0][ti];
                sm.acc[t0][64 + wr0] = a0[1][ti]; sm.acc[t0][64 + wr1] = a2[1][ti];
            }
            if (t1 < cnt_b) {
                sm.acc[t1][wr0] = a1[0][ti]; sm.acc[t1][wr1] = a3[0][ti];
                sm.acc[t1][64 + wr0] = a1[1][ti]; sm.acc[t1][64 + wr1] = a3[1][ti];
            }
        }
    }
    __syncthreads();
    for (int t_loc = wid; t_loc < cnt_b; t_loc += 8) {
        int tg = tok_base + t_loc;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float v = 0.25f * sm.acc[t_loc][p * 32 + lane];
            if (dst != nullptr) {
                dst[(size_t)tg * 2048u + (size_t)(j_base + p * 32 + lane)] = v;
            }
            if (mx_x8 != nullptr) {
                float am = lt_warp_max(fabsf(v));
                uint8_t sf; float inv;
                lt_ue8m0_from_amax(am, sf, inv);
                float sv = v * inv;
                float sv_hi = __shfl_down_sync(0xffffffffu, sv, 1);
                if ((lane & 1) == 0) reinterpret_cast<uint16_t*>(mx_x8 + (size_t)tg * 2048u + (size_t)(j_base + p * 32))[lane >> 1] = lt_cvt_e4m3x2(sv, sv_hi);
                if (lane == 0) mx_sx8[lt_sf_swizzle_idx(tg, bi0 + p, k_sf_pad)] = sf;
            }
            if (mx_x4 != nullptr) {
                float am4 = fabsf(v);
                am4 = fmaxf(am4, __shfl_xor_sync(0xffffffffu, am4, 8));
                am4 = fmaxf(am4, __shfl_xor_sync(0xffffffffu, am4, 4));
                am4 = fmaxf(am4, __shfl_xor_sync(0xffffffffu, am4, 2));
                am4 = fmaxf(am4, __shfl_xor_sync(0xffffffffu, am4, 1));
                uint8_t sb4 = lt_cvt_ue4m3(fminf(am4 * (kLtGxFp4 / 6.0f), 448.0f));
                float sf4 = lt_e4m3_to_f32(sb4);
                float inv4 = (sf4 > 0.0f) ? (kLtGxFp4 / sf4) : 0.0f;
                float sv4 = v * inv4;
                float sv4_hi = __shfl_down_sync(0xffffffffu, sv4, 1);
                uint32_t b2 = (uint32_t)lt_cvt_e2m1x2(sv4, sv4_hi);
                uint32_t b2_2 = __shfl_down_sync(0xffffffffu, b2, 2);
                uint32_t b2_4 = __shfl_down_sync(0xffffffffu, b2, 4);
                uint32_t b2_6 = __shfl_down_sync(0xffffffffu, b2, 6);
                uint32_t w32 = b2 | (b2_2 << 8) | (b2_4 << 16) | (b2_6 << 24);
                uint32_t w32_hi = __shfl_down_sync(0xffffffffu, w32, 8);
                if ((lane & 15) == 0) {
                    int h4 = p * 2 + (lane >> 4);
                    reinterpret_cast<uint2*>(mx_x4 + (size_t)tg * 1024u + (size_t)(j_base >> 1))[h4] = make_uint2(w32, w32_hi);
                    mx_sx4[lt_sf_swizzle_idx(tg, (j_base >> 4) + h4, 128)] = sb4;
                }
            }
        }
    }
#endif
}

}

extern "C" {

int rad_cuda_gdn_state_f16_flag();

int rad_llm_qk_norm_rope_kv_multi(
    void* s_v, float* q, float* k, const float* v,
    const float* q_norm_w, const float* k_norm_w,
    uint16_t* const* kc_ptrs, uint16_t* const* vc_ptrs,
    const int* offsets, const int* lengths, const int* cap_ctxs,
    const int* d_pos, const int* d_kv_pos,
    int n_users, int max_ku, int n_head, int n_head_kv, int dh,
    int rope_dim, float rope_theta, float eps, int neox, float norm_offset, int store_kv)
{
    bool dev_p = (n_users < 0); int nu = dev_p ? -n_users : n_users;
    if (nu <= 0 || nu > 256 || max_ku <= 0 || dh > 256) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        LtKvMultiArgs16 args{};
        if (dev_p) {
            args.d_kc = reinterpret_cast<__half* const*>(kc_ptrs) + u0;
            args.d_vc = reinterpret_cast<__half* const*>(vc_ptrs) + u0;
        }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dev_p) { args.kc[i] = reinterpret_cast<__half*>(kc_ptrs[u]); args.vc[i] = reinterpret_cast<__half*>(vc_ptrs[u]); }
            args.off[i] = offsets[u]; args.len[i] = lengths[u]; args.cap[i] = cap_ctxs[u];
        }
        cu_qk_norm_rope_kv_multi_k<<<dim3(n_head + n_head_kv, max_ku, cnt), dim3(32), 0, s>>>(
            q, k, v, q_norm_w, k_norm_w, args, d_pos, d_kv_pos,
            cnt, n_head, n_head_kv, dh, rope_dim, rope_theta, eps, neox, norm_offset, store_kv);
    }
    return 0;
}

int rad_llm_gdn_recur_chain_multi_roll(
    void* s_v,
    const float* prev_qkv_raw, const float* prev_qkv_conv, const float* prev_alpha, const float* prev_beta,
    const int* d_prev_offs, const int* d_prev_accs,
    const float* qkv_raw, const float* conv_w, float* qkv_conv,
    const float* z, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    float* const* conv_ptrs, float* const* ssm_ptrs, const int* offsets, const int* lengths,
    float* out, int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_users, float eps)
{
    bool dev_p = (n_users < 0); int nu = dev_p ? -n_users : n_users;
    if (head_dim != 128 || d_conv != 4 || nu <= 0 || nu > 256) return 1;
    cudaStream_t s = (cudaStream_t)s_v; int sf16 = rad_cuda_gdn_state_f16_flag();
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        LtGdnRollArgs16 args{};
        if (dev_p) { args.d_conv = conv_ptrs + u0; args.d_ssm = ssm_ptrs + u0; }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dev_p) { args.conv[i] = conv_ptrs[u]; args.ssm[i] = ssm_ptrs[u]; }
            args.off[i] = offsets[u]; args.len[i] = lengths[u];
        }
        const int* po = d_prev_offs ? (d_prev_offs + u0) : nullptr;
        const int* pa = d_prev_accs ? (d_prev_accs + u0) : nullptr;
        cu_gdn_conv_silu_chain_multi_roll_k<<<dim3((conv_dim + 255) / 256, cnt), dim3(256), 0, s>>>(
            prev_qkv_raw, po, pa, qkv_raw, conv_w, args, qkv_conv, conv_dim, d_conv, cnt);
        cu_gdn_recur_chain_multi_roll_128_k<<<dim3(n_v_heads, cnt), dim3(512), 0, s>>>(
            prev_qkv_conv, prev_alpha, prev_beta, po, pa,
            qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, args, out,
            n_k_heads, n_v_heads, cnt, eps, sf16);
    }
    return 0;
}

static const float* g_lt_moe_live_wtop = nullptr;
static const float* g_lt_moe_last_wtop = nullptr;
void rad_cu_moe_slots_allow(const void* dst) { lt_ptr_add(g_lt_moe_allow, g_lt_moe_allow_n, dst); }
int rad_cu_moe_slots_can_defer(const void* dst) { return (dst && lt_bf16_out_enabled() && lt_ptr_has(g_lt_moe_allow, g_lt_moe_allow_n, dst)) ? 1 : 0; }
void rad_cu_moe_slots_clear() { g_lt_moe_live_dst = nullptr; g_lt_moe_live_slots = nullptr; g_lt_moe_live_topk = 0; g_lt_moe_live_wtop = nullptr; g_lt_moe_last_wtop = nullptr; }
void rad_cu_moe_slots_set_wtop(const float* d_wtop) { g_lt_moe_live_wtop = d_wtop; }
int rad_cu_moe_slots_defer(const void* dst, const void* slots_f16, int topk) {
    if (!dst || !slots_f16 || topk == 0 || !lt_bf16_out_enabled() || !lt_ptr_has(g_lt_moe_allow, g_lt_moe_allow_n, dst)) return 1;
    g_lt_moe_live_dst = dst;
    g_lt_moe_live_slots = reinterpret_cast<const __half*>(slots_f16);
    g_lt_moe_live_topk = topk;
    return 0;
}
const void* rad_cu_moe_slots_consume(const void* dst, int* topk_out) {
    if (dst && g_lt_moe_live_dst == dst && g_lt_moe_live_slots != nullptr) {
        const void* ret = g_lt_moe_live_slots;
        if (topk_out) *topk_out = g_lt_moe_live_topk;
        g_lt_moe_last_wtop = g_lt_moe_live_wtop;
        g_lt_moe_live_dst = nullptr; g_lt_moe_live_slots = nullptr; g_lt_moe_live_topk = 0; g_lt_moe_live_wtop = nullptr;
        return ret;
    }
    if (topk_out) *topk_out = 0;
    g_lt_moe_last_wtop = nullptr;
    return nullptr;
}

extern "C" uint8_t* rad_cu_get_hc_streams_fp8(const float* p, uint8_t** out_sf);
extern "C" void rad_llm_moe_overlap_begin(void* s_v);
extern "C" void rad_llm_moe_overlap_sync(void* s_v);

int rad_cuda_mxfp8_small_active() {
    return (mx_enabled() && mx_small_enabled()) ? 1 : 0;
}

void rad_llm_precompute_shared_gate(void* s_v, const float* norm_in, const float* gate_w, int k, int b) {
    g_mx_sh_gate_norm = nullptr;
    if (b >= 1024) rad_llm_moe_overlap_begin(s_v);
    if (!mx_enabled() || !mx_small_enabled() || k != 2048 || b < 1024 || !norm_in || !gate_w) return;
    if (g_mx_x8 == nullptr || g_mx_sx8 == nullptr || g_mx_lazy_f32 != norm_in || g_mx_x8_k != 2048 || g_mx_x8_b != b) return;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return;
    if ((size_t)b > g_mx_sh_gate_cap) {
        if (g_mx_sh_gate) cudaFree(g_mx_sh_gate);
        size_t alloc = (size_t)b > 16384u ? (size_t)b : 16384u;
        if (cudaMalloc(&g_mx_sh_gate, alloc * sizeof(float)) != cudaSuccess) {
            g_mx_sh_gate = nullptr; g_mx_sh_gate_cap = 0; return;
        }
        g_mx_sh_gate_cap = alloc;
    }
    cu_precompute_shared_gate_mxfp8_k<<<dim3(b), dim3(128), 0, s>>>(g_mx_x8, g_mx_sx8, 64, gate_w, g_mx_sh_gate, b);
    g_mx_sh_gate_norm = norm_in;
    g_mx_sh_gate_w = gate_w;
    g_mx_sh_gate_b = b;
}

int rad_cuda_hc_inject_norm_fast2048_off(
    void* s_v, float* streams, void* streams_bf16, const void* delta, int delta_bf16,
    const float* inject_g, const float* w_norm, void* norm_f16, int8_t* xi8_out, float* sx_out,
    int b_cnt, int tok_off, float eps)
{
    uint8_t* s_sf = nullptr;
    uint8_t* s_fp8 = rad_cu_get_hc_streams_fp8(streams, &s_sf);
    cu_hc_inject_norm_fast2048_k<<<dim3(b_cnt), dim3(128), 0, (cudaStream_t)s_v>>>(
        streams, streams_bf16, s_fp8, s_sf, delta, delta_bf16, inject_g, w_norm,
        reinterpret_cast<__half*>(norm_f16), xi8_out, sx_out, b_cnt, tok_off, eps);
    return 0;
}

int rad_cuda_hc_inject_norm_fast2048(
    void* s_v, float* streams, void* streams_bf16, const void* delta, int delta_bf16,
    const float* inject_g, const float* w_norm, void* norm_f16, int8_t* xi8_out, float* sx_out,
    int b_cnt, float eps)
{
    return rad_cuda_hc_inject_norm_fast2048_off(s_v, streams, streams_bf16, delta, delta_bf16, inject_g, w_norm, norm_f16, xi8_out, sx_out, b_cnt, 0, eps);
}

int rad_cuda_shared_gate_hc_inject_norm_fast2048_off(
    void* s_v, const float* norm_in, const uint8_t* n_mx8, const uint8_t* n_mxsf, int n_ksf_pad,
    const float* gate_w, const void* sh_out, int sh_bf16,
    const float* moe_accum, const void* slots_f16, int topk,
    float* streams, void* streams_bf16, const float* inject_g, const float* w_next,
    void* next_norm_f16, int8_t* xi8_out, float* sx_out, int b_cnt, int tok_off, float eps)
{
    uint8_t* s_sf = nullptr;
    uint8_t* s_fp8 = rad_cu_get_hc_streams_fp8(streams, &s_sf);
    const float* pg = (g_mx_sh_gate != nullptr && g_mx_sh_gate_norm == norm_in && g_mx_sh_gate_w == gate_w && g_mx_sh_gate_b >= tok_off + b_cnt) ? g_mx_sh_gate : nullptr;
    cu_shared_gate_hc_inject_norm_fast2048_k<<<dim3(b_cnt), dim3(128), 0, (cudaStream_t)s_v>>>(
        norm_in, n_mx8, n_mxsf, n_ksf_pad, pg, gate_w, sh_out, sh_bf16, moe_accum, reinterpret_cast<const __half*>(slots_f16), g_lt_moe_last_wtop, topk,
        streams, streams_bf16, s_fp8, s_sf, inject_g, w_next, reinterpret_cast<__half*>(next_norm_f16), xi8_out, sx_out, b_cnt, tok_off, eps);
    return 0;
}

int rad_cuda_shared_gate_hc_inject_norm_fast2048(
    void* s_v, const float* norm_in, const float* gate_w, const void* sh_out, int sh_bf16,
    const float* moe_accum, const void* slots_f16, int topk,
    float* streams, void* streams_bf16, const float* inject_g, const float* w_next,
    void* next_norm_f16, int8_t* xi8_out, float* sx_out, int b_cnt, float eps)
{
    const uint8_t* n_mx8 = nullptr;
    const uint8_t* n_mxsf = nullptr;
    int n_ksf_pad = 0;
    if (mx_enabled() && g_mx_x8 != nullptr && g_mx_sx8 != nullptr && g_mx_lazy_f32 == norm_in && g_mx_x8_k == 2048 && g_mx_x8_b == b_cnt) {
        n_mx8 = g_mx_x8;
        n_mxsf = g_mx_sx8;
        n_ksf_pad = 64;
    }
    return rad_cuda_shared_gate_hc_inject_norm_fast2048_off(
        s_v, norm_in, n_mx8, n_mxsf, n_ksf_pad, gate_w, sh_out, sh_bf16,
        moe_accum, slots_f16, topk, streams, streams_bf16, inject_g, w_next,
        next_norm_f16, xi8_out, sx_out, b_cnt, 0, eps);
}

int rad_cuda_shared_gate_hc_inject_only_fast(
    void* s_v, const float* norm_in, const float* gate_w, const void* sh_out, int sh_bf16,
    const float* moe_accum, const void* slots_f16, int topk,
    float* streams, const float* inject_g, int n_embd, int hc_mult, int b_cnt)
{
    const float* pg = (g_mx_sh_gate != nullptr && g_mx_sh_gate_norm == norm_in && g_mx_sh_gate_w == gate_w && g_mx_sh_gate_b >= b_cnt) ? g_mx_sh_gate : nullptr;
    cu_shared_gate_hc_inject_only_fast_k<<<dim3(b_cnt), dim3(128), 0, (cudaStream_t)s_v>>>(
        norm_in, pg, gate_w, sh_out, sh_bf16, moe_accum, reinterpret_cast<const __half*>(slots_f16), g_lt_moe_last_wtop, topk,
        streams, inject_g, n_embd, hc_mult, b_cnt);
    return 0;
}

int rad_cuda_qgate_matches_q(const float* q, int b) {
    return (g_lt_qgate_src != nullptr && g_lt_qgate_q == q && g_lt_qgate_b == b) ? 1 : 0;
}

int rad_cuda_qk_norm_rope_kv_bf16(
    void* s_v, float* q, const void* k, const void* v, int k_bf16, int v_bf16,
    const float* q_norm_w, const float* k_norm_w, uint16_t* kc, uint16_t* vc,
    const int* d_pos, const int* d_kv_pos, int b, int n_head, int n_head_kv, int dh,
    int rope_dim, int max_ctx, float rope_theta, float eps, int neox, float norm_offset)
{
    const __nv_bfloat16* qf = nullptr;
    if (g_lt_qgate_src != nullptr && g_lt_qgate_q == q && g_lt_qgate_nh == n_head && g_lt_qgate_dh == dh && g_lt_qgate_b == b) {
        qf = reinterpret_cast<const __nv_bfloat16*>(g_lt_qgate_src);
    }
    cu_qk_norm_rope_kv_bf16_k<<<dim3(n_head + n_head_kv, b), dim3(32), 0, (cudaStream_t)s_v>>>(
        q, qf, k, v, k_bf16, v_bf16, q_norm_w, k_norm_w,
        reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc),
        d_pos, d_kv_pos, b, n_head, n_head_kv, dh, rope_dim, max_ctx, rope_theta, eps, neox, norm_offset);
    return 0;
}

static bool lt_get_f32_pair_mxw(cudaStream_t s, const float* wa, const float* wb, int n_a, int n_b, int k, LtWeightEntry& out) {
    const uint8_t* key = reinterpret_cast<const uint8_t*>(wa);
    auto it = g_mx_w_cache.find(key);
    if (it != g_mx_w_cache.end() && it->second.n == n_a + n_b && it->second.k == k && it->second.is_fp4 == 0) {
        out = it->second;
        return true;
    }
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return false;
    int n_tot = n_a + n_b;
    int n_pad = (n_tot + 127) & ~127;
    int k_sf = k >> 5;
    int k_sf_pad = (k_sf + 3) & ~3;
    size_t w_bytes = (size_t)n_tot * (size_t)k;
    size_t sf_bytes = (size_t)n_pad * (size_t)k_sf_pad;
    uint8_t* wf = nullptr; uint8_t* sf = nullptr;
    if (cudaMalloc(&wf, w_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&sf, sf_bytes) != cudaSuccess) { cudaFree(wf); return false; }
    cudaMemsetAsync(sf, 127, sf_bytes, s);
    cu_f32_pair_to_mxfp8_swz_k<<<n_tot, 128, 0, s>>>(wa, wb, wf, sf, n_a, n_b, k, k_sf_pad);
    out = LtWeightEntry{wf, sf, 0, n_tot, k};
    g_mx_w_cache[key] = out;
    g_mx_w_bytes += w_bytes + sf_bytes;
    return true;
}

extern "C" int rad_cuda_gemm_f16w_f32x_m16_n32(void*, const __half*, const __half*, const float*, float*, float*, int, int, int, int);

int rad_cuda_try_gemm_f16w_f32x_prefill(
    void* s_v, const float* wa, const float* wb, const float* x, float* ya, float* yb,
    int n_a, int n_b, int k, int b)
{
    int n_tot = n_a + n_b;
    if (mx_sm_major() < 8 || b < 17 || (b < 65 && n_tot < 64) || n_tot <= 0 || n_tot > 512 || (k & 63) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    if (mx_enabled() && mx_small_enabled() && (wb != nullptr || mx_router_for_b(b)) && b >= 128 && (n_tot & 15) == 0 && g_mx_x8 != nullptr && g_mx_sx8 != nullptr && g_mx_lazy_f32 == x && g_mx_x8_k == k && g_mx_x8_b == b && (!wb || ((n_a & 3) == 0 && (n_b & 3) == 0))) {
        LtWeightEntry we;
        if (lt_get_f32_pair_mxw(s, wa, wb, n_a, n_b, k, we)) {
            int b_lt = (b + 15) & ~15;
            bool need_tmp = (wb != nullptr) || (b_lt != b);
            void* y_dst = ya;
            if (need_tmp) {
                size_t need_y = (size_t)b_lt * (size_t)n_tot * sizeof(float);
                uint8_t* yp = mx_grow_u8(g_mx_ypad, g_mx_ypad_cap, need_y, 2048ULL * 8192ULL * 4ULL);
                if (!yp) need_tmp = false;
                else y_dst = yp;
            }
            if ((!wb && (b_lt == b || y_dst != ya)) || (wb && y_dst != ya)) {
                if (run_lt_gemm(s, we.w, we.sf, g_mx_x8, g_mx_sx8, y_dst, n_tot, k, b_lt, false, false) == 0) {
                    if (wb != nullptr) {
                        size_t tot4 = (size_t)b * (size_t)(n_tot >> 2);
                        cu_split_pair_f32_k<<<(unsigned)((tot4 + 255u) / 256u), 256, 0, s>>>(
                            reinterpret_cast<const float*>(y_dst), ya, yb, n_a, n_b, b);
                    } else if (b_lt != b) {
                        cudaMemcpyAsync(ya, y_dst, (size_t)b * (size_t)n_a * sizeof(float), cudaMemcpyDeviceToDevice, s);
                    }
                    return 0;
                }
            }
        }
    }
    __half* wha = lt_get_f16w(s, wa, n_a, k);
    if (!wha) return 1;
    __half* whb = (wb && n_b > 0) ? lt_get_f16w(s, wb, n_b, k) : nullptr;
    if (wb && n_b > 0 && !whb) return 1;
    if (b <= 64) return rad_cuda_gemm_f16w_f32x_m16_n32(s_v, wha, whb, x, ya, yb, n_a, n_b, k, b);
    if (n_tot > 64 && n_tot <= 256 && b >= 256) {
        cu_gemm_f16w_f32x_n256_k<<<dim3((b + 63) / 64), dim3(256), 0, s>>>(wha, whb, x, ya, yb, n_a, n_b, k, b);
        return 0;
    }
    cu_gemm_f16w_f32x_wmma_k<<<dim3((n_tot + 63) / 64, (b + 63) / 64), dim3(256), 0, s>>>(
        wha, whb, x, ya, yb, n_a, n_b, k, b);
    return 0;
}

static int g_lt_bf16_no_delta = 0; int rad_cu_bf16_no_delta() { return g_lt_bf16_no_delta; }
int rad_cu_bf16_suppressed() { return g_lt_bf16_suppress; }
void rad_cu_bf16_allow(const void* p) { lt_ptr_add(g_lt_bf16_allow, g_lt_bf16_allow_n, p); }
int rad_cu_bf16_is_allowed(const void* p) { return lt_ptr_has(g_lt_bf16_allow, g_lt_bf16_allow_n, p) ? 1 : 0; }
void rad_cu_bf16_mark_live(const void* p) { lt_ptr_add(g_lt_bf16_live, g_lt_bf16_live_n, p); }
int rad_cu_bf16_consume(const void* p) { return lt_ptr_del(g_lt_bf16_live, g_lt_bf16_live_n, p); }
void rad_cu_bf16_clear_live(const void* p) { (void)lt_ptr_del(g_lt_bf16_live, g_lt_bf16_live_n, p); }
int rad_llm_bf16_suppress(int on) {
    if (on == 2) { g_lt_bf16_no_delta = 1; return 0; }
    g_lt_bf16_suppress = on ? 1 : 0; if (on) { g_lt_bf16_live_n = 0; g_lt_gdn_conv_dst = nullptr; g_lt_qgate_src = nullptr; rad_cu_moe_slots_clear(); } return 0;
}

void rad_cuda_gdn_conv_allow(const void* qkv_out) {
    if (qkv_out && g_lt_gdn_conv_allow_n < 8 && !lt_ptr_has(g_lt_gdn_conv_allow, g_lt_gdn_conv_allow_n, qkv_out)) {
        g_lt_gdn_conv_allow[g_lt_gdn_conv_allow_n++] = qkv_out;
    }
}

int rad_cuda_gdn_conv_consume_deferred(
    const void* qkv_out, const void** raw_out, const float** w_out, float** st_out, int* dim_out, int b)
{
    if (qkv_out && g_lt_gdn_conv_dst == qkv_out && g_lt_gdn_conv_b == b && g_lt_gdn_conv_raw != nullptr) {
        *raw_out = g_lt_gdn_conv_raw;
        *w_out = g_lt_gdn_conv_w;
        *st_out = g_lt_gdn_conv_st;
        *dim_out = g_lt_gdn_conv_dim;
        g_lt_gdn_conv_dst = nullptr;
        g_lt_gdn_conv_raw = nullptr;
        return 1;
    }
    g_lt_gdn_conv_dst = nullptr;
    g_lt_gdn_conv_raw = nullptr;
    return 0;
}

void rad_cuda_gdn_conv_tile_bf16(
    void* s_v, const void* qkv_raw_bf16, const float* conv_w, const float* conv_state,
    void* qkv_tile_bf16, int conv_dim, int t_start, int cur_b)
{
    cu_gdn_conv_silu_d4_bf16_tile_k<<<dim3((conv_dim + 255) / 256, (cur_b + 15) / 16), dim3(256), 0, (cudaStream_t)s_v>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw_bf16), conv_w, conv_state,
        reinterpret_cast<__nv_bfloat16*>(qkv_tile_bf16), conv_dim, t_start, cur_b);
}

void rad_cuda_gdn_conv_state_upd_bf16(
    void* s_v, const void* qkv_raw_bf16, float* conv_state, int conv_dim, int d_conv, int b)
{
    cu_gdn_conv_state_upd_bf16_k<<<dim3((conv_dim + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_raw_bf16), conv_state, conv_dim, d_conv, b);
}

void rad_cuda_gdn_conv_flush_if_deferred(void* s_v, const void* qkv_out, int b) {
    if (qkv_out && g_lt_gdn_conv_dst == qkv_out && g_lt_gdn_conv_raw != nullptr) {
        int cb = (g_lt_gdn_conv_b > 0) ? g_lt_gdn_conv_b : b;
        rad_cuda_gdn_conv_tile_bf16(s_v, g_lt_gdn_conv_raw, g_lt_gdn_conv_w, g_lt_gdn_conv_st, const_cast<void*>(qkv_out), g_lt_gdn_conv_dim, 0, cb);
        rad_cuda_gdn_conv_state_upd_bf16(s_v, g_lt_gdn_conv_raw, g_lt_gdn_conv_st, g_lt_gdn_conv_dim, 4, cb);
        lt_ptr_add(g_lt_bf16_live, g_lt_bf16_live_n, qkv_out);
        g_lt_gdn_conv_dst = nullptr;
        g_lt_gdn_conv_raw = nullptr;
    }
}

void rad_cuda_gdn_norm_gate_tile(
    void* s_v, const float* out_tile, float* out_f32_dst, const void* z_bf16, const float* ssm_norm,
    uint8_t* xf, uint8_t* sxf, int k_sf_pad, int n_v_heads, int head_dim, int t_start, int cur_b, float eps, int wf)
{
    cu_gdn_norm_gate_bf16z_tile_k<<<dim3((n_v_heads + 3) / 4, cur_b), dim3(128), 0, (cudaStream_t)s_v>>>(
        out_tile, out_f32_dst, reinterpret_cast<const __nv_bfloat16*>(z_bf16), ssm_norm,
        xf, sxf, k_sf_pad, n_v_heads, head_dim, t_start, cur_b, eps, wf);
}

int rad_cuda_gdn_conv_silu_bf16(
    void* s_v, const void* qkv_bf16, const float* conv_w, float* conv_state,
    void* qkv_out, int conv_dim, int d_conv, int b)
{
    if (d_conv != 4 || b < 32) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    g_lt_gdn_conv_dst = nullptr;
    g_lt_gdn_conv_raw = nullptr;
    if (b >= 128 && lt_bf16_out_enabled() && lt_ptr_has(g_lt_gdn_conv_allow, g_lt_gdn_conv_allow_n, qkv_out)) {
        cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &cstat) != cudaSuccess || cstat == cudaStreamCaptureStatusNone) {
            g_lt_gdn_conv_dst = qkv_out;
            g_lt_gdn_conv_raw = qkv_bf16;
            g_lt_gdn_conv_w = conv_w;
            g_lt_gdn_conv_st = conv_state;
            g_lt_gdn_conv_dim = conv_dim;
            g_lt_gdn_conv_b = b;
            lt_ptr_del(g_lt_bf16_live, g_lt_bf16_live_n, qkv_out);
            return 0;
        }
    }
    int out_bf16 = (b >= 128 && lt_bf16_out_enabled() && lt_ptr_has(g_lt_bf16_allow, g_lt_bf16_allow_n, qkv_out)) ? 1 : 0;
    lt_ptr_del(g_lt_bf16_live, g_lt_bf16_live_n, qkv_out);
    cu_gdn_conv_silu_d4_bf16_k<<<dim3((conv_dim + 255) / 256, (b + 15) / 16), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_bf16), conv_w, conv_state, qkv_out, conv_dim, b, out_bf16);
    cu_gdn_conv_state_upd_bf16_k<<<dim3((conv_dim + 255) / 256), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_bf16), conv_state, conv_dim, d_conv, b);
    if (out_bf16) lt_ptr_add(g_lt_bf16_live, g_lt_bf16_live_n, qkv_out);
    return 0;
}

static bool mx_alloc_x8(cudaStream_t s, int k, int b, uint8_t*& xf, uint8_t*& sxf, int& k_sf_pad) {
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return false;
    if (!mx_is_integrated() && g_mx_w_cache.empty()) {
        size_t fb = 0, tb = 0; if (g_mx_w_full || (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < (2200ULL << 20))) { g_mx_w_full = true; return false; }
    }
    int b_lt = (b + 15) & ~15, b_pad = (b_lt + 127) & ~127, k_sf = k >> 5;
    k_sf_pad = (k_sf + 3) & ~3;
    size_t need_x = (size_t)b_lt * (size_t)k, need_sx = (size_t)b_pad * (size_t)k_sf_pad;
    xf = mx_grow_u8(g_mx_x8, g_mx_x8_cap, need_x, 4096ULL * 8192ULL);
    sxf = mx_grow_u8(g_mx_sx8, g_mx_sx8_cap, need_sx, 4096ULL * 256ULL);
    if (!xf || !sxf) return false;
    if (b_pad != b || k_sf_pad != k_sf) cudaMemsetAsync(sxf, 127, need_sx, s);
    if (b_lt != b) cudaMemsetAsync(xf + (size_t)b * (size_t)k, 0, (size_t)(b_lt - b) * (size_t)k, s);
    return true;
}

int rad_cuda_gdn_norm_gate_begin(
    void* s_v, float* out_f32_dst, int n_v_heads, int head_dim, int b,
    uint8_t** out_xf, uint8_t** out_sxf, int* out_k_sf_pad, int* out_wf)
{
    int k = n_v_heads * head_dim, k_sf_pad = 0;
    uint8_t* xf = nullptr; uint8_t* sxf = nullptr;
    if (!mx_enabled() || head_dim != 128 || b < 128 || (k & 63) != 0) return 0;
    if (!mx_alloc_x8((cudaStream_t)s_v, k, b, xf, sxf, k_sf_pad)) return 0;
    int wf = (!mx_is_integrated() || mx_use_q4_fp4() || g_mx_w_full || g_mx_w_bytes >= (12ULL << 30) || ((b & 15) != 0 && g_lt_bf16_allow_n < 4)) ? 1 : 0;
    g_mx_pre_f32 = out_f32_dst; g_mx_pre_k = k; g_mx_pre_b = b;
    g_mx_x8_tag = nullptr; g_mx_x4_tag = nullptr; g_mx_lazy_xq = nullptr; g_mx_lazy_f32 = wf ? out_f32_dst : nullptr;
    *out_xf = xf; *out_sxf = sxf; *out_k_sf_pad = k_sf_pad; *out_wf = wf;
    return 1;
}

int rad_cuda_gdn_norm_gate_bf16z(
    void* s_v, float* out, const void* z_bf16, const float* ssm_norm,
    int n_v_heads, int head_dim, int b, float eps)
{
    cudaStream_t s = (cudaStream_t)s_v;
    g_mx_pre_f32 = nullptr;
    int k = n_v_heads * head_dim, k_sf_pad = 0;
    uint8_t* xf = nullptr; uint8_t* sxf = nullptr;
    if (mx_enabled() && head_dim == 128 && b >= 128 && (k & 63) == 0 && mx_alloc_x8(s, k, b, xf, sxf, k_sf_pad)) {
        int wf = (!mx_is_integrated() || mx_use_q4_fp4() || g_mx_w_full || g_mx_w_bytes >= (12ULL << 30) || ((b & 15) != 0 && g_lt_bf16_allow_n < 4)) ? 1 : 0;
        cu_gdn_norm_gate_bf16z_k<<<dim3((n_v_heads + 3) / 4, b), dim3(128), 0, s>>>(
            out, reinterpret_cast<const __nv_bfloat16*>(z_bf16), ssm_norm, xf, sxf, k_sf_pad, n_v_heads, head_dim, b, eps, wf);
        g_mx_pre_f32 = out; g_mx_pre_k = k; g_mx_pre_b = b;
        g_mx_x8_tag = nullptr; g_mx_x4_tag = nullptr; g_mx_lazy_xq = nullptr; g_mx_lazy_f32 = wf ? out : nullptr;
        return 0;
    }
    cu_gdn_norm_gate_bf16z_k<<<dim3((n_v_heads + 3) / 4, b), dim3(128), 0, s>>>(
        out, reinterpret_cast<const __nv_bfloat16*>(z_bf16), ssm_norm, nullptr, nullptr, 0, n_v_heads, head_dim, b, eps, 1);
    return 0;
}

int rad_cuda_elem_gate_mul_mxfp8(void* s_v, float* attn_out, const float* gate, int n, int b) {
    const __nv_bfloat16* gbf = nullptr;
    int gdh = 0;
    if (g_lt_qgate_src != nullptr && g_lt_qgate_g == gate && g_lt_qgate_b == b && n == g_lt_qgate_nh * g_lt_qgate_dh) {
        gbf = reinterpret_cast<const __nv_bfloat16*>(g_lt_qgate_src);
        gdh = g_lt_qgate_dh;
        g_lt_qgate_src = nullptr;
    }
    if (!mx_enabled() || b < 128 || (n & 63) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    uint8_t* xf = nullptr; uint8_t* sxf = nullptr; int k_sf_pad = 0;
    if (!mx_alloc_x8(s, n, b, xf, sxf, k_sf_pad)) return 1;
    int wf = (!mx_is_integrated() || mx_use_q4_fp4() || g_mx_w_full || g_mx_w_bytes >= (12ULL << 30) || ((b & 15) != 0 && g_lt_bf16_allow_n < 4)) ? 1 : 0;
    cu_elem_gate_mul_mxfp8_k<<<dim3((n + 511) / 512, b), dim3(128), 0, s>>>(attn_out, gate, gbf, gdh, xf, sxf, k_sf_pad, n, b, wf);
    g_mx_pre_f32 = attn_out; g_mx_pre_k = n; g_mx_pre_b = b;
    g_mx_x8_tag = nullptr; g_mx_x4_tag = nullptr; g_mx_lazy_xq = nullptr; g_mx_lazy_f32 = wf ? attn_out : nullptr;
    return 0;
}

int rad_cuda_mxfp8_prepare_x8(
    void* s_v, const void* xq_tag, const float* f32_src, int k, int b,
    uint8_t** out_x8, uint8_t** out_sx8, int* out_k_sf_pad)
{
    if (!mx_enabled() || b < 128 || (k & 63) != 0 || !xq_tag) return 0;
    uint8_t* xf = nullptr; uint8_t* sxf = nullptr; int k_sf_pad = 0;
    if (!mx_alloc_x8((cudaStream_t)s_v, k, b, xf, sxf, k_sf_pad)) return 0;
    g_mx_x8_tag = xq_tag; g_mx_x8_k = k; g_mx_x8_b = b; g_mx_x4_tag = nullptr; g_mx_pre_f32 = nullptr;
    g_mx_lazy_f32 = f32_src; g_mx_lazy_xq = xq_tag; g_mx_lazy_k = k; g_mx_lazy_b = b;
    *out_x8 = xf; *out_sx8 = sxf; *out_k_sf_pad = k_sf_pad;
    return 1;
}

int rad_cuda_q_gate_split_bf16(
    void* s_v, const void* q_full_bf16, float* q_out, float* gate_out,
    int n_head, int dh, int b)
{
    g_lt_qgate_src = nullptr;
    if (mx_enabled() && b >= 128 && dh == 256 && ((n_head * dh) & 63) == 0) {
        cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing((cudaStream_t)s_v, &cstat) != cudaSuccess || cstat == cudaStreamCaptureStatusNone) {
            g_lt_qgate_src = q_full_bf16;
            g_lt_qgate_q = q_out;
            g_lt_qgate_g = gate_out;
            g_lt_qgate_nh = n_head;
            g_lt_qgate_dh = dh;
            g_lt_qgate_b = b;
            return 0;
        }
    }
    int tot4 = n_head * (dh >> 2);
    cu_q_gate_split_bf16_k<<<dim3((tot4 + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_full_bf16), q_out, gate_out, n_head, dh, b);
    return 0;
}

int rad_cuda_act_mul_q8_bf16(
    void* s_v, const void* gate_p, const void* up_p, float* out_f32, void* out_q8,
    int n, int b, int act_kind, int write_q8, int g_bf16, int u_bf16)
{
    int nblk = n >> 5, k_sf_pad = 0; uint8_t* xf = nullptr; uint8_t* sxf = nullptr;
    cudaStream_t s = (cudaStream_t)s_v;
    if (mx_enabled() && write_q8 && out_q8 != nullptr && (out_f32 != nullptr || (!mx_use_q4_fp4() && mx_is_integrated() && !g_mx_w_full && g_mx_w_bytes < (12ULL << 30))) && b >= 128 && (n & 63) == 0 && (b & 15) == 0 && mx_alloc_x8(s, n, b, xf, sxf, k_sf_pad)) {
        cu_act_mul_q8_bf16_k<<<dim3((nblk + 3) / 4, b), dim3(128), 0, s>>>(gate_p, up_p, out_f32, nullptr, xf, sxf, k_sf_pad, n, b, act_kind, 0, g_bf16, u_bf16);
        g_mx_x8_tag = out_q8; g_mx_x8_k = n; g_mx_x8_b = b; g_mx_x4_tag = nullptr; g_mx_pre_f32 = nullptr;
        g_mx_lazy_f32 = out_f32; g_mx_lazy_xq = out_q8; g_mx_lazy_k = n; g_mx_lazy_b = b;
        return 0;
    }
    cu_act_mul_q8_bf16_k<<<dim3((nblk + 3) / 4, b), dim3(128), 0, s>>>(gate_p, up_p, out_f32, reinterpret_cast<q8_1_blk_mx*>(out_q8), nullptr, nullptr, 0, n, b, act_kind, write_q8, g_bf16, u_bf16);
    return 0;
}

void rad_cuda_mxfp8_invalidate_x(const void* xq) {
    if (xq == nullptr || g_mx_x8_tag == xq) g_mx_x8_tag = nullptr;
    if (xq == nullptr || g_mx_x4_tag == xq) g_mx_x4_tag = nullptr;
    if (xq == nullptr || g_mx_lazy_xq == xq) { g_mx_lazy_xq = nullptr; g_mx_lazy_f32 = nullptr; }
    if (xq == nullptr) g_mx_pre_f32 = nullptr;
}

const float* rad_cuda_mxfp8_take_lazy_f32(const void* xq, int k, int b) {
    if (g_mx_lazy_xq != nullptr && g_mx_lazy_xq == xq && g_mx_lazy_f32 != nullptr && g_mx_lazy_k == k && g_mx_lazy_b == b) {
        const float* src = g_mx_lazy_f32;
        g_mx_lazy_xq = nullptr;
        g_mx_lazy_f32 = nullptr;
        return src;
    }
    return nullptr;
}

int rad_cuda_try_quantize_f32_to_mxfp8(void* s_v, const float* x, void* y_tag, int k, int b) {
    if (!mx_enabled() || b < 128 || (k & 63) != 0 || !x || !y_tag) return 1;
    if (g_mx_pre_f32 == x && g_mx_pre_k == k && g_mx_pre_b == b) {
        g_mx_x8_tag = y_tag; g_mx_x8_k = k; g_mx_x8_b = b; g_mx_x4_tag = nullptr; g_mx_pre_f32 = nullptr;
        if (g_mx_lazy_f32 == x) { g_mx_lazy_xq = y_tag; g_mx_lazy_k = k; g_mx_lazy_b = b; } else { g_mx_lazy_xq = nullptr; g_mx_lazy_f32 = nullptr; }
        return 0;
    }
    g_mx_pre_f32 = nullptr;
    uint8_t* xf = nullptr; uint8_t* sxf = nullptr; int k_sf_pad = 0;
    if (!mx_alloc_x8((cudaStream_t)s_v, k, b, xf, sxf, k_sf_pad)) return 1;
    cu_f32_to_mxfp8_swz_k<<<dim3(((k >> 5) + 3) / 4, b), dim3(128), 0, (cudaStream_t)s_v>>>(x, xf, sxf, k, b, k_sf_pad);
    g_mx_x8_tag = y_tag; g_mx_x8_k = k; g_mx_x8_b = b; g_mx_x4_tag = nullptr;
    g_mx_lazy_f32 = x; g_mx_lazy_xq = y_tag; g_mx_lazy_k = k; g_mx_lazy_b = b;
    return 0;
}

int rad_cu_get_mx_x8_for_f32(
    const float* x_f32, int k, int b, const uint8_t** out_x8, const uint8_t** out_sx8, int* out_k_sf_pad)
{
    if (x_f32 != nullptr && g_mx_x8 != nullptr && g_mx_sx8 != nullptr &&
        g_mx_lazy_f32 == x_f32 && g_mx_x8_k == k && g_mx_x8_b == b && (k & 31) == 0) {
        *out_x8 = g_mx_x8;
        *out_sx8 = g_mx_sx8;
        *out_k_sf_pad = ((k >> 5) + 3) & ~3;
        return 1;
    }
    return 0;
}

void rad_cu_nvfp4_allow_w(const void* w) {
    if (w && g_mx_nvfp4_allow_n < 512 && !mx_ptr_has128(g_mx_nvfp4_allow, g_mx_nvfp4_allow_n, w)) {
        g_mx_nvfp4_allow[g_mx_nvfp4_allow_n++] = w;
    }
}

void rad_llm_nvfp4_allow_w(const void* w) {
    rad_cu_nvfp4_allow_w(w);
}

void rad_cuda_mxfp8_clear_cache() {
    for (auto& kv : g_mx_w_cache) { if (kv.second.w) cudaFree(kv.second.w); if (kv.second.sf) cudaFree(kv.second.sf); }
    g_mx_w_cache.clear();
    for (auto& kv : g_mx_w4_cache) { if (kv.second.w) cudaFree(kv.second.w); if (kv.second.sf) cudaFree(kv.second.sf); }
    g_mx_w4_cache.clear(); g_mx_w_bytes = 0; g_mx_w_full = false;
    for (auto& kv : g_hc_mx_wd_cache) { if (kv.second.w) cudaFree(kv.second.w); if (kv.second.sf) cudaFree(kv.second.sf); }
    g_hc_mx_wd_cache.clear();
    for (auto& kv : g_hc_mx_winj_cache) if (kv.second) cudaFree(kv.second);
    g_hc_mx_winj_cache.clear();
    for (auto& kv : g_hc_mx_wu_cache) { if (kv.second.w) cudaFree(kv.second.w); if (kv.second.sf) cudaFree(kv.second.sf); }
    g_hc_mx_wu_cache.clear();
    g_mx_x8_tag = nullptr; g_mx_x4_tag = nullptr; g_mx_lazy_xq = nullptr; g_mx_lazy_f32 = nullptr; g_mx_pre_f32 = nullptr;
    for (auto& kv : g_lt_f16w_cache) if (kv.second) cudaFree(kv.second);
    g_lt_f16w_cache.clear();
    g_lt_bf16_allow_n = 0; g_lt_bf16_live_n = 0; g_lt_moe_allow_n = 0; g_mx_nvfp4_allow_n = 0;
    g_lt_gdn_conv_allow_n = 0; g_lt_gdn_conv_dst = nullptr; g_lt_gdn_conv_raw = nullptr;
    g_lt_qgate_src = nullptr;
    g_mx_sh_gate_norm = nullptr;
    rad_cu_moe_slots_clear();
}

int rad_cuda_try_gemm_q8_mxfp8(
    void* s_v, const uint8_t* w, const void* xq, float* y, int n, int k, int b, int is_q8)
{
    lt_ptr_del(g_lt_bf16_live, g_lt_bf16_live_n, y);
    bool allow_y = lt_ptr_has(g_lt_bf16_allow, g_lt_bf16_allow_n, y);
    if (!mx_enabled() || (g_mx_w_full && g_mx_w_cache.empty()) || b < 128 || (k & 63) != 0 || (n & 15) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return 1;
    LtWeightEntry we;
    if (!get_lt_w(s, w, n, k, is_q8 != 0, b, we)) return 1;
    bool out_bf16 = lt_bf16_out_enabled() && allow_y;
    int b_lt = (b + 15) & ~15, b_pad = (b_lt + 127) & ~127, rc = 1;
    bool pad_y = (b_lt != b && !allow_y);
    void* y_dst = y;
    if (pad_y) {
        size_t need_y = (size_t)b_lt * (size_t)n * sizeof(float);
        uint8_t* yp = mx_grow_u8(g_mx_ypad, g_mx_ypad_cap, need_y, 2048ULL * 8192ULL * 4ULL);
        if (!yp) return 1;
        y_dst = yp;
    }
    if (we.is_fp4) {
        int k_sf = k >> 4, k_sf_pad = (k_sf + 3) & ~3;
        size_t need_x = (size_t)b_lt * (size_t)(k >> 1), need_sx = (size_t)b_pad * (size_t)k_sf_pad;
        uint8_t* xf = mx_grow_u8(g_mx_x4, g_mx_x4_cap, need_x, 4096ULL * 4096ULL);
        uint8_t* sxf = mx_grow_u8(g_mx_sx4, g_mx_sx4_cap, need_sx, 4096ULL * 512ULL);
        if (!xf || !sxf) return 1;
        if (g_mx_x4_tag != xq || g_mx_x4_k != k || g_mx_x4_b != b) {
            if (b_pad != b || k_sf_pad != k_sf) cudaMemsetAsync(sxf, 0, need_sx, s);
            if (b_lt != b) cudaMemsetAsync(xf + (size_t)b * (size_t)(k >> 1), 0, (size_t)(b_lt - b) * (size_t)(k >> 1), s);
            if (g_mx_x8 != nullptr && g_mx_sx8 != nullptr && g_mx_x8_tag == xq && g_mx_x8_k == k && g_mx_x8_b == b) {
                int k_sf8_pad = ((k >> 5) + 3) & ~3;
                cu_mxfp8_to_nvfp4_swz_k<<<b, 128, 0, s>>>(g_mx_x8, g_mx_sx8, xf, sxf, k, b, k_sf8_pad, k_sf_pad);
            } else if (g_mx_lazy_xq == xq && g_mx_lazy_f32 != nullptr && g_mx_lazy_k == k && g_mx_lazy_b == b) {
                cu_f32_to_nvfp4_swz_k<<<b, 256, 0, s>>>(g_mx_lazy_f32, xf, sxf, k, b, k_sf_pad);
            } else {
                cu_q8_1_to_nvfp4_swz_k<<<b, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_mx*>(xq), xf, sxf, k, b, k_sf_pad);
            }
            g_mx_x4_tag = xq; g_mx_x4_k = k; g_mx_x4_b = b;
        }
        rc = run_lt_gemm(s, we.w, we.sf, xf, sxf, y_dst, n, k, b_lt, true, out_bf16);
    } else {
        int k_sf = k >> 5, k_sf_pad = (k_sf + 3) & ~3;
        size_t need_x = (size_t)b_lt * (size_t)k, need_sx = (size_t)b_pad * (size_t)k_sf_pad;
        uint8_t* xf = mx_grow_u8(g_mx_x8, g_mx_x8_cap, need_x, 4096ULL * 8192ULL);
        uint8_t* sxf = mx_grow_u8(g_mx_sx8, g_mx_sx8_cap, need_sx, 4096ULL * 256ULL);
        if (!xf || !sxf) return 1;
        if (g_mx_x8_tag != xq || g_mx_x8_k != k || g_mx_x8_b != b) {
            g_mx_pre_f32 = nullptr;
            if (b_pad != b || k_sf_pad != k_sf) cudaMemsetAsync(sxf, 127, need_sx, s);
            if (b_lt != b) cudaMemsetAsync(xf + (size_t)b * (size_t)k, 0, (size_t)(b_lt - b) * (size_t)k, s);
            cu_q8_1_to_mxfp8_swz_k<<<dim3((k_sf + 3) / 4, b), dim3(128), 0, s>>>(reinterpret_cast<const q8_1_blk_mx*>(xq), xf, sxf, k, b, k_sf_pad);
            g_mx_x8_tag = xq; g_mx_x8_k = k; g_mx_x8_b = b;
        }
        rc = run_lt_gemm(s, we.w, we.sf, xf, sxf, y_dst, n, k, b_lt, false, out_bf16);
    }
    if (rc == 0 && pad_y) cudaMemcpyAsync(y, y_dst, (size_t)b * (size_t)n * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (rc == 0 && out_bf16) lt_ptr_add(g_lt_bf16_live, g_lt_bf16_live_n, y);
    return rc;
}

int rad_cuda_hc_ring_prefill_mxfp8(
    void* s_v, int is_shared_moe,
    const float* norm_in, const float* gate_w, const void* delta_or_sh, int d_bf,
    const float* moe_accum, const void* slots_f16, int topk,
    float* streams, void* sb16, float* inject_g, const float* w_norm,
    const uint8_t* w_down, int down_is_q8, int down_n_out, int low_rank,
    const uint8_t* w_up, int up_is_q8,
    float* dst, uint8_t* mx_x8, uint8_t* mx_sx8, int mx_ksf,
    int b, int tile, float eps, int no_f32)
{
    if (!hc_ring_mxfp8_enabled() || !lt_ensure_handle() || low_rank != 256 || down_n_out < 260 || down_n_out > 384 || (tile < b && (tile & 127) != 0)) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    LtWeightEntry wd, wu;
    const __half* w_inj = nullptr;
    if (!get_hc_mx_wd(s, w_down, down_n_out, down_is_q8 != 0, wd, &w_inj)) return 1;
    if (!get_hc_mx_wu(s, w_up, low_rank, up_is_q8 != 0, wu)) return 1;
    int tile_pad = (tile + 127) & ~127;
    uint8_t* x8 = mx_grow_u8(g_hc_ring_x8, g_hc_ring_x8_cap, (size_t)tile_pad * 8192u, 1024ULL * 8192ULL);
    uint8_t* x4 = wd.is_fp4 ? mx_grow_u8(g_hc_ring_x4, g_hc_ring_x4_cap, (size_t)tile_pad * 4096u, 1024ULL * 4096ULL) : nullptr;
    uint8_t* xsf = mx_grow_u8(g_hc_ring_xsf, g_hc_ring_xsf_cap, (size_t)tile_pad * (wd.is_fp4 ? 512u : 256u), 1024ULL * 512ULL);
    uint8_t* xsfl = mx_grow_u8(g_hc_ring_xsfl, g_hc_ring_xsfl_cap, (size_t)tile_pad * 256u, 1024ULL * 256ULL);
    uint8_t* y16 = mx_grow_u8(g_hc_ring_y16, g_hc_ring_y16_cap, (size_t)tile_pad * (size_t)wd.n * 2u, 1024ULL * 512ULL * 2ULL);
    uint8_t* lr8 = mx_grow_u8(g_hc_ring_lr8, g_hc_ring_lr8_cap, (size_t)tile_pad * 256u, 1024ULL * 256ULL);
    uint8_t* lrsf = mx_grow_u8(g_hc_ring_lrsf, g_hc_ring_lrsf_cap, (size_t)tile_pad * (wu.is_fp4 ? 16u : 8u), 1024ULL * 16ULL);
    if (!x8 || (wd.is_fp4 && !x4) || !xsf || !xsfl || !y16 || !lr8 || !lrsf) return 1;

    uint8_t* sf8 = nullptr;
    uint8_t* sfp8 = rad_cu_get_hc_streams_fp8(streams, &sf8);
    const uint8_t* n_mx8 = nullptr; const uint8_t* n_mxsf = nullptr; int n_ksf_pad = 0;
    const float* pre_g = nullptr;
    if (is_shared_moe) {
        rad_llm_moe_overlap_sync(s_v);
        (void)rad_cu_get_mx_x8_for_f32(norm_in, 2048, b, &n_mx8, &n_mxsf, &n_ksf_pad);
        if (g_mx_sh_gate != nullptr && g_mx_sh_gate_norm == norm_in && g_mx_sh_gate_w == gate_w && g_mx_sh_gate_b >= b) {
            pre_g = g_mx_sh_gate;
        }
    }
    uint8_t* mx_x4_base = nullptr;
    uint8_t* mx_sx4_base = nullptr;
    bool fuse_x4 = (wu.is_fp4 || hc_up_m128_enabled()) && mx_q8_nvfp4_enabled() && b >= 2048 && mx_x8 == g_mx_x8 && g_mx_x8_tag != nullptr && g_mx_x8_k == 2048 && g_mx_x8_b == b;
    if (fuse_x4) {
        int b_lt = (b + 15) & ~15, b_pad = (b_lt + 127) & ~127;
        size_t need_x4 = (size_t)b_lt * 1024u, need_sx4 = (size_t)b_pad * 128u;
        mx_x4_base = mx_grow_u8(g_mx_x4, g_mx_x4_cap, need_x4, 4096ULL * 4096ULL);
        mx_sx4_base = mx_grow_u8(g_mx_sx4, g_mx_sx4_cap, need_sx4, 4096ULL * 512ULL);
        if (mx_x4_base && mx_sx4_base) {
            if (b_pad != b) cudaMemsetAsync(mx_sx4_base, 0, need_sx4, s);
            if (b_lt != b) cudaMemsetAsync(mx_x4_base + (size_t)b * 1024u, 0, (size_t)(b_lt - b) * 1024u, s);
        } else {
            fuse_x4 = false;
            mx_x4_base = nullptr;
            mx_sx4_base = nullptr;
        }
    }
    for (int off = 0; off < b; off += tile) {
        int cur = (b - off < tile) ? (b - off) : tile;
        int cur_pad = (cur + 127) & ~127;
        if (is_shared_moe) {
            cu_shared_gate_hc_inject_norm_mxfp8_k<<<cur_pad, 128, 0, s>>>(
                norm_in, n_mx8, n_mxsf, n_ksf_pad, pre_g, gate_w, delta_or_sh, d_bf,
                moe_accum, reinterpret_cast<const __half*>(slots_f16), g_lt_moe_last_wtop, topk,
                streams, sb16, sfp8, sf8, inject_g, w_norm, w_inj, x8, x4, xsf, xsfl, cur, cur_pad, off, eps);
        } else {
            cu_hc_inject_norm_mxfp8_k<<<cur_pad, 128, 0, s>>>(
                streams, sb16, sfp8, sf8, delta_or_sh, d_bf, inject_g, w_norm, w_inj, x8, x4, xsf, xsfl, cur, cur_pad, off, eps);
        }
        if (run_lt_gemm(s, wd.w, wd.sf, wd.is_fp4 ? x4 : x8, xsf, y16, wd.n, 8192, cur_pad, wd.is_fp4 != 0, true) != 0) return 1;
        float* dst_sl = no_f32 ? nullptr : (dst + (size_t)off * 2048u);
        uint8_t* mx_sl = mx_x8 + (size_t)off * 2048u;
        uint8_t* mxsf_sl = mx_sx8 + (size_t)(off >> 7) * (size_t)(mx_ksf >> 2) * 512u;
        uint8_t* mx4_sl = fuse_x4 ? (mx_x4_base + (size_t)off * 1024u) : nullptr;
        uint8_t* mxsf4_sl = fuse_x4 ? (mx_sx4_base + (size_t)(off >> 7) * 32u * 512u) : nullptr;
        if (wu.is_fp4) {
            cu_hc_bf16_silu_inject_nvfp4_k<<<cur, 256, 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(y16), w_inj ? nullptr : (inject_g + (size_t)off * 4u), lr8, lrsf, wd.n, low_rank, cur);
            cu_hc_up_collapse_nvfp4_m128_k<<<dim3(16, (cur + 63) / 64), dim3(256), 0, s>>>(
                wu.w, wu.sf, lr8, lrsf, x8, xsfl, dst_sl, mx_sl, mxsf_sl, mx4_sl, mxsf4_sl, mx_ksf, cur);
        } else {
            cu_hc_bf16_silu_inject_mxfp8_k<<<cur, 256, 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(y16), w_inj ? nullptr : (inject_g + (size_t)off * 4u), lr8, lrsf, wd.n, low_rank, cur);
            if (hc_up_m128_enabled()) {
                cu_hc_up_collapse_mxfp8_m128_k<<<dim3(16, (cur + 63) / 64), dim3(256), 0, s>>>(
                    wu.w, wu.sf, lr8, lrsf, x8, xsfl, dst_sl, mx_sl, mxsf_sl, mx4_sl, mxsf4_sl, mx_ksf, cur);
            } else {
                cu_hc_up_collapse_mxfp8_k<<<dim3(32, (cur + 63) / 64), dim3(256), 0, s>>>(
                    wu.w, wu.sf, lr8, lrsf, x8, xsfl, dst_sl, mx_sl, mxsf_sl, mx_ksf, cur);
            }
        }
    }
    if (fuse_x4) {
        g_mx_x4_tag = g_mx_x8_tag;
        g_mx_x4_k = 2048;
        g_mx_x4_b = b;
    }
    return 0;
}

}
