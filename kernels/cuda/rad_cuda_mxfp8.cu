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

static constexpr float kLtGwFp4 = 16.0f;
static constexpr float kLtGxFp4 = 2.0f;
static constexpr float kLtAlphaFp4 = 1.0f / (kLtGwFp4 * kLtGxFp4);

static cublasLtHandle_t g_lt_h = nullptr;
static void* g_lt_ws = nullptr;
static constexpr size_t kLtWsBytes = 32ULL << 20;
static std::unordered_map<const uint8_t*, LtWeightEntry> g_mx_w_cache;
static std::unordered_map<uint64_t, LtAlgoEntry> g_lt_algo_cache;
static size_t g_mx_w_bytes = 0;

static uint8_t* g_mx_x8 = nullptr;
static size_t g_mx_x8_cap = 0;
static uint8_t* g_mx_sx8 = nullptr;
static size_t g_mx_sx8_cap = 0;
static const void* g_mx_x8_tag = nullptr;
static int g_mx_x8_k = 0;
static int g_mx_x8_b = 0;
static const float* g_mx_lazy_f32 = nullptr;
static const void* g_mx_lazy_xq = nullptr;
static int g_mx_lazy_k = 0;
static int g_mx_lazy_b = 0;
static std::unordered_map<const float*, __half*> g_lt_f16w_cache;

static uint8_t* g_mx_x4 = nullptr;
static size_t g_mx_x4_cap = 0;
static uint8_t* g_mx_sx4 = nullptr;
static size_t g_mx_sx4_cap = 0;
static const void* g_mx_x4_tag = nullptr;
static int g_mx_x4_k = 0;
static int g_mx_x4_b = 0;

static const void* g_lt_bf16_allow[16] = {};
static int g_lt_bf16_allow_n = 0;
static const void* g_lt_bf16_live[16] = {};
static int g_lt_bf16_live_n = 0;
static const void* g_lt_moe_allow[8] = {};
static int g_lt_moe_allow_n = 0;
static const void* g_lt_moe_live_dst = nullptr;
static const __half* g_lt_moe_live_slots = nullptr;
static int g_lt_moe_live_topk = 0;
static int g_lt_bf16_suppress = 0;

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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
static __device__ __forceinline__ uint16_t lt_cvt_e4m3x2(float a, float b) {
    uint16_t r;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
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
        W_sf[lt_sf_swizzle_idx(row, bi, k_sf_pad)] = sf;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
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
        W_sf[lt_sf_swizzle_idx(row, bi, k_sf_pad)] = sf;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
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
        W_sf[lt_sf_swizzle_idx(row, bi * 2, k_sf_pad)] = sb0;
        W_sf[lt_sf_swizzle_idx(row, bi * 2 + 1, k_sf_pad)] = sb1;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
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

__global__ void cu_q8_1_to_nvfp4_swz_k(
    const q8_1_blk_mx* __restrict__ Xq,
    uint8_t* __restrict__ X_fp4,
    uint8_t* __restrict__ X_sf,
    int k, int b_cnt, int k_sf_pad)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)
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

static bool get_lt_w(cudaStream_t s, const uint8_t* w, int n, int k, bool is_q8, LtWeightEntry& out) {
    auto it = g_mx_w_cache.find(w);
    if (it != g_mx_w_cache.end()) {
        out = it->second;
        return true;
    }
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) {
        return false;
    }
    bool use_fp4 = (!is_q8) && mx_use_q4_fp4();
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
    if (g_mx_w_bytes + w_bytes + sf_bytes > cap || !room_ok) return false;
    uint8_t* wf = nullptr;
    uint8_t* sf = nullptr;
    if (cudaMalloc(&wf, w_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&sf, sf_bytes) != cudaSuccess) {
        cudaFree(wf);
        return false;
    }
    cudaMemsetAsync(sf, use_fp4 ? 0x00 : 127, sf_bytes, s);
    if (is_q8) {
        cu_q8_0_to_mxfp8_swz_k<<<n, 128, 0, s>>>(w, wf, sf, n, k, k_sf_pad);
    } else if (use_fp4) {
        cu_q4_soa_to_nvfp4_swz_k<<<n, 128, 0, s>>>(w, wf, sf, n, k, k_sf_pad);
    } else {
        cu_q4_soa_to_mxfp8_swz_k<<<n, 128, 0, s>>>(w, wf, sf, n, k, k_sf_pad);
    }
    out = LtWeightEntry{wf, sf, use_fp4 ? 1 : 0, n, k};
    g_mx_w_cache[w] = out;
    g_mx_w_bytes += w_bytes + sf_bytes;
    return true;
}

static int run_lt_gemm(
    cudaStream_t s, const void* w_ptr, const void* sw_ptr,
    const void* x_ptr, const void* sx_ptr, void* y_ptr,
    int n, int k, int b, bool is_fp4, bool out_bf16)
{
    if (!lt_ensure_handle()) return 1;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return 1;
    cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t sm = is_fp4
        ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
        : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw_ptr, sizeof(sw_ptr));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx_ptr, sizeof(sx_ptr));

    cudaDataType_t in_dt = is_fp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
    cudaDataType_t out_dt = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    cublasLtMatrixLayoutCreate(&lA, in_dt, k, n, k);
    cublasLtMatrixLayoutCreate(&lB, in_dt, k, b, k);
    cublasLtMatrixLayoutCreate(&lC, out_dt, n, b, n);

    int b_key = (b >= 1024) ? 4096 : ((b >= 256) ? 512 : 128);
    uint64_t key = ((uint64_t)(is_fp4 ? 1 : 0) << 62) | ((uint64_t)(out_bf16 ? 1 : 0) << 61)
        | ((uint64_t)(n & 0xfffff) << 40) | ((uint64_t)(k & 0xfffff) << 20) | (uint64_t)(b_key & 0xfffff);
    auto it = g_lt_algo_cache.find(key);
    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    if (it != g_lt_algo_cache.end()) {
        if (!it->second.valid) {
            cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
            cublasLtMatmulDescDestroy(desc);
            return 1;
        }
        algo = it->second.algo;
        have_algo = true;
    } else {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_b = kLtWsBytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_b, sizeof(ws_b));
        cublasLtMatmulHeuristicResult_t res[4];
        int ret = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(g_lt_h, desc, lA, lB, lC, lC, pref, 4, res, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs == CUBLAS_STATUS_SUCCESS && ret > 0) {
            int best_idx = 0;
            if (ret > 1 && b >= 1024) {
                float alpha_t = is_fp4 ? kLtAlphaFp4 : 1.0f;
                float beta_t = 0.0f;
                float best_ms = 1e30f;
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                for (int a = 0; a < ret; ++a) {
                    if (cublasLtMatmul(g_lt_h, desc, &alpha_t, w_ptr, lA, x_ptr, lB, &beta_t,
                                       y_ptr, lC, y_ptr, lC, &res[a].algo, g_lt_ws, kLtWsBytes, s) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    cudaEventRecord(e0, s);
                    cublasLtMatmul(g_lt_h, desc, &alpha_t, w_ptr, lA, x_ptr, lB, &beta_t,
                                   y_ptr, lC, y_ptr, lC, &res[a].algo, g_lt_ws, kLtWsBytes, s);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    if (ms < best_ms) {
                        best_ms = ms;
                        best_idx = a;
                    }
                }
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
            algo = res[best_idx].algo;
            have_algo = true;
            g_lt_algo_cache[key] = LtAlgoEntry{algo, 1};
        } else {
            g_lt_algo_cache[key] = LtAlgoEntry{{}, 0};
        }
    }

    int rc = 1;
    if (have_algo) {
        float alpha = is_fp4 ? kLtAlphaFp4 : 1.0f;
        float beta = 0.0f;
        cublasStatus_t st = cublasLtMatmul(
            g_lt_h, desc, &alpha, w_ptr, lA, x_ptr, lB, &beta,
            y_ptr, lC, y_ptr, lC, &algo, g_lt_ws, kLtWsBytes, s);
        if (st == CUBLAS_STATUS_SUCCESS) rc = 0;
    }
    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
    return rc;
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

__global__ void cu_gdn_norm_gate_bf16z_k(
    float* __restrict__ out, const __nv_bfloat16* __restrict__ z, const float* __restrict__ ssm_norm,
    int n_v_heads, int head_dim, int b_cnt, float eps)
{
    int hv = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (hv >= n_v_heads || t >= b_cnt) return;
    size_t base = ((size_t)t * (size_t)n_v_heads + (size_t)hv) * (size_t)head_dim;
    float4* o4 = reinterpret_cast<float4*>(out + base);
    float4 yv = o4[lane];
    uint2 z2 = reinterpret_cast<const uint2*>(z + base)[lane];
    __nv_bfloat162 zb0 = *reinterpret_cast<const __nv_bfloat162*>(&z2.x);
    __nv_bfloat162 zb1 = *reinterpret_cast<const __nv_bfloat162*>(&z2.y);
    float2 zf0 = __bfloat1622float2(zb0);
    float2 zf1 = __bfloat1622float2(zb1);
    float4 wv = reinterpret_cast<const float4*>(ssm_norm)[lane];
    float ss = yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    float inv = rsqrtf(ss / (float)head_dim + fabsf(eps));
    float m0 = (eps < 0.0f) ? 1.0f : zf0.x, m1 = (eps < 0.0f) ? 1.0f : zf0.y;
    float m2 = (eps < 0.0f) ? 1.0f : zf1.x, m3 = (eps < 0.0f) ? 1.0f : zf1.y;
    o4[lane] = make_float4(
        yv.x * inv * wv.x * (m0 / (1.0f + __expf(-zf0.x))),
        yv.y * inv * wv.y * (m1 / (1.0f + __expf(-zf0.y))),
        yv.z * inv * wv.z * (m2 / (1.0f + __expf(-zf1.x))),
        yv.w * inv * wv.w * (m3 / (1.0f + __expf(-zf1.y))));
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
    int n, int b_cnt, int act_kind, int write_q8, int g_bf16, int u_bf16)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int bi = blockIdx.x * 4 + wid;
    int tok = blockIdx.y;
    int nblk = n >> 5;
    if (bi >= nblk || tok >= b_cnt) return;
    size_t off = (size_t)tok * (size_t)n + (size_t)(bi * 32 + lane);
    float g = g_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(gate_p)[off])
                     : reinterpret_cast<const float*>(gate_p)[off];
    float u = u_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(up_p)[off])
                     : reinterpret_cast<const float*>(up_p)[off];
    float a = (act_kind == 1)
        ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
        : (g / (1.0f + __expf(-g)));
    float v = a * u;
    if (out_f32) out_f32[off] = v;
    if (write_q8 && out_q8) {
        float am = fabsf(v);
        for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
        float d = am * (1.0f / 127.0f);
        float inv_d = (d > 0.0f) ? (127.0f / am) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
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
    size_t elems = (size_t)n * (size_t)k;
    __half* wh = nullptr;
    if (cudaMalloc(&wh, elems * sizeof(__half)) != cudaSuccess) return nullptr;
    size_t n4 = elems >> 2;
    cu_lt_f32_to_f16_w_k<<<(unsigned int)((n4 + 255u) / 256u), 256, 0, s>>>(w, wh, n4);
    g_lt_f16w_cache[w] = wh;
    return wh;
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

static __device__ __forceinline__ void lt_load16_bf16(const void* base, size_t off16, float out[16]) {
    const uint4* p = reinterpret_cast<const uint4*>(base) + off16 * 2u;
    uint4 u0 = p[0], u1 = p[1];
    const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u1);
    float2 f0 = __bfloat1622float2(a[0]), f1 = __bfloat1622float2(a[1]);
    float2 f2 = __bfloat1622float2(a[2]), f3 = __bfloat1622float2(a[3]);
    float2 f4 = __bfloat1622float2(b[0]), f5 = __bfloat1622float2(b[1]);
    float2 f6 = __bfloat1622float2(b[2]), f7 = __bfloat1622float2(b[3]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    out[8] = f4.x; out[9] = f4.y; out[10] = f5.x; out[11] = f5.y;
    out[12] = f6.x; out[13] = f6.y; out[14] = f7.x; out[15] = f7.y;
}

static __device__ __forceinline__ void lt_store16_bf16(void* base, size_t off16, const float in[16]) {
    uint4 u0, u1;
    __nv_bfloat162* a = reinterpret_cast<__nv_bfloat162*>(&u0);
    __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&u1);
    a[0] = __float22bfloat162_rn(make_float2(in[0], in[1]));
    a[1] = __float22bfloat162_rn(make_float2(in[2], in[3]));
    a[2] = __float22bfloat162_rn(make_float2(in[4], in[5]));
    a[3] = __float22bfloat162_rn(make_float2(in[6], in[7]));
    b[0] = __float22bfloat162_rn(make_float2(in[8], in[9]));
    b[1] = __float22bfloat162_rn(make_float2(in[10], in[11]));
    b[2] = __float22bfloat162_rn(make_float2(in[12], in[13]));
    b[3] = __float22bfloat162_rn(make_float2(in[14], in[15]));
    uint4* p = reinterpret_cast<uint4*>(base) + off16 * 2u;
    p[0] = u0; p[1] = u1;
}

static __device__ __forceinline__ void lt_load16_f32(const float* base, size_t off16, float out[16]) {
    const float4* p = reinterpret_cast<const float4*>(base) + off16 * 4u;
    float4 f0 = p[0], f1 = p[1], f2 = p[2], f3 = p[3];
    out[0] = f0.x; out[1] = f0.y; out[2] = f0.z; out[3] = f0.w;
    out[4] = f1.x; out[5] = f1.y; out[6] = f1.z; out[7] = f1.w;
    out[8] = f2.x; out[9] = f2.y; out[10] = f2.z; out[11] = f2.w;
    out[12] = f3.x; out[13] = f3.y; out[14] = f3.z; out[15] = f3.w;
}

static __device__ __forceinline__ void lt_store16_f32(float* base, size_t off16, const float in[16]) {
    float4* p = reinterpret_cast<float4*>(base) + off16 * 4u;
    p[0] = make_float4(in[0], in[1], in[2], in[3]);
    p[1] = make_float4(in[4], in[5], in[6], in[7]);
    p[2] = make_float4(in[8], in[9], in[10], in[11]);
    p[3] = make_float4(in[12], in[13], in[14], in[15]);
}

static __device__ __forceinline__ void lt_hc_inject_norm_fast2048_body(
    float* __restrict__ streams, void* __restrict__ streams_bf16, const float dv[16],
    const float* __restrict__ inject_g, const float* __restrict__ w_norm,
    __half* __restrict__ norm_f16, int8_t* __restrict__ xi8_out, float* __restrict__ sx_out,
    float* sm, int t, int tid, float eps)
{
    __shared__ uint4 sm_norm[4][256];
    float row_am = 0.0f;
    for (int m = 0; m < 4; ++m) {
        size_t off16 = ((size_t)t * 4u + (size_t)m) * 128u + (size_t)tid;
        float x[16];
        if (streams_bf16) lt_load16_bf16(streams_bf16, off16, x);
        else lt_load16_f32(streams, off16, x);
        float ig = inject_g[(size_t)t * 4u + (size_t)m];
        float v[16];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float vj = fmaf(ig, dv[j], x[j]);
            v[j] = vj;
            ss = fmaf(vj, vj, ss);
        }
        if (streams_bf16) lt_store16_bf16(streams_bf16, off16, v);
        else lt_store16_f32(streams, off16, v);
        float inv = rsqrtf(lt_block_sum128(ss, sm) * (1.0f / 2048.0f) + eps);
        float w[16];
        lt_load16_f32(w_norm, (size_t)m * 128u + (size_t)tid, w);
        float o[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float oj = v[j] * inv * w[j];
            o[j] = oj;
            row_am = fmaxf(row_am, fabsf(oj));
        }
        uint4 u0, u1;
        __half2* a = reinterpret_cast<__half2*>(&u0);
        __half2* b = reinterpret_cast<__half2*>(&u1);
        a[0] = __float22half2_rn(make_float2(o[0], o[1]));
        a[1] = __float22half2_rn(make_float2(o[2], o[3]));
        a[2] = __float22half2_rn(make_float2(o[4], o[5]));
        a[3] = __float22half2_rn(make_float2(o[6], o[7]));
        b[0] = __float22half2_rn(make_float2(o[8], o[9]));
        b[1] = __float22half2_rn(make_float2(o[10], o[11]));
        b[2] = __float22half2_rn(make_float2(o[12], o[13]));
        b[3] = __float22half2_rn(make_float2(o[14], o[15]));
        if (norm_f16 != nullptr) {
            uint4* yh = reinterpret_cast<uint4*>(norm_f16) + off16 * 2u;
            yh[0] = u0; yh[1] = u1;
        }
        sm_norm[m][tid * 2] = u0;
        sm_norm[m][tid * 2 + 1] = u1;
    }
    float gm = lt_block_max128(row_am, sm);
    float inv_q = (gm > 1e-8f) ? (127.0f / gm) : 0.0f;
    if (tid == 0) sx_out[t] = gm * (1.0f / 127.0f);
    for (int m = 0; m < 4; ++m) {
        uint4 u0 = sm_norm[m][tid * 2], u1 = sm_norm[m][tid * 2 + 1];
        const __half2* a = reinterpret_cast<const __half2*>(&u0);
        const __half2* b = reinterpret_cast<const __half2*>(&u1);
        float2 f0 = __half22float2(a[0]), f1 = __half22float2(a[1]);
        float2 f2 = __half22float2(a[2]), f3 = __half22float2(a[3]);
        float2 f4 = __half22float2(b[0]), f5 = __half22float2(b[1]);
        float2 f6 = __half22float2(b[2]), f7 = __half22float2(b[3]);
        uint4 q16 = make_uint4(
            lt_pack_i8x4(f0.x, f0.y, f1.x, f1.y, inv_q),
            lt_pack_i8x4(f2.x, f2.y, f3.x, f3.y, inv_q),
            lt_pack_i8x4(f4.x, f4.y, f5.x, f5.y, inv_q),
            lt_pack_i8x4(f6.x, f6.y, f7.x, f7.y, inv_q));
        size_t off16 = ((size_t)t * 4u + (size_t)m) * 128u + (size_t)tid;
        reinterpret_cast<uint4*>(xi8_out)[off16] = q16;
    }
}

__global__ void cu_hc_inject_norm_fast2048_k(
    float* __restrict__ streams, void* __restrict__ streams_bf16,
    const void* __restrict__ delta, int delta_bf16,
    const float* __restrict__ inject_g, const float* __restrict__ w_norm,
    __half* __restrict__ norm_f16, int8_t* __restrict__ xi8_out, float* __restrict__ sx_out,
    int b_cnt, float eps)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x;
    size_t d_off16 = (size_t)t * 128u + (size_t)tid;
    float dv[16];
    if (delta_bf16) lt_load16_bf16(delta, d_off16, dv);
    else lt_load16_f32(reinterpret_cast<const float*>(delta), d_off16, dv);
    __shared__ float sm[4];
    lt_hc_inject_norm_fast2048_body(streams, streams_bf16, dv, inject_g, w_norm, norm_f16, xi8_out, sx_out, sm, t, tid, eps);
}

__global__ void cu_shared_gate_hc_inject_norm_fast2048_k(
    const float* __restrict__ norm_in, const float* __restrict__ gate_w,
    const void* __restrict__ sh_out, int sh_bf16,
    const float* __restrict__ moe_accum, const __half* __restrict__ slots_f16, int topk,
    float* __restrict__ streams, void* __restrict__ streams_bf16,
    const float* __restrict__ inject_g, const float* __restrict__ w_next,
    __half* __restrict__ next_norm_f16, int8_t* __restrict__ xi8_out, float* __restrict__ sx_out,
    int b_cnt, float eps)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x;
    size_t t_off16 = (size_t)t * 128u + (size_t)tid;
    float nr[16], gw[16];
    lt_load16_f32(norm_in, t_off16, nr);
    lt_load16_f32(gate_w, (size_t)tid, gw);
    float gacc = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) gacc = fmaf(nr[j], gw[j], gacc);
    __shared__ float sm[4];
    float g = 1.0f / (1.0f + __expf(-lt_block_sum128(gacc, sm)));
    float sh[16], ma[16];
    if (sh_bf16) lt_load16_bf16(sh_out, t_off16, sh);
    else lt_load16_f32(reinterpret_cast<const float*>(sh_out), t_off16, sh);
    if (slots_f16 != nullptr) {
#pragma unroll
        for (int j = 0; j < 16; ++j) ma[j] = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        if (topk < 0) {
            int tk = -topk;
            const uint4* sp = reinterpret_cast<const uint4*>(slots_f16) + ((size_t)t * (size_t)tk * 128u) + (size_t)tid;
            for (int e = 0; e < tk; ++e) {
                uint4 u = sp[(size_t)e * 128u];
                const uint16_t* p = reinterpret_cast<const uint16_t*>(&u);
                uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
                asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h0) : "h"(p[0]));
                asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h1) : "h"(p[1]));
                asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h2) : "h"(p[2]));
                asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h3) : "h"(p[3]));
                asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h4) : "h"(p[4]));
                asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h5) : "h"(p[5]));
                asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h6) : "h"(p[6]));
                asm volatile("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(h7) : "h"(p[7]));
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
                float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&h4)), f5 = __half22float2(*reinterpret_cast<const __half2*>(&h5));
                float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&h6)), f7 = __half22float2(*reinterpret_cast<const __half2*>(&h7));
                ma[0] += f0.x; ma[1] += f0.y; ma[2] += f1.x; ma[3] += f1.y; ma[4] += f2.x; ma[5] += f2.y; ma[6] += f3.x; ma[7] += f3.y;
                ma[8] += f4.x; ma[9] += f4.y; ma[10] += f5.x; ma[11] += f5.y; ma[12] += f6.x; ma[13] += f6.y; ma[14] += f7.x; ma[15] += f7.y;
            }
        } else
#endif
        {
            const uint4* sp = reinterpret_cast<const uint4*>(slots_f16) + ((size_t)t * (size_t)topk * 256u) + (size_t)tid * 2u;
            for (int e = 0; e < topk; ++e) {
                uint4 u0 = sp[(size_t)e * 256u], u1 = sp[(size_t)e * 256u + 1u];
                const __half2* a = reinterpret_cast<const __half2*>(&u0);
                const __half2* b = reinterpret_cast<const __half2*>(&u1);
                float2 f0 = __half22float2(a[0]), f1 = __half22float2(a[1]);
                float2 f2 = __half22float2(a[2]), f3 = __half22float2(a[3]);
                float2 f4 = __half22float2(b[0]), f5 = __half22float2(b[1]);
                float2 f6 = __half22float2(b[2]), f7 = __half22float2(b[3]);
                ma[0] += f0.x; ma[1] += f0.y; ma[2] += f1.x; ma[3] += f1.y;
                ma[4] += f2.x; ma[5] += f2.y; ma[6] += f3.x; ma[7] += f3.y;
                ma[8] += f4.x; ma[9] += f4.y; ma[10] += f5.x; ma[11] += f5.y;
                ma[12] += f6.x; ma[13] += f6.y; ma[14] += f7.x; ma[15] += f7.y;
            }
        }
    } else {
        lt_load16_f32(moe_accum, t_off16, ma);
    }
    float dv[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) dv[j] = fmaf(g, sh[j], ma[j]);
    lt_hc_inject_norm_fast2048_body(streams, streams_bf16, dv, inject_g, w_next, next_norm_f16, xi8_out, sx_out, sm, t, tid, eps);
}

__global__ void cu_shared_gate_hc_inject_only_fast_k(
    const float* __restrict__ norm_in, const float* __restrict__ gate_w,
    const void* __restrict__ sh_out, int sh_bf16,
    const float* __restrict__ moe_accum, const __half* __restrict__ slots_f16, int topk,
    float* __restrict__ streams, const float* __restrict__ inject_g,
    int n_embd, int hc_mult, int b_cnt)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x, n4 = n_embd >> 2;
    const float4* nr4 = reinterpret_cast<const float4*>(norm_in + (size_t)t * (size_t)n_embd);
    const float4* gw4 = reinterpret_cast<const float4*>(gate_w);
    __shared__ float sm[4];
    float gacc = 0.0f;
    for (int i = tid; i < n4; i += 128) {
        float4 a = nr4[i], b = gw4[i];
        gacc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, gacc))));
    }
    float g = 1.0f / (1.0f + __expf(-lt_block_sum128(gacc, sm)));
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            if (topk < 0) {
                int tk = -topk;
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(slots_f16) + (size_t)t * (size_t)tk * (size_t)n_embd);
                for (int e = 0; e < tk; ++e) {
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
    float* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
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
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)dh);
                float c = cosf(ang), s = sinf(ang);
                float x0 = sm_v[i], x1 = sm_v[i + half_dh];
                sm_v[i] = x0 * c - x1 * s; sm_v[i + half_dh] = x0 * s + x1 * c;
            }
        } else {
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
                float c = cosf(ang), s = sinf(ang);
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
    __half* kc[16];
    __half* vc[16];
    int off[16];
    int len[16];
    int cap[16];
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
            __half* kc = args.kc[u];
            __half* vc = args.vc[u];
            size_t off = ((size_t)kv_pos * n_head_kv + kh_idx) * dh;
            for (int d = lane; d < dh; d += 32) {
                kc[off + d] = __float2half(sm_v[d]);
                vc[off + d] = __float2half(vh[d]);
            }
        }
    }
}

struct LtGdnRollArgs16 {
    float* conv[16];
    float* ssm[16];
    int off[16];
    int len[16];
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
    float* cs = args.conv[u];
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
        for (int t = 0; t < p_acc; ++t) {
            const float* qt = pqkv + (size_t)t * (size_t)conv_dim;
            if (sg == 0) {
                float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
                float kk = lt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
                float inv_k = rsqrtf(kk + aeps);
                sm_k[lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
                if (lane == 0) {
                    float a_in = pa_u[(size_t)t * n_v_heads + hv] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
                    sm_sc[0] = expf(sa * sp);
                    sm_sc[1] = 1.0f / (1.0f + expf(-pb_u[(size_t)t * n_v_heads + hv]));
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
                float km = lt_warp_sum(sr[i].x * kv.x + sr[i].y * kv.y + sr[i].z * kv.z + sr[i].w * kv.w);
                float di = (v_arr[i] - km) * bv;
                sr[i].x = fmaf(kv.x, di, sr[i].x);
                sr[i].y = fmaf(kv.y, di, sr[i].y);
                sr[i].z = fmaf(kv.z, di, sr[i].z);
                sr[i].w = fmaf(kv.w, di, sr[i].w);
            }
            __syncthreads();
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

    for (int t = 0; t < ku; ++t) {
        const float* qt = qkv_u + (size_t)t * (size_t)conv_dim;
        if (sg == 0) {
            float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
            float qq = lt_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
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
            float kk = lt_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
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
            float km = lt_warp_sum(sr[i].x * kv.x + sr[i].y * kv.y + sr[i].z * kv.z + sr[i].w * kv.w);
            float di = (v_arr[i] - km) * bv;
            sr[i].x = fmaf(kv.x, di, sr[i].x);
            sr[i].y = fmaf(kv.y, di, sr[i].y);
            sr[i].z = fmaf(kv.z, di, sr[i].z);
            sr[i].w = fmaf(kv.w, di, sr[i].w);
            yv[i] = lt_warp_sum(sr[i].x * qv.x + sr[i].y * qv.y + sr[i].z * qv.z + sr[i].w * qv.w);
        }
        if (lane == 0) {
            reinterpret_cast<float4*>(sm_y + row0)[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
            reinterpret_cast<float4*>(sm_y + row0)[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
        }
        __syncthreads();
        if (sg == 0) {
            size_t base = ((size_t)t * n_v_heads + hv) * 128u;
            float4 yo = reinterpret_cast<const float4*>(sm_y)[lane];
            float ss = lt_warp_sum(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w);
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
    if (n_users <= 0 || n_users > 16 || max_ku <= 0 || dh > 256) return 1;
    LtKvMultiArgs16 args{};
    for (int u = 0; u < n_users; ++u) {
        args.kc[u] = reinterpret_cast<__half*>(kc_ptrs[u]);
        args.vc[u] = reinterpret_cast<__half*>(vc_ptrs[u]);
        args.off[u] = offsets[u];
        args.len[u] = lengths[u];
        args.cap[u] = cap_ctxs[u];
    }
    cu_qk_norm_rope_kv_multi_k<<<dim3(n_head + n_head_kv, max_ku, n_users), dim3(32), 0, (cudaStream_t)s_v>>>(
        q, k, v, q_norm_w, k_norm_w, args, d_pos, d_kv_pos,
        n_users, n_head, n_head_kv, dh, rope_dim, rope_theta, eps, neox, norm_offset, store_kv);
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
    if (head_dim != 128 || d_conv != 4 || n_users <= 0 || n_users > 16) return 1;
    LtGdnRollArgs16 args{};
    for (int u = 0; u < n_users; ++u) {
        args.conv[u] = conv_ptrs[u];
        args.ssm[u] = ssm_ptrs[u];
        args.off[u] = offsets[u];
        args.len[u] = lengths[u];
    }
    cudaStream_t s = (cudaStream_t)s_v;
    int sf16 = rad_cuda_gdn_state_f16_flag();
    cu_gdn_conv_silu_chain_multi_roll_k<<<dim3((conv_dim + 255) / 256, n_users), dim3(256), 0, s>>>(
        prev_qkv_raw, d_prev_offs, d_prev_accs, qkv_raw, conv_w, args, qkv_conv, conv_dim, d_conv, n_users);
    cu_gdn_recur_chain_multi_roll_128_k<<<dim3(n_v_heads, n_users), dim3(512), 0, s>>>(
        prev_qkv_conv, prev_alpha, prev_beta, d_prev_offs, d_prev_accs,
        qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, args, out,
        n_k_heads, n_v_heads, n_users, eps, sf16);
    return 0;
}

void rad_cu_moe_slots_allow(const void* dst) { lt_ptr_add(g_lt_moe_allow, g_lt_moe_allow_n, dst); }
int rad_cu_moe_slots_can_defer(const void* dst) { return (dst && lt_bf16_out_enabled() && lt_ptr_has(g_lt_moe_allow, g_lt_moe_allow_n, dst)) ? 1 : 0; }
void rad_cu_moe_slots_clear() { g_lt_moe_live_dst = nullptr; g_lt_moe_live_slots = nullptr; g_lt_moe_live_topk = 0; }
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
        g_lt_moe_live_dst = nullptr; g_lt_moe_live_slots = nullptr; g_lt_moe_live_topk = 0;
        return ret;
    }
    if (topk_out) *topk_out = 0;
    return nullptr;
}

int rad_cuda_hc_inject_norm_fast2048(
    void* s_v, float* streams, void* streams_bf16, const void* delta, int delta_bf16,
    const float* inject_g, const float* w_norm, void* norm_f16, int8_t* xi8_out, float* sx_out,
    int b_cnt, float eps)
{
    cu_hc_inject_norm_fast2048_k<<<dim3(b_cnt), dim3(128), 0, (cudaStream_t)s_v>>>(
        streams, streams_bf16, delta, delta_bf16, inject_g, w_norm,
        reinterpret_cast<__half*>(norm_f16), xi8_out, sx_out, b_cnt, eps);
    return 0;
}

int rad_cuda_shared_gate_hc_inject_norm_fast2048(
    void* s_v, const float* norm_in, const float* gate_w, const void* sh_out, int sh_bf16,
    const float* moe_accum, const void* slots_f16, int topk,
    float* streams, void* streams_bf16, const float* inject_g, const float* w_next,
    void* next_norm_f16, int8_t* xi8_out, float* sx_out, int b_cnt, float eps)
{
    cu_shared_gate_hc_inject_norm_fast2048_k<<<dim3(b_cnt), dim3(128), 0, (cudaStream_t)s_v>>>(
        norm_in, gate_w, sh_out, sh_bf16, moe_accum, reinterpret_cast<const __half*>(slots_f16), topk,
        streams, streams_bf16, inject_g, w_next, reinterpret_cast<__half*>(next_norm_f16), xi8_out, sx_out, b_cnt, eps);
    return 0;
}

int rad_cuda_shared_gate_hc_inject_only_fast(
    void* s_v, const float* norm_in, const float* gate_w, const void* sh_out, int sh_bf16,
    const float* moe_accum, const void* slots_f16, int topk,
    float* streams, const float* inject_g, int n_embd, int hc_mult, int b_cnt)
{
    cu_shared_gate_hc_inject_only_fast_k<<<dim3(b_cnt), dim3(128), 0, (cudaStream_t)s_v>>>(
        norm_in, gate_w, sh_out, sh_bf16, moe_accum, reinterpret_cast<const __half*>(slots_f16), topk,
        streams, inject_g, n_embd, hc_mult, b_cnt);
    return 0;
}

int rad_cuda_qk_norm_rope_kv_bf16(
    void* s_v, float* q, const void* k, const void* v, int k_bf16, int v_bf16,
    const float* q_norm_w, const float* k_norm_w, uint16_t* kc, uint16_t* vc,
    const int* d_pos, const int* d_kv_pos, int b, int n_head, int n_head_kv, int dh,
    int rope_dim, int max_ctx, float rope_theta, float eps, int neox, float norm_offset)
{
    cu_qk_norm_rope_kv_bf16_k<<<dim3(n_head + n_head_kv, b), dim3(32), 0, (cudaStream_t)s_v>>>(
        q, k, v, k_bf16, v_bf16, q_norm_w, k_norm_w,
        reinterpret_cast<__half*>(kc), reinterpret_cast<__half*>(vc),
        d_pos, d_kv_pos, b, n_head, n_head_kv, dh, rope_dim, max_ctx, rope_theta, eps, neox, norm_offset);
    return 0;
}

int rad_cuda_try_gemm_f16w_f32x_prefill(
    void* s_v, const float* wa, const float* wb, const float* x, float* ya, float* yb,
    int n_a, int n_b, int k, int b)
{
    int n_tot = n_a + n_b;
    if (mx_sm_major() < 8 || b < 65 || n_tot <= 0 || n_tot > 512 || (k & 63) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    __half* wha = lt_get_f16w(s, wa, n_a, k);
    if (!wha) return 1;
    __half* whb = (wb && n_b > 0) ? lt_get_f16w(s, wb, n_b, k) : nullptr;
    if (wb && n_b > 0 && !whb) return 1;
    cu_gemm_f16w_f32x_wmma_k<<<dim3((n_tot + 63) / 64, (b + 63) / 64), dim3(256), 0, s>>>(
        wha, whb, x, ya, yb, n_a, n_b, k, b);
    return 0;
}

void rad_cu_bf16_allow(const void* p) { lt_ptr_add(g_lt_bf16_allow, g_lt_bf16_allow_n, p); }
int rad_cu_bf16_is_allowed(const void* p) { return lt_ptr_has(g_lt_bf16_allow, g_lt_bf16_allow_n, p) ? 1 : 0; }
void rad_cu_bf16_mark_live(const void* p) { lt_ptr_add(g_lt_bf16_live, g_lt_bf16_live_n, p); }
int rad_cu_bf16_consume(const void* p) { return lt_ptr_del(g_lt_bf16_live, g_lt_bf16_live_n, p); }
void rad_cu_bf16_clear_live(const void* p) { (void)lt_ptr_del(g_lt_bf16_live, g_lt_bf16_live_n, p); }
int rad_llm_bf16_suppress(int on) {
    g_lt_bf16_suppress = on ? 1 : 0;
    if (on) { g_lt_bf16_live_n = 0; rad_cu_moe_slots_clear(); }
    return 0;
}

int rad_cuda_gdn_conv_silu_bf16(
    void* s_v, const void* qkv_bf16, const float* conv_w, float* conv_state,
    void* qkv_out, int conv_dim, int d_conv, int b)
{
    if (d_conv != 4 || b < 32) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int out_bf16 = (b >= 128 && lt_bf16_out_enabled() && lt_ptr_has(g_lt_bf16_allow, g_lt_bf16_allow_n, qkv_out)) ? 1 : 0;
    lt_ptr_del(g_lt_bf16_live, g_lt_bf16_live_n, qkv_out);
    cu_gdn_conv_silu_d4_bf16_k<<<dim3((conv_dim + 255) / 256, (b + 15) / 16), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_bf16), conv_w, conv_state, qkv_out, conv_dim, b, out_bf16);
    cu_gdn_conv_state_upd_bf16_k<<<dim3((conv_dim + 255) / 256), dim3(256), 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_bf16), conv_state, conv_dim, d_conv, b);
    if (out_bf16) lt_ptr_add(g_lt_bf16_live, g_lt_bf16_live_n, qkv_out);
    return 0;
}

int rad_cuda_gdn_norm_gate_bf16z(
    void* s_v, float* out, const void* z_bf16, const float* ssm_norm,
    int n_v_heads, int head_dim, int b, float eps)
{
    cu_gdn_norm_gate_bf16z_k<<<dim3(n_v_heads, b), dim3(32), 0, (cudaStream_t)s_v>>>(
        out, reinterpret_cast<const __nv_bfloat16*>(z_bf16), ssm_norm, n_v_heads, head_dim, b, eps);
    return 0;
}

int rad_cuda_q_gate_split_bf16(
    void* s_v, const void* q_full_bf16, float* q_out, float* gate_out,
    int n_head, int dh, int b)
{
    int tot4 = n_head * (dh >> 2);
    cu_q_gate_split_bf16_k<<<dim3((tot4 + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_full_bf16), q_out, gate_out, n_head, dh, b);
    return 0;
}

int rad_cuda_act_mul_q8_bf16(
    void* s_v, const void* gate_p, const void* up_p, float* out_f32, void* out_q8,
    int n, int b, int act_kind, int write_q8, int g_bf16, int u_bf16)
{
    int nblk = n >> 5;
    cu_act_mul_q8_bf16_k<<<dim3((nblk + 3) / 4, b), dim3(128), 0, (cudaStream_t)s_v>>>(
        gate_p, up_p, out_f32, reinterpret_cast<q8_1_blk_mx*>(out_q8),
        n, b, act_kind, write_q8, g_bf16, u_bf16);
    return 0;
}

void rad_cuda_mxfp8_invalidate_x(const void* xq) {
    if (xq == nullptr || g_mx_x8_tag == xq) g_mx_x8_tag = nullptr;
    if (xq == nullptr || g_mx_x4_tag == xq) g_mx_x4_tag = nullptr;
    if (xq == nullptr || g_mx_lazy_xq == xq) { g_mx_lazy_xq = nullptr; g_mx_lazy_f32 = nullptr; }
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
    if (!mx_enabled() || mx_use_q4_fp4() || b < 128 || (b & 15) != 0 || (k & 63) != 0 || !x || !y_tag) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return 1;
    int b_pad = (b + 127) & ~127;
    int k_sf = k >> 5;
    int k_sf_pad = (k_sf + 3) & ~3;
    size_t need_x = (size_t)b * (size_t)k;
    size_t need_sx = (size_t)b_pad * (size_t)k_sf_pad;
    uint8_t* xf = mx_grow_u8(g_mx_x8, g_mx_x8_cap, need_x, 4096ULL * 8192ULL);
    uint8_t* sxf = mx_grow_u8(g_mx_sx8, g_mx_sx8_cap, need_sx, 4096ULL * 256ULL);
    if (!xf || !sxf) return 1;
    if (b_pad != b || k_sf_pad != k_sf) cudaMemsetAsync(sxf, 127, need_sx, s);
    cu_f32_to_mxfp8_swz_k<<<dim3((k_sf + 3) / 4, b), dim3(128), 0, s>>>(x, xf, sxf, k, b, k_sf_pad);
    g_mx_x8_tag = y_tag;
    g_mx_x8_k = k;
    g_mx_x8_b = b;
    g_mx_x4_tag = nullptr;
    g_mx_lazy_f32 = x;
    g_mx_lazy_xq = y_tag;
    g_mx_lazy_k = k;
    g_mx_lazy_b = b;
    return 0;
}

void rad_cuda_mxfp8_clear_cache() {
    for (auto& kv : g_mx_w_cache) {
        if (kv.second.w) cudaFree(kv.second.w);
        if (kv.second.sf) cudaFree(kv.second.sf);
    }
    g_mx_w_cache.clear();
    g_mx_w_bytes = 0;
    g_mx_x8_tag = nullptr;
    g_mx_x4_tag = nullptr;
    g_mx_lazy_xq = nullptr;
    g_mx_lazy_f32 = nullptr;
    for (auto& kv : g_lt_f16w_cache) if (kv.second) cudaFree(kv.second);
    g_lt_f16w_cache.clear();
    g_lt_bf16_allow_n = 0;
    g_lt_bf16_live_n = 0;
    g_lt_moe_allow_n = 0;
    rad_cu_moe_slots_clear();
}

int rad_cuda_try_gemm_q8_mxfp8(
    void* s_v, const uint8_t* w, const void* xq, float* y, int n, int k, int b, int is_q8)
{
    lt_ptr_del(g_lt_bf16_live, g_lt_bf16_live_n, y);
    if (!mx_enabled() || b < 128 || (k & 63) != 0 || (n & 15) != 0 || (b & 15) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return 1;

    LtWeightEntry we;
    if (!get_lt_w(s, w, n, k, is_q8 != 0, we)) return 1;

    bool out_bf16 = lt_bf16_out_enabled() && lt_ptr_has(g_lt_bf16_allow, g_lt_bf16_allow_n, y);
    int b_pad = (b + 127) & ~127;
    int rc = 1;
    if (we.is_fp4) {
        int k_sf = k >> 4;
        int k_sf_pad = (k_sf + 3) & ~3;
        size_t need_x = (size_t)b * (size_t)(k >> 1);
        size_t need_sx = (size_t)b_pad * (size_t)k_sf_pad;
        uint8_t* xf = mx_grow_u8(g_mx_x4, g_mx_x4_cap, need_x, 4096ULL * 4096ULL);
        uint8_t* sxf = mx_grow_u8(g_mx_sx4, g_mx_sx4_cap, need_sx, 4096ULL * 512ULL);
        if (!xf || !sxf) return 1;
        if (g_mx_x4_tag != xq || g_mx_x4_k != k || g_mx_x4_b != b) {
            if (b_pad != b || k_sf_pad != k_sf) cudaMemsetAsync(sxf, 0, need_sx, s);
            cu_q8_1_to_nvfp4_swz_k<<<b, 128, 0, s>>>(
                reinterpret_cast<const q8_1_blk_mx*>(xq), xf, sxf, k, b, k_sf_pad);
            g_mx_x4_tag = xq;
            g_mx_x4_k = k;
            g_mx_x4_b = b;
        }
        rc = run_lt_gemm(s, we.w, we.sf, xf, sxf, y, n, k, b, true, out_bf16);
    } else {
        int k_sf = k >> 5;
        int k_sf_pad = (k_sf + 3) & ~3;
        size_t need_x = (size_t)b * (size_t)k;
        size_t need_sx = (size_t)b_pad * (size_t)k_sf_pad;
        uint8_t* xf = mx_grow_u8(g_mx_x8, g_mx_x8_cap, need_x, 4096ULL * 8192ULL);
        uint8_t* sxf = mx_grow_u8(g_mx_sx8, g_mx_sx8_cap, need_sx, 4096ULL * 256ULL);
        if (!xf || !sxf) return 1;
        if (g_mx_x8_tag != xq || g_mx_x8_k != k || g_mx_x8_b != b) {
            if (b_pad != b || k_sf_pad != k_sf) cudaMemsetAsync(sxf, 127, need_sx, s);
            cu_q8_1_to_mxfp8_swz_k<<<dim3((k_sf + 3) / 4, b), dim3(128), 0, s>>>(
                reinterpret_cast<const q8_1_blk_mx*>(xq), xf, sxf, k, b, k_sf_pad);
            g_mx_x8_tag = xq;
            g_mx_x8_k = k;
            g_mx_x8_b = b;
        }
        rc = run_lt_gemm(s, we.w, we.sf, xf, sxf, y, n, k, b, false, out_bf16);
    }
    if (rc == 0 && out_bf16) lt_ptr_add(g_lt_bf16_live, g_lt_bf16_live_n, y);
    return rc;
}

}
