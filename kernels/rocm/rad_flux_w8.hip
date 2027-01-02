#include "rad_wmma_common.cuh"
#include <stdlib.h>
#include <unordered_map>

struct q8_1_blk_w8 {
    float d;
    int s;
    int8_t q[32];
};

typedef wmma_i2_v wmma_i2_f;
typedef wmma_i8_v wmma_i8_f;

struct RocmW8Entry {
    int8_t* w;
    float* sw;
    int n_grp;
    int n;
    int k;
    int is_q8;
    int is_fp8;
};

static std::unordered_map<const void*, RocmW8Entry> g_rocm_q4_i8_cache;
static size_t g_rocm_q4_i8_bytes = 0;
static constexpr size_t kMaxRocmQ4I8Cache = 14ULL * 1024ULL * 1024ULL * 1024ULL;
static int8_t* g_rocm_tmp_wi8 = nullptr;
static size_t g_rocm_tmp_wi8_cap = 0;
static float* g_rocm_tmp_sw = nullptr;
static size_t g_rocm_tmp_sw_cap = 0;
static int8_t* g_rocm_tmp_xi8 = nullptr;
static size_t g_rocm_tmp_xi8_cap = 0;
static float* g_rocm_tmp_sx = nullptr;
static size_t g_rocm_tmp_sx_cap = 0;
static int8_t* g_rocm_tmp_xi8_alt = nullptr;
static size_t g_rocm_tmp_xi8_alt_cap = 0;
static float* g_rocm_tmp_sx_alt = nullptr;
static size_t g_rocm_tmp_sx_alt_cap = 0;
static const void* g_rocm_xi8_tag = nullptr;
static int g_rocm_xi8_k = 0;
static int g_rocm_xi8_b = 0;
static int g_rocm_xi8_g = 0;
static hipStream_t g_rocm_xi8_stream = nullptr;
static const void* g_rocm_cap_xi8_tag = nullptr;
static int g_rocm_cap_xi8_k = 0;
static int g_rocm_cap_xi8_b = 0;
static hipStream_t g_rocm_cap_xi8_stream = nullptr;

static bool rocm_ensure_tmp_wi8(size_t need_bytes) {
    if (need_bytes <= g_rocm_tmp_wi8_cap && g_rocm_tmp_wi8 != nullptr) return true;
    if (g_rocm_tmp_wi8) { (void)hipDeviceSynchronize(); (void)hipFree(g_rocm_tmp_wi8); g_rocm_tmp_wi8 = nullptr; g_rocm_tmp_wi8_cap = 0; }
    if (hipMalloc(&g_rocm_tmp_wi8, need_bytes) != hipSuccess) return false;
    g_rocm_tmp_wi8_cap = need_bytes;
    return true;
}

static bool rocm_ensure_tmp_fp8(int8_t*& xi8, size_t& xi8_cap, float*& sx, size_t& sx_cap, size_t need_x, size_t need_sx) {
    if (need_x > xi8_cap) {
        size_t alloc_x = need_x;
        if (alloc_x < (32ULL << 20)) alloc_x = (32ULL << 20);
        if (xi8_cap > 0 && alloc_x < xi8_cap * 2ULL) alloc_x = xi8_cap * 2ULL;
        if (xi8) { (void)hipDeviceSynchronize(); (void)hipFree(xi8); xi8 = nullptr; xi8_cap = 0; g_rocm_xi8_tag = nullptr; }
        if (hipMalloc(&xi8, alloc_x) != hipSuccess) return false;
        xi8_cap = alloc_x;
    }
    if (need_sx > sx_cap) {
        size_t alloc_sx = need_sx;
        if (alloc_sx < 262144ULL) alloc_sx = 262144ULL;
        if (sx_cap > 0 && alloc_sx < sx_cap * 2ULL) alloc_sx = sx_cap * 2ULL;
        if (sx) { (void)hipDeviceSynchronize(); (void)hipFree(sx); sx = nullptr; sx_cap = 0; g_rocm_xi8_tag = nullptr; }
        if (hipMalloc(&sx, alloc_sx * sizeof(float)) != hipSuccess) return false;
        sx_cap = alloc_sx;
    }
    return true;
}
static const void* g_rocm_hc_f32_tag = nullptr;
static const float* g_rocm_hc_f32_ptr = nullptr;
static int g_rocm_hc_f32_k = 0;
static int g_rocm_hc_f32_b = 0;
static float* g_rocm_precomp_sh_g = nullptr;
static int g_rocm_precomp_sh_g_cap = 0;
static const float* g_rocm_sh_g_norm = nullptr;
static const float* g_rocm_sh_g_w = nullptr;
static int g_rocm_sh_g_b = 0;
static int g_rocm_flux_mode = 0;
static const void* g_rocm_f16_tag = nullptr;

static std::unordered_map<const void*, RocmW8Entry> g_rocm_vae_wi8_cache;
static int8_t* g_rocm_vae_xi8 = nullptr;
static size_t g_rocm_vae_xi8_cap = 0;
static float* g_rocm_vae_sx = nullptr;
static size_t g_rocm_vae_sx_cap = 0;

static inline __device__ __host__ size_t rocm_q4_soa_row_bytes_w8(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~(size_t)15u);
}

static __device__ __forceinline__ int32_t rocm_pack4_i8_w8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return ((int32_t)(uint8_t)a) | (((int32_t)(uint8_t)b) << 8) | (((int32_t)(uint8_t)c) << 16) | (((int32_t)(uint8_t)d) << 24);
}

extern "C" __global__ void rocm_dequant_q4_soa_to_fp8_row_k(const uint8_t* __restrict__ W, uint8_t* __restrict__ Wfp8, float* __restrict__ sw, int n, int k) {
    int r = blockIdx.x;
    if (r >= n) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* wr = W + (size_t)r * rbytes;
    const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    int half_l = lane >> 4, idx16 = lane & 15;
    float am = 0.0f;
    for (int b = wid; b < nblk; b += 4) {
        float d = __half2float(wd[b]);
        uint8_t byte = wr[(size_t)b * 16u + idx16];
        int qv = half_l ? ((int)(byte >> 4) - 8) : ((int)(byte & 0x0fu) - 8);
        am = fmaxf(am, fabsf(d * (float)qv));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    am = (lane < 4) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    if (tid == 0) sw[r] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
    int32_t* dst4 = reinterpret_cast<int32_t*>(Wfp8 + (size_t)r * k);
    for (int b = wid; b < nblk; b += 4) {
        float d = __half2float(wd[b]);
        uint8_t byte = wr[(size_t)b * 16u + idx16];
        int qv = half_l ? ((int)(byte >> 4) - 8) : ((int)(byte & 0x0fu) - 8);
        float v0 = d * (float)qv * inv;
        float v1 = __shfl_down(v0, 1, 32);
        float v2 = __shfl_down(v0, 2, 32);
        float v3 = __shfl_down(v0, 3, 32);
        if ((lane & 3) == 0) dst4[b * 8 + (lane >> 2)] = rad_pack4_fp8(v0, v1, v2, v3);
    }
}

extern "C" __global__ void rocm_dequant_q8_0_to_fp8_row_k(const uint8_t* __restrict__ W, uint8_t* __restrict__ Wfp8, float* __restrict__ sw, int n, int k) {
    int r = blockIdx.x;
    if (r >= n) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nblk = k >> 5;
    const uint8_t* wr = W + (size_t)r * (size_t)nblk * 34u;
    float am = 0.0f;
    for (int b = wid; b < nblk; b += 4) {
        const uint8_t* bp = wr + (size_t)b * 34u;
        uint16_t dh_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
        am = fmaxf(am, fabsf(d * (float)((int8_t)bp[2 + lane])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    am = (lane < 4) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    if (tid == 0) sw[r] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
    int32_t* dst4 = reinterpret_cast<int32_t*>(Wfp8 + (size_t)r * k);
    for (int b = wid; b < nblk; b += 4) {
        const uint8_t* bp = wr + (size_t)b * 34u;
        uint16_t dh_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
        float v0 = d * (float)((int8_t)bp[2 + lane]) * inv;
        float v1 = __shfl_down(v0, 1, 32);
        float v2 = __shfl_down(v0, 2, 32);
        float v3 = __shfl_down(v0, 3, 32);
        if ((lane & 3) == 0) dst4[b * 8 + (lane >> 2)] = rad_pack4_fp8(v0, v1, v2, v3);
    }
}

extern "C" __global__ void rocm_q8_1_to_fp8_row_k(const q8_1_blk_w8* __restrict__ Xq, uint8_t* __restrict__ Xfp8, float* __restrict__ sx, int k, int B) {
    int t = blockIdx.x;
    if (t >= B) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nblk = k >> 5;
    const q8_1_blk_w8* xr = Xq + (size_t)t * nblk;
    float am = 0.0f;
    for (int b = tid; b < nblk; b += 128) {
        am = fmaxf(am, fabsf(xr[b].d) * 127.0f);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    am = (lane < 4) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    if (tid == 0) sx[t] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
    int32_t* dst4 = reinterpret_cast<int32_t*>(Xfp8 + (size_t)t * k);
    int total4 = k >> 2;
    for (int i4 = tid; i4 < total4; i4 += 128) {
        int b = i4 >> 3;
        int w_idx = i4 & 7;
        float sc = xr[b].d * inv;
        int32_t q4 = reinterpret_cast<const int32_t*>(xr[b].q)[w_idx];
        float v0 = sc * (float)(int8_t)(q4 & 0xFF);
        float v1 = sc * (float)(int8_t)((q4 >> 8) & 0xFF);
        float v2 = sc * (float)(int8_t)((q4 >> 16) & 0xFF);
        float v3 = sc * (float)(int8_t)((q4 >> 24) & 0xFF);
        dst4[i4] = rad_pack4_fp8(v0, v1, v2, v3);
    }
}

extern "C" __global__ void rocm_dequant_q4_soa_to_i8_g256_k(const uint8_t* __restrict__ W, int8_t* __restrict__ Wi8, float* __restrict__ sw, int n, int k) {
    int r = blockIdx.x;
    if (r >= n) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nblk = k >> 5, n_grp = k >> 8;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* wr = W + (size_t)r * rbytes;
    const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    int8_t* dst = Wi8 + (size_t)r * k;
    float* swr = sw + (size_t)r * n_grp;
    int half_l = lane >> 4, idx16 = lane & 15;
    for (int g = wid; g < n_grp; g += 4) {
        int b0 = g * 8;
        float v[8];
        float am = 0.0f;
        for (int bi = 0; bi < 8; ++bi) {
            float d = __half2float(wd[b0 + bi]);
            uint8_t byte = wr[(size_t)(b0 + bi) * 16u + idx16];
            int qv = half_l ? ((int)(byte >> 4) - 8) : ((int)(byte & 0x0fu) - 8);
            float val = d * (float)qv;
            v[bi] = val;
            am = fmaxf(am, fabsf(val));
        }
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        if (lane == 0) swr[g] = am * (1.0f / 127.0f);
        for (int bi = 0; bi < 8; ++bi) {
            int q = __float2int_rn(v[bi] * inv);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            dst[(size_t)(b0 + bi) * 32u + lane] = (int8_t)q;
        }
    }
}

extern "C" __global__ void rocm_dequant_q8_0_to_i8_g256_k(const uint8_t* __restrict__ W, int8_t* __restrict__ Wi8, float* __restrict__ sw, int n, int k) {
    int r = blockIdx.x;
    if (r >= n) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nblk = k >> 5, n_grp = k >> 8;
    const uint8_t* wr = W + (size_t)r * (size_t)nblk * 34u;
    int8_t* dst = Wi8 + (size_t)r * k;
    float* swr = sw + (size_t)r * n_grp;
    for (int g = wid; g < n_grp; g += 4) {
        int b0 = g * 8;
        float v[8];
        float am = 0.0f;
        for (int bi = 0; bi < 8; ++bi) {
            const uint8_t* bp = wr + (size_t)(b0 + bi) * 34u;
            uint16_t dh_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
            float d = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
            float val = d * (float)((int8_t)bp[2 + lane]);
            v[bi] = val;
            am = fmaxf(am, fabsf(val));
        }
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        if (lane == 0) swr[g] = am * (1.0f / 127.0f);
        for (int bi = 0; bi < 8; ++bi) {
            int q = __float2int_rn(v[bi] * inv);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            dst[(size_t)(b0 + bi) * 32u + lane] = (int8_t)q;
        }
    }
}

extern "C" __global__ void rocm_q8_1_to_i8_g256_k(const q8_1_blk_w8* __restrict__ Xq, int8_t* __restrict__ Xi8, float* __restrict__ sx, int k, int B) {
    int t = blockIdx.x;
    if (t >= B) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nblk = k >> 5, n_grp = k >> 8;
    const q8_1_blk_w8* xr = Xq + (size_t)t * nblk;
    int8_t* dst = Xi8 + (size_t)t * k;
    float* sxr = sx + (size_t)t * n_grp;
    for (int g = wid; g < n_grp; g += 4) {
        int b0 = g * 8;
        float am = 0.0f;
        float ds[8];
        for (int bi = 0; bi < 8; ++bi) {
            ds[bi] = xr[b0 + bi].d;
            am = fmaxf(am, fabsf(ds[bi]) * 127.0f);
        }
        float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        if (lane == 0) sxr[g] = am * (1.0f / 127.0f);
        for (int bi = 0; bi < 8; ++bi) {
            int q = __float2int_rn(ds[bi] * inv * (float)xr[b0 + bi].q[lane]);
            if (q > 127) q = 127; else if (q < -127) q = -127;
            dst[(size_t)(b0 + bi) * 32u + lane] = (int8_t)q;
        }
    }
}

template<bool OutF16>
__global__ __launch_bounds__(256) void rocm_gemm_w8a8_g256_wmma128_k(
    const int8_t* __restrict__ W_i8,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n + 127) >> 7;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][128][9];
    __shared__ uint2 sm_w[2][128][9];
    __shared__ float sm_sx[2][128];
    __shared__ float sm_sw[2][128];

    int lr = tid >> 1, c4 = (tid & 1) << 2, bg = blk_b0 + lr, ng = blk_n0 + lr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    const int8_t* xp_base = bg_ok ? (X_i8 + (size_t)bg * k + c4 * 8) : X_i8;
    const int8_t* wp_base = ng_ok ? (W_i8 + (size_t)ng * k + c4 * 8) : W_i8;
    int4 xv0 = make_int4(0, 0, 0, 0), xv1 = make_int4(0, 0, 0, 0);
    int4 wv0 = make_int4(0, 0, 0, 0), wv1 = make_int4(0, 0, 0, 0);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            const int4* xp = reinterpret_cast<const int4*>(xp_base + k0);
            xv0 = xp[0];
            xv1 = xp[1];
        }
        if (ng_ok) {
            const int4* wp = reinterpret_cast<const int4*>(wp_base + k0);
            wv0 = wp[0];
            wv1 = wp[1];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][lr][c4 + 0] = make_uint2(xv0.x, xv0.y);
        sm_x[buf][lr][c4 + 1] = make_uint2(xv0.z, xv0.w);
        sm_x[buf][lr][c4 + 2] = make_uint2(xv1.x, xv1.y);
        sm_x[buf][lr][c4 + 3] = make_uint2(xv1.z, xv1.w);
        sm_w[buf][lr][c4 + 0] = make_uint2(wv0.x, wv0.y);
        sm_w[buf][lr][c4 + 1] = make_uint2(wv0.z, wv0.w);
        sm_w[buf][lr][c4 + 2] = make_uint2(wv1.x, wv1.y);
        sm_w[buf][lr][c4 + 3] = make_uint2(wv1.z, wv1.w);
    };

    float acc0[4][8];
    float acc1[4][8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { acc0[j][i] = 0.0f; acc1[j][i] = 0.0f; }
    }

    int xm0 = wm * 32 + col, xm1 = wm * 32 + 16 + col, wn0 = wn * 64 + col;
    int n_grp = k >> 8;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    if (tid < 128) {
        int rb = blk_b0 + tid;
        int rn = blk_n0 + tid;
        sm_sx[0][tid] = (rb < B) ? sx[(size_t)rb * n_grp] : 0.0f;
        sm_sw[0][tid] = (rn < n) ? sw[(size_t)rn * n_grp] : 0.0f;
    }
    __syncthreads();
    for (int g = 0; g < n_grp; ++g) {
        int gbuf = g & 1;
        int ngbuf = gbuf ^ 1;
        wmma_i8_f c0[4], c1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { c0[j] = {0,0,0,0,0,0,0,0}; c1[j] = {0,0,0,0,0,0,0,0}; }
        for (int s = 0; s < 4; ++s) {
            int step = g * 4 + s;
            int k0 = step * 64;
            int cur = step & 1, nxt = cur ^ 1;
            if (k0 + 64 < k) prefetch_g(k0 + 64);
            if (s == 1 && g + 1 < n_grp && tid < 128) {
                int rb = blk_b0 + tid;
                int rn = blk_n0 + tid;
                sm_sx[ngbuf][tid] = (rb < B) ? sx[(size_t)rb * n_grp + (g + 1)] : 0.0f;
                sm_sw[ngbuf][tid] = (rn < n) ? sw[(size_t)rn * n_grp + (g + 1)] : 0.0f;
            }
            uint2 x0u = sm_x[cur][xm0][half];
            uint2 x1u = sm_x[cur][xm1][half];
            uint2 w0u = sm_w[cur][wn0 + 0][half];
            uint2 w1u = sm_w[cur][wn0 + 16][half];
            uint2 w2u = sm_w[cur][wn0 + 32][half];
            uint2 w3u = sm_w[cur][wn0 + 48][half];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                wmma_i2_f ax0 = {(int32_t)x0u.x, (int32_t)x0u.y};
                wmma_i2_f ax1 = {(int32_t)x1u.x, (int32_t)x1u.y};
                wmma_i2_f bw0 = {(int32_t)w0u.x, (int32_t)w0u.y};
                wmma_i2_f bw1 = {(int32_t)w1u.x, (int32_t)w1u.y};
                wmma_i2_f bw2 = {(int32_t)w2u.x, (int32_t)w2u.y};
                wmma_i2_f bw3 = {(int32_t)w3u.x, (int32_t)w3u.y};
                if (ks < 3) {
                    int ko = (ks + 1) * 2 + half;
                    x0u = sm_x[cur][xm0][ko];
                    x1u = sm_x[cur][xm1][ko];
                    w0u = sm_w[cur][wn0 + 0][ko];
                    w1u = sm_w[cur][wn0 + 16][ko];
                    w2u = sm_w[cur][wn0 + 32][ko];
                    w3u = sm_w[cur][wn0 + 48][ko];
                }
                c0[0] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw0, c0[0], false);
                c1[0] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw0, c1[0], false);
                c0[1] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw1, c0[1], false);
                c1[1] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw1, c1[1], false);
                c0[2] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw2, c0[2], false);
                c1[2] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw2, c1[2], false);
                c0[3] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw3, c0[3], false);
                c1[3] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw3, c1[3], false);
            }
            if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float sw_v = sm_sw[gbuf][wn0 + j * 16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[j][i] = fmaf((float)c0[j][i], sw_v * sm_sx[gbuf][lm0 + i], acc0[j][i]);
                acc1[j][i] = fmaf((float)c1[j][i], sw_v * sm_sx[gbuf][lm1 + i], acc1[j][i]);
            }
        }
    }

    if constexpr (OutF16) {
        __half* Yh = reinterpret_cast<__half*>(Y);
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm0 + i;
            if (bt < B) {
                __half* yr = Yh + (size_t)bt * n;
                for (int j = 0; j < 4; ++j) {
                    int rn = blk_n0 + wn0 + j * 16;
                    if (rn < n) yr[rn] = __float2half(acc0[j][i]);
                }
            }
        }
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm1 + i;
            if (bt < B) {
                __half* yr = Yh + (size_t)bt * n;
                for (int j = 0; j < 4; ++j) {
                    int rn = blk_n0 + wn0 + j * 16;
                    if (rn < n) yr[rn] = __float2half(acc1[j][i]);
                }
            }
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm0 + i;
            if (bt < B) {
                float* yr = Y + (size_t)bt * n;
                for (int j = 0; j < 4; ++j) {
                    int rn = blk_n0 + wn0 + j * 16;
                    if (rn < n) yr[rn] = acc0[j][i];
                }
            }
        }
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm1 + i;
            if (bt < B) {
                float* yr = Y + (size_t)bt * n;
                for (int j = 0; j < 4; ++j) {
                    int rn = blk_n0 + wn0 + j * 16;
                    if (rn < n) yr[rn] = acc1[j][i];
                }
            }
        }
    }
}

template<bool InF16>
__global__ void rocm_flux_swiglu_to_i8_g256_k(
    const void* __restrict__ x_in,
    int8_t* __restrict__ xi8,
    float* __restrict__ sx,
    float* __restrict__ out_f32,
    int inner_dim,
    int seq_len,
    int write_i8)
{
    int g_idx = blockIdx.x;
    int r = blockIdx.y;
    int tid = threadIdx.x;
    int col = g_idx * 256 + tid;
    if (r >= seq_len || col >= inner_dim) return;
    size_t src_base = (size_t)r * (size_t)(inner_dim * 2);
    float g, u;
    if constexpr (InF16) {
        const __half* xh = reinterpret_cast<const __half*>(x_in);
        g = __half2float(xh[src_base + col]);
        u = __half2float(xh[src_base + inner_dim + col]);
    } else {
        const float* xf = reinterpret_cast<const float*>(x_in);
        g = xf[src_base + col];
        u = xf[src_base + inner_dim + col];
    }
    float act = (g / (1.0f + expf(-g))) * u;
    if (!write_i8) {
        out_f32[(size_t)r * inner_dim + col] = act;
        return;
    }
    float am = fabsf(act);
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    __shared__ float sm[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        if (lane == 0) {
            sm[0] = (m > 1e-8f) ? (127.0f / m) : 0.0f;
            sx[(size_t)r * (inner_dim >> 8) + g_idx] = (m > 1e-8f) ? (m * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    int q = __float2int_rn(act * sm[0]);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    xi8[(size_t)r * inner_dim + col] = (int8_t)q;
}

static __device__ __forceinline__ int8_t rocm_q_i8(float val, float qinv) {
    int q = __float2int_rn(val * qinv);
    return (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
}

__global__ void rocm_flux_adaln_m2_to_i8_g256_k(
    const float* __restrict__ x,
    const float* __restrict__ mod_vec,
    int8_t* __restrict__ xi8,
    float* __restrict__ sx,
    int dim, int seq_len, float eps, int mode)
{
    int row = blockIdx.x;
    if (row >= seq_len) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int d4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * dim);
    const float4* sh4 = (mode == 0) ? reinterpret_cast<const float4*>(mod_vec) : nullptr;
    const float4* sc4 = reinterpret_cast<const float4*>(mode == 0 ? (mod_vec + dim) : mod_vec);
    __shared__ float sm[8];
    float4 cache[8];
    int n_it = (d4 + 255) >> 8;
    float s = 0.0f;
    for (int it = 0; it < n_it; ++it) {
        int i = it * 256 + tid;
        if (i < d4) {
            float4 v = x4[i];
            cache[it] = v;
            s += (v.x + v.y) + (v.z + v.w);
        }
    }
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
    if (lane == 0) sm[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0) sm[0] = t / (float)dim;
    }
    __syncthreads();
    float mean = sm[0];
    float var = 0.0f;
    for (int it = 0; it < n_it; ++it) {
        int i = it * 256 + tid;
        if (i < d4) {
            float4 v = cache[it];
            float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
            var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        }
    }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor(var, off, 32);
    if (lane == 0) sm[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor(t, off, 32);
        if (lane == 0) sm[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    float inv = sm[0];
    int n_grp = dim >> 8;
    int8_t* dst_r = xi8 + (size_t)row * dim;
    float* sx_r = sx + (size_t)row * n_grp;
    for (int it = 0; it < n_it; ++it) {
        int i = it * 256 + tid;
        float4 yv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float am = 0.0f;
        if (i < d4) {
            float4 v = cache[it];
            float4 sc = sc4[i];
            float4 sh = sh4 ? sh4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            yv = make_float4(
                fmaf((v.x - mean) * inv, 1.0f + sc.x, sh.x),
                fmaf((v.y - mean) * inv, 1.0f + sc.y, sh.y),
                fmaf((v.z - mean) * inv, 1.0f + sc.z, sh.z),
                fmaf((v.w - mean) * inv, 1.0f + sc.w, sh.w));
            am = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
        }
        int g_local = tid >> 6;
        int g_idx = it * 4 + g_local;
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        if (lane == 0) sm[wid] = am;
        __syncthreads();
        if (i < d4) {
            float gm = fmaxf(sm[g_local * 2], sm[g_local * 2 + 1]);
            float qinv = (gm > 1e-8f) ? (127.0f / gm) : 0.0f;
            if ((tid & 63) == 0 && g_idx < n_grp) sx_r[g_idx] = (gm > 1e-8f) ? (gm * (1.0f / 127.0f)) : 0.0f;
            int32_t pk = rocm_pack4_i8_w8(rocm_q_i8(yv.x, qinv), rocm_q_i8(yv.y, qinv), rocm_q_i8(yv.z, qinv), rocm_q_i8(yv.w, qinv));
            reinterpret_cast<int32_t*>(dst_r)[i] = pk;
        }
        __syncthreads();
    }
}

extern "C" __global__ void rocm_dequant_q4_soa_to_i8_k(const uint8_t* __restrict__ W, int8_t* __restrict__ Wi8, float* __restrict__ sw, int n, int k) {
    int r = blockIdx.x;
    if (r >= n) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* wr = W + (size_t)r * rbytes;
    const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    float amax = 0.0f;
    for (int b = tid; b < nblk; b += 128) {
        float d = __half2float(wd[b]);
        const uint8_t* wq = wr + (size_t)b * 16u;
        float bm = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = wq[j];
            bm = fmaxf(bm, fabsf((float)((int)(byte & 0x0fu) - 8)));
            bm = fmaxf(bm, fabsf((float)((int)(byte >> 4) - 8)));
        }
        amax = fmaxf(amax, fabsf(d) * bm);
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor(g, 2, 32));
        g = fmaxf(g, __shfl_xor(g, 1, 32));
        if (lane == 0) { sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f; sw[r] = g * (1.0f / 127.0f); }
    }
    __syncthreads();
    float inv = sm[0];
    int8_t* dst = Wi8 + (size_t)r * k;
    for (int b = tid; b < nblk; b += 128) {
        float sc = __half2float(wd[b]) * inv;
        const uint8_t* wq = wr + (size_t)b * 16u;
        int8_t* db = dst + (size_t)b * 32u;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = wq[j];
            int q0 = __float2int_rn(sc * (float)((int)(byte & 0x0fu) - 8));
            int q1 = __float2int_rn(sc * (float)((int)(byte >> 4) - 8));
            if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
            if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
            db[j] = (int8_t)q0;
            db[j + 16] = (int8_t)q1;
        }
    }
}

extern "C" __global__ void rocm_dequant_q8_0_to_i8_k(const uint8_t* __restrict__ W, int8_t* __restrict__ Wi8, float* __restrict__ sw, int n, int k) {
    int r = blockIdx.x;
    if (r >= n) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nblk = k >> 5;
    const uint8_t* wr = W + (size_t)r * (size_t)nblk * 34u;
    float amax = 0.0f;
    for (int b = tid; b < nblk; b += 128) {
        const uint8_t* bp = wr + (size_t)b * 34u;
        uint16_t dh_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
        int bm = 0;
        for (int j = 0; j < 32; ++j) {
            int v = (int)((int8_t)bp[2 + j]);
            int av = v < 0 ? -v : v;
            if (av > bm) bm = av;
        }
        amax = fmaxf(amax, fabsf(d) * (float)bm);
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor(g, 2, 32));
        g = fmaxf(g, __shfl_xor(g, 1, 32));
        if (lane == 0) { sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f; sw[r] = g * (1.0f / 127.0f); }
    }
    __syncthreads();
    float inv = sm[0];
    int8_t* dst = Wi8 + (size_t)r * k;
    for (int b = tid; b < nblk; b += 128) {
        const uint8_t* bp = wr + (size_t)b * 34u;
        uint16_t dh_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float sc = __half2float(*reinterpret_cast<const __half*>(&dh_bits)) * inv;
        int8_t* db = dst + (size_t)b * 32u;
        for (int j = 0; j < 32; ++j) {
            int q = __float2int_rn(sc * (float)((int8_t)bp[2 + j]));
            db[j] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
        }
    }
}

extern "C" __global__ void rocm_q8_1_to_i8_row_k(const q8_1_blk_w8* __restrict__ Xq, int8_t* __restrict__ Xi8, float* __restrict__ sx, int k, int B) {
    int t = blockIdx.x;
    if (t >= B) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nblk = k >> 5;
    const q8_1_blk_w8* xr = Xq + (size_t)t * nblk;
    float amax = 0.0f;
    for (int b = tid; b < nblk; b += 128) amax = fmaxf(amax, fabsf(xr[b].d) * 127.0f);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor(g, 2, 32));
        g = fmaxf(g, __shfl_xor(g, 1, 32));
        if (lane == 0) { sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f; sx[t] = g * (1.0f / 127.0f); }
    }
    __syncthreads();
    float inv = sm[0];
    int8_t* dst = Xi8 + (size_t)t * k;
    for (int b = wid; b < nblk; b += 4) {
        float ratio = xr[b].d * inv;
        int q = __float2int_rn(ratio * (float)xr[b].q[lane]);
        dst[(size_t)b * 32u + lane] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
    }
}

extern "C" __global__ void rocm_gemm_w8a8_wmma128_k(
    const int8_t* __restrict__ W_i8,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    if (gridDim.x > 4 && gridDim.y >= 2) {
        int full_strips = gridDim.x >> 2;
        int full_ctas = full_strips * 4 * gridDim.y;
        int lin = blockIdx.y * gridDim.x + blockIdx.x;
        if (lin < full_ctas) {
            int strip = lin / (4 * gridDim.y);
            int rem = lin - strip * (4 * gridDim.y);
            by = rem >> 2;
            bx = (strip << 2) + (rem & 3);
        } else {
            int rem = lin - full_ctas;
            int w_x = gridDim.x - (full_strips << 2);
            by = rem / w_x;
            bx = (full_strips << 2) + (rem - by * w_x);
        }
    }
    int wm = warp >> 1, wn = warp & 1, blk_n0 = bx * 128, blk_b0 = by * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;
    __shared__ uint2 sm_x[2][128][5];
    __shared__ uint2 sm_w[2][128][5];
    int lr = tid >> 1, c2 = (tid & 1) << 1, bg = blk_b0 + lr, ng = blk_n0 + lr;
    int4 xv = make_int4(0, 0, 0, 0), wv = make_int4(0, 0, 0, 0);
    auto prefetch_g = [&](int k0) {
        xv = (bg < B) ? *reinterpret_cast<const int4*>(X_i8 + (size_t)bg * k + k0 + c2 * 8) : make_int4(0, 0, 0, 0);
        wv = (ng < n) ? *reinterpret_cast<const int4*>(W_i8 + (size_t)ng * k + k0 + c2 * 8) : make_int4(0, 0, 0, 0);
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][lr][c2 + 0] = make_uint2(xv.x, xv.y);
        sm_x[buf][lr][c2 + 1] = make_uint2(xv.z, xv.w);
        sm_w[buf][lr][c2 + 0] = make_uint2(wv.x, wv.y);
        sm_w[buf][lr][c2 + 1] = make_uint2(wv.z, wv.w);
    };
    wmma_i8_f c0[4], c1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { c0[j] = {0, 0, 0, 0, 0, 0, 0, 0}; c1[j] = {0, 0, 0, 0, 0, 0, 0, 0}; }
    int xm0 = wm * 32 + col, xm1 = wm * 32 + 16 + col, wn0 = wn * 64 + col;
    prefetch_g(0); commit_lds(0); __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 32, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 32 < k) prefetch_g(k0 + 32);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int ko = ks * 2 + half;
            uint2 x0u = sm_x[cur][xm0][ko], x1u = sm_x[cur][xm1][ko];
            uint2 w0u = sm_w[cur][wn0 + 0][ko], w1u = sm_w[cur][wn0 + 16][ko];
            uint2 w2u = sm_w[cur][wn0 + 32][ko], w3u = sm_w[cur][wn0 + 48][ko];
            wmma_i2_f ax0 = {(int32_t)x0u.x, (int32_t)x0u.y};
            wmma_i2_f ax1 = {(int32_t)x1u.x, (int32_t)x1u.y};
            wmma_i2_f bw0 = {(int32_t)w0u.x, (int32_t)w0u.y};
            wmma_i2_f bw1 = {(int32_t)w1u.x, (int32_t)w1u.y};
            wmma_i2_f bw2 = {(int32_t)w2u.x, (int32_t)w2u.y};
            wmma_i2_f bw3 = {(int32_t)w3u.x, (int32_t)w3u.y};
            c0[0] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw0, c0[0], false);
            c1[0] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw0, c1[0], false);
            c0[1] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw1, c0[1], false);
            c1[1] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw1, c1[1], false);
            c0[2] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw2, c0[2], false);
            c1[2] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw2, c1[2], false);
            c0[3] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw3, c0[3], false);
            c1[3] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw3, c1[3], false);
        }
        if (k0 + 32 < k) { commit_lds(nxt); __syncthreads(); }
    }
    float sw_c[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { int rn = blk_n0 + wn * 64 + j * 16 + col; sw_c[j] = (rn < n) ? sw[rn] : 0.0f; }
    int bt0 = blk_b0 + wm * 32 + half * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = bt0 + i;
        if (bt < B) {
            float sx_v = sx[bt];
            float* yr = Y + (size_t)bt * n;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { int rn = blk_n0 + wn * 64 + j * 16 + col; if (rn < n) yr[rn] = (float)c0[j][i] * sw_c[j] * sx_v; }
        }
    }
    int bt1 = blk_b0 + wm * 32 + 16 + half * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = bt1 + i;
        if (bt < B) {
            float sx_v = sx[bt];
            float* yr = Y + (size_t)bt * n;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { int rn = blk_n0 + wn * 64 + j * 16 + col; if (rn < n) yr[rn] = (float)c1[j][i] * sw_c[j] * sx_v; }
        }
    }
}

extern "C" __global__ void rocm_vae_pack_w_i8_k(const float* __restrict__ w, int8_t* __restrict__ wi8, float* __restrict__ sw, int cout, int k_raw, int k_pad) {
    int co = blockIdx.x;
    if (co >= cout) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* wr = w + (size_t)co * k_raw;
    float amax = 0.0f;
    for (int i = tid; i < k_raw; i += 128) amax = fmaxf(amax, fabsf(wr[i]));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor(g, 2, 32));
        g = fmaxf(g, __shfl_xor(g, 1, 32));
        if (lane == 0) { sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f; sw[co] = g * (1.0f / 127.0f); }
    }
    __syncthreads();
    float inv = sm[0];
    int8_t* dst = wi8 + (size_t)co * k_pad;
    for (int i = tid; i < k_pad; i += 128) {
        if (i < k_raw) {
            int q = __float2int_rn(wr[i] * inv);
            dst[i] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
        } else dst[i] = 0;
    }
}

extern "C" __global__ void rocm_vae_im2col_i8_k(const float* __restrict__ x, int8_t* __restrict__ xi8, float* __restrict__ sx, int cin, int hin, int win, int wout, int kh, int kw, int stride, int pad, int y0, int spix, int k_raw, int k_pad) {
    int p = blockIdx.x;
    if (p >= spix) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, oy = y0 + p / wout, ox = p % wout, khw = kh * kw;
    size_t hw = (size_t)hin * win;
    float amax = 0.0f;
    for (int k = tid; k < k_raw; k += 128) {
        int ci = k / khw, rem = k - ci * khw, ky = rem / kw, kx = rem - ky * kw, iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
        if (iy >= 0 && iy < hin && ix >= 0 && ix < win) amax = fmaxf(amax, fabsf(x[(size_t)ci * hw + (size_t)iy * win + ix]));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor(g, 2, 32)); g = fmaxf(g, __shfl_xor(g, 1, 32));
        if (lane == 0) { sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f; sx[p] = g * (1.0f / 127.0f); }
    }
    __syncthreads();
    float inv = sm[0];
    int8_t* dst = xi8 + (size_t)p * k_pad;
    for (int k = tid; k < k_pad; k += 128) {
        if (k < k_raw) {
            int ci = k / khw, rem = k - ci * khw, ky = rem / kw, kx = rem - ky * kw, iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
            float v = (iy >= 0 && iy < hin && ix >= 0 && ix < win) ? x[(size_t)ci * hw + (size_t)iy * win + ix] : 0.0f;
            int q = __float2int_rn(v * inv);
            dst[k] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
        } else dst[k] = 0;
    }
}

static float* g_rocm_vae_amax = nullptr;
static size_t g_rocm_vae_amax_cap = 0;
static const void* g_rocm_vae_amax_tag = nullptr;
static size_t g_rocm_vae_amax_hw = 0;

extern "C" __global__ void rocm_vae_gn_apply_amax_k(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    const float2* __restrict__ stats, float* __restrict__ y, float* __restrict__ amax_hw,
    int c, int hw4, int groups, float eps, int do_silu)
{
    int tid = threadIdx.x;
    int sp4 = blockIdx.x * 256 + tid;
    __shared__ float sm_sc[512];
    __shared__ float sm_bi[512];
    int cpg = c / groups;
    for (int ch = tid; ch < c; ch += 256) {
        float2 st = stats[ch / cpg];
        float sc = rsqrtf(st.y + eps) * w[ch];
        sm_sc[ch] = sc;
        sm_bi[ch] = b[ch] - st.x * sc;
    }
    __syncthreads();
    if (sp4 >= hw4) return;
    float4 am = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* y4 = reinterpret_cast<float4*>(y);
    for (int ch = 0; ch < c; ++ch) {
        float sc = sm_sc[ch];
        float bi = sm_bi[ch];
        size_t idx = (size_t)ch * (size_t)hw4 + (size_t)sp4;
        float4 v = x4[idx];
        v.x = fmaf(v.x, sc, bi);
        v.y = fmaf(v.y, sc, bi);
        v.z = fmaf(v.z, sc, bi);
        v.w = fmaf(v.w, sc, bi);
        if (do_silu) {
            v.x = v.x / (1.0f + __expf(-v.x));
            v.y = v.y / (1.0f + __expf(-v.y));
            v.z = v.z / (1.0f + __expf(-v.z));
            v.w = v.w / (1.0f + __expf(-v.w));
        }
        y4[idx] = v;
        am.x = fmaxf(am.x, fabsf(v.x));
        am.y = fmaxf(am.y, fabsf(v.y));
        am.z = fmaxf(am.z, fabsf(v.z));
        am.w = fmaxf(am.w, fabsf(v.w));
    }
    reinterpret_cast<float4*>(amax_hw)[sp4] = am;
}

extern "C" __global__ void rocm_vae_pix_amax_k(const float* __restrict__ x, float* __restrict__ amax_hw, int cin, int hw) {
    if ((hw & 3) == 0) {
        int p4 = blockIdx.x * blockDim.x + threadIdx.x;
        int hw4 = hw >> 2;
        if (p4 >= hw4) return;
        float4 am = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int c = 0; c < cin; ++c) {
            float4 v = x4[(size_t)c * hw4 + p4];
            am.x = fmaxf(am.x, fabsf(v.x)); am.y = fmaxf(am.y, fabsf(v.y));
            am.z = fmaxf(am.z, fabsf(v.z)); am.w = fmaxf(am.w, fabsf(v.w));
        }
        reinterpret_cast<float4*>(amax_hw)[p4] = am;
        return;
    }
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= hw) return;
    float am = 0.0f;
    size_t hws = (size_t)hw;
    for (int c = 0; c < cin; ++c) {
        am = fmaxf(am, fabsf(x[(size_t)c * hws + p]));
    }
    amax_hw[p] = am;
}

extern "C" __global__ void rocm_vae_im2col_3x3_i8_k(const float* __restrict__ x, const float* __restrict__ amax_hw, int8_t* __restrict__ xi8, float* __restrict__ sx, int cin, int hin, int win, int wout, int y0, int k_raw, int k_pad) {
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, ox0 = blockIdx.x * 32, oy = y0 + blockIdx.y, ox = ox0 + lane, n_px = min(32, wout - ox0), p0 = blockIdx.y * wout + ox0;
    size_t hw = (size_t)hin * win;
    __shared__ float sm_r[4][3][34];
    __shared__ int8_t sm_t[32][36];
    __shared__ float sm_inv[32];
    if (warp == 0) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            int iy = oy + r - 1;
            bool vy = (iy >= 0 && iy < hin);
            const float* rp = vy ? (amax_hw + (size_t)iy * win) : nullptr;
            sm_r[0][r][lane + 1] = (vy && ox < win) ? rp[ox] : 0.0f;
            if (lane == 0) sm_r[0][r][0] = (vy && ox0 > 0) ? rp[ox0 - 1] : 0.0f;
            if (lane == 31) sm_r[0][r][33] = (vy && ox0 + 32 < win) ? rp[ox0 + 32] : 0.0f;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float g = 0.0f;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int c = 0; c < 3; ++c) g = fmaxf(g, sm_r[0][r][lane + c]);
        }
        if (lane < n_px) sx[p0 + lane] = g * (1.0f / 127.0f);
        sm_inv[lane] = (g > 1e-8f) ? (127.0f / g) : 0.0f;
    }
    __syncthreads();
    float inv = sm_inv[lane];
    for (int c0 = 0; c0 < cin; c0 += 4) {
        int ci = c0 + warp;
        if (ci < cin) {
            size_t cb = (size_t)ci * hw;
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                int iy = oy + r - 1;
                bool vy = (iy >= 0 && iy < hin);
                const float* rp = vy ? (x + cb + (size_t)iy * win) : nullptr;
                sm_r[warp][r][lane + 1] = (vy && ox < win) ? rp[ox] : 0.0f;
                if (lane == 0) sm_r[warp][r][0] = (vy && ox0 > 0) ? rp[ox0 - 1] : 0.0f;
                if (lane == 31) sm_r[warp][r][33] = (vy && ox0 + 32 < win) ? rp[ox0 + 32] : 0.0f;
            }
            int base = warp * 9;
#pragma unroll
            for (int r = 0; r < 3; ++r) {
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    int q = __float2int_rn(sm_r[warp][r][lane + c] * inv);
                    sm_t[lane][base + r * 3 + c] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
                }
            }
        }
        __syncthreads();
        int n_k = min(4, cin - c0) * 9, k_off = c0 * 9;
        if (n_k == 36) {
            for (int px = warp; px < n_px; px += 4) {
                int32_t* dst4 = reinterpret_cast<int32_t*>(xi8 + (size_t)(p0 + px) * k_pad + k_off);
                const int32_t* src4 = reinterpret_cast<const int32_t*>(sm_t[px]);
                if (lane < 9) dst4[lane] = src4[lane];
            }
        } else {
            for (int px = warp; px < n_px; px += 4) {
                int8_t* dst = xi8 + (size_t)(p0 + px) * k_pad + k_off;
                if (lane < n_k) dst[lane] = sm_t[px][lane];
                if (lane + 32 < n_k) dst[lane + 32] = sm_t[px][lane + 32];
            }
        }
        __syncthreads();
    }
    if (k_pad > k_raw) for (int px = warp; px < n_px; px += 4) {
        int8_t* dst = xi8 + (size_t)(p0 + px) * k_pad;
        for (int k = k_raw + lane; k < k_pad; k += 32) dst[k] = 0;
    }
}

extern "C" __global__ void rocm_vae_im2col_small_i8_k(
    const float* __restrict__ x, const float* __restrict__ amax_hw,
    int8_t* __restrict__ xi8, float* __restrict__ sx,
    int cin, int hin, int win, int wout, int kh, int kw, int pad, int y0, int k_raw, int k_pad)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int ox0 = blockIdx.x * 32, oy = y0 + blockIdx.y;
    int n_px = min(32, wout - ox0);
    int p0 = blockIdx.y * wout + ox0;
    size_t hw = (size_t)hin * (size_t)win;
    int khw = kh * kw;
    int halo_w = 32 + kw - 1;
    __shared__ float sm_r[4][3][36];
    __shared__ int8_t sm_t[32][48];
    __shared__ float sm_inv[32];
    if (warp == 0) {
        for (int r = 0; r < kh; ++r) {
            int iy = oy + r - pad;
            bool vy = (iy >= 0 && iy < hin);
            const float* rp = vy ? (amax_hw + (size_t)iy * (size_t)win) : nullptr;
            for (int j = lane; j < halo_w; j += 32) {
                int ix = ox0 - pad + j;
                sm_r[0][r][j] = (vy && ix >= 0 && ix < win) ? rp[ix] : 0.0f;
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        float g = 0.0f;
        for (int r = 0; r < kh; ++r) {
            for (int c = 0; c < kw; ++c) {
                g = fmaxf(g, sm_r[0][r][lane + c]);
            }
        }
        if (lane < n_px) sx[p0 + lane] = g * (1.0f / 127.0f);
        sm_inv[lane] = (g > 1e-8f) ? (127.0f / g) : 0.0f;
    }
    __syncthreads();
    float inv = sm_inv[lane];
    for (int c0 = 0; c0 < cin; c0 += 4) {
        int ci = c0 + warp;
        if (ci < cin) {
            size_t cb = (size_t)ci * hw;
            for (int r = 0; r < kh; ++r) {
                int iy = oy + r - pad;
                bool vy = (iy >= 0 && iy < hin);
                const float* rp = vy ? (x + cb + (size_t)iy * (size_t)win) : nullptr;
                for (int j = lane; j < halo_w; j += 32) {
                    int ix = ox0 - pad + j;
                    sm_r[warp][r][j] = (vy && ix >= 0 && ix < win) ? rp[ix] : 0.0f;
                }
            }
            int base = warp * khw;
            for (int r = 0; r < kh; ++r) {
                for (int c = 0; c < kw; ++c) {
                    int q = __float2int_rn(sm_r[warp][r][lane + c] * inv);
                    sm_t[lane][base + r * kw + c] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
                }
            }
        }
        __syncthreads();
        int n_k = min(4, cin - c0) * khw;
        int k_off = c0 * khw;
        for (int px = warp; px < n_px; px += 4) {
            int8_t* dst = xi8 + (size_t)(p0 + px) * (size_t)k_pad + k_off;
            for (int j = lane; j < n_k; j += 32) dst[j] = sm_t[px][j];
        }
        __syncthreads();
    }
    if (k_pad > k_raw) {
        for (int px = warp; px < n_px; px += 4) {
            int8_t* dst = xi8 + (size_t)(p0 + px) * (size_t)k_pad;
            for (int k = k_raw + lane; k < k_pad; k += 32) dst[k] = 0;
        }
    }
}

extern "C" __global__ void rocm_gemm_w8a8_wmma128_vae_chw_k(
    const int8_t* __restrict__ W_i8, const int8_t* __restrict__ X_i8,
    const float* __restrict__ sw, const float* __restrict__ sx,
    const float* __restrict__ bias, float* __restrict__ y_chw,
    int n, int k, int B, int hout, int wout, int y0, int has_bias)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    if (gridDim.x > 4 && gridDim.y >= 2) {
        int full_strips = gridDim.x >> 2;
        int full_ctas = full_strips * 4 * gridDim.y;
        int lin = blockIdx.y * gridDim.x + blockIdx.x;
        if (lin < full_ctas) {
            int strip = lin / (4 * gridDim.y);
            int rem = lin - strip * (4 * gridDim.y);
            by = rem >> 2;
            bx = (strip << 2) + (rem & 3);
        } else {
            int rem = lin - full_ctas;
            int w_x = gridDim.x - (full_strips << 2);
            by = rem / w_x;
            bx = (full_strips << 2) + (rem - by * w_x);
        }
    }
    int wm = warp >> 1, wn = warp & 1, blk_n0 = bx * 128, blk_b0 = by * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;
    __shared__ union {
        struct { uint2 x[2][128][5]; uint2 w[2][128][5]; } k;
        float out[32][128];
    } sm;
    int lr = tid >> 1, c2 = (tid & 1) << 1, bg = blk_b0 + lr, ng = blk_n0 + lr;
    int4 xv = make_int4(0, 0, 0, 0), wv = make_int4(0, 0, 0, 0);
    auto prefetch_g = [&](int k0) {
        xv = (bg < B) ? *reinterpret_cast<const int4*>(X_i8 + (size_t)bg * k + k0 + c2 * 8) : make_int4(0, 0, 0, 0);
        wv = (ng < n) ? *reinterpret_cast<const int4*>(W_i8 + (size_t)ng * k + k0 + c2 * 8) : make_int4(0, 0, 0, 0);
    };
    auto commit_lds = [&](int buf) {
        sm.k.x[buf][lr][c2 + 0] = make_uint2(xv.x, xv.y);
        sm.k.x[buf][lr][c2 + 1] = make_uint2(xv.z, xv.w);
        sm.k.w[buf][lr][c2 + 0] = make_uint2(wv.x, wv.y);
        sm.k.w[buf][lr][c2 + 1] = make_uint2(wv.z, wv.w);
    };
    wmma_i8_f c0[4], c1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { c0[j] = {0,0,0,0,0,0,0,0}; c1[j] = {0,0,0,0,0,0,0,0}; }
    int xm0 = wm * 32 + col, xm1 = wm * 32 + 16 + col, wn0 = wn * 64 + col;
    prefetch_g(0); commit_lds(0); __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 32, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 32 < k) prefetch_g(k0 + 32);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int ko = ks * 2 + half;
            uint2 x0u = sm.k.x[cur][xm0][ko], x1u = sm.k.x[cur][xm1][ko];
            uint2 w0u = sm.k.w[cur][wn0 + 0][ko], w1u = sm.k.w[cur][wn0 + 16][ko];
            uint2 w2u = sm.k.w[cur][wn0 + 32][ko], w3u = sm.k.w[cur][wn0 + 48][ko];
            wmma_i2_f ax0 = {(int32_t)x0u.x, (int32_t)x0u.y};
            wmma_i2_f ax1 = {(int32_t)x1u.x, (int32_t)x1u.y};
            wmma_i2_f bw0 = {(int32_t)w0u.x, (int32_t)w0u.y};
            wmma_i2_f bw1 = {(int32_t)w1u.x, (int32_t)w1u.y};
            wmma_i2_f bw2 = {(int32_t)w2u.x, (int32_t)w2u.y};
            wmma_i2_f bw3 = {(int32_t)w3u.x, (int32_t)w3u.y};
            c0[0] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw0, c0[0], false);
            c1[0] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw0, c1[0], false);
            c0[1] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw1, c0[1], false);
            c1[1] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw1, c1[1], false);
            c0[2] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw2, c0[2], false);
            c1[2] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw2, c1[2], false);
            c0[3] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw3, c0[3], false);
            c1[3] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw3, c1[3], false);
        }
        if (k0 + 32 < k) { commit_lds(nxt); __syncthreads(); }
    }
    __syncthreads();
    float sw_c[4], bi_c[4], sx0[8], sx1[8];
    size_t hw = (size_t)hout * wout, y_base = (size_t)y0 * wout;
    for (int j = 0; j < 4; ++j) {
        int rn = blk_n0 + wn * 64 + j * 16 + col;
        sw_c[j] = (rn < n) ? sw[rn] : 0.0f; bi_c[j] = (has_bias && rn < n) ? bias[rn] : 0.0f;
    }
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;
    for (int i = 0; i < 8; ++i) {
        sx0[i] = (blk_b0 + lm0 + i < B) ? sx[blk_b0 + lm0 + i] : 0.0f;
        sx1[i] = (blk_b0 + lm1 + i < B) ? sx[blk_b0 + lm1 + i] : 0.0f;
    }
    bool aligned4 = (blk_b0 + 128 <= B) && (((y_base + blk_b0) & 3u) == 0u) && ((hw & 3u) == 0u);
    for (int cp = 0; cp < 4; ++cp) {
        int n_off = cp * 32;
        if (blk_n0 + n_off >= n) break;
        if (wn == (cp >> 1)) {
            int j0 = (cp & 1) * 2;
            #pragma unroll
            for (int dj = 0; dj < 2; ++dj) {
                int j = j0 + dj, lc = dj * 16 + col;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sm.out[lc][lm0 + i] = (float)c0[j][i] * sw_c[j] * sx0[i] + bi_c[j];
                    sm.out[lc][lm1 + i] = (float)c1[j][i] * sw_c[j] * sx1[i] + bi_c[j];
                }
            }
        }
        __syncthreads();
        if (aligned4 && blk_n0 + n_off + 32 <= n) {
            int col32 = tid & 31, ch0 = tid >> 5;
            for (int ch = ch0; ch < 32; ch += 8) {
                *reinterpret_cast<float4*>(y_chw + (size_t)(blk_n0 + n_off + ch) * hw + y_base + blk_b0 + col32 * 4) =
                    *reinterpret_cast<const float4*>(&sm.out[ch][col32 * 4]);
            }
        } else {
            int c_lim = min(32, n - (blk_n0 + n_off)), m_lim = min(128, B - blk_b0);
            for (int idx = tid; idx < c_lim * m_lim; idx += 256) {
                int lc = idx / m_lim, lm = idx - lc * m_lim;
                y_chw[(size_t)(blk_n0 + n_off + lc) * hw + y_base + blk_b0 + lm] = sm.out[lc][lm];
            }
        }
        if (cp < 3) __syncthreads();
    }
}

static bool g_rocm_q4_i8_full = false;

static int rocm_fp8_gemm_enabled() {
    static int en = -1;
    if (en < 0) {
        const char* ev = getenv("RAD_NO_FP8_GEMM");
        en = (rad_rocm_device_is_gfx12() && !(ev && ev[0] != '0')) ? 1 : 0;
    }
    return en;
}

static int rocm_q4_otf_fp8_enabled() {
    static int en = -1;
    if (en < 0) {
        const char* ev = getenv("RAD_Q4_OTF_FP8");
        en = (rocm_fp8_gemm_enabled() && !(ev && ev[0] == '0')) ? 1 : 0;
    }
    return en;
}

static bool rocm_get_w_as_i8(hipStream_t s, const uint8_t* w, int n, int k, bool is_q8, RocmW8Entry& out, bool want_fp8 = false) {
    int q8f = is_q8 ? 1 : 0;
    int fp8f = want_fp8 ? 1 : 0;
    auto it = g_rocm_q4_i8_cache.find(w);
    if (it != g_rocm_q4_i8_cache.end()) {
        if (it->second.n == n && it->second.k == k && it->second.is_q8 == q8f && it->second.is_fp8 == fp8f) {
            out = it->second;
            return true;
        }
        size_t old_bytes = (size_t)it->second.n * (size_t)it->second.k + (size_t)it->second.n * (size_t)it->second.n_grp * sizeof(float);
        (void)hipDeviceSynchronize();
        if (it->second.w) (void)hipFree(it->second.w);
        if (it->second.sw) (void)hipFree(it->second.sw);
        if (g_rocm_q4_i8_bytes >= old_bytes) g_rocm_q4_i8_bytes -= old_bytes;
        else g_rocm_q4_i8_bytes = 0;
        g_rocm_q4_i8_cache.erase(it);
    }
    int n_grp = fp8f ? 1 : (((k & 255) == 0) ? (k >> 8) : 1);
    size_t w_bytes = (size_t)n * (size_t)k;
    size_t s_elems = (size_t)n * (size_t)n_grp;
    size_t s_bytes = s_elems * sizeof(float);
    bool can_cache = false;
    if (!g_rocm_q4_i8_full && g_rocm_q4_i8_bytes + w_bytes + s_bytes <= kMaxRocmQ4I8Cache) {
        size_t free_b = 0, tot_b = 0;
        if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess) {
            size_t cap = (g_rocm_flux_mode == 0 && tot_b <= (40ULL << 30)) ? (4ULL << 30) : kMaxRocmQ4I8Cache;
            size_t reserve = (g_rocm_flux_mode == 0 && tot_b <= (40ULL << 30)) ? (512ULL << 20) : (1536ULL << 20);
            if (g_rocm_q4_i8_bytes + w_bytes + s_bytes <= cap && free_b >= w_bytes + s_bytes + reserve) {
                can_cache = true;
            } else if (g_rocm_flux_mode == 0 && free_b < reserve + (64ULL << 20)) {
                g_rocm_q4_i8_full = true;
            }
        }
    }
    if (can_cache) {
        int8_t* wi8 = nullptr;
        float* sw = nullptr;
        if (hipMalloc(&wi8, w_bytes) == hipSuccess) {
            if (hipMalloc(&sw, s_bytes) == hipSuccess) {
                if (fp8f) {
                    if (is_q8) rocm_dequant_q8_0_to_fp8_row_k<<<n, 128, 0, s>>>(w, reinterpret_cast<uint8_t*>(wi8), sw, n, k);
                    else rocm_dequant_q4_soa_to_fp8_row_k<<<n, 128, 0, s>>>(w, reinterpret_cast<uint8_t*>(wi8), sw, n, k);
                } else if (n_grp > 1) {
                    if (is_q8) rocm_dequant_q8_0_to_i8_g256_k<<<n, 128, 0, s>>>(w, wi8, sw, n, k);
                    else rocm_dequant_q4_soa_to_i8_g256_k<<<n, 128, 0, s>>>(w, wi8, sw, n, k);
                } else {
                    if (is_q8) rocm_dequant_q8_0_to_i8_k<<<n, 128, 0, s>>>(w, wi8, sw, n, k);
                    else rocm_dequant_q4_soa_to_i8_k<<<n, 128, 0, s>>>(w, wi8, sw, n, k);
                }
                out = RocmW8Entry{wi8, sw, n_grp, n, k, q8f, fp8f};
                g_rocm_q4_i8_cache[w] = out;
                g_rocm_q4_i8_bytes += w_bytes + s_bytes;
                return true;
            }
            (void)hipFree(wi8);
        }
    }
    if (w_bytes > g_rocm_tmp_wi8_cap) {
        if (g_rocm_tmp_wi8) { (void)hipDeviceSynchronize(); (void)hipFree(g_rocm_tmp_wi8); }
        if (hipMalloc(&g_rocm_tmp_wi8, w_bytes) != hipSuccess) { g_rocm_tmp_wi8 = nullptr; g_rocm_tmp_wi8_cap = 0; return false; }
        g_rocm_tmp_wi8_cap = w_bytes;
    }
    if (s_elems > g_rocm_tmp_sw_cap) {
        if (g_rocm_tmp_sw) { (void)hipDeviceSynchronize(); (void)hipFree(g_rocm_tmp_sw); }
        if (hipMalloc(&g_rocm_tmp_sw, s_bytes) != hipSuccess) { g_rocm_tmp_sw = nullptr; g_rocm_tmp_sw_cap = 0; return false; }
        g_rocm_tmp_sw_cap = s_elems;
    }
    if (fp8f) {
        if (is_q8) rocm_dequant_q8_0_to_fp8_row_k<<<n, 128, 0, s>>>(w, reinterpret_cast<uint8_t*>(g_rocm_tmp_wi8), g_rocm_tmp_sw, n, k);
        else rocm_dequant_q4_soa_to_fp8_row_k<<<n, 128, 0, s>>>(w, reinterpret_cast<uint8_t*>(g_rocm_tmp_wi8), g_rocm_tmp_sw, n, k);
    } else if (n_grp > 1) {
        if (is_q8) rocm_dequant_q8_0_to_i8_g256_k<<<n, 128, 0, s>>>(w, g_rocm_tmp_wi8, g_rocm_tmp_sw, n, k);
        else rocm_dequant_q4_soa_to_i8_g256_k<<<n, 128, 0, s>>>(w, g_rocm_tmp_wi8, g_rocm_tmp_sw, n, k);
    } else {
        if (is_q8) rocm_dequant_q8_0_to_i8_k<<<n, 128, 0, s>>>(w, g_rocm_tmp_wi8, g_rocm_tmp_sw, n, k);
        else rocm_dequant_q4_soa_to_i8_k<<<n, 128, 0, s>>>(w, g_rocm_tmp_wi8, g_rocm_tmp_sw, n, k);
    }
    out = RocmW8Entry{g_rocm_tmp_wi8, g_rocm_tmp_sw, n_grp, n, k, q8f, fp8f};
    return true;
}

#if !RAD_ROCM_IS_GFX11
static __device__ __forceinline__ int rocm_lds_swz4_b128_top(int r, int c) {
    return c ^ ((r >> 1) & 3);
}

static __device__ __forceinline__ int rocm_lds_swz2_b128(int r, int c) {
    return c ^ ((r >> 2) & 1);
}

__launch_bounds__(256, 2)
__global__ void rocm_gemm_fp8_wmma128_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n + 127) >> 7;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint4 sm_x[2][128][4];
    __shared__ uint4 sm_w[2][128][4];

    int lr = tid >> 1, wb = tid & 1, c2 = wb << 1;
    int bg = blk_b0 + lr, ng = blk_n0 + lr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + wb * 32) : X_fp8;
    const uint8_t* wp_base = ng_ok ? (W_fp8 + (size_t)ng * k + wb * 32) : W_fp8;
    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
            xv0 = xp[0];
            xv1 = xp[1];
        }
        if (ng_ok) {
            const uint4* wp = reinterpret_cast<const uint4*>(wp_base + k0);
            wv0 = wp[0];
            wv1 = wp[1];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][lr][rocm_lds_swz4_b128_top(lr, c2 + 0)] = make_uint4(xv0.x, xv0.y, xv1.x, xv1.y);
        sm_x[buf][lr][rocm_lds_swz4_b128_top(lr, c2 + 1)] = make_uint4(xv0.z, xv0.w, xv1.z, xv1.w);
        sm_w[buf][lr][rocm_lds_swz4_b128_top(lr, c2 + 0)] = make_uint4(wv0.x, wv0.y, wv1.x, wv1.y);
        sm_w[buf][lr][rocm_lds_swz4_b128_top(lr, c2 + 1)] = make_uint4(wv0.z, wv0.w, wv1.z, wv1.w);
    };

    wmma_f8_v acc0[4], acc1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc0[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc1[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    int xm0 = wm * 32 + col, xm1 = xm0 + 16, wn0 = wn * 64 + col;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int slot = kh * 2 + half;
            uint4 x0q = sm_x[cur][xm0][rocm_lds_swz4_b128_top(xm0, slot)];
            uint4 x1q = sm_x[cur][xm1][rocm_lds_swz4_b128_top(xm1, slot)];
            uint4 w0q = sm_w[cur][wn0 + 0][rocm_lds_swz4_b128_top(wn0 + 0, slot)];
            uint4 w1q = sm_w[cur][wn0 + 16][rocm_lds_swz4_b128_top(wn0 + 16, slot)];
            uint4 w2q = sm_w[cur][wn0 + 32][rocm_lds_swz4_b128_top(wn0 + 32, slot)];
            uint4 w3q = sm_w[cur][wn0 + 48][rocm_lds_swz4_b128_top(wn0 + 48, slot)];
            wmma_i2_v ax0 = {(int32_t)x0q.x, (int32_t)x0q.y}, ax1 = {(int32_t)x1q.x, (int32_t)x1q.y};
            wmma_i2_v bw0 = {(int32_t)w0q.x, (int32_t)w0q.y}, bw1 = {(int32_t)w1q.x, (int32_t)w1q.y};
            wmma_i2_v bw2 = {(int32_t)w2q.x, (int32_t)w2q.y}, bw3 = {(int32_t)w3q.x, (int32_t)w3q.y};
            acc0[0] = rad_wmma_f32_16x16x16_fp8(ax0, bw0, acc0[0]);
            acc1[0] = rad_wmma_f32_16x16x16_fp8(ax1, bw0, acc1[0]);
            acc0[1] = rad_wmma_f32_16x16x16_fp8(ax0, bw1, acc0[1]);
            acc1[1] = rad_wmma_f32_16x16x16_fp8(ax1, bw1, acc1[1]);
            acc0[2] = rad_wmma_f32_16x16x16_fp8(ax0, bw2, acc0[2]);
            acc1[2] = rad_wmma_f32_16x16x16_fp8(ax1, bw2, acc1[2]);
            acc0[3] = rad_wmma_f32_16x16x16_fp8(ax0, bw3, acc0[3]);
            acc1[3] = rad_wmma_f32_16x16x16_fp8(ax1, bw3, acc1[3]);
            ax0 = {(int32_t)x0q.z, (int32_t)x0q.w}; ax1 = {(int32_t)x1q.z, (int32_t)x1q.w};
            bw0 = {(int32_t)w0q.z, (int32_t)w0q.w}; bw1 = {(int32_t)w1q.z, (int32_t)w1q.w};
            bw2 = {(int32_t)w2q.z, (int32_t)w2q.w}; bw3 = {(int32_t)w3q.z, (int32_t)w3q.w};
            acc0[0] = rad_wmma_f32_16x16x16_fp8(ax0, bw0, acc0[0]);
            acc1[0] = rad_wmma_f32_16x16x16_fp8(ax1, bw0, acc1[0]);
            acc0[1] = rad_wmma_f32_16x16x16_fp8(ax0, bw1, acc0[1]);
            acc1[1] = rad_wmma_f32_16x16x16_fp8(ax1, bw1, acc1[1]);
            acc0[2] = rad_wmma_f32_16x16x16_fp8(ax0, bw2, acc0[2]);
            acc1[2] = rad_wmma_f32_16x16x16_fp8(ax1, bw2, acc1[2]);
            acc0[3] = rad_wmma_f32_16x16x16_fp8(ax0, bw3, acc0[3]);
            acc1[3] = rad_wmma_f32_16x16x16_fp8(ax1, bw3, acc1[3]);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }

    float swv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rn = blk_n0 + wn0 + j * 16;
        swv[j] = (rn < n) ? sw[rn] : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm0 + i;
        if (bt < B) {
            float sxv = sx[bt];
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc0[j][i] * (swv[j] * sxv);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm1 + i;
        if (bt < B) {
            float sxv = sx[bt];
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc1[j][i] * (swv[j] * sxv);
            }
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gemm_fp8_wmma64x128_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int tiles_n = (n + 127) >> 7;
    int tiles_b = (B + 63) >> 6;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 64;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][64][9];
    __shared__ uint2 sm_w[2][128][9];

    int xr = tid >> 2, xc = (tid & 3) << 1;
    int wr = tid >> 1, wc = (tid & 1) << 2;
    int bg = blk_b0 + xr, ng = blk_n0 + wr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + xc * 8) : X_fp8;
    const uint8_t* wp_base = ng_ok ? (W_fp8 + (size_t)ng * k + wc * 8) : W_fp8;
    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) xv = *reinterpret_cast<const uint4*>(xp_base + k0);
        if (ng_ok) {
            const uint4* wp = reinterpret_cast<const uint4*>(wp_base + k0);
            wv0 = wp[0];
            wv1 = wp[1];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][xr][xc + 0] = make_uint2(xv.x, xv.y);
        sm_x[buf][xr][xc + 1] = make_uint2(xv.z, xv.w);
        sm_w[buf][wr][wc + 0] = make_uint2(wv0.x, wv0.y);
        sm_w[buf][wr][wc + 1] = make_uint2(wv0.z, wv0.w);
        sm_w[buf][wr][wc + 2] = make_uint2(wv1.x, wv1.y);
        sm_w[buf][wr][wc + 3] = make_uint2(wv1.z, wv1.w);
    };

    wmma_f8_v acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int xm0 = wm * 32 + col, xm1 = xm0 + 16;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        uint2 x0u = sm_x[cur][xm0][half];
        uint2 x1u = sm_x[cur][xm1][half];
        uint2 w0u = sm_w[cur][wn0][half];
        uint2 w1u = sm_w[cur][wn1][half];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wmma_i2_v ax0 = {(int32_t)x0u.x, (int32_t)x0u.y};
            wmma_i2_v ax1 = {(int32_t)x1u.x, (int32_t)x1u.y};
            wmma_i2_v bw0 = {(int32_t)w0u.x, (int32_t)w0u.y};
            wmma_i2_v bw1 = {(int32_t)w1u.x, (int32_t)w1u.y};
            if (ks < 3) {
                int ko = (ks + 1) * 2 + half;
                x0u = sm_x[cur][xm0][ko];
                x1u = sm_x[cur][xm1][ko];
                w0u = sm_w[cur][wn0][ko];
                w1u = sm_w[cur][wn1][ko];
            }
            acc00 = rad_wmma_f32_16x16x16_fp8(ax0, bw0, acc00);
            acc01 = rad_wmma_f32_16x16x16_fp8(ax0, bw1, acc01);
            acc10 = rad_wmma_f32_16x16x16_fp8(ax1, bw0, acc10);
            acc11 = rad_wmma_f32_16x16x16_fp8(ax1, bw1, acc11);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    int rn0 = blk_n0 + wn0, rn1 = blk_n0 + wn1;
    float sw0 = (rn0 < n) ? sw[rn0] : 0.0f;
    float sw1 = (rn1 < n) ? sw[rn1] : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt0 = blk_b0 + lm0 + i;
        if (bt0 < B) {
            float sxv = sx[bt0];
            float* yr = Y + (size_t)bt0 * n;
            if (rn0 < n) yr[rn0] = acc00[i] * (sw0 * sxv);
            if (rn1 < n) yr[rn1] = acc01[i] * (sw1 * sxv);
        }
        int bt1 = blk_b0 + lm1 + i;
        if (bt1 < B) {
            float sxv = sx[bt1];
            float* yr = Y + (size_t)bt1 * n;
            if (rn0 < n) yr[rn0] = acc10[i] * (sw0 * sxv);
            if (rn1 < n) yr[rn1] = acc11[i] * (sw1 * sxv);
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gemm_fp8_wmma32x128_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int blk_n0 = blockIdx.x * 128;
    int blk_b0 = blockIdx.y * 32;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][32][9];
    __shared__ uint2 sm_w[2][128][9];

    int xr = tid >> 3, xc = tid & 7;
    int wr = tid >> 1, wc = (tid & 1) << 2;
    int bg = blk_b0 + xr, ng = blk_n0 + wr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + xc * 8) : X_fp8;
    const uint8_t* wp_base = ng_ok ? (W_fp8 + (size_t)ng * k + wc * 8) : W_fp8;
    uint2 xv = make_uint2(0u, 0u);
    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) xv = *reinterpret_cast<const uint2*>(xp_base + k0);
        if (ng_ok) {
            const uint4* wp = reinterpret_cast<const uint4*>(wp_base + k0);
            wv0 = wp[0];
            wv1 = wp[1];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][xr][xc] = xv;
        sm_w[buf][wr][wc + 0] = make_uint2(wv0.x, wv0.y);
        sm_w[buf][wr][wc + 1] = make_uint2(wv0.z, wv0.w);
        sm_w[buf][wr][wc + 2] = make_uint2(wv1.x, wv1.y);
        sm_w[buf][wr][wc + 3] = make_uint2(wv1.z, wv1.w);
    };

    wmma_f8_v acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int xm = wm * 16 + col;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        uint2 xu = sm_x[cur][xm][half];
        uint2 w0u = sm_w[cur][wn0][half];
        uint2 w1u = sm_w[cur][wn1][half];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wmma_i2_v ax = {(int32_t)xu.x, (int32_t)xu.y};
            wmma_i2_v bw0 = {(int32_t)w0u.x, (int32_t)w0u.y};
            wmma_i2_v bw1 = {(int32_t)w1u.x, (int32_t)w1u.y};
            if (ks < 3) {
                int ko = (ks + 1) * 2 + half;
                xu = sm_x[cur][xm][ko];
                w0u = sm_w[cur][wn0][ko];
                w1u = sm_w[cur][wn1][ko];
            }
            acc0 = rad_wmma_f32_16x16x16_fp8(ax, bw0, acc0);
            acc1 = rad_wmma_f32_16x16x16_fp8(ax, bw1, acc1);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    int rn0 = blk_n0 + wn0, rn1 = blk_n0 + wn1;
    float sw0 = (rn0 < n) ? sw[rn0] : 0.0f;
    float sw1 = (rn1 < n) ? sw[rn1] : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm + i;
        if (bt < B) {
            float sxv = sx[bt];
            float* yr = Y + (size_t)bt * n;
            if (rn0 < n) yr[rn0] = acc0[i] * (sw0 * sxv);
            if (rn1 < n) yr[rn1] = acc1[i] * (sw1 * sxv);
        }
    }
}

__launch_bounds__(256, 3)
__global__ void rocm_gemm_fp8_wmma64x64_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int blk_n0 = blockIdx.x * 64;
    int blk_b0 = blockIdx.y * 64;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][64][9];
    __shared__ uint2 sm_w[2][64][9];

    int r = tid >> 2, c2 = (tid & 3) << 1;
    int bg = blk_b0 + r, ng = blk_n0 + r;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + c2 * 8) : X_fp8;
    const uint8_t* wp_base = ng_ok ? (W_fp8 + (size_t)ng * k + c2 * 8) : W_fp8;
    uint4 xv = make_uint4(0u, 0u, 0u, 0u), wv = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) xv = *reinterpret_cast<const uint4*>(xp_base + k0);
        if (ng_ok) wv = *reinterpret_cast<const uint4*>(wp_base + k0);
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][r][c2 + 0] = make_uint2(xv.x, xv.y);
        sm_x[buf][r][c2 + 1] = make_uint2(xv.z, xv.w);
        sm_w[buf][r][c2 + 0] = make_uint2(wv.x, wv.y);
        sm_w[buf][r][c2 + 1] = make_uint2(wv.z, wv.w);
    };

    wmma_f8_v acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int xm = wm * 16 + col;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        uint2 xu = sm_x[cur][xm][half];
        uint2 w0u = sm_w[cur][wn0][half];
        uint2 w1u = sm_w[cur][wn1][half];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wmma_i2_v ax = {(int32_t)xu.x, (int32_t)xu.y};
            wmma_i2_v bw0 = {(int32_t)w0u.x, (int32_t)w0u.y};
            wmma_i2_v bw1 = {(int32_t)w1u.x, (int32_t)w1u.y};
            if (ks < 3) {
                int ko = (ks + 1) * 2 + half;
                xu = sm_x[cur][xm][ko];
                w0u = sm_w[cur][wn0][ko];
                w1u = sm_w[cur][wn1][ko];
            }
            acc0 = rad_wmma_f32_16x16x16_fp8(ax, bw0, acc0);
            acc1 = rad_wmma_f32_16x16x16_fp8(ax, bw1, acc1);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    int rn0 = blk_n0 + wn0, rn1 = blk_n0 + wn1;
    float sw0 = (rn0 < n) ? sw[rn0] : 0.0f;
    float sw1 = (rn1 < n) ? sw[rn1] : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm + i;
        if (bt < B) {
            float sxv = sx[bt];
            float* yr = Y + (size_t)bt * n;
            if (rn0 < n) yr[rn0] = acc0[i] * (sw0 * sxv);
            if (rn1 < n) yr[rn1] = acc1[i] * (sw1 * sxv);
        }
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_gemm_fp8_wmma32x64_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int blk_n0 = blockIdx.x * 64;
    int blk_b0 = blockIdx.y * 32;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][32][9];
    __shared__ uint2 sm_w[2][64][9];

    int xr = tid >> 3, xc = tid & 7;
    int wr = tid >> 2, wc = (tid & 3) << 1;
    int bg = blk_b0 + xr, ng = blk_n0 + wr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + xc * 8) : X_fp8;
    const uint8_t* wp_base = ng_ok ? (W_fp8 + (size_t)ng * k + wc * 8) : W_fp8;
    uint2 xv = make_uint2(0u, 0u);
    uint4 wv = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) xv = *reinterpret_cast<const uint2*>(xp_base + k0);
        if (ng_ok) wv = *reinterpret_cast<const uint4*>(wp_base + k0);
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][xr][xc] = xv;
        sm_w[buf][wr][wc + 0] = make_uint2(wv.x, wv.y);
        sm_w[buf][wr][wc + 1] = make_uint2(wv.z, wv.w);
    };

    wmma_f8_v acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int xm = wm * 16 + col, wn0 = wn * 16 + col, lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 2 + half;
            uint2 xu = sm_x[cur][xm][ko];
            uint2 wu = sm_w[cur][wn0][ko];
            acc = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)xu.x, (int32_t)xu.y}, wmma_i2_v{(int32_t)wu.x, (int32_t)wu.y}, acc);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    int rn = blk_n0 + wn0;
    if (rn < n) {
        float swv = sw[rn];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm + i;
            if (bt < B) Y[(size_t)bt * n + rn] = acc[i] * (swv * sx[bt]);
        }
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_gemm_fp8_wmma32x64_splitk_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    float* __restrict__ part,
    int n, int k, int B, int n_splits)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int blk_n0 = blockIdx.x * 64;
    int blk_b0 = blockIdx.y * 32;
    int sp = blockIdx.z;
    if (blk_n0 >= n || blk_b0 >= B || sp >= n_splits) return;

    int k_chunks = k >> 6;
    int chunk = (k_chunks + n_splits - 1) / n_splits;
    int c0 = sp * chunk;
    int c1 = min(k_chunks, c0 + chunk);
    if (c0 >= c1) return;

    __shared__ uint2 sm_x[2][32][9];
    __shared__ uint2 sm_w[2][64][9];

    int xr = tid >> 3, xc = tid & 7;
    int wr = tid >> 2, wc = (tid & 3) << 1;
    int bg = blk_b0 + xr, ng = blk_n0 + wr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + xc * 8) : X_fp8;
    const uint8_t* wp_base = ng_ok ? (W_fp8 + (size_t)ng * k + wc * 8) : W_fp8;
    uint2 xv = make_uint2(0u, 0u);
    uint4 wv = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) xv = *reinterpret_cast<const uint2*>(xp_base + k0);
        if (ng_ok) wv = *reinterpret_cast<const uint4*>(wp_base + k0);
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][xr][xc] = xv;
        sm_w[buf][wr][wc + 0] = make_uint2(wv.x, wv.y);
        sm_w[buf][wr][wc + 1] = make_uint2(wv.z, wv.w);
    };

    wmma_f8_v acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int xm = wm * 16 + col, wn0 = wn * 16 + col, lm = wm * 16 + half * 8;

    prefetch_g(c0 << 6);
    commit_lds(0);
    __syncthreads();
    for (int ci = c0, step = 0; ci < c1; ++ci, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (ci + 1 < c1) prefetch_g((ci + 1) << 6);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 2 + half;
            uint2 xu = sm_x[cur][xm][ko];
            uint2 wu = sm_w[cur][wn0][ko];
            acc = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)xu.x, (int32_t)xu.y}, wmma_i2_v{(int32_t)wu.x, (int32_t)wu.y}, acc);
        }
        if (ci + 1 < c1) { commit_lds(nxt); __syncthreads(); }
    }
    int rn = blk_n0 + wn0;
    if (rn < n) {
        size_t sp_base = (size_t)sp * (size_t)B * (size_t)n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm + i;
            if (bt < B) part[sp_base + (size_t)bt * n + rn] = acc[i];
        }
    }
}

__launch_bounds__(256)
__global__ void rocm_gemm_fp8_wmma128_g64_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sw,
    const float* __restrict__ sx_g64,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n + 127) >> 7;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][128][9];
    __shared__ uint2 sm_w[2][128][9];
    __shared__ float sm_sx[2][128];

    int lr = tid >> 1, wb = tid & 1, c4 = wb << 2;
    int bg = blk_b0 + lr, ng = blk_n0 + lr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    int n_grp = k >> 6;
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + c4 * 8) : X_fp8;
    const uint8_t* wp_base = ng_ok ? (W_fp8 + (size_t)ng * k + c4 * 8) : W_fp8;
    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);
    float sx_v = 0.0f;

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
            xv0 = xp[0]; xv1 = xp[1];
            if (wb == 0) sx_v = sx_g64[(size_t)bg * n_grp + (k0 >> 6)];
        }
        if (ng_ok) {
            const uint4* wp = reinterpret_cast<const uint4*>(wp_base + k0);
            wv0 = wp[0]; wv1 = wp[1];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][lr][c4 + 0] = make_uint2(xv0.x, xv0.y);
        sm_x[buf][lr][c4 + 1] = make_uint2(xv0.z, xv0.w);
        sm_x[buf][lr][c4 + 2] = make_uint2(xv1.x, xv1.y);
        sm_x[buf][lr][c4 + 3] = make_uint2(xv1.z, xv1.w);
        sm_w[buf][lr][c4 + 0] = make_uint2(wv0.x, wv0.y);
        sm_w[buf][lr][c4 + 1] = make_uint2(wv0.z, wv0.w);
        sm_w[buf][lr][c4 + 2] = make_uint2(wv1.x, wv1.y);
        sm_w[buf][lr][c4 + 3] = make_uint2(wv1.z, wv1.w);
        if (wb == 0) sm_sx[buf][lr] = bg_ok ? sx_v : 0.0f;
    };

    float acc0[4][8], acc1[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc0[j][i] = 0.f; acc1[j][i] = 0.f; }
    }
    int xm0 = wm * 32 + col, xm1 = xm0 + 16, wn0 = wn * 64 + col;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        float s0[8], s1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] = sm_sx[cur][lm0 + i]; s1[i] = sm_sx[cur][lm1 + i]; }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            wmma_f8_v c0a = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, c1a = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            wmma_f8_v c0b = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, c1b = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            int j0 = p * 2;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = ks * 2 + half;
                uint2 x0u = sm_x[cur][xm0][ko], x1u = sm_x[cur][xm1][ko];
                uint2 w0u = sm_w[cur][wn0 + j0 * 16][ko], w1u = sm_w[cur][wn0 + (j0 + 1) * 16][ko];
                wmma_i2_v ax0 = {(int32_t)x0u.x, (int32_t)x0u.y}, ax1 = {(int32_t)x1u.x, (int32_t)x1u.y};
                wmma_i2_v bw0 = {(int32_t)w0u.x, (int32_t)w0u.y}, bw1 = {(int32_t)w1u.x, (int32_t)w1u.y};
                c0a = rad_wmma_f32_16x16x16_fp8(ax0, bw0, c0a);
                c1a = rad_wmma_f32_16x16x16_fp8(ax1, bw0, c1a);
                c0b = rad_wmma_f32_16x16x16_fp8(ax0, bw1, c0b);
                c1b = rad_wmma_f32_16x16x16_fp8(ax1, bw1, c1b);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[j0 + 0][i] = fmaf(c0a[i], s0[i], acc0[j0 + 0][i]);
                acc1[j0 + 0][i] = fmaf(c1a[i], s1[i], acc1[j0 + 0][i]);
                acc0[j0 + 1][i] = fmaf(c0b[i], s0[i], acc0[j0 + 1][i]);
                acc1[j0 + 1][i] = fmaf(c1b[i], s1[i], acc1[j0 + 1][i]);
            }
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    float swv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rn = blk_n0 + wn0 + j * 16;
        swv[j] = (rn < n) ? sw[rn] : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm0 + i;
        if (bt < B) {
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc0[j][i] * swv[j];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm1 + i;
        if (bt < B) {
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc1[j][i] * swv[j];
            }
        }
    }
}

__launch_bounds__(256, 3)
__global__ void rocm_gemm_fp8_wmma64x64_g64_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sw,
    const float* __restrict__ sx_g64,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int blk_n0 = blockIdx.x * 64, blk_b0 = blockIdx.y * 64;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][64][9];
    __shared__ uint2 sm_w[2][64][9];
    __shared__ float sm_sx[2][64];

    int r = tid >> 2, c2 = (tid & 3) << 1;
    int bg = blk_b0 + r, ng = blk_n0 + r;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    int n_grp = k >> 6;
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + c2 * 8) : X_fp8;
    const uint8_t* wp_base = ng_ok ? (W_fp8 + (size_t)ng * k + c2 * 8) : W_fp8;
    uint4 xv = make_uint4(0u, 0u, 0u, 0u), wv = make_uint4(0u, 0u, 0u, 0u);
    float sx_v = 0.0f;

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            xv = *reinterpret_cast<const uint4*>(xp_base + k0);
            if (c2 == 0) sx_v = sx_g64[(size_t)bg * n_grp + (k0 >> 6)];
        }
        if (ng_ok) wv = *reinterpret_cast<const uint4*>(wp_base + k0);
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][r][c2 + 0] = make_uint2(xv.x, xv.y);
        sm_x[buf][r][c2 + 1] = make_uint2(xv.z, xv.w);
        sm_w[buf][r][c2 + 0] = make_uint2(wv.x, wv.y);
        sm_w[buf][r][c2 + 1] = make_uint2(wv.z, wv.w);
        if (c2 == 0) sm_sx[buf][r] = bg_ok ? sx_v : 0.0f;
    };

    float acc0[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float acc1[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    int xm = wm * 16 + col, wn0 = wn * 32 + col, wn1 = wn0 + 16, lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        wmma_f8_v c0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f8_v c1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 2 + half;
            uint2 xu = sm_x[cur][xm][ko], w0u = sm_w[cur][wn0][ko], w1u = sm_w[cur][wn1][ko];
            wmma_i2_v ax = {(int32_t)xu.x, (int32_t)xu.y};
            c0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w0u.x, (int32_t)w0u.y}, c0);
            c1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w1u.x, (int32_t)w1u.y}, c1);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sxv = sm_sx[cur][lm + i];
            acc0[i] = fmaf(c0[i], sxv, acc0[i]);
            acc1[i] = fmaf(c1[i], sxv, acc1[i]);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    int rn0 = blk_n0 + wn0, rn1 = blk_n0 + wn1;
    float sw0 = (rn0 < n) ? sw[rn0] : 0.0f;
    float sw1 = (rn1 < n) ? sw[rn1] : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm + i;
        if (bt < B) {
            float* yr = Y + (size_t)bt * n;
            if (rn0 < n) yr[rn0] = acc0[i] * sw0;
            if (rn1 < n) yr[rn1] = acc1[i] * sw1;
        }
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_gemm_fp8_wmma32x64_g64_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sw,
    const float* __restrict__ sx_g64,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int blk_n0 = blockIdx.x * 64, blk_b0 = blockIdx.y * 32;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][32][9];
    __shared__ uint2 sm_w[2][64][9];
    __shared__ float sm_sx[2][32];

    int xr = tid >> 3, xc = tid & 7;
    int wr = tid >> 2, wc = (tid & 3) << 1;
    int bg = blk_b0 + xr, ng = blk_n0 + wr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    int n_grp = k >> 6;
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + xc * 8) : X_fp8;
    const uint8_t* wp_base = ng_ok ? (W_fp8 + (size_t)ng * k + wc * 8) : W_fp8;
    uint2 xv = make_uint2(0u, 0u);
    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
    float sx_v = 0.0f;

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            xv = *reinterpret_cast<const uint2*>(xp_base + k0);
            if (xc == 0) sx_v = sx_g64[(size_t)bg * n_grp + (k0 >> 6)];
        }
        if (ng_ok) wv = *reinterpret_cast<const uint4*>(wp_base + k0);
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][xr][xc] = xv;
        sm_w[buf][wr][wc + 0] = make_uint2(wv.x, wv.y);
        sm_w[buf][wr][wc + 1] = make_uint2(wv.z, wv.w);
        if (xc == 0) sm_sx[buf][xr] = bg_ok ? sx_v : 0.0f;
    };

    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    int xm = wm * 16 + col, wn0 = wn * 16 + col, lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        wmma_f8_v c = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 2 + half;
            uint2 xu = sm_x[cur][xm][ko], wu = sm_w[cur][wn0][ko];
            c = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)xu.x, (int32_t)xu.y}, wmma_i2_v{(int32_t)wu.x, (int32_t)wu.y}, c);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(c[i], sm_sx[cur][lm + i], acc[i]);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    int rn = blk_n0 + wn0;
    if (rn < n) {
        float swv = sw[rn];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm + i;
            if (bt < B) Y[(size_t)bt * n + rn] = acc[i] * swv;
        }
    }
}

__global__ void rocm_fp8_splitk_reduce_k(
    const float* __restrict__ part,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int B, int n_splits)
{
    int rn = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y;
    if (rn >= n || bt >= B) return;
    float sum = 0.0f;
    size_t stride = (size_t)B * (size_t)n;
    size_t off = (size_t)bt * (size_t)n + (size_t)rn;
    for (int sp = 0; sp < n_splits; ++sp) sum += part[(size_t)sp * stride + off];
    Y[off] = sum * (sw[rn] * sx[bt]);
}

static float* g_rocm_fp8_sk_part = nullptr;
static size_t g_rocm_fp8_sk_cap = 0;

static __device__ __forceinline__ float rocm_q4_scale_fp8(__half d) {
    float ds = __half2float(d) * 256.0f;
    return fminf(fmaxf(ds, -56.0f), 56.0f);
}

static __device__ __forceinline__ int32_t rocm_q4_lo4_to_fp8(uint32_t u, float ds) {
    float n8 = -8.0f * ds;
    float v0 = fmaf((float)(u & 0xFu), ds, n8);
    float v1 = fmaf((float)((u >> 8) & 0xFu), ds, n8);
    float v2 = fmaf((float)((u >> 16) & 0xFu), ds, n8);
    float v3 = fmaf((float)((u >> 24) & 0xFu), ds, n8);
    return rad_pack4_fp8(v0, v1, v2, v3);
}

static __device__ __forceinline__ int32_t rocm_q4_hi4_to_fp8(uint32_t u, float ds) {
    float n8 = -8.0f * ds;
    float v0 = fmaf((float)((u >> 4) & 0xFu), ds, n8);
    float v1 = fmaf((float)((u >> 12) & 0xFu), ds, n8);
    float v2 = fmaf((float)((u >> 20) & 0xFu), ds, n8);
    float v3 = fmaf((float)((u >> 28) & 0xFu), ds, n8);
    return rad_pack4_fp8(v0, v1, v2, v3);
}

static __device__ __forceinline__ int rocm_lds_swz4(int r, int c) {
    return c ^ ((r >> 2) & 3);
}

static __device__ __forceinline__ int rocm_lds_swz8(int r, int c) {
    return c ^ ((r >> 1) & 7);
}

static __device__ __forceinline__ int rocm_lds_swz4_b128(int r, int c) {
    return c ^ ((r >> 1) & 3);
}

__launch_bounds__(256, 2)
__global__ void rocm_gemm_q4_soa_fp8_wmma128_k(
    const uint8_t* __restrict__ W_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n + 127) >> 7;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint4 sm_x[2][128][4];
    __shared__ uint4 sm_w[2][128][4];

    int lr = tid >> 1, wb = tid & 1, c2 = wb << 1;
    int bg = blk_b0 + lr, ng = blk_n0 + lr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + wb * 32) : X_fp8;
    const uint8_t* wr_base = ng_ok ? (W_q4 + (size_t)ng * rbytes) : W_q4;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
            xv0 = xp[0];
            xv1 = xp[1];
        }
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(xv0.x, xv0.y, xv1.x, xv1.y);
        sm_x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(xv0.z, xv0.w, xv1.z, xv1.w);
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            uint32_t l0 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds);
            uint32_t l1 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds);
            uint32_t l2 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds);
            uint32_t l3 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds);
            uint32_t h0 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds);
            uint32_t h1 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds);
            uint32_t h2 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds);
            uint32_t h3 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds);
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(l0, l1, h0, h1);
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(l2, l3, h2, h3);
        } else {
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(0u, 0u, 0u, 0u);
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    wmma_f8_v acc0[4], acc1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc0[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc1[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    int xm0 = wm * 32 + col, xm1 = xm0 + 16, wn0 = wn * 64 + col;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;
    bool w_act0 = (blk_b0 + wm * 32 < B);

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        if (w_act0) {
#pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                int c_s = (kp << 1) + half;
                uint4 x0q = sm_x[cur][xm0][rocm_lds_swz4_b128(xm0, c_s)];
                uint4 x1q = sm_x[cur][xm1][rocm_lds_swz4_b128(xm1, c_s)];
                uint4 w0q = sm_w[cur][wn0 + 0][rocm_lds_swz4_b128(wn0 + 0, c_s)];
                uint4 w1q = sm_w[cur][wn0 + 16][rocm_lds_swz4_b128(wn0 + 16, c_s)];
                uint4 w2q = sm_w[cur][wn0 + 32][rocm_lds_swz4_b128(wn0 + 32, c_s)];
                uint4 w3q = sm_w[cur][wn0 + 48][rocm_lds_swz4_b128(wn0 + 48, c_s)];
                wmma_i2_v ax0 = {(int32_t)x0q.x, (int32_t)x0q.y}, ax1 = {(int32_t)x1q.x, (int32_t)x1q.y};
                wmma_i2_v bw0 = {(int32_t)w0q.x, (int32_t)w0q.y}, bw1 = {(int32_t)w1q.x, (int32_t)w1q.y};
                wmma_i2_v bw2 = {(int32_t)w2q.x, (int32_t)w2q.y}, bw3 = {(int32_t)w3q.x, (int32_t)w3q.y};
                acc0[0] = rad_wmma_f32_16x16x16_fp8(ax0, bw0, acc0[0]);
                acc1[0] = rad_wmma_f32_16x16x16_fp8(ax1, bw0, acc1[0]);
                acc0[1] = rad_wmma_f32_16x16x16_fp8(ax0, bw1, acc0[1]);
                acc1[1] = rad_wmma_f32_16x16x16_fp8(ax1, bw1, acc1[1]);
                acc0[2] = rad_wmma_f32_16x16x16_fp8(ax0, bw2, acc0[2]);
                acc1[2] = rad_wmma_f32_16x16x16_fp8(ax1, bw2, acc1[2]);
                acc0[3] = rad_wmma_f32_16x16x16_fp8(ax0, bw3, acc0[3]);
                acc1[3] = rad_wmma_f32_16x16x16_fp8(ax1, bw3, acc1[3]);
                ax0 = {(int32_t)x0q.z, (int32_t)x0q.w}; ax1 = {(int32_t)x1q.z, (int32_t)x1q.w};
                bw0 = {(int32_t)w0q.z, (int32_t)w0q.w}; bw1 = {(int32_t)w1q.z, (int32_t)w1q.w};
                bw2 = {(int32_t)w2q.z, (int32_t)w2q.w}; bw3 = {(int32_t)w3q.z, (int32_t)w3q.w};
                acc0[0] = rad_wmma_f32_16x16x16_fp8(ax0, bw0, acc0[0]);
                acc1[0] = rad_wmma_f32_16x16x16_fp8(ax1, bw0, acc1[0]);
                acc0[1] = rad_wmma_f32_16x16x16_fp8(ax0, bw1, acc0[1]);
                acc1[1] = rad_wmma_f32_16x16x16_fp8(ax1, bw1, acc1[1]);
                acc0[2] = rad_wmma_f32_16x16x16_fp8(ax0, bw2, acc0[2]);
                acc1[2] = rad_wmma_f32_16x16x16_fp8(ax1, bw2, acc1[2]);
                acc0[3] = rad_wmma_f32_16x16x16_fp8(ax0, bw3, acc0[3]);
                acc1[3] = rad_wmma_f32_16x16x16_fp8(ax1, bw3, acc1[3]);
            }
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm0 + i;
        if (bt < B) {
            float sc = sx[bt] * (1.0f / 256.0f);
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc0[j][i] * sc;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm1 + i;
        if (bt < B) {
            float sc = sx[bt] * (1.0f / 256.0f);
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc1[j][i] * sc;
            }
        }
    }
}

__launch_bounds__(256, 3)
__global__ void rocm_gemm_q4_soa_fp8_wmma64x64_k(
    const uint8_t* __restrict__ W_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int blk_n0 = blockIdx.x * 64;
    int blk_b0 = blockIdx.y * 64;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][64][9];
    __shared__ uint2 sm_w[2][64][9];

    int r = tid >> 2, c2 = (tid & 3) << 1;
    int wb = (tid >> 1) & 1, wh = tid & 1;
    int bg = blk_b0 + r, ng = blk_n0 + r;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + c2 * 8) : X_fp8;
    const uint8_t* wr_base = ng_ok ? (W_q4 + (size_t)ng * rbytes) : W_q4;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) xv = *reinterpret_cast<const uint4*>(xp_base + k0);
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][r][c2 + 0] = make_uint2(xv.x, xv.y);
        sm_x[buf][r][c2 + 1] = make_uint2(xv.z, xv.w);
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            if (wh == 0) {
                sm_w[buf][r][c2 + 0] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds));
                sm_w[buf][r][c2 + 1] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds));
            } else {
                sm_w[buf][r][c2 + 0] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds));
                sm_w[buf][r][c2 + 1] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds));
            }
        } else {
            sm_w[buf][r][c2 + 0] = make_uint2(0u, 0u);
            sm_w[buf][r][c2 + 1] = make_uint2(0u, 0u);
        }
    };

    wmma_f8_v acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int xm = wm * 16 + col;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        uint2 xu = sm_x[cur][xm][half];
        uint2 w0u = sm_w[cur][wn0][half];
        uint2 w1u = sm_w[cur][wn1][half];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wmma_i2_v ax = {(int32_t)xu.x, (int32_t)xu.y};
            wmma_i2_v bw0 = {(int32_t)w0u.x, (int32_t)w0u.y};
            wmma_i2_v bw1 = {(int32_t)w1u.x, (int32_t)w1u.y};
            if (ks < 3) {
                int ko = (ks + 1) * 2 + half;
                xu = sm_x[cur][xm][ko];
                w0u = sm_w[cur][wn0][ko];
                w1u = sm_w[cur][wn1][ko];
            }
            acc0 = rad_wmma_f32_16x16x16_fp8(ax, bw0, acc0);
            acc1 = rad_wmma_f32_16x16x16_fp8(ax, bw1, acc1);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    int rn0 = blk_n0 + wn0, rn1 = blk_n0 + wn1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm + i;
        if (bt < B) {
            float sc = sx[bt] * (1.0f / 256.0f);
            float* yr = Y + (size_t)bt * n;
            if (rn0 < n) yr[rn0] = acc0[i] * sc;
            if (rn1 < n) yr[rn1] = acc1[i] * sc;
        }
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_gemm_q4_soa_fp8_wmma32x64_k(
    const uint8_t* __restrict__ W_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int blk_n0 = blockIdx.x * 64;
    int blk_b0 = blockIdx.y * 32;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][32][9];
    __shared__ uint2 sm_w[2][64][9];

    int xr = tid >> 3, xc = tid & 7;
    int wr = tid >> 2, wc = (tid & 3) << 1, wb = (tid >> 1) & 1, wh = tid & 1;
    int bg = min(blk_b0 + xr, B - 1), ng = min(blk_n0 + wr, n - 1);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = X_fp8 + (size_t)bg * k + xc * 8;
    const uint8_t* wr_base = W_q4 + (size_t)ng * rbytes;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint2 xv = make_uint2(0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);

    auto prefetch_g = [&](int k0) {
        xv = *reinterpret_cast<const uint2*>(xp_base + k0);
        int bi = (k0 >> 5) + wb;
        wq_v = wq_base[bi];
        wd_v = wd_base[bi];
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][xr][xc] = xv;
        float ds = rocm_q4_scale_fp8(wd_v);
        if (wh == 0) {
            sm_w[buf][wr][wc + 0] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds));
            sm_w[buf][wr][wc + 1] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds));
        } else {
            sm_w[buf][wr][wc + 0] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds));
            sm_w[buf][wr][wc + 1] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds));
        }
    };

    wmma_f8_v acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int xm = wm * 16 + col, wn0 = wn * 16 + col, lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 2 + half;
            uint2 xu = sm_x[cur][xm][ko];
            uint2 wu = sm_w[cur][wn0][ko];
            acc = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)xu.x, (int32_t)xu.y}, wmma_i2_v{(int32_t)wu.x, (int32_t)wu.y}, acc);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    int rn = blk_n0 + wn0;
    if (rn < n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm + i;
            if (bt < B) Y[(size_t)bt * n + rn] = acc[i] * (sx[bt] * (1.0f / 256.0f));
        }
    }
}

static __device__ __forceinline__ float rocm_ffn_act_mul(float g, float u, int act_kind) {
    if (act_kind == 3) {
        float gc = fminf(g, 10.0f);
        float uc = fminf(fmaxf(u, -10.0f), 10.0f);
        return (gc / (1.0f + __expf(-gc))) * uc;
    }
    if (act_kind == 1) {
        return 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
    }
    return (g / (1.0f + __expf(-g))) * u;
}

__launch_bounds__(256, 2)
__global__ void rocm_gu_act_q4_soa_fp8_wmma128_k(
    const uint8_t* __restrict__ Wg_q4,
    const uint8_t* __restrict__ Wu_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    float* __restrict__ act_out,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n_ff + 63) >> 6;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 64, blk_b0 = tb * 128;
    if (blk_n0 >= n_ff || blk_b0 >= B) return;

    __shared__ uint4 sm_x[2][128][4];
    __shared__ uint4 sm_w[2][128][4];

    int lr = tid >> 1, wb = tid & 1, c2 = wb << 1;
    int bg = blk_b0 + lr, ng = blk_n0 + (lr & 63);
    bool bg_ok = (bg < B), ng_ok = (ng < n_ff);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + wb * 32) : X_fp8;
    const uint8_t* w_src = (lr < 64) ? Wg_q4 : Wu_q4;
    const uint8_t* wr_base = ng_ok ? (w_src + (size_t)ng * rbytes) : w_src;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
            xv0 = xp[0];
            xv1 = xp[1];
        }
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(xv0.x, xv0.y, xv1.x, xv1.y);
        sm_x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(xv0.z, xv0.w, xv1.z, xv1.w);
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            uint32_t l0 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds);
            uint32_t l1 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds);
            uint32_t l2 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds);
            uint32_t l3 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds);
            uint32_t h0 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds);
            uint32_t h1 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds);
            uint32_t h2 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds);
            uint32_t h3 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds);
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(l0, l1, h0, h1);
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(l2, l3, h2, h3);
        } else {
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(0u, 0u, 0u, 0u);
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    wmma_f8_v ag00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v ag01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v ag10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v ag11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v au00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v au01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v au10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v au11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int xm0 = wm * 32 + col, xm1 = xm0 + 16;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int un0 = wn0 + 64, un1 = wn1 + 64;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
#pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            int c_s = (kp << 1) + half;
            uint4 x0q = sm_x[cur][xm0][rocm_lds_swz4_b128(xm0, c_s)];
            uint4 x1q = sm_x[cur][xm1][rocm_lds_swz4_b128(xm1, c_s)];
            uint4 g0q = sm_w[cur][wn0][rocm_lds_swz4_b128(wn0, c_s)];
            uint4 g1q = sm_w[cur][wn1][rocm_lds_swz4_b128(wn1, c_s)];
            uint4 u0q = sm_w[cur][un0][rocm_lds_swz4_b128(un0, c_s)];
            uint4 u1q = sm_w[cur][un1][rocm_lds_swz4_b128(un1, c_s)];
            wmma_i2_v ax0 = {(int32_t)x0q.x, (int32_t)x0q.y}, ax1 = {(int32_t)x1q.x, (int32_t)x1q.y};
            wmma_i2_v bg0 = {(int32_t)g0q.x, (int32_t)g0q.y}, bg1 = {(int32_t)g1q.x, (int32_t)g1q.y};
            wmma_i2_v bu0 = {(int32_t)u0q.x, (int32_t)u0q.y}, bu1 = {(int32_t)u1q.x, (int32_t)u1q.y};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
            ax0 = {(int32_t)x0q.z, (int32_t)x0q.w}; ax1 = {(int32_t)x1q.z, (int32_t)x1q.w};
            bg0 = {(int32_t)g0q.z, (int32_t)g0q.w}; bg1 = {(int32_t)g1q.z, (int32_t)g1q.w};
            bu0 = {(int32_t)u0q.z, (int32_t)u0q.w}; bu1 = {(int32_t)u1q.z, (int32_t)u1q.w};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }

    int rn0 = blk_n0 + wn0, rn1 = blk_n0 + wn1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt0 = blk_b0 + lm0 + i;
        if (bt0 < B) {
            float sc = sx[bt0] * (1.0f / 256.0f);
            float* yr = act_out + (size_t)bt0 * n_ff;
            if (rn0 < n_ff) yr[rn0] = rocm_ffn_act_mul(ag00[i] * sc, au00[i] * sc, act_kind);
            if (rn1 < n_ff) yr[rn1] = rocm_ffn_act_mul(ag01[i] * sc, au01[i] * sc, act_kind);
        }
        int bt1 = blk_b0 + lm1 + i;
        if (bt1 < B) {
            float sc = sx[bt1] * (1.0f / 256.0f);
            float* yr = act_out + (size_t)bt1 * n_ff;
            if (rn0 < n_ff) yr[rn0] = rocm_ffn_act_mul(ag10[i] * sc, au10[i] * sc, act_kind);
            if (rn1 < n_ff) yr[rn1] = rocm_ffn_act_mul(ag11[i] * sc, au11[i] * sc, act_kind);
        }
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_dequant_q4_soa_to_fp8_const_k(
    const uint8_t* __restrict__ W_q4,
    uint8_t* __restrict__ W_fp8,
    int n, int k)
{
    int tid = threadIdx.x;
    int r_sub = tid >> 6;
    int lane64 = tid & 63;
    int row = blockIdx.x * 4 + r_sub;
    if (row >= n) return;
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* wr = W_q4 + (size_t)row * rbytes;
    const uint4* wq = reinterpret_cast<const uint4*>(wr);
    const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    uint4* dst = reinterpret_cast<uint4*>(W_fp8 + (size_t)row * (size_t)k);
    if (lane64 < nblk) {
        uint4 q = wq[lane64];
        __half dh = wd[lane64];
        for (int bi = lane64; bi < nblk; bi += 64) {
            uint4 qn = q;
            __half dhn = dh;
            if (bi + 64 < nblk) {
                qn = wq[bi + 64];
                dhn = wd[bi + 64];
            }
            float ds = rocm_q4_scale_fp8(dh);
            dst[bi * 2 + 0] = make_uint4(
                (uint32_t)rocm_q4_lo4_to_fp8(q.x, ds),
                (uint32_t)rocm_q4_lo4_to_fp8(q.y, ds),
                (uint32_t)rocm_q4_lo4_to_fp8(q.z, ds),
                (uint32_t)rocm_q4_lo4_to_fp8(q.w, ds));
            dst[bi * 2 + 1] = make_uint4(
                (uint32_t)rocm_q4_hi4_to_fp8(q.x, ds),
                (uint32_t)rocm_q4_hi4_to_fp8(q.y, ds),
                (uint32_t)rocm_q4_hi4_to_fp8(q.z, ds),
                (uint32_t)rocm_q4_hi4_to_fp8(q.w, ds));
            q = qn;
            dh = dhn;
        }
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_dequant_q4_soa_pair_to_fp8_const_k(
    const uint8_t* __restrict__ Wg_q4,
    const uint8_t* __restrict__ Wu_q4,
    uint8_t* __restrict__ Wg_fp8,
    uint8_t* __restrict__ Wu_fp8,
    int n_ff, int k)
{
    int tid = threadIdx.x;
    int r_sub = tid >> 6;
    int lane64 = tid & 63;
    int row = blockIdx.x * 4 + r_sub;
    if (row >= n_ff) return;
    const uint8_t* W_q4 = (blockIdx.y == 0) ? Wg_q4 : Wu_q4;
    uint8_t* W_fp8 = (blockIdx.y == 0) ? Wg_fp8 : Wu_fp8;
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* wr = W_q4 + (size_t)row * rbytes;
    const uint4* wq = reinterpret_cast<const uint4*>(wr);
    const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    uint4* dst = reinterpret_cast<uint4*>(W_fp8 + (size_t)row * (size_t)k);
    if (lane64 < nblk) {
        uint4 q = wq[lane64];
        __half dh = wd[lane64];
        for (int bi = lane64; bi < nblk; bi += 64) {
            uint4 qn = q;
            __half dhn = dh;
            if (bi + 64 < nblk) {
                qn = wq[bi + 64];
                dhn = wd[bi + 64];
            }
            float ds = rocm_q4_scale_fp8(dh);
            dst[bi * 2 + 0] = make_uint4(
                (uint32_t)rocm_q4_lo4_to_fp8(q.x, ds),
                (uint32_t)rocm_q4_lo4_to_fp8(q.y, ds),
                (uint32_t)rocm_q4_lo4_to_fp8(q.z, ds),
                (uint32_t)rocm_q4_lo4_to_fp8(q.w, ds));
            dst[bi * 2 + 1] = make_uint4(
                (uint32_t)rocm_q4_hi4_to_fp8(q.x, ds),
                (uint32_t)rocm_q4_hi4_to_fp8(q.y, ds),
                (uint32_t)rocm_q4_hi4_to_fp8(q.z, ds),
                (uint32_t)rocm_q4_hi4_to_fp8(q.w, ds));
            q = qn;
            dh = dhn;
        }
    }
}

static __device__ __forceinline__ uint16_t rocm_f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__launch_bounds__(128, 2)
__global__ void rocm_gemm_fp8_wmma128_4w_const_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n + 127) >> 7;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][128][8];
    __shared__ uint2 sm_w[2][128][8];

    int lr0 = tid >> 2, c2 = (tid & 3) << 1;
    const uint8_t* xp_b[4];
    const uint8_t* wp_b[4];
    bool bx_ok[4], wn_ok[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int bg = blk_b0 + lr0 + r * 32;
        int ng = blk_n0 + lr0 + r * 32;
        bx_ok[r] = (bg < B);
        wn_ok[r] = (ng < n);
        xp_b[r] = bx_ok[r] ? (X_fp8 + (size_t)bg * k + c2 * 8) : X_fp8;
        wp_b[r] = wn_ok[r] ? (W_fp8 + (size_t)ng * k + c2 * 8) : W_fp8;
    }
    uint4 xv[4], wv[4];
    auto prefetch_g = [&](int k0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            xv[r] = bx_ok[r] ? *reinterpret_cast<const uint4*>(xp_b[r] + k0) : make_uint4(0u, 0u, 0u, 0u);
            wv[r] = wn_ok[r] ? *reinterpret_cast<const uint4*>(wp_b[r] + k0) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto commit_lds = [&](int buf) {
        int s0 = rocm_lds_swz8(lr0, c2 + 0);
        int s1 = rocm_lds_swz8(lr0, c2 + 1);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = lr0 + r * 32;
            sm_x[buf][row][s0] = make_uint2(xv[r].x, xv[r].y);
            sm_x[buf][row][s1] = make_uint2(xv[r].z, xv[r].w);
            sm_w[buf][row][s0] = make_uint2(wv[r].x, wv[r].y);
            sm_w[buf][row][s1] = make_uint2(wv[r].z, wv[r].w);
        }
    };

    wmma_f8_v acc[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[m][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    int xm_b = wm * 64 + col;
    int wn_b = wn * 64 + col;
    int lm_b = wm * 64 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 2 + half;
            int xsw = rocm_lds_swz8(xm_b, ko);
            int wsw = rocm_lds_swz8(wn_b, ko);
            wmma_i2_v ax[4], bw[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                uint2 u = sm_x[cur][xm_b + m * 16][xsw];
                ax[m] = {(int32_t)u.x, (int32_t)u.y};
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint2 u = sm_w[cur][wn_b + j * 16][wsw];
                bw[j] = {(int32_t)u.x, (int32_t)u.y};
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    acc[m][j] = rad_wmma_f32_16x16x16_fp8(ax[m], bw[j], acc[m][j]);
                }
            }
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }

#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm_b + m * 16 + i;
            if (bt < B) {
                float sc = sx[bt] * (1.0f / 256.0f);
                float* yr = Y + (size_t)bt * n;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int rn = blk_n0 + wn_b + j * 16;
                    if (rn < n) yr[rn] = acc[m][j][i] * sc;
                }
            }
        }
    }
}

__launch_bounds__(128, 2)
__global__ void rocm_gu_act_fp8_wmma128_4w_bf16_k(
    const uint8_t* __restrict__ Wg_fp8,
    const uint8_t* __restrict__ Wu_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    uint16_t* __restrict__ act_bf16,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n_ff + 63) >> 6;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 64, blk_b0 = tb * 128;
    if (blk_n0 >= n_ff || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][128][8];
    __shared__ uint2 sm_w[2][128][8];

    int lr0 = tid >> 2, c2 = (tid & 3) << 1;
    const uint8_t* xp_b[4];
    const uint8_t* wp_b[4];
    bool bx_ok[4], wn_ok[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int bg = blk_b0 + lr0 + r * 32;
        int ng = blk_n0 + ((lr0 + r * 32) & 63);
        bx_ok[r] = (bg < B);
        wn_ok[r] = (ng < n_ff);
        xp_b[r] = bx_ok[r] ? (X_fp8 + (size_t)bg * k + c2 * 8) : X_fp8;
        const uint8_t* w_src = (r < 2) ? Wg_fp8 : Wu_fp8;
        wp_b[r] = wn_ok[r] ? (w_src + (size_t)ng * k + c2 * 8) : w_src;
    }
    uint4 xv[4], wv[4];
    auto prefetch_g = [&](int k0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            xv[r] = bx_ok[r] ? *reinterpret_cast<const uint4*>(xp_b[r] + k0) : make_uint4(0u, 0u, 0u, 0u);
            wv[r] = wn_ok[r] ? *reinterpret_cast<const uint4*>(wp_b[r] + k0) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto commit_lds = [&](int buf) {
        int s0 = rocm_lds_swz8(lr0, c2 + 0);
        int s1 = rocm_lds_swz8(lr0, c2 + 1);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = lr0 + r * 32;
            sm_x[buf][row][s0] = make_uint2(xv[r].x, xv[r].y);
            sm_x[buf][row][s1] = make_uint2(xv[r].z, xv[r].w);
            sm_w[buf][row][s0] = make_uint2(wv[r].x, wv[r].y);
            sm_w[buf][row][s1] = make_uint2(wv[r].z, wv[r].w);
        }
    };

    wmma_f8_v ag[4][2], au[4][2];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            ag[m][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            au[m][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    int xm_b = wm * 64 + col;
    int wn_b = wn * 32 + col;
    int lm_b = wm * 64 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 2 + half;
            int xsw = rocm_lds_swz8(xm_b, ko);
            int wsw = rocm_lds_swz8(wn_b, ko);
            wmma_i2_v ax[4], bgv[2], buv[2];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                uint2 u = sm_x[cur][xm_b + m * 16][xsw];
                ax[m] = {(int32_t)u.x, (int32_t)u.y};
            }
            { uint2 u = sm_w[cur][wn_b + 0][wsw]; bgv[0] = {(int32_t)u.x, (int32_t)u.y}; }
            { uint2 u = sm_w[cur][wn_b + 16][wsw]; bgv[1] = {(int32_t)u.x, (int32_t)u.y}; }
            { uint2 u = sm_w[cur][wn_b + 64][wsw]; buv[0] = {(int32_t)u.x, (int32_t)u.y}; }
            { uint2 u = sm_w[cur][wn_b + 80][wsw]; buv[1] = {(int32_t)u.x, (int32_t)u.y}; }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    ag[m][j] = rad_wmma_f32_16x16x16_fp8(ax[m], bgv[j], ag[m][j]);
                    au[m][j] = rad_wmma_f32_16x16x16_fp8(ax[m], buv[j], au[m][j]);
                }
            }
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }

    int rn0 = blk_n0 + wn_b, rn1 = rn0 + 16;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm_b + m * 16 + i;
            if (bt < B) {
                float sc = sx[bt] * (1.0f / 256.0f);
                uint16_t* yr = act_bf16 + (size_t)bt * n_ff;
                if (rn0 < n_ff) yr[rn0] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag[m][0][i] * sc, au[m][0][i] * sc, act_kind));
                if (rn1 < n_ff) yr[rn1] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag[m][1][i] * sc, au[m][1][i] * sc, act_kind));
            }
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gemm_fp8_wmma128x256_const_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int tiles_n = (n + 255) >> 8;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 256, blk_b0 = tb * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ __align__(16) union {
        struct {
            uint2 x[2][128][4];
            uint2 w[2][256][4];
        } k;
        float ep[32][256];
    } sm;

    int lr = tid >> 1, sub = tid & 1, c2 = sub << 1;
    int bg = min(blk_b0 + lr, B - 1);
    int ng0 = min(blk_n0 + lr, n - 1), ng1 = min(blk_n0 + lr + 128, n - 1);
    const uint8_t* xp_base = X_fp8 + (size_t)bg * k + sub * 16;
    const uint8_t* wp0_base = W_fp8 + (size_t)ng0 * k + sub * 16;
    const uint8_t* wp1_base = W_fp8 + (size_t)ng1 * k + sub * 16;
    uint4 xv, wv0, wv1;
    int s0 = rocm_lds_swz4(lr, c2), s1 = rocm_lds_swz4(lr, c2 + 1);

    auto prefetch_g = [&](int k0) {
        xv = *reinterpret_cast<const uint4*>(xp_base + k0);
        wv0 = *reinterpret_cast<const uint4*>(wp0_base + k0);
        wv1 = *reinterpret_cast<const uint4*>(wp1_base + k0);
    };
    auto commit_lds = [&](int buf) {
        sm.k.x[buf][lr][s0] = make_uint2(xv.x, xv.y);
        sm.k.x[buf][lr][s1] = make_uint2(xv.z, xv.w);
        sm.k.w[buf][lr][s0] = make_uint2(wv0.x, wv0.y);
        sm.k.w[buf][lr][s1] = make_uint2(wv0.z, wv0.w);
        sm.k.w[buf][lr + 128][s0] = make_uint2(wv1.x, wv1.y);
        sm.k.w[buf][lr + 128][s1] = make_uint2(wv1.z, wv1.w);
    };

    wmma_f8_v acc[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[m][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    int xm_b = wm * 64 + col;
    int wn_b = wn * 64 + col;
    int lm_b = wm * 64 + half * 8;
    int xs0 = rocm_lds_swz4(xm_b, half), xs1 = rocm_lds_swz4(xm_b, 2 + half);
    int ws0 = rocm_lds_swz4(wn_b, half), ws1 = rocm_lds_swz4(wn_b, 2 + half);

    auto do_compute = [&](int cur) {
        uint2 x0[4], x1[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) x0[m] = sm.k.x[cur][xm_b + m * 16][xs0];
        rad_s_setprio(1);
        rad_sched_barrier();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 w0 = sm.k.w[cur][wn_b + j * 16][ws0];
            wmma_i2_v bw = {(int32_t)w0.x, (int32_t)w0.y};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                acc[m][j] = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x0[m].x, (int32_t)x0[m].y}, bw, acc[m][j]);
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) x1[m] = sm.k.x[cur][xm_b + m * 16][xs1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 w1 = sm.k.w[cur][wn_b + j * 16][ws1];
            wmma_i2_v bw = {(int32_t)w1.x, (int32_t)w1.y};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                acc[m][j] = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x1[m].x, (int32_t)x1[m].y}, bw, acc[m][j]);
            }
        }
        rad_sched_barrier();
        rad_s_setprio(0);
    };

    int n_k64 = k >> 6;
    int k64 = n_k64 << 6;
    int stg = (n_k64 >= 4) ? ((tn + tb) & (n_k64 - 1)) : 0;
    if (n_k64 >= 4 && (n_k64 & (n_k64 - 1)) != 0) stg = (tn + tb) % n_k64;
    int k_init = stg << 6;
    prefetch_g(k_init);
    commit_lds(0);
    __syncthreads();
    for (int it = 0; it < n_k64; ++it) {
        int cur_idx = stg + it;
        if (cur_idx >= n_k64) cur_idx -= n_k64;
        int k0 = cur_idx << 6;
        prefetch_g(k0 + 32);
        do_compute(0);
        commit_lds(1);
        __syncthreads();
        if (it + 1 < n_k64) {
            int nxt_idx = cur_idx + 1;
            if (nxt_idx >= n_k64) nxt_idx -= n_k64;
            prefetch_g(nxt_idx << 6);
        } else if (k64 < k) {
            prefetch_g(k64);
        }
        do_compute(1);
        if (it + 1 < n_k64 || k64 < k) { commit_lds(0); __syncthreads(); }
    }
    if (k64 < k) {
        do_compute(0);
    }
    __syncthreads();

    int r_sub = tid >> 6;
    int c4 = (tid & 63) << 2;
    bool col_ok = (blk_n0 + c4 + 3 < n) && ((n & 3) == 0);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm_b + m * 16 + i;
            float sc = (bt < B) ? (sx[bt] * (1.0f / 256.0f)) : 0.0f;
            int sm_r = wm * 16 + half * 8 + i;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sm.ep[sm_r][wn_b + j * 16] = acc[m][j][i] * sc;
            }
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int sm_r = r_sub + q * 4;
            int bt = blk_b0 + ((sm_r >= 16) ? 64 : 0) + m * 16 + (sm_r & 15);
            if (bt < B) {
                if (col_ok) {
                    *reinterpret_cast<float4*>(Y + (size_t)bt * n + blk_n0 + c4) =
                        *reinterpret_cast<const float4*>(&sm.ep[sm_r][c4]);
                } else {
                    for (int j = 0; j < 4; ++j) {
                        int rn = blk_n0 + c4 + j;
                        if (rn < n) Y[(size_t)bt * n + rn] = sm.ep[sm_r][c4 + j];
                    }
                }
            }
        }
        if (m < 3) __syncthreads();
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gu_act_fp8_wmma128x256_bf16_k(
    const uint8_t* __restrict__ Wg_fp8,
    const uint8_t* __restrict__ Wu_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    uint16_t* __restrict__ act_bf16,
    float* __restrict__ amax_row,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int tiles_n = (n_ff + 127) >> 7;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 128;
    if (blk_n0 >= n_ff || blk_b0 >= B) return;

    __shared__ __align__(16) union {
        struct {
            uint2 x[2][128][4];
            uint2 w[2][256][4];
        } k;
        uint16_t ep[64][128];
    } sm;

    int lr = tid >> 1, sub = tid & 1, c2 = sub << 1;
    int bg = min(blk_b0 + lr, B - 1), ng = min(blk_n0 + lr, n_ff - 1);
    const uint8_t* xp_base = X_fp8 + (size_t)bg * k + sub * 16;
    const uint8_t* wgp_base = Wg_fp8 + (size_t)ng * k + sub * 16;
    const uint8_t* wup_base = Wu_fp8 + (size_t)ng * k + sub * 16;
    uint4 xv, wvg, wvu;
    int s0 = rocm_lds_swz4(lr, c2), s1 = rocm_lds_swz4(lr, c2 + 1);

    auto prefetch_g = [&](int k0) {
        xv = *reinterpret_cast<const uint4*>(xp_base + k0);
        wvg = *reinterpret_cast<const uint4*>(wgp_base + k0);
        wvu = *reinterpret_cast<const uint4*>(wup_base + k0);
    };
    auto commit_lds = [&](int buf) {
        sm.k.x[buf][lr][s0] = make_uint2(xv.x, xv.y);
        sm.k.x[buf][lr][s1] = make_uint2(xv.z, xv.w);
        sm.k.w[buf][lr][s0] = make_uint2(wvg.x, wvg.y);
        sm.k.w[buf][lr][s1] = make_uint2(wvg.z, wvg.w);
        sm.k.w[buf][lr + 128][s0] = make_uint2(wvu.x, wvu.y);
        sm.k.w[buf][lr + 128][s1] = make_uint2(wvu.z, wvu.w);
    };

    wmma_f8_v ag[4][2], au[4][2];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            ag[m][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            au[m][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    int xm_b = wm * 64 + col;
    int wn_b = wn * 32 + col;
    int lm_b = wm * 64 + half * 8;
    int xs0 = rocm_lds_swz4(xm_b, half), xs1 = rocm_lds_swz4(xm_b, 2 + half);
    int ws0 = rocm_lds_swz4(wn_b, half), ws1 = rocm_lds_swz4(wn_b, 2 + half);

    auto do_compute = [&](int cur) {
        uint2 x0[4], x1[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) x0[m] = sm.k.x[cur][xm_b + m * 16][xs0];
        uint2 g0a = sm.k.w[cur][wn_b][ws0], u0a = sm.k.w[cur][wn_b + 128][ws0];
        uint2 g0b = sm.k.w[cur][wn_b + 16][ws0], u0b = sm.k.w[cur][wn_b + 144][ws0];
#pragma unroll
        for (int m = 0; m < 4; ++m) x1[m] = sm.k.x[cur][xm_b + m * 16][xs1];
        wmma_i2_v bg0a = {(int32_t)g0a.x, (int32_t)g0a.y}, bu0a = {(int32_t)u0a.x, (int32_t)u0a.y};
        wmma_i2_v bg0b = {(int32_t)g0b.x, (int32_t)g0b.y}, bu0b = {(int32_t)u0b.x, (int32_t)u0b.y};
        rad_s_setprio(1);
        rad_sched_barrier();
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            wmma_i2_v ax0 = {(int32_t)x0[m].x, (int32_t)x0[m].y};
            ag[m][0] = rad_wmma_f32_16x16x16_fp8(ax0, bg0a, ag[m][0]);
            au[m][0] = rad_wmma_f32_16x16x16_fp8(ax0, bu0a, au[m][0]);
            ag[m][1] = rad_wmma_f32_16x16x16_fp8(ax0, bg0b, ag[m][1]);
            au[m][1] = rad_wmma_f32_16x16x16_fp8(ax0, bu0b, au[m][1]);
        }
        uint2 g1a = sm.k.w[cur][wn_b][ws1], u1a = sm.k.w[cur][wn_b + 128][ws1];
        uint2 g1b = sm.k.w[cur][wn_b + 16][ws1], u1b = sm.k.w[cur][wn_b + 144][ws1];
        wmma_i2_v bg1a = {(int32_t)g1a.x, (int32_t)g1a.y}, bu1a = {(int32_t)u1a.x, (int32_t)u1a.y};
        wmma_i2_v bg1b = {(int32_t)g1b.x, (int32_t)g1b.y}, bu1b = {(int32_t)u1b.x, (int32_t)u1b.y};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            wmma_i2_v ax1 = {(int32_t)x1[m].x, (int32_t)x1[m].y};
            ag[m][0] = rad_wmma_f32_16x16x16_fp8(ax1, bg1a, ag[m][0]);
            au[m][0] = rad_wmma_f32_16x16x16_fp8(ax1, bu1a, au[m][0]);
            ag[m][1] = rad_wmma_f32_16x16x16_fp8(ax1, bg1b, ag[m][1]);
            au[m][1] = rad_wmma_f32_16x16x16_fp8(ax1, bu1b, au[m][1]);
        }
        rad_sched_barrier();
        rad_s_setprio(0);
    };

    int n_k64 = k >> 6;
    int k64 = n_k64 << 6;
    int stg = (n_k64 >= 4) ? ((tn + tb) & (n_k64 - 1)) : 0;
    if (n_k64 >= 4 && (n_k64 & (n_k64 - 1)) != 0) stg = (tn + tb) % n_k64;
    prefetch_g(stg << 6);
    commit_lds(0);
    __syncthreads();
    for (int it = 0; it < n_k64; ++it) {
        int cur_idx = stg + it;
        if (cur_idx >= n_k64) cur_idx -= n_k64;
        int k0 = cur_idx << 6;
        prefetch_g(k0 + 32);
        do_compute(0);
        commit_lds(1);
        __syncthreads();
        if (it + 1 < n_k64) {
            int nxt_idx = cur_idx + 1;
            if (nxt_idx >= n_k64) nxt_idx -= n_k64;
            prefetch_g(nxt_idx << 6);
        } else if (k64 < k) {
            prefetch_g(k64);
        }
        do_compute(1);
        if (it + 1 < n_k64 || k64 < k) { commit_lds(0); __syncthreads(); }
    }
    if (k64 < k) {
        do_compute(0);
    }
    __syncthreads();

    int r_sub = tid >> 4;
    int c8 = (tid & 15) << 3;
    bool col_ok = (blk_n0 + c8 + 7 < n_ff);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
        for (int ml = 0; ml < 2; ++ml) {
            int m = pass * 2 + ml;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int bt = blk_b0 + lm_b + m * 16 + i;
                float sc = (bt < B) ? (sx[bt] * (1.0f / 256.0f)) : 0.0f;
                int sm_r = wm * 32 + ml * 16 + half * 8 + i;
                sm.ep[sm_r][wn_b] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag[m][0][i] * sc, au[m][0][i] * sc, act_kind));
                sm.ep[sm_r][wn_b + 16] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag[m][1][i] * sc, au[m][1][i] * sc, act_kind));
            }
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int sm_r = r_sub + q * 16;
            int bt = blk_b0 + ((sm_r >= 32) ? 64 : 0) + pass * 32 + (sm_r & 31);
            if (bt < B) {
                uint32_t rm = 0u;
                if (col_ok) {
                    uint4 v = *reinterpret_cast<const uint4*>(&sm.ep[sm_r][c8]);
                    *reinterpret_cast<uint4*>(act_bf16 + (size_t)bt * n_ff + blk_n0 + c8) = v;
                    if (amax_row) {
                        uint32_t u0 = v.x & 0x7FFF7FFFu, u1 = v.y & 0x7FFF7FFFu;
                        uint32_t u2 = v.z & 0x7FFF7FFFu, u3 = v.w & 0x7FFF7FFFu;
                        uint32_t m0 = max(max(u0 & 0xFFFFu, u0 >> 16), max(u1 & 0xFFFFu, u1 >> 16));
                        uint32_t m1 = max(max(u2 & 0xFFFFu, u2 >> 16), max(u3 & 0xFFFFu, u3 >> 16));
                        rm = max(m0, m1);
                    }
                } else {
                    for (int j = 0; j < 8; ++j) {
                        int cn = blk_n0 + c8 + j;
                        if (cn < n_ff) {
                            uint16_t bv = sm.ep[sm_r][c8 + j];
                            act_bf16[(size_t)bt * n_ff + cn] = bv;
                            if (amax_row) rm = max(rm, (uint32_t)(bv & 0x7FFFu));
                        }
                    }
                }
                if (amax_row) {
                    rm = max(rm, __shfl_xor(rm, 1, 32));
                    rm = max(rm, __shfl_xor(rm, 2, 32));
                    rm = max(rm, __shfl_xor(rm, 4, 32));
                    rm = max(rm, __shfl_xor(rm, 8, 32));
                    if ((tid & 15) == 0 && rm > 0u) atomicMax(reinterpret_cast<uint32_t*>(amax_row + bt), rm << 16);
                }
            }
        }
        if (pass == 0) __syncthreads();
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gemm_q4_soa_fp8_wmma128x256_k(
    const uint8_t* __restrict__ W_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int tiles_n = (n + 255) >> 8;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 256, blk_b0 = tb * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ __align__(16) union {
        struct {
            uint2 x[2][128][4];
            uint2 w[2][256][4];
        } k;
        float ep[32][256];
    } sm;

    int lr = tid >> 1, sub = tid & 1, c2 = sub << 1;
    int bg = min(blk_b0 + lr, B - 1);
    int ng = min(blk_n0 + tid, n - 1);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = X_fp8 + (size_t)bg * k + sub * 16;
    const uint8_t* wr_base = W_q4 + (size_t)ng * rbytes;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);
    uint4 xv, wq;
    __half wd;
    int sx0 = rocm_lds_swz4(lr, c2), sx1 = rocm_lds_swz4(lr, c2 + 1);
    int sw0 = rocm_lds_swz4(tid, 0), sw1 = rocm_lds_swz4(tid, 1);
    int sw2 = rocm_lds_swz4(tid, 2), sw3 = rocm_lds_swz4(tid, 3);

    auto prefetch_g = [&](int k0) {
        xv = *reinterpret_cast<const uint4*>(xp_base + k0);
        int bi = k0 >> 5;
        wq = wq_base[bi];
        wd = wd_base[bi];
    };
    auto commit_lds = [&](int buf) {
        sm.k.x[buf][lr][sx0] = make_uint2(xv.x, xv.y);
        sm.k.x[buf][lr][sx1] = make_uint2(xv.z, xv.w);
        float ds = rocm_q4_scale_fp8(wd);
        sm.k.w[buf][tid][sw0] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq.x, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq.y, ds));
        sm.k.w[buf][tid][sw1] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq.z, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq.w, ds));
        sm.k.w[buf][tid][sw2] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq.x, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq.y, ds));
        sm.k.w[buf][tid][sw3] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq.z, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq.w, ds));
    };

    wmma_f8_v acc[4][4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[m][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    int xm_b = wm * 64 + col;
    int wn_b = wn * 64 + col;
    int lm_b = wm * 64 + half * 8;
    int xs0 = rocm_lds_swz4(xm_b, half), xs1 = rocm_lds_swz4(xm_b, 2 + half);
    int ws0 = rocm_lds_swz4(wn_b, half), ws1 = rocm_lds_swz4(wn_b, 2 + half);

    auto do_compute = [&](int cur) {
        uint2 x0[4], x1[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) x0[m] = sm.k.x[cur][xm_b + m * 16][xs0];
        rad_s_setprio(1);
        rad_sched_barrier();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 w0 = sm.k.w[cur][wn_b + j * 16][ws0];
            wmma_i2_v bw = {(int32_t)w0.x, (int32_t)w0.y};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                acc[m][j] = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x0[m].x, (int32_t)x0[m].y}, bw, acc[m][j]);
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) x1[m] = sm.k.x[cur][xm_b + m * 16][xs1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 w1 = sm.k.w[cur][wn_b + j * 16][ws1];
            wmma_i2_v bw = {(int32_t)w1.x, (int32_t)w1.y};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                acc[m][j] = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x1[m].x, (int32_t)x1[m].y}, bw, acc[m][j]);
            }
        }
        rad_sched_barrier();
        rad_s_setprio(0);
    };

    int n_k64 = k >> 6;
    int k64 = n_k64 << 6;
    int stg = (n_k64 >= 4) ? ((tn + tb) & (n_k64 - 1)) : 0;
    if (n_k64 >= 4 && (n_k64 & (n_k64 - 1)) != 0) stg = (tn + tb) % n_k64;
    prefetch_g(stg << 6);
    commit_lds(0);
    __syncthreads();
    for (int it = 0; it < n_k64; ++it) {
        int cur_idx = stg + it;
        if (cur_idx >= n_k64) cur_idx -= n_k64;
        int k0 = cur_idx << 6;
        prefetch_g(k0 + 32);
        do_compute(0);
        commit_lds(1);
        __syncthreads();
        if (it + 1 < n_k64) {
            int nxt_idx = cur_idx + 1;
            if (nxt_idx >= n_k64) nxt_idx -= n_k64;
            prefetch_g(nxt_idx << 6);
        } else if (k64 < k) {
            prefetch_g(k64);
        }
        do_compute(1);
        if (it + 1 < n_k64 || k64 < k) { commit_lds(0); __syncthreads(); }
    }
    if (k64 < k) {
        do_compute(0);
    }
    __syncthreads();

    int r_sub = tid >> 6;
    int c4 = (tid & 63) << 2;
    bool col_ok = (blk_n0 + c4 + 3 < n) && ((n & 3) == 0);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm_b + m * 16 + i;
            float sc = (bt < B) ? (sx[bt] * (1.0f / 256.0f)) : 0.0f;
            int sm_r = wm * 16 + half * 8 + i;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sm.ep[sm_r][wn_b + j * 16] = acc[m][j][i] * sc;
            }
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int sm_r = r_sub + q * 4;
            int bt = blk_b0 + ((sm_r >= 16) ? 64 : 0) + m * 16 + (sm_r & 15);
            if (bt < B) {
                if (col_ok) {
                    *reinterpret_cast<float4*>(Y + (size_t)bt * n + blk_n0 + c4) =
                        *reinterpret_cast<const float4*>(&sm.ep[sm_r][c4]);
                } else {
                    for (int j = 0; j < 4; ++j) {
                        int rn = blk_n0 + c4 + j;
                        if (rn < n) Y[(size_t)bt * n + rn] = sm.ep[sm_r][c4 + j];
                    }
                }
            }
        }
        if (m < 3) __syncthreads();
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gu_act_q4_soa_fp8_wmma128x256_bf16_k(
    const uint8_t* __restrict__ Wg_q4,
    const uint8_t* __restrict__ Wu_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    uint16_t* __restrict__ act_bf16,
    float* __restrict__ amax_row,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int tiles_n = (n_ff + 127) >> 7;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 128;
    if (blk_n0 >= n_ff || blk_b0 >= B) return;

    __shared__ __align__(16) union {
        struct {
            uint2 x[2][128][4];
            uint2 w[2][256][4];
        } k;
        uint16_t ep[64][128];
    } sm;

    int lr = tid >> 1, sub = tid & 1, c2 = sub << 1;
    int bg = min(blk_b0 + lr, B - 1);
    int ng = min(blk_n0 + (tid & 127), n_ff - 1);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = X_fp8 + (size_t)bg * k + sub * 16;
    const uint8_t* wr_base = ((tid >= 128) ? Wu_q4 : Wg_q4) + (size_t)ng * rbytes;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);
    uint4 xv, wq;
    __half wd;
    int sx0 = rocm_lds_swz4(lr, c2), sx1 = rocm_lds_swz4(lr, c2 + 1);
    int sw0 = rocm_lds_swz4(tid, 0), sw1 = rocm_lds_swz4(tid, 1);
    int sw2 = rocm_lds_swz4(tid, 2), sw3 = rocm_lds_swz4(tid, 3);

    auto prefetch_g = [&](int k0) {
        xv = *reinterpret_cast<const uint4*>(xp_base + k0);
        int bi = k0 >> 5;
        wq = wq_base[bi];
        wd = wd_base[bi];
    };
    auto commit_lds = [&](int buf) {
        sm.k.x[buf][lr][sx0] = make_uint2(xv.x, xv.y);
        sm.k.x[buf][lr][sx1] = make_uint2(xv.z, xv.w);
        float ds = rocm_q4_scale_fp8(wd);
        sm.k.w[buf][tid][sw0] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq.x, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq.y, ds));
        sm.k.w[buf][tid][sw1] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq.z, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq.w, ds));
        sm.k.w[buf][tid][sw2] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq.x, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq.y, ds));
        sm.k.w[buf][tid][sw3] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq.z, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq.w, ds));
    };

    wmma_f8_v ag[4][2], au[4][2];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            ag[m][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            au[m][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    int xm_b = wm * 64 + col;
    int wn_b = wn * 32 + col;
    int lm_b = wm * 64 + half * 8;
    int xs0 = rocm_lds_swz4(xm_b, half), xs1 = rocm_lds_swz4(xm_b, 2 + half);
    int ws0 = rocm_lds_swz4(wn_b, half), ws1 = rocm_lds_swz4(wn_b, 2 + half);

    auto do_compute = [&](int cur) {
        uint2 x0[4], x1[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) x0[m] = sm.k.x[cur][xm_b + m * 16][xs0];
        uint2 g0a = sm.k.w[cur][wn_b][ws0], u0a = sm.k.w[cur][wn_b + 128][ws0];
        uint2 g0b = sm.k.w[cur][wn_b + 16][ws0], u0b = sm.k.w[cur][wn_b + 144][ws0];
#pragma unroll
        for (int m = 0; m < 4; ++m) x1[m] = sm.k.x[cur][xm_b + m * 16][xs1];
        wmma_i2_v bg0a = {(int32_t)g0a.x, (int32_t)g0a.y}, bu0a = {(int32_t)u0a.x, (int32_t)u0a.y};
        wmma_i2_v bg0b = {(int32_t)g0b.x, (int32_t)g0b.y}, bu0b = {(int32_t)u0b.x, (int32_t)u0b.y};
        rad_s_setprio(1);
        rad_sched_barrier();
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            wmma_i2_v ax0 = {(int32_t)x0[m].x, (int32_t)x0[m].y};
            ag[m][0] = rad_wmma_f32_16x16x16_fp8(ax0, bg0a, ag[m][0]);
            au[m][0] = rad_wmma_f32_16x16x16_fp8(ax0, bu0a, au[m][0]);
            ag[m][1] = rad_wmma_f32_16x16x16_fp8(ax0, bg0b, ag[m][1]);
            au[m][1] = rad_wmma_f32_16x16x16_fp8(ax0, bu0b, au[m][1]);
        }
        uint2 g1a = sm.k.w[cur][wn_b][ws1], u1a = sm.k.w[cur][wn_b + 128][ws1];
        uint2 g1b = sm.k.w[cur][wn_b + 16][ws1], u1b = sm.k.w[cur][wn_b + 144][ws1];
        wmma_i2_v bg1a = {(int32_t)g1a.x, (int32_t)g1a.y}, bu1a = {(int32_t)u1a.x, (int32_t)u1a.y};
        wmma_i2_v bg1b = {(int32_t)g1b.x, (int32_t)g1b.y}, bu1b = {(int32_t)u1b.x, (int32_t)u1b.y};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            wmma_i2_v ax1 = {(int32_t)x1[m].x, (int32_t)x1[m].y};
            ag[m][0] = rad_wmma_f32_16x16x16_fp8(ax1, bg1a, ag[m][0]);
            au[m][0] = rad_wmma_f32_16x16x16_fp8(ax1, bu1a, au[m][0]);
            ag[m][1] = rad_wmma_f32_16x16x16_fp8(ax1, bg1b, ag[m][1]);
            au[m][1] = rad_wmma_f32_16x16x16_fp8(ax1, bu1b, au[m][1]);
        }
        rad_sched_barrier();
        rad_s_setprio(0);
    };

    int n_k64 = k >> 6;
    int k64 = n_k64 << 6;
    int stg = (n_k64 >= 4) ? ((tn + tb) & (n_k64 - 1)) : 0;
    if (n_k64 >= 4 && (n_k64 & (n_k64 - 1)) != 0) stg = (tn + tb) % n_k64;
    prefetch_g(stg << 6);
    commit_lds(0);
    __syncthreads();
    for (int it = 0; it < n_k64; ++it) {
        int cur_idx = stg + it;
        if (cur_idx >= n_k64) cur_idx -= n_k64;
        int k0 = cur_idx << 6;
        prefetch_g(k0 + 32);
        do_compute(0);
        commit_lds(1);
        __syncthreads();
        if (it + 1 < n_k64) {
            int nxt_idx = cur_idx + 1;
            if (nxt_idx >= n_k64) nxt_idx -= n_k64;
            prefetch_g(nxt_idx << 6);
        } else if (k64 < k) {
            prefetch_g(k64);
        }
        do_compute(1);
        if (it + 1 < n_k64 || k64 < k) { commit_lds(0); __syncthreads(); }
    }
    if (k64 < k) {
        do_compute(0);
    }
    __syncthreads();

    int r_sub = tid >> 4;
    int c8 = (tid & 15) << 3;
    bool col_ok = (blk_n0 + c8 + 7 < n_ff);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
        for (int ml = 0; ml < 2; ++ml) {
            int m = pass * 2 + ml;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int bt = blk_b0 + lm_b + m * 16 + i;
                float sc = (bt < B) ? (sx[bt] * (1.0f / 256.0f)) : 0.0f;
                int sm_r = wm * 32 + ml * 16 + half * 8 + i;
                sm.ep[sm_r][wn_b] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag[m][0][i] * sc, au[m][0][i] * sc, act_kind));
                sm.ep[sm_r][wn_b + 16] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag[m][1][i] * sc, au[m][1][i] * sc, act_kind));
            }
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int sm_r = r_sub + q * 16;
            int bt = blk_b0 + ((sm_r >= 32) ? 64 : 0) + pass * 32 + (sm_r & 31);
            if (bt < B) {
                uint32_t rm = 0u;
                if (col_ok) {
                    uint4 v = *reinterpret_cast<const uint4*>(&sm.ep[sm_r][c8]);
                    *reinterpret_cast<uint4*>(act_bf16 + (size_t)bt * n_ff + blk_n0 + c8) = v;
                    if (amax_row) {
                        uint32_t u0 = v.x & 0x7FFF7FFFu, u1 = v.y & 0x7FFF7FFFu;
                        uint32_t u2 = v.z & 0x7FFF7FFFu, u3 = v.w & 0x7FFF7FFFu;
                        uint32_t m0 = max(max(u0 & 0xFFFFu, u0 >> 16), max(u1 & 0xFFFFu, u1 >> 16));
                        uint32_t m1 = max(max(u2 & 0xFFFFu, u2 >> 16), max(u3 & 0xFFFFu, u3 >> 16));
                        rm = max(m0, m1);
                    }
                } else {
                    for (int j = 0; j < 8; ++j) {
                        int cn = blk_n0 + c8 + j;
                        if (cn < n_ff) {
                            uint16_t bv = sm.ep[sm_r][c8 + j];
                            act_bf16[(size_t)bt * n_ff + cn] = bv;
                            if (amax_row) rm = max(rm, (uint32_t)(bv & 0x7FFFu));
                        }
                    }
                }
                if (amax_row) {
                    rm = max(rm, __shfl_xor(rm, 1, 32));
                    rm = max(rm, __shfl_xor(rm, 2, 32));
                    rm = max(rm, __shfl_xor(rm, 4, 32));
                    rm = max(rm, __shfl_xor(rm, 8, 32));
                    if ((tid & 15) == 0 && rm > 0u) atomicMax(reinterpret_cast<uint32_t*>(amax_row + bt), rm << 16);
                }
            }
        }
        if (pass == 0) __syncthreads();
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gemm_fp8_wmma128_const_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n + 127) >> 7;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint4 sm_x[2][128][4];
    __shared__ uint4 sm_w[2][128][4];

    int lr = tid >> 1, wb = tid & 1, c2 = wb << 1;
    int bg = min(blk_b0 + lr, B - 1), ng = min(blk_n0 + lr, n - 1);
    const uint8_t* xp_base = X_fp8 + (size_t)bg * k + wb * 32;
    const uint8_t* wp_base = W_fp8 + (size_t)ng * k + wb * 32;
    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_g = [&](int k0) {
        const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
        xv0 = xp[0]; xv1 = xp[1];
        const uint4* wp = reinterpret_cast<const uint4*>(wp_base + k0);
        wv0 = wp[0]; wv1 = wp[1];
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(xv0.x, xv0.y, xv1.x, xv1.y);
        sm_x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(xv0.z, xv0.w, xv1.z, xv1.w);
        sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(wv0.x, wv0.y, wv1.x, wv1.y);
        sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(wv0.z, wv0.w, wv1.z, wv1.w);
    };

    wmma_f8_v acc0[4], acc1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc0[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc1[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    int xm0 = wm * 32 + col, xm1 = xm0 + 16, wn0 = wn * 64 + col;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int slot = kh * 2 + half;
            uint4 x0q = sm_x[cur][xm0][rocm_lds_swz4_b128(xm0, slot)];
            uint4 x1q = sm_x[cur][xm1][rocm_lds_swz4_b128(xm1, slot)];
            uint4 w0q = sm_w[cur][wn0 + 0][rocm_lds_swz4_b128(wn0 + 0, slot)];
            uint4 w1q = sm_w[cur][wn0 + 16][rocm_lds_swz4_b128(wn0 + 16, slot)];
            uint4 w2q = sm_w[cur][wn0 + 32][rocm_lds_swz4_b128(wn0 + 32, slot)];
            uint4 w3q = sm_w[cur][wn0 + 48][rocm_lds_swz4_b128(wn0 + 48, slot)];
            wmma_i2_v ax0 = {(int32_t)x0q.x, (int32_t)x0q.y}, ax1 = {(int32_t)x1q.x, (int32_t)x1q.y};
            wmma_i2_v bw0 = {(int32_t)w0q.x, (int32_t)w0q.y}, bw1 = {(int32_t)w1q.x, (int32_t)w1q.y};
            wmma_i2_v bw2 = {(int32_t)w2q.x, (int32_t)w2q.y}, bw3 = {(int32_t)w3q.x, (int32_t)w3q.y};
            acc0[0] = rad_wmma_f32_16x16x16_fp8(ax0, bw0, acc0[0]);
            acc1[0] = rad_wmma_f32_16x16x16_fp8(ax1, bw0, acc1[0]);
            acc0[1] = rad_wmma_f32_16x16x16_fp8(ax0, bw1, acc0[1]);
            acc1[1] = rad_wmma_f32_16x16x16_fp8(ax1, bw1, acc1[1]);
            acc0[2] = rad_wmma_f32_16x16x16_fp8(ax0, bw2, acc0[2]);
            acc1[2] = rad_wmma_f32_16x16x16_fp8(ax1, bw2, acc1[2]);
            acc0[3] = rad_wmma_f32_16x16x16_fp8(ax0, bw3, acc0[3]);
            acc1[3] = rad_wmma_f32_16x16x16_fp8(ax1, bw3, acc1[3]);
            ax0 = {(int32_t)x0q.z, (int32_t)x0q.w}; ax1 = {(int32_t)x1q.z, (int32_t)x1q.w};
            bw0 = {(int32_t)w0q.z, (int32_t)w0q.w}; bw1 = {(int32_t)w1q.z, (int32_t)w1q.w};
            bw2 = {(int32_t)w2q.z, (int32_t)w2q.w}; bw3 = {(int32_t)w3q.z, (int32_t)w3q.w};
            acc0[0] = rad_wmma_f32_16x16x16_fp8(ax0, bw0, acc0[0]);
            acc1[0] = rad_wmma_f32_16x16x16_fp8(ax1, bw0, acc1[0]);
            acc0[1] = rad_wmma_f32_16x16x16_fp8(ax0, bw1, acc0[1]);
            acc1[1] = rad_wmma_f32_16x16x16_fp8(ax1, bw1, acc1[1]);
            acc0[2] = rad_wmma_f32_16x16x16_fp8(ax0, bw2, acc0[2]);
            acc1[2] = rad_wmma_f32_16x16x16_fp8(ax1, bw2, acc1[2]);
            acc0[3] = rad_wmma_f32_16x16x16_fp8(ax0, bw3, acc0[3]);
            acc1[3] = rad_wmma_f32_16x16x16_fp8(ax1, bw3, acc1[3]);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm0 + i;
        if (bt < B) {
            float sc = sx[bt] * (1.0f / 256.0f);
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc0[j][i] * sc;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm1 + i;
        if (bt < B) {
            float sc = sx[bt] * (1.0f / 256.0f);
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc1[j][i] * sc;
            }
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gemm_fp8_wmma128_const_g64_k(
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx_g64,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n + 127) >> 7;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint4 sm_x[2][128][4];
    __shared__ uint4 sm_w[2][128][4];
    __shared__ float sm_sx[2][128];

    int lr = tid >> 1, wb = tid & 1, c2 = wb << 1;
    int bg = blk_b0 + lr, ng = blk_n0 + lr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    int n_grp = k >> 6;
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + wb * 32) : X_fp8;
    const uint8_t* wp_base = ng_ok ? (W_fp8 + (size_t)ng * k + wb * 32) : W_fp8;
    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);
    float sx_v = 0.0f;

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
            xv0 = xp[0]; xv1 = xp[1];
            if (wb == 0) sx_v = sx_g64[(size_t)bg * n_grp + (k0 >> 6)];
        }
        if (ng_ok) {
            const uint4* wp = reinterpret_cast<const uint4*>(wp_base + k0);
            wv0 = wp[0]; wv1 = wp[1];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(xv0.x, xv0.y, xv1.x, xv1.y);
        sm_x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(xv0.z, xv0.w, xv1.z, xv1.w);
        sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(wv0.x, wv0.y, wv1.x, wv1.y);
        sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(wv0.z, wv0.w, wv1.z, wv1.w);
        if (wb == 0) sm_sx[buf][lr] = bg_ok ? sx_v : 0.0f;
    };

    float acc0[4][8], acc1[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc0[j][i] = 0.f; acc1[j][i] = 0.f; }
    }

    int xm0 = wm * 32 + col, xm1 = xm0 + 16, wn0 = wn * 64 + col;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        uint4 x0q = sm_x[cur][xm0][rocm_lds_swz4_b128(xm0, half)];
        uint4 x1q = sm_x[cur][xm1][rocm_lds_swz4_b128(xm1, half)];
        uint4 x0n = sm_x[cur][xm0][rocm_lds_swz4_b128(xm0, 2 + half)];
        uint4 x1n = sm_x[cur][xm1][rocm_lds_swz4_b128(xm1, 2 + half)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int wrow = wn0 + j * 16;
            uint4 wq = sm_w[cur][wrow][rocm_lds_swz4_b128(wrow, half)];
            uint4 wn_v = sm_w[cur][wrow][rocm_lds_swz4_b128(wrow, 2 + half)];
            wmma_f8_v c0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            wmma_f8_v c1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            wmma_i2_v bw = {(int32_t)wq.x, (int32_t)wq.y};
            c0 = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x0q.x, (int32_t)x0q.y}, bw, c0);
            c1 = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x1q.x, (int32_t)x1q.y}, bw, c1);
            bw = {(int32_t)wq.z, (int32_t)wq.w};
            c0 = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x0q.z, (int32_t)x0q.w}, bw, c0);
            c1 = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x1q.z, (int32_t)x1q.w}, bw, c1);
            bw = {(int32_t)wn_v.x, (int32_t)wn_v.y};
            c0 = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x0n.x, (int32_t)x0n.y}, bw, c0);
            c1 = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x1n.x, (int32_t)x1n.y}, bw, c1);
            bw = {(int32_t)wn_v.z, (int32_t)wn_v.w};
            c0 = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x0n.z, (int32_t)x0n.w}, bw, c0);
            c1 = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)x1n.z, (int32_t)x1n.w}, bw, c1);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[j][i] = fmaf(c0[i], sm_sx[cur][lm0 + i], acc0[j][i]);
                acc1[j][i] = fmaf(c1[i], sm_sx[cur][lm1 + i], acc1[j][i]);
            }
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    const float inv256 = 1.0f / 256.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm0 + i;
        if (bt < B) {
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc0[j][i] * inv256;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm1 + i;
        if (bt < B) {
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc1[j][i] * inv256;
            }
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gu_act_fp8_wmma128_g64_k(
    const uint8_t* __restrict__ Wg_fp8,
    const uint8_t* __restrict__ Wu_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sx_g64,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n_ff + 63) >> 6;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 64, blk_b0 = tb * 128;
    if (blk_n0 >= n_ff || blk_b0 >= B) return;

    __shared__ __align__(16) union {
        struct {
            uint4 x[2][128][4];
            uint4 w[2][128][4];
        } k;
        float act[64][65];
    } sm;

    int lr = tid >> 1, wb = tid & 1, c2 = wb << 1;
    int bg = min(blk_b0 + lr, B - 1), ng = min(blk_n0 + (lr & 63), n_ff - 1);
    const uint8_t* xp_base = X_fp8 + (size_t)bg * k + wb * 32;
    const uint8_t* w_src = (lr < 64) ? Wg_fp8 : Wu_fp8;
    const uint8_t* wp_base = w_src + (size_t)ng * k + wb * 32;

    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_g = [&](int k0) {
        const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
        xv0 = xp[0]; xv1 = xp[1];
        const uint4* wp = reinterpret_cast<const uint4*>(wp_base + k0);
        wv0 = wp[0]; wv1 = wp[1];
    };
    auto commit_lds = [&](int buf) {
        sm.k.x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(xv0.x, xv0.y, xv1.x, xv1.y);
        sm.k.x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(xv0.z, xv0.w, xv1.z, xv1.w);
        sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(wv0.x, wv0.y, wv1.x, wv1.y);
        sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(wv0.z, wv0.w, wv1.z, wv1.w);
    };

    wmma_f8_v ag00 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag01 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v ag10 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag11 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au00 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au01 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au10 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au11 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    int xm0 = wm * 32 + col, xm1 = xm0 + 16;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int un0 = wn0 + 64, un1 = wn1 + 64;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        uint4 x0q = sm.k.x[cur][xm0][rocm_lds_swz4_b128(xm0, half)];
        uint4 x1q = sm.k.x[cur][xm1][rocm_lds_swz4_b128(xm1, half)];
        uint4 g0q = sm.k.w[cur][wn0][rocm_lds_swz4_b128(wn0, half)];
        uint4 g1q = sm.k.w[cur][wn1][rocm_lds_swz4_b128(wn1, half)];
        uint4 u0q = sm.k.w[cur][un0][rocm_lds_swz4_b128(un0, half)];
        uint4 u1q = sm.k.w[cur][un1][rocm_lds_swz4_b128(un1, half)];
        wmma_i2_v ax0 = {(int32_t)x0q.x, (int32_t)x0q.y}, ax1 = {(int32_t)x1q.x, (int32_t)x1q.y};
        wmma_i2_v bg0 = {(int32_t)g0q.x, (int32_t)g0q.y}, bg1 = {(int32_t)g1q.x, (int32_t)g1q.y};
        wmma_i2_v bu0 = {(int32_t)u0q.x, (int32_t)u0q.y}, bu1 = {(int32_t)u1q.x, (int32_t)u1q.y};
        ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
        ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
        ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
        ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
        au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
        au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
        au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
        au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
        uint4 x0n = sm.k.x[cur][xm0][rocm_lds_swz4_b128(xm0, 2 + half)];
        uint4 x1n = sm.k.x[cur][xm1][rocm_lds_swz4_b128(xm1, 2 + half)];
        uint4 g0n = sm.k.w[cur][wn0][rocm_lds_swz4_b128(wn0, 2 + half)];
        uint4 g1n = sm.k.w[cur][wn1][rocm_lds_swz4_b128(wn1, 2 + half)];
        uint4 u0n = sm.k.w[cur][un0][rocm_lds_swz4_b128(un0, 2 + half)];
        uint4 u1n = sm.k.w[cur][un1][rocm_lds_swz4_b128(un1, 2 + half)];
        ax0 = {(int32_t)x0q.z, (int32_t)x0q.w}; ax1 = {(int32_t)x1q.z, (int32_t)x1q.w};
        bg0 = {(int32_t)g0q.z, (int32_t)g0q.w}; bg1 = {(int32_t)g1q.z, (int32_t)g1q.w};
        bu0 = {(int32_t)u0q.z, (int32_t)u0q.w}; bu1 = {(int32_t)u1q.z, (int32_t)u1q.w};
        ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
        ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
        ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
        ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
        au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
        au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
        au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
        au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
        ax0 = {(int32_t)x0n.x, (int32_t)x0n.y}; ax1 = {(int32_t)x1n.x, (int32_t)x1n.y};
        bg0 = {(int32_t)g0n.x, (int32_t)g0n.y}; bg1 = {(int32_t)g1n.x, (int32_t)g1n.y};
        bu0 = {(int32_t)u0n.x, (int32_t)u0n.y}; bu1 = {(int32_t)u1n.x, (int32_t)u1n.y};
        ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
        ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
        ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
        ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
        au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
        au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
        au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
        au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
        ax0 = {(int32_t)x0n.z, (int32_t)x0n.w}; ax1 = {(int32_t)x1n.z, (int32_t)x1n.w};
        bg0 = {(int32_t)g0n.z, (int32_t)g0n.w}; bg1 = {(int32_t)g1n.z, (int32_t)g1n.w};
        bu0 = {(int32_t)u0n.z, (int32_t)u0n.w}; bu1 = {(int32_t)u1n.z, (int32_t)u1n.w};
        ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
        ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
        ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
        ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
        au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
        au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
        au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
        au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    __syncthreads();

    int n_grp = n_ff >> 6;
    auto emit_pass = [&](int pass_off) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + (pass_off == 0 ? lm0 : lm1) + i;
            int sm_r = wm * 16 + half * 8 + i;
            float sc = (bt < B) ? (sx[bt] * (1.0f / 256.0f)) : 0.0f;
            float v0 = (pass_off == 0)
                ? rocm_ffn_act_mul(ag00[i] * sc, au00[i] * sc, act_kind)
                : rocm_ffn_act_mul(ag10[i] * sc, au10[i] * sc, act_kind);
            float v1 = (pass_off == 0)
                ? rocm_ffn_act_mul(ag01[i] * sc, au01[i] * sc, act_kind)
                : rocm_ffn_act_mul(ag11[i] * sc, au11[i] * sc, act_kind);
            sm.act[sm_r][wn0] = v0;
            sm.act[sm_r][wn1] = v1;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            int r_loc = warp + p * 8;
            int bt = blk_b0 + (r_loc >> 4) * 32 + pass_off + (r_loc & 15);
            if (bt < B) {
                float f0 = sm.act[r_loc][lane * 2 + 0];
                float f1 = sm.act[r_loc][lane * 2 + 1];
                float am = fmaxf(fabsf(f0), fabsf(f1));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
                float inv = (am > 1e-12f) ? (240.0f / am) : 0.0f;
                if (lane == 0) out_sx_g64[(size_t)bt * n_grp + tn] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
                float q0 = f0 * inv, q1 = f1 * inv;
                float q2 = __shfl_down(q0, 1, 32);
                float q3 = __shfl_down(q1, 1, 32);
                if ((lane & 1) == 0) {
                    reinterpret_cast<int32_t*>(out_fp8 + (size_t)bt * n_ff + blk_n0)[lane >> 1] = rad_pack4_fp8(q0, q1, q2, q3);
                }
            }
        }
    };
    emit_pass(0);
    __syncthreads();
    emit_pass(16);
}

__launch_bounds__(256, 2)
__global__ void rocm_gu_act_q4_soa_fp8_wmma128_g64_k(
    const uint8_t* __restrict__ Wg_q4,
    const uint8_t* __restrict__ Wu_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sx_g64,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n_ff + 63) >> 6;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 64, blk_b0 = tb * 128;
    if (blk_n0 >= n_ff || blk_b0 >= B) return;

    __shared__ __align__(16) union {
        struct {
            uint4 x[2][128][4];
            uint4 w[2][128][4];
        } k;
        float act[64][65];
    } sm;

    int lr = tid >> 1, wb = tid & 1, c2 = wb << 1;
    int bg = blk_b0 + lr, ng = blk_n0 + (lr & 63);
    bool bg_ok = (bg < B), ng_ok = (ng < n_ff);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + wb * 32) : X_fp8;
    const uint8_t* w_src = (lr < 64) ? Wg_q4 : Wu_q4;
    const uint8_t* wr_base = ng_ok ? (w_src + (size_t)ng * rbytes) : w_src;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
            xv0 = xp[0]; xv1 = xp[1];
        }
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm.k.x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(xv0.x, xv0.y, xv1.x, xv1.y);
        sm.k.x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(xv0.z, xv0.w, xv1.z, xv1.w);
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            uint32_t l0 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds);
            uint32_t l1 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds);
            uint32_t l2 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds);
            uint32_t l3 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds);
            uint32_t h0 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds);
            uint32_t h1 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds);
            uint32_t h2 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds);
            uint32_t h3 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds);
            sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(l0, l1, h0, h1);
            sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(l2, l3, h2, h3);
        } else {
            sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(0u, 0u, 0u, 0u);
            sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    wmma_f8_v ag00 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag01 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v ag10 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag11 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au00 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au01 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au10 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au11 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    int xm0 = wm * 32 + col, xm1 = xm0 + 16;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int un0 = wn0 + 64, un1 = wn1 + 64;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;
    bool w_act0 = (blk_b0 + wm * 32 < B);
    bool w_act1 = (blk_b0 + wm * 32 + 16 < B);

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        if (w_act0) {
            uint4 x0q = sm.k.x[cur][xm0][rocm_lds_swz4_b128(xm0, half)];
            uint4 x1q = sm.k.x[cur][xm1][rocm_lds_swz4_b128(xm1, half)];
            uint4 g0q = sm.k.w[cur][wn0][rocm_lds_swz4_b128(wn0, half)];
            uint4 g1q = sm.k.w[cur][wn1][rocm_lds_swz4_b128(wn1, half)];
            uint4 u0q = sm.k.w[cur][un0][rocm_lds_swz4_b128(un0, half)];
            uint4 u1q = sm.k.w[cur][un1][rocm_lds_swz4_b128(un1, half)];
            uint4 x0n = sm.k.x[cur][xm0][rocm_lds_swz4_b128(xm0, 2 + half)];
            uint4 x1n = sm.k.x[cur][xm1][rocm_lds_swz4_b128(xm1, 2 + half)];
            uint4 g0n = sm.k.w[cur][wn0][rocm_lds_swz4_b128(wn0, 2 + half)];
            uint4 g1n = sm.k.w[cur][wn1][rocm_lds_swz4_b128(wn1, 2 + half)];
            uint4 u0n = sm.k.w[cur][un0][rocm_lds_swz4_b128(un0, 2 + half)];
            uint4 u1n = sm.k.w[cur][un1][rocm_lds_swz4_b128(un1, 2 + half)];
            wmma_i2_v ax0 = {(int32_t)x0q.x, (int32_t)x0q.y}, ax1 = {(int32_t)x1q.x, (int32_t)x1q.y};
            wmma_i2_v bg0 = {(int32_t)g0q.x, (int32_t)g0q.y}, bg1 = {(int32_t)g1q.x, (int32_t)g1q.y};
            wmma_i2_v bu0 = {(int32_t)u0q.x, (int32_t)u0q.y}, bu1 = {(int32_t)u1q.x, (int32_t)u1q.y};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            if (w_act1) ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            if (w_act1) ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            if (w_act1) au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            if (w_act1) au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
            ax0 = {(int32_t)x0q.z, (int32_t)x0q.w}; ax1 = {(int32_t)x1q.z, (int32_t)x1q.w};
            bg0 = {(int32_t)g0q.z, (int32_t)g0q.w}; bg1 = {(int32_t)g1q.z, (int32_t)g1q.w};
            bu0 = {(int32_t)u0q.z, (int32_t)u0q.w}; bu1 = {(int32_t)u1q.z, (int32_t)u1q.w};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            if (w_act1) ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            if (w_act1) ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            if (w_act1) au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            if (w_act1) au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
            ax0 = {(int32_t)x0n.x, (int32_t)x0n.y}; ax1 = {(int32_t)x1n.x, (int32_t)x1n.y};
            bg0 = {(int32_t)g0n.x, (int32_t)g0n.y}; bg1 = {(int32_t)g1n.x, (int32_t)g1n.y};
            bu0 = {(int32_t)u0n.x, (int32_t)u0n.y}; bu1 = {(int32_t)u1n.x, (int32_t)u1n.y};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            if (w_act1) ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            if (w_act1) ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            if (w_act1) au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            if (w_act1) au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
            ax0 = {(int32_t)x0n.z, (int32_t)x0n.w}; ax1 = {(int32_t)x1n.z, (int32_t)x1n.w};
            bg0 = {(int32_t)g0n.z, (int32_t)g0n.w}; bg1 = {(int32_t)g1n.z, (int32_t)g1n.w};
            bu0 = {(int32_t)u0n.z, (int32_t)u0n.w}; bu1 = {(int32_t)u1n.z, (int32_t)u1n.w};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            if (w_act1) ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            if (w_act1) ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            if (w_act1) au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            if (w_act1) au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    __syncthreads();

    int n_grp = n_ff >> 6;
    auto emit_pass = [&](int pass_off) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + (pass_off == 0 ? lm0 : lm1) + i;
            int sm_r = wm * 16 + half * 8 + i;
            float sc = (bt < B) ? (sx[bt] * (1.0f / 256.0f)) : 0.0f;
            float v0 = (pass_off == 0)
                ? rocm_ffn_act_mul(ag00[i] * sc, au00[i] * sc, act_kind)
                : rocm_ffn_act_mul(ag10[i] * sc, au10[i] * sc, act_kind);
            float v1 = (pass_off == 0)
                ? rocm_ffn_act_mul(ag01[i] * sc, au01[i] * sc, act_kind)
                : rocm_ffn_act_mul(ag11[i] * sc, au11[i] * sc, act_kind);
            sm.act[sm_r][wn0] = v0;
            sm.act[sm_r][wn1] = v1;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            int r_loc = warp + p * 8;
            int bt = blk_b0 + (r_loc >> 4) * 32 + pass_off + (r_loc & 15);
            if (bt < B) {
                float f0 = sm.act[r_loc][lane * 2 + 0];
                float f1 = sm.act[r_loc][lane * 2 + 1];
                float am = fmaxf(fabsf(f0), fabsf(f1));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
                float inv = (am > 1e-12f) ? (240.0f / am) : 0.0f;
                if (lane == 0) out_sx_g64[(size_t)bt * n_grp + tn] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
                float q0 = f0 * inv, q1 = f1 * inv;
                float q2 = __shfl_down(q0, 1, 32);
                float q3 = __shfl_down(q1, 1, 32);
                if ((lane & 1) == 0) {
                    reinterpret_cast<int32_t*>(out_fp8 + (size_t)bt * n_ff + blk_n0)[lane >> 1] = rad_pack4_fp8(q0, q1, q2, q3);
                }
            }
        }
    };
    emit_pass(0);
    __syncthreads();
    emit_pass(16);
}

__launch_bounds__(256, 3)
__global__ void rocm_gu_act_q4_soa_fp8_wmma64x64_g64_k(
    const uint8_t* __restrict__ Wg_q4,
    const uint8_t* __restrict__ Wu_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sx_g64,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tn = blockIdx.x, tb = blockIdx.y;
    int blk_n0 = tn * 64, blk_b0 = tb * 64;
    if (blk_n0 >= n_ff || blk_b0 >= B) return;

    __shared__ __align__(16) union {
        struct {
            uint4 x[2][64][4];
            uint4 w[2][128][4];
        } k;
        float act[64][65];
    } sm;

    int lr = tid >> 1, wb = tid & 1, c2 = wb << 1;
    int xr = tid >> 2, xc = (tid & 3) << 1;
    int bg = blk_b0 + xr, ng = blk_n0 + (lr & 63);
    bool bg_ok = (bg < B), ng_ok = (ng < n_ff);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + xc * 8) : X_fp8;
    const uint8_t* w_src = (lr < 64) ? Wg_q4 : Wu_q4;
    const uint8_t* wr_base = ng_ok ? (w_src + (size_t)ng * rbytes) : w_src;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) xv = *reinterpret_cast<const uint4*>(xp_base + k0);
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        int xs_idx = tid & 3;
        sm.k.x[buf][xr][rocm_lds_swz4_b128(xr, xs_idx)] = xv;
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            uint32_t l0 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds);
            uint32_t l1 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds);
            uint32_t l2 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds);
            uint32_t l3 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds);
            uint32_t h0 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds);
            uint32_t h1 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds);
            uint32_t h2 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds);
            uint32_t h3 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds);
            sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(l0, l1, h0, h1);
            sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(l2, l3, h2, h3);
        } else {
            sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(0u, 0u, 0u, 0u);
            sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    wmma_f8_v ag0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    int xm = wm * 16 + col;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int un0 = wn0 + 64, un1 = wn1 + 64;
    int lm = wm * 16 + half * 8;
    bool w_act = (blk_b0 + wm * 16 < B);

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        if (w_act) {
            uint4 xq0 = sm.k.x[cur][xm][rocm_lds_swz4_b128(xm, 0)];
            uint4 xq1 = sm.k.x[cur][xm][rocm_lds_swz4_b128(xm, 1)];
            uint4 xq2 = sm.k.x[cur][xm][rocm_lds_swz4_b128(xm, 2)];
            uint4 xq3 = sm.k.x[cur][xm][rocm_lds_swz4_b128(xm, 3)];
            uint4 g0q = sm.k.w[cur][wn0][rocm_lds_swz4_b128(wn0, half)];
            uint4 g1q = sm.k.w[cur][wn1][rocm_lds_swz4_b128(wn1, half)];
            uint4 u0q = sm.k.w[cur][un0][rocm_lds_swz4_b128(un0, half)];
            uint4 u1q = sm.k.w[cur][un1][rocm_lds_swz4_b128(un1, half)];
            uint4 g0n = sm.k.w[cur][wn0][rocm_lds_swz4_b128(wn0, 2 + half)];
            uint4 g1n = sm.k.w[cur][wn1][rocm_lds_swz4_b128(wn1, 2 + half)];
            uint4 u0n = sm.k.w[cur][un0][rocm_lds_swz4_b128(un0, 2 + half)];
            uint4 u1n = sm.k.w[cur][un1][rocm_lds_swz4_b128(un1, 2 + half)];
            wmma_i2_v ax = half ? wmma_i2_v{(int32_t)xq0.z, (int32_t)xq0.w} : wmma_i2_v{(int32_t)xq0.x, (int32_t)xq0.y};
            ag0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)g0q.x, (int32_t)g0q.y}, ag0);
            ag1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)g1q.x, (int32_t)g1q.y}, ag1);
            au0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)u0q.x, (int32_t)u0q.y}, au0);
            au1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)u1q.x, (int32_t)u1q.y}, au1);
            ax = half ? wmma_i2_v{(int32_t)xq1.z, (int32_t)xq1.w} : wmma_i2_v{(int32_t)xq1.x, (int32_t)xq1.y};
            ag0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)g0q.z, (int32_t)g0q.w}, ag0);
            ag1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)g1q.z, (int32_t)g1q.w}, ag1);
            au0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)u0q.z, (int32_t)u0q.w}, au0);
            au1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)u1q.z, (int32_t)u1q.w}, au1);
            ax = half ? wmma_i2_v{(int32_t)xq2.z, (int32_t)xq2.w} : wmma_i2_v{(int32_t)xq2.x, (int32_t)xq2.y};
            ag0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)g0n.x, (int32_t)g0n.y}, ag0);
            ag1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)g1n.x, (int32_t)g1n.y}, ag1);
            au0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)u0n.x, (int32_t)u0n.y}, au0);
            au1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)u1n.x, (int32_t)u1n.y}, au1);
            ax = half ? wmma_i2_v{(int32_t)xq3.z, (int32_t)xq3.w} : wmma_i2_v{(int32_t)xq3.x, (int32_t)xq3.y};
            ag0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)g0n.z, (int32_t)g0n.w}, ag0);
            ag1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)g1n.z, (int32_t)g1n.w}, ag1);
            au0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)u0n.z, (int32_t)u0n.w}, au0);
            au1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)u1n.z, (int32_t)u1n.w}, au1);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    __syncthreads();

    int n_grp = n_ff >> 6;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm + i;
        float sc = (bt < B) ? (sx[bt] * (1.0f / 256.0f)) : 0.0f;
        sm.act[lm + i][wn0] = rocm_ffn_act_mul(ag0[i] * sc, au0[i] * sc, act_kind);
        sm.act[lm + i][wn1] = rocm_ffn_act_mul(ag1[i] * sc, au1[i] * sc, act_kind);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        int r_loc = warp + p * 8;
        int bt = blk_b0 + r_loc;
        if (bt < B) {
            float f0 = sm.act[r_loc][lane * 2 + 0];
            float f1 = sm.act[r_loc][lane * 2 + 1];
            float am = fmaxf(fabsf(f0), fabsf(f1));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
            float inv = (am > 1e-12f) ? (240.0f / am) : 0.0f;
            if (lane == 0) out_sx_g64[(size_t)bt * n_grp + tn] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
            float q0 = f0 * inv, q1 = f1 * inv;
            float q2 = __shfl_down(q0, 1, 32);
            float q3 = __shfl_down(q1, 1, 32);
            if ((lane & 1) == 0) {
                reinterpret_cast<int32_t*>(out_fp8 + (size_t)bt * n_ff + blk_n0)[lane >> 1] = rad_pack4_fp8(q0, q1, q2, q3);
            }
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gu_act_fp8_wmma128_bf16_k(
    const uint8_t* __restrict__ Wg_fp8,
    const uint8_t* __restrict__ Wu_fp8,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    uint16_t* __restrict__ act_bf16,
    float* __restrict__ amax_row,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n_ff + 63) >> 6;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 64, blk_b0 = tb * 128;
    if (blk_n0 >= n_ff || blk_b0 >= B) return;

    __shared__ __align__(16) union {
        struct {
            uint4 x[2][128][4];
            uint4 w[2][128][4];
        } k;
        uint16_t ep[128][64];
    } sm;

    int lr = tid >> 1, wb = tid & 1, c2 = wb << 1;
    int bg = min(blk_b0 + lr, B - 1), ng = min(blk_n0 + (lr & 63), n_ff - 1);
    const uint8_t* xp_base = X_fp8 + (size_t)bg * k + wb * 32;
    const uint8_t* w_src = (lr < 64) ? Wg_fp8 : Wu_fp8;
    const uint8_t* wp_base = w_src + (size_t)ng * k + wb * 32;

    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = make_uint4(0u, 0u, 0u, 0u);

    auto prefetch_g = [&](int k0) {
        const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
        xv0 = xp[0]; xv1 = xp[1];
        const uint4* wp = reinterpret_cast<const uint4*>(wp_base + k0);
        wv0 = wp[0]; wv1 = wp[1];
    };
    auto commit_lds = [&](int buf) {
        sm.k.x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(xv0.x, xv0.y, xv1.x, xv1.y);
        sm.k.x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(xv0.z, xv0.w, xv1.z, xv1.w);
        sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(wv0.x, wv0.y, wv1.x, wv1.y);
        sm.k.w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(wv0.z, wv0.w, wv1.z, wv1.w);
    };

    wmma_f8_v ag00 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag01 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v ag10 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag11 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au00 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au01 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au10 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au11 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    int xm0 = wm * 32 + col, xm1 = xm0 + 16;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int un0 = wn0 + 64, un1 = wn1 + 64;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int slot = kh * 2 + half;
            uint4 x0q = sm.k.x[cur][xm0][rocm_lds_swz4_b128(xm0, slot)];
            uint4 x1q = sm.k.x[cur][xm1][rocm_lds_swz4_b128(xm1, slot)];
            uint4 g0q = sm.k.w[cur][wn0][rocm_lds_swz4_b128(wn0, slot)];
            uint4 g1q = sm.k.w[cur][wn1][rocm_lds_swz4_b128(wn1, slot)];
            uint4 u0q = sm.k.w[cur][un0][rocm_lds_swz4_b128(un0, slot)];
            uint4 u1q = sm.k.w[cur][un1][rocm_lds_swz4_b128(un1, slot)];
            wmma_i2_v ax0 = {(int32_t)x0q.x, (int32_t)x0q.y}, ax1 = {(int32_t)x1q.x, (int32_t)x1q.y};
            wmma_i2_v bg0 = {(int32_t)g0q.x, (int32_t)g0q.y}, bg1 = {(int32_t)g1q.x, (int32_t)g1q.y};
            wmma_i2_v bu0 = {(int32_t)u0q.x, (int32_t)u0q.y}, bu1 = {(int32_t)u1q.x, (int32_t)u1q.y};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
            ax0 = {(int32_t)x0q.z, (int32_t)x0q.w}; ax1 = {(int32_t)x1q.z, (int32_t)x1q.w};
            bg0 = {(int32_t)g0q.z, (int32_t)g0q.w}; bg1 = {(int32_t)g1q.z, (int32_t)g1q.w};
            bu0 = {(int32_t)u0q.z, (int32_t)u0q.w}; bu1 = {(int32_t)u1q.z, (int32_t)u1q.w};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt0 = blk_b0 + lm0 + i;
        float sc0 = (bt0 < B) ? (sx[bt0] * (1.0f / 256.0f)) : 0.0f;
        sm.ep[lm0 + i][wn0] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag00[i] * sc0, au00[i] * sc0, act_kind));
        sm.ep[lm0 + i][wn1] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag01[i] * sc0, au01[i] * sc0, act_kind));
        int bt1 = blk_b0 + lm1 + i;
        float sc1 = (bt1 < B) ? (sx[bt1] * (1.0f / 256.0f)) : 0.0f;
        sm.ep[lm1 + i][wn0] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag10[i] * sc1, au10[i] * sc1, act_kind));
        sm.ep[lm1 + i][wn1] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag11[i] * sc1, au11[i] * sc1, act_kind));
    }
    __syncthreads();

    int r0 = tid >> 3;
    int c8 = (tid & 7) << 3;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int r = r0 + p * 32;
        int bt = blk_b0 + r;
        if (bt < B) {
            uint4 v = *reinterpret_cast<const uint4*>(&sm.ep[r][c8]);
            *reinterpret_cast<uint4*>(act_bf16 + (size_t)bt * n_ff + blk_n0 + c8) = v;
            if (amax_row) {
                uint32_t u0 = v.x & 0x7FFF7FFFu, u1 = v.y & 0x7FFF7FFFu;
                uint32_t u2 = v.z & 0x7FFF7FFFu, u3 = v.w & 0x7FFF7FFFu;
                uint32_t m0 = max(max(u0 & 0xFFFFu, u0 >> 16), max(u1 & 0xFFFFu, u1 >> 16));
                uint32_t m1 = max(max(u2 & 0xFFFFu, u2 >> 16), max(u3 & 0xFFFFu, u3 >> 16));
                uint32_t rm = max(m0, m1);
                rm = max(rm, __shfl_xor(rm, 1, 32));
                rm = max(rm, __shfl_xor(rm, 2, 32));
                rm = max(rm, __shfl_xor(rm, 4, 32));
                if ((tid & 7) == 0 && rm > 0u) atomicMax(reinterpret_cast<uint32_t*>(amax_row + bt), rm << 16);
            }
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gu_act_q4_soa_fp8_wmma128_bf16_k(
    const uint8_t* __restrict__ Wg_q4,
    const uint8_t* __restrict__ Wu_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    uint16_t* __restrict__ act_bf16,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n_ff + 63) >> 6;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 64, blk_b0 = tb * 128;
    if (blk_n0 >= n_ff || blk_b0 >= B) return;

    __shared__ uint4 sm_x[2][128][4];
    __shared__ uint4 sm_w[2][128][4];

    int lr = tid >> 1, wb = tid & 1, c2 = wb << 1;
    int bg = blk_b0 + lr, ng = blk_n0 + (lr & 63);
    bool bg_ok = (bg < B), ng_ok = (ng < n_ff);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + wb * 32) : X_fp8;
    const uint8_t* w_src = (lr < 64) ? Wg_q4 : Wu_q4;
    const uint8_t* wr_base = ng_ok ? (w_src + (size_t)ng * rbytes) : w_src;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
            xv0 = xp[0]; xv1 = xp[1];
        }
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(xv0.x, xv0.y, xv1.x, xv1.y);
        sm_x[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(xv0.z, xv0.w, xv1.z, xv1.w);
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            uint32_t l0 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds);
            uint32_t l1 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds);
            uint32_t l2 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds);
            uint32_t l3 = (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds);
            uint32_t h0 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds);
            uint32_t h1 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds);
            uint32_t h2 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds);
            uint32_t h3 = (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds);
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(l0, l1, h0, h1);
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(l2, l3, h2, h3);
        } else {
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 0)] = make_uint4(0u, 0u, 0u, 0u);
            sm_w[buf][lr][rocm_lds_swz4_b128(lr, c2 + 1)] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    wmma_f8_v ag00 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag01 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v ag10 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag11 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au00 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au01 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au10 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au11 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    int xm0 = wm * 32 + col, xm1 = xm0 + 16;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int un0 = wn0 + 64, un1 = wn1 + 64;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;
    bool w_act0 = (blk_b0 + wm * 32 < B);
    bool w_act1 = (blk_b0 + wm * 32 + 16 < B);

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        if (w_act0) {
            uint4 x0q = sm_x[cur][xm0][rocm_lds_swz4_b128(xm0, half)];
            uint4 x1q = sm_x[cur][xm1][rocm_lds_swz4_b128(xm1, half)];
            uint4 g0q = sm_w[cur][wn0][rocm_lds_swz4_b128(wn0, half)];
            uint4 g1q = sm_w[cur][wn1][rocm_lds_swz4_b128(wn1, half)];
            uint4 u0q = sm_w[cur][un0][rocm_lds_swz4_b128(un0, half)];
            uint4 u1q = sm_w[cur][un1][rocm_lds_swz4_b128(un1, half)];
            uint4 x0n = sm_x[cur][xm0][rocm_lds_swz4_b128(xm0, 2 + half)];
            uint4 x1n = sm_x[cur][xm1][rocm_lds_swz4_b128(xm1, 2 + half)];
            uint4 g0n = sm_w[cur][wn0][rocm_lds_swz4_b128(wn0, 2 + half)];
            uint4 g1n = sm_w[cur][wn1][rocm_lds_swz4_b128(wn1, 2 + half)];
            uint4 u0n = sm_w[cur][un0][rocm_lds_swz4_b128(un0, 2 + half)];
            uint4 u1n = sm_w[cur][un1][rocm_lds_swz4_b128(un1, 2 + half)];
            wmma_i2_v ax0 = {(int32_t)x0q.x, (int32_t)x0q.y}, ax1 = {(int32_t)x1q.x, (int32_t)x1q.y};
            wmma_i2_v bg0 = {(int32_t)g0q.x, (int32_t)g0q.y}, bg1 = {(int32_t)g1q.x, (int32_t)g1q.y};
            wmma_i2_v bu0 = {(int32_t)u0q.x, (int32_t)u0q.y}, bu1 = {(int32_t)u1q.x, (int32_t)u1q.y};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            if (w_act1) ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            if (w_act1) ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            if (w_act1) au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            if (w_act1) au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
            ax0 = {(int32_t)x0q.z, (int32_t)x0q.w}; ax1 = {(int32_t)x1q.z, (int32_t)x1q.w};
            bg0 = {(int32_t)g0q.z, (int32_t)g0q.w}; bg1 = {(int32_t)g1q.z, (int32_t)g1q.w};
            bu0 = {(int32_t)u0q.z, (int32_t)u0q.w}; bu1 = {(int32_t)u1q.z, (int32_t)u1q.w};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            if (w_act1) ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            if (w_act1) ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            if (w_act1) au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            if (w_act1) au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
            ax0 = {(int32_t)x0n.x, (int32_t)x0n.y}; ax1 = {(int32_t)x1n.x, (int32_t)x1n.y};
            bg0 = {(int32_t)g0n.x, (int32_t)g0n.y}; bg1 = {(int32_t)g1n.x, (int32_t)g1n.y};
            bu0 = {(int32_t)u0n.x, (int32_t)u0n.y}; bu1 = {(int32_t)u1n.x, (int32_t)u1n.y};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            if (w_act1) ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            if (w_act1) ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            if (w_act1) au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            if (w_act1) au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
            ax0 = {(int32_t)x0n.z, (int32_t)x0n.w}; ax1 = {(int32_t)x1n.z, (int32_t)x1n.w};
            bg0 = {(int32_t)g0n.z, (int32_t)g0n.w}; bg1 = {(int32_t)g1n.z, (int32_t)g1n.w};
            bu0 = {(int32_t)u0n.z, (int32_t)u0n.w}; bu1 = {(int32_t)u1n.z, (int32_t)u1n.w};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            if (w_act1) ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            if (w_act1) ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            if (w_act1) au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            if (w_act1) au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }

    int rn0 = blk_n0 + wn0, rn1 = blk_n0 + wn1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt0 = blk_b0 + lm0 + i;
        if (bt0 < B) {
            float sc = sx[bt0] * (1.0f / 256.0f);
            uint16_t* yr = act_bf16 + (size_t)bt0 * n_ff;
            if (rn0 < n_ff) yr[rn0] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag00[i] * sc, au00[i] * sc, act_kind));
            if (rn1 < n_ff) yr[rn1] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag01[i] * sc, au01[i] * sc, act_kind));
        }
        int bt1 = blk_b0 + lm1 + i;
        if (bt1 < B) {
            float sc = sx[bt1] * (1.0f / 256.0f);
            uint16_t* yr = act_bf16 + (size_t)bt1 * n_ff;
            if (rn0 < n_ff) yr[rn0] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag10[i] * sc, au10[i] * sc, act_kind));
            if (rn1 < n_ff) yr[rn1] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag11[i] * sc, au11[i] * sc, act_kind));
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gu_act_q4_soa_fp8_wmma64_q8_k(
    const uint8_t* __restrict__ Wg_q4,
    const uint8_t* __restrict__ Wu_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    q8_1_blk_w8* __restrict__ act_q8,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tn = blockIdx.x;
    int blk_n0 = tn * 64;
    if (blk_n0 >= n_ff) return;

    __shared__ __align__(16) union {
        struct {
            uint2 x[2][64][8];
            uint2 w[2][128][8];
        } k;
        float act[64][65];
    } sm;

    int xr = tid >> 2, xc = (tid & 3) << 1;
    int wr = tid >> 1, wb = tid & 1, wc = wb << 2;
    int bg = xr, ng = blk_n0 + (wr & 63);
    bool bg_ok = (bg < B), ng_ok = (ng < n_ff);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + xc * 8) : X_fp8;
    const uint8_t* w_src = (wr < 64) ? Wg_q4 : Wu_q4;
    const uint8_t* wr_base = ng_ok ? (w_src + (size_t)ng * rbytes) : w_src;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) xv = *reinterpret_cast<const uint4*>(xp_base + k0);
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm.k.x[buf][xr][rocm_lds_swz8(xr, xc + 0)] = make_uint2(xv.x, xv.y);
        sm.k.x[buf][xr][rocm_lds_swz8(xr, xc + 1)] = make_uint2(xv.z, xv.w);
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            sm.k.w[buf][wr][rocm_lds_swz8(wr, wc + 0)] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds));
            sm.k.w[buf][wr][rocm_lds_swz8(wr, wc + 1)] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds));
            sm.k.w[buf][wr][rocm_lds_swz8(wr, wc + 2)] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds));
            sm.k.w[buf][wr][rocm_lds_swz8(wr, wc + 3)] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds));
        } else {
            sm.k.w[buf][wr][rocm_lds_swz8(wr, wc + 0)] = make_uint2(0u, 0u);
            sm.k.w[buf][wr][rocm_lds_swz8(wr, wc + 1)] = make_uint2(0u, 0u);
            sm.k.w[buf][wr][rocm_lds_swz8(wr, wc + 2)] = make_uint2(0u, 0u);
            sm.k.w[buf][wr][rocm_lds_swz8(wr, wc + 3)] = make_uint2(0u, 0u);
        }
    };

    wmma_f8_v ag0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    int xm = wm * 16 + col;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int un0 = wn0 + 64, un1 = wn1 + 64;
    int lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        uint2 xu = sm.k.x[cur][xm][rocm_lds_swz8(xm, half)];
        uint2 g0u = sm.k.w[cur][wn0][rocm_lds_swz8(wn0, half)];
        uint2 g1u = sm.k.w[cur][wn1][rocm_lds_swz8(wn1, half)];
        uint2 u0u = sm.k.w[cur][un0][rocm_lds_swz8(un0, half)];
        uint2 u1u = sm.k.w[cur][un1][rocm_lds_swz8(un1, half)];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wmma_i2_v ax = {(int32_t)xu.x, (int32_t)xu.y};
            wmma_i2_v bg0 = {(int32_t)g0u.x, (int32_t)g0u.y};
            wmma_i2_v bg1 = {(int32_t)g1u.x, (int32_t)g1u.y};
            wmma_i2_v bu0 = {(int32_t)u0u.x, (int32_t)u0u.y};
            wmma_i2_v bu1 = {(int32_t)u1u.x, (int32_t)u1u.y};
            if (ks < 3) {
                int ko = (ks + 1) * 2 + half;
                xu = sm.k.x[cur][xm][rocm_lds_swz8(xm, ko)];
                g0u = sm.k.w[cur][wn0][rocm_lds_swz8(wn0, ko)];
                g1u = sm.k.w[cur][wn1][rocm_lds_swz8(wn1, ko)];
                u0u = sm.k.w[cur][un0][rocm_lds_swz8(un0, ko)];
                u1u = sm.k.w[cur][un1][rocm_lds_swz8(un1, ko)];
            }
            ag0 = rad_wmma_f32_16x16x16_fp8(ax, bg0, ag0);
            ag1 = rad_wmma_f32_16x16x16_fp8(ax, bg1, ag1);
            au0 = rad_wmma_f32_16x16x16_fp8(ax, bu0, au0);
            au1 = rad_wmma_f32_16x16x16_fp8(ax, bu1, au1);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = lm + i;
        float sc = (bt < B) ? (sx[bt] * (1.0f / 256.0f)) : 0.0f;
        sm.act[bt][wn0] = rocm_ffn_act_mul(ag0[i] * sc, au0[i] * sc, act_kind);
        sm.act[bt][wn1] = rocm_ffn_act_mul(ag1[i] * sc, au1[i] * sc, act_kind);
    }
    __syncthreads();

    int ff_nblk = n_ff >> 5;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        int bt = warp + p * 8;
        if (bt < B) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float v = sm.act[bt][sub * 32 + lane];
                float amax = fabsf(v);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
                float d = amax * (1.0f / 127.0f);
                float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int qi = max(-127, min(127, __float2int_rn(v * inv)));
                int qsum = qi;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor(qsum, off, 32);
                int q1 = __shfl_down(qi, 1, 32);
                int q2 = __shfl_down(qi, 2, 32);
                int q3 = __shfl_down(qi, 3, 32);
                q8_1_blk_w8* dst = act_q8 + (size_t)bt * ff_nblk + (size_t)(tn * 2 + sub);
                if (lane == 0) {
                    dst->d = d;
                    dst->s = qsum;
                }
                if ((lane & 3) == 0) {
                    reinterpret_cast<int32_t*>(dst->q)[lane >> 2] = rocm_pack4_i8_w8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
                }
            }
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gemm_q4_soa_fp8_wmma192x64_k(
    const uint8_t* __restrict__ W_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int blk_n0 = blockIdx.x * 64;
    if (blk_n0 >= n) return;

    __shared__ uint4 sm_x[2][192][4];
    __shared__ uint4 sm_w[2][64][4];

    int xr0 = tid >> 1, xb = tid & 1, xc2 = xb << 1;
    int xr1 = xr0 + 128;
    bool bx0 = (xr0 < B), bx1 = (xr1 < B);
    int wr = tid >> 2, wb = (tid >> 1) & 1, wh = tid & 1, wc2 = wb << 1;
    int ng = blk_n0 + wr;
    bool ng_ok = (ng < n);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp0 = bx0 ? (X_fp8 + (size_t)xr0 * k + xb * 32) : X_fp8;
    const uint8_t* xp1 = bx1 ? (X_fp8 + (size_t)xr1 * k + xb * 32) : X_fp8;
    const uint8_t* wr_base = ng_ok ? (W_q4 + (size_t)ng * rbytes) : W_q4;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 xv2 = make_uint4(0u, 0u, 0u, 0u), xv3 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);

    auto prefetch_g = [&](int k0) {
        if (bx0) {
            const uint4* p0 = reinterpret_cast<const uint4*>(xp0 + k0);
            xv0 = p0[0]; xv1 = p0[1];
        }
        if (bx1) {
            const uint4* p1 = reinterpret_cast<const uint4*>(xp1 + k0);
            xv2 = p1[0]; xv3 = p1[1];
        }
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][xr0][rocm_lds_swz4_b128(xr0, xc2 + 0)] = make_uint4(xv0.x, xv0.y, xv1.x, xv1.y);
        sm_x[buf][xr0][rocm_lds_swz4_b128(xr0, xc2 + 1)] = make_uint4(xv0.z, xv0.w, xv1.z, xv1.w);
        if (xr1 < 192) {
            sm_x[buf][xr1][rocm_lds_swz4_b128(xr1, xc2 + 0)] = make_uint4(xv2.x, xv2.y, xv3.x, xv3.y);
            sm_x[buf][xr1][rocm_lds_swz4_b128(xr1, xc2 + 1)] = make_uint4(xv2.z, xv2.w, xv3.z, xv3.w);
        }
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            if (wh == 0) {
                sm_w[buf][wr][rocm_lds_swz4_b128(wr, wc2 + 0)] = make_uint4(
                    (uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds),
                    (uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds));
            } else {
                sm_w[buf][wr][rocm_lds_swz4_b128(wr, wc2 + 1)] = make_uint4(
                    (uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds),
                    (uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds));
            }
        } else {
            sm_w[buf][wr][rocm_lds_swz4_b128(wr, wc2 + wh)] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    wmma_f8_v a00 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, a01 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v a10 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, a11 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v a20 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, a21 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    int xm0 = wm * 48 + col, xm1 = xm0 + 16, xm2 = xm0 + 32;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int slot = kh * 2 + half;
            uint4 x0q = sm_x[cur][xm0][rocm_lds_swz4_b128(xm0, slot)];
            uint4 x1q = sm_x[cur][xm1][rocm_lds_swz4_b128(xm1, slot)];
            uint4 x2q = sm_x[cur][xm2][rocm_lds_swz4_b128(xm2, slot)];
            uint4 w0q = sm_w[cur][wn0][rocm_lds_swz4_b128(wn0, slot)];
            uint4 w1q = sm_w[cur][wn1][rocm_lds_swz4_b128(wn1, slot)];
            wmma_i2_v ax0 = {(int32_t)x0q.x, (int32_t)x0q.y}, ax1 = {(int32_t)x1q.x, (int32_t)x1q.y}, ax2 = {(int32_t)x2q.x, (int32_t)x2q.y};
            wmma_i2_v bw0 = {(int32_t)w0q.x, (int32_t)w0q.y}, bw1 = {(int32_t)w1q.x, (int32_t)w1q.y};
            a00 = rad_wmma_f32_16x16x16_fp8(ax0, bw0, a00); a01 = rad_wmma_f32_16x16x16_fp8(ax0, bw1, a01);
            a10 = rad_wmma_f32_16x16x16_fp8(ax1, bw0, a10); a11 = rad_wmma_f32_16x16x16_fp8(ax1, bw1, a11);
            a20 = rad_wmma_f32_16x16x16_fp8(ax2, bw0, a20); a21 = rad_wmma_f32_16x16x16_fp8(ax2, bw1, a21);
            ax0 = {(int32_t)x0q.z, (int32_t)x0q.w}; ax1 = {(int32_t)x1q.z, (int32_t)x1q.w}; ax2 = {(int32_t)x2q.z, (int32_t)x2q.w};
            bw0 = {(int32_t)w0q.z, (int32_t)w0q.w}; bw1 = {(int32_t)w1q.z, (int32_t)w1q.w};
            a00 = rad_wmma_f32_16x16x16_fp8(ax0, bw0, a00); a01 = rad_wmma_f32_16x16x16_fp8(ax0, bw1, a01);
            a10 = rad_wmma_f32_16x16x16_fp8(ax1, bw0, a10); a11 = rad_wmma_f32_16x16x16_fp8(ax1, bw1, a11);
            a20 = rad_wmma_f32_16x16x16_fp8(ax2, bw0, a20); a21 = rad_wmma_f32_16x16x16_fp8(ax2, bw1, a21);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }

    int rn0 = blk_n0 + wn0, rn1 = blk_n0 + wn1;
    int lm0 = wm * 48 + half * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt0 = lm0 + i;
        if (bt0 < B) {
            float sc = sx[bt0] * (1.0f / 256.0f);
            float* yr = Y + (size_t)bt0 * n;
            if (rn0 < n) yr[rn0] = a00[i] * sc;
            if (rn1 < n) yr[rn1] = a01[i] * sc;
        }
        int bt1 = lm0 + 16 + i;
        if (bt1 < B) {
            float sc = sx[bt1] * (1.0f / 256.0f);
            float* yr = Y + (size_t)bt1 * n;
            if (rn0 < n) yr[rn0] = a10[i] * sc;
            if (rn1 < n) yr[rn1] = a11[i] * sc;
        }
        int bt2 = lm0 + 32 + i;
        if (bt2 < B) {
            float sc = sx[bt2] * (1.0f / 256.0f);
            float* yr = Y + (size_t)bt2 * n;
            if (rn0 < n) yr[rn0] = a20[i] * sc;
            if (rn1 < n) yr[rn1] = a21[i] * sc;
        }
    }
}

__launch_bounds__(256, 2)
__global__ void rocm_gu_act_q4_soa_fp8_wmma192x32_bf16_k(
    const uint8_t* __restrict__ Wg_q4,
    const uint8_t* __restrict__ Wu_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    uint16_t* __restrict__ act_bf16,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int blk_n0 = blockIdx.x * 32;
    if (blk_n0 >= n_ff) return;

    __shared__ uint4 sm_x[2][192][4];
    __shared__ uint4 sm_w[2][64][4];

    int xr0 = tid >> 1, xb = tid & 1, xc2 = xb << 1;
    int xr1 = xr0 + 128;
    bool bx0 = (xr0 < B), bx1 = (xr1 < B);
    int wr = tid >> 2, wb = (tid >> 1) & 1, wh = tid & 1, wc2 = wb << 1;
    int ng = blk_n0 + (wr & 31);
    bool ng_ok = (ng < n_ff);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp0 = bx0 ? (X_fp8 + (size_t)xr0 * k + xb * 32) : X_fp8;
    const uint8_t* xp1 = bx1 ? (X_fp8 + (size_t)xr1 * k + xb * 32) : X_fp8;
    const uint8_t* w_src = (wr < 32) ? Wg_q4 : Wu_q4;
    const uint8_t* wr_base = ng_ok ? (w_src + (size_t)ng * rbytes) : w_src;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 xv2 = make_uint4(0u, 0u, 0u, 0u), xv3 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);

    auto prefetch_g = [&](int k0) {
        if (bx0) {
            const uint4* p0 = reinterpret_cast<const uint4*>(xp0 + k0);
            xv0 = p0[0]; xv1 = p0[1];
        }
        if (bx1) {
            const uint4* p1 = reinterpret_cast<const uint4*>(xp1 + k0);
            xv2 = p1[0]; xv3 = p1[1];
        }
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][xr0][rocm_lds_swz4_b128(xr0, xc2 + 0)] = make_uint4(xv0.x, xv0.y, xv1.x, xv1.y);
        sm_x[buf][xr0][rocm_lds_swz4_b128(xr0, xc2 + 1)] = make_uint4(xv0.z, xv0.w, xv1.z, xv1.w);
        if (xr1 < 192) {
            sm_x[buf][xr1][rocm_lds_swz4_b128(xr1, xc2 + 0)] = make_uint4(xv2.x, xv2.y, xv3.x, xv3.y);
            sm_x[buf][xr1][rocm_lds_swz4_b128(xr1, xc2 + 1)] = make_uint4(xv2.z, xv2.w, xv3.z, xv3.w);
        }
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            if (wh == 0) {
                sm_w[buf][wr][rocm_lds_swz4_b128(wr, wc2 + 0)] = make_uint4(
                    (uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds),
                    (uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds));
            } else {
                sm_w[buf][wr][rocm_lds_swz4_b128(wr, wc2 + 1)] = make_uint4(
                    (uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds),
                    (uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds));
            }
        } else {
            sm_w[buf][wr][rocm_lds_swz4_b128(wr, wc2 + wh)] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    wmma_f8_v ag0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v ag1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v ag2 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au2 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    int xm0 = wm * 48 + col, xm1 = xm0 + 16, xm2 = xm0 + 32;
    int wn0 = wn * 16 + col, un0 = wn0 + 32;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int slot = kh * 2 + half;
            uint4 x0q = sm_x[cur][xm0][rocm_lds_swz4_b128(xm0, slot)];
            uint4 x1q = sm_x[cur][xm1][rocm_lds_swz4_b128(xm1, slot)];
            uint4 x2q = sm_x[cur][xm2][rocm_lds_swz4_b128(xm2, slot)];
            uint4 g0q = sm_w[cur][wn0][rocm_lds_swz4_b128(wn0, slot)];
            uint4 u0q = sm_w[cur][un0][rocm_lds_swz4_b128(un0, slot)];
            wmma_i2_v ax0 = {(int32_t)x0q.x, (int32_t)x0q.y}, ax1 = {(int32_t)x1q.x, (int32_t)x1q.y}, ax2 = {(int32_t)x2q.x, (int32_t)x2q.y};
            wmma_i2_v bg0 = {(int32_t)g0q.x, (int32_t)g0q.y}, bu0 = {(int32_t)u0q.x, (int32_t)u0q.y};
            ag0 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag0); au0 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au0);
            ag1 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag1); au1 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au1);
            ag2 = rad_wmma_f32_16x16x16_fp8(ax2, bg0, ag2); au2 = rad_wmma_f32_16x16x16_fp8(ax2, bu0, au2);
            ax0 = {(int32_t)x0q.z, (int32_t)x0q.w}; ax1 = {(int32_t)x1q.z, (int32_t)x1q.w}; ax2 = {(int32_t)x2q.z, (int32_t)x2q.w};
            bg0 = {(int32_t)g0q.z, (int32_t)g0q.w}; bu0 = {(int32_t)u0q.z, (int32_t)u0q.w};
            ag0 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag0); au0 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au0);
            ag1 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag1); au1 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au1);
            ag2 = rad_wmma_f32_16x16x16_fp8(ax2, bg0, ag2); au2 = rad_wmma_f32_16x16x16_fp8(ax2, bu0, au2);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }

    int rn = blk_n0 + wn0;
    if (rn < n_ff) {
        int lm0 = wm * 48 + half * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt0 = lm0 + i;
            if (bt0 < B) {
                float sc = sx[bt0] * (1.0f / 256.0f);
                act_bf16[(size_t)bt0 * n_ff + rn] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag0[i] * sc, au0[i] * sc, act_kind));
            }
            int bt1 = lm0 + 16 + i;
            if (bt1 < B) {
                float sc = sx[bt1] * (1.0f / 256.0f);
                act_bf16[(size_t)bt1 * n_ff + rn] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag1[i] * sc, au1[i] * sc, act_kind));
            }
            int bt2 = lm0 + 32 + i;
            if (bt2 < B) {
                float sc = sx[bt2] * (1.0f / 256.0f);
                act_bf16[(size_t)bt2 * n_ff + rn] = rocm_f32_to_bf16_rn(rocm_ffn_act_mul(ag2[i] * sc, au2[i] * sc, act_kind));
            }
        }
    }
}

static bool rocm_is_capturing(hipStream_t s);

static int rocm_q4_scratch_fp8_min_b(int n) {
    static int mb_env = -2;
    if (mb_env == -2) {
        const char* ev = getenv("RAD_Q4_SCRATCH_FP8_MIN_B");
        mb_env = (ev && ev[0]) ? atoi(ev) : -1;
    }
    if (mb_env >= 0) return mb_env;
    return (n >= 2048) ? 384 : 768;
}

static int rocm_fp8_128x256_enabled() {
    static int en = -1;
    if (en < 0) {
        const char* ev = getenv("RAD_FP8_128X256");
        en = (ev && ev[0] == '0') ? 0 : 1;
    }
    return en;
}

static int rocm_otf_128x256_enabled() {
    static int en = -1;
    if (en < 0) {
        const char* ev = getenv("RAD_OTF_128X256");
        en = (ev && ev[0] == '1') ? 1 : 0;
    }
    return en;
}

static int rocm_bm192_enabled() {
    static int en = -1;
    if (en < 0) {
        const char* ev = getenv("RAD_BM192");
        en = (ev && ev[0] == '0') ? 0 : 1;
    }
    return en;
}

static void rocm_gemm_q4_otf_fp8_launch(
    hipStream_t s, const uint8_t* W, const uint8_t* X_fp8, const float* sx, float* Y, int n, int k, int B)
{
    if (B <= 32 || (n <= 512 && B < 64) || (n <= 256 && B <= 256)) {
        rocm_gemm_q4_soa_fp8_wmma32x64_k<<<dim3((n + 63) / 64, (B + 31) / 32), dim3(256), 0, s>>>(W, X_fp8, sx, Y, n, k, B);
        return;
    }
    if (B > 128 && B <= 192 && n >= 2048 && (k & 63) == 0 && rocm_bm192_enabled()) {
        rocm_gemm_q4_soa_fp8_wmma192x64_k<<<dim3((n + 63) / 64, 1), dim3(256), 0, s>>>(W, X_fp8, sx, Y, n, k, B);
        return;
    }
    if (B > 128 && B <= 192 && n < 2048 && rocm_bm192_enabled()) {
        rocm_gemm_q4_soa_fp8_wmma64x64_k<<<dim3((n + 63) / 64, (B + 63) / 64), dim3(256), 0, s>>>(W, X_fp8, sx, Y, n, k, B);
        return;
    }
    if (n < 512 || (n == 512 && B < 1024) || (B <= 128 && ((n + 127) / 128) * ((B + 127) / 128) < 48)) {
        rocm_gemm_q4_soa_fp8_wmma64x64_k<<<dim3((n + 63) / 64, (B + 63) / 64), dim3(256), 0, s>>>(W, X_fp8, sx, Y, n, k, B);
        return;
    }
    if (rocm_fp8_128x256_enabled() && rocm_otf_128x256_enabled() && n >= 2048 && B >= 384 && (k & 63) == 0 && ((n + 255) / 256) * ((B + 127) / 128) >= 64) {
        rocm_gemm_q4_soa_fp8_wmma128x256_k<<<dim3((n + 255) / 256, (B + 127) / 128), dim3(256), 0, s>>>(W, X_fp8, sx, Y, n, k, B);
        return;
    }
    int sb = rocm_q4_scratch_fp8_min_b(n);
    if (sb > 0 && B >= sb && n >= 1024 && (k & 63) == 0 && !rocm_is_capturing(s) && rocm_ensure_tmp_wi8((size_t)n * (size_t)k)) {
        uint8_t* wf = reinterpret_cast<uint8_t*>(g_rocm_tmp_wi8);
        rocm_dequant_q4_soa_to_fp8_const_k<<<dim3((n + 3) / 4, 1), dim3(256), 0, s>>>(W, wf, n, k);
        if (rocm_fp8_128x256_enabled() && n >= 2048 && B >= 512 && ((n + 255) / 256) * ((B + 127) / 128) >= 64) {
            rocm_gemm_fp8_wmma128x256_const_k<<<dim3((n + 255) / 256, (B + 127) / 128), dim3(256), 0, s>>>(wf, X_fp8, sx, Y, n, k, B);
        } else {
            rocm_gemm_fp8_wmma128_const_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(wf, X_fp8, sx, Y, n, k, B);
        }
        return;
    }
    rocm_gemm_q4_soa_fp8_wmma128_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(W, X_fp8, sx, Y, n, k, B);
}

__launch_bounds__(256)
__global__ void rocm_gemm_q4_soa_fp8_wmma128_g64_k(
    const uint8_t* __restrict__ W_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx_g64,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n + 127) >> 7;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][128][9];
    __shared__ uint2 sm_w[2][128][9];
    __shared__ float sm_sx[2][128];

    int lr = tid >> 1, wb = tid & 1, c4 = wb << 2;
    int bg = blk_b0 + lr, ng = blk_n0 + lr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    int nblk = k >> 5;
    int n_grp = k >> 6;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + c4 * 8) : X_fp8;
    const uint8_t* wr_base = ng_ok ? (W_q4 + (size_t)ng * rbytes) : W_q4;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);
    float sx_v = 0.0f;

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
            xv0 = xp[0]; xv1 = xp[1];
            if (wb == 0) sx_v = sx_g64[(size_t)bg * n_grp + (k0 >> 6)];
        }
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][lr][c4 + 0] = make_uint2(xv0.x, xv0.y);
        sm_x[buf][lr][c4 + 1] = make_uint2(xv0.z, xv0.w);
        sm_x[buf][lr][c4 + 2] = make_uint2(xv1.x, xv1.y);
        sm_x[buf][lr][c4 + 3] = make_uint2(xv1.z, xv1.w);
        if (wb == 0) sm_sx[buf][lr] = bg_ok ? sx_v : 0.0f;
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            sm_w[buf][lr][c4 + 0] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds));
            sm_w[buf][lr][c4 + 1] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds));
            sm_w[buf][lr][c4 + 2] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds));
            sm_w[buf][lr][c4 + 3] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds));
        } else {
            sm_w[buf][lr][c4 + 0] = make_uint2(0u, 0u);
            sm_w[buf][lr][c4 + 1] = make_uint2(0u, 0u);
            sm_w[buf][lr][c4 + 2] = make_uint2(0u, 0u);
            sm_w[buf][lr][c4 + 3] = make_uint2(0u, 0u);
        }
    };

    float acc0[4][8], acc1[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc0[j][i] = 0.f; acc1[j][i] = 0.f; }
    }
    int xm0 = wm * 32 + col, xm1 = xm0 + 16, wn0 = wn * 64 + col;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        float s0[8], s1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] = sm_sx[cur][lm0 + i]; s1[i] = sm_sx[cur][lm1 + i]; }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            wmma_f8_v c0a = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, c1a = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            wmma_f8_v c0b = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, c1b = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            int j0 = p * 2;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = ks * 2 + half;
                uint2 x0u = sm_x[cur][xm0][ko], x1u = sm_x[cur][xm1][ko];
                uint2 w0u = sm_w[cur][wn0 + j0 * 16][ko], w1u = sm_w[cur][wn0 + (j0 + 1) * 16][ko];
                wmma_i2_v ax0 = {(int32_t)x0u.x, (int32_t)x0u.y}, ax1 = {(int32_t)x1u.x, (int32_t)x1u.y};
                wmma_i2_v bw0 = {(int32_t)w0u.x, (int32_t)w0u.y}, bw1 = {(int32_t)w1u.x, (int32_t)w1u.y};
                c0a = rad_wmma_f32_16x16x16_fp8(ax0, bw0, c0a);
                c1a = rad_wmma_f32_16x16x16_fp8(ax1, bw0, c1a);
                c0b = rad_wmma_f32_16x16x16_fp8(ax0, bw1, c0b);
                c1b = rad_wmma_f32_16x16x16_fp8(ax1, bw1, c1b);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[j0 + 0][i] = fmaf(c0a[i], s0[i], acc0[j0 + 0][i]);
                acc1[j0 + 0][i] = fmaf(c1a[i], s1[i], acc1[j0 + 0][i]);
                acc0[j0 + 1][i] = fmaf(c0b[i], s0[i], acc0[j0 + 1][i]);
                acc1[j0 + 1][i] = fmaf(c1b[i], s1[i], acc1[j0 + 1][i]);
            }
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    const float inv256 = 1.0f / 256.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm0 + i;
        if (bt < B) {
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc0[j][i] * inv256;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm1 + i;
        if (bt < B) {
            float* yr = Y + (size_t)bt * n;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn0 + j * 16;
                if (rn < n) yr[rn] = acc1[j][i] * inv256;
            }
        }
    }
}

__launch_bounds__(256, 3)
__global__ void rocm_gemm_q4_soa_fp8_wmma64x64_g64_k(
    const uint8_t* __restrict__ W_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx_g64,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int blk_n0 = blockIdx.x * 64, blk_b0 = blockIdx.y * 64;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][64][9];
    __shared__ uint2 sm_w[2][64][9];
    __shared__ float sm_sx[2][64];

    int r = tid >> 2, c2 = (tid & 3) << 1;
    int wb = (tid >> 1) & 1, wh = tid & 1;
    int bg = blk_b0 + r, ng = blk_n0 + r;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    int nblk = k >> 5;
    int n_grp = k >> 6;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + c2 * 8) : X_fp8;
    const uint8_t* wr_base = ng_ok ? (W_q4 + (size_t)ng * rbytes) : W_q4;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);
    float sx_v = 0.0f;

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            xv = *reinterpret_cast<const uint4*>(xp_base + k0);
            if (c2 == 0) sx_v = sx_g64[(size_t)bg * n_grp + (k0 >> 6)];
        }
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][r][c2 + 0] = make_uint2(xv.x, xv.y);
        sm_x[buf][r][c2 + 1] = make_uint2(xv.z, xv.w);
        if (c2 == 0) sm_sx[buf][r] = bg_ok ? sx_v : 0.0f;
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            if (wh == 0) {
                sm_w[buf][r][c2 + 0] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds));
                sm_w[buf][r][c2 + 1] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds));
            } else {
                sm_w[buf][r][c2 + 0] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds));
                sm_w[buf][r][c2 + 1] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds));
            }
        } else {
            sm_w[buf][r][c2 + 0] = make_uint2(0u, 0u);
            sm_w[buf][r][c2 + 1] = make_uint2(0u, 0u);
        }
    };

    float acc0[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float acc1[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    int xm = wm * 16 + col, wn0 = wn * 32 + col, wn1 = wn0 + 16, lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        wmma_f8_v c0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f8_v c1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 2 + half;
            uint2 xu = sm_x[cur][xm][ko], w0u = sm_w[cur][wn0][ko], w1u = sm_w[cur][wn1][ko];
            wmma_i2_v ax = {(int32_t)xu.x, (int32_t)xu.y};
            c0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w0u.x, (int32_t)w0u.y}, c0);
            c1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w1u.x, (int32_t)w1u.y}, c1);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sxv = sm_sx[cur][lm + i];
            acc0[i] = fmaf(c0[i], sxv, acc0[i]);
            acc1[i] = fmaf(c1[i], sxv, acc1[i]);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    int rn0 = blk_n0 + wn0, rn1 = blk_n0 + wn1;
    const float inv256 = 1.0f / 256.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm + i;
        if (bt < B) {
            float* yr = Y + (size_t)bt * n;
            if (rn0 < n) yr[rn0] = acc0[i] * inv256;
            if (rn1 < n) yr[rn1] = acc1[i] * inv256;
        }
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_gemm_q4_soa_fp8_wmma32x64_g64_k(
    const uint8_t* __restrict__ W_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx_g64,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int blk_n0 = blockIdx.x * 64, blk_b0 = blockIdx.y * 32;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][32][9];
    __shared__ uint2 sm_w[2][64][9];
    __shared__ float sm_sx[2][32];

    int xr = tid >> 3, xc = tid & 7;
    int wr = tid >> 2, wc = (tid & 3) << 1, wb = (tid >> 1) & 1, wh = tid & 1;
    int bg = blk_b0 + xr, ng = blk_n0 + wr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    int nblk = k >> 5;
    int n_grp = k >> 6;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + xc * 8) : X_fp8;
    const uint8_t* wr_base = ng_ok ? (W_q4 + (size_t)ng * rbytes) : W_q4;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint2 xv = make_uint2(0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);
    float sx_v = 0.0f;

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            xv = *reinterpret_cast<const uint2*>(xp_base + k0);
            if (xc == 0) sx_v = sx_g64[(size_t)bg * n_grp + (k0 >> 6)];
        }
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][xr][xc] = xv;
        if (xc == 0) sm_sx[buf][xr] = bg_ok ? sx_v : 0.0f;
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            if (wh == 0) {
                sm_w[buf][wr][wc + 0] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds));
                sm_w[buf][wr][wc + 1] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds));
            } else {
                sm_w[buf][wr][wc + 0] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds));
                sm_w[buf][wr][wc + 1] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds));
            }
        } else {
            sm_w[buf][wr][wc + 0] = make_uint2(0u, 0u);
            sm_w[buf][wr][wc + 1] = make_uint2(0u, 0u);
        }
    };

    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    int xm = wm * 16 + col, wn0 = wn * 16 + col, lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
        wmma_f8_v c = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 2 + half;
            uint2 xu = sm_x[cur][xm][ko], wu = sm_w[cur][wn0][ko];
            c = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)xu.x, (int32_t)xu.y}, wmma_i2_v{(int32_t)wu.x, (int32_t)wu.y}, c);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(c[i], sm_sx[cur][lm + i], acc[i]);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    int rn = blk_n0 + wn0;
    if (rn < n) {
        const float inv256 = 1.0f / 256.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm + i;
            if (bt < B) Y[(size_t)bt * n + rn] = acc[i] * inv256;
        }
    }
}

static void rocm_gemm_q4_otf_fp8_g64_launch(
    hipStream_t s, const uint8_t* W, const uint8_t* X_fp8, const float* sx_g64, float* Y, int n, int k, int B)
{
    if (B <= 32 || (n <= 512 && B < 64) || (n <= 256 && B <= 256)) {
        rocm_gemm_q4_soa_fp8_wmma32x64_g64_k<<<dim3((n + 63) / 64, (B + 31) / 32), dim3(256), 0, s>>>(W, X_fp8, sx_g64, Y, n, k, B);
        return;
    }
    if (n < 512 || (n == 512 && B < 1024) || (B <= 128 && ((n + 127) / 128) * ((B + 127) / 128) < 48)) {
        rocm_gemm_q4_soa_fp8_wmma64x64_g64_k<<<dim3((n + 63) / 64, (B + 63) / 64), dim3(256), 0, s>>>(W, X_fp8, sx_g64, Y, n, k, B);
        return;
    }
    int sb = rocm_q4_scratch_fp8_min_b(n);
    if (sb > 0 && B >= sb && n >= 1024 && (k & 63) == 0 && !rocm_is_capturing(s) && rocm_ensure_tmp_wi8((size_t)n * (size_t)k)) {
        uint8_t* wf = reinterpret_cast<uint8_t*>(g_rocm_tmp_wi8);
        rocm_dequant_q4_soa_to_fp8_const_k<<<dim3((n + 3) / 4, 1), dim3(256), 0, s>>>(W, wf, n, k);
        rocm_gemm_fp8_wmma128_const_g64_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(wf, X_fp8, sx_g64, Y, n, k, B);
        return;
    }
    rocm_gemm_q4_soa_fp8_wmma128_g64_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(W, X_fp8, sx_g64, Y, n, k, B);
}

__launch_bounds__(256)
__global__ void rocm_gu_act_q4_soa_fp8_wmma128_fp8out_k(
    const uint8_t* __restrict__ Wg_q4,
    const uint8_t* __restrict__ Wu_q4,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ sx,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sx_g64,
    int n_ff, int k, int B, int act_kind)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int tiles_n = (n_ff + 63) >> 6;
    int tiles_b = (B + 127) >> 7;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 64, blk_b0 = tb * 128;
    if (blk_n0 >= n_ff || blk_b0 >= B) return;

    __shared__ __align__(16) union {
        struct {
            uint2 x[2][128][9];
            uint2 w[2][128][9];
        } k;
        float act[64][65];
    } sm;

    int lr = tid >> 1, wb = tid & 1, c4 = wb << 2;
    int bg = blk_b0 + lr, ng = blk_n0 + (lr & 63);
    bool bg_ok = (bg < B), ng_ok = (ng < n_ff);
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes_w8(nblk);
    const uint8_t* xp_base = bg_ok ? (X_fp8 + (size_t)bg * k + c4 * 8) : X_fp8;
    const uint8_t* w_src = (lr < 64) ? Wg_q4 : Wu_q4;
    const uint8_t* wr_base = ng_ok ? (w_src + (size_t)ng * rbytes) : w_src;
    const uint4* wq_base = reinterpret_cast<const uint4*>(wr_base);
    const __half* wd_base = reinterpret_cast<const __half*>(wr_base + (size_t)nblk * 16u);

    uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wq_v = make_uint4(0u, 0u, 0u, 0u);
    __half wd_v = __float2half(0.0f);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xp_base + k0);
            xv0 = xp[0]; xv1 = xp[1];
        }
        if (ng_ok) {
            int bi = (k0 >> 5) + wb;
            wq_v = wq_base[bi];
            wd_v = wd_base[bi];
        }
    };
    auto commit_lds = [&](int buf) {
        sm.k.x[buf][lr][c4 + 0] = make_uint2(xv0.x, xv0.y);
        sm.k.x[buf][lr][c4 + 1] = make_uint2(xv0.z, xv0.w);
        sm.k.x[buf][lr][c4 + 2] = make_uint2(xv1.x, xv1.y);
        sm.k.x[buf][lr][c4 + 3] = make_uint2(xv1.z, xv1.w);
        if (ng_ok) {
            float ds = rocm_q4_scale_fp8(wd_v);
            sm.k.w[buf][lr][c4 + 0] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.y, ds));
            sm.k.w[buf][lr][c4 + 1] = make_uint2((uint32_t)rocm_q4_lo4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_lo4_to_fp8(wq_v.w, ds));
            sm.k.w[buf][lr][c4 + 2] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.x, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.y, ds));
            sm.k.w[buf][lr][c4 + 3] = make_uint2((uint32_t)rocm_q4_hi4_to_fp8(wq_v.z, ds), (uint32_t)rocm_q4_hi4_to_fp8(wq_v.w, ds));
        } else {
            sm.k.w[buf][lr][c4 + 0] = make_uint2(0u, 0u);
            sm.k.w[buf][lr][c4 + 1] = make_uint2(0u, 0u);
            sm.k.w[buf][lr][c4 + 2] = make_uint2(0u, 0u);
            sm.k.w[buf][lr][c4 + 3] = make_uint2(0u, 0u);
        }
    };

    wmma_f8_v ag00 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag01 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v ag10 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag11 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au00 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au01 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    wmma_f8_v au10 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au11 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    int xm0 = wm * 32 + col, xm1 = xm0 + 16;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int un0 = wn0 + 64, un1 = wn1 + 64;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 64, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 64 < k) prefetch_g(k0 + 64);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 2 + half;
            uint2 x0u = sm.k.x[cur][xm0][ko], x1u = sm.k.x[cur][xm1][ko];
            uint2 g0u = sm.k.w[cur][wn0][ko], g1u = sm.k.w[cur][wn1][ko];
            wmma_i2_v ax0 = {(int32_t)x0u.x, (int32_t)x0u.y}, ax1 = {(int32_t)x1u.x, (int32_t)x1u.y};
            wmma_i2_v bg0 = {(int32_t)g0u.x, (int32_t)g0u.y}, bg1 = {(int32_t)g1u.x, (int32_t)g1u.y};
            ag00 = rad_wmma_f32_16x16x16_fp8(ax0, bg0, ag00);
            ag10 = rad_wmma_f32_16x16x16_fp8(ax1, bg0, ag10);
            ag01 = rad_wmma_f32_16x16x16_fp8(ax0, bg1, ag01);
            ag11 = rad_wmma_f32_16x16x16_fp8(ax1, bg1, ag11);
            uint2 u0u = sm.k.w[cur][un0][ko], u1u = sm.k.w[cur][un1][ko];
            wmma_i2_v bu0 = {(int32_t)u0u.x, (int32_t)u0u.y}, bu1 = {(int32_t)u1u.x, (int32_t)u1u.y};
            au00 = rad_wmma_f32_16x16x16_fp8(ax0, bu0, au00);
            au10 = rad_wmma_f32_16x16x16_fp8(ax1, bu0, au10);
            au01 = rad_wmma_f32_16x16x16_fp8(ax0, bu1, au01);
            au11 = rad_wmma_f32_16x16x16_fp8(ax1, bu1, au11);
        }
        if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
    }
    __syncthreads();

    int n_grp = n_ff >> 6;
    auto emit_pass = [&](int pass_off) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + (pass_off == 0 ? lm0 : lm1) + i;
            int sm_r = wm * 16 + half * 8 + i;
            float sc = (bt < B) ? (sx[bt] * (1.0f / 256.0f)) : 0.0f;
            float v0 = (pass_off == 0)
                ? rocm_ffn_act_mul(ag00[i] * sc, au00[i] * sc, act_kind)
                : rocm_ffn_act_mul(ag10[i] * sc, au10[i] * sc, act_kind);
            float v1 = (pass_off == 0)
                ? rocm_ffn_act_mul(ag01[i] * sc, au01[i] * sc, act_kind)
                : rocm_ffn_act_mul(ag11[i] * sc, au11[i] * sc, act_kind);
            sm.act[sm_r][wn0] = v0;
            sm.act[sm_r][wn1] = v1;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            int r_loc = warp + p * 8;
            int bt = blk_b0 + (r_loc >> 4) * 32 + pass_off + (r_loc & 15);
            if (bt < B) {
                float f0 = sm.act[r_loc][lane * 2 + 0];
                float f1 = sm.act[r_loc][lane * 2 + 1];
                float am = fmaxf(fabsf(f0), fabsf(f1));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
                float inv = (am > 1e-12f) ? (240.0f / am) : 0.0f;
                if (lane == 0) out_sx_g64[(size_t)bt * n_grp + tn] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
                float q0 = f0 * inv, q1 = f1 * inv;
                float q2 = __shfl_down(q0, 1, 32);
                float q3 = __shfl_down(q1, 1, 32);
                if ((lane & 1) == 0) {
                    reinterpret_cast<int32_t*>(out_fp8 + (size_t)bt * n_ff + blk_n0)[lane >> 1] = rad_pack4_fp8(q0, q1, q2, q3);
                }
            }
        }
    };
    emit_pass(0);
    __syncthreads();
    emit_pass(16);
}
#endif

#if !RAD_ROCM_IS_GFX11
__launch_bounds__(256, 2)
__global__ void rocm_gemm_w8a8_g256_wmma64x128_k(
    const int8_t* __restrict__ W_i8,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 2, wn = warp & 3;
    int tiles_n = (n + 127) >> 7;
    int tiles_b = (B + 63) >> 6;
    int lin = blockIdx.y * tiles_n + blockIdx.x;
    int gm = 8;
    int panel_size = gm * tiles_n;
    int panel = lin / panel_size;
    int rem = lin - panel * panel_size;
    int first_b = panel * gm;
    int cur_gm = min(gm, tiles_b - first_b);
    int tn = rem / cur_gm;
    int tb = first_b + (rem - tn * cur_gm);
    int blk_n0 = tn * 128, blk_b0 = tb * 64;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][64][9];
    __shared__ uint2 sm_w[2][128][9];
    __shared__ float sm_sx[2][64];
    __shared__ float sm_sw[2][128];

    int xr = tid >> 2, xc = (tid & 3) << 1;
    int wr = tid >> 1, wc = (tid & 1) << 2;
    int bg = blk_b0 + xr, ng = blk_n0 + wr;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    const int8_t* xp_base = bg_ok ? (X_i8 + (size_t)bg * k + xc * 8) : X_i8;
    const int8_t* wp_base = ng_ok ? (W_i8 + (size_t)ng * k + wc * 8) : W_i8;
    int4 xv = make_int4(0, 0, 0, 0);
    int4 wv0 = make_int4(0, 0, 0, 0), wv1 = make_int4(0, 0, 0, 0);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) xv = *reinterpret_cast<const int4*>(xp_base + k0);
        if (ng_ok) {
            const int4* wp = reinterpret_cast<const int4*>(wp_base + k0);
            wv0 = wp[0];
            wv1 = wp[1];
        }
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][xr][xc + 0] = make_uint2(xv.x, xv.y);
        sm_x[buf][xr][xc + 1] = make_uint2(xv.z, xv.w);
        sm_w[buf][wr][wc + 0] = make_uint2(wv0.x, wv0.y);
        sm_w[buf][wr][wc + 1] = make_uint2(wv0.z, wv0.w);
        sm_w[buf][wr][wc + 2] = make_uint2(wv1.x, wv1.y);
        sm_w[buf][wr][wc + 3] = make_uint2(wv1.z, wv1.w);
    };

    float acc00[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc01[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc10[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc11[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int xm0 = wm * 32 + col, xm1 = xm0 + 16;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int n_grp = k >> 8;
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;

    prefetch_g(0);
    commit_lds(0);
    if (tid < 64) {
        int rb = blk_b0 + tid;
        sm_sx[0][tid] = (rb < B) ? sx[(size_t)rb * n_grp] : 0.0f;
    }
    if (tid < 128) {
        int rn = blk_n0 + tid;
        sm_sw[0][tid] = (rn < n) ? sw[(size_t)rn * n_grp] : 0.0f;
    }
    __syncthreads();
    for (int g = 0; g < n_grp; ++g) {
        int gbuf = g & 1, ngbuf = gbuf ^ 1;
        wmma_i8_f c00 = {0,0,0,0,0,0,0,0}, c01 = {0,0,0,0,0,0,0,0};
        wmma_i8_f c10 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};
        for (int s = 0; s < 4; ++s) {
            int step = g * 4 + s;
            int k0 = step * 64;
            int cur = step & 1, nxt = cur ^ 1;
            if (k0 + 64 < k) prefetch_g(k0 + 64);
            if (s == 1 && g + 1 < n_grp) {
                if (tid < 64) {
                    int rb = blk_b0 + tid;
                    sm_sx[ngbuf][tid] = (rb < B) ? sx[(size_t)rb * n_grp + (g + 1)] : 0.0f;
                }
                if (tid < 128) {
                    int rn = blk_n0 + tid;
                    sm_sw[ngbuf][tid] = (rn < n) ? sw[(size_t)rn * n_grp + (g + 1)] : 0.0f;
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = ks * 2 + half;
                uint2 x0u = sm_x[cur][xm0][ko];
                uint2 x1u = sm_x[cur][xm1][ko];
                uint2 w0u = sm_w[cur][wn0][ko];
                uint2 w1u = sm_w[cur][wn1][ko];
                wmma_i2_f ax0 = {(int32_t)x0u.x, (int32_t)x0u.y};
                wmma_i2_f ax1 = {(int32_t)x1u.x, (int32_t)x1u.y};
                wmma_i2_f bw0 = {(int32_t)w0u.x, (int32_t)w0u.y};
                wmma_i2_f bw1 = {(int32_t)w1u.x, (int32_t)w1u.y};
                c00 = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw0, c00, false);
                c01 = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw1, c01, false);
                c10 = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw0, c10, false);
                c11 = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw1, c11, false);
            }
            if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
        }
        float sw0 = sm_sw[gbuf][wn0];
        float sw1 = sm_sw[gbuf][wn1];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sx0 = sm_sx[gbuf][lm0 + i];
            float sx1 = sm_sx[gbuf][lm1 + i];
            acc00[i] = fmaf((float)c00[i], sw0 * sx0, acc00[i]);
            acc01[i] = fmaf((float)c01[i], sw1 * sx0, acc01[i]);
            acc10[i] = fmaf((float)c10[i], sw0 * sx1, acc10[i]);
            acc11[i] = fmaf((float)c11[i], sw1 * sx1, acc11[i]);
        }
    }
    int rn0 = blk_n0 + wn0, rn1 = blk_n0 + wn1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt0 = blk_b0 + lm0 + i;
        if (bt0 < B) {
            float* yr = Y + (size_t)bt0 * n;
            if (rn0 < n) yr[rn0] = acc00[i];
            if (rn1 < n) yr[rn1] = acc01[i];
        }
        int bt1 = blk_b0 + lm1 + i;
        if (bt1 < B) {
            float* yr = Y + (size_t)bt1 * n;
            if (rn0 < n) yr[rn0] = acc10[i];
            if (rn1 < n) yr[rn1] = acc11[i];
        }
    }
}

__launch_bounds__(256, 3)
__global__ void rocm_gemm_w8a8_g256_wmma64x64_k(
    const int8_t* __restrict__ W_i8,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1;
    int blk_n0 = blockIdx.x * 64;
    int blk_b0 = blockIdx.y * 64;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][64][9];
    __shared__ uint2 sm_w[2][64][9];
    __shared__ float sm_sx[2][64];
    __shared__ float sm_sw[2][64];

    int r = tid >> 2, c2 = (tid & 3) << 1;
    int bg = blk_b0 + r, ng = blk_n0 + r;
    bool bg_ok = (bg < B), ng_ok = (ng < n);
    const int8_t* xp_base = bg_ok ? (X_i8 + (size_t)bg * k + c2 * 8) : X_i8;
    const int8_t* wp_base = ng_ok ? (W_i8 + (size_t)ng * k + c2 * 8) : W_i8;
    int4 xv = make_int4(0, 0, 0, 0), wv = make_int4(0, 0, 0, 0);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) xv = *reinterpret_cast<const int4*>(xp_base + k0);
        if (ng_ok) wv = *reinterpret_cast<const int4*>(wp_base + k0);
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][r][c2 + 0] = make_uint2(xv.x, xv.y);
        sm_x[buf][r][c2 + 1] = make_uint2(xv.z, xv.w);
        sm_w[buf][r][c2 + 0] = make_uint2(wv.x, wv.y);
        sm_w[buf][r][c2 + 1] = make_uint2(wv.z, wv.w);
    };

    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int xm = wm * 16 + col;
    int wn0 = wn * 32 + col, wn1 = wn0 + 16;
    int n_grp = k >> 8;
    int lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    if (tid < 64) {
        int rb = blk_b0 + tid;
        int rn = blk_n0 + tid;
        sm_sx[0][tid] = (rb < B) ? sx[(size_t)rb * n_grp] : 0.0f;
        sm_sw[0][tid] = (rn < n) ? sw[(size_t)rn * n_grp] : 0.0f;
    }
    __syncthreads();
    for (int g = 0; g < n_grp; ++g) {
        int gbuf = g & 1, ngbuf = gbuf ^ 1;
        wmma_i8_f c0 = {0,0,0,0,0,0,0,0}, c1 = {0,0,0,0,0,0,0,0};
        for (int s = 0; s < 4; ++s) {
            int step = g * 4 + s;
            int k0 = step * 64;
            int cur = step & 1, nxt = cur ^ 1;
            if (k0 + 64 < k) prefetch_g(k0 + 64);
            if (s == 1 && g + 1 < n_grp && tid < 64) {
                int rb = blk_b0 + tid;
                int rn = blk_n0 + tid;
                sm_sx[ngbuf][tid] = (rb < B) ? sx[(size_t)rb * n_grp + (g + 1)] : 0.0f;
                sm_sw[ngbuf][tid] = (rn < n) ? sw[(size_t)rn * n_grp + (g + 1)] : 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = ks * 2 + half;
                uint2 xu = sm_x[cur][xm][ko];
                uint2 w0u = sm_w[cur][wn0][ko];
                uint2 w1u = sm_w[cur][wn1][ko];
                wmma_i2_f ax = {(int32_t)xu.x, (int32_t)xu.y};
                wmma_i2_f bw0 = {(int32_t)w0u.x, (int32_t)w0u.y};
                wmma_i2_f bw1 = {(int32_t)w1u.x, (int32_t)w1u.y};
                c0 = rad_wmma_i32_16x16x16_iu8(true, ax, true, bw0, c0, false);
                c1 = rad_wmma_i32_16x16x16_iu8(true, ax, true, bw1, c1, false);
            }
            if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
        }
        float sw0 = sm_sw[gbuf][wn0];
        float sw1 = sm_sw[gbuf][wn1];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sxv = sm_sx[gbuf][lm + i];
            acc0[i] = fmaf((float)c0[i], sw0 * sxv, acc0[i]);
            acc1[i] = fmaf((float)c1[i], sw1 * sxv, acc1[i]);
        }
    }
    int rn0 = blk_n0 + wn0, rn1 = blk_n0 + wn1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = blk_b0 + lm + i;
        if (bt < B) {
            float* yr = Y + (size_t)bt * n;
            if (rn0 < n) yr[rn0] = acc0[i];
            if (rn1 < n) yr[rn1] = acc1[i];
        }
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_gemm_w8a8_g256_wmma32x64_k(
    const int8_t* __restrict__ W_i8,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 2;
    int wn = warp & 3;
    int blk_n0 = blockIdx.x * 64;
    int blk_b0 = blockIdx.y * 32;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ uint2 sm_x[2][32][9];
    __shared__ uint2 sm_w[2][64][9];
    __shared__ float sm_sx[2][32];
    __shared__ float sm_sw[2][64];

    int xr = tid >> 3;
    int xc = tid & 7;
    int wr = tid >> 2;
    int wc = (tid & 3) * 2;
    int bg = blk_b0 + xr;
    int ng = blk_n0 + wr;
    bool bg_ok = (bg < B);
    bool ng_ok = (ng < n);
    const int8_t* xp_base = bg_ok ? (X_i8 + (size_t)bg * k + xc * 8) : X_i8;
    const int8_t* wp_base = ng_ok ? (W_i8 + (size_t)ng * k + wc * 8) : W_i8;
    uint2 xv = make_uint2(0u, 0u);
    int4 wv = make_int4(0, 0, 0, 0);

    auto prefetch_g = [&](int k0) {
        if (bg_ok) xv = *reinterpret_cast<const uint2*>(xp_base + k0);
        if (ng_ok) wv = *reinterpret_cast<const int4*>(wp_base + k0);
    };
    auto commit_lds = [&](int buf) {
        sm_x[buf][xr][xc] = xv;
        sm_w[buf][wr][wc + 0] = make_uint2(wv.x, wv.y);
        sm_w[buf][wr][wc + 1] = make_uint2(wv.z, wv.w);
    };

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int xm = wm * 16 + col;
    int wn0 = wn * 16 + col;
    int n_grp = k >> 8;
    int lm = wm * 16 + half * 8;

    prefetch_g(0);
    commit_lds(0);
    if (tid < 32) {
        int rb = blk_b0 + tid;
        sm_sx[0][tid] = (rb < B) ? sx[(size_t)rb * n_grp] : 0.0f;
    }
    if (tid < 64) {
        int rn = blk_n0 + tid;
        sm_sw[0][tid] = (rn < n) ? sw[(size_t)rn * n_grp] : 0.0f;
    }
    __syncthreads();
    for (int g = 0; g < n_grp; ++g) {
        int gbuf = g & 1;
        int ngbuf = gbuf ^ 1;
        wmma_i8_f c = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int s = 0; s < 4; ++s) {
            int step = g * 4 + s;
            int k0 = step * 64;
            int cur = step & 1, nxt = cur ^ 1;
            if (k0 + 64 < k) prefetch_g(k0 + 64);
            if (s == 1 && g + 1 < n_grp) {
                if (tid < 32) {
                    int rb = blk_b0 + tid;
                    sm_sx[ngbuf][tid] = (rb < B) ? sx[(size_t)rb * n_grp + (g + 1)] : 0.0f;
                }
                if (tid < 64) {
                    int rn = blk_n0 + tid;
                    sm_sw[ngbuf][tid] = (rn < n) ? sw[(size_t)rn * n_grp + (g + 1)] : 0.0f;
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = ks * 2 + half;
                uint2 xu = sm_x[cur][xm][ko];
                uint2 wu = sm_w[cur][wn0][ko];
                wmma_i2_f ax = {(int32_t)xu.x, (int32_t)xu.y};
                wmma_i2_f bw = {(int32_t)wu.x, (int32_t)wu.y};
                c = rad_wmma_i32_16x16x16_iu8(true, ax, true, bw, c, false);
            }
            if (k0 + 64 < k) { commit_lds(nxt); __syncthreads(); }
        }
        float sw_v = sm_sw[gbuf][wn0];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf((float)c[i], sw_v * sm_sx[gbuf][lm + i], acc[i]);
        }
    }
    int rn = blk_n0 + wn0;
    if (rn < n) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bt = blk_b0 + lm + i;
            if (bt < B) Y[(size_t)bt * n + rn] = acc[i];
        }
    }
}
#endif

static int rad_rocm_gemm_w8a8_exec(hipStream_t s, const RocmW8Entry& we, const void* Xq, float* Y, int n, int k, int B) {
    int n_grp = we.n_grp;
    int g_tag = we.is_fp8 ? -1 : n_grp;
    size_t need_x = (size_t)B * (size_t)k;
    size_t need_sx = (size_t)B * (size_t)n_grp;
    bool hit_g64 = (we.is_fp8 && (k & 63) == 0 && g_rocm_xi8_stream == s && g_rocm_xi8_tag == Xq && g_rocm_xi8_k == k && g_rocm_xi8_b == B && g_rocm_xi8_g == -3 && g_rocm_tmp_xi8 != nullptr && g_rocm_tmp_sx != nullptr);
    if (!hit_g64) {
        if (!rocm_ensure_tmp_fp8(g_rocm_tmp_xi8, g_rocm_tmp_xi8_cap, g_rocm_tmp_sx, g_rocm_tmp_sx_cap, need_x, need_sx)) return 0;
        if (g_rocm_xi8_stream != s || g_rocm_xi8_tag != Xq || g_rocm_xi8_k != k || g_rocm_xi8_b != B || (g_rocm_xi8_g != g_tag && !(we.is_fp8 && g_rocm_xi8_g == -2))) {
            if (we.is_fp8) {
                rocm_q8_1_to_fp8_row_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(Xq), reinterpret_cast<uint8_t*>(g_rocm_tmp_xi8), g_rocm_tmp_sx, k, B);
            } else if (n_grp > 1) {
                rocm_q8_1_to_i8_g256_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(Xq), g_rocm_tmp_xi8, g_rocm_tmp_sx, k, B);
            } else {
                rocm_q8_1_to_i8_row_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(Xq), g_rocm_tmp_xi8, g_rocm_tmp_sx, k, B);
            }
            g_rocm_xi8_tag = Xq; g_rocm_xi8_k = k; g_rocm_xi8_b = B; g_rocm_xi8_g = g_tag; g_rocm_xi8_stream = s;
        }
    }
#if !RAD_ROCM_IS_GFX11
    if (we.is_fp8 && (k & 63) == 0) {
        const uint8_t* wf = reinterpret_cast<const uint8_t*>(we.w);
        const uint8_t* xf = reinterpret_cast<const uint8_t*>(g_rocm_tmp_xi8);
        if (hit_g64) {
            if (B <= 32 || (n <= 512 && B < 64)) {
                rocm_gemm_fp8_wmma32x64_g64_k<<<dim3((n + 63) / 64, (B + 31) / 32), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_tmp_sx, Y, n, k, B);
                return 1;
            }
            if (n < 512 || (n == 512 && B < 1024) || (B <= 128 && ((n + 127) / 128) * ((B + 127) / 128) < 48)) {
                rocm_gemm_fp8_wmma64x64_g64_k<<<dim3((n + 63) / 64, (B + 63) / 64), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_tmp_sx, Y, n, k, B);
                return 1;
            }
            rocm_gemm_fp8_wmma128_g64_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_tmp_sx, Y, n, k, B);
            return 1;
        }
        int tn32 = (n + 63) / 64;
        int tb32 = (B + 31) / 32;
        if (B <= 128 && tn32 * tb32 <= 16 && k >= 1024 && (k & 255) == 0) {
            int n_splits = (tn32 * tb32 <= 8) ? 8 : 4;
            size_t need = (size_t)n_splits * (size_t)B * (size_t)n * sizeof(float);
            hipStreamCaptureStatus sk_cst = hipStreamCaptureStatusNone;
            bool sk_cap = (hipStreamIsCapturing(s, &sk_cst) == hipSuccess && sk_cst != hipStreamCaptureStatusNone);
            if (need > g_rocm_fp8_sk_cap && !sk_cap) {
                size_t alloc = need > (4ULL << 20) ? need : (4ULL << 20);
                if (g_rocm_fp8_sk_part) (void)hipFree(g_rocm_fp8_sk_part);
                if (hipMalloc(&g_rocm_fp8_sk_part, alloc) == hipSuccess) g_rocm_fp8_sk_cap = alloc;
                else { g_rocm_fp8_sk_part = nullptr; g_rocm_fp8_sk_cap = 0; }
            }
            if (g_rocm_fp8_sk_part && need <= g_rocm_fp8_sk_cap) {
                rocm_gemm_fp8_wmma32x64_splitk_k<<<dim3(tn32, tb32, n_splits), dim3(256), 0, s>>>(wf, xf, g_rocm_fp8_sk_part, n, k, B, n_splits);
                rocm_fp8_splitk_reduce_k<<<dim3((n + 255) / 256, B), dim3(256), 0, s>>>(g_rocm_fp8_sk_part, we.sw, g_rocm_tmp_sx, Y, n, B, n_splits);
                return 1;
            }
        }
        if (B <= 32 || (n <= 512 && B < 64)) {
            rocm_gemm_fp8_wmma32x64_k<<<dim3(tn32, tb32), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_tmp_sx, Y, n, k, B);
            return 1;
        }
        if (n < 512 || (n == 512 && B < 1024) || (B <= 128 && ((n + 127) / 128) * ((B + 127) / 128) < 48)) {
            rocm_gemm_fp8_wmma64x64_k<<<dim3((n + 63) / 64, (B + 63) / 64), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_tmp_sx, Y, n, k, B);
            return 1;
        }
        static int use_64x128 = -1;
        if (use_64x128 < 0) {
            const char* ev = getenv("RAD_FP8_64X128");
            use_64x128 = (ev && ev[0] != '0') ? 1 : 0;
        }
        if (use_64x128) {
            rocm_gemm_fp8_wmma64x128_k<<<dim3((n + 127) / 128, (B + 63) / 64), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_tmp_sx, Y, n, k, B);
            return 1;
        }
        rocm_gemm_fp8_wmma128_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_tmp_sx, Y, n, k, B);
        return 1;
    }
#endif
    if (n_grp > 1) {
#if !RAD_ROCM_IS_GFX11
        if ((k & 63) == 0) {
            if (B <= 32 || (n <= 512 && B < 64)) {
                rocm_gemm_w8a8_g256_wmma32x64_k<<<dim3((n + 63) / 64, (B + 31) / 32), dim3(256), 0, s>>>(we.w, g_rocm_tmp_xi8, we.sw, g_rocm_tmp_sx, Y, n, k, B);
                return 1;
            }
            if (n <= 512) {
                rocm_gemm_w8a8_g256_wmma64x64_k<<<dim3((n + 63) / 64, (B + 63) / 64), dim3(256), 0, s>>>(we.w, g_rocm_tmp_xi8, we.sw, g_rocm_tmp_sx, Y, n, k, B);
                return 1;
            }
        }
#endif
        rocm_gemm_w8a8_g256_wmma128_k<false><<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(we.w, g_rocm_tmp_xi8, we.sw, g_rocm_tmp_sx, Y, n, k, B);
    } else {
        rocm_gemm_w8a8_wmma128_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(we.w, g_rocm_tmp_xi8, we.sw, g_rocm_tmp_sx, Y, n, k, B);
    }
    return 1;
}

extern "C" void rad_rocm_flux_clear_f16_caches();

static int rocm_w8_disabled() {
    static int dis = -1;
    if (dis < 0) {
        const char* no_w8 = getenv("RAD_NO_W8A8");
        const char* en_w8 = getenv("RAD_FLUX_W8A8");
#if RAD_ROCM_IS_GFX11
        int def_dis = 1;
#else
        int def_dis = 0;
#endif
        if (no_w8 && no_w8[0] != '0') dis = 1;
        else if (en_w8) dis = (en_w8[0] != '0') ? 0 : 1;
        else dis = def_dis;
    }
    return dis;
}

extern "C" {

int rad_rocm_w8_is_disabled() {
    return rocm_w8_disabled();
}

void rad_rocm_set_flux_mode(int v) {
    g_rocm_flux_mode = v;
    if (v == 0) g_rocm_f16_tag = nullptr;
}

static bool rocm_is_capturing(hipStream_t s) {
    hipStreamCaptureStatus cstat = hipStreamCaptureStatusNone;
    return (hipStreamIsCapturing(s, &cstat) == hipSuccess && cstat != hipStreamCaptureStatusNone);
}

int rad_rocm_flux_swiglu_try(hipStream_t s, const float* x, float* out_f32, void* out_q8, int inner_dim, int seq_len, int write_q8) {
    int no_w8 = rocm_w8_disabled();
    int is_f16 = (g_rocm_f16_tag != nullptr && g_rocm_f16_tag == x) ? 1 : 0;
    if (is_f16) g_rocm_f16_tag = nullptr;
    if (no_w8 || (!is_f16 && (write_q8 == 0 || seq_len < 128 || (inner_dim & 255) != 0))) return 0;
    int n_grp = inner_dim >> 8;
    int do_i8 = (write_q8 != 0 && seq_len >= 128 && (inner_dim & 255) == 0) ? 1 : 0;
    if (do_i8) {
        size_t need_x = (size_t)seq_len * (size_t)inner_dim;
        size_t need_sx = (size_t)seq_len * (size_t)n_grp;
        bool cap = rocm_is_capturing(s);
        if (need_x > g_rocm_tmp_xi8_cap) {
            if (cap) return 0;
            if (g_rocm_tmp_xi8) { (void)hipDeviceSynchronize(); (void)hipFree(g_rocm_tmp_xi8); }
            (void)hipMalloc(&g_rocm_tmp_xi8, need_x);
            g_rocm_tmp_xi8_cap = need_x;
        }
        if (need_sx > g_rocm_tmp_sx_cap) {
            if (cap) return 0;
            if (g_rocm_tmp_sx) { (void)hipDeviceSynchronize(); (void)hipFree(g_rocm_tmp_sx); }
            (void)hipMalloc(&g_rocm_tmp_sx, need_sx * sizeof(float));
            g_rocm_tmp_sx_cap = need_sx;
        }
        g_rocm_xi8_tag = out_q8; g_rocm_xi8_k = inner_dim; g_rocm_xi8_b = seq_len; g_rocm_xi8_g = n_grp; g_rocm_xi8_stream = s;
    } else if (write_q8 != 0) {
        g_rocm_xi8_tag = nullptr;
        g_rocm_xi8_stream = nullptr;
    g_rocm_cap_xi8_tag = nullptr;
    g_rocm_cap_xi8_stream = nullptr;
    }
    if (is_f16) {
        rocm_flux_swiglu_to_i8_g256_k<true><<<dim3((inner_dim + 255) / 256, seq_len), dim3(256), 0, s>>>(x, g_rocm_tmp_xi8, g_rocm_tmp_sx, out_f32, inner_dim, seq_len, do_i8);
    } else {
        rocm_flux_swiglu_to_i8_g256_k<false><<<dim3((inner_dim + 255) / 256, seq_len), dim3(256), 0, s>>>(x, g_rocm_tmp_xi8, g_rocm_tmp_sx, out_f32, inner_dim, seq_len, 1);
    }
    return 1;
}

int rad_rocm_flux_adaln_m2_try(hipStream_t s, const float* x, const float* mod_vec, void* q8_out, int dim, int seq_len, float eps, int mode, int write_q8) {
    int no_w8 = rocm_w8_disabled();
    if (no_w8 || (mode != 0 && mode != 2) || (dim & 255) != 0 || dim > 8192) return 0;
    if (write_q8 == 1 && seq_len < 128) return 0;
    if (write_q8 == 2 && (seq_len < 1 || g_rocm_flux_mode == 0)) return 0;
    int n_grp = dim >> 8;
    size_t q8_row_b = (size_t)(dim >> 5) * sizeof(q8_1_blk_w8);
    int row0 = 0;
    const void* base_tag = q8_out;
    if (write_q8 == 2 && g_rocm_xi8_stream == s && g_rocm_xi8_tag != nullptr && g_rocm_xi8_k == dim && g_rocm_xi8_g == n_grp) {
        const uint8_t* expected = reinterpret_cast<const uint8_t*>(g_rocm_xi8_tag) + (size_t)g_rocm_xi8_b * q8_row_b;
        if (reinterpret_cast<const uint8_t*>(q8_out) == expected) {
            row0 = g_rocm_xi8_b;
            base_tag = g_rocm_xi8_tag;
        }
    }
    int new_b = row0 + seq_len;
    size_t need_x = (size_t)new_b * (size_t)dim;
    size_t need_sx = (size_t)new_b * (size_t)n_grp;
    bool cap = rocm_is_capturing(s);
    if (need_x > g_rocm_tmp_xi8_cap) {
        if (cap) return 0;
        size_t alloc_x = need_x;
        if (write_q8 == 2 && alloc_x < (size_t)8192u * (size_t)dim) alloc_x = (size_t)8192u * (size_t)dim;
        if (g_rocm_tmp_xi8) { (void)hipDeviceSynchronize(); (void)hipFree(g_rocm_tmp_xi8); }
        (void)hipMalloc(&g_rocm_tmp_xi8, alloc_x);
        g_rocm_tmp_xi8_cap = alloc_x;
    }
    if (need_sx > g_rocm_tmp_sx_cap) {
        if (cap) return 0;
        size_t alloc_sx = need_sx;
        if (write_q8 == 2 && alloc_sx < (size_t)8192u * (size_t)n_grp) alloc_sx = (size_t)8192u * (size_t)n_grp;
        if (g_rocm_tmp_sx) { (void)hipDeviceSynchronize(); (void)hipFree(g_rocm_tmp_sx); }
        (void)hipMalloc(&g_rocm_tmp_sx, alloc_sx * sizeof(float));
        g_rocm_tmp_sx_cap = alloc_sx;
    }
    g_rocm_flux_mode = 1;
    g_rocm_xi8_tag = base_tag; g_rocm_xi8_k = dim; g_rocm_xi8_b = new_b; g_rocm_xi8_g = n_grp; g_rocm_xi8_stream = s;
    rocm_flux_adaln_m2_to_i8_g256_k<<<dim3(seq_len), dim3(256), 0, s>>>(
        x, mod_vec, g_rocm_tmp_xi8 + (size_t)row0 * (size_t)dim, g_rocm_tmp_sx + (size_t)row0 * (size_t)n_grp, dim, seq_len, eps, mode);
    return 1;
}

__launch_bounds__(256, 4)
__global__ void rocm_f32_to_fp8_row_k(
    const float* __restrict__ X,
    uint8_t* __restrict__ xfp8,
    float* __restrict__ sx,
    int k, int B)
{
    int r = blockIdx.x;
    if (r >= B) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int k4 = k >> 2;
    const float4* xr = reinterpret_cast<const float4*>(X + (size_t)r * k);
    float am = 0.0f;
    for (int j = tid; j < k4; j += 256) {
        float4 v = xr[j];
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    am = (lane < 8) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    if (tid == 0) sx[r] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
    int32_t* dst4 = reinterpret_cast<int32_t*>(xfp8 + (size_t)r * k);
    for (int j = tid; j < k4; j += 256) {
        float4 v = xr[j];
        dst4[j] = rad_pack4_fp8(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
}

__global__ void rocm_f32_to_i8_g256_k(
    const float* __restrict__ X,
    int8_t* __restrict__ xi8,
    float* __restrict__ sx,
    int k, int B)
{
    int g_idx = blockIdx.x;
    int r = blockIdx.y;
    int tid = threadIdx.x;
    int col = g_idx * 256 + tid;
    if (r >= B || col >= k) return;
    float v = X[(size_t)r * k + col];
    float am = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    __shared__ float sm[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        if (lane == 0) {
            sm[0] = (m > 1e-8f) ? (127.0f / m) : 0.0f;
            sx[(size_t)r * (k >> 8) + g_idx] = (m > 1e-8f) ? (m * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    int q = __float2int_rn(v * sm[0]);
    if (q > 127) q = 127; else if (q < -127) q = -127;
    xi8[(size_t)r * k + col] = (int8_t)q;
}

int rad_rocm_quantize_i8_g256_try(hipStream_t s, const float* X, void* Y, int k, int B) {
    int no_w8 = rocm_w8_disabled();
    if (no_w8 || g_rocm_flux_mode == 0 || B < 128 || (k & 255) != 0) return 0;
    int n_grp = k >> 8;
    size_t need_x = (size_t)B * (size_t)k;
    size_t need_sx = (size_t)B * (size_t)n_grp;
    bool cap = rocm_is_capturing(s);
    if (need_x > g_rocm_tmp_xi8_cap) {
        if (cap) return 0;
        if (g_rocm_tmp_xi8) { (void)hipDeviceSynchronize(); (void)hipFree(g_rocm_tmp_xi8); }
        (void)hipMalloc(&g_rocm_tmp_xi8, need_x);
        g_rocm_tmp_xi8_cap = need_x;
    }
    if (need_sx > g_rocm_tmp_sx_cap) {
        if (cap) return 0;
        if (g_rocm_tmp_sx) { (void)hipDeviceSynchronize(); (void)hipFree(g_rocm_tmp_sx); }
        (void)hipMalloc(&g_rocm_tmp_sx, need_sx * sizeof(float));
        g_rocm_tmp_sx_cap = need_sx;
    }
    g_rocm_xi8_tag = Y; g_rocm_xi8_k = k; g_rocm_xi8_b = B; g_rocm_xi8_g = n_grp; g_rocm_xi8_stream = s;
    rocm_f32_to_i8_g256_k<<<dim3(n_grp, B), dim3(256), 0, s>>>(X, g_rocm_tmp_xi8, g_rocm_tmp_sx, k, B);
    return 1;
}

void rad_rocm_invalidate_xi8(const void* xq) {
    if (xq == nullptr || xq == g_rocm_xi8_tag) { g_rocm_xi8_tag = nullptr; g_rocm_xi8_stream = nullptr; }
    if (xq == nullptr || xq == g_rocm_cap_xi8_tag) g_rocm_cap_xi8_tag = nullptr;
    if (xq == nullptr || xq == g_rocm_hc_f32_tag) {
        g_rocm_hc_f32_tag = nullptr;
        g_rocm_hc_f32_ptr = nullptr;
    }
}

const float* rad_rocm_get_hc_f32_alias(const void* q8_tag, int k, int b) {
    if (q8_tag != nullptr && q8_tag == g_rocm_hc_f32_tag && g_rocm_hc_f32_ptr != nullptr && g_rocm_hc_f32_k == k && g_rocm_hc_f32_b == b) {
        return g_rocm_hc_f32_ptr;
    }
    return nullptr;
}

extern "C" int rad_rocm_vae_gn_apply_amax_try(
    hipStream_t s, const float* x, const float* w, const float* b,
    const float2* stats, float* y, int c, int hw, int groups, float eps, int do_silu)
{
    if ((hw & 3) != 0 || c <= 0 || c > 512 || groups <= 0 || (c % groups) != 0 || hw < 256) return 0;
    size_t in_hw = (size_t)hw;
    if (in_hw > g_rocm_vae_amax_cap) {
        if (rocm_is_capturing(s)) return 0;
        if (g_rocm_vae_amax) (void)hipFree(g_rocm_vae_amax);
        if (hipMalloc(&g_rocm_vae_amax, in_hw * sizeof(float)) != hipSuccess) {
            g_rocm_vae_amax = nullptr;
            g_rocm_vae_amax_cap = 0;
            return 0;
        }
        g_rocm_vae_amax_cap = in_hw;
    }
    int hw4 = hw >> 2;
    rocm_vae_gn_apply_amax_k<<<dim3((hw4 + 255) / 256), dim3(256), 0, s>>>(
        x, w, b, stats, y, g_rocm_vae_amax, c, hw4, groups, eps, do_silu);
    g_rocm_vae_amax_tag = y;
    g_rocm_vae_amax_hw = in_hw;
    return 1;
}

extern "C" void rad_rocm_vae_invalidate_amax(const void* ptr) {
    if (ptr == nullptr || ptr == g_rocm_vae_amax_tag) g_rocm_vae_amax_tag = nullptr;
}

int rad_rocm_vae_conv2d_w8a8_ex(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad, int force_w8) {
    if (force_w8) {
        const char* no_w8 = getenv("RAD_NO_W8A8");
        if (no_w8 && no_w8[0] != '0') return 0;
    } else if (rocm_w8_disabled()) {
        return 0;
    }
    int k_raw = cin * kh * kw;
    if (cout < 64 || (cout & 15) != 0 || (hout * wout) < 256 || k_raw < 128) return 0;
    int k_pad = (k_raw + 31) & ~31;
    auto it = g_rocm_vae_wi8_cache.find(weight);
    RocmW8Entry we;
    if (it != g_rocm_vae_wi8_cache.end()) {
        we = it->second;
    } else {
        int8_t* wi8 = nullptr;
        float* sw = nullptr;
        if (hipMalloc(&wi8, (size_t)cout * k_pad) != hipSuccess) return 0;
        if (hipMalloc(&sw, (size_t)cout * sizeof(float)) != hipSuccess) { (void)hipFree(wi8); return 0; }
        rocm_vae_pack_w_i8_k<<<cout, 128, 0, s>>>(weight, wi8, sw, cout, k_raw, k_pad);
        we = RocmW8Entry{wi8, sw, 1, 0, 0, 0, 0};
        g_rocm_vae_wi8_cache[weight] = we;
    }
    static size_t vae_strip_budget = 0;
    if (vae_strip_budget == 0) {
        size_t fb = 0, tb = 0;
        (void)hipMemGetInfo(&fb, &tb);
        vae_strip_budget = (tb >= (20ULL << 30)) ? (320ULL << 20) : (128ULL << 20);
    }
    size_t max_pix_b = vae_strip_budget / (size_t)k_pad;
    if (max_pix_b < 65536u) max_pix_b = 65536u;
    int max_rows = (wout > 0) ? (int)(max_pix_b / (size_t)wout) : 1;
    if (max_rows < 1) max_rows = 1;
    if (max_rows > hout) max_rows = hout;
    size_t max_pix = (size_t)max_rows * wout;
    if (max_pix * k_pad > g_rocm_vae_xi8_cap) {
        if (g_rocm_vae_xi8) (void)hipFree(g_rocm_vae_xi8);
        (void)hipMalloc(&g_rocm_vae_xi8, max_pix * k_pad);
        g_rocm_vae_xi8_cap = max_pix * k_pad;
    }
    if (max_pix > g_rocm_vae_sx_cap) {
        if (g_rocm_vae_sx) (void)hipFree(g_rocm_vae_sx);
        (void)hipMalloc(&g_rocm_vae_sx, max_pix * sizeof(float));
        g_rocm_vae_sx_cap = max_pix;
    }
    bool fast_3x3 = (kh == 3 && kw == 3 && stride == 1 && pad == 1);
    bool fast_small = (!fast_3x3 && kh >= 1 && kh <= 3 && kw >= 1 && kw <= 4 && stride == 1 && pad >= 0 && pad <= 1);
    if (fast_3x3 || fast_small) {
        size_t in_hw = (size_t)hin * (size_t)win;
        bool amax_hit = (g_rocm_vae_amax_tag == x && g_rocm_vae_amax_hw == in_hw && g_rocm_vae_amax != nullptr);
        if (!amax_hit) {
            if (in_hw > g_rocm_vae_amax_cap) {
                if (g_rocm_vae_amax) (void)hipFree(g_rocm_vae_amax);
                (void)hipMalloc(&g_rocm_vae_amax, in_hw * sizeof(float));
                g_rocm_vae_amax_cap = in_hw;
            }
            int amax_n = ((in_hw & 3u) == 0u) ? (int)(in_hw >> 2) : (int)in_hw;
            rocm_vae_pix_amax_k<<<dim3((amax_n + 255) / 256), dim3(256), 0, s>>>(x, g_rocm_vae_amax, cin, (int)in_hw);
        }
        g_rocm_vae_amax_tag = nullptr;
    }
    for (int y0 = 0; y0 < hout; y0 += max_rows) {
        int sh = hout - y0;
        if (sh > max_rows) sh = max_rows;
        int spix = sh * wout;
        if (fast_3x3) {
            rocm_vae_im2col_3x3_i8_k<<<dim3((wout + 31) / 32, sh), dim3(128), 0, s>>>(x, g_rocm_vae_amax, g_rocm_vae_xi8, g_rocm_vae_sx, cin, hin, win, wout, y0, k_raw, k_pad);
        } else if (fast_small) {
            rocm_vae_im2col_small_i8_k<<<dim3((wout + 31) / 32, sh), dim3(128), 0, s>>>(x, g_rocm_vae_amax, g_rocm_vae_xi8, g_rocm_vae_sx, cin, hin, win, wout, kh, kw, pad, y0, k_raw, k_pad);
        } else {
            rocm_vae_im2col_i8_k<<<spix, 128, 0, s>>>(x, g_rocm_vae_xi8, g_rocm_vae_sx, cin, hin, win, wout, kh, kw, stride, pad, y0, spix, k_raw, k_pad);
        }
        rocm_gemm_w8a8_wmma128_vae_chw_k<<<dim3((cout + 127) / 128, (spix + 127) / 128), dim3(256), 0, s>>>(
            we.w, g_rocm_vae_xi8, we.sw, g_rocm_vae_sx, bias ? bias : y, y, cout, k_pad, spix, hout, wout, y0, bias != nullptr ? 1 : 0);
    }
    if (g_rocm_vae_amax_tag == y) g_rocm_vae_amax_tag = nullptr;
    return 1;
}

int rad_rocm_vae_conv2d_w8a8(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    return rad_rocm_vae_conv2d_w8a8_ex(s, x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad, 0);
}

}

#if !RAD_ROCM_IS_GFX11
static __device__ __forceinline__ void w8_store_q8_1_warp(q8_1_blk_w8* dst, float v, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(v * inv)));
    int32_t qsum = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor(qsum, off, 32);
    int q1 = __shfl_down(qi, 1, 32);
    int q2 = __shfl_down(qi, 2, 32);
    int q3 = __shfl_down(qi, 3, 32);
    uint32_t p4 = ((uint32_t)(uint8_t)(int8_t)qi)
        | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
        | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
        | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
    int32_t qword = (int32_t)__shfl((int32_t)p4, (lane - 2) << 2, 32);
    if (lane < 10) {
        int32_t w = (lane == 0) ? __float_as_int(d) : ((lane == 1) ? qsum : qword);
        reinterpret_cast<int32_t*>(dst)[lane] = w;
    }
}

template<bool NormBf16>
__launch_bounds__(256, 2)
__global__ void rocm_hc_up_collapse_w8a8_wmma_k(
    const int8_t* __restrict__ W,
    const int8_t* __restrict__ X,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    const float* __restrict__ norm_buf,
    float* __restrict__ dst,
    q8_1_blk_w8* __restrict__ q8_out,
    int n_embd, int low_rank, int B, int write_q8)
{
    int col_tile = blockIdx.x;
    int col0 = col_tile * 32;
    int b0 = blockIdx.y * 64;
    if (col0 >= n_embd || b0 >= B) return;
    int cnt = min(64, B - b0);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = wid >> 1;
    int wn = wid & 1;

    int n_grp = ((low_rank & 255) == 0) ? (low_rank >> 8) : 1;
    int grp_k = (n_grp > 1) ? 256 : low_rank;
    int steps_per_g = grp_k >> 6;

    __shared__ __align__(16) union {
        struct {
            uint2 x[2][64][9];
            uint2 w[2][128][9];
            float sx[64];
            float sw[128];
        } k;
        struct {
            uint16_t nb16[64][4][32];
            float out[64][33];
        } ep;
        struct {
            uint8_t nb8[64][4][32];
            float out[64][33];
        } ep8;
    } sm;

    int xr = tid >> 2;
    int xc = (tid & 3) * 2;
    int wr_half = tid >> 2;
    int wc = (tid & 3) * 2;
    int rb_ld = b0 + xr;
    bool rb_ok = (rb_ld < B);
    int c_loc = wn * 16 + col;
    int c_glob = col0 + c_loc;
    int lm = wm * 16 + half * 8;
    int xm = wm * 16 + col;
    int wc0 = wn * 16 + col;

    uint4 xv_p = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv0_p = make_uint4(0u, 0u, 0u, 0u);
    uint4 wv1_p = make_uint4(0u, 0u, 0u, 0u);
    int wrow0 = wr_half, wrow1 = 64 + wr_half;
    int wm0 = wrow0 >> 5, wc_g0 = col0 + (wrow0 & 31);
    int wm1 = wrow1 >> 5, wc_g1 = col0 + (wrow1 & 31);
    bool w0_ok = (wc_g0 < n_embd), w1_ok = (wc_g1 < n_embd);
    const int8_t* xp_base = rb_ok ? (X + (size_t)rb_ld * low_rank + xc * 8) : X;
    const int8_t* wp0_base = w0_ok ? (W + ((size_t)wm0 * n_embd + wc_g0) * low_rank + wc * 8) : W;
    const int8_t* wp1_base = w1_ok ? (W + ((size_t)wm1 * n_embd + wc_g1) * low_rank + wc * 8) : W;

    auto prefetch_st = [&](int k0) {
        if (rb_ok && k0 + xc * 8 < low_rank) xv_p = *reinterpret_cast<const uint4*>(xp_base + k0);
        else xv_p = make_uint4(0u, 0u, 0u, 0u);
        if (w0_ok && k0 + wc * 8 < low_rank) wv0_p = *reinterpret_cast<const uint4*>(wp0_base + k0);
        else wv0_p = make_uint4(0u, 0u, 0u, 0u);
        if (w1_ok && k0 + wc * 8 < low_rank) wv1_p = *reinterpret_cast<const uint4*>(wp1_base + k0);
        else wv1_p = make_uint4(0u, 0u, 0u, 0u);
    };
    auto commit_st = [&](int buf) {
        sm.k.x[buf][xr][xc + 0] = make_uint2(xv_p.x, xv_p.y);
        sm.k.x[buf][xr][xc + 1] = make_uint2(xv_p.z, xv_p.w);
        sm.k.w[buf][wrow0][wc + 0] = make_uint2(wv0_p.x, wv0_p.y);
        sm.k.w[buf][wrow0][wc + 1] = make_uint2(wv0_p.z, wv0_p.w);
        sm.k.w[buf][wrow1][wc + 0] = make_uint2(wv1_p.x, wv1_p.y);
        sm.k.w[buf][wrow1][wc + 1] = make_uint2(wv1_p.z, wv1_p.w);
    };

    float g0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float g1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float g2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float g3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int g = 0; g < n_grp; ++g) {
        if (tid < 64) {
            int rb = b0 + tid;
            sm.k.sx[tid] = (rb < B) ? sx[(size_t)rb * n_grp + g] : 0.0f;
        }
        if (tid < 128) {
            int m = tid >> 5;
            int c = col0 + (tid & 31);
            sm.k.sw[tid] = (c < n_embd) ? sw[((size_t)m * n_embd + c) * n_grp + g] : 0.0f;
        }
        wmma_i8_f c0 = {0,0,0,0,0,0,0,0};
        wmma_i8_f c1 = {0,0,0,0,0,0,0,0};
        wmma_i8_f c2 = {0,0,0,0,0,0,0,0};
        wmma_i8_f c3 = {0,0,0,0,0,0,0,0};
        prefetch_st(g * grp_k);
        commit_st(0);
        __syncthreads();
        for (int st = 0; st < steps_per_g; ++st) {
            int cur = st & 1, nxt = cur ^ 1;
            if (st + 1 < steps_per_g) prefetch_st(g * grp_k + (st + 1) * 64);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = ks * 2 + half;
                uint2 xu = sm.k.x[cur][xm][ko];
                wmma_i2_f ax = {(int32_t)xu.x, (int32_t)xu.y};
                uint2 w0u = sm.k.w[cur][0 * 32 + wc0][ko];
                uint2 w1u = sm.k.w[cur][1 * 32 + wc0][ko];
                uint2 w2u = sm.k.w[cur][2 * 32 + wc0][ko];
                uint2 w3u = sm.k.w[cur][3 * 32 + wc0][ko];
                wmma_i2_f b0v = {(int32_t)w0u.x, (int32_t)w0u.y};
                wmma_i2_f b1v = {(int32_t)w1u.x, (int32_t)w1u.y};
                wmma_i2_f b2v = {(int32_t)w2u.x, (int32_t)w2u.y};
                wmma_i2_f b3v = {(int32_t)w3u.x, (int32_t)w3u.y};
                c0 = rad_wmma_i32_16x16x16_iu8(true, ax, true, b0v, c0, false);
                c1 = rad_wmma_i32_16x16x16_iu8(true, ax, true, b1v, c1, false);
                c2 = rad_wmma_i32_16x16x16_iu8(true, ax, true, b2v, c2, false);
                c3 = rad_wmma_i32_16x16x16_iu8(true, ax, true, b3v, c3, false);
            }
            if (st + 1 < steps_per_g) { commit_st(nxt); __syncthreads(); }
        }
        float sw0 = sm.k.sw[0 * 32 + c_loc];
        float sw1 = sm.k.sw[1 * 32 + c_loc];
        float sw2 = sm.k.sw[2 * 32 + c_loc];
        float sw3 = sm.k.sw[3 * 32 + c_loc];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sxv = sm.k.sx[lm + i];
            g0[i] = fmaf((float)c0[i], sw0 * sxv, g0[i]);
            g1[i] = fmaf((float)c1[i], sw1 * sxv, g1[i]);
            g2[i] = fmaf((float)c2[i], sw2 * sxv, g2[i]);
            g3[i] = fmaf((float)c3[i], sw3 * sxv, g3[i]);
        }
        if (g + 1 < n_grp) __syncthreads();
    }
    __syncthreads();

    if constexpr (NormBf16) {
        const uint16_t* nb16 = reinterpret_cast<const uint16_t*>(norm_buf);
        int m_ld = lane >> 3;
        int c4_ld = (lane & 7) << 2;
        for (int lt = wid; lt < cnt; lt += 8) {
            const uint16_t* src = nb16 + ((size_t)(b0 + lt) * 4u + (size_t)m_ld) * (size_t)n_embd + (size_t)(col0 + c4_ld);
            *reinterpret_cast<uint2*>(&sm.ep.nb16[lt][m_ld][c4_ld]) = *reinterpret_cast<const uint2*>(src);
        }
        __syncthreads();
    }

    if (c_glob < n_embd) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = lm + i;
            if (lt < cnt) {
                float n0, n1, n2, n3;
                if constexpr (NormBf16) {
                    n0 = __uint_as_float((uint32_t)sm.ep.nb16[lt][0][c_loc] << 16);
                    n1 = __uint_as_float((uint32_t)sm.ep.nb16[lt][1][c_loc] << 16);
                    n2 = __uint_as_float((uint32_t)sm.ep.nb16[lt][2][c_loc] << 16);
                    n3 = __uint_as_float((uint32_t)sm.ep.nb16[lt][3][c_loc] << 16);
                } else {
                    size_t nb_base = (size_t)(b0 + lt) * 4u * (size_t)n_embd + (size_t)c_glob;
                    n0 = norm_buf[nb_base + 0u * (size_t)n_embd];
                    n1 = norm_buf[nb_base + 1u * (size_t)n_embd];
                    n2 = norm_buf[nb_base + 2u * (size_t)n_embd];
                    n3 = norm_buf[nb_base + 3u * (size_t)n_embd];
                }
                float s0 = n0 / (1.0f + __expf(-g0[i]));
                float s1 = n1 / (1.0f + __expf(-g1[i]));
                float s2 = n2 / (1.0f + __expf(-g2[i]));
                float s3 = n3 / (1.0f + __expf(-g3[i]));
                sm.ep.out[lt][c_loc] = 0.25f * ((s0 + s1) + (s2 + s3));
            }
        }
    }
    __syncthreads();

    int nblk_out = n_embd >> 5;
    for (int lt = wid; lt < cnt; lt += 8) {
        int c_g = col0 + lane;
        float v = (c_g < n_embd) ? sm.ep.out[lt][lane] : 0.0f;
        if (write_q8 == 3 && dst != nullptr && c_g < n_embd) {
            uint16_t* bd = reinterpret_cast<uint16_t*>(dst);
            uint32_t u = __float_as_uint(v);
            bd[(size_t)(b0 + lt) * n_embd + c_g] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        } else {
            if (write_q8 != 2 && dst != nullptr && c_g < n_embd) {
                dst[(size_t)(b0 + lt) * n_embd + c_g] = v;
            }
            if (write_q8 != 0 && q8_out != nullptr) {
                w8_store_q8_1_warp(q8_out + (size_t)(b0 + lt) * nblk_out + col_tile, v, lane);
            }
        }
    }
}
#endif

#if !RAD_ROCM_IS_GFX11
static __device__ __forceinline__ float ring_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

static __device__ __forceinline__ float ring_warp_max32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

static __device__ __forceinline__ float4 ring_load4_bf16(const uint2* p, int i) {
    uint2 u = p[i];
    return make_float4(
        __uint_as_float((u.x & 0xFFFFu) << 16),
        __uint_as_float(u.x & 0xFFFF0000u),
        __uint_as_float((u.y & 0xFFFFu) << 16),
        __uint_as_float(u.y & 0xFFFF0000u)
    );
}

static __device__ __forceinline__ void ring_store4_bf16(uint2* p, int i, float4 v) {
    uint32_t a = (__float_as_uint(v.x) + 0x7FFFu + ((__float_as_uint(v.x) >> 16) & 1u)) >> 16;
    uint32_t b = (__float_as_uint(v.y) + 0x7FFFu + ((__float_as_uint(v.y) >> 16) & 1u)) >> 16;
    uint32_t c = (__float_as_uint(v.z) + 0x7FFFu + ((__float_as_uint(v.z) >> 16) & 1u)) >> 16;
    uint32_t d = (__float_as_uint(v.w) + 0x7FFFu + ((__float_as_uint(v.w) >> 16) & 1u)) >> 16;
    p[i] = make_uint2((a & 0xFFFFu) | (b << 16), (c & 0xFFFFu) | (d << 16));
}

template<int NormMode>
__launch_bounds__(256, 2)
__global__ void rocm_hc_up_collapse_fp8_wmma_k(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    const float* __restrict__ norm_buf,
    const float* __restrict__ norm_sx,
    float* __restrict__ dst,
    q8_1_blk_w8* __restrict__ q8_out,
    int n_embd, int low_rank, int B, int write_q8)
{
    int col_tile = blockIdx.x;
    int col0 = col_tile * 32;
    int b0 = blockIdx.y * 64;
    if (col0 >= n_embd || b0 >= B) return;
    int cnt = min(64, B - b0);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = wid >> 1;
    int wn = wid & 1;
    int n_steps = low_rank >> 6;

    __shared__ __align__(16) union {
        struct {
            uint2 x[64][9];
            uint2 w[128][9];
        } k;
        struct {
            uint16_t nb16[64][4][32];
            float out[64][33];
        } ep;
        struct {
            uint8_t nb8[64][4][32];
            float out[64][33];
        } ep8;
    } sm;

    int xr = tid >> 2, xc = (tid & 3) * 2;
    int wr_half = tid >> 2, wc = (tid & 3) * 2;
    int rb_ld = min(b0 + xr, B - 1);
    int c_loc = wn * 16 + col;
    int c_glob = col0 + c_loc;
    int lm = wm * 16 + half * 8;
    int xm = wm * 16 + col;
    int wc0 = wn * 16 + col;
    int wrow0 = wr_half, wrow1 = 64 + wr_half;
    int wm0 = wrow0 >> 5, wc_g0 = min(col0 + (wrow0 & 31), n_embd - 1);
    int wm1 = wrow1 >> 5, wc_g1 = min(col0 + (wrow1 & 31), n_embd - 1);
    const uint8_t* xp_base = X + (size_t)rb_ld * low_rank + xc * 8;
    const uint8_t* wp0_base = W + ((size_t)wm0 * n_embd + wc_g0) * low_rank + wc * 8;
    const uint8_t* wp1_base = W + ((size_t)wm1 * n_embd + wc_g1) * low_rank + wc * 8;

    wmma_f8_v g0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v g1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v g2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v g3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint4 xv_p = *reinterpret_cast<const uint4*>(xp_base);
    uint4 w0v_p = *reinterpret_cast<const uint4*>(wp0_base);
    uint4 w1v_p = *reinterpret_cast<const uint4*>(wp1_base);
    sm.k.x[xr][xc + 0] = make_uint2(xv_p.x, xv_p.y);
    sm.k.x[xr][xc + 1] = make_uint2(xv_p.z, xv_p.w);
    sm.k.w[wrow0][wc + 0] = make_uint2(w0v_p.x, w0v_p.y);
    sm.k.w[wrow0][wc + 1] = make_uint2(w0v_p.z, w0v_p.w);
    sm.k.w[wrow1][wc + 0] = make_uint2(w1v_p.x, w1v_p.y);
    sm.k.w[wrow1][wc + 1] = make_uint2(w1v_p.z, w1v_p.w);
    __syncthreads();
    for (int st = 0; st < n_steps; ++st) {
        if (st + 1 < n_steps) {
            int k1 = (st + 1) * 64;
            xv_p = *reinterpret_cast<const uint4*>(xp_base + k1);
            w0v_p = *reinterpret_cast<const uint4*>(wp0_base + k1);
            w1v_p = *reinterpret_cast<const uint4*>(wp1_base + k1);
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 2 + half;
            uint2 xu = sm.k.x[xm][ko];
            wmma_i2_v ax = {(int32_t)xu.x, (int32_t)xu.y};
            uint2 w0u = sm.k.w[0 * 32 + wc0][ko];
            uint2 w1u = sm.k.w[1 * 32 + wc0][ko];
            uint2 w2u = sm.k.w[2 * 32 + wc0][ko];
            uint2 w3u = sm.k.w[3 * 32 + wc0][ko];
            g0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w0u.x, (int32_t)w0u.y}, g0);
            g1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w1u.x, (int32_t)w1u.y}, g1);
            g2 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w2u.x, (int32_t)w2u.y}, g2);
            g3 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w3u.x, (int32_t)w3u.y}, g3);
        }
        __syncthreads();
        if (st + 1 < n_steps) {
            sm.k.x[xr][xc + 0] = make_uint2(xv_p.x, xv_p.y);
            sm.k.x[xr][xc + 1] = make_uint2(xv_p.z, xv_p.w);
            sm.k.w[wrow0][wc + 0] = make_uint2(w0v_p.x, w0v_p.y);
            sm.k.w[wrow0][wc + 1] = make_uint2(w0v_p.z, w0v_p.w);
            sm.k.w[wrow1][wc + 0] = make_uint2(w1v_p.x, w1v_p.y);
            sm.k.w[wrow1][wc + 1] = make_uint2(w1v_p.z, w1v_p.w);
            __syncthreads();
        }
    }

    if constexpr (NormMode == 1) {
        const uint16_t* nb16 = reinterpret_cast<const uint16_t*>(norm_buf);
        int m_ld = lane >> 3;
        int c4_ld = (lane & 7) << 2;
        for (int lt = wid; lt < cnt; lt += 8) {
            const uint16_t* src = nb16 + ((size_t)(b0 + lt) * 4u + (size_t)m_ld) * (size_t)n_embd + (size_t)(col0 + c4_ld);
            *reinterpret_cast<uint2*>(&sm.ep.nb16[lt][m_ld][c4_ld]) = *reinterpret_cast<const uint2*>(src);
        }
        __syncthreads();
    } else if constexpr (NormMode == 2) {
        const uint8_t* nb8 = reinterpret_cast<const uint8_t*>(norm_buf);
        int m_ld = lane >> 3;
        int c4_ld = (lane & 7) << 2;
        for (int lt = wid; lt < cnt; lt += 8) {
            const uint8_t* src = nb8 + ((size_t)(b0 + lt) * 4u + (size_t)m_ld) * (size_t)n_embd + (size_t)(col0 + c4_ld);
            *reinterpret_cast<uint32_t*>(&sm.ep8.nb8[lt][m_ld][c4_ld]) = *reinterpret_cast<const uint32_t*>(src);
        }
        __syncthreads();
    }

    if (c_glob < n_embd) {
        float sw0 = sw[0u * (size_t)n_embd + c_glob];
        float sw1 = sw[1u * (size_t)n_embd + c_glob];
        float sw2 = sw[2u * (size_t)n_embd + c_glob];
        float sw3 = sw[3u * (size_t)n_embd + c_glob];
        for (int i = 0; i < 8; ++i) {
            int lt = lm + i;
            if (lt < cnt) {
                float sxv = sx[b0 + lt];
                float n0, n1, n2, n3;
                float out_scale = 0.25f;
                if constexpr (NormMode == 1) {
                    n0 = __uint_as_float((uint32_t)sm.ep.nb16[lt][0][c_loc] << 16);
                    n1 = __uint_as_float((uint32_t)sm.ep.nb16[lt][1][c_loc] << 16);
                    n2 = __uint_as_float((uint32_t)sm.ep.nb16[lt][2][c_loc] << 16);
                    n3 = __uint_as_float((uint32_t)sm.ep.nb16[lt][3][c_loc] << 16);
                } else if constexpr (NormMode == 2) {
                    uint32_t pk = ((uint32_t)sm.ep8.nb8[lt][0][c_loc])
                        | ((uint32_t)sm.ep8.nb8[lt][1][c_loc] << 8)
                        | ((uint32_t)sm.ep8.nb8[lt][2][c_loc] << 16)
                        | ((uint32_t)sm.ep8.nb8[lt][3][c_loc] << 24);
                    float4 nv = rad_unpack4_fp8(pk);
                    n0 = nv.x; n1 = nv.y; n2 = nv.z; n3 = nv.w;
                    out_scale = 0.25f * norm_sx[b0 + lt];
                } else {
                    size_t nb_base = (size_t)(b0 + lt) * 4u * (size_t)n_embd + (size_t)c_glob;
                    n0 = norm_buf[nb_base + 0u * (size_t)n_embd];
                    n1 = norm_buf[nb_base + 1u * (size_t)n_embd];
                    n2 = norm_buf[nb_base + 2u * (size_t)n_embd];
                    n3 = norm_buf[nb_base + 3u * (size_t)n_embd];
                }
                float s0 = n0 / (1.0f + __expf(-(g0[i] * (sw0 * sxv))));
                float s1 = n1 / (1.0f + __expf(-(g1[i] * (sw1 * sxv))));
                float s2 = n2 / (1.0f + __expf(-(g2[i] * (sw2 * sxv))));
                float s3 = n3 / (1.0f + __expf(-(g3[i] * (sw3 * sxv))));
                if constexpr (NormMode == 2) {
                    sm.ep8.out[lt][c_loc] = out_scale * ((s0 + s1) + (s2 + s3));
                } else {
                    sm.ep.out[lt][c_loc] = out_scale * ((s0 + s1) + (s2 + s3));
                }
            }
        }
    }
    __syncthreads();

    int nblk_out = n_embd >> 5;
    for (int lt = wid; lt < cnt; lt += 8) {
        int c_g = col0 + lane;
        float v = (c_g < n_embd) ? ((NormMode == 2) ? sm.ep8.out[lt][lane] : sm.ep.out[lt][lane]) : 0.0f;
        if (write_q8 == 3 && dst != nullptr && c_g < n_embd) {
            uint16_t* bd = reinterpret_cast<uint16_t*>(dst);
            uint32_t u = __float_as_uint(v);
            bd[(size_t)(b0 + lt) * n_embd + c_g] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        } else {
            if (write_q8 != 2 && dst != nullptr && c_g < n_embd) {
                dst[(size_t)(b0 + lt) * n_embd + c_g] = v;
            }
            if (write_q8 != 0 && q8_out != nullptr) {
                w8_store_q8_1_warp(q8_out + (size_t)(b0 + lt) * nblk_out + col_tile, v, lane);
            }
        }
    }
}

template<int NormMode>
__launch_bounds__(256, 2)
__global__ void rocm_hc_up_collapse_fp8_wmma_g64_k(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ X,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    const float* __restrict__ norm_buf,
    const float* __restrict__ norm_sx,
    float* __restrict__ dst,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sx_g64,
    int n_embd, int low_rank, int B)
{
    int col64_tile = blockIdx.x;
    int col64 = col64_tile * 64;
    int b0 = blockIdx.y * 64;
    if (col64 >= n_embd || b0 >= B) return;
    int cnt = min(64, B - b0);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = wid >> 1;
    int wn = wid & 1;
    int n_steps = low_rank >> 6;
    int n_grp = n_embd >> 6;

    __shared__ __align__(16) union {
        struct {
            uint2 x[64][9];
            uint2 w[128][9];
        } k;
        struct {
            uint16_t nb16[64][4][32];
        } ep;
        struct {
            uint8_t nb8[64][4][32];
        } ep8;
        float out[64][65];
    } sm;

    int xr = tid >> 2, xc = (tid & 3) * 2;
    int wr_half = tid >> 2, wc = (tid & 3) * 2;
    int rb_ld = b0 + xr;
    bool rb_ok = (rb_ld < B);
    int c_loc = wn * 16 + col;
    int lm = wm * 16 + half * 8;
    int xm = wm * 16 + col;
    int wc0 = wn * 16 + col;
    int wrow0 = wr_half, wrow1 = 64 + wr_half;
    int wm0 = wrow0 >> 5, wm1 = wrow1 >> 5;
    const uint8_t* xp_base = rb_ok ? (X + (size_t)rb_ld * low_rank + xc * 8) : X;

    float reg_out[2][8];
    for (int ch = 0; ch < 2; ++ch) {
        int col0 = col64 + ch * 32;
        int c_glob = col0 + c_loc;
        int wc_g0 = col0 + (wrow0 & 31);
        int wc_g1 = col0 + (wrow1 & 31);
        bool w0_ok = (wc_g0 < n_embd), w1_ok = (wc_g1 < n_embd);
        const uint8_t* wp0_base = w0_ok ? (W + ((size_t)wm0 * n_embd + wc_g0) * low_rank + wc * 8) : W;
        const uint8_t* wp1_base = w1_ok ? (W + ((size_t)wm1 * n_embd + wc_g1) * low_rank + wc * 8) : W;

        wmma_f8_v g0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f8_v g1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f8_v g2 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f8_v g3 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

        for (int st = 0; st < n_steps; ++st) {
            int k0 = st * 64;
            uint4 xv = rb_ok ? *reinterpret_cast<const uint4*>(xp_base + k0) : make_uint4(0u, 0u, 0u, 0u);
            uint4 w0v = w0_ok ? *reinterpret_cast<const uint4*>(wp0_base + k0) : make_uint4(0u, 0u, 0u, 0u);
            uint4 w1v = w1_ok ? *reinterpret_cast<const uint4*>(wp1_base + k0) : make_uint4(0u, 0u, 0u, 0u);
            sm.k.x[xr][xc + 0] = make_uint2(xv.x, xv.y);
            sm.k.x[xr][xc + 1] = make_uint2(xv.z, xv.w);
            sm.k.w[wrow0][wc + 0] = make_uint2(w0v.x, w0v.y);
            sm.k.w[wrow0][wc + 1] = make_uint2(w0v.z, w0v.w);
            sm.k.w[wrow1][wc + 0] = make_uint2(w1v.x, w1v.y);
            sm.k.w[wrow1][wc + 1] = make_uint2(w1v.z, w1v.w);
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = ks * 2 + half;
                uint2 xu = sm.k.x[xm][ko];
                wmma_i2_v ax = {(int32_t)xu.x, (int32_t)xu.y};
                uint2 w0u = sm.k.w[0 * 32 + wc0][ko];
                uint2 w1u = sm.k.w[1 * 32 + wc0][ko];
                uint2 w2u = sm.k.w[2 * 32 + wc0][ko];
                uint2 w3u = sm.k.w[3 * 32 + wc0][ko];
                g0 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w0u.x, (int32_t)w0u.y}, g0);
                g1 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w1u.x, (int32_t)w1u.y}, g1);
                g2 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w2u.x, (int32_t)w2u.y}, g2);
                g3 = rad_wmma_f32_16x16x16_fp8(ax, wmma_i2_v{(int32_t)w3u.x, (int32_t)w3u.y}, g3);
            }
            __syncthreads();
        }

        if constexpr (NormMode == 1) {
            const uint16_t* nb16 = reinterpret_cast<const uint16_t*>(norm_buf);
            int m_ld = lane >> 3;
            int c4_ld = (lane & 7) << 2;
            for (int lt = wid; lt < cnt; lt += 8) {
                const uint16_t* src = nb16 + ((size_t)(b0 + lt) * 4u + (size_t)m_ld) * (size_t)n_embd + (size_t)(col0 + c4_ld);
                *reinterpret_cast<uint2*>(&sm.ep.nb16[lt][m_ld][c4_ld]) = *reinterpret_cast<const uint2*>(src);
            }
            __syncthreads();
        } else if constexpr (NormMode == 2) {
            const uint8_t* nb8 = reinterpret_cast<const uint8_t*>(norm_buf);
            int m_ld = lane >> 3;
            int c4_ld = (lane & 7) << 2;
            for (int lt = wid; lt < cnt; lt += 8) {
                const uint8_t* src = nb8 + ((size_t)(b0 + lt) * 4u + (size_t)m_ld) * (size_t)n_embd + (size_t)(col0 + c4_ld);
                *reinterpret_cast<uint32_t*>(&sm.ep8.nb8[lt][m_ld][c4_ld]) = *reinterpret_cast<const uint32_t*>(src);
            }
            __syncthreads();
        }

        if (c_glob < n_embd) {
            float sw0 = sw[0u * (size_t)n_embd + c_glob];
            float sw1 = sw[1u * (size_t)n_embd + c_glob];
            float sw2 = sw[2u * (size_t)n_embd + c_glob];
            float sw3 = sw[3u * (size_t)n_embd + c_glob];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lt = lm + i;
                if (lt < cnt) {
                    float sxv = sx[b0 + lt];
                    float n0, n1, n2, n3;
                    float out_scale = 0.25f;
                    if constexpr (NormMode == 1) {
                        n0 = __uint_as_float((uint32_t)sm.ep.nb16[lt][0][c_loc] << 16);
                        n1 = __uint_as_float((uint32_t)sm.ep.nb16[lt][1][c_loc] << 16);
                        n2 = __uint_as_float((uint32_t)sm.ep.nb16[lt][2][c_loc] << 16);
                        n3 = __uint_as_float((uint32_t)sm.ep.nb16[lt][3][c_loc] << 16);
                    } else if constexpr (NormMode == 2) {
                        uint32_t pk = ((uint32_t)sm.ep8.nb8[lt][0][c_loc])
                            | ((uint32_t)sm.ep8.nb8[lt][1][c_loc] << 8)
                            | ((uint32_t)sm.ep8.nb8[lt][2][c_loc] << 16)
                            | ((uint32_t)sm.ep8.nb8[lt][3][c_loc] << 24);
                        float4 nv = rad_unpack4_fp8(pk);
                        n0 = nv.x; n1 = nv.y; n2 = nv.z; n3 = nv.w;
                        out_scale = 0.25f * norm_sx[b0 + lt];
                    } else {
                        size_t nb_base = (size_t)(b0 + lt) * 4u * (size_t)n_embd + (size_t)c_glob;
                        n0 = norm_buf[nb_base + 0u * (size_t)n_embd];
                        n1 = norm_buf[nb_base + 1u * (size_t)n_embd];
                        n2 = norm_buf[nb_base + 2u * (size_t)n_embd];
                        n3 = norm_buf[nb_base + 3u * (size_t)n_embd];
                    }
                    float s0 = n0 / (1.0f + __expf(-(g0[i] * (sw0 * sxv))));
                    float s1 = n1 / (1.0f + __expf(-(g1[i] * (sw1 * sxv))));
                    float s2 = n2 / (1.0f + __expf(-(g2[i] * (sw2 * sxv))));
                    float s3 = n3 / (1.0f + __expf(-(g3[i] * (sw3 * sxv))));
                    reg_out[ch][i] = out_scale * ((s0 + s1) + (s2 + s3));
                } else {
                    reg_out[ch][i] = 0.0f;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lt = lm + i;
        if (lt < cnt) {
            sm.out[lt][c_loc] = reg_out[0][i];
            sm.out[lt][32 + c_loc] = reg_out[1][i];
        }
    }
    __syncthreads();

    for (int lt = wid; lt < cnt; lt += 8) {
        int bt = b0 + lt;
        float f0 = sm.out[lt][lane * 2 + 0];
        float f1 = sm.out[lt][lane * 2 + 1];
        if (dst != nullptr) {
            float* dr = dst + (size_t)bt * n_embd + col64;
            dr[lane * 2 + 0] = f0;
            dr[lane * 2 + 1] = f1;
        }
        float am = fmaxf(fabsf(f0), fabsf(f1));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
        float inv = (am > 1e-12f) ? (240.0f / am) : 0.0f;
        if (lane == 0) out_sx_g64[(size_t)bt * n_grp + col64_tile] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
        float q0 = f0 * inv, q1 = f1 * inv;
        float q2 = __shfl_down(q0, 1, 32);
        float q3 = __shfl_down(q1, 1, 32);
        if ((lane & 1) == 0) {
            reinterpret_cast<int32_t*>(out_fp8 + (size_t)bt * n_embd + col64)[lane >> 1] = rad_pack4_fp8(q0, q1, q2, q3);
        }
    }
}

__global__ void rocm_bf16_to_fp8_row_1pass_k(
    const uint16_t* __restrict__ X,
    uint8_t* __restrict__ xfp8,
    float* __restrict__ sx,
    int k, int B)
{
    int r = blockIdx.x;
    if (r >= B) return;
    int tid = threadIdx.x;
    const uint4* xr = reinterpret_cast<const uint4*>(X + (size_t)r * k);
    int n8 = k >> 3;
    float m = sx[r];
    float sc = (m > 0.0f) ? (m * (1.0f / 448.0f)) : 1.0f;
    float inv = (m > 0.0f) ? (448.0f / m) : 0.0f;
    if (tid == 0) sx[r] = sc;
    uint2* dst = reinterpret_cast<uint2*>(xfp8 + (size_t)r * k);
    for (int i = tid; i < n8; i += 256) {
        uint4 v = xr[i];
        float f0 = __uint_as_float((v.x & 0xFFFFu) << 16) * inv;
        float f1 = __uint_as_float(v.x & 0xFFFF0000u) * inv;
        float f2 = __uint_as_float((v.y & 0xFFFFu) << 16) * inv;
        float f3 = __uint_as_float(v.y & 0xFFFF0000u) * inv;
        float f4 = __uint_as_float((v.z & 0xFFFFu) << 16) * inv;
        float f5 = __uint_as_float(v.z & 0xFFFF0000u) * inv;
        float f6 = __uint_as_float((v.w & 0xFFFFu) << 16) * inv;
        float f7 = __uint_as_float(v.w & 0xFFFF0000u) * inv;
        dst[i] = make_uint2((uint32_t)rad_pack4_fp8(f0, f1, f2, f3), (uint32_t)rad_pack4_fp8(f4, f5, f6, f7));
    }
}

__global__ void rocm_bf16_to_fp8_row_k(
    const uint16_t* __restrict__ X,
    uint8_t* __restrict__ xfp8,
    float* __restrict__ sx,
    int k, int B)
{
    int r = blockIdx.x;
    if (r >= B) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const uint4* xr = reinterpret_cast<const uint4*>(X + (size_t)r * k);
    int n8 = k >> 3;
    float amax = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        uint4 v = xr[i];
        float f0 = __uint_as_float((v.x & 0xFFFFu) << 16);
        float f1 = __uint_as_float(v.x & 0xFFFF0000u);
        float f2 = __uint_as_float((v.y & 0xFFFFu) << 16);
        float f3 = __uint_as_float(v.y & 0xFFFF0000u);
        float f4 = __uint_as_float((v.z & 0xFFFFu) << 16);
        float f5 = __uint_as_float(v.z & 0xFFFF0000u);
        float f6 = __uint_as_float((v.w & 0xFFFFu) << 16);
        float f7 = __uint_as_float(v.w & 0xFFFF0000u);
        float m0 = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        float m1 = fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)));
        amax = fmaxf(amax, fmaxf(m0, m1));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (tid == 0) {
        float m = sm[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, sm[w]);
        sm[0] = m;
    }
    __syncthreads();
    float m = sm[0];
    float sc = (m > 0.0f) ? (m * (1.0f / 448.0f)) : 1.0f;
    float inv = (m > 0.0f) ? (448.0f / m) : 0.0f;
    if (tid == 0) sx[r] = sc;
    uint2* dst = reinterpret_cast<uint2*>(xfp8 + (size_t)r * k);
    for (int i = tid; i < n8; i += 256) {
        uint4 v = xr[i];
        float f0 = __uint_as_float((v.x & 0xFFFFu) << 16) * inv;
        float f1 = __uint_as_float(v.x & 0xFFFF0000u) * inv;
        float f2 = __uint_as_float((v.y & 0xFFFFu) << 16) * inv;
        float f3 = __uint_as_float(v.y & 0xFFFF0000u) * inv;
        float f4 = __uint_as_float((v.z & 0xFFFFu) << 16) * inv;
        float f5 = __uint_as_float(v.z & 0xFFFF0000u) * inv;
        float f6 = __uint_as_float((v.w & 0xFFFFu) << 16) * inv;
        float f7 = __uint_as_float(v.w & 0xFFFF0000u) * inv;
        dst[i] = make_uint2((uint32_t)rad_pack4_fp8(f0, f1, f2, f3), (uint32_t)rad_pack4_fp8(f4, f5, f6, f7));
    }
}

__launch_bounds__(128, 4)
__global__ void rocm_hc_ring_inject_g4_fp8_k(
    const uint8_t* __restrict__ wd_fp8,
    const float* __restrict__ wd_sw,
    const uint8_t* __restrict__ ring_xfp8,
    const float* __restrict__ ring_sx,
    float* __restrict__ inject_g,
    int off, int cur)
{
    int b0 = blockIdx.x * 16;
    if (b0 >= cur) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int bt = b0 + col;
    bool bt_ok = (bt < cur);
    bool w_ok = (col < 4);
    const uint8_t* xp = bt_ok ? (ring_xfp8 + (size_t)bt * 8192u + (size_t)wid * 2048u + half * 8) : ring_xfp8;
    const uint8_t* wp = w_ok ? (wd_fp8 + (size_t)(256 + col) * 8192u + (size_t)wid * 2048u + half * 8) : wd_fp8;
    wmma_f8_v acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < 2048; k0 += 32) {
        uint2 xu0 = bt_ok ? *reinterpret_cast<const uint2*>(xp + k0) : make_uint2(0u, 0u);
        uint2 wu0 = w_ok ? *reinterpret_cast<const uint2*>(wp + k0) : make_uint2(0u, 0u);
        uint2 xu1 = bt_ok ? *reinterpret_cast<const uint2*>(xp + k0 + 16) : make_uint2(0u, 0u);
        uint2 wu1 = w_ok ? *reinterpret_cast<const uint2*>(wp + k0 + 16) : make_uint2(0u, 0u);
        acc = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)xu0.x, (int32_t)xu0.y}, wmma_i2_v{(int32_t)wu0.x, (int32_t)wu0.y}, acc);
        acc = rad_wmma_f32_16x16x16_fp8(wmma_i2_v{(int32_t)xu1.x, (int32_t)xu1.y}, wmma_i2_v{(int32_t)wu1.x, (int32_t)wu1.y}, acc);
    }
    __shared__ float sm[4][16][4];
    if (w_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm[wid][half * 8 + i][col] = acc[i];
        }
    }
    __syncthreads();
    if (wid == 0 && w_ok) {
        float swv = wd_sw[256 + col];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = b0 + half * 8 + i;
            if (lt < cur) {
                float sum = (sm[0][half * 8 + i][col] + sm[1][half * 8 + i][col]) + (sm[2][half * 8 + i][col] + sm[3][half * 8 + i][col]);
                float igv = sum * (swv * ring_sx[lt]) * 0.25f;
                inject_g[(size_t)(off + lt) * 4u + col] = 2.0f / (1.0f + __expf(-igv));
            }
        }
    }
}

extern "C" int rad_rocm_moe_take_pending_slots(const float* out_f32, const __half** slots_out, int* topk_out);
extern "C" void rad_rocm_moe_flush_pending_slots(hipStream_t s, const float* out_f32, int n_embd, int b_tok);

__launch_bounds__(256, 4)
__global__ void rocm_precomp_shared_gate_k(
    const float* __restrict__ norm_in,
    const float* __restrict__ gate_w,
    float* __restrict__ out_g,
    int n_embd, int b)
{
    int t = blockIdx.x;
    if (t >= b) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float4* nr4 = reinterpret_cast<const float4*>(norm_in + (size_t)t * (size_t)n_embd);
    const float4* gw4 = reinterpret_cast<const float4*>(gate_w);
    int n4 = n_embd >> 2;
    float acc = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 a = nr4[i], w = gw4[i];
        acc = fmaf(a.x, w.x, fmaf(a.y, w.y, fmaf(a.z, w.z, fmaf(a.w, w.w, acc))));
    }
    acc = ring_warp_sum32(acc);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        out_g[t] = 1.0f / (1.0f + __expf(-s));
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_hc_ring_inject_norm_fp8_k(
    const float* __restrict__ norm_in, const float* __restrict__ gate_w,
    const float* __restrict__ precomp_g,
    const float* __restrict__ sh_or_delta, const float* __restrict__ moe_accum,
    const __half* __restrict__ moe_slots_f16, int moe_topk,
    uint2* __restrict__ streams_bf16, float* __restrict__ inject_g,
    const float* __restrict__ w_norm, uint2* __restrict__ ring_norm_bf16,
    uint8_t* __restrict__ ring_xfp8, float* __restrict__ ring_sx,
    const uint8_t* __restrict__ wd_g4_fp8, const float* __restrict__ wd_g4_sw,
    int off, int cur, float eps, int with_sh)
{
    int lt = blockIdx.x;
    if (lt >= cur) return;
    int t = off + lt;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int i0 = wid * 64 + lane;
    int i1 = i0 + 32;
    __shared__ float sm[4][8];
    float g = 1.0f;
    if (with_sh) {
        if (precomp_g != nullptr) {
            g = precomp_g[t];
        } else {
            const float4* nr4 = reinterpret_cast<const float4*>(norm_in + (size_t)t * 2048u);
            const float4* gw4 = reinterpret_cast<const float4*>(gate_w);
            float4 a0 = nr4[i0], b0 = gw4[i0];
            float4 a1 = nr4[i1], b1 = gw4[i1];
            float ga = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a0.z, b0.z, fmaf(a0.w, b0.w,
                       fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, fmaf(a1.z, b1.z, a1.w * b1.w)))))));
            float ws = ring_warp_sum32(ga);
            if (lane == 0) sm[0][wid] = ws;
            __syncthreads();
            float wv = (lane < 8) ? sm[0][lane] : 0.0f;
            wv += __shfl_xor(wv, 4, 32); wv += __shfl_xor(wv, 2, 32); wv += __shfl_xor(wv, 1, 32);
            g = 1.0f / (1.0f + __expf(-__shfl(wv, 0, 32)));
            __syncthreads();
        }
    }
    const float4* s04 = reinterpret_cast<const float4*>(sh_or_delta + (size_t)t * 2048u);
    float4 d0 = s04[i0], d1 = s04[i1];
    if (with_sh) {
        if (moe_slots_f16 != nullptr) {
            size_t p_base = (size_t)t * (size_t)moe_topk;
            float4 m0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 m1 = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < moe_topk; ++k) {
                const uint2* sp = reinterpret_cast<const uint2*>(moe_slots_f16 + (p_base + (size_t)k) * 2048u);
                uint2 v0 = sp[i0], v1 = sp[i1];
                const __half2* h0 = reinterpret_cast<const __half2*>(&v0);
                const __half2* h1 = reinterpret_cast<const __half2*>(&v1);
                float2 a0 = __half22float2(h0[0]), a1 = __half22float2(h0[1]);
                float2 b0 = __half22float2(h1[0]), b1 = __half22float2(h1[1]);
                m0.x += a0.x; m0.y += a0.y; m0.z += a1.x; m0.w += a1.y;
                m1.x += b0.x; m1.y += b0.y; m1.z += b1.x; m1.w += b1.y;
            }
            d0 = make_float4(fmaf(g, d0.x, m0.x), fmaf(g, d0.y, m0.y), fmaf(g, d0.z, m0.z), fmaf(g, d0.w, m0.w));
            d1 = make_float4(fmaf(g, d1.x, m1.x), fmaf(g, d1.y, m1.y), fmaf(g, d1.z, m1.z), fmaf(g, d1.w, m1.w));
        } else {
            const float4* ma4 = reinterpret_cast<const float4*>(moe_accum + (size_t)t * 2048u);
            float4 m0 = ma4[i0], m1 = ma4[i1];
            d0 = make_float4(fmaf(g, d0.x, m0.x), fmaf(g, d0.y, m0.y), fmaf(g, d0.z, m0.z), fmaf(g, d0.w, m0.w));
            d1 = make_float4(fmaf(g, d1.x, m1.x), fmaf(g, d1.y, m1.y), fmaf(g, d1.z, m1.z), fmaf(g, d1.w, m1.w));
        }
    }
    const float* igp = inject_g + (size_t)t * 4u;
    size_t st_base4 = (size_t)t * 2048u;
    float4 vr0[4], vr1[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float ig = igp[m];
        uint2* xb = streams_bf16 + st_base4 + (size_t)m * 512u;
        float4 x0 = ring_load4_bf16(xb, i0);
        float4 x1 = ring_load4_bf16(xb, i1);
        float4 v0 = make_float4(fmaf(ig, d0.x, x0.x), fmaf(ig, d0.y, x0.y), fmaf(ig, d0.z, x0.z), fmaf(ig, d0.w, x0.w));
        float4 v1 = make_float4(fmaf(ig, d1.x, x1.x), fmaf(ig, d1.y, x1.y), fmaf(ig, d1.z, x1.z), fmaf(ig, d1.w, x1.w));
        ring_store4_bf16(xb, i0, v0);
        ring_store4_bf16(xb, i1, v1);
        vr0[m] = v0;
        vr1[m] = v1;
        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                   fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
        float ws = ring_warp_sum32(ss);
        if (lane == 0) sm[m][wid] = ws;
    }
    __syncthreads();
    size_t lbase4 = (size_t)lt * 2048u;
    float am_all = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float wv = (lane < 8) ? sm[m][lane] : 0.0f;
        wv += __shfl_xor(wv, 4, 32); wv += __shfl_xor(wv, 2, 32); wv += __shfl_xor(wv, 1, 32);
        float iv = rsqrtf(__shfl(wv, 0, 32) * (1.0f / 2048.0f) + eps);
        const float4* w4 = reinterpret_cast<const float4*>(w_norm + (size_t)m * 2048u);
        float4 w0 = w4[i0], w1 = w4[i1];
        float4 o0 = make_float4(vr0[m].x * iv * w0.x, vr0[m].y * iv * w0.y, vr0[m].z * iv * w0.z, vr0[m].w * iv * w0.w);
        float4 o1 = make_float4(vr1[m].x * iv * w1.x, vr1[m].y * iv * w1.y, vr1[m].z * iv * w1.z, vr1[m].w * iv * w1.w);
        if (ring_norm_bf16 != nullptr) {
            uint2* yb = ring_norm_bf16 + lbase4 + (size_t)m * 512u;
            ring_store4_bf16(yb, i0, o0);
            ring_store4_bf16(yb, i1, o1);
        }
        vr0[m] = o0;
        vr1[m] = o1;
        float am = fmaxf(fmaxf(fabsf(o0.x), fabsf(o0.y)), fmaxf(fabsf(o0.z), fabsf(o0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(o1.x), fabsf(o1.y)), fmaxf(fabsf(o1.z), fabsf(o1.w))));
        am_all = fmaxf(am_all, am);
    }
    am_all = ring_warp_max32(am_all);
    __syncthreads();
    if (lane == 0) sm[0][wid] = am_all;
    __syncthreads();
    float am = (lane < 8) ? sm[0][lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv_sc = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    if (tid == 0) ring_sx[lt] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
    size_t xbase = (size_t)lt * 8192u;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        int32_t* xdst4 = reinterpret_cast<int32_t*>(ring_xfp8 + xbase + (size_t)m * 2048u);
        xdst4[i0] = rad_pack4_fp8(vr0[m].x * inv_sc, vr0[m].y * inv_sc, vr0[m].z * inv_sc, vr0[m].w * inv_sc);
        xdst4[i1] = rad_pack4_fp8(vr1[m].x * inv_sc, vr1[m].y * inv_sc, vr1[m].z * inv_sc, vr1[m].w * inv_sc);
    }
    if (wd_g4_fp8 != nullptr) {
        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t* wr = reinterpret_cast<const uint32_t*>(wd_g4_fp8 + (size_t)r * 8192u);
            float s = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                float4 wf0 = rad_unpack4_fp8(wr[(size_t)m * 512u + i0]);
                float4 wf1 = rad_unpack4_fp8(wr[(size_t)m * 512u + i1]);
                s = fmaf(vr0[m].x, wf0.x, fmaf(vr0[m].y, wf0.y, fmaf(vr0[m].z, wf0.z, fmaf(vr0[m].w, wf0.w, s))));
                s = fmaf(vr1[m].x, wf1.x, fmaf(vr1[m].y, wf1.y, fmaf(vr1[m].z, wf1.z, fmaf(vr1[m].w, wf1.w, s))));
            }
            gacc[r] = ring_warp_sum32(s);
        }
        __syncthreads();
        if (lane == 0) {
            sm[0][wid] = gacc[0];
            sm[1][wid] = gacc[1];
            sm[2][wid] = gacc[2];
            sm[3][wid] = gacc[3];
        }
        __syncthreads();
        if (wid < 4) {
            float wv = (lane < 8) ? sm[wid][lane] : 0.0f;
            wv += __shfl_xor(wv, 4, 32);
            wv += __shfl_xor(wv, 2, 32);
            wv += __shfl_xor(wv, 1, 32);
            if (lane == 0) {
                float igv = wv * wd_g4_sw[wid] * 0.25f;
                inject_g[(size_t)t * 4u + wid] = 2.0f / (1.0f + __expf(-igv));
            }
        }
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_hc_ring_silu_inject_fp8_k(
    const float* __restrict__ down_out, float* __restrict__ inject_g,
    uint8_t* __restrict__ lr_xfp8, float* __restrict__ lr_sx,
    int down_n_out, int off, int cur)
{
    int lt = blockIdx.x;
    if (lt >= cur) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float* dp = down_out + (size_t)lt * (size_t)down_n_out;
    float val = dp[tid] * 0.25f;
    float v = val / (1.0f + __expf(-val));
    __shared__ float sm[8];
    float wm = ring_warp_max32(fabsf(v));
    if (lane == 0) sm[wid] = wm;
    __syncthreads();
    float am = (lane < 8) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float inv_sc = (am > 1e-12f) ? (240.0f / am) : 0.0f;
    float vs0 = v * inv_sc;
    float vs1 = __shfl_down(vs0, 1, 32);
    float vs2 = __shfl_down(vs0, 2, 32);
    float vs3 = __shfl_down(vs0, 3, 32);
    if ((lane & 3) == 0) {
        reinterpret_cast<int32_t*>(lr_xfp8 + (size_t)lt * 256u)[tid >> 2] = rad_pack4_fp8(vs0, vs1, vs2, vs3);
    }
    if (tid == 0) lr_sx[lt] = (am > 1e-12f) ? (am * (1.0f / 240.0f)) : 0.0f;
    if (down_n_out > 256 && tid < 4) {
        float igv = dp[256 + tid] * 0.25f;
        inject_g[(size_t)(off + lt) * 4u + tid] = 2.0f / (1.0f + __expf(-igv));
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_hc_ring_inject_norm_i8_k(
    const float* __restrict__ norm_in, const float* __restrict__ gate_w,
    const float* __restrict__ sh_or_delta, const float* __restrict__ moe_accum,
    uint2* __restrict__ streams_bf16, const float* __restrict__ inject_g,
    const float* __restrict__ w_norm, uint2* __restrict__ ring_norm_bf16,
    int8_t* __restrict__ ring_xi8, float* __restrict__ ring_sx,
    int off, int cur, float eps, int with_sh)
{
    int lt = blockIdx.x;
    if (lt >= cur) return;
    int t = off + lt;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int i0 = wid * 64 + lane;
    int i1 = i0 + 32;
    __shared__ float sm[4][8];
    float g = 1.0f;
    if (with_sh) {
        const float4* nr4 = reinterpret_cast<const float4*>(norm_in + (size_t)t * 2048u);
        const float4* gw4 = reinterpret_cast<const float4*>(gate_w);
        float4 a0 = nr4[i0], b0 = gw4[i0];
        float4 a1 = nr4[i1], b1 = gw4[i1];
        float ga = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a0.z, b0.z, fmaf(a0.w, b0.w,
                   fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, fmaf(a1.z, b1.z, a1.w * b1.w)))))));
        float ws = ring_warp_sum32(ga);
        if (lane == 0) sm[0][wid] = ws;
        __syncthreads();
        float wv = (lane < 8) ? sm[0][lane] : 0.0f;
        wv += __shfl_xor(wv, 4, 32); wv += __shfl_xor(wv, 2, 32); wv += __shfl_xor(wv, 1, 32);
        g = 1.0f / (1.0f + __expf(-__shfl(wv, 0, 32)));
        __syncthreads();
    }
    const float4* s04 = reinterpret_cast<const float4*>(sh_or_delta + (size_t)t * 2048u);
    float4 d0 = s04[i0], d1 = s04[i1];
    if (with_sh) {
        const float4* ma4 = reinterpret_cast<const float4*>(moe_accum + (size_t)t * 2048u);
        float4 m0 = ma4[i0], m1 = ma4[i1];
        d0 = make_float4(fmaf(g, d0.x, m0.x), fmaf(g, d0.y, m0.y), fmaf(g, d0.z, m0.z), fmaf(g, d0.w, m0.w));
        d1 = make_float4(fmaf(g, d1.x, m1.x), fmaf(g, d1.y, m1.y), fmaf(g, d1.z, m1.z), fmaf(g, d1.w, m1.w));
    }
    const float* igp = inject_g + (size_t)t * 4u;
    size_t st_base4 = (size_t)t * 2048u;
    float4 vr0[4], vr1[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float ig = igp[m];
        uint2* xb = streams_bf16 + st_base4 + (size_t)m * 512u;
        float4 x0 = ring_load4_bf16(xb, i0);
        float4 x1 = ring_load4_bf16(xb, i1);
        float4 v0 = make_float4(fmaf(ig, d0.x, x0.x), fmaf(ig, d0.y, x0.y), fmaf(ig, d0.z, x0.z), fmaf(ig, d0.w, x0.w));
        float4 v1 = make_float4(fmaf(ig, d1.x, x1.x), fmaf(ig, d1.y, x1.y), fmaf(ig, d1.z, x1.z), fmaf(ig, d1.w, x1.w));
        ring_store4_bf16(xb, i0, v0);
        ring_store4_bf16(xb, i1, v1);
        vr0[m] = v0;
        vr1[m] = v1;
        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                   fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
        float ws = ring_warp_sum32(ss);
        if (lane == 0) sm[m][wid] = ws;
    }
    __syncthreads();
    size_t lbase4 = (size_t)lt * 2048u;
    size_t xbase = (size_t)lt * 8192u;
    size_t sbase = (size_t)lt * 32u;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float wv = (lane < 8) ? sm[m][lane] : 0.0f;
        wv += __shfl_xor(wv, 4, 32); wv += __shfl_xor(wv, 2, 32); wv += __shfl_xor(wv, 1, 32);
        float iv = rsqrtf(__shfl(wv, 0, 32) * (1.0f / 2048.0f) + eps);
        const float4* w4 = reinterpret_cast<const float4*>(w_norm + (size_t)m * 2048u);
        float4 w0 = w4[i0], w1 = w4[i1];
        float4 o0 = make_float4(vr0[m].x * iv * w0.x, vr0[m].y * iv * w0.y, vr0[m].z * iv * w0.z, vr0[m].w * iv * w0.w);
        float4 o1 = make_float4(vr1[m].x * iv * w1.x, vr1[m].y * iv * w1.y, vr1[m].z * iv * w1.z, vr1[m].w * iv * w1.w);
        if (ring_norm_bf16 != nullptr) {
            uint2* yb = ring_norm_bf16 + lbase4 + (size_t)m * 512u;
            ring_store4_bf16(yb, i0, o0);
            ring_store4_bf16(yb, i1, o1);
        }
        float am = fmaxf(fmaxf(fabsf(o0.x), fabsf(o0.y)), fmaxf(fabsf(o0.z), fabsf(o0.w)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(o1.x), fabsf(o1.y)), fmaxf(fabsf(o1.z), fabsf(o1.w))));
        am = ring_warp_max32(am);
        float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 1e-12f;
        float inv_sc = (am > 1e-12f) ? (127.0f / am) : 0.0f;
        if (lane == 0) ring_sx[sbase + m * 8 + wid] = sc;
        int32_t* xdst4 = reinterpret_cast<int32_t*>(ring_xi8 + xbase + (size_t)m * 2048u);
        int q0x = max(-127, min(127, __float2int_rn(o0.x * inv_sc)));
        int q0y = max(-127, min(127, __float2int_rn(o0.y * inv_sc)));
        int q0z = max(-127, min(127, __float2int_rn(o0.z * inv_sc)));
        int q0w = max(-127, min(127, __float2int_rn(o0.w * inv_sc)));
        xdst4[i0] = (q0x & 0xFF) | ((q0y & 0xFF) << 8) | ((q0z & 0xFF) << 16) | ((q0w & 0xFF) << 24);
        int q1x = max(-127, min(127, __float2int_rn(o1.x * inv_sc)));
        int q1y = max(-127, min(127, __float2int_rn(o1.y * inv_sc)));
        int q1z = max(-127, min(127, __float2int_rn(o1.z * inv_sc)));
        int q1w = max(-127, min(127, __float2int_rn(o1.w * inv_sc)));
        xdst4[i1] = (q1x & 0xFF) | ((q1y & 0xFF) << 8) | ((q1z & 0xFF) << 16) | ((q1w & 0xFF) << 24);
    }
}

__launch_bounds__(256, 4)
__global__ void rocm_hc_ring_silu_inject_i8_k(
    const float* __restrict__ down_out, float* __restrict__ inject_g,
    int8_t* __restrict__ lr_xi8, float* __restrict__ lr_sx,
    int down_n_out, int off, int cur)
{
    int lt = blockIdx.x;
    if (lt >= cur) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float* dp = down_out + (size_t)lt * (size_t)down_n_out;
    float val = dp[tid] * 0.25f;
    float v = val / (1.0f + __expf(-val));
    __shared__ float sm[8];
    float wm = ring_warp_max32(fabsf(v));
    if (lane == 0) sm[wid] = wm;
    __syncthreads();
    float am = (lane < 8) ? sm[lane] : 0.0f;
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = __shfl(am, 0, 32);
    float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 1e-12f;
    float inv_sc = (am > 1e-12f) ? (127.0f / am) : 0.0f;
    lr_xi8[(size_t)lt * 256u + tid] = (int8_t)max(-127, min(127, __float2int_rn(v * inv_sc)));
    if (tid == 0) lr_sx[lt] = sc;
    if (tid < 4) {
        float igv = dp[256 + tid] * 0.25f;
        inject_g[(size_t)(off + lt) * 4u + tid] = 2.0f / (1.0f + __expf(-igv));
    }
}
#endif

extern "C" {

static int8_t* g_rocm_hc_lr_xi8 = nullptr;
static size_t g_rocm_hc_lr_xi8_cap = 0;
static float* g_rocm_hc_lr_sx = nullptr;
static size_t g_rocm_hc_lr_sx_cap = 0;
static int8_t* g_rocm_cap_xi8 = nullptr;
static float* g_rocm_cap_sx = nullptr;
static constexpr size_t kCapXi8Bytes = 64ULL * 24576ULL;
static constexpr size_t kCapSxElems = 64ULL * 64ULL;
static uint2* g_rocm_ring_norm_bf16 = nullptr;
static int8_t* g_rocm_ring_xi8 = nullptr;
static float* g_rocm_ring_sx = nullptr;
static float* g_rocm_ring_down = nullptr;
static int g_rocm_ring_cap = 0;

static int rocm_ring_tile_cfg() {
    static int tile = -1;
    if (tile < 0) {
        const char* ev = getenv("RAD_RING_TILE");
        int v = (ev && ev[0]) ? atoi(ev) : 2048;
        if (v < 512) v = 512;
        if (v > 4096) v = 4096;
        tile = (v + 63) & ~63;
    }
    return tile;
}

void* rad_rocm_get_hc_streams_bf16(const float* streams);

int rad_rocm_get_hc_norm_bf16(const float* p);
void rad_rocm_set_hc_norm_bf16(const float* p);

int rad_rocm_hc_up_collapse_w8a8(
    hipStream_t s, const uint8_t* w_up, int is_q8, const void* xq,
    const float* norm_buf, float* dst, void* q8_out,
    int n_embd, int low_rank, int hc_mult, int b, int write_q8)
{
#if RAD_ROCM_IS_GFX11
    (void)s; (void)w_up; (void)is_q8; (void)xq; (void)norm_buf; (void)dst; (void)q8_out;
    (void)n_embd; (void)low_rank; (void)hc_mult; (void)b; (void)write_q8;
    return 1;
#else
    if (rocm_w8_disabled() || hc_mult != 4 || b <= 16 || (n_embd & 31) != 0 || (low_rank & 63) != 0) return 1;
    if (rocm_is_capturing(s)) return 1;
    bool want_fp8 = rocm_fp8_gemm_enabled() != 0;
    RocmW8Entry we;
    if (!rocm_get_w_as_i8(s, w_up, n_embd * 4, low_rank, is_q8 != 0, we, want_fp8)) return 1;
    int n_grp = we.n_grp;
    size_t need_x = (size_t)b * (size_t)low_rank;
    size_t need_sx = (size_t)b * (size_t)n_grp;
    if (need_x > g_rocm_hc_lr_xi8_cap) {
        if (g_rocm_hc_lr_xi8) { (void)hipFree(g_rocm_hc_lr_xi8); g_rocm_hc_lr_xi8 = nullptr; g_rocm_hc_lr_xi8_cap = 0; }
        if (hipMalloc(&g_rocm_hc_lr_xi8, need_x) != hipSuccess) return 1;
        g_rocm_hc_lr_xi8_cap = need_x;
    }
    if (need_sx > g_rocm_hc_lr_sx_cap) {
        if (g_rocm_hc_lr_sx) { (void)hipFree(g_rocm_hc_lr_sx); g_rocm_hc_lr_sx = nullptr; g_rocm_hc_lr_sx_cap = 0; }
        if (hipMalloc(&g_rocm_hc_lr_sx, need_sx * sizeof(float)) != hipSuccess) return 1;
        g_rocm_hc_lr_sx_cap = need_sx;
    }
    if (we.is_fp8) {
        rocm_q8_1_to_fp8_row_k<<<b, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(xq), reinterpret_cast<uint8_t*>(g_rocm_hc_lr_xi8), g_rocm_hc_lr_sx, low_rank, b);
    } else if (n_grp > 1) {
        rocm_q8_1_to_i8_g256_k<<<b, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(xq), g_rocm_hc_lr_xi8, g_rocm_hc_lr_sx, low_rank, b);
    } else {
        rocm_q8_1_to_i8_row_k<<<b, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(xq), g_rocm_hc_lr_xi8, g_rocm_hc_lr_sx, low_rank, b);
    }
    if (write_q8 != 0 && q8_out != nullptr) rad_rocm_invalidate_xi8(q8_out);
    int nbf16 = rad_rocm_get_hc_norm_bf16(norm_buf);
    rad_rocm_set_hc_norm_bf16(nullptr);
    if (we.is_fp8) {
        if (nbf16) {
            rocm_hc_up_collapse_fp8_wmma_k<1><<<dim3((n_embd + 31) / 32, (b + 63) / 64), dim3(256), 0, s>>>(
                reinterpret_cast<const uint8_t*>(we.w), reinterpret_cast<const uint8_t*>(g_rocm_hc_lr_xi8), we.sw, g_rocm_hc_lr_sx, norm_buf, nullptr, dst, reinterpret_cast<q8_1_blk_w8*>(q8_out), n_embd, low_rank, b, write_q8);
        } else {
            rocm_hc_up_collapse_fp8_wmma_k<0><<<dim3((n_embd + 31) / 32, (b + 63) / 64), dim3(256), 0, s>>>(
                reinterpret_cast<const uint8_t*>(we.w), reinterpret_cast<const uint8_t*>(g_rocm_hc_lr_xi8), we.sw, g_rocm_hc_lr_sx, norm_buf, nullptr, dst, reinterpret_cast<q8_1_blk_w8*>(q8_out), n_embd, low_rank, b, write_q8);
        }
        return 0;
    }
    if (nbf16) {
        rocm_hc_up_collapse_w8a8_wmma_k<true><<<dim3((n_embd + 31) / 32, (b + 63) / 64), dim3(256), 0, s>>>(
            we.w, g_rocm_hc_lr_xi8, we.sw, g_rocm_hc_lr_sx, norm_buf, dst, reinterpret_cast<q8_1_blk_w8*>(q8_out), n_embd, low_rank, b, write_q8);
    } else {
        rocm_hc_up_collapse_w8a8_wmma_k<false><<<dim3((n_embd + 31) / 32, (b + 63) / 64), dim3(256), 0, s>>>(
            we.w, g_rocm_hc_lr_xi8, we.sw, g_rocm_hc_lr_sx, norm_buf, dst, reinterpret_cast<q8_1_blk_w8*>(q8_out), n_embd, low_rank, b, write_q8);
    }
    return 0;
#endif
}

void rad_llm_precompute_shared_gate(hipStream_t s, const float* norm_in, const float* gate_w, int n_embd, int b) {
#if RAD_ROCM_IS_GFX11
    (void)s; (void)norm_in; (void)gate_w; (void)n_embd; (void)b;
#else
    if (!norm_in || !gate_w || b < 256 || (n_embd & 3) != 0 || rocm_is_capturing(s)) return;
    if (b > g_rocm_precomp_sh_g_cap) {
        int alloc = b > 8192 ? b : 8192;
        if (g_rocm_precomp_sh_g) { (void)hipFree(g_rocm_precomp_sh_g); g_rocm_precomp_sh_g = nullptr; g_rocm_precomp_sh_g_cap = 0; }
        if (hipMalloc(&g_rocm_precomp_sh_g, (size_t)alloc * sizeof(float)) != hipSuccess) return;
        g_rocm_precomp_sh_g_cap = alloc;
    }
    rocm_precomp_shared_gate_k<<<dim3(b), dim3(256), 0, s>>>(norm_in, gate_w, g_rocm_precomp_sh_g, n_embd, b);
    g_rocm_sh_g_norm = norm_in;
    g_rocm_sh_g_w = gate_w;
    g_rocm_sh_g_b = b;
#endif
}

int rad_rocm_try_prep_fp8_buf(hipStream_t s, const void* tag, int k, int B, uint8_t** out_fp8, float** out_sx);
int rad_rocm_try_prep_fp8_g64_buf(hipStream_t s, const void* tag, int k, int B, uint8_t** out_fp8, float** out_sx);

int rad_llm_hc_ring_prefill(
    hipStream_t s, int is_shared_moe,
    const float* norm_in, const float* gate_w, const float* delta_or_sh, const float* moe_accum,
    float* streams, float* inject_g, const float* w_norm,
    const uint8_t* w_down, int down_is_q8, int down_n_out, int low_rank,
    const uint8_t* w_up, int up_is_q8,
    float* dst, void* q8_out, int n_embd, int hc_mult, int b, float eps, int skip_f32_dst)
{
#if RAD_ROCM_IS_GFX11
    (void)s; (void)is_shared_moe; (void)norm_in; (void)gate_w; (void)delta_or_sh; (void)moe_accum;
    (void)streams; (void)inject_g; (void)w_norm; (void)w_down; (void)down_is_q8; (void)down_n_out;
    (void)low_rank; (void)w_up; (void)up_is_q8; (void)dst; (void)q8_out; (void)n_embd;
    (void)hc_mult; (void)b; (void)eps; (void)skip_f32_dst;
    return 1;
#else
    if (rocm_w8_disabled() || rocm_is_capturing(s)) {
        if (is_shared_moe) rad_rocm_moe_flush_pending_slots(s, moe_accum, n_embd, b);
        return 1;
    }
    static int hc_ring_min_b = -1;
    if (hc_ring_min_b < 0) {
        const char* ev = getenv("RAD_HC_RING_MIN_B");
        hc_ring_min_b = (ev && ev[0]) ? atoi(ev) : 32;
    }
    if (b < hc_ring_min_b || n_embd != 2048 || hc_mult != 4 || low_rank != 256 || down_n_out < 260 || down_n_out > 384 || q8_out == nullptr) {
        if (is_shared_moe) rad_rocm_moe_flush_pending_slots(s, moe_accum, n_embd, b);
        return 1;
    }
    uint2* sb16 = reinterpret_cast<uint2*>(rad_rocm_get_hc_streams_bf16(streams));
    if (sb16 == nullptr) {
        if (is_shared_moe) rad_rocm_moe_flush_pending_slots(s, moe_accum, n_embd, b);
        return 1;
    }
    bool want_fp8 = rocm_fp8_gemm_enabled() != 0;
    RocmW8Entry wd, wu;
    if (!rocm_get_w_as_i8(s, w_down, down_n_out, 8192, down_is_q8 != 0, wd, want_fp8) || wd.w == g_rocm_tmp_wi8) {
        if (is_shared_moe) rad_rocm_moe_flush_pending_slots(s, moe_accum, n_embd, b);
        return 1;
    }
    if (!rocm_get_w_as_i8(s, w_up, 8192, 256, up_is_q8 != 0, wu, want_fp8)) {
        if (is_shared_moe) rad_rocm_moe_flush_pending_slots(s, moe_accum, n_embd, b);
        return 1;
    }
    const __half* pending_moe_slots = nullptr;
    int pending_moe_topk = 0;
    if (is_shared_moe) {
        if (wd.is_fp8 && wu.is_fp8) {
            rad_rocm_moe_take_pending_slots(moe_accum, &pending_moe_slots, &pending_moe_topk);
        } else {
            rad_rocm_moe_flush_pending_slots(s, moe_accum, n_embd, b);
        }
    }
    int ring_tile = rocm_ring_tile_cfg();
    if (ring_tile > b) ring_tile = (b + 63) & ~63;
    if (ring_tile > g_rocm_ring_cap) {
        int alloc_rt = rocm_ring_tile_cfg();
        if (g_rocm_ring_norm_bf16) { (void)hipFree(g_rocm_ring_norm_bf16); g_rocm_ring_norm_bf16 = nullptr; }
        if (g_rocm_ring_xi8) { (void)hipFree(g_rocm_ring_xi8); g_rocm_ring_xi8 = nullptr; }
        if (g_rocm_ring_sx) { (void)hipFree(g_rocm_ring_sx); g_rocm_ring_sx = nullptr; }
        if (g_rocm_ring_down) { (void)hipFree(g_rocm_ring_down); g_rocm_ring_down = nullptr; }
        g_rocm_ring_cap = 0;
        if (hipMalloc(&g_rocm_ring_norm_bf16, (size_t)alloc_rt * 4u * 512u * sizeof(uint2)) != hipSuccess) return 1;
        if (hipMalloc(&g_rocm_ring_xi8, (size_t)alloc_rt * 8192u) != hipSuccess) return 1;
        if (hipMalloc(&g_rocm_ring_sx, (size_t)alloc_rt * 32u * sizeof(float)) != hipSuccess) return 1;
        if (hipMalloc(&g_rocm_ring_down, (size_t)alloc_rt * 384u * sizeof(float)) != hipSuccess) return 1;
        g_rocm_ring_cap = alloc_rt;
    }
    size_t need_lr_x = (size_t)ring_tile * 256u;
    size_t need_lr_sx = (size_t)ring_tile;
    if (need_lr_x > g_rocm_hc_lr_xi8_cap) {
        if (g_rocm_hc_lr_xi8) { (void)hipFree(g_rocm_hc_lr_xi8); g_rocm_hc_lr_xi8 = nullptr; g_rocm_hc_lr_xi8_cap = 0; }
        if (hipMalloc(&g_rocm_hc_lr_xi8, need_lr_x) != hipSuccess) return 1;
        g_rocm_hc_lr_xi8_cap = need_lr_x;
    }
    if (need_lr_sx > g_rocm_hc_lr_sx_cap) {
        if (g_rocm_hc_lr_sx) { (void)hipFree(g_rocm_hc_lr_sx); g_rocm_hc_lr_sx = nullptr; g_rocm_hc_lr_sx_cap = 0; }
        if (hipMalloc(&g_rocm_hc_lr_sx, need_lr_sx * sizeof(float)) != hipSuccess) return 1;
        g_rocm_hc_lr_sx_cap = need_lr_sx;
    }
    rad_rocm_set_hc_norm_bf16(nullptr);
    rad_rocm_invalidate_xi8(q8_out);
    uint8_t* direct_fp8 = nullptr;
    float* direct_sx = nullptr;
    bool use_direct_fp8 = false;
    if (wd.is_fp8 && wu.is_fp8 && b >= 256 && !g_rocm_q4_i8_full) {
        static int hc_direct_fp8 = -1;
        if (hc_direct_fp8 < 0) {
            const char* ev = getenv("RAD_HC_DIRECT_FP8");
            hc_direct_fp8 = (ev && ev[0] != '0') ? 1 : 0;
        }
        if (hc_direct_fp8 && rad_rocm_try_prep_fp8_g64_buf(s, q8_out, 2048, b, &direct_fp8, &direct_sx)) {
            use_direct_fp8 = true;
        }
    }
    int wq8 = use_direct_fp8 ? ((skip_f32_dst != 0) ? 3 : 0) : ((skip_f32_dst != 0) ? 2 : 1);
    static int ring_norm_fp8_cfg = -1;
    if (ring_norm_fp8_cfg < 0) {
        const char* ev = getenv("RAD_RING_NORM_FP8");
        ring_norm_fp8_cfg = (ev && ev[0] == '0') ? 0 : 1;
    }
    bool use_ring_norm_fp8 = wd.is_fp8 && wu.is_fp8 && ring_norm_fp8_cfg != 0;
    for (int off = 0; off < b; off += ring_tile) {
        int cur = (b - off < ring_tile) ? (b - off) : ring_tile;
        float* dst_sl = (use_direct_fp8 && skip_f32_dst != 0)
            ? reinterpret_cast<float*>(use_ring_norm_fp8 ? reinterpret_cast<void*>(g_rocm_ring_norm_bf16) : reinterpret_cast<void*>(g_rocm_ring_xi8))
            : ((skip_f32_dst != 0) ? nullptr : (dst + (size_t)off * 2048u));
        q8_1_blk_w8* q8_sl = reinterpret_cast<q8_1_blk_w8*>(q8_out) + (size_t)off * 64u;
        if (wd.is_fp8 && wu.is_fp8) {
            static int use_down_64x128 = -1;
            if (use_down_64x128 < 0) {
                const char* ev = getenv("RAD_RING_DOWN_64X128");
                use_down_64x128 = (ev && ev[0]) ? atoi(ev) : 2;
            }
            static int use_g4_wmma = -1;
            if (use_g4_wmma < 0) {
                const char* ev = getenv("RAD_RING_G4_WMMA");
                use_g4_wmma = (ev && ev[0] == '1') ? 1 : 0;
            }
            const uint8_t* wd_fp8 = reinterpret_cast<const uint8_t*>(wd.w);
            const uint8_t* g4_w = (down_n_out >= 260 && !use_g4_wmma) ? (wd_fp8 + 256u * 8192u) : nullptr;
            const float* g4_s = (down_n_out >= 260 && !use_g4_wmma) ? (wd.sw + 256u) : nullptr;
            const float* precomp_g = (is_shared_moe && g_rocm_precomp_sh_g != nullptr && g_rocm_sh_g_norm == norm_in && g_rocm_sh_g_w == gate_w && g_rocm_sh_g_b == b) ? g_rocm_precomp_sh_g : nullptr;
            rocm_hc_ring_inject_norm_fp8_k<<<dim3(cur), dim3(256), 0, s>>>(
                norm_in, gate_w, precomp_g, delta_or_sh, moe_accum, pending_moe_slots, pending_moe_topk, sb16, inject_g, w_norm,
                use_ring_norm_fp8 ? nullptr : g_rocm_ring_norm_bf16, reinterpret_cast<uint8_t*>(g_rocm_ring_xi8), g_rocm_ring_sx,
                g4_w, g4_s, off, cur, eps, is_shared_moe);
            if (down_n_out >= 260 && use_g4_wmma) {
                rocm_hc_ring_inject_g4_fp8_k<<<dim3((cur + 15) / 16), dim3(128), 0, s>>>(
                    wd_fp8, wd.sw, reinterpret_cast<const uint8_t*>(g_rocm_ring_xi8), g_rocm_ring_sx, inject_g, off, cur);
            }
            if (down_n_out >= 260) {
                if (cur <= 128) {
                    int n_splits = (cur <= 64) ? 8 : 4;
                    size_t need = (size_t)n_splits * (size_t)cur * 256u * sizeof(float);
                    if (need > g_rocm_fp8_sk_cap) {
                        size_t alloc = need > (4ULL << 20) ? need : (4ULL << 20);
                        if (g_rocm_fp8_sk_part) (void)hipFree(g_rocm_fp8_sk_part);
                        if (hipMalloc(&g_rocm_fp8_sk_part, alloc) == hipSuccess) g_rocm_fp8_sk_cap = alloc;
                        else { g_rocm_fp8_sk_part = nullptr; g_rocm_fp8_sk_cap = 0; }
                    }
                    if (g_rocm_fp8_sk_part && need <= g_rocm_fp8_sk_cap) {
                        rocm_gemm_fp8_wmma32x64_splitk_k<<<dim3(4, (cur + 31) / 32, n_splits), dim3(256), 0, s>>>(
                            wd_fp8, reinterpret_cast<const uint8_t*>(g_rocm_ring_xi8), g_rocm_fp8_sk_part, 256, 8192, cur, n_splits);
                        rocm_fp8_splitk_reduce_k<<<dim3(1, cur), dim3(256), 0, s>>>(
                            g_rocm_fp8_sk_part, wd.sw, g_rocm_ring_sx, g_rocm_ring_down, 256, cur, n_splits);
                    } else {
                        rocm_gemm_fp8_wmma64x64_k<<<dim3(4, (cur + 63) / 64), dim3(256), 0, s>>>(
                            wd_fp8, reinterpret_cast<const uint8_t*>(g_rocm_ring_xi8), wd.sw, g_rocm_ring_sx, g_rocm_ring_down, 256, 8192, cur);
                    }
                } else if (use_down_64x128 == 2 && cur >= 1024) {
                    rocm_gemm_fp8_wmma64x128_k<<<dim3(2, (cur + 63) / 64), dim3(256), 0, s>>>(
                        wd_fp8, reinterpret_cast<const uint8_t*>(g_rocm_ring_xi8), wd.sw, g_rocm_ring_sx, g_rocm_ring_down, 256, 8192, cur);
                } else if (use_down_64x128 == 1 && cur >= 512) {
                    rocm_gemm_fp8_wmma32x128_k<<<dim3(2, (cur + 31) / 32), dim3(256), 0, s>>>(
                        wd_fp8, reinterpret_cast<const uint8_t*>(g_rocm_ring_xi8), wd.sw, g_rocm_ring_sx, g_rocm_ring_down, 256, 8192, cur);
                } else {
                    rocm_gemm_fp8_wmma64x64_k<<<dim3(4, (cur + 63) / 64), dim3(256), 0, s>>>(
                        wd_fp8, reinterpret_cast<const uint8_t*>(g_rocm_ring_xi8), wd.sw, g_rocm_ring_sx, g_rocm_ring_down, 256, 8192, cur);
                }
                rocm_hc_ring_silu_inject_fp8_k<<<dim3(cur), dim3(256), 0, s>>>(
                    g_rocm_ring_down, inject_g, reinterpret_cast<uint8_t*>(g_rocm_hc_lr_xi8), g_rocm_hc_lr_sx, 256, off, cur);
            } else {
                rocm_gemm_fp8_wmma64x64_k<<<dim3((down_n_out + 63) / 64, (cur + 63) / 64), dim3(256), 0, s>>>(
                    wd_fp8, reinterpret_cast<const uint8_t*>(g_rocm_ring_xi8), wd.sw, g_rocm_ring_sx, g_rocm_ring_down, down_n_out, 8192, cur);
                rocm_hc_ring_silu_inject_fp8_k<<<dim3(cur), dim3(256), 0, s>>>(
                    g_rocm_ring_down, inject_g, reinterpret_cast<uint8_t*>(g_rocm_hc_lr_xi8), g_rocm_hc_lr_sx, down_n_out, off, cur);
            }
            if (use_direct_fp8) {
                float* f32_dst = (skip_f32_dst != 0 || dst == nullptr) ? nullptr : (dst + (size_t)off * 2048u);
                if (use_ring_norm_fp8) {
                    rocm_hc_up_collapse_fp8_wmma_g64_k<2><<<dim3(32, (cur + 63) / 64), dim3(256), 0, s>>>(
                        reinterpret_cast<const uint8_t*>(wu.w), reinterpret_cast<const uint8_t*>(g_rocm_hc_lr_xi8), wu.sw, g_rocm_hc_lr_sx,
                        reinterpret_cast<const float*>(g_rocm_ring_xi8), g_rocm_ring_sx, f32_dst,
                        direct_fp8 + (size_t)off * 2048u, direct_sx + (size_t)off * 32u, 2048, 256, cur);
                } else {
                    rocm_hc_up_collapse_fp8_wmma_g64_k<1><<<dim3(32, (cur + 63) / 64), dim3(256), 0, s>>>(
                        reinterpret_cast<const uint8_t*>(wu.w), reinterpret_cast<const uint8_t*>(g_rocm_hc_lr_xi8), wu.sw, g_rocm_hc_lr_sx,
                        reinterpret_cast<const float*>(g_rocm_ring_norm_bf16), nullptr, f32_dst,
                        direct_fp8 + (size_t)off * 2048u, direct_sx + (size_t)off * 32u, 2048, 256, cur);
                }
            } else if (use_ring_norm_fp8) {
                rocm_hc_up_collapse_fp8_wmma_k<2><<<dim3(64, (cur + 63) / 64), dim3(256), 0, s>>>(
                    reinterpret_cast<const uint8_t*>(wu.w), reinterpret_cast<const uint8_t*>(g_rocm_hc_lr_xi8), wu.sw, g_rocm_hc_lr_sx,
                    reinterpret_cast<const float*>(g_rocm_ring_xi8), g_rocm_ring_sx, dst_sl, q8_sl, 2048, 256, cur, wq8);
            } else {
                rocm_hc_up_collapse_fp8_wmma_k<1><<<dim3(64, (cur + 63) / 64), dim3(256), 0, s>>>(
                    reinterpret_cast<const uint8_t*>(wu.w), reinterpret_cast<const uint8_t*>(g_rocm_hc_lr_xi8), wu.sw, g_rocm_hc_lr_sx,
                    reinterpret_cast<const float*>(g_rocm_ring_norm_bf16), nullptr, dst_sl, q8_sl, 2048, 256, cur, wq8);
            }
        } else {
            rocm_hc_ring_inject_norm_i8_k<<<dim3(cur), dim3(256), 0, s>>>(
                norm_in, gate_w, delta_or_sh, moe_accum, sb16, inject_g, w_norm,
                g_rocm_ring_norm_bf16, g_rocm_ring_xi8, g_rocm_ring_sx,
                off, cur, eps, is_shared_moe);
            rocm_gemm_w8a8_g256_wmma64x64_k<<<dim3((down_n_out + 63) / 64, (cur + 63) / 64), dim3(256), 0, s>>>(
                wd.w, g_rocm_ring_xi8, wd.sw, g_rocm_ring_sx, g_rocm_ring_down, down_n_out, 8192, cur);
            rocm_hc_ring_silu_inject_i8_k<<<dim3(cur), dim3(256), 0, s>>>(
                g_rocm_ring_down, inject_g, g_rocm_hc_lr_xi8, g_rocm_hc_lr_sx, down_n_out, off, cur);
            rocm_hc_up_collapse_w8a8_wmma_k<true><<<dim3(64, (cur + 63) / 64), dim3(256), 0, s>>>(
                wu.w, g_rocm_hc_lr_xi8, wu.sw, g_rocm_hc_lr_sx,
                reinterpret_cast<const float*>(g_rocm_ring_norm_bf16), dst_sl, q8_sl, 2048, 256, cur, wq8);
        }
    }
    if (is_shared_moe) {
        g_rocm_sh_g_norm = nullptr;
        g_rocm_sh_g_w = nullptr;
        g_rocm_sh_g_b = 0;
    }
    if (use_direct_fp8 && skip_f32_dst == 0 && dst != nullptr) {
        g_rocm_hc_f32_tag = q8_out;
        g_rocm_hc_f32_ptr = dst;
        g_rocm_hc_f32_k = 2048;
        g_rocm_hc_f32_b = b;
    }
    return 0;
#endif
}

int rad_rocm_try_prep_fp8_buf(hipStream_t s, const void* tag, int k, int B, uint8_t** out_fp8, float** out_sx) {
#if RAD_ROCM_IS_GFX11
    (void)s; (void)tag; (void)k; (void)B; (void)out_fp8; (void)out_sx;
    return 0;
#else
    if (rocm_w8_disabled() || !rocm_fp8_gemm_enabled() || B < 9 || (k & 63) != 0 || rocm_is_capturing(s)) return 0;
    size_t need_x = (size_t)B * (size_t)k;
    size_t need_sx = (size_t)B;
    if (!rocm_ensure_tmp_fp8(g_rocm_tmp_xi8, g_rocm_tmp_xi8_cap, g_rocm_tmp_sx, g_rocm_tmp_sx_cap, need_x, need_sx)) return 0;
    g_rocm_xi8_tag = tag;
    g_rocm_xi8_k = k;
    g_rocm_xi8_b = B;
    g_rocm_xi8_g = -2;
    g_rocm_xi8_stream = s;
    *out_fp8 = reinterpret_cast<uint8_t*>(g_rocm_tmp_xi8);
    *out_sx = g_rocm_tmp_sx;
    return 1;
#endif
}

int rad_rocm_try_prep_fp8_g64_buf(hipStream_t s, const void* tag, int k, int B, uint8_t** out_fp8, float** out_sx) {
#if RAD_ROCM_IS_GFX11
    (void)s; (void)tag; (void)k; (void)B; (void)out_fp8; (void)out_sx;
    return 0;
#else
    if (rocm_w8_disabled() || !rocm_fp8_gemm_enabled() || B < 9 || (k & 63) != 0 || rocm_is_capturing(s)) return 0;
    size_t need_x = (size_t)B * (size_t)k;
    size_t need_sx = (size_t)B * (size_t)(k >> 6);
    if (!rocm_ensure_tmp_fp8(g_rocm_tmp_xi8, g_rocm_tmp_xi8_cap, g_rocm_tmp_sx, g_rocm_tmp_sx_cap, need_x, need_sx)) return 0;
    g_rocm_xi8_tag = tag;
    g_rocm_xi8_k = k;
    g_rocm_xi8_b = B;
    g_rocm_xi8_g = -3;
    g_rocm_xi8_stream = s;
    *out_fp8 = reinterpret_cast<uint8_t*>(g_rocm_tmp_xi8);
    *out_sx = g_rocm_tmp_sx;
    return 1;
#endif
}

int rad_rocm_w8a8_min_b() {
    static int mb = -1;
    if (mb < 0) {
        const char* ev = getenv("RAD_W8A8_MIN_B");
        mb = (ev && ev[0]) ? atoi(ev) : 49;
    }
    return mb;
}

int rad_rocm_try_prep_cap_fp8_buf(hipStream_t s, const void* tag, int k, int B, uint8_t** out_fp8, float** out_sx) {
#if RAD_ROCM_IS_GFX11
    (void)s; (void)tag; (void)k; (void)B; (void)out_fp8; (void)out_sx;
    return 0;
#else
    if (rocm_w8_disabled() || !rocm_q4_otf_fp8_enabled() || B < rad_rocm_w8a8_min_b() || B > 64 || (k & 63) != 0 || k > 24576 || (size_t)B > kCapSxElems) return 0;
    if (rocm_is_capturing(s)) {
        if (!g_rocm_cap_xi8 || !g_rocm_cap_sx) return 0;
        g_rocm_cap_xi8_tag = tag;
        g_rocm_cap_xi8_k = k;
        g_rocm_cap_xi8_b = B;
        g_rocm_cap_xi8_stream = s;
        *out_fp8 = reinterpret_cast<uint8_t*>(g_rocm_cap_xi8);
        *out_sx = g_rocm_cap_sx;
        return 1;
    }
    if (!g_rocm_cap_xi8) { (void)hipMalloc(&g_rocm_cap_xi8, kCapXi8Bytes); }
    if (!g_rocm_cap_sx) { (void)hipMalloc(&g_rocm_cap_sx, kCapSxElems * sizeof(float)); }
    return rad_rocm_try_prep_fp8_buf(s, tag, k, B, out_fp8, out_sx);
#endif
}

static int rocm_cap_w8_min_b() {
    static int mb = -1;
    if (mb < 0) {
        const char* ev = getenv("RAD_CAP_W8_MIN_B");
        mb = (ev && ev[0]) ? atoi(ev) : 65;
    }
    return mb;
}

static int rad_rocm_gemm_f32_fp8_exec(hipStream_t s, const uint8_t* W, const float* X, float* Y, int n, int k, int B, bool is_q8) {
#if RAD_ROCM_IS_GFX11
    (void)s; (void)W; (void)X; (void)Y; (void)n; (void)k; (void)B; (void)is_q8;
    return 0;
#else
    if (rocm_w8_disabled() || !rocm_fp8_gemm_enabled() || B < rocm_cap_w8_min_b() || (k & 63) != 0 || (n & 31) != 0 || rocm_is_capturing(s)) return 0;
    bool use_otf = (!is_q8 && rocm_q4_otf_fp8_enabled() != 0);
    RocmW8Entry we{};
    if (!use_otf) {
        if (!rocm_get_w_as_i8(s, W, n, k, is_q8, we, true) || !we.is_fp8) return 0;
    }
    bool hit_row = (g_rocm_xi8_stream == s && g_rocm_xi8_tag == (const void*)X && g_rocm_xi8_k == k && g_rocm_xi8_b == B && g_rocm_xi8_g == -2 && g_rocm_tmp_xi8 != nullptr && g_rocm_tmp_sx != nullptr);
    bool hit_g64 = (g_rocm_xi8_stream == s && g_rocm_xi8_tag == (const void*)X && g_rocm_xi8_k == k && g_rocm_xi8_b == B && g_rocm_xi8_g == -3 && g_rocm_tmp_xi8 != nullptr && g_rocm_tmp_sx != nullptr);
    if (!hit_row && !hit_g64) {
        size_t need_x = (size_t)B * (size_t)k;
        size_t need_sx = (size_t)B;
        if (!rocm_ensure_tmp_fp8(g_rocm_tmp_xi8, g_rocm_tmp_xi8_cap, g_rocm_tmp_sx, g_rocm_tmp_sx_cap, need_x, need_sx)) return 0;
        rocm_f32_to_fp8_row_k<<<B, 256, 0, s>>>(X, reinterpret_cast<uint8_t*>(g_rocm_tmp_xi8), g_rocm_tmp_sx, k, B);
        g_rocm_xi8_tag = (const void*)X;
        g_rocm_xi8_k = k;
        g_rocm_xi8_b = B;
        g_rocm_xi8_g = -2;
        g_rocm_xi8_stream = s;
    }
    const uint8_t* xf = reinterpret_cast<const uint8_t*>(g_rocm_tmp_xi8);
    if (use_otf) {
        if (hit_g64) {
            rocm_gemm_q4_otf_fp8_g64_launch(s, W, xf, g_rocm_tmp_sx, Y, n, k, B);
        } else {
            rocm_gemm_q4_otf_fp8_launch(s, W, xf, g_rocm_tmp_sx, Y, n, k, B);
        }
        return 1;
    }
    const uint8_t* wf = reinterpret_cast<const uint8_t*>(we.w);
    if (hit_g64) {
        if (n < 512 || (n == 512 && B < 1024) || (B <= 128 && ((n + 127) / 128) * ((B + 127) / 128) < 48)) {
            rocm_gemm_fp8_wmma64x64_g64_k<<<dim3((n + 63) / 64, (B + 63) / 64), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_tmp_sx, Y, n, k, B);
            return 1;
        }
        rocm_gemm_fp8_wmma128_g64_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_tmp_sx, Y, n, k, B);
        return 1;
    }
    if (n < 512 || (n == 512 && B < 1024) || (B <= 128 && ((n + 127) / 128) * ((B + 127) / 128) < 48)) {
        rocm_gemm_fp8_wmma64x64_k<<<dim3((n + 63) / 64, (B + 63) / 64), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_tmp_sx, Y, n, k, B);
        return 1;
    }
    rocm_gemm_fp8_wmma128_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_tmp_sx, Y, n, k, B);
    return 1;
#endif
}

int rad_rocm_gu_act_q4_f32_fp8(hipStream_t s, const uint8_t* wg, const uint8_t* wu, const float* x_f32, float* act_out, int n_ff, int k, int B, int act_kind) {
#if RAD_ROCM_IS_GFX11
    (void)s; (void)wg; (void)wu; (void)x_f32; (void)act_out; (void)n_ff; (void)k; (void)B; (void)act_kind;
    return 1;
#else
    bool direct_fp8_out = (act_kind & 0x200) != 0;
    int ak = act_kind & 0xFF;
    if (rocm_w8_disabled() || !rocm_q4_otf_fp8_enabled() || B < rocm_cap_w8_min_b() || (k & 63) != 0 || (n_ff & 31) != 0 || rocm_is_capturing(s)) return 1;
    if (ak != 0 && ak != 1 && ak != 3) return 1;
    bool hit = (g_rocm_xi8_stream == s && g_rocm_xi8_tag == (const void*)x_f32 && g_rocm_xi8_k == k && g_rocm_xi8_b == B && g_rocm_xi8_g == -2 && g_rocm_tmp_xi8 != nullptr && g_rocm_tmp_sx != nullptr);
    if (!hit) {
        size_t need_x = (size_t)B * (size_t)k;
        size_t need_sx = (size_t)B;
        if (!rocm_ensure_tmp_fp8(g_rocm_tmp_xi8, g_rocm_tmp_xi8_cap, g_rocm_tmp_sx, g_rocm_tmp_sx_cap, need_x, need_sx)) return 1;
        rocm_f32_to_fp8_row_k<<<B, 256, 0, s>>>(x_f32, reinterpret_cast<uint8_t*>(g_rocm_tmp_xi8), g_rocm_tmp_sx, k, B);
        g_rocm_xi8_tag = (const void*)x_f32;
        g_rocm_xi8_k = k;
        g_rocm_xi8_b = B;
        g_rocm_xi8_g = -2;
        g_rocm_xi8_stream = s;
    }
    const uint8_t* xf = reinterpret_cast<const uint8_t*>(g_rocm_tmp_xi8);
    if (direct_fp8_out && (n_ff & 63) == 0) {
        static int gu_act_g64 = -1;
        if (gu_act_g64 < 0) {
            const char* ev = getenv("RAD_GU_ACT_G64");
            gu_act_g64 = (ev && ev[0] == '1') ? 1 : 0;
        }
        if (gu_act_g64) {
            size_t out_x = (size_t)B * (size_t)n_ff;
            size_t out_sx = (size_t)B * (size_t)(n_ff >> 6);
            if (rocm_ensure_tmp_fp8(g_rocm_tmp_xi8_alt, g_rocm_tmp_xi8_alt_cap, g_rocm_tmp_sx_alt, g_rocm_tmp_sx_alt_cap, out_x, out_sx)) {
                uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(g_rocm_tmp_xi8_alt);
                int sb = rocm_q4_scratch_fp8_min_b(n_ff);
                size_t pair_bytes = (size_t)n_ff * (size_t)k * 2u;
                if (sb > 0 && B >= sb && rocm_ensure_tmp_wi8(pair_bytes)) {
                    uint8_t* wg_fp8 = reinterpret_cast<uint8_t*>(g_rocm_tmp_wi8);
                    uint8_t* wu_fp8 = wg_fp8 + (size_t)n_ff * (size_t)k;
                    rocm_dequant_q4_soa_pair_to_fp8_const_k<<<dim3((n_ff + 3) / 4, 2), dim3(256), 0, s>>>(wg, wu, wg_fp8, wu_fp8, n_ff, k);
                    rocm_gu_act_fp8_wmma128_g64_k<<<dim3((n_ff + 63) / 64, (B + 127) / 128), dim3(256), 0, s>>>(
                        wg_fp8, wu_fp8, xf, g_rocm_tmp_sx, dst_fp8, g_rocm_tmp_sx_alt, n_ff, k, B, ak);
                } else {
                    rocm_gu_act_q4_soa_fp8_wmma128_g64_k<<<dim3((n_ff + 63) / 64, (B + 127) / 128), dim3(256), 0, s>>>(
                        wg, wu, xf, g_rocm_tmp_sx, dst_fp8, g_rocm_tmp_sx_alt, n_ff, k, B, ak);
                }
                int8_t* tx = g_rocm_tmp_xi8; g_rocm_tmp_xi8 = g_rocm_tmp_xi8_alt; g_rocm_tmp_xi8_alt = tx;
                size_t txc = g_rocm_tmp_xi8_cap; g_rocm_tmp_xi8_cap = g_rocm_tmp_xi8_alt_cap; g_rocm_tmp_xi8_alt_cap = txc;
                float* ts = g_rocm_tmp_sx; g_rocm_tmp_sx = g_rocm_tmp_sx_alt; g_rocm_tmp_sx_alt = ts;
                size_t tsc = g_rocm_tmp_sx_cap; g_rocm_tmp_sx_cap = g_rocm_tmp_sx_alt_cap; g_rocm_tmp_sx_alt_cap = tsc;
                g_rocm_xi8_tag = (const void*)act_out;
                g_rocm_xi8_k = n_ff;
                g_rocm_xi8_b = B;
                g_rocm_xi8_g = -3;
                g_rocm_xi8_stream = s;
                return 0;
            }
        }
        size_t out_x = (size_t)B * (size_t)n_ff;
        size_t out_sx = (size_t)B;
        if (rocm_ensure_tmp_fp8(g_rocm_tmp_xi8_alt, g_rocm_tmp_xi8_alt_cap, g_rocm_tmp_sx_alt, g_rocm_tmp_sx_alt_cap, out_x, out_sx)) {
            uint16_t* act_bf16 = reinterpret_cast<uint16_t*>(act_out);
            int sb = rocm_q4_scratch_fp8_min_b(n_ff);
            size_t pair_bytes = (size_t)n_ff * (size_t)k * 2u;
            bool use_1pass_bf16 = false;
            if (rocm_fp8_128x256_enabled() && rocm_otf_128x256_enabled() && n_ff >= 2048 && B >= 384 && (k & 63) == 0 && ((n_ff + 127) / 128) * ((B + 127) / 128) >= 64) {
                (void)hipMemsetAsync(g_rocm_tmp_sx_alt, 0, (size_t)B * sizeof(float), s);
                rocm_gu_act_q4_soa_fp8_wmma128x256_bf16_k<<<dim3((n_ff + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(
                    wg, wu, xf, g_rocm_tmp_sx, act_bf16, g_rocm_tmp_sx_alt, n_ff, k, B, ak);
                use_1pass_bf16 = true;
            } else if (sb > 0 && B >= sb && rocm_ensure_tmp_wi8(pair_bytes)) {
                uint8_t* wg_fp8 = reinterpret_cast<uint8_t*>(g_rocm_tmp_wi8);
                uint8_t* wu_fp8 = wg_fp8 + (size_t)n_ff * (size_t)k;
                rocm_dequant_q4_soa_pair_to_fp8_const_k<<<dim3((n_ff + 3) / 4, 2), dim3(256), 0, s>>>(wg, wu, wg_fp8, wu_fp8, n_ff, k);
                if (rocm_fp8_128x256_enabled() && n_ff >= 2048 && B >= 512 && ((n_ff + 127) / 128) * ((B + 127) / 128) >= 64) {
                    (void)hipMemsetAsync(g_rocm_tmp_sx_alt, 0, (size_t)B * sizeof(float), s);
                    rocm_gu_act_fp8_wmma128x256_bf16_k<<<dim3((n_ff + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(
                        wg_fp8, wu_fp8, xf, g_rocm_tmp_sx, act_bf16, g_rocm_tmp_sx_alt, n_ff, k, B, ak);
                    use_1pass_bf16 = true;
                } else {
                    (void)hipMemsetAsync(g_rocm_tmp_sx_alt, 0, (size_t)B * sizeof(float), s);
                    rocm_gu_act_fp8_wmma128_bf16_k<<<dim3((n_ff + 63) / 64, (B + 127) / 128), dim3(256), 0, s>>>(
                        wg_fp8, wu_fp8, xf, g_rocm_tmp_sx, act_bf16, g_rocm_tmp_sx_alt, n_ff, k, B, ak);
                    use_1pass_bf16 = true;
                }
            } else if (B > 128 && B <= 192 && n_ff >= 1024 && rocm_bm192_enabled()) {
                rocm_gu_act_q4_soa_fp8_wmma192x32_bf16_k<<<dim3((n_ff + 31) / 32, 1), dim3(256), 0, s>>>(
                    wg, wu, xf, g_rocm_tmp_sx, act_bf16, n_ff, k, B, ak);
            } else {
                rocm_gu_act_q4_soa_fp8_wmma128_bf16_k<<<dim3((n_ff + 63) / 64, (B + 127) / 128), dim3(256), 0, s>>>(
                    wg, wu, xf, g_rocm_tmp_sx, act_bf16, n_ff, k, B, ak);
            }
            if (use_1pass_bf16) {
                rocm_bf16_to_fp8_row_1pass_k<<<B, 256, 0, s>>>(act_bf16, reinterpret_cast<uint8_t*>(g_rocm_tmp_xi8_alt), g_rocm_tmp_sx_alt, n_ff, B);
            } else {
                rocm_bf16_to_fp8_row_k<<<B, 256, 0, s>>>(act_bf16, reinterpret_cast<uint8_t*>(g_rocm_tmp_xi8_alt), g_rocm_tmp_sx_alt, n_ff, B);
            }
            int8_t* tx = g_rocm_tmp_xi8; g_rocm_tmp_xi8 = g_rocm_tmp_xi8_alt; g_rocm_tmp_xi8_alt = tx;
            size_t txc = g_rocm_tmp_xi8_cap; g_rocm_tmp_xi8_cap = g_rocm_tmp_xi8_alt_cap; g_rocm_tmp_xi8_alt_cap = txc;
            float* ts = g_rocm_tmp_sx; g_rocm_tmp_sx = g_rocm_tmp_sx_alt; g_rocm_tmp_sx_alt = ts;
            size_t tsc = g_rocm_tmp_sx_cap; g_rocm_tmp_sx_cap = g_rocm_tmp_sx_alt_cap; g_rocm_tmp_sx_alt_cap = tsc;
            g_rocm_xi8_tag = (const void*)act_out;
            g_rocm_xi8_k = n_ff;
            g_rocm_xi8_b = B;
            g_rocm_xi8_g = -2;
            g_rocm_xi8_stream = s;
            return 0;
        }
    }
    rocm_gu_act_q4_soa_fp8_wmma128_k<<<dim3((n_ff + 63) / 64, (B + 127) / 128), dim3(256), 0, s>>>(
        wg, wu, xf, g_rocm_tmp_sx, act_out, n_ff, k, B, ak);
    rad_rocm_invalidate_xi8(act_out);
    return 0;
#endif
}

extern "C" int rad_rocm_gu_act_q4_q8_fp8_b64(hipStream_t s, const uint8_t* wg, const uint8_t* wu, const void* xq, void* act_q8, int n_ff, int k, int B, int act_kind) {
    (void)s; (void)wg; (void)wu; (void)xq; (void)act_q8; (void)n_ff; (void)k; (void)B; (void)act_kind;
    return 1;
}

int rad_llm_gemm_q4_f32_try(hipStream_t s, const uint8_t* W, const float* X, float* Y, int n, int k, int B) {
    return rad_rocm_gemm_f32_fp8_exec(s, W, X, Y, n, k, B, false) ? 0 : 1;
}

int rad_llm_gemm_q8_f32_try(hipStream_t s, const uint8_t* W, const float* X, float* Y, int n, int k, int B) {
    return rad_rocm_gemm_f32_fp8_exec(s, W, X, Y, n, k, B, true) ? 0 : 1;
}

int rad_rocm_gemm_q4_w8a8(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B) {
    int no_w8 = rocm_w8_disabled();
    if (no_w8 || B < rad_rocm_w8a8_min_b() || (k & 31) != 0 || (n & 31) != 0) return 0;
#if !RAD_ROCM_IS_GFX11
    if (rocm_q4_otf_fp8_enabled() && (k & 63) == 0) {
        if (rocm_is_capturing(s)) {
            if (!g_rocm_cap_xi8 || !g_rocm_cap_sx || B > 64 || k > 24576) return 0;
            if ((size_t)B > kCapSxElems) return 0;
            bool hit_cap = (g_rocm_cap_xi8_tag == Xq && g_rocm_cap_xi8_k == k && g_rocm_cap_xi8_b == B && g_rocm_cap_xi8_stream == s);
            if (!hit_cap) {
                rocm_q8_1_to_fp8_row_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(Xq), reinterpret_cast<uint8_t*>(g_rocm_cap_xi8), g_rocm_cap_sx, k, B);
                g_rocm_cap_xi8_tag = Xq;
                g_rocm_cap_xi8_k = k;
                g_rocm_cap_xi8_b = B;
                g_rocm_cap_xi8_stream = s;
            }
            rocm_gemm_q4_otf_fp8_launch(s, W, reinterpret_cast<const uint8_t*>(g_rocm_cap_xi8), g_rocm_cap_sx, Y, n, k, B);
            return 1;
        }
        if (!g_rocm_cap_xi8) { (void)hipMalloc(&g_rocm_cap_xi8, kCapXi8Bytes); }
        if (!g_rocm_cap_sx) { (void)hipMalloc(&g_rocm_cap_sx, kCapSxElems * sizeof(float)); }
        bool hit_g64 = (g_rocm_xi8_stream == s && g_rocm_xi8_tag == Xq && g_rocm_xi8_k == k && g_rocm_xi8_b == B && g_rocm_xi8_g == -3 && g_rocm_tmp_xi8 != nullptr && g_rocm_tmp_sx != nullptr);
        if (hit_g64) {
            rocm_gemm_q4_otf_fp8_g64_launch(s, W, reinterpret_cast<const uint8_t*>(g_rocm_tmp_xi8), g_rocm_tmp_sx, Y, n, k, B);
            return 1;
        }
        size_t need_x = (size_t)B * (size_t)k;
        size_t need_sx = (size_t)B;
        if (!rocm_ensure_tmp_fp8(g_rocm_tmp_xi8, g_rocm_tmp_xi8_cap, g_rocm_tmp_sx, g_rocm_tmp_sx_cap, need_x, need_sx)) return 0;
        if (g_rocm_xi8_stream != s || g_rocm_xi8_tag != Xq || g_rocm_xi8_k != k || g_rocm_xi8_b != B || (g_rocm_xi8_g != -1 && g_rocm_xi8_g != -2)) {
            rocm_q8_1_to_fp8_row_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(Xq), reinterpret_cast<uint8_t*>(g_rocm_tmp_xi8), g_rocm_tmp_sx, k, B);
            g_rocm_xi8_tag = Xq; g_rocm_xi8_k = k; g_rocm_xi8_b = B; g_rocm_xi8_g = -1; g_rocm_xi8_stream = s;
        }
        rocm_gemm_q4_otf_fp8_launch(s, W, reinterpret_cast<const uint8_t*>(g_rocm_tmp_xi8), g_rocm_tmp_sx, Y, n, k, B);
        return 1;
    }
#endif
    if (B < 24) return 0;
    if (rocm_is_capturing(s)) {
        if (!g_rocm_cap_xi8 || !g_rocm_cap_sx || B < rocm_cap_w8_min_b() || B > 64 || k > 8192) return 0;
        auto it = g_rocm_q4_i8_cache.find(W);
        if (it == g_rocm_q4_i8_cache.end() || it->second.n != n || it->second.k != k || it->second.is_q8 != 0) return 0;
        const RocmW8Entry& we = it->second;
        int n_grp = we.n_grp;
        if ((size_t)B * (size_t)n_grp > kCapSxElems) return 0;
#if !RAD_ROCM_IS_GFX11
        if (we.is_fp8) {
            rocm_q8_1_to_fp8_row_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(Xq), reinterpret_cast<uint8_t*>(g_rocm_cap_xi8), g_rocm_cap_sx, k, B);
            const uint8_t* wf = reinterpret_cast<const uint8_t*>(we.w);
            const uint8_t* xf = reinterpret_cast<const uint8_t*>(g_rocm_cap_xi8);
            if ((k & 63) == 0 && (B <= 32 || n <= 512)) {
                rocm_gemm_fp8_wmma32x64_k<<<dim3((n + 63) / 64, (B + 31) / 32), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_cap_sx, Y, n, k, B);
                return 1;
            }
            rocm_gemm_fp8_wmma128_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_cap_sx, Y, n, k, B);
            return 1;
        }
#endif
        if (n_grp > 1) {
            rocm_q8_1_to_i8_g256_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(Xq), g_rocm_cap_xi8, g_rocm_cap_sx, k, B);
#if !RAD_ROCM_IS_GFX11
            if ((B <= 32 || n <= 512) && (k & 63) == 0) {
                rocm_gemm_w8a8_g256_wmma32x64_k<<<dim3((n + 63) / 64, (B + 31) / 32), dim3(256), 0, s>>>(we.w, g_rocm_cap_xi8, we.sw, g_rocm_cap_sx, Y, n, k, B);
                return 1;
            }
#endif
            rocm_gemm_w8a8_g256_wmma128_k<false><<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(we.w, g_rocm_cap_xi8, we.sw, g_rocm_cap_sx, Y, n, k, B);
        } else {
            rocm_q8_1_to_i8_row_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(Xq), g_rocm_cap_xi8, g_rocm_cap_sx, k, B);
            rocm_gemm_w8a8_wmma128_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(we.w, g_rocm_cap_xi8, we.sw, g_rocm_cap_sx, Y, n, k, B);
        }
        return 1;
    }
    if (!g_rocm_cap_xi8) { (void)hipMalloc(&g_rocm_cap_xi8, kCapXi8Bytes); }
    if (!g_rocm_cap_sx) { (void)hipMalloc(&g_rocm_cap_sx, kCapSxElems * sizeof(float)); }
    RocmW8Entry we;
    if (!rocm_get_w_as_i8(s, W, n, k, false, we, (rocm_fp8_gemm_enabled() != 0) && ((k & 63) == 0))) return 0;
    return rad_rocm_gemm_w8a8_exec(s, we, Xq, Y, n, k, B);
}

int rad_rocm_gemm_q8_w8a8(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B) {
    static int no_q8_w8 = -1;
    if (no_q8_w8 < 0) {
        const char* no_w8 = getenv("RAD_NO_W8A8");
        no_q8_w8 = (no_w8 && no_w8[0] != '0') ? 1 : 0;
    }
    if (no_q8_w8 || B < 24 || (k & 31) != 0 || (n & 31) != 0) return 0;
    if (rocm_is_capturing(s)) {
        if (!g_rocm_cap_xi8 || !g_rocm_cap_sx || B < rocm_cap_w8_min_b() || B > 64 || k > 8192) return 0;
        auto it = g_rocm_q4_i8_cache.find(W);
        if (it == g_rocm_q4_i8_cache.end() || it->second.n != n || it->second.k != k || it->second.is_q8 != 1) return 0;
        const RocmW8Entry& we = it->second;
        int n_grp = we.n_grp;
        if ((size_t)B * (size_t)n_grp > kCapSxElems) return 0;
#if !RAD_ROCM_IS_GFX11
        if (we.is_fp8) {
            rocm_q8_1_to_fp8_row_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(Xq), reinterpret_cast<uint8_t*>(g_rocm_cap_xi8), g_rocm_cap_sx, k, B);
            const uint8_t* wf = reinterpret_cast<const uint8_t*>(we.w);
            const uint8_t* xf = reinterpret_cast<const uint8_t*>(g_rocm_cap_xi8);
            if ((k & 63) == 0 && (B <= 32 || n <= 512)) {
                rocm_gemm_fp8_wmma32x64_k<<<dim3((n + 63) / 64, (B + 31) / 32), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_cap_sx, Y, n, k, B);
                return 1;
            }
            rocm_gemm_fp8_wmma128_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(wf, xf, we.sw, g_rocm_cap_sx, Y, n, k, B);
            return 1;
        }
#endif
        if (n_grp > 1) {
            rocm_q8_1_to_i8_g256_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(Xq), g_rocm_cap_xi8, g_rocm_cap_sx, k, B);
#if !RAD_ROCM_IS_GFX11
            if ((B <= 32 || n <= 512) && (k & 63) == 0) {
                rocm_gemm_w8a8_g256_wmma32x64_k<<<dim3((n + 63) / 64, (B + 31) / 32), dim3(256), 0, s>>>(we.w, g_rocm_cap_xi8, we.sw, g_rocm_cap_sx, Y, n, k, B);
                return 1;
            }
#endif
            rocm_gemm_w8a8_g256_wmma128_k<false><<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(we.w, g_rocm_cap_xi8, we.sw, g_rocm_cap_sx, Y, n, k, B);
        } else {
            rocm_q8_1_to_i8_row_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_w8*>(Xq), g_rocm_cap_xi8, g_rocm_cap_sx, k, B);
            rocm_gemm_w8a8_wmma128_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(we.w, g_rocm_cap_xi8, we.sw, g_rocm_cap_sx, Y, n, k, B);
        }
        return 1;
    }
    if (!g_rocm_cap_xi8) { (void)hipMalloc(&g_rocm_cap_xi8, kCapXi8Bytes); }
    if (!g_rocm_cap_sx) { (void)hipMalloc(&g_rocm_cap_sx, kCapSxElems * sizeof(float)); }
    RocmW8Entry we;
    if (!rocm_get_w_as_i8(s, W, n, k, true, we, (rocm_fp8_gemm_enabled() != 0) && ((k & 63) == 0))) return 0;
    return rad_rocm_gemm_w8a8_exec(s, we, Xq, Y, n, k, B);
}

extern "C" void rad_rocm_w16_cache_clear();
extern "C" void rad_rocm_q2u_lm_clear();

int rad_cache_clear() {
    (void)hipDeviceSynchronize();
    rad_rocm_flux_clear_f16_caches();
    rad_rocm_w16_cache_clear();
    rad_rocm_q2u_lm_clear();
    for (auto& kv : g_rocm_q4_i8_cache) {
        if (kv.second.w) (void)hipFree(kv.second.w);
        if (kv.second.sw) (void)hipFree(kv.second.sw);
    }
    g_rocm_q4_i8_cache.clear();
    g_rocm_q4_i8_bytes = 0;
    g_rocm_q4_i8_full = false;
    g_rocm_xi8_tag = nullptr;
    g_rocm_cap_xi8_tag = nullptr;
    g_rocm_cap_xi8_stream = nullptr;
    g_rocm_hc_f32_tag = nullptr;
    g_rocm_hc_f32_ptr = nullptr;
    if (g_rocm_precomp_sh_g) { (void)hipFree(g_rocm_precomp_sh_g); g_rocm_precomp_sh_g = nullptr; g_rocm_precomp_sh_g_cap = 0; }
    g_rocm_sh_g_norm = nullptr; g_rocm_sh_g_w = nullptr; g_rocm_sh_g_b = 0;
    g_rocm_flux_mode = 0;
    g_rocm_f16_tag = nullptr;
    for (auto& kv : g_rocm_vae_wi8_cache) {
        if (kv.second.w) (void)hipFree(kv.second.w);
        if (kv.second.sw) (void)hipFree(kv.second.sw);
    }
    g_rocm_vae_wi8_cache.clear();
    if (g_rocm_tmp_wi8) { (void)hipFree(g_rocm_tmp_wi8); g_rocm_tmp_wi8 = nullptr; g_rocm_tmp_wi8_cap = 0; }
    if (g_rocm_tmp_sw) { (void)hipFree(g_rocm_tmp_sw); g_rocm_tmp_sw = nullptr; g_rocm_tmp_sw_cap = 0; }
    if (g_rocm_tmp_xi8) { (void)hipFree(g_rocm_tmp_xi8); g_rocm_tmp_xi8 = nullptr; g_rocm_tmp_xi8_cap = 0; }
    if (g_rocm_tmp_sx) { (void)hipFree(g_rocm_tmp_sx); g_rocm_tmp_sx = nullptr; g_rocm_tmp_sx_cap = 0; }
    if (g_rocm_tmp_xi8_alt) { (void)hipFree(g_rocm_tmp_xi8_alt); g_rocm_tmp_xi8_alt = nullptr; g_rocm_tmp_xi8_alt_cap = 0; }
    if (g_rocm_tmp_sx_alt) { (void)hipFree(g_rocm_tmp_sx_alt); g_rocm_tmp_sx_alt = nullptr; g_rocm_tmp_sx_alt_cap = 0; }
    if (g_rocm_hc_lr_xi8) { (void)hipFree(g_rocm_hc_lr_xi8); g_rocm_hc_lr_xi8 = nullptr; g_rocm_hc_lr_xi8_cap = 0; }
    if (g_rocm_hc_lr_sx) { (void)hipFree(g_rocm_hc_lr_sx); g_rocm_hc_lr_sx = nullptr; g_rocm_hc_lr_sx_cap = 0; }
    if (g_rocm_cap_xi8) { (void)hipFree(g_rocm_cap_xi8); g_rocm_cap_xi8 = nullptr; }
    if (g_rocm_cap_sx) { (void)hipFree(g_rocm_cap_sx); g_rocm_cap_sx = nullptr; }
    if (g_rocm_ring_norm_bf16) { (void)hipFree(g_rocm_ring_norm_bf16); g_rocm_ring_norm_bf16 = nullptr; }
    if (g_rocm_ring_xi8) { (void)hipFree(g_rocm_ring_xi8); g_rocm_ring_xi8 = nullptr; }
    if (g_rocm_ring_sx) { (void)hipFree(g_rocm_ring_sx); g_rocm_ring_sx = nullptr; }
    if (g_rocm_ring_down) { (void)hipFree(g_rocm_ring_down); g_rocm_ring_down = nullptr; }
    g_rocm_ring_cap = 0;
    if (g_rocm_vae_xi8) { (void)hipFree(g_rocm_vae_xi8); g_rocm_vae_xi8 = nullptr; g_rocm_vae_xi8_cap = 0; }
    if (g_rocm_vae_sx) { (void)hipFree(g_rocm_vae_sx); g_rocm_vae_sx = nullptr; g_rocm_vae_sx_cap = 0; }
    if (g_rocm_vae_amax) { (void)hipFree(g_rocm_vae_amax); g_rocm_vae_amax = nullptr; g_rocm_vae_amax_cap = 0; g_rocm_vae_amax_tag = nullptr; g_rocm_vae_amax_hw = 0; }
    return 0;
}

}
