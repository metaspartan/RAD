#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

namespace {

__device__ __align__(128) uint64_t g_iq2xxs_grid[256];
__device__ __align__(128) uint64_t g_iq2xs_grid[512];
__device__ __align__(128) uint64_t g_iq2s_grid[1024];
__device__ __align__(128) uint32_t g_iq3xxs_grid[256];
__device__ __align__(128) uint32_t g_iq3s_grid[512];
__device__ __align__(128) uint16_t g_iq1s_grid[2048];
__device__ __align__(128) uint8_t  g_ksigns[128];
__device__ __align__(128) int8_t   g_iq4nl[16];

static bool g_iq_tables_ready = false;

struct iq_q8_1_blk {
    float d;
    int16_t s_lo;
    int16_t s_hi;
    int32_t q[8];
};

static iq_q8_1_blk* g_iq_xq_buf = nullptr;
static size_t g_iq_xq_cap = 0;
static __half* g_iq_xf16_buf = nullptr;
static size_t g_iq_xf16_cap = 0;

static bool iq_is_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}

static iq_q8_1_blk* iq_get_xq_buf(cudaStream_t s, size_t need_blks) {
    if (need_blks <= g_iq_xq_cap && g_iq_xq_buf) return g_iq_xq_buf;
    if (iq_is_capturing(s)) return nullptr;
    if (g_iq_xq_buf) cudaFree(g_iq_xq_buf);
    size_t alloc = need_blks < 8192u ? 8192u : need_blks;
    if (cudaMalloc(&g_iq_xq_buf, alloc * sizeof(iq_q8_1_blk)) != cudaSuccess) {
        g_iq_xq_buf = nullptr;
        g_iq_xq_cap = 0;
        return nullptr;
    }
    g_iq_xq_cap = alloc;
    return g_iq_xq_buf;
}

static __half* iq_get_xf16_buf(cudaStream_t s, size_t need_elems) {
    if (need_elems <= g_iq_xf16_cap && g_iq_xf16_buf) return g_iq_xf16_buf;
    if (iq_is_capturing(s)) return nullptr;
    if (g_iq_xf16_buf) cudaFree(g_iq_xf16_buf);
    size_t alloc = need_elems < (1024u * 4096u) ? (1024u * 4096u) : need_elems;
    if (cudaMalloc(&g_iq_xf16_buf, alloc * sizeof(__half)) != cudaSuccess) {
        g_iq_xf16_buf = nullptr;
        g_iq_xf16_cap = 0;
        return nullptr;
    }
    g_iq_xf16_cap = alloc;
    return g_iq_xf16_buf;
}

__device__ __forceinline__ uint16_t iq_u16(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t iq_u32(const uint8_t* p) {
    uint32_t lo = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p));
    uint32_t hi = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return lo | (hi << 16);
}

__device__ __forceinline__ float iq_f16(const uint8_t* p) {
    return __half2float(__ushort_as_half(iq_u16(p)));
}

__device__ __forceinline__ float iq_f16_u16(uint16_t u) {
    return __half2float(__ushort_as_half(u));
}

__host__ __device__ __forceinline__ constexpr int iq_block_bytes(int ty) {
    return (ty == 10) ? 84 : (ty == 11) ? 110 : (ty == 12) ? 144 : (ty == 13) ? 176
        : (ty == 14) ? 210 : (ty == 16) ? 66 : (ty == 17) ? 74 : (ty == 18) ? 98
        : (ty == 19) ? 50 : (ty == 21) ? 110 : (ty == 22) ? 82 : (ty == 23) ? 136
        : (ty == 29) ? 56 : 0;
}

template<int TY>
struct IqTraits {
    static constexpr int BB = iq_block_bytes(TY);
    static constexpr bool HAS_MIN = (TY == 10 || TY == 12 || TY == 13);
};

template<int TY>
struct IqSmemLut {
    uint32_t dummy[1];
};

template<>
struct IqSmemLut<16> {
    __align__(16) uint64_t grid[256];
    __align__(16) uint8_t ks[128];
};

template<>
struct IqSmemLut<17> {
    __align__(16) uint64_t grid[512];
    __align__(16) uint8_t ks[128];
};

template<>
struct IqSmemLut<18> {
    __align__(16) uint32_t grid[256];
    __align__(16) uint8_t ks[128];
};

template<>
struct IqSmemLut<19> {
    __align__(16) uint16_t grid[2048];
};

template<>
struct IqSmemLut<21> {
    __align__(16) uint32_t grid[512];
};

template<>
struct IqSmemLut<22> {
    __align__(16) uint64_t grid[1024];
};

template<>
struct IqSmemLut<23> {
    __align__(16) int8_t nl[16];
};

template<>
struct IqSmemLut<29> {
    __align__(16) uint16_t grid[2048];
};

template<int TY>
__device__ __forceinline__ void iq_load_smem_lut(IqSmemLut<TY>& lut, int tid) {
    (void)lut;
    (void)tid;
}

template<>
__device__ __forceinline__ void iq_load_smem_lut<16>(IqSmemLut<16>& lut, int tid) {
    if (tid < 128) reinterpret_cast<uint4*>(lut.grid)[tid] = reinterpret_cast<const uint4*>(g_iq2xxs_grid)[tid];
    if (tid < 8) reinterpret_cast<uint4*>(lut.ks)[tid] = reinterpret_cast<const uint4*>(g_ksigns)[tid];
}

template<>
__device__ __forceinline__ void iq_load_smem_lut<17>(IqSmemLut<17>& lut, int tid) {
    reinterpret_cast<uint4*>(lut.grid)[tid] = reinterpret_cast<const uint4*>(g_iq2xs_grid)[tid];
    if (tid < 8) reinterpret_cast<uint4*>(lut.ks)[tid] = reinterpret_cast<const uint4*>(g_ksigns)[tid];
}

template<>
__device__ __forceinline__ void iq_load_smem_lut<18>(IqSmemLut<18>& lut, int tid) {
    if (tid < 64) reinterpret_cast<uint4*>(lut.grid)[tid] = reinterpret_cast<const uint4*>(g_iq3xxs_grid)[tid];
    if (tid < 8) reinterpret_cast<uint4*>(lut.ks)[tid] = reinterpret_cast<const uint4*>(g_ksigns)[tid];
}

template<>
__device__ __forceinline__ void iq_load_smem_lut<19>(IqSmemLut<19>& lut, int tid) {
    reinterpret_cast<uint4*>(lut.grid)[tid] = reinterpret_cast<const uint4*>(g_iq1s_grid)[tid];
}

template<>
__device__ __forceinline__ void iq_load_smem_lut<21>(IqSmemLut<21>& lut, int tid) {
    if (tid < 128) reinterpret_cast<uint4*>(lut.grid)[tid] = reinterpret_cast<const uint4*>(g_iq3s_grid)[tid];
}

template<>
__device__ __forceinline__ void iq_load_smem_lut<22>(IqSmemLut<22>& lut, int tid) {
    reinterpret_cast<uint4*>(lut.grid)[tid] = reinterpret_cast<const uint4*>(g_iq2s_grid)[tid];
    reinterpret_cast<uint4*>(lut.grid)[tid + 256] = reinterpret_cast<const uint4*>(g_iq2s_grid)[tid + 256];
}

template<>
__device__ __forceinline__ void iq_load_smem_lut<23>(IqSmemLut<23>& lut, int tid) {
    if (tid == 0) *reinterpret_cast<uint4*>(lut.nl) = *reinterpret_cast<const uint4*>(g_iq4nl);
}

template<>
__device__ __forceinline__ void iq_load_smem_lut<29>(IqSmemLut<29>& lut, int tid) {
    reinterpret_cast<uint4*>(lut.grid)[tid] = reinterpret_cast<const uint4*>(g_iq1s_grid)[tid];
}

__device__ __forceinline__ float iq_act(float x, int act_kind) {
    if (act_kind == 1) {
        float c = 0.7978845608f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + tanhf(c));
    }
    if (act_kind == 2) {
        float r = x > 0.0f ? x : 0.0f;
        return r * r;
    }
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float iq_act_mul(float g, float u, int act_kind) {
    if (act_kind == 3) {
        float gc = fminf(g, 10.0f);
        float uc = fminf(fmaxf(u, -10.0f), 10.0f);
        return (gc / (1.0f + __expf(-gc))) * uc;
    }
    return iq_act(g, act_kind) * u;
}

__device__ __forceinline__ void iq_get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& mn) {
    if (j < 4) {
        sc = __ldg(q + j) & 63u;
        mn = __ldg(q + j + 4) & 63u;
    } else {
        sc = (__ldg(q + j + 4) & 0x0fu) | ((__ldg(q + j - 4) >> 6) << 4);
        mn = (__ldg(q + j + 4) >> 4) | ((__ldg(q + j) >> 6) << 4);
    }
}

__device__ __forceinline__ int32_t iq_apply_signs4(uint32_t g4, uint32_t sg4) {
    uint32_t s = sg4 & 0x0fu;
    uint32_t s4 = (s * 0x00204081u) & 0x01010101u;
    uint32_t mask = s4 * 0xffu;
    return (int32_t)((g4 ^ mask) + s4);
}

__device__ __forceinline__ int32_t iq1_pack4(uint32_t p8, int d_i8) {
    int b0 = (((int)(p8 & 3u) - 1) * 8) + d_i8;
    int b1 = (((int)((p8 >> 2) & 3u) - 1) * 8) + d_i8;
    int b2 = (((int)((p8 >> 4) & 3u) - 1) * 8) + d_i8;
    int b3 = (((int)((p8 >> 6) & 3u) - 1) * 8) + d_i8;
    return (int32_t)(((uint32_t)(uint8_t)b0)
        | (((uint32_t)(uint8_t)b1) << 8)
        | (((uint32_t)(uint8_t)b2) << 16)
        | (((uint32_t)(uint8_t)b3) << 24));
}

__device__ __forceinline__ int32_t iq_pack4_i8(int b0, int b1, int b2, int b3) {
    return (int32_t)(((uint32_t)(uint8_t)b0)
        | (((uint32_t)(uint8_t)b1) << 8)
        | (((uint32_t)(uint8_t)b2) << 16)
        | (((uint32_t)(uint8_t)b3) << 24));
}

__device__ __forceinline__ float iq_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void iq_quantize_8_f16_regs(
    const __half* __restrict__ hp, int32_t& q0, int32_t& q1, float& xd, int& xsum)
{
    uint4 raw = *reinterpret_cast<const uint4*>(hp);
    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    float am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                     fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    xd = am * (1.0f / 127.0f);
    float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int a0 = max(-127, min(127, __float2int_rn(f0.x * inv)));
    int a1 = max(-127, min(127, __float2int_rn(f0.y * inv)));
    int a2 = max(-127, min(127, __float2int_rn(f1.x * inv)));
    int a3 = max(-127, min(127, __float2int_rn(f1.y * inv)));
    int a4 = max(-127, min(127, __float2int_rn(f2.x * inv)));
    int a5 = max(-127, min(127, __float2int_rn(f2.y * inv)));
    int a6 = max(-127, min(127, __float2int_rn(f3.x * inv)));
    int a7 = max(-127, min(127, __float2int_rn(f3.y * inv)));
    q0 = iq_pack4_i8(a0, a1, a2, a3);
    q1 = iq_pack4_i8(a4, a5, a6, a7);
    xsum = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

__device__ __forceinline__ uint4 iq_i8x8_to_h2x4(int32_t w0, int32_t w1, float dl, float ml) {
    float sdl = dl * 32.0f;
    float sml = ml * 32.0f;
    float v0 = fmaf((float)(int8_t)(w0 & 0xff), sdl, -sml);
    float v1 = fmaf((float)(int8_t)((w0 >> 8) & 0xff), sdl, -sml);
    float v2 = fmaf((float)(int8_t)((w0 >> 16) & 0xff), sdl, -sml);
    float v3 = fmaf((float)(int8_t)((w0 >> 24) & 0xff), sdl, -sml);
    float v4 = fmaf((float)(int8_t)(w1 & 0xff), sdl, -sml);
    float v5 = fmaf((float)(int8_t)((w1 >> 8) & 0xff), sdl, -sml);
    float v6 = fmaf((float)(int8_t)((w1 >> 16) & 0xff), sdl, -sml);
    float v7 = fmaf((float)(int8_t)((w1 >> 24) & 0xff), sdl, -sml);
    __half2 h0 = __floats2half2_rn(v0, v1);
    __half2 h1 = __floats2half2_rn(v2, v3);
    __half2 h2 = __floats2half2_rn(v4, v5);
    __half2 h3 = __floats2half2_rn(v6, v7);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}

__global__ void cu_iq_quantize_x_q8_1_k(
    const float* __restrict__ x_f32,
    iq_q8_1_blk* __restrict__ xq_out,
    int k_dim, int b)
{
    int t = blockIdx.y;
    if (t >= b) return;
    int n_blk = k_dim >> 5;
    int bi = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bi >= n_blk) return;
    int lane = threadIdx.x & 31;
    float v = x_f32[(size_t)t * (size_t)k_dim + (bi << 5) + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(v * inv)));
    int hsum = qi;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) hsum += __shfl_xor_sync(0xffffffffu, hsum, off);
    int s_lo = __shfl_sync(0xffffffffu, hsum, 0);
    int s_hi = __shfl_sync(0xffffffffu, hsum, 16);
    iq_q8_1_blk* dst = xq_out + (size_t)t * (size_t)n_blk + bi;
    reinterpret_cast<int8_t*>(dst->q)[lane] = (int8_t)qi;
    if (lane == 0) {
        dst->d = d;
        dst->s_lo = (int16_t)s_lo;
        dst->s_hi = (int16_t)s_hi;
    }
}

__global__ void cu_iq_f32_to_f16_k(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int total_elems)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 3 < total_elems) {
        float4 v = *reinterpret_cast<const float4*>(src + idx);
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst + idx) = u;
    }
}

template<int TY>
__device__ __forceinline__ void iq_decode8_i8_smem(
    const uint8_t* __restrict__ blk, int lane, const IqSmemLut<TY>& lut,
    int32_t& w0, int32_t& w1, float& dl, float& ml)
{
    int ib32 = lane >> 2;
    int l = lane & 3;
    ml = 0.0f;
    if constexpr (TY == 22) {
        float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
        uint32_t sc = (uint32_t)__ldg(blk + 74 + ib32);
        dl = d * (0.5f + (float)(l < 2 ? (sc & 0x0fu) : (sc >> 4))) * 0.25f;
        uint32_t qh_b = (uint32_t)__ldg(blk + 66 + ib32);
        uint32_t idx = (uint32_t)__ldg(blk + 2 + ib32 * 4 + l) | (((qh_b >> (2 * l)) & 3u) << 8);
        uint64_t g64 = lut.grid[idx];
        uint32_t sg = (uint32_t)__ldg(blk + 34 + ib32 * 4 + l);
        w0 = iq_apply_signs4((uint32_t)g64, sg);
        w1 = iq_apply_signs4((uint32_t)(g64 >> 32), sg >> 4);
    } else if constexpr (TY == 17) {
        float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
        uint32_t sc = (uint32_t)__ldg(blk + 66 + ib32);
        dl = d * (0.5f + (float)(l < 2 ? (sc & 0x0fu) : (sc >> 4))) * 0.25f;
        uint32_t q16 = (uint32_t)iq_u16(blk + 2 + (ib32 * 4 + l) * 2);
        uint64_t g64 = lut.grid[q16 & 511u];
        uint32_t sg = (uint32_t)lut.ks[(q16 >> 9) & 127u];
        w0 = iq_apply_signs4((uint32_t)g64, sg);
        w1 = iq_apply_signs4((uint32_t)(g64 >> 32), sg >> 4);
    } else if constexpr (TY == 16) {
        float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
        int off = 2 + ib32 * 8;
        uint32_t a0 = iq_u32(blk + off);
        uint32_t a1 = iq_u32(blk + off + 4);
        dl = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
        uint64_t g64 = lut.grid[(a0 >> (8 * l)) & 0xffu];
        uint32_t sg = (uint32_t)lut.ks[(a1 >> (7 * l)) & 127u];
        w0 = iq_apply_signs4((uint32_t)g64, sg);
        w1 = iq_apply_signs4((uint32_t)(g64 >> 32), sg >> 4);
    } else if constexpr (TY == 21) {
        float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
        int ib = ib32 >> 1;
        int half = ib32 & 1;
        uint32_t sc = (uint32_t)__ldg(blk + 106 + ib);
        dl = d * (float)(1 + 2 * (int)(half ? (sc >> 4) : (sc & 0x0fu)));
        uint32_t qh_b = (uint32_t)__ldg(blk + 66 + ib32);
        int qs_off = 2 + ib32 * 8;
        uint32_t i1 = (uint32_t)__ldg(blk + qs_off + 2 * l) | (((qh_b >> (2 * l)) & 1u) << 8);
        uint32_t i2 = (uint32_t)__ldg(blk + qs_off + 2 * l + 1) | (((qh_b >> (2 * l + 1)) & 1u) << 8);
        uint32_t g1 = lut.grid[i1];
        uint32_t g2 = lut.grid[i2];
        uint32_t sg = (uint32_t)__ldg(blk + 74 + ib32 * 4 + l);
        w0 = iq_apply_signs4(g1, sg);
        w1 = iq_apply_signs4(g2, sg >> 4);
    } else if constexpr (TY == 18) {
        float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
        uint32_t aux32 = iq_u32(blk + 66 + ib32 * 4);
        dl = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        uint32_t sg = (uint32_t)lut.ks[(aux32 >> (7 * l)) & 127u];
        uint32_t g1 = lut.grid[__ldg(blk + 2 + ib32 * 8 + 2 * l)];
        uint32_t g2 = lut.grid[__ldg(blk + 2 + ib32 * 8 + 2 * l + 1)];
        w0 = iq_apply_signs4(g1, sg);
        w1 = iq_apply_signs4(g2, sg >> 4);
    } else if constexpr (TY == 29) {
        uint32_t s_lo = __shfl_sync(0xffffffffu, lane == 0 ? iq_u32(blk + 48) : 0u, 0);
        uint32_t s_hi = __shfl_sync(0xffffffffu, lane == 0 ? iq_u32(blk + 52) : 0u, 0);
        uint16_t sc0 = (uint16_t)(s_lo & 0xffffu);
        uint16_t sc1 = (uint16_t)(s_lo >> 16);
        uint16_t sc2 = (uint16_t)(s_hi & 0xffffu);
        uint16_t sc3 = (uint16_t)(s_hi >> 16);
        uint16_t scale_u16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
        float d = iq_f16_u16(scale_u16);
        uint32_t sw_pair = (ib32 < 4) ? s_lo : s_hi;
        uint16_t sw = (uint16_t)((ib32 & 2) ? (sw_pair >> 16) : (sw_pair & 0xffffu));
        int sh = 6 * (ib32 & 1) + ((l >= 2) ? 3 : 0);
        dl = d * (float)(2 * (int)((sw >> sh) & 7u) + 1) * 0.125f;
        uint32_t hb = (uint32_t)__ldg(blk + 32 + ib32 * 2 + (l >> 1));
        uint32_t idx = (uint32_t)__ldg(blk + ib32 * 4 + l) | (((hb >> ((l & 1) ? 4 : 0)) & 7u) << 8);
        int d_i8 = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -1 : 1;
        uint32_t p = (uint32_t)lut.grid[idx];
        w0 = iq1_pack4(p, d_i8);
        w1 = iq1_pack4(p >> 8, d_i8);
    } else if constexpr (TY == 19) {
        float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
        uint32_t qhi = (uint32_t)iq_u16(blk + 34 + ib32 * 2);
        dl = d * (float)(2 * (int)((qhi >> 12) & 7u) + 1) * 0.125f;
        int d_i8 = (qhi & 0x8000u) ? -1 : 1;
        uint32_t idx = (uint32_t)__ldg(blk + 2 + ib32 * 4 + l) | (((qhi >> (3 * l)) & 7u) << 8);
        uint32_t p = (uint32_t)lut.grid[idx];
        w0 = iq1_pack4(p, d_i8);
        w1 = iq1_pack4(p >> 8, d_i8);
    } else if constexpr (TY == 12) {
        float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
        float dmin = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk + 2) : 0.0f, 0);
        int c = ib32 >> 1;
        int hi = ib32 & 1;
        uint8_t scv, mnv;
        iq_get_scale_min_k4(c * 2 + hi, blk + 4, scv, mnv);
        dl = d * (float)scv;
        ml = dmin * (float)mnv;
        const uint8_t* q = blk + 16 + c * 32 + l * 8;
        uint32_t u0 = iq_u32(q);
        uint32_t u1 = iq_u32(q + 4);
        w0 = (int32_t)(hi ? ((u0 >> 4) & 0x0f0f0f0fu) : (u0 & 0x0f0f0f0fu));
        w1 = (int32_t)(hi ? ((u1 >> 4) & 0x0f0f0f0fu) : (u1 & 0x0f0f0f0fu));
    } else if constexpr (TY == 13) {
        float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
        float dmin = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk + 2) : 0.0f, 0);
        int c = ib32 >> 1;
        int hi = ib32 & 1;
        uint8_t scv, mnv;
        iq_get_scale_min_k4(c * 2 + hi, blk + 4, scv, mnv);
        dl = d * (float)scv;
        ml = dmin * (float)mnv;
        uint8_t ubit = (uint8_t)(1u << (c * 2 + hi));
        const uint8_t* q = blk + 48 + c * 32 + l * 8;
        const uint8_t* h = blk + 16 + l * 8;
        int v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t qb = __ldg(q + j);
            v[j] = (int)(hi ? (qb >> 4) : (qb & 0x0fu)) + ((__ldg(h + j) & ubit) ? 16 : 0);
        }
        w0 = iq_pack4_i8(v[0], v[1], v[2], v[3]);
        w1 = iq_pack4_i8(v[4], v[5], v[6], v[7]);
    } else if constexpr (TY == 23) {
        float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
        uint16_t scales_h = __shfl_sync(0xffffffffu, lane == 0 ? (uint32_t)iq_u16(blk + 2) : 0u, 0);
        uint8_t sl = __ldg(blk + 4 + (ib32 >> 1));
        uint8_t ls = ((sl >> (4 * (ib32 & 1))) & 0x0fu) | (uint8_t)(((scales_h >> (2 * ib32)) & 3u) << 4);
        dl = d * (float)((int)ls - 32);
        int hi = l >> 1;
        const uint8_t* q = blk + 8 + ib32 * 16 + (l & 1) * 8;
        int v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t qb = __ldg(q + j);
            uint8_t qv = hi ? (qb >> 4) : (qb & 0x0fu);
            v[j] = (int)lut.nl[qv];
        }
        w0 = iq_pack4_i8(v[0], v[1], v[2], v[3]);
        w1 = iq_pack4_i8(v[4], v[5], v[6], v[7]);
    } else if constexpr (TY == 10) {
        float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk + 80) : 0.0f, 0);
        float dmin = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk + 82) : 0.0f, 0);
        int n = ib32 >> 2;
        int sh = (ib32 & 3) * 2;
        int is = n * 8 + (ib32 & 3) * 2 + (l >> 1);
        uint8_t s = __ldg(blk + is);
        dl = d * (float)(s & 0x0fu);
        ml = dmin * (float)(s >> 4);
        const uint8_t* q = blk + 16 + n * 32 + l * 8;
        uint32_t u0 = iq_u32(q);
        uint32_t u1 = iq_u32(q + 4);
        w0 = (int32_t)((u0 >> sh) & 0x03030303u);
        w1 = (int32_t)((u1 >> sh) & 0x03030303u);
    } else if constexpr (TY == 11) {
        float d_all = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk + 108) : 0.0f, 0);
        uint32_t a0 = __shfl_sync(0xffffffffu, lane == 0 ? iq_u32(blk + 96) : 0u, 0);
        uint32_t a1 = __shfl_sync(0xffffffffu, lane == 0 ? iq_u32(blk + 100) : 0u, 0);
        uint32_t a2 = __shfl_sync(0xffffffffu, lane == 0 ? iq_u32(blk + 104) : 0u, 0);
        int n = ib32 >> 2;
        int sh = (ib32 & 3) * 2;
        int is = n * 8 + (ib32 & 3) * 2 + (l >> 1);
        int wi = is >> 2;
        int bj = is & 3;
        uint32_t km1 = 0x03030303u;
        uint32_t km2 = 0x0f0f0f0fu;
        uint32_t wv = (wi == 0) ? ((a0 & km2) | (((a2 >> 0) & km1) << 4))
                    : (wi == 1) ? ((a1 & km2) | (((a2 >> 2) & km1) << 4))
                    : (wi == 2) ? (((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4))
                    : (((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4));
        int sv = (int)((wv >> (8 * bj)) & 0xffu) - 32;
        dl = d_all * (float)sv;
        uint8_t m = (uint8_t)(1u << (n * 4 + (ib32 & 3)));
        const uint8_t* q = blk + 32 + n * 32 + l * 8;
        const uint8_t* h = blk + l * 8;
        int v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = (int)((__ldg(q + j) >> sh) & 3u) - ((__ldg(h + j) & m) ? 0 : 4);
        }
        w0 = iq_pack4_i8(v[0], v[1], v[2], v[3]);
        w1 = iq_pack4_i8(v[4], v[5], v[6], v[7]);
    } else if constexpr (TY == 14) {
        float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk + 208) : 0.0f, 0);
        int half = ib32 >> 2;
        int qgrp = ib32 & 3;
        int l_base = l * 8;
        int is = (l >= 2) ? 1 : 0;
        dl = d * (float)(int8_t)__ldg(blk + 192 + half * 8 + is + qgrp * 2);
        const uint8_t* ql_p = blk + half * 64 + ((qgrp & 1) ? 32 : 0) + l_base;
        const uint8_t* qh_p = blk + 128 + half * 32 + l_base;
        int ql_hi = (qgrp >= 2);
        int qh_sh = qgrp * 2;
        int v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t qlb = __ldg(ql_p + j);
            uint8_t qhb = __ldg(qh_p + j);
            v[j] = (int)((ql_hi ? (qlb >> 4) : (qlb & 0x0fu)) | (((qhb >> qh_sh) & 3u) << 4)) - 32;
        }
        w0 = iq_pack4_i8(v[0], v[1], v[2], v[3]);
        w1 = iq_pack4_i8(v[4], v[5], v[6], v[7]);
    } else {
        w0 = 0; w1 = 0; dl = 0.0f;
    }
}

__device__ __forceinline__ void iq_decode8_i8_dyn(
    int ty, const uint8_t* __restrict__ blk, int lane,
    int32_t& w0, int32_t& w1, float& dl, float& ml)
{
    int ib32 = lane >> 2;
    int l = lane & 3;
    ml = 0.0f;
    switch (ty) {
        case 22: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            uint32_t sc = (uint32_t)__ldg(blk + 74 + ib32);
            dl = d * (0.5f + (float)(l < 2 ? (sc & 0x0fu) : (sc >> 4))) * 0.25f;
            uint32_t qh_b = (uint32_t)__ldg(blk + 66 + ib32);
            uint32_t idx = (uint32_t)__ldg(blk + 2 + ib32 * 4 + l) | (((qh_b >> (2 * l)) & 3u) << 8);
            uint64_t g64 = __ldg(&g_iq2s_grid[idx]);
            uint32_t sg = (uint32_t)__ldg(blk + 34 + ib32 * 4 + l);
            w0 = iq_apply_signs4((uint32_t)g64, sg);
            w1 = iq_apply_signs4((uint32_t)(g64 >> 32), sg >> 4);
            return;
        }
        case 17: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            uint32_t sc = (uint32_t)__ldg(blk + 66 + ib32);
            dl = d * (0.5f + (float)(l < 2 ? (sc & 0x0fu) : (sc >> 4))) * 0.25f;
            uint32_t q16 = (uint32_t)iq_u16(blk + 2 + (ib32 * 4 + l) * 2);
            uint64_t g64 = __ldg(&g_iq2xs_grid[q16 & 511u]);
            uint32_t sg = (uint32_t)__ldg(&g_ksigns[(q16 >> 9) & 127u]);
            w0 = iq_apply_signs4((uint32_t)g64, sg);
            w1 = iq_apply_signs4((uint32_t)(g64 >> 32), sg >> 4);
            return;
        }
        case 16: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            int off = 2 + ib32 * 8;
            uint32_t a0 = iq_u32(blk + off);
            uint32_t a1 = iq_u32(blk + off + 4);
            dl = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
            uint64_t g64 = __ldg(&g_iq2xxs_grid[(a0 >> (8 * l)) & 0xffu]);
            uint32_t sg = (uint32_t)__ldg(&g_ksigns[(a1 >> (7 * l)) & 127u]);
            w0 = iq_apply_signs4((uint32_t)g64, sg);
            w1 = iq_apply_signs4((uint32_t)(g64 >> 32), sg >> 4);
            return;
        }
        case 21: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            int ib = ib32 >> 1;
            int half = ib32 & 1;
            uint32_t sc = (uint32_t)__ldg(blk + 106 + ib);
            dl = d * (float)(1 + 2 * (int)(half ? (sc >> 4) : (sc & 0x0fu)));
            uint32_t qh_b = (uint32_t)__ldg(blk + 66 + ib32);
            int qs_off = 2 + ib32 * 8;
            uint32_t i1 = (uint32_t)__ldg(blk + qs_off + 2 * l) | (((qh_b >> (2 * l)) & 1u) << 8);
            uint32_t i2 = (uint32_t)__ldg(blk + qs_off + 2 * l + 1) | (((qh_b >> (2 * l + 1)) & 1u) << 8);
            uint32_t g1 = __ldg(&g_iq3s_grid[i1]);
            uint32_t g2 = __ldg(&g_iq3s_grid[i2]);
            uint32_t sg = (uint32_t)__ldg(blk + 74 + ib32 * 4 + l);
            w0 = iq_apply_signs4(g1, sg);
            w1 = iq_apply_signs4(g2, sg >> 4);
            return;
        }
        case 18: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            uint32_t aux32 = iq_u32(blk + 66 + ib32 * 4);
            dl = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            uint32_t sg = (uint32_t)__ldg(&g_ksigns[(aux32 >> (7 * l)) & 127u]);
            uint32_t g1 = __ldg(&g_iq3xxs_grid[__ldg(blk + 2 + ib32 * 8 + 2 * l)]);
            uint32_t g2 = __ldg(&g_iq3xxs_grid[__ldg(blk + 2 + ib32 * 8 + 2 * l + 1)]);
            w0 = iq_apply_signs4(g1, sg);
            w1 = iq_apply_signs4(g2, sg >> 4);
            return;
        }
        case 29: {
            uint32_t s_lo = __shfl_sync(0xffffffffu, lane == 0 ? iq_u32(blk + 48) : 0u, 0);
            uint32_t s_hi = __shfl_sync(0xffffffffu, lane == 0 ? iq_u32(blk + 52) : 0u, 0);
            uint16_t sc0 = (uint16_t)(s_lo & 0xffffu);
            uint16_t sc1 = (uint16_t)(s_lo >> 16);
            uint16_t sc2 = (uint16_t)(s_hi & 0xffffu);
            uint16_t sc3 = (uint16_t)(s_hi >> 16);
            uint16_t scale_u16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
            float d = iq_f16_u16(scale_u16);
            uint32_t sw_pair = (ib32 < 4) ? s_lo : s_hi;
            uint16_t sw = (uint16_t)((ib32 & 2) ? (sw_pair >> 16) : (sw_pair & 0xffffu));
            int sh = 6 * (ib32 & 1) + ((l >= 2) ? 3 : 0);
            dl = d * (float)(2 * (int)((sw >> sh) & 7u) + 1) * 0.125f;
            uint32_t hb = (uint32_t)__ldg(blk + 32 + ib32 * 2 + (l >> 1));
            uint32_t idx = (uint32_t)__ldg(blk + ib32 * 4 + l) | (((hb >> ((l & 1) ? 4 : 0)) & 7u) << 8);
            int d_i8 = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -1 : 1;
            uint32_t p = (uint32_t)__ldg(&g_iq1s_grid[idx]);
            w0 = iq1_pack4(p, d_i8);
            w1 = iq1_pack4(p >> 8, d_i8);
            return;
        }
        case 19: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            uint32_t qhi = (uint32_t)iq_u16(blk + 34 + ib32 * 2);
            dl = d * (float)(2 * (int)((qhi >> 12) & 7u) + 1) * 0.125f;
            int d_i8 = (qhi & 0x8000u) ? -1 : 1;
            uint32_t idx = (uint32_t)__ldg(blk + 2 + ib32 * 4 + l) | (((qhi >> (3 * l)) & 7u) << 8);
            uint32_t p = (uint32_t)__ldg(&g_iq1s_grid[idx]);
            w0 = iq1_pack4(p, d_i8);
            w1 = iq1_pack4(p >> 8, d_i8);
            return;
        }
        case 12: { IqSmemLut<12> d{}; iq_decode8_i8_smem<12>(blk, lane, d, w0, w1, dl, ml); return; }
        case 13: { IqSmemLut<13> d{}; iq_decode8_i8_smem<13>(blk, lane, d, w0, w1, dl, ml); return; }
        case 23: {
            float d = __shfl_sync(0xffffffffu, lane == 0 ? iq_f16(blk) : 0.0f, 0);
            uint16_t scales_h = __shfl_sync(0xffffffffu, lane == 0 ? (uint32_t)iq_u16(blk + 2) : 0u, 0);
            uint8_t sl = __ldg(blk + 4 + (ib32 >> 1));
            uint8_t ls = ((sl >> (4 * (ib32 & 1))) & 0x0fu) | (uint8_t)(((scales_h >> (2 * ib32)) & 3u) << 4);
            dl = d * (float)((int)ls - 32);
            int hi = l >> 1;
            const uint8_t* q = blk + 8 + ib32 * 16 + (l & 1) * 8;
            int v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t qb = __ldg(q + j);
                v[j] = (int)__ldg(&g_iq4nl[hi ? (qb >> 4) : (qb & 0x0fu)]);
            }
            w0 = iq_pack4_i8(v[0], v[1], v[2], v[3]);
            w1 = iq_pack4_i8(v[4], v[5], v[6], v[7]);
            return;
        }
        case 10: { IqSmemLut<10> d{}; iq_decode8_i8_smem<10>(blk, lane, d, w0, w1, dl, ml); return; }
        case 11: { IqSmemLut<11> d{}; iq_decode8_i8_smem<11>(blk, lane, d, w0, w1, dl, ml); return; }
        case 14: { IqSmemLut<14> d{}; iq_decode8_i8_smem<14>(blk, lane, d, w0, w1, dl, ml); return; }
        default: { w0 = 0; w1 = 0; dl = 0.0f; ml = 0.0f; return; }
    }
}

template<int TY>
__device__ __forceinline__ float iq_dp4a_accum(
    int32_t w0, int32_t w1, float dl, float ml,
    int32_t x0, int32_t x1, float xd, int16_t s_lo, int16_t s_hi, int l, float acc)
{
    int32_t dp = __dp4a(w0, x0, 0);
    dp = __dp4a(w1, x1, dp);
    acc = fmaf((float)dp, dl * xd, acc);
    if constexpr (IqTraits<TY>::HAS_MIN) {
        if constexpr (TY == 10) {
            if (l == 0) acc = fmaf(-ml * xd, (float)s_lo, acc);
            else if (l == 2) acc = fmaf(-ml * xd, (float)s_hi, acc);
        } else {
            if (l == 0) acc = fmaf(-ml * xd, (float)((int)s_lo + (int)s_hi), acc);
        }
    }
    return acc;
}

template<int TY>
__device__ __forceinline__ float iq_dp4a_accum8(
    int32_t w0, int32_t w1, float dl, float ml,
    int32_t x0, int32_t x1, float xd, int xsum, float acc)
{
    int32_t dp = __dp4a(w0, x0, 0);
    dp = __dp4a(w1, x1, dp);
    acc = fmaf((float)dp, dl * xd, acc);
    if constexpr (IqTraits<TY>::HAS_MIN) {
        acc = fmaf(-ml * xd, (float)xsum, acc);
    }
    return acc;
}

__device__ __forceinline__ float iq_dp4a_accum_dyn(
    int ty, int32_t w0, int32_t w1, float dl, float ml,
    int32_t x0, int32_t x1, float xd, int16_t s_lo, int16_t s_hi, int l, float acc)
{
    int32_t dp = __dp4a(w0, x0, 0);
    dp = __dp4a(w1, x1, dp);
    acc = fmaf((float)dp, dl * xd, acc);
    if (ty == 12 || ty == 13) {
        if (l == 0) acc = fmaf(-ml * xd, (float)((int)s_lo + (int)s_hi), acc);
    } else if (ty == 10) {
        if (l == 0) acc = fmaf(-ml * xd, (float)s_lo, acc);
        else if (l == 2) acc = fmaf(-ml * xd, (float)s_hi, acc);
    }
    return acc;
}

template<int TY>
__global__ __launch_bounds__(256, 3) void cu_moe_gu_act_iq_dp4a_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const iq_q8_1_blk* __restrict__ xq_in,
    const int* __restrict__ d_itop,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int topk, int b, int act_kind)
{
    int pair_idx = blockIdx.y;
    if (pair_idx >= b * topk) return;
    int t = pair_idx / topk;
    int eid = d_itop[pair_idx];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ib32 = lane >> 2;
    int l = lane & 3;
    int row_base = blockIdx.x * 32;
    if (row_base >= n_ff) return;

    __shared__ IqSmemLut<TY> sm_lut;
    extern __shared__ uint8_t dyn_sm[];

    int n_blk = k_dim >> 5;
    int32_t* sm_xq = reinterpret_cast<int32_t*>(dyn_sm);
    float* sm_xd = reinterpret_cast<float*>(sm_xq + n_blk * 8);
    int16_t* sm_slo = reinterpret_cast<int16_t*>(sm_xd + n_blk);
    int16_t* sm_shi = sm_slo + n_blk;

    iq_load_smem_lut<TY>(sm_lut, tid);
    const iq_q8_1_blk* xr = xq_in + (size_t)t * (size_t)n_blk;
    for (int bi = wid; bi < n_blk; bi += 8) {
        if (lane < 8) sm_xq[bi * 8 + lane] = xr[bi].q[lane];
        if (lane == 0) {
            sm_xd[bi] = xr[bi].d;
            sm_slo[bi] = xr[bi].s_lo;
            sm_shi[bi] = xr[bi].s_hi;
        }
    }
    __syncthreads();

    int n_sb = k_dim >> 8;
    constexpr int bb = IqTraits<TY>::BB;
    size_t rb = (size_t)n_sb * (size_t)bb;
    int r0 = row_base + wid * 4;
    const uint8_t* gp[4];
    const uint8_t* up[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rr = (r0 + j < n_ff) ? (r0 + j) : (n_ff - 1);
        gp[j] = w_gate_exps + ((size_t)eid * (size_t)n_ff + (size_t)rr) * rb;
        up[j] = w_up_exps + ((size_t)eid * (size_t)n_ff + (size_t)rr) * rb;
    }

    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = 0; sb < n_sb; ++sb) {
        int bi = (sb << 3) + ib32;
        int32_t x0 = sm_xq[bi * 8 + l * 2 + 0];
        int32_t x1 = sm_xq[bi * 8 + l * 2 + 1];
        float xd = sm_xd[bi];
        int16_t slo = sm_slo[bi];
        int16_t shi = sm_shi[bi];
        size_t boff = (size_t)sb * (size_t)bb;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int32_t wg0, wg1, wu0, wu1;
            float dg, mg, du, mu;
            iq_decode8_i8_smem<TY>(gp[j] + boff, lane, sm_lut, wg0, wg1, dg, mg);
            g_acc[j] = iq_dp4a_accum<TY>(wg0, wg1, dg, mg, x0, x1, xd, slo, shi, l, g_acc[j]);
            iq_decode8_i8_smem<TY>(up[j] + boff, lane, sm_lut, wu0, wu1, du, mu);
            u_acc[j] = iq_dp4a_accum<TY>(wu0, wu1, du, mu, x0, x1, xd, slo, shi, l, u_acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float gv = iq_warp_sum(g_acc[j]);
        float uv = iq_warp_sum(u_acc[j]);
        if (lane == 0 && r0 + j < n_ff) {
            act_f16[(size_t)pair_idx * (size_t)n_ff + (size_t)(r0 + j)] = __float2half(iq_act_mul(gv, uv, act_kind));
        }
    }
}

template<int TY>
__global__ __launch_bounds__(256, 3) void cu_moe_dn_iq_dp4a_k(
    const uint8_t* __restrict__ w_down_exps,
    const __half* __restrict__ act_f16,
    const int* __restrict__ d_itop,
    const float* __restrict__ d_wtop,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk, int b)
{
    int t = blockIdx.y;
    if (t >= b) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row_base = blockIdx.x * 32;
    if (row_base >= n_embd) return;

    __shared__ IqSmemLut<TY> sm_lut;
    extern __shared__ __half sm_ah[];

    iq_load_smem_lut<TY>(sm_lut, tid);
    const __half* a_base = act_f16 + (size_t)t * (size_t)topk * (size_t)n_ff;
    int tot8 = (topk * n_ff) >> 3;
    for (int i = tid; i < tot8; i += 256) {
        reinterpret_cast<uint4*>(sm_ah)[i] = reinterpret_cast<const uint4*>(a_base)[i];
    }
    __syncthreads();

    int n_sb = n_ff >> 8;
    constexpr int bb = IqTraits<TY>::BB;
    size_t d_rb = (size_t)n_sb * (size_t)bb;
    size_t d_eb = (size_t)n_embd * d_rb;
    int r0 = row_base + wid * 4;

    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ki = 0; ki < topk; ++ki) {
        int eid = d_itop[t * topk + ki];
        float wt = d_wtop[t * topk + ki];
        const uint8_t* dp_e = w_down_exps + (size_t)eid * d_eb;
        const __half* ab = sm_ah + (size_t)ki * (size_t)n_ff;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int sb = 0; sb < n_sb; ++sb) {
            int32_t x0, x1;
            float xd;
            int xsum;
            iq_quantize_8_f16_regs(ab + (sb << 8) + (lane << 3), x0, x1, xd, xsum);
            size_t boff = (size_t)sb * (size_t)bb;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rr = (r0 + j < n_embd) ? (r0 + j) : (n_embd - 1);
                int32_t wd0, wd1;
                float dd, md;
                iq_decode8_i8_smem<TY>(dp_e + (size_t)rr * d_rb + boff, lane, sm_lut, wd0, wd1, dd, md);
                acc[j] = iq_dp4a_accum8<TY>(wd0, wd1, dd, md, x0, x1, xd, xsum, acc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = iq_warp_sum(acc[j]);
            if (lane == 0) sum[j] = fmaf(v, wt, sum[j]);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (r0 + j < n_embd) {
                out_f32[(size_t)t * (size_t)n_embd + (size_t)(r0 + j)] = sum[j];
            }
        }
    }
}

__global__ void cu_moe_gu_act_iq_dyn_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const iq_q8_1_blk* __restrict__ xq_in,
    const int* __restrict__ d_itop,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int topk, int b,
    int gate_ty, int up_ty, int act_kind)
{
    int pair_idx = blockIdx.y;
    if (pair_idx >= b * topk) return;
    int t = pair_idx / topk;
    int eid = d_itop[pair_idx];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ib32 = lane >> 2;
    int l = lane & 3;
    int row_base = blockIdx.x * 32;
    if (row_base >= n_ff) return;

    extern __shared__ uint8_t dyn_sm[];
    int n_blk = k_dim >> 5;
    int32_t* sm_xq = reinterpret_cast<int32_t*>(dyn_sm);
    float* sm_xd = reinterpret_cast<float*>(sm_xq + n_blk * 8);
    int16_t* sm_slo = reinterpret_cast<int16_t*>(sm_xd + n_blk);
    int16_t* sm_shi = sm_slo + n_blk;

    const iq_q8_1_blk* xr = xq_in + (size_t)t * (size_t)n_blk;
    for (int bi = wid; bi < n_blk; bi += 8) {
        if (lane < 8) sm_xq[bi * 8 + lane] = xr[bi].q[lane];
        if (lane == 0) {
            sm_xd[bi] = xr[bi].d;
            sm_slo[bi] = xr[bi].s_lo;
            sm_shi[bi] = xr[bi].s_hi;
        }
    }
    __syncthreads();

    int n_sb = k_dim >> 8;
    int gb = iq_block_bytes(gate_ty);
    int ub = iq_block_bytes(up_ty);
    size_t g_rb = (size_t)n_sb * (size_t)gb;
    size_t u_rb = (size_t)n_sb * (size_t)ub;
    int r0 = row_base + wid * 4;

    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sb = 0; sb < n_sb; ++sb) {
        int bi = (sb << 3) + ib32;
        int32_t x0 = sm_xq[bi * 8 + l * 2 + 0];
        int32_t x1 = sm_xq[bi * 8 + l * 2 + 1];
        float xd = sm_xd[bi];
        int16_t slo = sm_slo[bi];
        int16_t shi = sm_shi[bi];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int rr = (r0 + j < n_ff) ? (r0 + j) : (n_ff - 1);
            const uint8_t* gp = w_gate_exps + ((size_t)eid * (size_t)n_ff + (size_t)rr) * g_rb + (size_t)sb * (size_t)gb;
            const uint8_t* up = w_up_exps + ((size_t)eid * (size_t)n_ff + (size_t)rr) * u_rb + (size_t)sb * (size_t)ub;
            int32_t wg0, wg1, wu0, wu1;
            float dg, mg, du, mu;
            iq_decode8_i8_dyn(gate_ty, gp, lane, wg0, wg1, dg, mg);
            g_acc[j] = iq_dp4a_accum_dyn(gate_ty, wg0, wg1, dg, mg, x0, x1, xd, slo, shi, l, g_acc[j]);
            iq_decode8_i8_dyn(up_ty, up, lane, wu0, wu1, du, mu);
            u_acc[j] = iq_dp4a_accum_dyn(up_ty, wu0, wu1, du, mu, x0, x1, xd, slo, shi, l, u_acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float gv = iq_warp_sum(g_acc[j]);
        float uv = iq_warp_sum(u_acc[j]);
        if (lane == 0 && r0 + j < n_ff) {
            act_f16[(size_t)pair_idx * (size_t)n_ff + (size_t)(r0 + j)] = __float2half(iq_act_mul(gv, uv, act_kind));
        }
    }
}

__global__ void cu_moe_gu_act_grouped_iq_dyn_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const iq_q8_1_blk* __restrict__ xq_in,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int topk,
    int gate_ty, int up_ty, int act_kind)
{
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ib32 = lane >> 2;
    int l = lane & 3;
    int row_base = blockIdx.x * 32;
    if (row_base >= n_ff) return;

    int n_blk = k_dim >> 5;
    int n_sb = k_dim >> 8;
    int gb = iq_block_bytes(gate_ty);
    int ub = iq_block_bytes(up_ty);
    size_t g_rb = (size_t)n_sb * (size_t)gb;
    size_t u_rb = (size_t)n_sb * (size_t)ub;
    int r0 = row_base + wid * 4;

    __shared__ int sm_pairs[4];
    extern __shared__ uint8_t dyn_sm[];
    int32_t* sm_xq = reinterpret_cast<int32_t*>(dyn_sm);
    float* sm_xd = reinterpret_cast<float*>(sm_xq + 4 * n_blk * 8);
    int16_t* sm_slo = reinterpret_cast<int16_t*>(sm_xd + 4 * n_blk);
    int16_t* sm_shi = sm_slo + 4 * n_blk;

    for (int p = p0; p < p1; p += 4) {
        int cnt = (p1 - p < 4) ? (p1 - p) : 4;
        if (tid < cnt) sm_pairs[tid] = d_exp_pairs[p + tid];
        __syncthreads();
        for (int idx = wid; idx < cnt * n_blk; idx += 8) {
            int m = idx / n_blk;
            int bi = idx - m * n_blk;
            int t = sm_pairs[m] / topk;
            const iq_q8_1_blk& xb = xq_in[(size_t)t * (size_t)n_blk + bi];
            if (lane < 8) sm_xq[idx * 8 + lane] = xb.q[lane];
            if (lane == 0) {
                sm_xd[idx] = xb.d;
                sm_slo[idx] = xb.s_lo;
                sm_shi[idx] = xb.s_hi;
            }
        }
        __syncthreads();

        float g_acc[4][4] = {{0}};
        float u_acc[4][4] = {{0}};
        for (int sb = 0; sb < n_sb; ++sb) {
            int bi = (sb << 3) + ib32;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rr = (r0 + j < n_ff) ? (r0 + j) : (n_ff - 1);
                const uint8_t* gp = w_gate_exps + ((size_t)eid * (size_t)n_ff + (size_t)rr) * g_rb + (size_t)sb * (size_t)gb;
                const uint8_t* up = w_up_exps + ((size_t)eid * (size_t)n_ff + (size_t)rr) * u_rb + (size_t)sb * (size_t)ub;
                int32_t wg0, wg1, wu0, wu1;
                float dg, mg, du, mu;
                iq_decode8_i8_dyn(gate_ty, gp, lane, wg0, wg1, dg, mg);
                iq_decode8_i8_dyn(up_ty, up, lane, wu0, wu1, du, mu);
                for (int m = 0; m < cnt; ++m) {
                    int bidx = m * n_blk + bi;
                    int32_t x0 = sm_xq[bidx * 8 + l * 2 + 0];
                    int32_t x1 = sm_xq[bidx * 8 + l * 2 + 1];
                    float xd = sm_xd[bidx];
                    int16_t slo = sm_slo[bidx];
                    int16_t shi = sm_shi[bidx];
                    g_acc[m][j] = iq_dp4a_accum_dyn(gate_ty, wg0, wg1, dg, mg, x0, x1, xd, slo, shi, l, g_acc[m][j]);
                    u_acc[m][j] = iq_dp4a_accum_dyn(up_ty, wu0, wu1, du, mu, x0, x1, xd, slo, shi, l, u_acc[m][j]);
                }
            }
        }
        for (int m = 0; m < cnt; ++m) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gv = iq_warp_sum(g_acc[m][j]);
                float uv = iq_warp_sum(u_acc[m][j]);
                if (lane == 0 && r0 + j < n_ff) {
                    act_f16[(size_t)sm_pairs[m] * (size_t)n_ff + (size_t)(r0 + j)] = __float2half(iq_act_mul(gv, uv, act_kind));
                }
            }
        }
        __syncthreads();
    }
}

template<int TY>
__global__ __launch_bounds__(256, 3) void cu_moe_gu_act_grouped_iq_dp4a_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const iq_q8_1_blk* __restrict__ xq_in,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int topk, int act_kind)
{
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ib32 = lane >> 2;
    int l = lane & 3;
    int row_base = blockIdx.x * 32;
    if (row_base >= n_ff) return;

    __shared__ IqSmemLut<TY> sm_lut;
    __shared__ int sm_pairs[4];
    extern __shared__ uint8_t dyn_sm[];

    int n_blk = k_dim >> 5;
    int n_sb = k_dim >> 8;
    int32_t* sm_xq = reinterpret_cast<int32_t*>(dyn_sm);
    float* sm_xd = reinterpret_cast<float*>(sm_xq + 4 * n_blk * 8);
    int16_t* sm_slo = reinterpret_cast<int16_t*>(sm_xd + 4 * n_blk);
    int16_t* sm_shi = sm_slo + 4 * n_blk;

    iq_load_smem_lut<TY>(sm_lut, tid);

    constexpr int bb = IqTraits<TY>::BB;
    size_t rb = (size_t)n_sb * (size_t)bb;
    int r0 = row_base + wid * 4;
    const uint8_t* gp[4];
    const uint8_t* up[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rr = (r0 + j < n_ff) ? (r0 + j) : (n_ff - 1);
        gp[j] = w_gate_exps + ((size_t)eid * (size_t)n_ff + (size_t)rr) * rb;
        up[j] = w_up_exps + ((size_t)eid * (size_t)n_ff + (size_t)rr) * rb;
    }

    for (int p = p0; p < p1; p += 4) {
        int cnt = (p1 - p < 4) ? (p1 - p) : 4;
        if (tid < cnt) sm_pairs[tid] = d_exp_pairs[p + tid];
        __syncthreads();
        for (int idx = wid; idx < cnt * n_blk; idx += 8) {
            int m = idx / n_blk;
            int bi = idx - m * n_blk;
            int t = sm_pairs[m] / topk;
            const iq_q8_1_blk& xb = xq_in[(size_t)t * (size_t)n_blk + bi];
            if (lane < 8) sm_xq[idx * 8 + lane] = xb.q[lane];
            if (lane == 0) {
                sm_xd[idx] = xb.d;
                sm_slo[idx] = xb.s_lo;
                sm_shi[idx] = xb.s_hi;
            }
        }
        __syncthreads();

        if (cnt == 1) {
            float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int sb = 0; sb < n_sb; ++sb) {
                int bi = (sb << 3) + ib32;
                int32_t x0 = sm_xq[bi * 8 + l * 2 + 0];
                int32_t x1 = sm_xq[bi * 8 + l * 2 + 1];
                float xd = sm_xd[bi];
                int16_t slo = sm_slo[bi];
                int16_t shi = sm_shi[bi];
                size_t boff = (size_t)sb * (size_t)bb;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int32_t wg0, wg1, wu0, wu1;
                    float dg, mg, du, mu;
                    iq_decode8_i8_smem<TY>(gp[j] + boff, lane, sm_lut, wg0, wg1, dg, mg);
                    g_acc[j] = iq_dp4a_accum<TY>(wg0, wg1, dg, mg, x0, x1, xd, slo, shi, l, g_acc[j]);
                    iq_decode8_i8_smem<TY>(up[j] + boff, lane, sm_lut, wu0, wu1, du, mu);
                    u_acc[j] = iq_dp4a_accum<TY>(wu0, wu1, du, mu, x0, x1, xd, slo, shi, l, u_acc[j]);
                }
            }
            int pr = sm_pairs[0];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gv = iq_warp_sum(g_acc[j]);
                float uv = iq_warp_sum(u_acc[j]);
                if (lane == 0 && r0 + j < n_ff) {
                    act_f16[(size_t)pr * (size_t)n_ff + (size_t)(r0 + j)] = __float2half(iq_act_mul(gv, uv, act_kind));
                }
            }
        } else {
            float g_acc[4][4] = {{0}};
            float u_acc[4][4] = {{0}};
            for (int sb = 0; sb < n_sb; ++sb) {
                int bi = (sb << 3) + ib32;
                int32_t x0[4], x1[4];
                float xd[4];
                int16_t slo[4], shi[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < cnt) {
                        int bidx = m * n_blk + bi;
                        x0[m] = sm_xq[bidx * 8 + l * 2 + 0];
                        x1[m] = sm_xq[bidx * 8 + l * 2 + 1];
                        xd[m] = sm_xd[bidx];
                        slo[m] = sm_slo[bidx];
                        shi[m] = sm_shi[bidx];
                    }
                }
                size_t boff = (size_t)sb * (size_t)bb;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int32_t wg0, wg1, wu0, wu1;
                    float dg, mg, du, mu;
                    iq_decode8_i8_smem<TY>(gp[j] + boff, lane, sm_lut, wg0, wg1, dg, mg);
                    iq_decode8_i8_smem<TY>(up[j] + boff, lane, sm_lut, wu0, wu1, du, mu);
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < cnt) {
                            g_acc[m][j] = iq_dp4a_accum<TY>(wg0, wg1, dg, mg, x0[m], x1[m], xd[m], slo[m], shi[m], l, g_acc[m][j]);
                            u_acc[m][j] = iq_dp4a_accum<TY>(wu0, wu1, du, mu, x0[m], x1[m], xd[m], slo[m], shi[m], l, u_acc[m][j]);
                        }
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                int pr = sm_pairs[m];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float gv = iq_warp_sum(g_acc[m][j]);
                    float uv = iq_warp_sum(u_acc[m][j]);
                    if (lane == 0 && r0 + j < n_ff) {
                        act_f16[(size_t)pr * (size_t)n_ff + (size_t)(r0 + j)] = __float2half(iq_act_mul(gv, uv, act_kind));
                    }
                }
            }
        }
        __syncthreads();
    }
}

template<int TY>
__global__ __launch_bounds__(256, 3) void cu_moe_dn_grouped_iq_dp4a_k(
    const uint8_t* __restrict__ w_down_exps,
    const __half* __restrict__ act_f16,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk)
{
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row_base = blockIdx.x * 32;
    if (row_base >= n_embd) return;

    __shared__ IqSmemLut<TY> sm_lut;
    __shared__ int sm_pairs[8];
    __shared__ float sm_wts[8];
    extern __shared__ __half sm_ah[];

    int n_sb = n_ff >> 8;
    int tile_m = (n_ff <= 1536) ? 8 : 4;

    iq_load_smem_lut<TY>(sm_lut, tid);

    constexpr int bb = IqTraits<TY>::BB;
    size_t d_rb = (size_t)n_sb * (size_t)bb;
    int r0 = row_base + wid * 4;
    const uint8_t* dp[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rr = (r0 + j < n_embd) ? (r0 + j) : (n_embd - 1);
        dp[j] = w_down_exps + ((size_t)eid * (size_t)n_embd + (size_t)rr) * d_rb;
    }

    for (int p = p0; p < p1; p += tile_m) {
        int cnt = (p1 - p < tile_m) ? (p1 - p) : tile_m;
        if (tid < cnt) {
            int pr = d_exp_pairs[p + tid];
            sm_pairs[tid] = pr;
            sm_wts[tid] = d_wtop[pr];
        }
        __syncthreads();
        int n8 = n_ff >> 3;
        for (int m = 0; m < cnt; ++m) {
            const uint4* ar4 = reinterpret_cast<const uint4*>(act_f16 + (size_t)sm_pairs[m] * (size_t)n_ff);
            uint4* ad4 = reinterpret_cast<uint4*>(sm_ah + (size_t)m * (size_t)n_ff);
            for (int i = tid; i < n8; i += 256) ad4[i] = ar4[i];
        }
        __syncthreads();

        if (cnt == 1) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int sb = 0; sb < n_sb; ++sb) {
                int32_t x0, x1;
                float xd;
                int xsum;
                iq_quantize_8_f16_regs(sm_ah + (sb << 8) + (lane << 3), x0, x1, xd, xsum);
                size_t boff = (size_t)sb * (size_t)bb;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int32_t wd0, wd1;
                    float dd, md;
                    iq_decode8_i8_smem<TY>(dp[j] + boff, lane, sm_lut, wd0, wd1, dd, md);
                    acc[j] = iq_dp4a_accum8<TY>(wd0, wd1, dd, md, x0, x1, xd, xsum, acc[j]);
                }
            }
            int pr = sm_pairs[0];
            float wt = sm_wts[0];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = iq_warp_sum(acc[j]);
                if (lane == 0 && r0 + j < n_embd) {
                    float y = v * wt;
                    if (slots_f16 != nullptr) {
                        slots_f16[(size_t)pr * (size_t)n_embd + (size_t)(r0 + j)] = __float2half(y);
                    } else {
                        int t = pr / topk;
                        atomicAdd(out_f32 + (size_t)t * (size_t)n_embd + (size_t)(r0 + j), y);
                    }
                }
            }
        } else {
            float acc[8][4];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
            }
            for (int sb = 0; sb < n_sb; ++sb) {
                int32_t x0[8], x1[8];
                float xd[8];
                int xsum[8];
                for (int m = 0; m < cnt; ++m) {
                    iq_quantize_8_f16_regs(sm_ah + (size_t)m * (size_t)n_ff + (sb << 8) + (lane << 3), x0[m], x1[m], xd[m], xsum[m]);
                }
                size_t boff = (size_t)sb * (size_t)bb;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int32_t wd0, wd1;
                    float dd, md;
                    iq_decode8_i8_smem<TY>(dp[j] + boff, lane, sm_lut, wd0, wd1, dd, md);
                    for (int m = 0; m < cnt; ++m) {
                        acc[m][j] = iq_dp4a_accum8<TY>(wd0, wd1, dd, md, x0[m], x1[m], xd[m], xsum[m], acc[m][j]);
                    }
                }
            }
            for (int m = 0; m < cnt; ++m) {
                int pr = sm_pairs[m];
                float wt = sm_wts[m];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v = iq_warp_sum(acc[m][j]);
                    if (lane == 0 && r0 + j < n_embd) {
                        float y = v * wt;
                        if (slots_f16 != nullptr) {
                            slots_f16[(size_t)pr * (size_t)n_embd + (size_t)(r0 + j)] = __float2half(y);
                        } else {
                            int t = pr / topk;
                            atomicAdd(out_f32 + (size_t)t * (size_t)n_embd + (size_t)(r0 + j), y);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void iq_mma_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

template<int TY>
__global__ __launch_bounds__(256, 3) void cu_moe_gu_act_grouped_iq_mma_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const __half* __restrict__ x_f16,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ act_f16,
    int n_ff, int k_dim, int topk, int act_kind)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 1;
    int kw = wid >> 1;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;

    int n_sb = k_dim >> 8;
    constexpr int bb = IqTraits<TY>::BB;
    size_t rb = (size_t)n_sb * (size_t)bb;
    const uint8_t* wg_e = w_gate_exps + (size_t)eid * (size_t)n_ff * rb;
    const uint8_t* wu_e = w_up_exps + (size_t)eid * (size_t)n_ff * rb;

    __shared__ IqSmemLut<TY> sm_lut;
    __shared__ int sm_pairs[16];
    __shared__ union {
        struct {
            __align__(16) __half w[32][264];
            __align__(16) __half x[16][264];
        } inp;
        struct {
            float g[4][16][33];
            float u[4][16][33];
        } red;
    } sm;

    iq_load_smem_lut<TY>(sm_lut, tid);
    __syncthreads();

    int a_row = wm * 16 + (lane & 15);
    int a_koff = (lane >> 4) * 8;
    int b_tok = lane & 7;
    int b_koff = ((lane >> 3) & 1) * 8;

    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = (p1 - cur < 16) ? (p1 - cur) : 16;
        if (tid < 16) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();

        int n_ti = (cnt + 7) >> 3;
        float ag0[2] = {0.0f, 0.0f}, ag1[2] = {0.0f, 0.0f}, ag2[2] = {0.0f, 0.0f}, ag3[2] = {0.0f, 0.0f};
        float au0[2] = {0.0f, 0.0f}, au1[2] = {0.0f, 0.0f}, au2[2] = {0.0f, 0.0f}, au3[2] = {0.0f, 0.0f};

        for (int sb = 0; sb < n_sb; ++sb) {
            size_t boff = (size_t)sb * (size_t)bb;
            for (int li = tid; li < 16 * 32; li += 256) {
                int m = li >> 5;
                int c8 = li & 31;
                uint4* dst = reinterpret_cast<uint4*>(&sm.inp.x[m][c8 * 8]);
                if (m < cnt) {
                    int t = sm_pairs[m] / topk;
                    const uint4* src = reinterpret_cast<const uint4*>(x_f16 + (size_t)t * (size_t)k_dim + (sb << 8) + c8 * 8);
                    *dst = __ldg(src);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int r = wid + ri * 8;
                int gr = (row_base + r < n_ff) ? (row_base + r) : (n_ff - 1);
                int32_t w0, w1;
                float dl, ml;
                iq_decode8_i8_smem<TY>(wg_e + (size_t)gr * rb + boff, lane, sm_lut, w0, w1, dl, ml);
                *reinterpret_cast<uint4*>(&sm.inp.w[r][lane * 8]) = iq_i8x8_to_h2x4(w0, w1, dl, ml);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k0 = kw * 64 + ks * 16;
                uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[a_row][k0 + a_koff]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
                for (int ti = 0; ti < n_ti; ++ti) {
                    uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[ti * 8 + b_tok][k0 + b_koff]));
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                        : "=r"(b0), "=r"(b1) : "r"(b_addr));
                    iq_mma_f16(ag0[ti], ag1[ti], ag2[ti], ag3[ti], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();

#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int r = wid + ri * 8;
                int gr = (row_base + r < n_ff) ? (row_base + r) : (n_ff - 1);
                int32_t w0, w1;
                float dl, ml;
                iq_decode8_i8_smem<TY>(wu_e + (size_t)gr * rb + boff, lane, sm_lut, w0, w1, dl, ml);
                *reinterpret_cast<uint4*>(&sm.inp.w[r][lane * 8]) = iq_i8x8_to_h2x4(w0, w1, dl, ml);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k0 = kw * 64 + ks * 16;
                uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[a_row][k0 + a_koff]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
                for (int ti = 0; ti < n_ti; ++ti) {
                    uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[ti * 8 + b_tok][k0 + b_koff]));
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                        : "=r"(b0), "=r"(b1) : "r"(b_addr));
                    iq_mma_f16(au0[ti], au1[ti], au2[ti], au3[ti], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        for (int ti = 0; ti < n_ti; ++ti) {
            int t0 = ti * 8 + tid4 * 2;
            int t1 = t0 + 1;
            if (t0 < cnt) {
                sm.red.g[kw][t0][wr0] = ag0[ti];
                sm.red.g[kw][t0][wr1] = ag2[ti];
                sm.red.u[kw][t0][wr0] = au0[ti];
                sm.red.u[kw][t0][wr1] = au2[ti];
            }
            if (t1 < cnt) {
                sm.red.g[kw][t1][wr0] = ag1[ti];
                sm.red.g[kw][t1][wr1] = ag3[ti];
                sm.red.u[kw][t1][wr0] = au1[ti];
                sm.red.u[kw][t1][wr1] = au3[ti];
            }
        }
        __syncthreads();

        for (int m = wid; m < cnt; m += 8) {
            int gr = row_base + lane;
            if (gr < n_ff) {
                float gv = (sm.red.g[0][m][lane] + sm.red.g[1][m][lane] + sm.red.g[2][m][lane] + sm.red.g[3][m][lane]) * (1.0f / 32.0f);
                float uv = (sm.red.u[0][m][lane] + sm.red.u[1][m][lane] + sm.red.u[2][m][lane] + sm.red.u[3][m][lane]) * (1.0f / 32.0f);
                act_f16[(size_t)sm_pairs[m] * (size_t)n_ff + (size_t)gr] = __float2half(iq_act_mul(gv, uv, act_kind));
            }
        }
        __syncthreads();
    }
#endif
}

template<int TY>
__global__ __launch_bounds__(256, 3) void cu_moe_dn_grouped_iq_mma_k(
    const uint8_t* __restrict__ w_down_exps,
    const __half* __restrict__ act_f16,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_embd || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 1;
    int kw = wid >> 1;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;

    int n_sb = n_ff >> 8;
    constexpr int bb = IqTraits<TY>::BB;
    size_t rb = (size_t)n_sb * (size_t)bb;
    const uint8_t* wd_e = w_down_exps + (size_t)eid * (size_t)n_embd * rb;

    __shared__ IqSmemLut<TY> sm_lut;
    __shared__ int sm_pairs[16];
    __shared__ float sm_wts[16];
    __shared__ union {
        struct {
            __align__(16) __half w[32][264];
            __align__(16) __half x[16][264];
        } inp;
        float red[4][16][33];
    } sm;

    iq_load_smem_lut<TY>(sm_lut, tid);
    __syncthreads();

    int a_row = wm * 16 + (lane & 15);
    int a_koff = (lane >> 4) * 8;
    int b_tok = lane & 7;
    int b_koff = ((lane >> 3) & 1) * 8;

    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = (p1 - cur < 16) ? (p1 - cur) : 16;
        if (tid < 16) {
            int pr = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
            sm_pairs[tid] = pr;
            sm_wts[tid] = (tid < cnt) ? d_wtop[pr] : 0.0f;
        }
        __syncthreads();

        int n_ti = (cnt + 7) >> 3;
        float ad0[2] = {0.0f, 0.0f}, ad1[2] = {0.0f, 0.0f}, ad2[2] = {0.0f, 0.0f}, ad3[2] = {0.0f, 0.0f};

        for (int sb = 0; sb < n_sb; ++sb) {
            size_t boff = (size_t)sb * (size_t)bb;
            for (int li = tid; li < 16 * 32; li += 256) {
                int m = li >> 5;
                int c8 = li & 31;
                uint4* dst = reinterpret_cast<uint4*>(&sm.inp.x[m][c8 * 8]);
                if (m < cnt) {
                    const uint4* src = reinterpret_cast<const uint4*>(act_f16 + (size_t)sm_pairs[m] * (size_t)n_ff + (sb << 8) + c8 * 8);
                    *dst = __ldg(src);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                int r = wid + ri * 8;
                int gr = (row_base + r < n_embd) ? (row_base + r) : (n_embd - 1);
                int32_t w0, w1;
                float dl, ml;
                iq_decode8_i8_smem<TY>(wd_e + (size_t)gr * rb + boff, lane, sm_lut, w0, w1, dl, ml);
                *reinterpret_cast<uint4*>(&sm.inp.w[r][lane * 8]) = iq_i8x8_to_h2x4(w0, w1, dl, ml);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int k0 = kw * 64 + ks * 16;
                uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[a_row][k0 + a_koff]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
                for (int ti = 0; ti < n_ti; ++ti) {
                    uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[ti * 8 + b_tok][k0 + b_koff]));
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                        : "=r"(b0), "=r"(b1) : "r"(b_addr));
                    iq_mma_f16(ad0[ti], ad1[ti], ad2[ti], ad3[ti], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        for (int ti = 0; ti < n_ti; ++ti) {
            int t0 = ti * 8 + tid4 * 2;
            int t1 = t0 + 1;
            if (t0 < cnt) {
                sm.red[kw][t0][wr0] = ad0[ti];
                sm.red[kw][t0][wr1] = ad2[ti];
            }
            if (t1 < cnt) {
                sm.red[kw][t1][wr0] = ad1[ti];
                sm.red[kw][t1][wr1] = ad3[ti];
            }
        }
        __syncthreads();

        for (int m = wid; m < cnt; m += 8) {
            int gr = row_base + lane;
            if (gr < n_embd) {
                int pr = sm_pairs[m];
                float wt = sm_wts[m] * (1.0f / 32.0f);
                float y = (sm.red[0][m][lane] + sm.red[1][m][lane] + sm.red[2][m][lane] + sm.red[3][m][lane]) * wt;
                if (slots_f16 != nullptr) {
                    slots_f16[(size_t)pr * (size_t)n_embd + (size_t)gr] = __float2half(y);
                } else {
                    int t = pr / topk;
                    atomicAdd(out_f32 + (size_t)t * (size_t)n_embd + (size_t)gr, y);
                }
            }
        }
        __syncthreads();
    }
#endif
}

static bool iq_has_sm80() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            cached = (maj >= 8) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached != 0;
}

static int iq_mma_min_pairs() {
    static int cached = -1;
    if (cached < 0) {
        const char* ev = getenv("RAD_IQ_MMA_MIN_PAIRS");
        cached = (ev && atoi(ev) > 0) ? atoi(ev) : 96;
    }
    return cached;
}

}

extern "C" {

__half* rad_cuda_moe_get_slots_f16(void* s_v, int total_pairs, int n_embd, int topk);
void rad_cuda_moe_slot_reduce_f16(void* s_v, const __half* slots_f16, float* out_f32, int n_embd, int topk, int b_cnt);

int rad_llm_moe_iq_supported() {
    return 1;
}

int rad_llm_moe_iq_init_tables(
    const uint64_t* iq2xxs, const uint64_t* iq2xs, const uint64_t* iq2s,
    const uint32_t* iq3xxs, const uint32_t* iq3s, const uint16_t* iq1s,
    const uint8_t* ksigns, const int8_t* iq4nl)
{
    if (g_iq_tables_ready) return 0;
    if (!iq2xxs || !iq2xs || !iq2s || !iq3xxs || !iq3s || !iq1s || !ksigns || !iq4nl) return 1;
    if (cudaMemcpyToSymbol(g_iq2xxs_grid, iq2xxs, sizeof(g_iq2xxs_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq2xs_grid, iq2xs, sizeof(g_iq2xs_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq2s_grid, iq2s, sizeof(g_iq2s_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq3xxs_grid, iq3xxs, sizeof(g_iq3xxs_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq3s_grid, iq3s, sizeof(g_iq3s_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq1s_grid, iq1s, sizeof(g_iq1s_grid)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_ksigns, ksigns, sizeof(g_ksigns)) != cudaSuccess) return 1;
    if (cudaMemcpyToSymbol(g_iq4nl, iq4nl, sizeof(g_iq4nl)) != cudaSuccess) return 1;
    (void)iq_get_xq_buf(0, 8192u);
    (void)iq_get_xf16_buf(0, 1024u * 4096u);
    g_iq_tables_ready = true;
    return 0;
}

int rad_llm_moe_gu_act_iq(
    void* s_v, const uint8_t* w_gate_exps, const uint8_t* w_up_exps,
    const float* x_f32, const int* d_itop, void* act_f16,
    int n_ff, int k_dim, int topk, int b, int gate_ty, int up_ty, int act_kind)
{
    if (!g_iq_tables_ready || (k_dim & 255) != 0 || (n_ff & 31) != 0 || iq_block_bytes(gate_ty) == 0 || iq_block_bytes(up_ty) == 0) return 1;
    int n_blk = k_dim >> 5;
    size_t smem = (size_t)n_blk * 40u;
    if (smem > 36864) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    iq_q8_1_blk* xq = iq_get_xq_buf(s, (size_t)b * (size_t)n_blk);
    if (!xq) return 1;
    cu_iq_quantize_x_q8_1_k<<<dim3((n_blk + 7) / 8, b), dim3(256), 0, s>>>(x_f32, xq, k_dim, b);
    dim3 g((n_ff + 31) / 32, b * topk), th(256);
    __half* ah = reinterpret_cast<__half*>(act_f16);
    if (gate_ty == up_ty) {
        switch (gate_ty) {
            case 10: cu_moe_gu_act_iq_dp4a_k<10><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 11: cu_moe_gu_act_iq_dp4a_k<11><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 12: cu_moe_gu_act_iq_dp4a_k<12><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 13: cu_moe_gu_act_iq_dp4a_k<13><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 14: cu_moe_gu_act_iq_dp4a_k<14><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 16: cu_moe_gu_act_iq_dp4a_k<16><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 17: cu_moe_gu_act_iq_dp4a_k<17><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 18: cu_moe_gu_act_iq_dp4a_k<18><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 19: cu_moe_gu_act_iq_dp4a_k<19><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 21: cu_moe_gu_act_iq_dp4a_k<21><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 22: cu_moe_gu_act_iq_dp4a_k<22><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 23: cu_moe_gu_act_iq_dp4a_k<23><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            case 29: cu_moe_gu_act_iq_dp4a_k<29><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_itop, ah, n_ff, k_dim, topk, b, act_kind); return 0;
            default: break;
        }
    }
    cu_moe_gu_act_iq_dyn_k<<<g, th, smem, s>>>(
        w_gate_exps, w_up_exps, xq, d_itop, ah,
        n_ff, k_dim, topk, b, gate_ty, up_ty, act_kind);
    return 0;
}

int rad_llm_moe_dn_iq(
    void* s_v, const uint8_t* w_down_exps, const void* act_f16,
    const int* d_itop, const float* d_wtop, float* out_f32,
    int n_embd, int n_ff, int topk, int b, int dn_ty)
{
    if (!g_iq_tables_ready || (n_ff & 255) != 0 || iq_block_bytes(dn_ty) == 0) return 1;
    size_t smem = (size_t)topk * (size_t)n_ff * sizeof(__half);
    if (smem > 36864) return 1;
    dim3 g((n_embd + 31) / 32, b), th(256);
    cudaStream_t s = (cudaStream_t)s_v;
    const __half* ah = reinterpret_cast<const __half*>(act_f16);
    switch (dn_ty) {
        case 10: cu_moe_dn_iq_dp4a_k<10><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 11: cu_moe_dn_iq_dp4a_k<11><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 12: cu_moe_dn_iq_dp4a_k<12><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 13: cu_moe_dn_iq_dp4a_k<13><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 14: cu_moe_dn_iq_dp4a_k<14><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 16: cu_moe_dn_iq_dp4a_k<16><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 17: cu_moe_dn_iq_dp4a_k<17><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 18: cu_moe_dn_iq_dp4a_k<18><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 19: cu_moe_dn_iq_dp4a_k<19><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 21: cu_moe_dn_iq_dp4a_k<21><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 22: cu_moe_dn_iq_dp4a_k<22><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 23: cu_moe_dn_iq_dp4a_k<23><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        case 29: cu_moe_dn_iq_dp4a_k<29><<<g, th, smem, s>>>(w_down_exps, ah, d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0;
        default: return 1;
    }
}

int rad_llm_moe_gu_act_grouped_iq(
    void* s_v, const uint8_t* w_gate_exps, const uint8_t* w_up_exps,
    const float* x_f32,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    void* act_f16, int n_ff, int k_dim, int topk, int n_exp, int total_pairs,
    int gate_ty, int up_ty, int act_kind)
{
    if (!g_iq_tables_ready || (k_dim & 255) != 0 || (n_ff & 31) != 0 || iq_block_bytes(gate_ty) == 0 || iq_block_bytes(up_ty) == 0) return 1;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
    cudaStream_t s = (cudaStream_t)s_v;
    __half* ah = reinterpret_cast<__half*>(act_f16);
    if (gate_ty == up_ty && iq_has_sm80() && total_pairs >= iq_mma_min_pairs()) {
        size_t need_e = (size_t)b_tok * (size_t)k_dim;
        __half* xf = iq_get_xf16_buf(s, need_e);
        if (xf != nullptr) {
            int n4 = (int)(need_e >> 2);
            cu_iq_f32_to_f16_k<<<(n4 + 255) / 256, 256, 0, s>>>(x_f32, xf, (int)need_e);
            dim3 g((n_ff + 31) / 32, gy), th(256);
            switch (gate_ty) {
                case 10: cu_moe_gu_act_grouped_iq_mma_k<10><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 11: cu_moe_gu_act_grouped_iq_mma_k<11><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 12: cu_moe_gu_act_grouped_iq_mma_k<12><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 13: cu_moe_gu_act_grouped_iq_mma_k<13><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 14: cu_moe_gu_act_grouped_iq_mma_k<14><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 16: cu_moe_gu_act_grouped_iq_mma_k<16><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 17: cu_moe_gu_act_grouped_iq_mma_k<17><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 18: cu_moe_gu_act_grouped_iq_mma_k<18><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 19: cu_moe_gu_act_grouped_iq_mma_k<19><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 21: cu_moe_gu_act_grouped_iq_mma_k<21><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 22: cu_moe_gu_act_grouped_iq_mma_k<22><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 23: cu_moe_gu_act_grouped_iq_mma_k<23><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                case 29: cu_moe_gu_act_grouped_iq_mma_k<29><<<g, th, 0, s>>>(w_gate_exps, w_up_exps, xf, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
                default: break;
            }
        }
    }
    int n_blk = k_dim >> 5;
    size_t smem = (size_t)4u * (size_t)n_blk * 40u;
    if (smem > 36864) return 1;
    iq_q8_1_blk* xq = iq_get_xq_buf(s, (size_t)b_tok * (size_t)n_blk);
    if (!xq) return 1;
    cu_iq_quantize_x_q8_1_k<<<dim3((n_blk + 7) / 8, b_tok), dim3(256), 0, s>>>(x_f32, xq, k_dim, b_tok);
    dim3 g((n_ff + 31) / 32, gy), th(256);
    if (gate_ty == up_ty) {
        switch (gate_ty) {
            case 10: cu_moe_gu_act_grouped_iq_dp4a_k<10><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 11: cu_moe_gu_act_grouped_iq_dp4a_k<11><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 12: cu_moe_gu_act_grouped_iq_dp4a_k<12><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 13: cu_moe_gu_act_grouped_iq_dp4a_k<13><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 14: cu_moe_gu_act_grouped_iq_dp4a_k<14><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 16: cu_moe_gu_act_grouped_iq_dp4a_k<16><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 17: cu_moe_gu_act_grouped_iq_dp4a_k<17><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 18: cu_moe_gu_act_grouped_iq_dp4a_k<18><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 19: cu_moe_gu_act_grouped_iq_dp4a_k<19><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 21: cu_moe_gu_act_grouped_iq_dp4a_k<21><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 22: cu_moe_gu_act_grouped_iq_dp4a_k<22><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 23: cu_moe_gu_act_grouped_iq_dp4a_k<23><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            case 29: cu_moe_gu_act_grouped_iq_dp4a_k<29><<<g, th, smem, s>>>(w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, ah, n_ff, k_dim, topk, act_kind); return 0;
            default: break;
        }
    }
    cu_moe_gu_act_grouped_iq_dyn_k<<<g, th, smem, s>>>(
        w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        ah, n_ff, k_dim, topk, gate_ty, up_ty, act_kind);
    return 0;
}

int rad_llm_moe_dn_grouped_iq(
    void* s_v, const uint8_t* w_down_exps, const void* act_f16, const float* d_wtop,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    float* out_f32, int n_embd, int n_ff, int topk, int n_exp, int total_pairs, int dn_ty)
{
    if (!g_iq_tables_ready || (n_ff & 255) != 0 || iq_block_bytes(dn_ty) == 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
    __half* slots_ptr = rad_cuda_moe_get_slots_f16(s_v, total_pairs, n_embd, topk);
    if (slots_ptr == nullptr) {
        cudaMemsetAsync(out_f32, 0, (size_t)b_tok * (size_t)n_embd * sizeof(float), s);
    }
    const __half* ah = reinterpret_cast<const __half*>(act_f16);
    bool launched = false;
    if (iq_has_sm80() && total_pairs >= iq_mma_min_pairs()) {
        dim3 g((n_embd + 31) / 32, gy), th(256);
        launched = true;
        switch (dn_ty) {
            case 10: cu_moe_dn_grouped_iq_mma_k<10><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 11: cu_moe_dn_grouped_iq_mma_k<11><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 12: cu_moe_dn_grouped_iq_mma_k<12><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 13: cu_moe_dn_grouped_iq_mma_k<13><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 14: cu_moe_dn_grouped_iq_mma_k<14><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 16: cu_moe_dn_grouped_iq_mma_k<16><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 17: cu_moe_dn_grouped_iq_mma_k<17><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 18: cu_moe_dn_grouped_iq_mma_k<18><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 19: cu_moe_dn_grouped_iq_mma_k<19><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 21: cu_moe_dn_grouped_iq_mma_k<21><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 22: cu_moe_dn_grouped_iq_mma_k<22><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 23: cu_moe_dn_grouped_iq_mma_k<23><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 29: cu_moe_dn_grouped_iq_mma_k<29><<<g, th, 0, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            default: launched = false; break;
        }
    }
    if (!launched) {
        int tile_m = (n_ff <= 1536) ? 8 : 4;
        size_t smem = (size_t)tile_m * (size_t)n_ff * sizeof(__half);
        if (smem > 36864) return 1;
        dim3 g((n_embd + 31) / 32, gy), th(256);
        launched = true;
        switch (dn_ty) {
            case 10: cu_moe_dn_grouped_iq_dp4a_k<10><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 11: cu_moe_dn_grouped_iq_dp4a_k<11><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 12: cu_moe_dn_grouped_iq_dp4a_k<12><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 13: cu_moe_dn_grouped_iq_dp4a_k<13><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 14: cu_moe_dn_grouped_iq_dp4a_k<14><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 16: cu_moe_dn_grouped_iq_dp4a_k<16><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 17: cu_moe_dn_grouped_iq_dp4a_k<17><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 18: cu_moe_dn_grouped_iq_dp4a_k<18><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 19: cu_moe_dn_grouped_iq_dp4a_k<19><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 21: cu_moe_dn_grouped_iq_dp4a_k<21><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 22: cu_moe_dn_grouped_iq_dp4a_k<22><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 23: cu_moe_dn_grouped_iq_dp4a_k<23><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            case 29: cu_moe_dn_grouped_iq_dp4a_k<29><<<g, th, smem, s>>>(w_down_exps, ah, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk); break;
            default: launched = false; break;
        }
    }
    if (!launched) return 1;
    if (slots_ptr != nullptr) {
        rad_cuda_moe_slot_reduce_f16(s_v, slots_ptr, out_f32, n_embd, topk, b_tok);
    }
    return 0;
}

}
