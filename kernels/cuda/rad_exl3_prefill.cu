#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ uint4 pf_ld_trel_u4(const uint4* p) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t pf_fshift(uint32_t b, uint32_t a, int shift) {
    return (shift < 32) ? __funnelshift_r(b, a, shift) : (a >> (shift - 32));
}

__device__ __forceinline__ half2 pf_decode_mul1_2(uint32_t idx0, uint32_t idx1) {
    uint32_t x0 = idx0 * 0x83DCD12Du;
    uint32_t x1 = idx1 * 0x83DCD12Du;
    uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
    half2 k_inv = __half2half2(__ushort_as_half(0x1eee));
    half2 k_bias = __half2half2(__ushort_as_half(0xc931));
    uint32_t p = __byte_perm(sum0, sum1, 0x5410u);
    half2 h = *reinterpret_cast<const half2*>(&p);
    return __hfma2(h, k_inv, k_bias);
}

__device__ __forceinline__ half2 pf_decode_mcg_2(uint32_t idx0, uint32_t idx1) {
    uint32_t x0 = idx0 * 0xCBAC1FEDu;
    uint32_t x1 = idx1 * 0xCBAC1FEDu;
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
    half2 h0 = *reinterpret_cast<const half2*>(&x0);
    half2 h1 = *reinterpret_cast<const half2*>(&x1);
    return __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
}

template <int CB>
__device__ __forceinline__ half2 pf_decode_2(uint32_t idx0, uint32_t idx1) {
    if constexpr (CB == 0) return pf_decode_mul1_2(idx0, idx1);
    else return pf_decode_mcg_2(idx0, idx1);
}

template <int BITS, int CB>
__device__ __forceinline__ void pf_dq4(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
    constexpr int WORDS = BITS * 8;
    int b0 = (t_offset + 257) * BITS - 16;
    int b2 = b0 + 3 * BITS + 16;
    int i0 = b0 >> 5;
    int i2 = (b2 - 1) >> 5;
    int s2 = ((i2 + 1) << 5) - b2;
    uint32_t a = ptr[(i0 >= WORDS) ? (i0 - WORDS) : i0];
    uint32_t b = ptr[(i2 >= WORDS) ? (i2 - WORDS) : i2];
    uint32_t w3 = pf_fshift(b, a, s2) & 0xffffu;
    uint32_t w2 = pf_fshift(b, a, s2 + BITS) & 0xffffu;
    uint32_t w1 = pf_fshift(b, a, s2 + BITS * 2) & 0xffffu;
    uint32_t w0 = pf_fshift(b, a, s2 + BITS * 3) & 0xffffu;
    out0 = pf_decode_2<CB>(w0, w1);
    out1 = pf_decode_2<CB>(w2, w3);
}

template <int HALVES, int CB>
__device__ __forceinline__ void pf_dq4_half(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
    constexpr int WORDS = HALVES * 4;
    constexpr int NBITS = HALVES * 128;
    constexpr int STEP0 = (HALVES + 1) >> 1;
    constexpr int STEP1 = HALVES >> 1;
    constexpr int GSPAN = 18 + 3 * STEP1;
    int e3 = NBITS + ((t_offset * HALVES) >> 1) + 2 * HALVES;
    int i0 = (e3 - GSPAN) >> 5;
    int i2 = (e3 - 1) >> 5;
    int s2 = (-e3) & 31;
    uint32_t a = ptr[(i0 >= WORDS) ? (i0 - WORDS) : i0];
    uint32_t b = ptr[(i2 >= WORDS) ? (i2 - WORDS) : i2];
    uint32_t t = __funnelshift_r(b, a, s2);
    uint32_t w3 = t & 0xffffu;
    uint32_t w2 = (t >> STEP0) & 0xffffu;
    uint32_t w1 = (t >> HALVES) & 0xffffu;
    uint32_t w0 = (t >> (HALVES + STEP0)) & 0xffffu;
    out0 = pf_decode_2<CB>(w0, w1);
    out1 = pf_decode_2<CB>(w2, w3);
}

template <int BITS, int CB>
__device__ __forceinline__ void pf_dq2x2(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
    constexpr int WORDS = BITS * 8;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int b0 = (t_offset + 2 * i + 257) * BITS - 16;
        int b2 = b0 + BITS + 16;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        int s2 = ((i2 + 1) << 5) - b2;
        uint32_t a = ptr[(i0 >= WORDS) ? (i0 - WORDS) : i0];
        uint32_t b = ptr[(i2 >= WORDS) ? (i2 - WORDS) : i2];
        uint32_t w1 = pf_fshift(b, a, s2) & 0xffffu;
        uint32_t w0 = pf_fshift(b, a, s2 + BITS) & 0xffffu;
        half2 d = pf_decode_2<CB>(w0, w1);
        if (i == 0) out0 = d; else out1 = d;
    }
}

template <int CB>
__device__ __forceinline__ void pf_dq4_6bit(const uint32_t* ptr, int t_offset, half2& out0, half2& out1) {
    constexpr int WORDS = 48;
    int b0 = (t_offset + 257) * 6 - 16;
    int i0 = b0 >> 5;
    int sh = b0 & 31;
    int i1 = i0 + 1;
    int i2 = i0 + 2;
    if (i0 >= WORDS) i0 -= WORDS;
    if (i1 >= WORDS) i1 -= WORDS;
    if (i2 >= WORDS) i2 -= WORDS;
    uint32_t wA = ptr[i0];
    uint32_t wB = ptr[i1];
    uint32_t wC = ptr[i2];
    uint32_t hi = __funnelshift_l(wB, wA, sh);
    uint32_t lo = __funnelshift_l(wC, wB, sh);
    uint32_t w0 = hi >> 16;
    uint32_t w1 = (hi >> 10) & 0xffffu;
    uint32_t w2 = (hi >> 4) & 0xffffu;
    uint32_t w3 = __funnelshift_r(lo, hi, 30) & 0xffffu;
    out0 = pf_decode_2<CB>(w0, w1);
    out1 = pf_decode_2<CB>(w2, w3);
}

template <int HALVES, int CB>
__device__ __forceinline__ void pf_dq8(
    const uint32_t* ptr,
    int t_offset,
    uint32_t& b00,
    uint32_t& b01,
    uint32_t& b10,
    uint32_t& b11
) {
    half2 f0, f1, f2, f3;
    if constexpr ((HALVES & 1) == 1) {
        pf_dq4_half<HALVES, CB>(ptr, t_offset, f0, f1);
        pf_dq4_half<HALVES, CB>(ptr, t_offset + 4, f2, f3);
    } else if constexpr (HALVES <= 10) {
        pf_dq4<HALVES / 2, CB>(ptr, t_offset, f0, f1);
        pf_dq4<HALVES / 2, CB>(ptr, t_offset + 4, f2, f3);
    } else if constexpr (HALVES == 12) {
        pf_dq4_6bit<CB>(ptr, t_offset, f0, f1);
        pf_dq4_6bit<CB>(ptr, t_offset + 4, f2, f3);
    } else {
        pf_dq2x2<HALVES / 2, CB>(ptr, t_offset, f0, f1);
        pf_dq2x2<HALVES / 2, CB>(ptr, t_offset + 4, f2, f3);
    }
    b00 = *reinterpret_cast<const uint32_t*>(&f0);
    b01 = *reinterpret_cast<const uint32_t*>(&f1);
    b10 = *reinterpret_cast<const uint32_t*>(&f2);
    b11 = *reinterpret_cast<const uint32_t*>(&f3);
}

__device__ __forceinline__ void pf_wht128_f32(float& v0, float& v1, float& v2, float& v3, int lane, float scale) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        v0 = p0 + sign * v0; v1 = p1 + sign * v1;
        v2 = p2 + sign * v2; v3 = p3 + sign * v3;
    }
    v0 *= scale; v1 *= scale; v2 *= scale; v3 *= scale;
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_dequant_eff_f16_k(
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    half* __restrict__ w_out,
    int K,
    int N,
    float wht_scale,
    int apply_k_wht
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int K_tiles = K >> 4;
    int kb0 = blockIdx.y * 8;

    __shared__ alignas(16) uint32_t s_p[8][PACKED_U32];
    __shared__ alignas(16) half s_w[128][132];

    int gid = lane >> 2;
    int tid = lane & 3;
    for (int ks = 0; ks < 8; ++ks) {
        int kt = kb0 + ks;
        const uint4* g = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt) * 8 + warp) * PACKED_U16);
        if (lane < PACKED_U4) reinterpret_cast<uint4*>(s_p[warp])[lane] = pf_ld_trel_u4(g + lane);
        __syncwarp();
        uint32_t b00, b01, b10, b11;
        pf_dq8<HALVES, CB>(s_p[warp], lane * 8, b00, b01, b10, b11);
        int lr0 = warp * 16 + gid;
        int lr1 = lr0 + 8;
        int lc0 = ks * 16 + tid * 2;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0]) = b00;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0 + 8]) = b01;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0]) = b10;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0 + 8]) = b11;
        __syncwarp();
    }
    __syncthreads();

    if (apply_k_wht) {
        int k_base = blockIdx.y * 128 + lane * 4;
        float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
        if (suh) {
            uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
            float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
            float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
            su0 = s01.x; su1 = s01.y; su2 = s23.x; su3 = s23.y;
        }
        for (int r = warp; r < 128; r += 8) {
            uint2 xq = *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
            float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
            pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
            v0 *= su0; v1 *= su1; v2 *= su2; v3 *= su3;
            half2 h01 = __float22half2_rn(make_float2(v0, v1));
            half2 h23 = __float22half2_rn(make_float2(v2, v3));
            *reinterpret_cast<uint2*>(&s_w[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
        __syncthreads();
    }

    int n0 = blockIdx.x * 128;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh) {
        sv0 = __half2float(__ldg(svh + n0 + lane));
        sv1 = __half2float(__ldg(svh + n0 + lane + 32));
        sv2 = __half2float(__ldg(svh + n0 + lane + 64));
        sv3 = __half2float(__ldg(svh + n0 + lane + 96));
    }
    for (int c = warp; c < 128; c += 8) {
        float v0 = __half2float(s_w[lane][c]);
        float v1 = __half2float(s_w[lane + 32][c]);
        float v2 = __half2float(s_w[lane + 64][c]);
        float v3 = __half2float(s_w[lane + 96][c]);
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
        s_w[lane][c] = __float2half(v0);
        s_w[lane + 32][c] = __float2half(v1);
        s_w[lane + 64][c] = __float2half(v2);
        s_w[lane + 96][c] = __float2half(v3);
    }
    __syncthreads();

    int k0 = blockIdx.y * 128;
    for (int r = warp; r < 128; r += 8) {
        *reinterpret_cast<uint2*>(w_out + (size_t)(n0 + r) * K + k0 + lane * 4) =
            *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_dequant_eff_batched_f16_k(
    const uint16_t* const* __restrict__ trellis_ptrs,
    const half* const* __restrict__ suh_ptrs,
    const half* const* __restrict__ svh_ptrs,
    half* __restrict__ w_out,
    int K,
    int N,
    float wht_scale
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int g = blockIdx.z;
    const uint16_t* trellis = trellis_ptrs[g];
    const half* suh = suh_ptrs[g];
    const half* svh = svh_ptrs[g];
    half* wg_out = w_out + (size_t)g * N * K;

    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int K_tiles = K >> 4;
    int kb0 = blockIdx.y * 8;

    __shared__ alignas(16) uint32_t s_p[8][PACKED_U32];
    __shared__ alignas(16) half s_w[128][132];

    int gid = lane >> 2;
    int tid = lane & 3;
    for (int ks = 0; ks < 8; ++ks) {
        int kt = kb0 + ks;
        const uint4* gp = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt) * 8 + warp) * PACKED_U16);
        if (lane < PACKED_U4) reinterpret_cast<uint4*>(s_p[warp])[lane] = pf_ld_trel_u4(gp + lane);
        __syncwarp();
        uint32_t b00, b01, b10, b11;
        pf_dq8<HALVES, CB>(s_p[warp], lane * 8, b00, b01, b10, b11);
        int lr0 = warp * 16 + gid;
        int lr1 = lr0 + 8;
        int lc0 = ks * 16 + tid * 2;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0]) = b00;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0 + 8]) = b01;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0]) = b10;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0 + 8]) = b11;
        __syncwarp();
    }
    __syncthreads();

    int k_base = blockIdx.y * 128 + lane * 4;
    float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
    if (suh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        su0 = s01.x; su1 = s01.y; su2 = s23.x; su3 = s23.y;
    }
    for (int r = warp; r < 128; r += 8) {
        uint2 xq = *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= su0; v1 *= su1; v2 *= su2; v3 *= su3;
        half2 h01 = __float22half2_rn(make_float2(v0, v1));
        half2 h23 = __float22half2_rn(make_float2(v2, v3));
        *reinterpret_cast<uint2*>(&s_w[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
    __syncthreads();

    int n0 = blockIdx.x * 128;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh) {
        sv0 = __half2float(__ldg(svh + n0 + lane));
        sv1 = __half2float(__ldg(svh + n0 + lane + 32));
        sv2 = __half2float(__ldg(svh + n0 + lane + 64));
        sv3 = __half2float(__ldg(svh + n0 + lane + 96));
    }
    for (int c = warp; c < 128; c += 8) {
        float v0 = __half2float(s_w[lane][c]);
        float v1 = __half2float(s_w[lane + 32][c]);
        float v2 = __half2float(s_w[lane + 64][c]);
        float v3 = __half2float(s_w[lane + 96][c]);
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
        s_w[lane][c] = __float2half(v0);
        s_w[lane + 32][c] = __float2half(v1);
        s_w[lane + 64][c] = __float2half(v2);
        s_w[lane + 96][c] = __float2half(v3);
    }
    __syncthreads();

    int k0 = blockIdx.y * 128;
    for (int r = warp; r < 128; r += 8) {
        *reinterpret_cast<uint2*>(wg_out + (size_t)(n0 + r) * K + k0 + lane * 4) =
            *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
    }
}

static cublasHandle_t g_cublas_main = nullptr;
static cublasHandle_t g_cublas_aux = nullptr;
static void* g_cublas_ws_main = nullptr;
static void* g_cublas_ws_aux = nullptr;

static cublasHandle_t get_cublas_handle(cudaStream_t stream) {
    cublasHandle_t* slot = (stream == nullptr) ? &g_cublas_main : &g_cublas_aux;
    void** ws = (stream == nullptr) ? &g_cublas_ws_main : &g_cublas_ws_aux;
    if (*slot == nullptr) {
        cublasCreate(slot);
        if (cudaMalloc(ws, 32u * 1024u * 1024u) == cudaSuccess) {
            cublasSetWorkspace(*slot, *ws, 32u * 1024u * 1024u);
        }
    }
    cublasSetStream(*slot, stream);
    return *slot;
}

#define PF_DISPATCH_BITS(FN, GRID, ...) \
    switch (bits) { \
        case 2: FN<4, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 3: FN<6, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 4: FN<8, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 5: FN<10, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 6: FN<12, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 8: FN<16, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 105: FN<5, 0><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 204: FN<4, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 205: FN<5, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 206: FN<6, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 208: FN<8, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 212: FN<12, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
        case 216: FN<16, 1><<<GRID, 256, 0, stream>>>(__VA_ARGS__); break; \
    }

extern "C" {

void rad_cuda_exl3_cublas_warmup(cudaStream_t stream) {
    cublasHandle_t h = get_cublas_handle(stream);
    if (g_cublas_aux == nullptr) {
        cublasCreate(&g_cublas_aux);
        if (cudaMalloc(&g_cublas_ws_aux, 32u * 1024u * 1024u) == cudaSuccess) {
            cublasSetWorkspace(g_cublas_aux, g_cublas_ws_aux, 32u * 1024u * 1024u);
        }
    }
    half* tmp = nullptr;
    if (cudaMalloc(&tmp, 3 * 128 * 128 * sizeof(half)) == cudaSuccess) {
        cudaMemsetAsync(tmp, 0, 3 * 128 * 128 * sizeof(half), stream);
        float alpha = 1.0f;
        float beta = 0.0f;
        cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N, 128, 128, 128,
            &alpha, tmp, CUDA_R_16F, 128,
            tmp + 128 * 128, CUDA_R_16F, 128,
            &beta, tmp + 2 * 128 * 128, CUDA_R_16F, 128,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        cudaStreamSynchronize(stream);
        cudaFree(tmp);
    }
}

void rad_cuda_exl3_cublas_f16(
    const half* x_in,
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    half* w_scratch,
    half* y_out,
    int M,
    int K,
    int N,
    int bits,
    float wht_scale,
    int apply_k_wht,
    int add_to_y,
    cudaStream_t stream
) {
    dim3 dgrid(N / 128, K / 128);
    PF_DISPATCH_BITS(exl3_dequant_eff_f16_k, dgrid, trellis, suh, svh, w_scratch, K, N, wht_scale, apply_k_wht);
    cublasHandle_t h = get_cublas_handle(stream);
    float alpha = 1.0f;
    float beta = add_to_y ? 1.0f : 0.0f;
    cublasGemmEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        w_scratch,
        CUDA_R_16F,
        K,
        x_in,
        CUDA_R_16F,
        K,
        &beta,
        y_out,
        CUDA_R_16F,
        N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

void rad_cuda_exl3_batched_group_cublas_f16(
    const half* x_in,
    const uint16_t* const* trellis_ptrs,
    const half* const* suh_ptrs,
    const half* const* svh_ptrs,
    half* w_scratch,
    half* y_out,
    int M,
    int G,
    int K,
    int N,
    int bits,
    float wht_scale,
    cudaStream_t stream
) {
    dim3 dgrid(N / 128, K / 128, G);
    PF_DISPATCH_BITS(exl3_dequant_eff_batched_f16_k, dgrid, trellis_ptrs, suh_ptrs, svh_ptrs, w_scratch, K, N, wht_scale);
    cublasHandle_t h = get_cublas_handle(stream);
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmStridedBatchedEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        w_scratch,
        CUDA_R_16F,
        K,
        (long long)K * N,
        x_in,
        CUDA_R_16F,
        G * K,
        K,
        &beta,
        y_out,
        CUDA_R_16F,
        G * N,
        N,
        G,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_to_int4_g32_k(
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    uint8_t* __restrict__ w_q4,
    half* __restrict__ s_q4,
    int K,
    int N,
    float wht_scale
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int K_tiles = K >> 4;
    int kb0 = blockIdx.y * 8;

    __shared__ alignas(16) uint32_t s_p[8][PACKED_U32];
    __shared__ alignas(16) half s_w[128][132];

    int gid = lane >> 2;
    int tid = lane & 3;
    for (int ks = 0; ks < 8; ++ks) {
        int kt = kb0 + ks;
        const uint4* g = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt) * 8 + warp) * PACKED_U16);
        if (lane < PACKED_U4) reinterpret_cast<uint4*>(s_p[warp])[lane] = pf_ld_trel_u4(g + lane);
        __syncwarp();
        uint32_t b00, b01, b10, b11;
        pf_dq8<HALVES, CB>(s_p[warp], lane * 8, b00, b01, b10, b11);
        int lr0 = warp * 16 + gid;
        int lr1 = lr0 + 8;
        int lc0 = ks * 16 + tid * 2;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0]) = b00;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0 + 8]) = b01;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0]) = b10;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0 + 8]) = b11;
        __syncwarp();
    }
    __syncthreads();

    int k_base = blockIdx.y * 128 + lane * 4;
    float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
    if (suh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        su0 = s01.x; su1 = s01.y; su2 = s23.x; su3 = s23.y;
    }
    for (int r = warp; r < 128; r += 8) {
        uint2 xq = *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= su0; v1 *= su1; v2 *= su2; v3 *= su3;
        half2 h01 = __float22half2_rn(make_float2(v0, v1));
        half2 h23 = __float22half2_rn(make_float2(v2, v3));
        *reinterpret_cast<uint2*>(&s_w[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
    __syncthreads();

    int n0 = blockIdx.x * 128;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh) {
        sv0 = __half2float(__ldg(svh + n0 + lane));
        sv1 = __half2float(__ldg(svh + n0 + lane + 32));
        sv2 = __half2float(__ldg(svh + n0 + lane + 64));
        sv3 = __half2float(__ldg(svh + n0 + lane + 96));
    }
    for (int c = warp; c < 128; c += 8) {
        float v0 = __half2float(s_w[lane][c]);
        float v1 = __half2float(s_w[lane + 32][c]);
        float v2 = __half2float(s_w[lane + 64][c]);
        float v3 = __half2float(s_w[lane + 96][c]);
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
        s_w[lane][c] = __float2half(v0);
        s_w[lane + 32][c] = __float2half(v1);
        s_w[lane + 64][c] = __float2half(v2);
        s_w[lane + 96][c] = __float2half(v3);
    }
    __syncthreads();

    int k_stages = K >> 6;
    int ks_base = blockIdx.y * 2;
    for (int r = warp; r < 128; r += 8) {
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            int ks = ks_base + (grp >> 1);
            int h = grp & 1;
            float v = __half2float(s_w[r][grp * 32 + lane]);
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int q = __float2int_rn(fminf(fmaxf(v * inv, -8.0f), 7.0f)) + 8;
            int q_odd = __shfl_xor_sync(0xFFFFFFFFu, q, 1);
            size_t tile_idx = (size_t)blockIdx.x * k_stages + ks;
            if ((lane & 1) == 0) {
                w_q4[tile_idx * 4096 + (size_t)r * 32 + h * 16 + (lane >> 1)] = (uint8_t)((q & 15) | ((q_odd & 15) << 4));
            }
            if (lane == 0) {
                s_q4[tile_idx * 256 + (size_t)r * 2 + h] = __float2half(sc);
            }
        }
    }
}

template <int HALVES, int CB>
__global__ __launch_bounds__(256)
void exl3_to_int2_g64_k(
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    uint8_t* __restrict__ w_q2,
    half* __restrict__ s_q2,
    int K,
    int N,
    float wht_scale
) {
    constexpr int PACKED_U16 = 8 * HALVES;
    constexpr int PACKED_U32 = 4 * HALVES;
    constexpr int PACKED_U4 = HALVES;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int K_tiles = K >> 4;
    int kb0 = blockIdx.y * 8;

    __shared__ alignas(16) uint32_t s_p[8][PACKED_U32];
    __shared__ alignas(16) half s_w[128][132];

    int gid = lane >> 2;
    int tid = lane & 3;
    for (int ks = 0; ks < 8; ++ks) {
        int kt = kb0 + ks;
        const uint4* g = reinterpret_cast<const uint4*>(trellis + (((size_t)blockIdx.x * K_tiles + kt) * 8 + warp) * PACKED_U16);
        if (lane < PACKED_U4) reinterpret_cast<uint4*>(s_p[warp])[lane] = pf_ld_trel_u4(g + lane);
        __syncwarp();
        uint32_t b00, b01, b10, b11;
        pf_dq8<HALVES, CB>(s_p[warp], lane * 8, b00, b01, b10, b11);
        int lr0 = warp * 16 + gid;
        int lr1 = lr0 + 8;
        int lc0 = ks * 16 + tid * 2;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0]) = b00;
        *reinterpret_cast<uint32_t*>(&s_w[lr0][lc0 + 8]) = b01;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0]) = b10;
        *reinterpret_cast<uint32_t*>(&s_w[lr1][lc0 + 8]) = b11;
        __syncwarp();
    }
    __syncthreads();

    int k_base = blockIdx.y * 128 + lane * 4;
    float su0 = 1.0f, su1 = 1.0f, su2 = 1.0f, su3 = 1.0f;
    if (suh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        su0 = s01.x; su1 = s01.y; su2 = s23.x; su3 = s23.y;
    }
    for (int r = warp; r < 128; r += 8) {
        uint2 xq = *reinterpret_cast<const uint2*>(&s_w[r][lane * 4]);
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= su0; v1 *= su1; v2 *= su2; v3 *= su3;
        half2 h01 = __float22half2_rn(make_float2(v0, v1));
        half2 h23 = __float22half2_rn(make_float2(v2, v3));
        *reinterpret_cast<uint2*>(&s_w[r][lane * 4]) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
    __syncthreads();

    int n0 = blockIdx.x * 128;
    float sv0 = 1.0f, sv1 = 1.0f, sv2 = 1.0f, sv3 = 1.0f;
    if (svh) {
        sv0 = __half2float(__ldg(svh + n0 + lane));
        sv1 = __half2float(__ldg(svh + n0 + lane + 32));
        sv2 = __half2float(__ldg(svh + n0 + lane + 64));
        sv3 = __half2float(__ldg(svh + n0 + lane + 96));
    }
    for (int c = warp; c < 128; c += 8) {
        float v0 = __half2float(s_w[lane][c]);
        float v1 = __half2float(s_w[lane + 32][c]);
        float v2 = __half2float(s_w[lane + 64][c]);
        float v3 = __half2float(s_w[lane + 96][c]);
        pf_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
        v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
        s_w[lane][c] = __float2half(v0);
        s_w[lane + 32][c] = __float2half(v1);
        s_w[lane + 64][c] = __float2half(v2);
        s_w[lane + 96][c] = __float2half(v3);
    }
    __syncthreads();

    int k_stages = K >> 6;
    int ks_base = blockIdx.y * 2;
    for (int r = warp; r < 128; r += 8) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int ks = ks_base + h;
            int c0 = h * 64 + lane * 2;
            float v0 = __half2float(s_w[r][c0]);
            float v1 = __half2float(s_w[r][c0 + 1]);
            float ss = v0 * v0 + v1 * v1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
            }
            float rms = sqrtf(ss * (1.0f / 64.0f));
            float inv = (rms > 1e-8f) ? (1.0f / rms) : 0.0f;
            float u0 = v0 * inv;
            float u1 = v1 * inv;
            int q0 = (u0 < -0.9816f) ? 0 : ((u0 < 0.0f) ? 1 : ((u0 < 0.9816f) ? 2 : 3));
            int q1 = (u1 < -0.9816f) ? 0 : ((u1 < 0.0f) ? 1 : ((u1 < 0.9816f) ? 2 : 3));
            int p2 = (q0 & 3) | ((q1 & 3) << 2);
            int p2_odd = __shfl_xor_sync(0xFFFFFFFFu, p2, 1);
            size_t tile_idx = (size_t)blockIdx.x * k_stages + ks;
            if ((lane & 1) == 0) {
                w_q2[tile_idx * 2048 + (size_t)r * 16 + (lane >> 1)] = (uint8_t)(p2 | (p2_odd << 4));
            }
            if (lane == 0) {
                s_q2[tile_idx * 128 + r] = __float2half(rms);
            }
        }
    }
}

extern "C" {

void rad_cuda_exl3_to_int4_g32(
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    uint8_t* w_q4,
    half* s_q4,
    int K,
    int N,
    int bits,
    float wht_scale,
    cudaStream_t stream
) {
    dim3 dgrid(N / 128, K / 128);
    PF_DISPATCH_BITS(exl3_to_int4_g32_k, dgrid, trellis, suh, svh, w_q4, s_q4, K, N, wht_scale);
}

void rad_cuda_exl3_to_int2_g64(
    const uint16_t* trellis,
    const half* suh,
    const half* svh,
    uint8_t* w_q2,
    half* s_q2,
    int K,
    int N,
    int bits,
    float wht_scale,
    cudaStream_t stream
) {
    dim3 dgrid(N / 128, K / 128);
    PF_DISPATCH_BITS(exl3_to_int2_g64_k, dgrid, trellis, suh, svh, w_q2, s_q2, K, N, wht_scale);
}

}
