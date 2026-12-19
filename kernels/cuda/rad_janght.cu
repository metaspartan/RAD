#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt32 = 0.1767766952966369f;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ void warp_fwht128(float& v0, float& v1, float& v2, float& v3) {
    float t0 = v0 + v1, t1 = v0 - v1;
    float t2 = v2 + v3, t3 = v2 - v3;
    v0 = t0 + t2; v2 = t0 - t2;
    v1 = t1 + t3; v3 = t1 - t3;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float b0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float b1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float b2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float b3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        if ((lane & mask) == 0) {
            v0 += b0; v1 += b1; v2 += b2; v3 += b3;
        } else {
            v0 = b0 - v0; v1 = b1 - v1; v2 = b2 - v2; v3 = b3 - v3;
        }
    }
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

__device__ __forceinline__ float warp_fwht32(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float b = __shfl_xor_sync(0xffffffffu, v, mask);
        v = ((lane & mask) == 0) ? (v + b) : (b - v);
    }
    return v * kInvSqrt32;
}

__global__ void k_rad_jangt_gemm_f32(
    const uint32_t* __restrict__ jt_packed,
    const float* __restrict__ jt_scale,
    const float* __restrict__ jt_su,
    const float* __restrict__ jt_cs,
    const int32_t* __restrict__ jt_ocol,
    const uint16_t* __restrict__ jt_wout,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n,
    int k,
    int b,
    int bits_x2,
    int words,
    int n_out,
    uint32_t mult,
    float mu0,
    float mu1,
    float isd0,
    float isd1
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int m = blockIdx.y;
    if (row >= n || m >= b) return;
    const float* xm = x + (size_t)m * k;
    const uint32_t* wp = jt_packed + (size_t)row * words;
    uint32_t b2 = (uint32_t)bits_x2;
    float acc = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 128) {
        int c0 = k0 + lane * 4;
        float v0 = xm[c0 + 0] * (jt_su ? jt_su[c0 + 0] : 1.0f) * (jt_cs ? jt_cs[c0 + 0] : 1.0f);
        float v1 = xm[c0 + 1] * (jt_su ? jt_su[c0 + 1] : 1.0f) * (jt_cs ? jt_cs[c0 + 1] : 1.0f);
        float v2 = xm[c0 + 2] * (jt_su ? jt_su[c0 + 2] : 1.0f) * (jt_cs ? jt_cs[c0 + 2] : 1.0f);
        float v3 = xm[c0 + 3] * (jt_su ? jt_su[c0 + 3] : 1.0f) * (jt_cs ? jt_cs[c0 + 3] : 1.0f);
        if (jt_ocol && n_out > 0) {
            for (int oj = 0; oj < n_out; ++oj) {
                int col = jt_ocol[oj];
                if (col == c0 + 0) v0 = 0.0f;
                if (col == c0 + 1) v1 = 0.0f;
                if (col == c0 + 2) v2 = 0.0f;
                if (col == c0 + 3) v3 = 0.0f;
            }
        }
        warp_fwht128(v0, v1, v2, v3);
        int t0 = (k0 >> 1) + lane * 2;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            uint32_t t = (uint32_t)(t0 + p);
            uint32_t bit = t * b2 - ((b2 & 1u) ? (t & 1u) : 0u);
            uint32_t wi = bit >> 5;
            uint32_t sh = bit & 31u;
            uint32_t lo = __ldg(wp + wi);
            uint32_t hi = (wi + 1u < (uint32_t)words) ? __ldg(wp + wi + 1u) : 0u;
            uint32_t st = __funnelshift_r(lo, hi, sh) & 4095u;
            uint32_t pat = ((st * mult) & 0x8fff8fffu) | 0x30003000u;
            __half2 h2 = *reinterpret_cast<const __half2*>(&pat);
            float2 raw = __half22float2(h2);
            float w0 = (raw.x - mu0) * isd0;
            float w1 = (raw.y - mu1) * isd1;
            if (p == 0) {
                acc = fmaf(v0, w0, fmaf(v1, w1, acc));
            } else {
                acc = fmaf(v2, w0, fmaf(v3, w1, acc));
            }
        }
    }
    acc = warp_sum_f32(acc) * jt_scale[row];
    if (lane == 0) {
        if (jt_ocol && jt_wout && n_out > 0) {
            const uint16_t* wo = jt_wout + (size_t)row * n_out;
            for (int oj = 0; oj < n_out; ++oj) {
                int col = jt_ocol[oj];
                if (col >= 0 && col < k) {
                    __half h = *reinterpret_cast<const __half*>(&wo[oj]);
                    acc = fmaf(xm[col], __half2float(h), acc);
                }
            }
        }
        y[(size_t)m * n + row] = acc;
    }
}

__global__ void k_rad_jangh_gemm_f32(
    const uint32_t* __restrict__ tq2_packed,
    const uint16_t* __restrict__ tq2_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n,
    int k,
    int b,
    int bits,
    int words
) {
    __shared__ float s_lv[16];
    if (threadIdx.x < (1 << bits)) {
        const double alpha = (bits == 2) ? 0.8929999999999999 : ((bits == 3) ? 0.47124999999999995 : 0.2405);
        const double beta = (bits == 2) ? 0.05065 : ((bits == 3) ? 0.011599999999999997 : 0.002100000000000002);
        double u = (double)threadIdx.x - 0.5 * (double)((1 << bits) - 1);
        s_lv[threadIdx.x] = (float)(u * (alpha + beta * u * u));
    }
    __syncthreads();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int m = blockIdx.y;
    if (row >= n || m >= b) return;
    const float* xm = x + (size_t)m * k;
    const uint32_t* wp = tq2_packed + (size_t)row * words;
    uint32_t mask = (1u << bits) - 1u;
    float acc = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 32) {
        float vr = warp_fwht32(xm[k0 + lane]);
        uint32_t bit = (uint32_t)((k0 + lane) * bits);
        uint32_t wi = bit >> 5;
        uint32_t sh = bit & 31u;
        uint32_t lo = __ldg(wp + wi);
        uint32_t hi = (wi + 1u < (uint32_t)words) ? __ldg(wp + wi + 1u) : 0u;
        uint32_t q = __funnelshift_r(lo, hi, sh) & mask;
        acc = fmaf(vr, s_lv[q], acc);
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        __half sh = *reinterpret_cast<const __half*>(&tq2_scales[row]);
        y[(size_t)m * n + row] = acc * __half2float(sh);
    }
}

__global__ void k_rad_affine_g64_gemm_f32(
    const uint32_t* __restrict__ weight,
    const uint16_t* __restrict__ scales_bf16,
    const uint16_t* __restrict__ biases_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int n,
    int k,
    int b,
    int bits,
    int row_words
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int m = blockIdx.y;
    if (row >= n || m >= b) return;
    int groups = k >> 6;
    const float* xm = x + (size_t)m * k;
    const uint32_t* wr = weight + (size_t)row * row_words;
    const uint16_t* scr = scales_bf16 + (size_t)row * groups;
    const uint16_t* bir = biases_bf16 + (size_t)row * groups;
    uint32_t mask = (1u << bits) - 1u;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        float s = __uint_as_float(((uint32_t)__ldg(scr + g)) << 16);
        float bi = __uint_as_float(((uint32_t)__ldg(bir + g)) << 16);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            int c = (g << 6) + p * 32 + lane;
            uint32_t bit = (uint32_t)(c * bits);
            uint32_t wi = bit >> 5;
            uint32_t sh = bit & 31u;
            uint32_t lo = __ldg(wr + wi);
            uint32_t hi = (wi + 1u < (uint32_t)row_words) ? __ldg(wr + wi + 1u) : 0u;
            uint32_t q = __funnelshift_r(lo, hi, sh) & mask;
            acc = fmaf(xm[c], fmaf((float)q, s, bi), acc);
        }
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) y[(size_t)m * n + row] = acc;
}

}

extern "C" {

int rad_jangt_gemm_f32(
    cudaStream_t s,
    const uint32_t* jt_packed,
    const float* jt_scale,
    const float* jt_su,
    const float* jt_cs,
    const int32_t* jt_ocol,
    const uint16_t* jt_wout,
    const float* x,
    float* y,
    int n,
    int k,
    int b,
    int bits_x2,
    int n_out
) {
    if (n <= 0 || k <= 0 || b <= 0 || bits_x2 < 2 || bits_x2 > 6) return -1;
    static const uint32_t kMult[5] = {590428815u, 2124823417u, 636231159u, 636231159u, 668265263u};
    static const uint32_t kMu0[5] = {975997952u, 3104522240u, 3137594880u, 3137594880u, 3089367040u};
    static const uint32_t kMu1[5] = {973625856u, 972209152u, 3158043328u, 3158043328u, 983143936u};
    static const uint32_t kIsd0[5] = {1066498029u, 1066498020u, 1066498050u, 1066498050u, 1066498020u};
    static const uint32_t kIsd1[5] = {1066470590u, 1066437080u, 1066506414u, 1066506414u, 1066489146u};
    int ridx = bits_x2 - 2;
    float mu0, mu1, isd0, isd1;
    memcpy(&mu0, &kMu0[ridx], 4);
    memcpy(&mu1, &kMu1[ridx], 4);
    memcpy(&isd0, &kIsd0[ridx], 4);
    memcpy(&isd1, &kIsd1[ridx], 4);
    uint32_t t_last = (uint32_t)(k / 2) - 1u;
    uint32_t b2 = (uint32_t)bits_x2;
    uint32_t off = t_last * b2 - ((b2 & 1u) ? (t_last & 1u) : 0u);
    int words = (int)(((off + 12u + 31u) / 32u) + 1u);
    dim3 grid((n + 3) / 4, b);
    k_rad_jangt_gemm_f32<<<grid, 128, 0, s>>>(
        jt_packed, jt_scale, jt_su, jt_cs, jt_ocol, jt_wout, x, y,
        n, k, b, bits_x2, words, n_out, kMult[ridx], mu0, mu1, isd0, isd1
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int rad_jangh_gemm_f32(
    cudaStream_t s,
    const uint32_t* tq2_packed,
    const uint16_t* tq2_scales,
    const float* x,
    float* y,
    int n,
    int k,
    int b,
    int bits
) {
    if (n <= 0 || k <= 0 || b <= 0 || bits < 2 || bits > 4) return -1;
    int words = (k * bits) / 32;
    dim3 grid((n + 3) / 4, b);
    k_rad_jangh_gemm_f32<<<grid, 128, 0, s>>>(tq2_packed, tq2_scales, x, y, n, k, b, bits, words);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int rad_affine_g64_gemm_f32(
    cudaStream_t s,
    const uint32_t* weight,
    const uint16_t* scales_bf16,
    const uint16_t* biases_bf16,
    const float* x,
    float* y,
    int n,
    int k,
    int b,
    int bits
) {
    if (n <= 0 || k <= 0 || b <= 0 || (bits != 6 && bits != 8)) return -1;
    int row_words = (k * bits) / 32;
    dim3 grid((n + 3) / 4, b);
    k_rad_affine_g64_gemm_f32<<<grid, 128, 0, s>>>(weight, scales_bf16, biases_bf16, x, y, n, k, b, bits, row_words);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}
