#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

namespace {

__device__ __forceinline__ float hip_f16_to_f32(uint16_t h) {
    __half v = *reinterpret_cast<const __half*>(&h);
    return __half2float(v);
}

__device__ __forceinline__ void hip_smem_fwht(float* s, int blk, int tid) {
    const float inv = (blk == 128) ? 0.08838834764831845f : 0.1767766952966369f;
    for (int len = 1; len < blk; len <<= 1) {
        __syncthreads();
        if (tid < (blk >> 1)) {
            int g = tid / len;
            int j = tid - g * len;
            int idx = g * (len << 1) + j;
            float a = s[idx];
            float b = s[idx + len];
            s[idx] = a + b;
            s[idx + len] = a - b;
        }
    }
    __syncthreads();
    if (tid < blk) s[tid] *= inv;
    __syncthreads();
}

__global__ void k_hip_jangt_gemm_f32(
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
    int row = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    if (row >= n || m >= b) return;
    __shared__ float s_x[128];
    __shared__ float s_red[128];
    const float* xm = x + (size_t)m * k;
    const uint32_t* wp = jt_packed + (size_t)row * words;
    uint32_t b2 = (uint32_t)bits_x2;
    float acc = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 128) {
        int c = k0 + tid;
        float v = xm[c] * (jt_su ? jt_su[c] : 1.0f) * (jt_cs ? jt_cs[c] : 1.0f);
        if (jt_ocol && n_out > 0) {
            for (int oj = 0; oj < n_out; ++oj) {
                if (jt_ocol[oj] == c) v = 0.0f;
            }
        }
        s_x[tid] = v;
        hip_smem_fwht(s_x, 128, tid);
        if (tid < 64) {
            uint32_t t = (uint32_t)((k0 >> 1) + tid);
            uint32_t bit = t * b2 - ((b2 & 1u) ? (t & 1u) : 0u);
            uint32_t wi = bit >> 5;
            uint32_t sh = bit & 31u;
            uint32_t st = wp[wi] >> sh;
            if (sh + 12u > 32u && wi + 1u < (uint32_t)words) st |= wp[wi + 1u] << (32u - sh);
            st &= 4095u;
            uint32_t pat = ((st * mult) & 0x8fff8fffu) | 0x30003000u;
            float w0 = (hip_f16_to_f32((uint16_t)(pat & 0xffffu)) - mu0) * isd0;
            float w1 = (hip_f16_to_f32((uint16_t)(pat >> 16)) - mu1) * isd1;
            acc = fmaf(s_x[tid * 2], w0, fmaf(s_x[tid * 2 + 1], w1, acc));
        }
        __syncthreads();
    }
    s_red[tid] = (tid < 64) ? acc : 0.0f;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        float val = s_red[0] * jt_scale[row];
        if (jt_ocol && jt_wout && n_out > 0) {
            const uint16_t* wo = jt_wout + (size_t)row * n_out;
            for (int oj = 0; oj < n_out; ++oj) {
                int col = jt_ocol[oj];
                if (col >= 0 && col < k) val = fmaf(xm[col], hip_f16_to_f32(wo[oj]), val);
            }
        }
        y[(size_t)m * n + row] = val;
    }
}

__global__ void k_hip_jangh_gemm_f32(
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
    int row = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    if (row >= n || m >= b) return;
    __shared__ float s_lv[16];
    __shared__ float s_x[32];
    __shared__ float s_red[32];
    if (tid < (1 << bits)) {
        const double alpha = (bits == 2) ? 0.8929999999999999 : ((bits == 3) ? 0.47124999999999995 : 0.2405);
        const double beta = (bits == 2) ? 0.05065 : ((bits == 3) ? 0.011599999999999997 : 0.002100000000000002);
        double u = (double)tid - 0.5 * (double)((1 << bits) - 1);
        s_lv[tid] = (float)(u * (alpha + beta * u * u));
    }
    __syncthreads();
    const float* xm = x + (size_t)m * k;
    const uint32_t* wp = tq2_packed + (size_t)row * words;
    uint32_t mask = (1u << bits) - 1u;
    float acc = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 32) {
        if (tid < 32) s_x[tid] = xm[k0 + tid];
        hip_smem_fwht(s_x, 32, tid);
        if (tid < 32) {
            uint32_t bit = (uint32_t)((k0 + tid) * bits);
            uint32_t wi = bit >> 5;
            uint32_t sh = bit & 31u;
            uint32_t q = wp[wi] >> sh;
            if (sh + (uint32_t)bits > 32u && wi + 1u < (uint32_t)words) q |= wp[wi + 1u] << (32u - sh);
            acc = fmaf(s_x[tid], s_lv[q & mask], acc);
        }
        __syncthreads();
    }
    if (tid < 32) s_red[tid] = acc;
    __syncthreads();
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        y[(size_t)m * n + row] = s_red[0] * hip_f16_to_f32(tq2_scales[row]);
    }
}

__global__ void k_hip_affine_g64_gemm_f32(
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
    int row = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    if (row >= n || m >= b) return;
    __shared__ float s_red[64];
    int groups = k >> 6;
    const float* xm = x + (size_t)m * k;
    const uint32_t* wr = weight + (size_t)row * row_words;
    const uint16_t* scr = scales_bf16 + (size_t)row * groups;
    const uint16_t* bir = biases_bf16 + (size_t)row * groups;
    uint32_t mask = (1u << bits) - 1u;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        float s = __uint_as_float(((uint32_t)scr[g]) << 16);
        float bi = __uint_as_float(((uint32_t)bir[g]) << 16);
        int c = (g << 6) + tid;
        uint32_t bit = (uint32_t)(c * bits);
        uint32_t wi = bit >> 5;
        uint32_t sh = bit & 31u;
        uint32_t q = wr[wi] >> sh;
        if (sh + (uint32_t)bits > 32u && wi + 1u < (uint32_t)row_words) q |= wr[wi + 1u] << (32u - sh);
        acc = fmaf(xm[c], fmaf((float)(q & mask), s, bi), acc);
    }
    s_red[tid] = acc;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    if (tid == 0) y[(size_t)m * n + row] = s_red[0];
}

}

extern "C" {

int rad_jangt_gemm_f32(
    hipStream_t s,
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
    dim3 grid(n, b);
    hipLaunchKernelGGL(
        k_hip_jangt_gemm_f32, grid, dim3(128), 0, s,
        jt_packed, jt_scale, jt_su, jt_cs, jt_ocol, jt_wout, x, y,
        n, k, b, bits_x2, words, n_out, kMult[ridx], mu0, mu1, isd0, isd1
    );
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int rad_jangh_gemm_f32(
    hipStream_t s,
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
    dim3 grid(n, b);
    hipLaunchKernelGGL(
        k_hip_jangh_gemm_f32, grid, dim3(32), 0, s,
        tq2_packed, tq2_scales, x, y, n, k, b, bits, words
    );
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

int rad_affine_g64_gemm_f32(
    hipStream_t s,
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
    dim3 grid(n, b);
    hipLaunchKernelGGL(
        k_hip_affine_g64_gemm_f32, grid, dim3(64), 0, s,
        weight, scales_bf16, biases_bf16, x, y, n, k, b, bits, row_words
    );
    return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

}
