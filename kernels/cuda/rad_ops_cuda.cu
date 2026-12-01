#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <math.h>
#include <unordered_map>

extern "C" cublasHandle_t rad_cuda_cublas_handle(cudaStream_t s);

struct q8_1_blk_ops {
    float d;
    int32_t s;
    int32_t q[8];
};

static inline __device__ __host__ size_t cu_q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~(size_t)15u);
}

static __device__ __forceinline__ float ops_bf16_to_f32(uint16_t u) {
    uint32_t v = ((uint32_t)u) << 16;
    return __uint_as_float(v);
}

static __device__ __forceinline__ float ops_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float ops_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ int ops_warp_isum(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ int32_t cu_pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return ((int32_t)(uint8_t)a) | (((int32_t)(uint8_t)b) << 8) | (((int32_t)(uint8_t)c) << 16) | (((int32_t)(uint8_t)d) << 24);
}

extern "C" __global__ void cu_q8_0_to_q4_0_k(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, size_t n_rows, int nblk) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = n_rows * (size_t)nblk;
    if (idx >= tot) return;
    size_t r = idx / (size_t)nblk;
    int b = (int)(idx - r * (size_t)nblk);
    const uint8_t* sb = src + (r * (size_t)nblk + (size_t)b) * 34u;
    uint16_t dh_bits = (uint16_t)sb[0] | ((uint16_t)sb[1] << 8);
    float d8 = __half2float(*reinterpret_cast<const half*>(&dh_bits));
    float vals[32];
    float amax = 0.0f;
    float max_v = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float v = d8 * (float)((int8_t)sb[2 + i]);
        vals[i] = v;
        float a = fabsf(v);
        if (a > amax) {
            amax = a;
            max_v = v;
        }
    }
    float d4 = max_v / -8.0f;
    float inv = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
    size_t rbytes = cu_q4_soa_row_bytes(nblk);
    uint8_t* dr = dst + r * rbytes;
    uint8_t* dq = dr + (size_t)b * 16u;
    half* dd = reinterpret_cast<half*>(dr + (size_t)nblk * 16u);
    dd[b] = __float2half(d4);
    for (int j = 0; j < 16; ++j) {
        int q0 = (int)(vals[j] * inv + 8.5f);
        int q1 = (int)(vals[j + 16] * inv + 8.5f);
        if (q0 < 0) q0 = 0;
        if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0;
        if (q1 > 15) q1 = 15;
        dq[j] = (uint8_t)(q0 | (q1 << 4));
    }
}

extern "C" __global__ void cu_bf16_to_q4_0_k(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, size_t n_rows, int nblk) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = n_rows * (size_t)nblk;
    if (idx >= tot) return;
    size_t r = idx / (size_t)nblk;
    int b = (int)(idx - r * (size_t)nblk);
    const uint16_t* sb = src + (r * (size_t)nblk + (size_t)b) * 32u;
    float vals[32];
    float amax = 0.0f;
    float max_v = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float v = ops_bf16_to_f32(sb[i]);
        vals[i] = v;
        float a = fabsf(v);
        if (a > amax) {
            amax = a;
            max_v = v;
        }
    }
    float d4 = max_v / -8.0f;
    float inv = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
    size_t rbytes = cu_q4_soa_row_bytes(nblk);
    uint8_t* dr = dst + r * rbytes;
    uint8_t* dq = dr + (size_t)b * 16u;
    half* dd = reinterpret_cast<half*>(dr + (size_t)nblk * 16u);
    dd[b] = __float2half(d4);
    for (int j = 0; j < 16; ++j) {
        int q0 = (int)(vals[j] * inv + 8.5f);
        int q1 = (int)(vals[j + 16] * inv + 8.5f);
        if (q0 < 0) q0 = 0;
        if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0;
        if (q1 > 15) q1 = 15;
        dq[j] = (uint8_t)(q0 | (q1 << 4));
    }
}

extern "C" __global__ void cu_bf16_to_q8_0_k(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, size_t n_rows, int nblk) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = n_rows * (size_t)nblk;
    if (idx >= tot) return;
    const uint16_t* sb = src + idx * 32u;
    float vals[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float v = ops_bf16_to_f32(sb[i]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    float d = amax / 127.0f;
    float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    uint8_t* db = dst + idx * 34u;
    half dh = __float2half(d);
    uint16_t dh_bits = *reinterpret_cast<const uint16_t*>(&dh);
    db[0] = (uint8_t)(dh_bits & 0xffu);
    db[1] = (uint8_t)(dh_bits >> 8);
    for (int i = 0; i < 32; ++i) {
        int q = (int)lrintf(vals[i] * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        db[2 + i] = (uint8_t)((int8_t)q);
    }
}

extern "C" __global__ void cu_bf16_to_f32_k(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = ops_bf16_to_f32(src[i]);
}

extern "C" __global__ void cu_quantize_q8_1_k(const float* __restrict__ X, q8_1_blk_ops* __restrict__ Y, int k) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nblk = k >> 5;
    int b = blockIdx.x * 4 + wid;
    if (b >= nblk) return;
    int t = blockIdx.y;
    float v = X[(size_t)t * k + (b << 5) + lane];
    float amax = ops_warp_max(fabsf(v));
    float d = amax / 127.0f;
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    int qsum = ops_warp_isum(qi);
    int q1 = __shfl_down_sync(0xffffffffu, qi, 1);
    int q2 = __shfl_down_sync(0xffffffffu, qi, 2);
    int q3 = __shfl_down_sync(0xffffffffu, qi, 3);
    q8_1_blk_ops* dst = Y + (size_t)t * nblk + b;
    if (lane == 0) {
        dst->d = d;
        dst->s = qsum;
    }
    if ((lane & 3) == 0) {
        dst->q[lane >> 2] = cu_pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    }
}

extern "C" __global__ void cu_dequant_q4_soa_to_f16_k(const uint8_t* __restrict__ W, half* __restrict__ Wh, int n, int k) {
    int nblk = k >> 5;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)n * nblk;
    if (idx >= tot) return;
    int r = (int)(idx / (size_t)nblk);
    int b = (int)(idx - (size_t)r * nblk);
    size_t rbytes = cu_q4_soa_row_bytes(nblk);
    const uint8_t* wr = W + (size_t)r * rbytes;
    const uint8_t* wq = wr + (size_t)b * 16u;
    const half* wd = reinterpret_cast<const half*>(wr + (size_t)nblk * 16u);
    float d = __half2float(wd[b]);
    half* dst = Wh + (size_t)r * k + (size_t)b * 32u;
    for (int j = 0; j < 16; ++j) {
        uint8_t byte = wq[j];
        int q0 = (int)(byte & 0x0fu) - 8;
        int q1 = (int)(byte >> 4) - 8;
        dst[j] = __float2half(d * (float)q0);
        dst[j + 16] = __float2half(d * (float)q1);
    }
}

extern "C" __global__ void cu_dequant_q8_1_to_f16_k(const q8_1_blk_ops* __restrict__ Xq, half* __restrict__ Xh, int k, int B) {
    int nblk = k >> 5;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.x * 4 + wid;
    int t = blockIdx.y;
    if (b >= nblk || t >= B) return;
    const q8_1_blk_ops& blk = Xq[(size_t)t * nblk + b];
    const int8_t* qb = reinterpret_cast<const int8_t*>(blk.q);
    Xh[(size_t)t * k + (b << 5) + lane] = __float2half(blk.d * (float)qb[lane]);
}

extern "C" __global__ void cu_dequant_q8_0_to_f16_k(const uint8_t* __restrict__ W, half* __restrict__ Wh, int n, int k) {
    int nblk = k >> 5;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)n * nblk;
    if (idx >= tot) return;
    int r = (int)(idx / (size_t)nblk);
    int b = (int)(idx - (size_t)r * nblk);
    const uint8_t* blk = W + idx * 34u;
    uint16_t dh_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
    float d = __half2float(*reinterpret_cast<const half*>(&dh_bits));
    half* dst = Wh + (size_t)r * k + (size_t)b * 32u;
    for (int i = 0; i < 32; ++i) dst[i] = __float2half(d * (float)((int8_t)blk[2 + i]));
}

extern "C" __global__ void cu_f32_to_f16_k(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

extern "C" __global__ void cu_bf16_to_f16_k(const uint16_t* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(ops_bf16_to_f32(src[i]));
}

extern "C" __global__ void cu_gemm_q4_0_dp4a_k(
    const uint8_t* __restrict__ W, const q8_1_blk_ops* __restrict__ Xq, float* __restrict__ Y,
    int n, int k, int B)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    int t = blockIdx.y;
    if (row >= n || t >= B) return;
    int nblk = k >> 5;
    size_t rbytes = cu_q4_soa_row_bytes(nblk);
    const uint8_t* wr = W + (size_t)row * rbytes;
    const uint32_t* wq32 = reinterpret_cast<const uint32_t*>(wr);
    const half* wd = reinterpret_cast<const half*>(wr + (size_t)nblk * 16u);
    const q8_1_blk_ops* xr = Xq + (size_t)t * nblk;
    float sum = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        uint32_t u0 = wq32[b * 4 + 0];
        uint32_t u1 = wq32[b * 4 + 1];
        uint32_t u2 = wq32[b * 4 + 2];
        uint32_t u3 = wq32[b * 4 + 3];
        const q8_1_blk_ops& xb = xr[b];
        int acc = 0;
        acc = __dp4a((int)(u0 & 0x0f0f0f0fu), xb.q[0], acc);
        acc = __dp4a((int)(u1 & 0x0f0f0f0fu), xb.q[1], acc);
        acc = __dp4a((int)(u2 & 0x0f0f0f0fu), xb.q[2], acc);
        acc = __dp4a((int)(u3 & 0x0f0f0f0fu), xb.q[3], acc);
        acc = __dp4a((int)((u0 >> 4) & 0x0f0f0f0fu), xb.q[4], acc);
        acc = __dp4a((int)((u1 >> 4) & 0x0f0f0f0fu), xb.q[5], acc);
        acc = __dp4a((int)((u2 >> 4) & 0x0f0f0f0fu), xb.q[6], acc);
        acc = __dp4a((int)((u3 >> 4) & 0x0f0f0f0fu), xb.q[7], acc);
        sum += __half2float(wd[b]) * xb.d * (float)(acc - 8 * xb.s);
    }
    sum = ops_warp_sum(sum);
    if (lane == 0) Y[(size_t)t * n + row] = sum;
}

extern "C" __global__ void cu_gemm_q8_0_dp4a_k(
    const uint8_t* __restrict__ W, const q8_1_blk_ops* __restrict__ Xq, float* __restrict__ Y,
    int n, int k, int B)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    int t = blockIdx.y;
    if (row >= n || t >= B) return;
    int nblk = k >> 5;
    const uint8_t* wr = W + (size_t)row * nblk * 34u;
    const q8_1_blk_ops* xr = Xq + (size_t)t * nblk;
    float sum = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const uint8_t* bp = wr + (size_t)b * 34u;
        uint16_t dh_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float dw = __half2float(*reinterpret_cast<const half*>(&dh_bits));
        const q8_1_blk_ops& xb = xr[b];
        int acc = 0;
        for (int j = 0; j < 8; ++j) {
            int32_t wv = ((int32_t)bp[2 + j * 4 + 0])
                | (((int32_t)bp[2 + j * 4 + 1]) << 8)
                | (((int32_t)bp[2 + j * 4 + 2]) << 16)
                | (((int32_t)bp[2 + j * 4 + 3]) << 24);
            acc = __dp4a(wv, xb.q[j], acc);
        }
        sum += dw * xb.d * (float)acc;
    }
    sum = ops_warp_sum(sum);
    if (lane == 0) Y[(size_t)t * n + row] = sum;
}

extern "C" __global__ void cu_gemv_q8_0_k(const uint8_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int n, int k) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= n) return;
    int nblk = k >> 5;
    const uint8_t* wr = W + (size_t)row * nblk * 34u;
    float sum = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const uint8_t* bp = wr + (size_t)b * 34u;
        uint16_t dh_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float dw = __half2float(*reinterpret_cast<const half*>(&dh_bits));
        const float* xb = X + (size_t)b * 32u;
        float bs = 0.0f;
        for (int j = 0; j < 32; ++j) bs = fmaf((float)((int8_t)bp[2 + j]), xb[j], bs);
        sum += dw * bs;
    }
    sum = ops_warp_sum(sum);
    if (lane == 0) Y[row] = sum;
}

extern "C" __global__ void cu_gemv_bf16_k(const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int n, int k) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= n) return;
    const uint16_t* wr = W + (size_t)row * k;
    float sum = 0.0f;
    for (int i = lane; i < k; i += 32) sum = fmaf(ops_bf16_to_f32(wr[i]), X[i], sum);
    sum = ops_warp_sum(sum);
    if (lane == 0) Y[row] = sum;
}

extern "C" __global__ void cu_gemv_f32_k(const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int n, int k) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= n) return;
    const float* wr = W + (size_t)row * k;
    float sum = 0.0f;
    for (int i = lane; i < k; i += 32) sum = fmaf(wr[i], X[i], sum);
    sum = ops_warp_sum(sum);
    if (lane == 0) Y[row] = sum;
}

extern "C" __global__ void cu_add_bias_rows_k(float* __restrict__ Y, const float* __restrict__ bias, int n, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i < n && b < B) Y[(size_t)b * n + i] += bias[i];
}

extern "C" __global__ void cu_zero_f32_k(float* __restrict__ p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0.0f;
}

extern "C" __global__ void cu_vec_add_k(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

extern "C" __global__ void cu_copy_f32_k(const float* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

extern "C" __global__ void cu_softcap_argmax_k(float* __restrict__ logits, float cap, int n, int* __restrict__ out_tok) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < n; i += 256) {
        float v = logits[i];
        if (cap > 0.0f) {
            v = cap * tanhf(v / cap);
            logits[i] = v;
        }
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    if (lane == 0) {
        sm_v[wid] = best_v;
        sm_i[wid] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = sm_v[0];
        int gi = sm_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) {
                gv = sm_v[w];
                gi = sm_i[w];
            }
        }
        *out_tok = gi;
    }
}

extern "C" __global__ void cu_layernorm_f32_k(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y, int n, int rows, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* xr = x + (size_t)r * n;
    float* yr = y + (size_t)r * n;
    __shared__ float sm[8];
    float s = 0.0f;
    for (int i = tid; i < n; i += 256) s += xr[i];
    s = ops_warp_sum(s);
    if (lane == 0) sm[wid] = s;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < 8; ++i) t += sm[i];
        sm[0] = t / (float)n;
    }
    __syncthreads();
    float mean = sm[0];
    float var = 0.0f;
    for (int i = tid; i < n; i += 256) {
        float d = xr[i] - mean;
        var += d * d;
    }
    var = ops_warp_sum(var);
    if (lane == 0) sm[wid] = var;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < 8; ++i) t += sm[i];
        sm[0] = rsqrtf(t / (float)n + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = tid; i < n; i += 256) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

extern "C" __global__ void cu_gelu_f32_k(float* __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    }
}

extern "C" __global__ void cu_ls_res_add_f32_k(float* __restrict__ x, const float* __restrict__ d, const float* __restrict__ ls, int n, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (i < n && r < rows) x[(size_t)r * n + i] += d[(size_t)r * n + i] * ls[i];
}

extern "C" __global__ void cu_vit_merge_2x2_k(const float* __restrict__ x, float* __restrict__ y, int gh, int gw, int c) {
    int ox = blockIdx.x;
    int oy = blockIdx.y;
    int oh = gh >> 1;
    int ow = gw >> 1;
    if (ox >= ow || oy >= oh) return;
    float* dst = y + ((size_t)oy * ow + ox) * (c * 4);
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            const float* src = x + ((size_t)(oy * 2 + dy) * gw + (ox * 2 + dx)) * c;
            float* out_p = dst + (dy * 2 + dx) * c;
            for (int i = threadIdx.x; i < c; i += blockDim.x) out_p[i] = src[i];
        }
    }
}

static std::unordered_map<const void*, half*> g_cu_q4_f16_cache;
static size_t g_cu_q4_f16_bytes = 0;
static constexpr size_t kMaxQ4F16Cache = 8ULL * 1024ULL * 1024ULL * 1024ULL;
static half* g_cu_tmp_w = nullptr;
static size_t g_cu_tmp_w_cap = 0;
static half* g_cu_tmp_x = nullptr;
static size_t g_cu_tmp_x_cap = 0;

struct CuW8Entry {
    int8_t* w;
    float* sw;
};
static std::unordered_map<const void*, CuW8Entry> g_cu_q4_i8_cache;
static size_t g_cu_q4_i8_bytes = 0;
static constexpr size_t kMaxQ4I8Cache = 10ULL * 1024ULL * 1024ULL * 1024ULL;
static int8_t* g_cu_tmp_xi8 = nullptr;
static size_t g_cu_tmp_xi8_cap = 0;
static float* g_cu_tmp_sx = nullptr;
static size_t g_cu_tmp_sx_cap = 0;
static int32_t* g_cu_tmp_ci32 = nullptr;
static size_t g_cu_tmp_ci32_cap = 0;

extern "C" __global__ void cu_dequant_q4_soa_to_i8_k(const uint8_t* __restrict__ W, int8_t* __restrict__ Wi8, float* __restrict__ sw, int n, int k) {
    int r = blockIdx.x;
    if (r >= n) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nblk = k >> 5;
    size_t rbytes = cu_q4_soa_row_bytes(nblk);
    const uint8_t* wr = W + (size_t)r * rbytes;
    const half* wd = reinterpret_cast<const half*>(wr + (size_t)nblk * 16u);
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
    amax = ops_warp_max(amax);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, 2));
        g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, 1));
        if (lane == 0) {
            sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f;
            sw[r] = g * (1.0f / 127.0f);
        }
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

extern "C" __global__ void cu_q8_1_to_i8_row_k(const q8_1_blk_ops* __restrict__ Xq, int8_t* __restrict__ Xi8, float* __restrict__ sx, int k, int B) {
    int t = blockIdx.x;
    if (t >= B) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nblk = k >> 5;
    const q8_1_blk_ops* xr = Xq + (size_t)t * nblk;
    float amax = 0.0f;
    for (int b = tid; b < nblk; b += 128) {
        amax = fmaxf(amax, fabsf(xr[b].d) * 127.0f);
    }
    amax = ops_warp_max(amax);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, 2));
        g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, 1));
        if (lane == 0) {
            sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f;
            sx[t] = g * (1.0f / 127.0f);
        }
    }
    __syncthreads();
    float inv = sm[0];
    int32_t* dst = reinterpret_cast<int32_t*>(Xi8 + (size_t)t * k);
    for (int b = tid; b < nblk; b += 128) {
        const q8_1_blk_ops& blk = xr[b];
        float ratio = blk.d * inv;
        const int8_t* qb = reinterpret_cast<const int8_t*>(blk.q);
        int32_t* d8 = dst + (size_t)b * 8u;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int q0 = __float2int_rn(ratio * (float)qb[g * 4 + 0]);
            int q1 = __float2int_rn(ratio * (float)qb[g * 4 + 1]);
            int q2 = __float2int_rn(ratio * (float)qb[g * 4 + 2]);
            int q3 = __float2int_rn(ratio * (float)qb[g * 4 + 3]);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            q2 = max(-127, min(127, q2));
            q3 = max(-127, min(127, q3));
            d8[g] = cu_pack4_i8((int8_t)q0, (int8_t)q1, (int8_t)q2, (int8_t)q3);
        }
    }
}

extern "C" __global__ void cu_dequant_i32_to_f32_k(const int32_t* __restrict__ C, const float* __restrict__ sw, const float* __restrict__ sx, float* __restrict__ Y, int n, int B) {
    int j4 = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int n4 = n >> 2;
    if (j4 >= n4 || t >= B) return;
    size_t idx = (size_t)t * n4 + j4;
    int4 cv = reinterpret_cast<const int4*>(C)[idx];
    float4 sv = reinterpret_cast<const float4*>(sw)[j4];
    float s = sx[t];
    reinterpret_cast<float4*>(Y)[idx] = make_float4(
        (float)cv.x * sv.x * s,
        (float)cv.y * sv.y * s,
        (float)cv.z * sv.z * s,
        (float)cv.w * sv.w * s);
}

static bool get_q4_as_i8(cudaStream_t s, const uint8_t* w, int n, int k, CuW8Entry& out) {
    auto it = g_cu_q4_i8_cache.find(w);
    if (it != g_cu_q4_i8_cache.end()) {
        out = it->second;
        return true;
    }
    size_t w_bytes = (size_t)n * (size_t)k;
    size_t s_bytes = (size_t)n * sizeof(float);
    if (g_cu_q4_i8_bytes + w_bytes + s_bytes > kMaxQ4I8Cache) return false;
    int8_t* wi8 = nullptr;
    float* sw = nullptr;
    if (cudaMalloc(&wi8, w_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&sw, s_bytes) != cudaSuccess) {
        cudaFree(wi8);
        return false;
    }
    cu_dequant_q4_soa_to_i8_k<<<n, 128, 0, s>>>(w, wi8, sw, n, k);
    out = CuW8Entry{wi8, sw};
    g_cu_q4_i8_cache[w] = out;
    g_cu_q4_i8_bytes += w_bytes + s_bytes;
    return true;
}

template <typename T>
static T* grow_typed(T*& ptr, size_t& cap, size_t need) {
    if (need > cap) {
        if (ptr) cudaFree(ptr);
        cudaMalloc(&ptr, need * sizeof(T));
        cap = need;
    }
    return ptr;
}

static half* grow_h16(half*& ptr, size_t& cap, size_t need_elems) {
    if (need_elems > cap) {
        if (ptr) cudaFree(ptr);
        cudaMalloc(&ptr, need_elems * sizeof(half));
        cap = need_elems;
    }
    return ptr;
}

static half* get_q4_as_f16(cudaStream_t s, const uint8_t* w, int n, int k) {
    auto it = g_cu_q4_f16_cache.find(w);
    if (it != g_cu_q4_f16_cache.end()) return it->second;
    size_t elems = (size_t)n * k;
    size_t bytes = elems * sizeof(half);
    size_t nblk = (size_t)(k >> 5);
    size_t tot = (size_t)n * nblk;
    if (g_cu_q4_f16_bytes + bytes <= kMaxQ4F16Cache) {
        half* wh = nullptr;
        if (cudaMalloc(&wh, bytes) == cudaSuccess) {
            cu_dequant_q4_soa_to_f16_k<<<(unsigned int)((tot + 255u) / 256u), 256, 0, s>>>(w, wh, n, k);
            g_cu_q4_f16_cache[w] = wh;
            g_cu_q4_f16_bytes += bytes;
            return wh;
        }
    }
    half* wh = grow_h16(g_cu_tmp_w, g_cu_tmp_w_cap, elems);
    cu_dequant_q4_soa_to_f16_k<<<(unsigned int)((tot + 255u) / 256u), 256, 0, s>>>(w, wh, n, k);
    return wh;
}

extern "C" {

int rad_flux_bidir_attn(void* s_v, const float* q, const float* k, const float* v, float* out, int seq_len, int n_head, int dh);

int rad_q8_0_to_q4_0(void* s_v, const uint8_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    size_t tot = n_rows * (size_t)nblk;
    cu_q8_0_to_q4_0_k<<<(unsigned int)((tot + 255u) / 256u), 256, 0, (cudaStream_t)s_v>>>(src, dst, n_rows, nblk);
    return 0;
}
int rad_bf16_to_q4_0(void* s_v, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    size_t tot = n_rows * (size_t)nblk;
    cu_bf16_to_q4_0_k<<<(unsigned int)((tot + 255u) / 256u), 256, 0, (cudaStream_t)s_v>>>(src, dst, n_rows, nblk);
    return 0;
}
int rad_bf16_to_q8_0(void* s_v, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    size_t tot = n_rows * (size_t)nblk;
    cu_bf16_to_q8_0_k<<<(unsigned int)((tot + 255u) / 256u), 256, 0, (cudaStream_t)s_v>>>(src, dst, n_rows, nblk);
    return 0;
}
int rad_bf16_to_q8_soa(void* s_v, const uint16_t* src, uint8_t* dst, size_t n_rows, int nblk) {
    return rad_bf16_to_q8_0(s_v, src, dst, n_rows, nblk);
}
int rad_bf16_to_f32(void* s_v, const uint16_t* src, float* dst, size_t n) {
    cu_bf16_to_f32_k<<<(unsigned int)((n + 255u) / 256u), 256, 0, (cudaStream_t)s_v>>>(src, dst, n);
    return 0;
}
int rad_quantize_q8_1(void* s_v, const float* x, void* y, int k, int b) {
    int nblk = k >> 5;
    cu_quantize_q8_1_k<<<dim3((nblk + 3) / 4, b), dim3(128), 0, (cudaStream_t)s_v>>>(x, reinterpret_cast<q8_1_blk_ops*>(y), k);
    return 0;
}
int rad_quantize_q8_1_x3(void* s_v, const float* x0, const float* x1, const float* x2, void* y0, void* y1, void* y2, int k, int b) {
    rad_quantize_q8_1(s_v, x0, y0, k, b);
    rad_quantize_q8_1(s_v, x1, y1, k, b);
    rad_quantize_q8_1(s_v, x2, y2, k, b);
    return 0;
}
int rad_gemm_q4_0_wmma(void* s_v, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (b < 8) {
        cu_gemm_q4_0_dp4a_k<<<dim3((n + 3) / 4, b), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        return 0;
    }
    if (b >= 128 && (k & 31) == 0 && (n & 3) == 0) {
        CuW8Entry we;
        if (get_q4_as_i8(s, w, n, k, we)) {
            int8_t* xi8 = grow_typed(g_cu_tmp_xi8, g_cu_tmp_xi8_cap, (size_t)b * k);
            float* sx = grow_typed(g_cu_tmp_sx, g_cu_tmp_sx_cap, (size_t)b);
            int32_t* ci32 = grow_typed(g_cu_tmp_ci32, g_cu_tmp_ci32_cap, (size_t)b * n);
            cu_q8_1_to_i8_row_k<<<b, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_ops*>(xq), xi8, sx, k, b);
            cublasHandle_t h = rad_cuda_cublas_handle(s);
            int32_t alpha_i = 1;
            int32_t beta_i = 0;
            cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                n, b, k,
                &alpha_i,
                we.w, CUDA_R_8I, k,
                xi8, CUDA_R_8I, k,
                &beta_i,
                ci32, CUDA_R_32I, n,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            int n4 = n >> 2;
            cu_dequant_i32_to_f32_k<<<dim3((n4 + 255) / 256, b), dim3(256), 0, s>>>(ci32, we.sw, sx, y, n, b);
            return 0;
        }
    }
    half* wh = get_q4_as_f16(s, w, n, k);
    half* xh = grow_h16(g_cu_tmp_x, g_cu_tmp_x_cap, (size_t)b * k);
    int nblk = k >> 5;
    cu_dequant_q8_1_to_f16_k<<<dim3((nblk + 3) / 4, b), dim3(128), 0, s>>>(reinterpret_cast<const q8_1_blk_ops*>(xq), xh, k, b);
    cublasHandle_t h = rad_cuda_cublas_handle(s);
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        n, b, k,
        &alpha,
        wh, CUDA_R_16F, k,
        xh, CUDA_R_16F, k,
        &beta,
        y, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return 0;
}
int rad_gemm_q4_0_sudot4(void* s_v, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (b >= 16) return rad_gemm_q4_0_wmma(s_v, w, xq, y, n, k, b);
    cu_gemm_q4_0_dp4a_k<<<dim3((n + 3) / 4, b), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
    return 0;
}
int rad_gemm_q8_0_sudot4(void* s_v, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (b >= 16) {
        size_t nblk = (size_t)(k >> 5);
        size_t tot = (size_t)n * nblk;
        half* wh = grow_h16(g_cu_tmp_w, g_cu_tmp_w_cap, (size_t)n * k);
        half* xh = grow_h16(g_cu_tmp_x, g_cu_tmp_x_cap, (size_t)b * k);
        cu_dequant_q8_0_to_f16_k<<<(unsigned int)((tot + 255u) / 256u), 256, 0, s>>>(w, wh, n, k);
        cu_dequant_q8_1_to_f16_k<<<dim3(((int)nblk + 3) / 4, b), dim3(128), 0, s>>>(reinterpret_cast<const q8_1_blk_ops*>(xq), xh, k, b);
        cublasHandle_t h = rad_cuda_cublas_handle(s);
        float alpha = 1.0f;
        float beta = 0.0f;
        cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            n, b, k,
            &alpha,
            wh, CUDA_R_16F, k,
            xh, CUDA_R_16F, k,
            &beta,
            y, CUDA_R_32F, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return 0;
    }
    cu_gemm_q8_0_dp4a_k<<<dim3((n + 3) / 4, b), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
    return 0;
}
int rad_gemm_q8_soa_sudot4(void* s_v, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    return rad_gemm_q8_0_sudot4(s_v, w, xq, y, n, k, b);
}
int rad_gemv_q8_0(void* s_v, const uint8_t* w, const float* x, float* y, int n, int k) {
    cu_gemv_q8_0_k<<<dim3((n + 3) / 4), dim3(128), 0, (cudaStream_t)s_v>>>(w, x, y, n, k);
    return 0;
}
int rad_gemv_bf16(void* s_v, const uint16_t* w, const float* x, float* y, int n, int k) {
    cu_gemv_bf16_k<<<dim3((n + 3) / 4), dim3(128), 0, (cudaStream_t)s_v>>>(w, x, y, n, k);
    return 0;
}
int rad_gemv_f32(void* s_v, const float* w, const float* x, float* y, int n, int k) {
    cu_gemv_f32_k<<<dim3((n + 3) / 4), dim3(128), 0, (cudaStream_t)s_v>>>(w, x, y, n, k);
    return 0;
}
int rad_gemm_bf16(void* s_v, const uint16_t* w, const float* x, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    size_t nw = (size_t)n * k;
    size_t nx = (size_t)b * k;
    half* wh = grow_h16(g_cu_tmp_w, g_cu_tmp_w_cap, nw);
    half* xh = grow_h16(g_cu_tmp_x, g_cu_tmp_x_cap, nx);
    cu_bf16_to_f16_k<<<(unsigned int)((nw + 255u) / 256u), 256, 0, s>>>(w, wh, nw);
    cu_f32_to_f16_k<<<(unsigned int)((nx + 255u) / 256u), 256, 0, s>>>(x, xh, nx);
    cublasHandle_t h = rad_cuda_cublas_handle(s);
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        n, b, k,
        &alpha,
        wh, CUDA_R_16F, k,
        xh, CUDA_R_16F, k,
        &beta,
        y, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return 0;
}
int rad_gemm_f32(void* s_v, const float* w, const float* x, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    cublasHandle_t h = rad_cuda_cublas_handle(s);
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        n, b, k,
        &alpha,
        w, CUDA_R_32F, k,
        x, CUDA_R_32F, k,
        &beta,
        y, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return 0;
}
int rad_gemm_q8_0(void* s_v, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    size_t nblk = (size_t)(k >> 5);
    size_t tot = (size_t)n * nblk;
    half* wh = grow_h16(g_cu_tmp_w, g_cu_tmp_w_cap, (size_t)n * k);
    half* xh = grow_h16(g_cu_tmp_x, g_cu_tmp_x_cap, (size_t)b * k);
    cu_dequant_q8_0_to_f16_k<<<(unsigned int)((tot + 255u) / 256u), 256, 0, s>>>(w, wh, n, k);
    size_t nx = (size_t)b * k;
    cu_f32_to_f16_k<<<(unsigned int)((nx + 255u) / 256u), 256, 0, s>>>(x, xh, nx);
    cublasHandle_t h = rad_cuda_cublas_handle(s);
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        n, b, k,
        &alpha,
        wh, CUDA_R_16F, k,
        xh, CUDA_R_16F, k,
        &beta,
        y, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return 0;
}
int rad_gemm_f16_bias(void* s_v, const uint16_t* w, const float* bias, const float* x, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    size_t nx = (size_t)b * k;
    half* xh = grow_h16(g_cu_tmp_x, g_cu_tmp_x_cap, nx);
    cu_f32_to_f16_k<<<(unsigned int)((nx + 255u) / 256u), 256, 0, s>>>(x, xh, nx);
    cublasHandle_t h = rad_cuda_cublas_handle(s);
    float alpha = 1.0f;
    float beta = 0.0f;
    cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        n, b, k,
        &alpha,
        w, CUDA_R_16F, k,
        xh, CUDA_R_16F, k,
        &beta,
        y, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (bias) {
        cu_add_bias_rows_k<<<dim3((n + 255) / 256, b), dim3(256), 0, s>>>(y, bias, n, b);
    }
    return 0;
}
int rad_zero_f32(void* s_v, float* ptr, int n) {
    cu_zero_f32_k<<<dim3((n + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(ptr, n);
    return 0;
}
int rad_vec_add(void* s_v, const float* a, const float* b, float* y, int n) {
    cu_vec_add_k<<<dim3((n + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(a, b, y, n);
    return 0;
}
int rad_copy_f32(void* s_v, const float* src, float* dst, int n) {
    cu_copy_f32_k<<<dim3((n + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(src, dst, n);
    return 0;
}
int rad_softcap_argmax(void* s_v, float* logits, float cap, int n_unpadded, int* out_tok) {
    cu_softcap_argmax_k<<<dim3(1), dim3(256), 0, (cudaStream_t)s_v>>>(logits, cap, n_unpadded, out_tok);
    return 0;
}
int rad_layernorm_f32(void* s_v, const float* x, const float* w, const float* b, float* y, int n, int rows, float eps) {
    cu_layernorm_f32_k<<<dim3(rows), dim3(256), 0, (cudaStream_t)s_v>>>(x, w, b, y, n, rows, eps);
    return 0;
}
int rad_gelu_f32(void* s_v, float* x, size_t n) {
    cu_gelu_f32_k<<<(unsigned int)((n + 255u) / 256u), 256, 0, (cudaStream_t)s_v>>>(x, n);
    return 0;
}
int rad_ls_res_add_f32(void* s_v, float* x, const float* delta, const float* ls_w, int n, int rows) {
    cu_ls_res_add_f32_k<<<dim3((n + 255) / 256, rows), dim3(256), 0, (cudaStream_t)s_v>>>(x, delta, ls_w, n, rows);
    return 0;
}
int rad_vit_attn_f32(void* s_v, const float* q, const float* k, const float* v, float* o, int seq_len, int n_head, int dh) {
    return rad_flux_bidir_attn(s_v, q, k, v, o, seq_len, n_head, dh);
}
int rad_vit_merge_2x2(void* s_v, const float* x, float* y, int grid_h, int grid_w, int c) {
    cu_vit_merge_2x2_k<<<dim3(grid_w >> 1, grid_h >> 1), dim3(256), 0, (cudaStream_t)s_v>>>(x, y, grid_h, grid_w, c);
    return 0;
}
int rad_cache_clear() {
    cudaDeviceSynchronize();
    for (auto& kv : g_cu_q4_f16_cache) {
        if (kv.second) cudaFree(kv.second);
    }
    g_cu_q4_f16_cache.clear();
    g_cu_q4_f16_bytes = 0;
    for (auto& kv : g_cu_q4_i8_cache) {
        if (kv.second.w) cudaFree(kv.second.w);
        if (kv.second.sw) cudaFree(kv.second.sw);
    }
    g_cu_q4_i8_cache.clear();
    g_cu_q4_i8_bytes = 0;
    return 0;
}

}
