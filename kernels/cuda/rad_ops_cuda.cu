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
    int32_t p4 = cu_pack4_i8((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    int32_t qword = __shfl_sync(0xffffffffu, p4, (lane - 2) << 2);
    if (lane < 10) {
        int32_t wv = (lane == 0) ? __float_as_int(d) : ((lane == 1) ? qsum : qword);
        reinterpret_cast<int32_t*>(Y + (size_t)t * nblk + b)[lane] = wv;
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
    if (i < n) dst[i] = __float2half(fminf(fmaxf(src[i], -65500.0f), 65500.0f));
}

extern "C" __global__ void cu_bf16_to_f16_k(const uint16_t* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(ops_bf16_to_f32(src[i]));
}

static __device__ __forceinline__ float cu_dot_q4_u4_q8(uint4 u, float dw, const q8_1_blk_ops& xb) {
    int acc = 0;
    acc = __dp4a((int)(u.x & 0x0f0f0f0fu), xb.q[0], acc);
    acc = __dp4a((int)(u.y & 0x0f0f0f0fu), xb.q[1], acc);
    acc = __dp4a((int)(u.z & 0x0f0f0f0fu), xb.q[2], acc);
    acc = __dp4a((int)(u.w & 0x0f0f0f0fu), xb.q[3], acc);
    acc = __dp4a((int)((u.x >> 4) & 0x0f0f0f0fu), xb.q[4], acc);
    acc = __dp4a((int)((u.y >> 4) & 0x0f0f0f0fu), xb.q[5], acc);
    acc = __dp4a((int)((u.z >> 4) & 0x0f0f0f0fu), xb.q[6], acc);
    acc = __dp4a((int)((u.w >> 4) & 0x0f0f0f0fu), xb.q[7], acc);
    return dw * xb.d * (float)(acc - 8 * xb.s);
}

extern "C" __global__ void cu_gemm_q4_0_dp4a_b1_k(
    const uint8_t* __restrict__ W, const q8_1_blk_ops* __restrict__ Xq, float* __restrict__ Y,
    int n, int k)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r0 = blockIdx.x * 8 + wid * 2;
    int r1 = r0 + 1;
    if (r0 >= n) return;
    int r1c = (r1 < n) ? r1 : (n - 1);
    int nblk = k >> 5;
    size_t rbytes = cu_q4_soa_row_bytes(nblk);
    const uint4* q0 = reinterpret_cast<const uint4*>(W + (size_t)r0 * rbytes);
    const half* d0 = reinterpret_cast<const half*>(W + (size_t)r0 * rbytes + (size_t)nblk * 16u);
    const uint4* q1 = reinterpret_cast<const uint4*>(W + (size_t)r1c * rbytes);
    const half* d1 = reinterpret_cast<const half*>(W + (size_t)r1c * rbytes + (size_t)nblk * 16u);
    float s0 = 0.0f;
    float s1 = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const q8_1_blk_ops xb = Xq[b];
        s0 += cu_dot_q4_u4_q8(q0[b], __half2float(d0[b]), xb);
        s1 += cu_dot_q4_u4_q8(q1[b], __half2float(d1[b]), xb);
    }
    s0 = ops_warp_sum(s0);
    s1 = ops_warp_sum(s1);
    if (lane == 0) {
        Y[r0] = s0;
        if (r1 < n) Y[r1] = s1;
    }
}

static __device__ __forceinline__ uint32_t cu_q4_lo_to_s8x4(uint32_t u) {
    uint32_t n = u & 0x0f0f0f0fu;
    uint32_t neg = (~n) & 0x08080808u;
    return (n ^ 0x08080808u) | (neg * 0x1eu);
}

static __device__ __forceinline__ uint32_t cu_q4_hi_to_s8x4(uint32_t u) {
    uint32_t n = (u >> 4) & 0x0f0f0f0fu;
    uint32_t neg = (~n) & 0x08080808u;
    return (n ^ 0x08080808u) | (neg * 0x1eu);
}

template <int NT>
__global__ void cu_gemm_q4_0_mma_k(
    const uint8_t* __restrict__ W, const q8_1_blk_ops* __restrict__ Xq, float* __restrict__ Y,
    int n, int k, int B)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_blk = blockIdx.x * 64;
    int t0 = blockIdx.y * (NT * 8);
    if (r_blk >= n || t0 >= B) return;
    int nt_toks = B - t0;
    if (nt_toks > NT * 8) nt_toks = NT * 8;
    int nblk = k >> 5;
    size_t rbytes = cu_q4_soa_row_bytes(nblk);
    int w_r0 = r_blk + wid * 16;

    __shared__ uint32_t sm_wq[64][33];
    __shared__ half sm_wd[64][10];
    __shared__ uint32_t sm_xq[NT * 8][65];
    __shared__ float sm_xd[NT * 8][9];

    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        acc0[ti] = 0.0f;
        acc1[ti] = 0.0f;
        acc2[ti] = 0.0f;
        acc3[ti] = 0.0f;
    }

    int row_sub = lane >> 3;
    int col_u4 = lane & 7;
    int xq_lane = tid & 3;
    int full_tiles = nblk >> 3;

    uint4 w_pre[4];
    uint4 d_pre;
    if (full_tiles > 0) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int rr = p * 4 + row_sub;
            int r = w_r0 + rr;
            int rc = (r < n) ? r : (n - 1);
            const uint4* wq4 = reinterpret_cast<const uint4*>(W + (size_t)rc * rbytes);
            w_pre[p] = wq4[col_u4];
        }
        if (lane < 16) {
            int r = w_r0 + lane;
            int rc = (r < n) ? r : (n - 1);
            d_pre = *reinterpret_cast<const uint4*>(W + (size_t)rc * rbytes + (size_t)nblk * 16u);
        }
    }

    for (int tile_k = 0; tile_k < full_tiles; ++tile_k) {
        int b0 = tile_k << 3;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int rr = p * 4 + row_sub;
            uint32_t* dst = &sm_wq[wid * 16 + rr][col_u4 * 4];
            dst[0] = w_pre[p].x;
            dst[1] = w_pre[p].y;
            dst[2] = w_pre[p].z;
            dst[3] = w_pre[p].w;
        }
        if (lane < 16) {
            uint32_t* ddst = reinterpret_cast<uint32_t*>(&sm_wd[wid * 16 + lane][0]);
            ddst[0] = d_pre.x;
            ddst[1] = d_pre.y;
            ddst[2] = d_pre.z;
            ddst[3] = d_pre.w;
        }
        int total_x = nt_toks << 3;
        for (int xi = tid >> 2; xi < total_x; xi += 32) {
            int ti_t = xi >> 3;
            int bk = xi & 7;
            const q8_1_blk_ops& xb = Xq[(size_t)(t0 + ti_t) * nblk + (b0 + bk)];
            uint2 qv = reinterpret_cast<const uint2*>(xb.q)[xq_lane];
            uint32_t* xdst = &sm_xq[ti_t][bk * 8 + xq_lane * 2];
            xdst[0] = qv.x;
            xdst[1] = qv.y;
            if (xq_lane == 0) sm_xd[ti_t][bk] = xb.d;
        }
        __syncthreads();

        if (tile_k + 1 < full_tiles) {
            int bn = b0 + 8;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                int rr = p * 4 + row_sub;
                int r = w_r0 + rr;
                int rc = (r < n) ? r : (n - 1);
                const uint4* wq4 = reinterpret_cast<const uint4*>(W + (size_t)rc * rbytes);
                w_pre[p] = wq4[bn + col_u4];
            }
            if (lane < 16) {
                int r = w_r0 + lane;
                int rc = (r < n) ? r : (n - 1);
                d_pre = *reinterpret_cast<const uint4*>(W + (size_t)rc * rbytes + (size_t)nblk * 16u + (size_t)bn * 2u);
            }
        }

#pragma unroll
        for (int bk = 0; bk < 8; ++bk) {
            uint32_t u0 = sm_wq[wid * 16 + gid][bk * 4 + tid4];
            uint32_t u1 = sm_wq[wid * 16 + gid + 8][bk * 4 + tid4];
            uint32_t a0 = cu_q4_lo_to_s8x4(u0);
            uint32_t a1 = cu_q4_lo_to_s8x4(u1);
            uint32_t a2 = cu_q4_hi_to_s8x4(u0);
            uint32_t a3 = cu_q4_hi_to_s8x4(u1);
            float dw0 = __half2float(sm_wd[wid * 16 + gid][bk]);
            float dw1 = __half2float(sm_wd[wid * 16 + gid + 8][bk]);
#pragma unroll
            for (int ti = 0; ti < NT; ++ti) {
                int tb = ti * 8;
                if (tb < nt_toks) {
                    int tl = tb + gid;
                    if (tl >= nt_toks) tl = nt_toks - 1;
                    uint32_t b0_r = sm_xq[tl][bk * 8 + tid4];
                    uint32_t b1_r = sm_xq[tl][bk * 8 + tid4 + 4];
                    int c0_l = tb + tid4 * 2;
                    if (c0_l >= nt_toks) c0_l = nt_toks - 1;
                    int c1_l = tb + tid4 * 2 + 1;
                    if (c1_l >= nt_toks) c1_l = nt_toks - 1;
                    float xd0 = sm_xd[c0_l][bk];
                    float xd1 = sm_xd[c1_l][bk];
                    int32_t c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0_r), "r"(b1_r),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    acc0[ti] = fmaf((float)c0, dw0 * xd0, acc0[ti]);
                    acc1[ti] = fmaf((float)c1, dw0 * xd1, acc1[ti]);
                    acc2[ti] = fmaf((float)c2, dw1 * xd0, acc2[ti]);
                    acc3[ti] = fmaf((float)c3, dw1 * xd1, acc3[ti]);
                }
            }
        }
        __syncthreads();
    }

    int b0 = full_tiles << 3;
    int nb = nblk - b0;
    if (nb > 0) {
        int n_u32 = nb * 4;
        for (int rr = 0; rr < 16; ++rr) {
            int r = w_r0 + rr;
            int rc = (r < n) ? r : (n - 1);
            const uint8_t* wr = W + (size_t)rc * rbytes;
            const uint32_t* wq = reinterpret_cast<const uint32_t*>(wr) + (size_t)b0 * 4u;
            if (lane < n_u32) sm_wq[wid * 16 + rr][lane] = wq[lane];
            if (lane < nb) {
                const half* wd = reinterpret_cast<const half*>(wr + (size_t)nblk * 16u);
                sm_wd[wid * 16 + rr][lane] = wd[b0 + lane];
            }
        }
        int total_x = nt_toks * nb;
        int xj = tid & 7;
        for (int xi = tid >> 3; xi < total_x; xi += 16) {
            int ti_t = xi / nb;
            int bk = xi - ti_t * nb;
            const q8_1_blk_ops& xb = Xq[(size_t)(t0 + ti_t) * nblk + (b0 + bk)];
            sm_xq[ti_t][bk * 8 + xj] = (uint32_t)xb.q[xj];
            if (xj == 0) sm_xd[ti_t][bk] = xb.d;
        }
        __syncthreads();
        for (int bk = 0; bk < nb; ++bk) {
            uint32_t u0 = sm_wq[wid * 16 + gid][bk * 4 + tid4];
            uint32_t u1 = sm_wq[wid * 16 + gid + 8][bk * 4 + tid4];
            uint32_t a0 = cu_q4_lo_to_s8x4(u0);
            uint32_t a1 = cu_q4_lo_to_s8x4(u1);
            uint32_t a2 = cu_q4_hi_to_s8x4(u0);
            uint32_t a3 = cu_q4_hi_to_s8x4(u1);
            float dw0 = __half2float(sm_wd[wid * 16 + gid][bk]);
            float dw1 = __half2float(sm_wd[wid * 16 + gid + 8][bk]);
#pragma unroll
            for (int ti = 0; ti < NT; ++ti) {
                int tb = ti * 8;
                if (tb < nt_toks) {
                    int tl = tb + gid;
                    if (tl >= nt_toks) tl = nt_toks - 1;
                    uint32_t b0_r = sm_xq[tl][bk * 8 + tid4];
                    uint32_t b1_r = sm_xq[tl][bk * 8 + tid4 + 4];
                    int c0_l = tb + tid4 * 2;
                    if (c0_l >= nt_toks) c0_l = nt_toks - 1;
                    int c1_l = tb + tid4 * 2 + 1;
                    if (c1_l >= nt_toks) c1_l = nt_toks - 1;
                    float xd0 = sm_xd[c0_l][bk];
                    float xd1 = sm_xd[c1_l][bk];
                    int32_t c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0_r), "r"(b1_r),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    acc0[ti] = fmaf((float)c0, dw0 * xd0, acc0[ti]);
                    acc1[ti] = fmaf((float)c1, dw0 * xd1, acc1[ti]);
                    acc2[ti] = fmaf((float)c2, dw1 * xd0, acc2[ti]);
                    acc3[ti] = fmaf((float)c3, dw1 * xd1, acc3[ti]);
                }
            }
        }
        __syncthreads();
    }

    int r0 = w_r0 + gid;
    int r1 = r0 + 8;
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        int tb = t0 + ti * 8;
        int c0_t = tb + tid4 * 2;
        int c1_t = c0_t + 1;
        if (r0 < n) {
            if (c0_t < B) Y[(size_t)c0_t * n + r0] = acc0[ti];
            if (c1_t < B) Y[(size_t)c1_t * n + r0] = acc1[ti];
        }
        if (r1 < n) {
            if (c0_t < B) Y[(size_t)c0_t * n + r1] = acc2[ti];
            if (c1_t < B) Y[(size_t)c1_t * n + r1] = acc3[ti];
        }
    }
#endif
}

template <int NT>
__global__ void cu_gemm_q8_0_mma_k(
    const uint8_t* __restrict__ W, const q8_1_blk_ops* __restrict__ Xq, float* __restrict__ Y,
    int n, int k, int B)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_blk = blockIdx.x * 64;
    int t0 = blockIdx.y * (NT * 8);
    if (r_blk >= n || t0 >= B) return;
    int nt_toks = B - t0;
    if (nt_toks > NT * 8) nt_toks = NT * 8;
    int nblk = k >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    int w_r0 = r_blk + wid * 16;

    __shared__ uint16_t sm_w16[64][70];
    __shared__ uint32_t sm_xq[NT * 8][33];
    __shared__ float sm_xd[NT * 8][5];

    float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        acc0[ti] = 0.0f;
        acc1[ti] = 0.0f;
        acc2[ti] = 0.0f;
        acc3[ti] = 0.0f;
    }

    for (int b0 = 0; b0 < nblk; b0 += 4) {
        int nb = nblk - b0;
        if (nb > 4) nb = 4;
        int n16 = nb * 17;
        for (int rr = 0; rr < 16; ++rr) {
            int r = w_r0 + rr;
            int rc = (r < n) ? r : (n - 1);
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(W + (size_t)rc * rbytes + (size_t)b0 * 34u);
            for (int p = lane; p < n16; p += 32) {
                sm_w16[wid * 16 + rr][p] = wp[p];
            }
        }
        int total_x = nt_toks * nb;
        int xq_lane = tid & 3;
        for (int xi = tid >> 2; xi < total_x; xi += 32) {
            int ti_t = (nb == 4) ? (xi >> 2) : (xi / nb);
            int bk = (nb == 4) ? (xi & 3) : (xi - ti_t * nb);
            const q8_1_blk_ops& xb = Xq[(size_t)(t0 + ti_t) * nblk + (b0 + bk)];
            uint2 qv = reinterpret_cast<const uint2*>(xb.q)[xq_lane];
            uint32_t* xdst = &sm_xq[ti_t][bk * 8 + xq_lane * 2];
            xdst[0] = qv.x;
            xdst[1] = qv.y;
            if (xq_lane == 0) sm_xd[ti_t][bk] = xb.d;
        }
        __syncthreads();

        for (int bk = 0; bk < nb; ++bk) {
            const uint16_t* h0 = sm_w16[wid * 16 + gid] + bk * 17;
            const uint16_t* h1 = sm_w16[wid * 16 + gid + 8] + bk * 17;
            float dw0 = __half2float(*reinterpret_cast<const half*>(h0));
            float dw1 = __half2float(*reinterpret_cast<const half*>(h1));
            const uint16_t* q0 = h0 + 1;
            const uint16_t* q1 = h1 + 1;
            uint32_t a0 = (uint32_t)q0[tid4 * 2] | ((uint32_t)q0[tid4 * 2 + 1] << 16);
            uint32_t a1 = (uint32_t)q1[tid4 * 2] | ((uint32_t)q1[tid4 * 2 + 1] << 16);
            uint32_t a2 = (uint32_t)q0[8 + tid4 * 2] | ((uint32_t)q0[8 + tid4 * 2 + 1] << 16);
            uint32_t a3 = (uint32_t)q1[8 + tid4 * 2] | ((uint32_t)q1[8 + tid4 * 2 + 1] << 16);
#pragma unroll
            for (int ti = 0; ti < NT; ++ti) {
                int tb = ti * 8;
                if (tb < nt_toks) {
                    int tl = tb + gid;
                    if (tl >= nt_toks) tl = nt_toks - 1;
                    uint32_t b0_r = sm_xq[tl][bk * 8 + tid4];
                    uint32_t b1_r = sm_xq[tl][bk * 8 + tid4 + 4];
                    int c0_l = tb + tid4 * 2;
                    if (c0_l >= nt_toks) c0_l = nt_toks - 1;
                    int c1_l = tb + tid4 * 2 + 1;
                    if (c1_l >= nt_toks) c1_l = nt_toks - 1;
                    float xd0 = sm_xd[c0_l][bk];
                    float xd1 = sm_xd[c1_l][bk];
                    int32_t c0, c1, c2, c3;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(b0_r), "r"(b1_r),
                          "r"(0), "r"(0), "r"(0), "r"(0));
                    acc0[ti] = fmaf((float)c0, dw0 * xd0, acc0[ti]);
                    acc1[ti] = fmaf((float)c1, dw0 * xd1, acc1[ti]);
                    acc2[ti] = fmaf((float)c2, dw1 * xd0, acc2[ti]);
                    acc3[ti] = fmaf((float)c3, dw1 * xd1, acc3[ti]);
                }
            }
        }
        __syncthreads();
    }

    int r0 = w_r0 + gid;
    int r1 = r0 + 8;
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        int tb = t0 + ti * 8;
        int c0_t = tb + tid4 * 2;
        int c1_t = c0_t + 1;
        if (r0 < n) {
            if (c0_t < B) Y[(size_t)c0_t * n + r0] = acc0[ti];
            if (c1_t < B) Y[(size_t)c1_t * n + r0] = acc1[ti];
        }
        if (r1 < n) {
            if (c0_t < B) Y[(size_t)c0_t * n + r1] = acc2[ti];
            if (c1_t < B) Y[(size_t)c1_t * n + r1] = acc3[ti];
        }
    }
#endif
}

template <int TB>
__global__ void cu_gemm_q4_0_dp4a_tile_k(
    const uint8_t* __restrict__ W, const q8_1_blk_ops* __restrict__ Xq, float* __restrict__ Y,
    int n, int k, int B)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    int t0 = blockIdx.y * TB;
    if (row >= n || t0 >= B) return;
    int nt = B - t0;
    if (nt > TB) nt = TB;
    int nblk = k >> 5;
    size_t rbytes = cu_q4_soa_row_bytes(nblk);
    const uint8_t* wr = W + (size_t)row * rbytes;
    const uint4* wq4 = reinterpret_cast<const uint4*>(wr);
    const half* wd = reinterpret_cast<const half*>(wr + (size_t)nblk * 16u);
    float sum[TB];
#pragma unroll
    for (int ti = 0; ti < TB; ++ti) sum[ti] = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        uint4 u = wq4[b];
        float dw = __half2float(wd[b]);
        int lo0 = (int)(u.x & 0x0f0f0f0fu);
        int lo1 = (int)(u.y & 0x0f0f0f0fu);
        int lo2 = (int)(u.z & 0x0f0f0f0fu);
        int lo3 = (int)(u.w & 0x0f0f0f0fu);
        int hi0 = (int)((u.x >> 4) & 0x0f0f0f0fu);
        int hi1 = (int)((u.y >> 4) & 0x0f0f0f0fu);
        int hi2 = (int)((u.z >> 4) & 0x0f0f0f0fu);
        int hi3 = (int)((u.w >> 4) & 0x0f0f0f0fu);
#pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            if (ti < nt) {
                const q8_1_blk_ops& xb = Xq[(size_t)(t0 + ti) * nblk + b];
                int acc = 0;
                acc = __dp4a(lo0, xb.q[0], acc);
                acc = __dp4a(lo1, xb.q[1], acc);
                acc = __dp4a(lo2, xb.q[2], acc);
                acc = __dp4a(lo3, xb.q[3], acc);
                acc = __dp4a(hi0, xb.q[4], acc);
                acc = __dp4a(hi1, xb.q[5], acc);
                acc = __dp4a(hi2, xb.q[6], acc);
                acc = __dp4a(hi3, xb.q[7], acc);
                sum[ti] = fmaf(dw * xb.d, (float)(acc - 8 * xb.s), sum[ti]);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        if (ti < nt) {
            float v = ops_warp_sum(sum[ti]);
            if (lane == 0) Y[(size_t)(t0 + ti) * n + row] = v;
        }
    }
}

template <int TB>
__global__ void cu_gemm_q8_0_dp4a_tile_k(
    const uint8_t* __restrict__ W, const q8_1_blk_ops* __restrict__ Xq, float* __restrict__ Y,
    int n, int k, int B)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    int t0 = blockIdx.y * TB;
    if (row >= n || t0 >= B) return;
    int nt = B - t0;
    if (nt > TB) nt = TB;
    int nblk = k >> 5;
    const uint8_t* wr = W + (size_t)row * nblk * 34u;
    float sum[TB];
#pragma unroll
    for (int ti = 0; ti < TB; ++ti) sum[ti] = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const uint16_t* h16 = reinterpret_cast<const uint16_t*>(wr + (size_t)b * 34u);
        float dw = __half2float(*reinterpret_cast<const half*>(h16));
        const uint16_t* q16 = h16 + 1;
        int32_t wv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            wv[j] = (int32_t)((uint32_t)q16[j * 2] | ((uint32_t)q16[j * 2 + 1] << 16));
        }
#pragma unroll
        for (int ti = 0; ti < TB; ++ti) {
            if (ti < nt) {
                const q8_1_blk_ops& xb = Xq[(size_t)(t0 + ti) * nblk + b];
                int acc = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc = __dp4a(wv[j], xb.q[j], acc);
                }
                sum[ti] = fmaf(dw * xb.d, (float)acc, sum[ti]);
            }
        }
    }
#pragma unroll
    for (int ti = 0; ti < TB; ++ti) {
        if (ti < nt) {
            float v = ops_warp_sum(sum[ti]);
            if (lane == 0) Y[(size_t)(t0 + ti) * n + row] = v;
        }
    }
}

extern "C" __global__ void cu_gemm_q4_0_dp4a_tile8_k(
    const uint8_t* __restrict__ W, const q8_1_blk_ops* __restrict__ Xq, float* __restrict__ Y,
    int n, int k, int B)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    int t0 = blockIdx.y * 8;
    if (row >= n || t0 >= B) return;
    int nt = B - t0;
    if (nt > 8) nt = 8;
    int nblk = k >> 5;
    size_t rbytes = cu_q4_soa_row_bytes(nblk);
    const uint8_t* wr = W + (size_t)row * rbytes;
    const uint4* wq4 = reinterpret_cast<const uint4*>(wr);
    const half* wd = reinterpret_cast<const half*>(wr + (size_t)nblk * 16u);
    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = lane; b < nblk; b += 32) {
        uint4 u = wq4[b];
        float dw = __half2float(wd[b]);
        int lo0 = (int)(u.x & 0x0f0f0f0fu);
        int lo1 = (int)(u.y & 0x0f0f0f0fu);
        int lo2 = (int)(u.z & 0x0f0f0f0fu);
        int lo3 = (int)(u.w & 0x0f0f0f0fu);
        int hi0 = (int)((u.x >> 4) & 0x0f0f0f0fu);
        int hi1 = (int)((u.y >> 4) & 0x0f0f0f0fu);
        int hi2 = (int)((u.z >> 4) & 0x0f0f0f0fu);
        int hi3 = (int)((u.w >> 4) & 0x0f0f0f0fu);
        for (int ti = 0; ti < nt; ++ti) {
            const q8_1_blk_ops& xb = Xq[(size_t)(t0 + ti) * nblk + b];
            int acc = 0;
            acc = __dp4a(lo0, xb.q[0], acc);
            acc = __dp4a(lo1, xb.q[1], acc);
            acc = __dp4a(lo2, xb.q[2], acc);
            acc = __dp4a(lo3, xb.q[3], acc);
            acc = __dp4a(hi0, xb.q[4], acc);
            acc = __dp4a(hi1, xb.q[5], acc);
            acc = __dp4a(hi2, xb.q[6], acc);
            acc = __dp4a(hi3, xb.q[7], acc);
            sum[ti] += dw * xb.d * (float)(acc - 8 * xb.s);
        }
    }
    for (int ti = 0; ti < nt; ++ti) {
        float v = ops_warp_sum(sum[ti]);
        if (lane == 0) Y[(size_t)(t0 + ti) * n + row] = v;
    }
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
    const uint4* wq4 = reinterpret_cast<const uint4*>(wr);
    const half* wd = reinterpret_cast<const half*>(wr + (size_t)nblk * 16u);
    const q8_1_blk_ops* xr = Xq + (size_t)t * nblk;
    float sum = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        sum += cu_dot_q4_u4_q8(wq4[b], __half2float(wd[b]), xr[b]);
    }
    sum = ops_warp_sum(sum);
    if (lane == 0) Y[(size_t)t * n + row] = sum;
}

static __device__ __forceinline__ float cu_dot_q8_0_q8_1(const uint8_t* bp, const q8_1_blk_ops& xb) {
    const uint16_t* h16 = reinterpret_cast<const uint16_t*>(bp);
    float dw = __half2float(*reinterpret_cast<const half*>(h16));
    const uint16_t* q16 = h16 + 1;
    int acc = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int32_t wv = (int32_t)((uint32_t)q16[j * 2] | ((uint32_t)q16[j * 2 + 1] << 16));
        acc = __dp4a(wv, xb.q[j], acc);
    }
    return dw * xb.d * (float)acc;
}

template <int B_TOK>
__global__ void cu_gemm_q4_0_dp4a_smallb_k(
    const uint8_t* __restrict__ W, const q8_1_blk_ops* __restrict__ Xq, float* __restrict__ Y,
    int n, int k)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r0 = blockIdx.x * 8 + wid * 2;
    int r1 = r0 + 1;
    if (r0 >= n) return;
    int r1c = (r1 < n) ? r1 : (n - 1);
    int nblk = k >> 5;
    size_t rbytes = cu_q4_soa_row_bytes(nblk);
    const uint8_t* wr0 = W + (size_t)r0 * rbytes;
    const uint4* wq0 = reinterpret_cast<const uint4*>(wr0);
    const half* wd0 = reinterpret_cast<const half*>(wr0 + (size_t)nblk * 16u);
    const uint8_t* wr1 = W + (size_t)r1c * rbytes;
    const uint4* wq1 = reinterpret_cast<const uint4*>(wr1);
    const half* wd1 = reinterpret_cast<const half*>(wr1 + (size_t)nblk * 16u);
    float s0[B_TOK];
    float s1[B_TOK];
#pragma unroll
    for (int ti = 0; ti < B_TOK; ++ti) {
        s0[ti] = 0.0f;
        s1[ti] = 0.0f;
    }
    for (int b = lane; b < nblk; b += 32) {
        uint4 u0 = wq0[b];
        float d0 = __half2float(wd0[b]);
        uint4 u1 = wq1[b];
        float d1 = __half2float(wd1[b]);
        int a0 = (int)(u0.x & 0x0f0f0f0fu), a1 = (int)(u0.y & 0x0f0f0f0fu);
        int a2 = (int)(u0.z & 0x0f0f0f0fu), a3 = (int)(u0.w & 0x0f0f0f0fu);
        int a4 = (int)((u0.x >> 4) & 0x0f0f0f0fu), a5 = (int)((u0.y >> 4) & 0x0f0f0f0fu);
        int a6 = (int)((u0.z >> 4) & 0x0f0f0f0fu), a7 = (int)((u0.w >> 4) & 0x0f0f0f0fu);
        int b0 = (int)(u1.x & 0x0f0f0f0fu), b1 = (int)(u1.y & 0x0f0f0f0fu);
        int b2 = (int)(u1.z & 0x0f0f0f0fu), b3 = (int)(u1.w & 0x0f0f0f0fu);
        int b4 = (int)((u1.x >> 4) & 0x0f0f0f0fu), b5 = (int)((u1.y >> 4) & 0x0f0f0f0fu);
        int b6 = (int)((u1.z >> 4) & 0x0f0f0f0fu), b7 = (int)((u1.w >> 4) & 0x0f0f0f0fu);
#pragma unroll
        for (int ti = 0; ti < B_TOK; ++ti) {
            const q8_1_blk_ops& xb = Xq[(size_t)ti * nblk + b];
            int c0 = 0, c1 = 0;
            c0 = __dp4a(a0, xb.q[0], c0); c1 = __dp4a(b0, xb.q[0], c1);
            c0 = __dp4a(a1, xb.q[1], c0); c1 = __dp4a(b1, xb.q[1], c1);
            c0 = __dp4a(a2, xb.q[2], c0); c1 = __dp4a(b2, xb.q[2], c1);
            c0 = __dp4a(a3, xb.q[3], c0); c1 = __dp4a(b3, xb.q[3], c1);
            c0 = __dp4a(a4, xb.q[4], c0); c1 = __dp4a(b4, xb.q[4], c1);
            c0 = __dp4a(a5, xb.q[5], c0); c1 = __dp4a(b5, xb.q[5], c1);
            c0 = __dp4a(a6, xb.q[6], c0); c1 = __dp4a(b6, xb.q[6], c1);
            c0 = __dp4a(a7, xb.q[7], c0); c1 = __dp4a(b7, xb.q[7], c1);
            int sub = 8 * xb.s;
            s0[ti] = fmaf(d0 * xb.d, (float)(c0 - sub), s0[ti]);
            s1[ti] = fmaf(d1 * xb.d, (float)(c1 - sub), s1[ti]);
        }
    }
#pragma unroll
    for (int ti = 0; ti < B_TOK; ++ti) {
        float v0 = ops_warp_sum(s0[ti]);
        float v1 = ops_warp_sum(s1[ti]);
        if (lane == 0) {
            Y[(size_t)ti * n + r0] = v0;
            if (r1 < n) Y[(size_t)ti * n + r1] = v1;
        }
    }
}

template <int B_TOK>
__global__ void cu_gemm_q8_0_dp4a_smallb_k(
    const uint8_t* __restrict__ W, const q8_1_blk_ops* __restrict__ Xq, float* __restrict__ Y,
    int n, int k)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= n) return;
    int nblk = k >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    const uint8_t* wr = W + (size_t)row * rbytes;
    float sum[B_TOK];
#pragma unroll
    for (int ti = 0; ti < B_TOK; ++ti) sum[ti] = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const uint16_t* h16 = reinterpret_cast<const uint16_t*>(wr + (size_t)b * 34u);
        float dw = __half2float(*reinterpret_cast<const half*>(h16));
        const uint16_t* q16 = h16 + 1;
        int32_t wv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            wv[j] = (int32_t)((uint32_t)q16[j * 2] | ((uint32_t)q16[j * 2 + 1] << 16));
        }
#pragma unroll
        for (int ti = 0; ti < B_TOK; ++ti) {
            const q8_1_blk_ops& xb = Xq[(size_t)ti * nblk + b];
            int acc = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = __dp4a(wv[j], xb.q[j], acc);
            }
            sum[ti] = fmaf(dw * xb.d, (float)acc, sum[ti]);
        }
    }
#pragma unroll
    for (int ti = 0; ti < B_TOK; ++ti) {
        float v = ops_warp_sum(sum[ti]);
        if (lane == 0) Y[(size_t)ti * n + row] = v;
    }
}

extern "C" __global__ void cu_gemm_q8_0_dp4a_b1_k(
    const uint8_t* __restrict__ W, const q8_1_blk_ops* __restrict__ Xq, float* __restrict__ Y,
    int n, int k)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r0 = blockIdx.x * 8 + wid * 2;
    int r1 = r0 + 1;
    if (r0 >= n) return;
    int r1c = (r1 < n) ? r1 : (n - 1);
    int nblk = k >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    const uint8_t* w0 = W + (size_t)r0 * rbytes;
    const uint8_t* w1 = W + (size_t)r1c * rbytes;
    float s0 = 0.0f;
    float s1 = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        const q8_1_blk_ops xb = Xq[b];
        s0 += cu_dot_q8_0_q8_1(w0 + (size_t)b * 34u, xb);
        s1 += cu_dot_q8_0_q8_1(w1 + (size_t)b * 34u, xb);
    }
    s0 = ops_warp_sum(s0);
    s1 = ops_warp_sum(s1);
    if (lane == 0) {
        Y[r0] = s0;
        if (r1 < n) Y[r1] = s1;
    }
}

extern "C" __global__ void cu_gemm_f32_small_k(
    const float* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int n, int k, int B)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    int t = blockIdx.y;
    if (row >= n || t >= B) return;
    const float* wr = W + (size_t)row * k;
    const float* xr = X + (size_t)t * k;
    float sum = 0.0f;
    if ((k & 3) == 0) {
        int k4 = k >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = lane; i < k4; i += 32) {
            float4 a = w4[i];
            float4 b = x4[i];
            sum = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, sum))));
        }
    } else {
        for (int i = lane; i < k; i += 32) sum = fmaf(wr[i], xr[i], sum);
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
        sum += cu_dot_q8_0_q8_1(wr + (size_t)b * 34u, xr[b]);
    }
    sum = ops_warp_sum(sum);
    if (lane == 0) Y[(size_t)t * n + row] = sum;
}

extern "C" __global__ void cu_gqa_decode_dpos_k(
    const float* __restrict__ Q,
    const half* __restrict__ K_cache,
    const half* __restrict__ V_cache,
    const int* __restrict__ d_pos,
    float* __restrict__ O,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap)
{
    int h = blockIdx.x;
    if (h >= n_head) return;
    int seq_len = d_pos[0] + 1;
    if (seq_len < 1) seq_len = 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    int kv_h = (h * n_head_kv) / n_head;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    float scale = rsqrtf((float)dh);
    int k_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const float* qh = Q + (size_t)h * dh;
    __shared__ float sq[256];
    for (int d = tid; d < dh; d += 128) sq[d] = qh[d] * scale;
    __syncthreads();
    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc[8];
    int d_per_lane = (dh + 31) >> 5;
    for (int i = 0; i < d_per_lane; ++i) acc[i] = 0.0f;
    for (int pos = k_start + wid; pos < seq_len; pos += 4) {
        size_t off = ((size_t)pos * n_head_kv + kv_h) * dh;
        const half* kp = K_cache + off;
        const half* vp = V_cache + off;
        float dot = 0.0f;
        for (int i = 0; i < d_per_lane; ++i) {
            int d = lane + i * 32;
            if (d < dh) dot = fmaf(sq[d], __half2float(kp[d]), dot);
        }
        dot = ops_warp_sum(dot);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        float d2 = dot * 1.4426950408889634f;
        if (d2 > m_w) {
            float eo = exp2f(m_w - d2);
            l_w = fmaf(l_w, eo, 1.0f);
            m_w = d2;
            for (int i = 0; i < d_per_lane; ++i) {
                int d = lane + i * 32;
                float vv = (d < dh) ? __half2float(vp[d]) : 0.0f;
                acc[i] = fmaf(acc[i], eo, vv);
            }
        } else {
            float ec = exp2f(d2 - m_w);
            l_w += ec;
            for (int i = 0; i < d_per_lane; ++i) {
                int d = lane + i * 32;
                float vv = (d < dh) ? __half2float(vp[d]) : 0.0f;
                acc[i] = fmaf(ec, vv, acc[i]);
            }
        }
    }
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4 * 256];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    for (int i = 0; i < d_per_lane; ++i) {
        int d = lane + i * 32;
        if (d < dh) sm_o[wid * 256 + d] = acc[i];
    }
    __syncthreads();
    if (tid < dh) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = exp2f(sm_m[0] - mg);
        float w1 = exp2f(sm_m[1] - mg);
        float w2 = exp2f(sm_m[2] - mg);
        float w3 = exp2f(sm_m[3] - mg);
        float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int d = tid; d < dh; d += 128) {
            float o = sm_o[0 * 256 + d] * w0 + sm_o[1 * 256 + d] * w1
                    + sm_o[2 * 256 + d] * w2 + sm_o[3 * 256 + d] * w3;
            O[(size_t)h * dh + d] = o * inv;
        }
    }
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
static constexpr size_t kMaxQ4F16Cache = 16ULL * 1024ULL * 1024ULL * 1024ULL;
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
static int8_t* g_cu_tmp_wi8 = nullptr;
static size_t g_cu_tmp_wi8_cap = 0;
static float* g_cu_tmp_sw = nullptr;
static size_t g_cu_tmp_sw_cap = 0;
static int8_t* g_cu_tmp_xi8 = nullptr;
static size_t g_cu_tmp_xi8_cap = 0;
static float* g_cu_tmp_sx = nullptr;
static size_t g_cu_tmp_sx_cap = 0;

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
    for (int b = tid; b < nblk; b += 256) amax = fmaxf(amax, fabsf(xr[b].d) * 127.0f);
    amax = ops_warp_max(amax);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 8) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, 4));
        g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, 2));
        g = fmaxf(g, __shfl_xor_sync(0xffffffffu, g, 1));
        if (lane == 0) {
            sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f;
            sx[t] = g * (1.0f / 127.0f);
        }
    }
    __syncthreads();
    float inv = sm[0];
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(Xi8 + (size_t)t * k);
    int tot4 = nblk * 8;
    for (int idx = tid; idx < tot4; idx += 256) {
        int b = idx >> 3;
        int sub = idx & 7;
        const q8_1_blk_ops& blk = xr[b];
        float ratio = blk.d * inv;
        uint32_t w = reinterpret_cast<const uint32_t*>(blk.q)[sub];
        int q0 = __float2int_rn(ratio * (float)(int8_t)(w & 0xffu));
        int q1 = __float2int_rn(ratio * (float)(int8_t)((w >> 8) & 0xffu));
        int q2 = __float2int_rn(ratio * (float)(int8_t)((w >> 16) & 0xffu));
        int q3 = __float2int_rn(ratio * (float)(int8_t)((w >> 24) & 0xffu));
        uint32_t o0 = (uint32_t)(uint8_t)(q0 > 127 ? 127 : (q0 < -127 ? -127 : q0));
        uint32_t o1 = (uint32_t)(uint8_t)(q1 > 127 ? 127 : (q1 < -127 ? -127 : q1));
        uint32_t o2 = (uint32_t)(uint8_t)(q2 > 127 ? 127 : (q2 < -127 ? -127 : q2));
        uint32_t o3 = (uint32_t)(uint8_t)(q3 > 127 ? 127 : (q3 < -127 ? -127 : q3));
        dst4[idx] = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
    }
}

extern "C" __global__ void cu_dequant_i32_to_f32_k(int32_t* __restrict__ C, const float* __restrict__ sw, const float* __restrict__ sx, float* __restrict__ Y, int n, int B) {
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

extern "C" __global__ void cu_dequant_q8_0_to_i8_k(const uint8_t* __restrict__ W, int8_t* __restrict__ Wi8, float* __restrict__ sw, int n, int k) {
    int r = blockIdx.x;
    if (r >= n) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nblk = k >> 5;
    const uint8_t* wr = W + (size_t)r * (size_t)nblk * 34u;
    float amax = 0.0f;
    for (int b = tid; b < nblk; b += 128) {
        const uint8_t* bp = wr + (size_t)b * 34u;
        uint16_t dh_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(*reinterpret_cast<const half*>(&dh_bits));
        int bm = 0;
        for (int j = 0; j < 32; ++j) {
            int v = (int)((int8_t)bp[2 + j]);
            int av = v < 0 ? -v : v;
            if (av > bm) bm = av;
        }
        amax = fmaxf(amax, fabsf(d) * (float)bm);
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
        const uint8_t* bp = wr + (size_t)b * 34u;
        uint16_t dh_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float sc = __half2float(*reinterpret_cast<const half*>(&dh_bits)) * inv;
        int8_t* db = dst + (size_t)b * 32u;
        for (int j = 0; j < 32; ++j) {
            int q = __float2int_rn(sc * (float)((int8_t)bp[2 + j]));
            db[j] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
        }
    }
}

static bool cu_is_integrated_gpu() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, dev) == cudaSuccess) cached = v ? 1 : 0;
        else cached = 0;
    }
    return cached != 0;
}

static size_t cu_i8_cache_limit(size_t tot_b) {
    size_t lim = tot_b / 4u;
    if (lim > (12ULL << 30)) lim = (12ULL << 30);
    if (lim < (4ULL << 30)) lim = (4ULL << 30);
    return lim;
}

static bool get_q8_as_i8(cudaStream_t s, const uint8_t* w, int n, int k, CuW8Entry& out, bool cache_only = false) {
    auto it = g_cu_q4_i8_cache.find(w);
    if (it != g_cu_q4_i8_cache.end()) {
        out = it->second;
        return true;
    }
    size_t w_bytes = (size_t)n * (size_t)k;
    size_t s_bytes = (size_t)n * sizeof(float);
    size_t free_b = 0, tot_b = 0;
    bool mem_ok = (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess);
    size_t cap = mem_ok ? cu_i8_cache_limit(tot_b) : (16ULL << 30);
    bool room_ok = cu_is_integrated_gpu() || !mem_ok || free_b >= w_bytes + s_bytes + (2048ULL << 20);
    if (g_cu_q4_i8_bytes + w_bytes + s_bytes <= cap && room_ok) {
        int8_t* wi8 = nullptr;
        float* sw = nullptr;
        if (cudaMalloc(&wi8, w_bytes) == cudaSuccess) {
            if (cudaMalloc(&sw, s_bytes) == cudaSuccess) {
                cu_dequant_q8_0_to_i8_k<<<n, 128, 0, s>>>(w, wi8, sw, n, k);
                out = CuW8Entry{wi8, sw};
                g_cu_q4_i8_cache[w] = out;
                g_cu_q4_i8_bytes += w_bytes + s_bytes;
                return true;
            }
            cudaFree(wi8);
        }
    }
    if (cache_only) return false;
    if (w_bytes > g_cu_tmp_wi8_cap) {
        if (g_cu_tmp_wi8) cudaFree(g_cu_tmp_wi8);
        if (cudaMalloc(&g_cu_tmp_wi8, w_bytes) != cudaSuccess) { g_cu_tmp_wi8 = nullptr; g_cu_tmp_wi8_cap = 0; return false; }
        g_cu_tmp_wi8_cap = w_bytes;
    }
    if ((size_t)n > g_cu_tmp_sw_cap) {
        if (g_cu_tmp_sw) cudaFree(g_cu_tmp_sw);
        if (cudaMalloc(&g_cu_tmp_sw, s_bytes) != cudaSuccess) { g_cu_tmp_sw = nullptr; g_cu_tmp_sw_cap = 0; return false; }
        g_cu_tmp_sw_cap = (size_t)n;
    }
    cu_dequant_q8_0_to_i8_k<<<n, 128, 0, s>>>(w, g_cu_tmp_wi8, g_cu_tmp_sw, n, k);
    out = CuW8Entry{g_cu_tmp_wi8, g_cu_tmp_sw};
    return true;
}

static bool get_q4_as_i8(cudaStream_t s, const uint8_t* w, int n, int k, CuW8Entry& out) {
    auto it = g_cu_q4_i8_cache.find(w);
    if (it != g_cu_q4_i8_cache.end()) {
        out = it->second;
        return true;
    }
    size_t w_bytes = (size_t)n * (size_t)k;
    size_t s_bytes = (size_t)n * sizeof(float);
    size_t free_b = 0, tot_b = 0;
    bool mem_ok = (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess);
    size_t cap = mem_ok ? cu_i8_cache_limit(tot_b) : (16ULL << 30);
    bool room_ok = cu_is_integrated_gpu() || !mem_ok || free_b >= w_bytes + s_bytes + (2048ULL << 20);
    if (g_cu_q4_i8_bytes + w_bytes + s_bytes <= cap && room_ok) {
        int8_t* wi8 = nullptr;
        float* sw = nullptr;
        if (cudaMalloc(&wi8, w_bytes) == cudaSuccess) {
            if (cudaMalloc(&sw, s_bytes) == cudaSuccess) {
                cu_dequant_q4_soa_to_i8_k<<<n, 128, 0, s>>>(w, wi8, sw, n, k);
                out = CuW8Entry{wi8, sw};
                g_cu_q4_i8_cache[w] = out;
                g_cu_q4_i8_bytes += w_bytes + s_bytes;
                return true;
            }
            cudaFree(wi8);
        }
    }
    if (w_bytes > g_cu_tmp_wi8_cap) {
        if (g_cu_tmp_wi8) cudaFree(g_cu_tmp_wi8);
        if (cudaMalloc(&g_cu_tmp_wi8, w_bytes) != cudaSuccess) { g_cu_tmp_wi8 = nullptr; g_cu_tmp_wi8_cap = 0; return false; }
        g_cu_tmp_wi8_cap = w_bytes;
    }
    if ((size_t)n > g_cu_tmp_sw_cap) {
        if (g_cu_tmp_sw) cudaFree(g_cu_tmp_sw);
        if (cudaMalloc(&g_cu_tmp_sw, s_bytes) != cudaSuccess) { g_cu_tmp_sw = nullptr; g_cu_tmp_sw_cap = 0; return false; }
        g_cu_tmp_sw_cap = (size_t)n;
    }
    cu_dequant_q4_soa_to_i8_k<<<n, 128, 0, s>>>(w, g_cu_tmp_wi8, g_cu_tmp_sw, n, k);
    out = CuW8Entry{g_cu_tmp_wi8, g_cu_tmp_sw};
    return true;
}

template <typename T>
static T* grow_typed(T*& ptr, size_t& cap, size_t need, size_t min_cap = 0) {
    if (need > cap) {
        size_t alloc = need > min_cap ? need : min_cap;
        if (ptr) cudaFree(ptr);
        cudaMalloc(&ptr, alloc * sizeof(T));
        cap = alloc;
    }
    return ptr;
}

static half* grow_h16(half*& ptr, size_t& cap, size_t need_elems, size_t min_cap = 0) {
    if (need_elems > cap) {
        size_t alloc = need_elems > min_cap ? need_elems : min_cap;
        if (ptr) cudaFree(ptr);
        cudaMalloc(&ptr, alloc * sizeof(half));
        cap = alloc;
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
    size_t free_b = 0, tot_b = 0;
    if ((cu_is_integrated_gpu() || cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b >= bytes + (512ULL << 20)) && g_cu_q4_f16_bytes + bytes <= kMaxQ4F16Cache) {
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
static const void* g_cu_xi8_tag = nullptr; static int g_cu_xi8_k = 0; static int g_cu_xi8_b = 0; static int g_cu_flux_mode = 0;
static const void* g_cu_i32_tag = nullptr; static const float* g_cu_i32_sw = nullptr; static const float* g_cu_i32_sx = nullptr;
static const void* g_cu_hc_norm_f16 = nullptr; static int g_cu_hc_norm_mode = 0;
static int8_t* g_cu_hc_lr_xi8 = nullptr; static size_t g_cu_hc_lr_xi8_cap = 0;
static float* g_cu_hc_lr_sx = nullptr; static size_t g_cu_hc_lr_sx_cap = 0;
extern "C" void rad_cu_set_hc_norm_f16(const void* p) { g_cu_hc_norm_f16 = p; g_cu_hc_norm_mode = p ? 1 : 0; }
extern "C" void rad_cu_set_hc_norm_i8(const void* p) { g_cu_hc_norm_f16 = p; g_cu_hc_norm_mode = p ? 2 : 0; }
extern "C" int rad_cu_consume_hc_norm_f16(const void* p) { if (g_cu_hc_norm_f16 != nullptr && g_cu_hc_norm_f16 == p) { int m = g_cu_hc_norm_mode; g_cu_hc_norm_f16 = nullptr; g_cu_hc_norm_mode = 0; return m; } return 0; }

extern "C" void rad_cu_set_flux_mode(int v) { g_cu_flux_mode = v; if (v == 0) g_cu_i32_tag = nullptr; }
extern "C" int rad_cu_alloc_xi8(const void* xq, int k, int b, int8_t** out_xi8, float** out_sx) {
    *out_xi8 = grow_typed(g_cu_tmp_xi8, g_cu_tmp_xi8_cap, (size_t)b * k, 4096ULL * 8192ULL);
    *out_sx = grow_typed(g_cu_tmp_sx, g_cu_tmp_sx_cap, (size_t)b, 4096ULL);
    g_cu_xi8_tag = xq; g_cu_xi8_k = k; g_cu_xi8_b = b; return 1;
}
extern "C" int rad_cu_consume_i32_tag(const void* ptr, const float** out_sw, const float** out_sx) {
    if (g_cu_i32_tag != nullptr && g_cu_i32_tag == ptr) { *out_sw = g_cu_i32_sw; *out_sx = g_cu_i32_sx; g_cu_i32_tag = nullptr; return 1; }
    return 0;
}
extern "C" void rad_cuda_mxfp8_invalidate_x(const void* xq); extern "C" void rad_cuda_mxfp8_clear_cache(); extern "C" int rad_cuda_try_gemm_q8_mxfp8(void* s_v, const uint8_t* w, const void* xq, float* y, int n, int k, int b, int is_q8); extern "C" int rad_cuda_try_quantize_f32_to_mxfp8(void* s_v, const float* x, void* y_tag, int k, int b); extern "C" const float* rad_cuda_mxfp8_take_lazy_f32(const void* xq, int k, int b); extern "C" int rad_cuda_mxfp8_prepare_x8(void*, const void*, const float*, int, int, uint8_t**, uint8_t**, int*); extern "C" int rad_cuda_mxfp8_small_active(); extern "C" int rad_cu_get_mx_x8_for_f32(const float* x, int k, int b, const uint8_t** out_x8, const uint8_t** out_sx8, int* out_ksf);
extern "C" void rad_cu_bf16_allow(const void* ptr); extern "C" int rad_cu_bf16_consume(const void* ptr); extern "C" int rad_cu_bf16_no_delta(); extern "C" int rad_cu_bf16_suppressed();
extern "C" void rad_cu_moe_slots_allow(const void* dst); extern "C" const void* rad_cu_moe_slots_consume(const void* dst, int* topk_out); extern "C" void rad_llm_moe_overlap_sync(void* s_v);
extern "C" void* rad_cu_get_hc_streams_bf16(const float* streams);
extern "C" int rad_cuda_hc_inject_norm_fast2048_off(void* s_v, float* streams, void* streams_bf16, const void* delta, int delta_bf16, const float* inject_g, const float* w_norm, void* norm_f16, int8_t* xi8_out, float* sx_out, int b_cnt, int tok_off, float eps);
extern "C" int rad_cuda_shared_gate_hc_inject_norm_fast2048_off(void* s_v, const float* norm_in, const uint8_t* n_mx8, const uint8_t* n_mxsf, int n_ksf_pad, const float* gate_w, const void* sh_out, int sh_bf16, const float* moe_accum, const void* slots_f16, int topk, float* streams, void* streams_bf16, const float* inject_g, const float* w_next, void* next_norm_f16, int8_t* xi8_out, float* sx_out, int b_cnt, int tok_off, float eps);
extern "C" void rad_cu_invalidate_xi8(const void* xq) { if (xq == nullptr || xq == g_cu_xi8_tag) g_cu_xi8_tag = nullptr; rad_cuda_mxfp8_invalidate_x(xq); }

extern "C" void rad_cu_vae_i8_cache_clear();
extern "C" int rad_cu_f32_to_i8_row_launch(void* s_v, const float* x, int8_t* xi8, float* sx, int k, int b);
extern "C" int rad_cuda_gemm_i8_scaled(void* s_v, const int8_t* W, const float* sw, const int8_t* X, const float* sx, float* Y, int n, int k, int b);
extern "C" int rad_cuda_gemm_i8_smallb(void* s_v, const int8_t* W, const float* sw, const void* xq, float* Y, int n, int k, int b);
extern "C" int rad_cuda_hc_up_collapse_i8(void* s_v, const int8_t* W, const float* sw, const int8_t* X, const float* sx, const float* norm_buf, const float* norm_sx, float* dst, void* q8_out, uint8_t* mx_x8, uint8_t* mx_sx8, int k_sf_pad, int n_embd, int low_rank, int b, int write_q8, int norm_is_f16);

extern "C" int rad_cu_prepare_xi8_from_q8(void* s_v, const void* xq, int k, int b, const int8_t** out_x, const float** out_sx) {
    cudaStream_t s = (cudaStream_t)s_v; cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool cap = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    if (cap && (g_cu_tmp_xi8_cap < (size_t)b * k || g_cu_tmp_sx_cap < (size_t)b)) return 0;
    int8_t* xi8 = grow_typed(g_cu_tmp_xi8, g_cu_tmp_xi8_cap, (size_t)b * k, 4096ULL * 8192ULL); float* sx = grow_typed(g_cu_tmp_sx, g_cu_tmp_sx_cap, (size_t)b, 4096ULL);
    if (!xi8 || !sx) return 0;
    if (g_cu_xi8_tag != xq || g_cu_xi8_k != k || g_cu_xi8_b != b) { cu_q8_1_to_i8_row_k<<<b, 256, 0, s>>>(reinterpret_cast<const q8_1_blk_ops*>(xq), xi8, sx, k, b); g_cu_xi8_tag = xq; g_cu_xi8_k = k; g_cu_xi8_b = b; }
    *out_x = xi8; *out_sx = sx; return 1; }
extern "C" int rad_cu_get_q8_i8_cached(void* s_v, const uint8_t* w, int n, int k, const int8_t** out_w, const float** out_sw) {
    if ((k & 31) != 0 || (size_t)n * (size_t)k > (64ULL << 20)) return 0;
    auto it = g_cu_q4_i8_cache.find(w);
    if (it != g_cu_q4_i8_cache.end()) { *out_w = it->second.w; *out_sw = it->second.sw; return 1; }
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return 0;
    CuW8Entry we;
    if (get_q8_as_i8(s, w, n, k, we, true)) { *out_w = we.w; *out_sw = we.sw; return 1; }
    return 0;
}

extern "C" int rad_cuda_try_hc_up_collapse_prefill(
    void* s_v, const uint8_t* w_up, int is_q8, const void* xq,
    const float* norm_buf, float* dst, void* q8_out,
    int n_embd, int low_rank, int hc_mult, int b, int write_q8)
{
    if (hc_mult != 4 || b < 17 || (n_embd & 63) != 0 || (low_rank & 63) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool capturing = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    if (capturing) {
        if (g_cu_q4_i8_cache.find(w_up) == g_cu_q4_i8_cache.end() ||
            g_cu_hc_lr_xi8_cap < (size_t)b * low_rank || g_cu_hc_lr_sx_cap < (size_t)b) return 1;
    }
    CuW8Entry we;
    bool ok = is_q8 ? get_q8_as_i8(s, w_up, n_embd * 4, low_rank, we)
                    : get_q4_as_i8(s, w_up, n_embd * 4, low_rank, we);
    if (!ok) return 1;
    int8_t* xi8 = grow_typed(g_cu_hc_lr_xi8, g_cu_hc_lr_xi8_cap, (size_t)b * low_rank, 4096ULL * 256ULL);
    float* sx = grow_typed(g_cu_hc_lr_sx, g_cu_hc_lr_sx_cap, (size_t)b, 4096ULL);
    cu_q8_1_to_i8_row_k<<<b, 256, 0, s>>>(reinterpret_cast<const q8_1_blk_ops*>(xq), xi8, sx, low_rank, b);
    int norm_f16 = rad_cu_consume_hc_norm_f16(norm_buf);
    const float* nb_arg = (norm_f16 == 2 && g_cu_tmp_xi8 && g_cu_tmp_sx) ? reinterpret_cast<const float*>(g_cu_tmp_xi8) : norm_buf;
    const float* nsx_arg = (norm_f16 == 2 && g_cu_tmp_xi8 && g_cu_tmp_sx) ? g_cu_tmp_sx : nullptr;
    g_cu_xi8_tag = nullptr; rad_cuda_mxfp8_invalidate_x(nullptr);
    uint8_t* mx_x8 = nullptr; uint8_t* mx_sx8 = nullptr; int mx_ksf = 0;
    if (write_q8 && q8_out != nullptr && g_cu_flux_mode == 0 && b >= 128 && !rad_cu_bf16_suppressed()) (void)rad_cuda_mxfp8_prepare_x8(s_v, q8_out, dst, n_embd, b, &mx_x8, &mx_sx8, &mx_ksf);
    float* dst_arg = (write_q8 == 2 && mx_x8 != nullptr && rad_cuda_mxfp8_small_active()) ? nullptr : dst;
    return rad_cuda_hc_up_collapse_i8(s_v, we.w, we.sw, xi8, sx, nb_arg, nsx_arg, dst_arg, q8_out, mx_x8, mx_sx8, mx_ksf, n_embd, low_rank, b, write_q8 ? 1 : 0, norm_f16);
}

static int32_t* g_cu_hc_ring_i32 = nullptr;
static size_t g_cu_hc_ring_i32_cap = 0;

static __global__ void cu_hc_i32_scale_silu_inject_i8_k(
    const int32_t* __restrict__ low_i32, const float* __restrict__ sw, const float* __restrict__ sx,
    float* __restrict__ inject_g, int8_t* __restrict__ out_i8, float* __restrict__ out_sx,
    int low_stride, int low_rank, int b_cnt)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x;
    float sxt = sx[t] * 0.25f;
    const int32_t* inp = low_i32 + (size_t)t * (size_t)low_stride;
    __shared__ float sm_v[1024];
    __shared__ float sm_m[8];
    float am = 0.0f;
    for (int i = tid; i < low_rank; i += 256) {
        float v = (float)inp[i] * sw[i] * sxt;
        v = v / (1.0f + __expf(-v));
        sm_v[i] = v;
        am = fmaxf(am, fabsf(v));
    }
    if (inject_g != nullptr && tid < 4) {
        float d = (float)inp[low_rank + tid] * sw[low_rank + tid] * sxt;
        inject_g[(size_t)t * 4u + (size_t)tid] = 2.0f / (1.0f + __expf(-d));
    }
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((tid & 31) == 0) sm_m[tid >> 5] = am;
    __syncthreads();
    if (tid < 8) {
        float m = sm_m[tid];
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffu, m, o));
        sm_m[tid] = m;
    }
    __syncthreads();
    float gm = sm_m[0];
    float inv_q = (gm > 1e-8f) ? (127.0f / gm) : 0.0f;
    if (tid == 0) out_sx[t] = gm * (1.0f / 127.0f);
    int8_t* dst = out_i8 + (size_t)t * (size_t)low_rank;
    for (int i = tid; i < low_rank; i += 256) {
        float q = fminf(fmaxf(sm_v[i] * inv_q, -127.0f), 127.0f);
        dst[i] = (int8_t)__float2int_rn(q);
    }
}

extern "C" int rad_cuda_hc_ring_prefill_mxfp8(
    void* s_v, int is_shared_moe,
    const float* norm_in, const float* gate_w, const void* delta_or_sh, int d_bf,
    const float* moe_accum, const void* slots_f16, int topk,
    float* streams, void* sb16, float* inject_g, const float* w_norm,
    const uint8_t* w_down, int down_is_q8, int down_n_out, int low_rank,
    const uint8_t* w_up, int up_is_q8,
    float* dst, uint8_t* mx_x8, uint8_t* mx_sx8, int mx_ksf,
    int b, int tile, float eps, int no_f32);

extern "C" int rad_llm_hc_ring_prefill(
    void* s_v, int is_shared_moe,
    const float* norm_in, const float* gate_w, const float* delta_or_sh, const float* moe_accum,
    float* streams, float* inject_g, const float* w_norm,
    const uint8_t* w_down, int down_is_q8, int down_n_out, int low_rank,
    const uint8_t* w_up, int up_is_q8,
    float* dst, void* q8_out, int n_embd, int hc_mult, int b, float eps, int skip_f32_dst)
{
    static int ring_tile = -1;
    if (ring_tile < 0) {
        const char* ev = getenv("RAD_HC_RING_TILE");
        int v = (ev && ev[0]) ? atoi(ev) : 1536;
        if (v <= 0) ring_tile = 0;
        else ring_tile = (v < 128) ? 128 : ((v + 64) & ~127);
    }
    if (ring_tile <= 0 || b < 1024 || n_embd != 2048 || hc_mult != 4 || (low_rank & 63) != 0 || low_rank > 1024 || (down_n_out & 3) != 0 || down_n_out < low_rank + 4 || q8_out == nullptr || g_cu_flux_mode != 0) {
        return 1;
    }
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone) return 1;
    uint8_t* mx_x8 = nullptr; uint8_t* mx_sx8 = nullptr; int mx_ksf = 0;
    if (rad_cuda_mxfp8_prepare_x8(s_v, q8_out, dst, n_embd, b, &mx_x8, &mx_sx8, &mx_ksf) == 0 || !mx_x8 || !mx_sx8) {
        return 1;
    }
    int d_bf = 0, topk = 0; const void* sl = nullptr;
    if (is_shared_moe) {
        rad_llm_moe_overlap_sync(s_v);
        d_bf = rad_cu_bf16_consume(delta_or_sh);
        sl = rad_cu_moe_slots_consume(moe_accum, &topk);
        if (!rad_cu_bf16_no_delta()) rad_cu_bf16_allow(delta_or_sh);
        rad_cu_moe_slots_allow(moe_accum);
    } else {
        d_bf = rad_cu_bf16_consume(delta_or_sh);
        if (!rad_cu_bf16_no_delta()) rad_cu_bf16_allow(delta_or_sh);
    }
    void* sb16 = rad_cu_get_hc_streams_bf16(streams);
    g_cu_xi8_tag = nullptr;
    bool no_f32 = (skip_f32_dst != 0 && rad_cuda_mxfp8_small_active() != 0);
    int tile = (ring_tile < b) ? ring_tile : b;
    if (rad_cuda_hc_ring_prefill_mxfp8(
            s_v, is_shared_moe, norm_in, gate_w, delta_or_sh, d_bf, moe_accum, sl, topk,
            streams, sb16, inject_g, w_norm, w_down, down_is_q8, down_n_out, low_rank,
            w_up, up_is_q8, dst, mx_x8, mx_sx8, mx_ksf, b, tile, eps, no_f32 ? 1 : 0) == 0) {
        return 0;
    }
    CuW8Entry wd, wu;
    bool ok_d = down_is_q8 ? get_q8_as_i8(s, w_down, down_n_out, 8192, wd) : get_q4_as_i8(s, w_down, down_n_out, 8192, wd);
    bool ok_u = up_is_q8 ? get_q8_as_i8(s, w_up, 8192, low_rank, wu) : get_q4_as_i8(s, w_up, 8192, low_rank, wu);
    if (!ok_d || !ok_u) return 1;
    int8_t* xi8 = grow_typed(g_cu_tmp_xi8, g_cu_tmp_xi8_cap, (size_t)tile * 8192u, 4096ULL * 8192ULL);
    float* sx = grow_typed(g_cu_tmp_sx, g_cu_tmp_sx_cap, (size_t)tile, 4096ULL);
    int32_t* yi32 = grow_typed(g_cu_hc_ring_i32, g_cu_hc_ring_i32_cap, (size_t)tile * (size_t)down_n_out, 1024ULL * 512ULL);
    int8_t* lr_xi8 = grow_typed(g_cu_hc_lr_xi8, g_cu_hc_lr_xi8_cap, (size_t)tile * (size_t)low_rank, 4096ULL * 256ULL);
    float* lr_sx = grow_typed(g_cu_hc_lr_sx, g_cu_hc_lr_sx_cap, (size_t)tile, 4096ULL);
    if (!xi8 || !sx || !yi32 || !lr_xi8 || !lr_sx) return 1;
    const uint8_t* n_mx8 = nullptr; const uint8_t* n_mxsf = nullptr; int n_ksf_pad = 0;
    if (is_shared_moe) {
        (void)rad_cu_get_mx_x8_for_f32(norm_in, 2048, b, &n_mx8, &n_mxsf, &n_ksf_pad);
    }
    cublasHandle_t h = rad_cuda_cublas_handle(s);
    int32_t alpha_i = 1, beta_i = 0;
    for (int off = 0; off < b; off += tile) {
        int cur = (b - off < tile) ? (b - off) : tile;
        if (is_shared_moe) {
            rad_cuda_shared_gate_hc_inject_norm_fast2048_off(
                s_v, norm_in, n_mx8, n_mxsf, n_ksf_pad, gate_w, delta_or_sh, d_bf,
                moe_accum, sl, topk, streams, sb16, inject_g, w_norm, nullptr, xi8, sx, cur, off, eps);
        } else {
            rad_cuda_hc_inject_norm_fast2048_off(
                s_v, streams, sb16, delta_or_sh, d_bf, inject_g, w_norm, nullptr, xi8, sx, cur, off, eps);
        }
        cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            down_n_out, cur, 8192,
            &alpha_i,
            wd.w, CUDA_R_8I, 8192,
            xi8, CUDA_R_8I, 8192,
            &beta_i,
            yi32, CUDA_R_32I, down_n_out,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        cu_hc_i32_scale_silu_inject_i8_k<<<cur, 256, 0, s>>>(
            yi32, wd.sw, sx, inject_g + (size_t)off * 4u, lr_xi8, lr_sx, down_n_out, low_rank, cur);
        float* dst_sl = no_f32 ? nullptr : (dst + (size_t)off * 2048u);
        uint8_t* mx_sl = mx_x8 + (size_t)off * 2048u;
        uint8_t* mxsf_sl = mx_sx8 + (size_t)(off >> 7) * (size_t)(mx_ksf >> 2) * 512u;
        rad_cuda_hc_up_collapse_i8(
            s_v, wu.w, wu.sw, lr_xi8, lr_sx, reinterpret_cast<const float*>(xi8), sx,
            dst_sl, q8_out, mx_sl, mxsf_sl, mx_ksf, 2048, low_rank, cur, 1, 2);
    }
    return 0;
}

int rad_quantize_q8_1(void* s_v, const float* x, void* y, int k, int b) {
    if (g_cu_flux_mode != 0 && b >= 64 && (k & 31) == 0) {
        int8_t* xi8 = nullptr; float* sx = nullptr;
        rad_cu_alloc_xi8(y, k, b, &xi8, &sx);
        return rad_cu_f32_to_i8_row_launch(s_v, x, xi8, sx, k, b);
    }
    rad_cu_invalidate_xi8(y);
    if (g_cu_flux_mode == 0 && b >= 128 && !rad_cu_bf16_suppressed() && rad_cuda_try_quantize_f32_to_mxfp8(s_v, x, y, k, b) == 0) return 0;
    int nblk = k >> 5; cu_quantize_q8_1_k<<<dim3((nblk + 3) / 4, b), dim3(128), 0, (cudaStream_t)s_v>>>(x, reinterpret_cast<q8_1_blk_ops*>(y), k); return 0;
}
int rad_quantize_q8_1_x3(void* s_v, const float* x0, const float* x1, const float* x2, void* y0, void* y1, void* y2, int k, int b) {
    rad_quantize_q8_1(s_v, x0, y0, k, b);
    rad_quantize_q8_1(s_v, x1, y1, k, b);
    rad_quantize_q8_1(s_v, x2, y2, k, b);
    return 0;
}
int rad_gemm_q4_0_wmma(void* s_v, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (b == 1) {
        cu_gemm_q4_0_dp4a_b1_k<<<dim3((n + 7) / 8), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k);
        return 0;
    }
    if (b >= 2 && b <= 8) {
        const q8_1_blk_ops* xqp = reinterpret_cast<const q8_1_blk_ops*>(xq);
        dim3 gr((n + 7) / 8);
        switch (b) {
            case 2: cu_gemm_q4_0_dp4a_smallb_k<2><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            case 3: cu_gemm_q4_0_dp4a_smallb_k<3><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            case 4: cu_gemm_q4_0_dp4a_smallb_k<4><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            case 5: cu_gemm_q4_0_dp4a_smallb_k<5><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            case 6: cu_gemm_q4_0_dp4a_smallb_k<6><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            case 7: cu_gemm_q4_0_dp4a_smallb_k<7><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            default: cu_gemm_q4_0_dp4a_smallb_k<8><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
        }
    }
    if (b >= 128 && g_cu_flux_mode == 0 && !rad_cu_bf16_suppressed() && !(g_cu_xi8_tag == xq && g_cu_xi8_k == k && g_cu_xi8_b == b) && rad_cuda_try_gemm_q8_mxfp8(s_v, w, xq, y, n, k, b, 0) == 0) return 0;
    if (const float* lf = rad_cuda_mxfp8_take_lazy_f32(xq, k, b)) cu_quantize_q8_1_k<<<dim3(((k >> 5) + 3) / 4, b), dim3(128), 0, s>>>(lf, reinterpret_cast<q8_1_blk_ops*>(const_cast<void*>(xq)), k);
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool capturing = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    bool cap_w8_ok = capturing && (b >= 64) && ((k & 31) == 0) && ((n & 3) == 0) && (g_cu_q4_i8_cache.find(w) != g_cu_q4_i8_cache.end()) && (g_cu_tmp_xi8_cap >= (size_t)b * k) && (g_cu_tmp_sx_cap >= (size_t)b);
    if (b < 64 || (capturing && !cap_w8_ok)) {
        if (b <= 8) {
            cu_gemm_q4_0_mma_k<1><<<dim3((n + 63) / 64, 1), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        } else if (b <= 16) {
            cu_gemm_q4_0_mma_k<2><<<dim3((n + 63) / 64, 1), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        } else if (b <= 24) {
            cu_gemm_q4_0_mma_k<3><<<dim3((n + 63) / 64, 1), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        } else if (b <= 32) {
            cu_gemm_q4_0_mma_k<4><<<dim3((n + 63) / 64, 1), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        } else if (b <= 40) { cu_gemm_q4_0_mma_k<5><<<dim3((n + 63) / 64, 1), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        } else if (b <= 48) { cu_gemm_q4_0_mma_k<6><<<dim3((n + 63) / 64, 1), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        } else {
            cu_gemm_q4_0_mma_k<4><<<dim3((n + 63) / 64, (b + 31) / 32), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        }
        return 0;
    }
    if (b >= 64 && (k & 31) == 0 && (n & 3) == 0) {
        CuW8Entry we;
        if (get_q4_as_i8(s, w, n, k, we)) {
            int8_t* xi8 = grow_typed(g_cu_tmp_xi8, g_cu_tmp_xi8_cap, (size_t)b * k, 4096ULL * 8192ULL);
            float* sx = grow_typed(g_cu_tmp_sx, g_cu_tmp_sx_cap, (size_t)b, 4096ULL);
            if (g_cu_xi8_tag != xq || g_cu_xi8_k != k || g_cu_xi8_b != b) {
                cu_q8_1_to_i8_row_k<<<b, 256, 0, s>>>(reinterpret_cast<const q8_1_blk_ops*>(xq), xi8, sx, k, b);
                g_cu_xi8_tag = xq; g_cu_xi8_k = k; g_cu_xi8_b = b;
            }
            if (!(g_cu_flux_mode != 0 && n >= 16384 && n <= 32768 && b >= 64) &&
                rad_cuda_gemm_i8_scaled(s_v, we.w, we.sw, xi8, sx, y, n, k, b) == 0) {
                return 0;
            }
            cublasHandle_t h = rad_cuda_cublas_handle(s);
            int32_t alpha_i = 1, beta_i = 0;
            int32_t* yi32 = reinterpret_cast<int32_t*>(y);
            cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                n, b, k,
                &alpha_i,
                we.w, CUDA_R_8I, k,
                xi8, CUDA_R_8I, k,
                &beta_i,
                yi32, CUDA_R_32I, n,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (g_cu_flux_mode != 0 && n >= 16384 && n <= 32768 && b >= 64) {
                g_cu_i32_tag = y; g_cu_i32_sw = we.sw; g_cu_i32_sx = sx;
                return 0;
            }
            int n4 = n >> 2;
            cu_dequant_i32_to_f32_k<<<dim3((n4 + 255) / 256, b), dim3(256), 0, s>>>(yi32, we.sw, sx, y, n, b);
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
    return rad_gemm_q4_0_wmma(s_v, w, xq, y, n, k, b);
}
extern "C" int rad_cuda_dense_q8_nvfp4_gemm(void* s_v, const uint8_t* w, const void* xq, float* y, int n, int k, int b);

int rad_gemm_q8_0_sudot4(void* s_v, const uint8_t* w, const void* xq, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
    bool capturing = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
    if (b >= 1 && b <= 64 && g_cu_flux_mode == 0 && rad_cuda_dense_q8_nvfp4_gemm(s_v, w, xq, y, n, k, b) == 0) return 0;
    if (b >= 1 && b <= 15 && (k & 31) == 0) {
        const int8_t* wi = nullptr; const float* sw = nullptr;
        if (rad_cu_get_q8_i8_cached(s_v, w, n, k, &wi, &sw) && rad_cuda_gemm_i8_smallb(s_v, wi, sw, xq, y, n, k, b) == 0) return 0;
    }
    if (b == 1) {
        cu_gemm_q8_0_dp4a_b1_k<<<dim3((n + 7) / 8), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k);
        return 0;
    }
    if (b >= 2 && b <= 8) {
        const q8_1_blk_ops* xqp = reinterpret_cast<const q8_1_blk_ops*>(xq);
        dim3 gr((n + 3) / 4);
        switch (b) {
            case 2: cu_gemm_q8_0_dp4a_smallb_k<2><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            case 3: cu_gemm_q8_0_dp4a_smallb_k<3><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            case 4: cu_gemm_q8_0_dp4a_smallb_k<4><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            case 5: cu_gemm_q8_0_dp4a_smallb_k<5><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            case 6: cu_gemm_q8_0_dp4a_smallb_k<6><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            case 7: cu_gemm_q8_0_dp4a_smallb_k<7><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
            default: cu_gemm_q8_0_dp4a_smallb_k<8><<<gr, dim3(128), 0, s>>>(w, xqp, y, n, k); return 0;
        }
    }
    if (b >= 128 && g_cu_flux_mode == 0 && !rad_cu_bf16_suppressed() && !(g_cu_xi8_tag == xq && g_cu_xi8_k == k && g_cu_xi8_b == b) && rad_cuda_try_gemm_q8_mxfp8(s_v, w, xq, y, n, k, b, 1) == 0) return 0;
    if (const float* lf = rad_cuda_mxfp8_take_lazy_f32(xq, k, b)) cu_quantize_q8_1_k<<<dim3(((k >> 5) + 3) / 4, b), dim3(128), 0, s>>>(lf, reinterpret_cast<q8_1_blk_ops*>(const_cast<void*>(xq)), k);
    bool cap_w8_ok = capturing && (b >= 16) && ((k & 31) == 0) && ((n & 3) == 0) && (g_cu_q4_i8_cache.find(w) != g_cu_q4_i8_cache.end()) && (g_cu_tmp_xi8_cap >= (size_t)b * k) && (g_cu_tmp_sx_cap >= (size_t)b);
    if (b >= 16 && (!capturing || cap_w8_ok) && (k & 31) == 0 && (n & 3) == 0) {
        CuW8Entry we;
        if (get_q8_as_i8(s, w, n, k, we)) {
            const int8_t* xi8 = nullptr; const float* sx = nullptr;
            if (!rad_cu_prepare_xi8_from_q8(s_v, xq, k, b, &xi8, &sx)) return 1;
            if (!(g_cu_flux_mode != 0 && n >= 16384 && n <= 32768 && b >= 64) &&
                rad_cuda_gemm_i8_scaled(s_v, we.w, we.sw, xi8, sx, y, n, k, b) == 0) return 0;
            cublasHandle_t h = rad_cuda_cublas_handle(s);
            int32_t alpha_i = 1;
            int32_t beta_i = 0;
            int32_t* yi32 = reinterpret_cast<int32_t*>(y);
            cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                n, b, k,
                &alpha_i,
                we.w, CUDA_R_8I, k,
                xi8, CUDA_R_8I, k,
                &beta_i,
                yi32, CUDA_R_32I, n,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (g_cu_flux_mode != 0 && n >= 16384 && n <= 32768 && b >= 64) {
                g_cu_i32_tag = y; g_cu_i32_sw = we.sw; g_cu_i32_sx = sx;
                return 0;
            }
            int n4 = n >> 2;
            cu_dequant_i32_to_f32_k<<<dim3((n4 + 255) / 256, b), dim3(256), 0, s>>>(yi32, we.sw, sx, y, n, b);
            return 0;
        }
    }
    if (b <= 8) {
        cu_gemm_q8_0_mma_k<1><<<dim3((n + 63) / 64, 1), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        return 0;
    }
    if (b <= 16) {
        cu_gemm_q8_0_mma_k<2><<<dim3((n + 63) / 64, 1), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        return 0;
    }
    if (b <= 24) {
        cu_gemm_q8_0_mma_k<3><<<dim3((n + 63) / 64, 1), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        return 0;
    }
    if (b < 64 || capturing) {
        cu_gemm_q8_0_mma_k<4><<<dim3((n + 63) / 64, (b + 31) / 32), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
        return 0;
    }
    cu_gemm_q8_0_dp4a_k<<<dim3((n + 3) / 4, b), dim3(128), 0, s>>>(w, reinterpret_cast<const q8_1_blk_ops*>(xq), y, n, k, b);
    return 0;
}
int rad_llm_prepack_q2_0(void* s_v, const uint8_t* w, int n, int k) {
    (void)s_v; (void)w; (void)n; (void)k;
    return 0;
}
int rad_llm_gqa_decode_dpos(void* s_v, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, const int* d_pos, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    cu_gqa_decode_dpos_k<<<dim3(n_head), dim3(128), 0, (cudaStream_t)s_v>>>(
        q, reinterpret_cast<const half*>(kc), reinterpret_cast<const half*>(vc),
        d_pos, out, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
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
    float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, b, k, &alpha, wh, CUDA_R_16F, k, xh, CUDA_R_16F, k, &beta, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return 0;
}
int rad_cuda_try_gemm_f32_w16(void* s_v, const float* w, const float* x, float* y, int n, int k, int b); int rad_cuda_try_gemm_f16w_f32x_prefill(void*, const float*, const float*, const float*, float*, float*, int, int, int, int);
int rad_gemm_f32(void* s_v, const float* w, const float* x, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (b >= 17 && rad_cuda_try_gemm_f16w_f32x_prefill(s_v, w, nullptr, x, y, nullptr, n, 0, k, b) == 0) return 0;
    if (b <= 64 && rad_cuda_try_gemm_f32_w16(s_v, w, x, y, n, k, b) == 0) return 0;
    if (b <= 64) { cu_gemm_f32_small_k<<<dim3((n + 3) / 4, b), dim3(128), 0, s>>>(w, x, y, n, k, b); return 0; }
    cublasHandle_t h = rad_cuda_cublas_handle(s);
    float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, b, k, &alpha, w, CUDA_R_32F, k, x, CUDA_R_32F, k, &beta, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return 0;
}
int rad_gemm_q8_0(void* s_v, const uint8_t* w, const float* x, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    size_t nblk = (size_t)(k >> 5), tot = (size_t)n * nblk, nx = (size_t)b * k;
    half* wh = grow_h16(g_cu_tmp_w, g_cu_tmp_w_cap, (size_t)n * k);
    half* xh = grow_h16(g_cu_tmp_x, g_cu_tmp_x_cap, nx);
    cu_dequant_q8_0_to_f16_k<<<(unsigned int)((tot + 255u) / 256u), 256, 0, s>>>(w, wh, n, k);
    cu_f32_to_f16_k<<<(unsigned int)((nx + 255u) / 256u), 256, 0, s>>>(x, xh, nx);
    cublasHandle_t h = rad_cuda_cublas_handle(s);
    float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, b, k, &alpha, wh, CUDA_R_16F, k, xh, CUDA_R_16F, k, &beta, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return 0;
}
int rad_gemm_f16_bias(void* s_v, const uint16_t* w, const float* bias, const float* x, float* y, int n, int k, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    size_t nx = (size_t)b * k;
    half* xh = grow_h16(g_cu_tmp_x, g_cu_tmp_x_cap, nx);
    cu_f32_to_f16_k<<<(unsigned int)((nx + 255u) / 256u), 256, 0, s>>>(x, xh, nx);
    cublasHandle_t h = rad_cuda_cublas_handle(s);
    float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, b, k, &alpha, w, CUDA_R_16F, k, xh, CUDA_R_16F, k, &beta, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (bias) cu_add_bias_rows_k<<<dim3((n + 255) / 256, b), dim3(256), 0, s>>>(y, bias, n, b);
    return 0;
}
int rad_zero_f32(void* s_v, float* ptr, int n) { if (n > 0) cudaMemsetAsync(ptr, 0, (size_t)n * 4u, (cudaStream_t)s_v); return 0; }
int rad_vec_add(void* s_v, const float* a, const float* b, float* y, int n) { cu_vec_add_k<<<dim3((n + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(a, b, y, n); return 0; }
int rad_copy_f32(void* s_v, const float* src, float* dst, int n) { cu_copy_f32_k<<<dim3((n + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(src, dst, n); return 0; }
int rad_softcap_argmax(void* s_v, float* logits, float cap, int n_unpadded, int* out_tok) { cu_softcap_argmax_k<<<dim3(1), dim3(256), 0, (cudaStream_t)s_v>>>(logits, cap, n_unpadded, out_tok); return 0; }
int rad_layernorm_f32(void* s_v, const float* x, const float* w, const float* b, float* y, int n, int rows, float eps) { cu_layernorm_f32_k<<<dim3(rows), dim3(256), 0, (cudaStream_t)s_v>>>(x, w, b, y, n, rows, eps); return 0; }
int rad_gelu_f32(void* s_v, float* x, size_t n) { cu_gelu_f32_k<<<(unsigned int)((n + 255u) / 256u), 256, 0, (cudaStream_t)s_v>>>(x, n); return 0; }
int rad_ls_res_add_f32(void* s_v, float* x, const float* delta, const float* ls_w, int n, int rows) { cu_ls_res_add_f32_k<<<dim3((n + 255) / 256, rows), dim3(256), 0, (cudaStream_t)s_v>>>(x, delta, ls_w, n, rows); return 0; }
int rad_vit_attn_f32(void* s_v, const float* q, const float* k, const float* v, float* o, int seq_len, int n_head, int dh) { return rad_flux_bidir_attn(s_v, q, k, v, o, seq_len, n_head, dh); }
int rad_vit_merge_2x2(void* s_v, const float* x, float* y, int grid_h, int grid_w, int c) { cu_vit_merge_2x2_k<<<dim3(grid_w >> 1, grid_h >> 1), dim3(256), 0, (cudaStream_t)s_v>>>(x, y, grid_h, grid_w, c); return 0; }
int rad_cache_clear() {
    cudaDeviceSynchronize();
    for (auto& kv : g_cu_q4_f16_cache) if (kv.second) cudaFree(kv.second);
    g_cu_q4_f16_cache.clear(); g_cu_q4_f16_bytes = 0;
    for (auto& kv : g_cu_q4_i8_cache) { if (kv.second.w) cudaFree(kv.second.w); if (kv.second.sw) cudaFree(kv.second.sw); }
    g_cu_q4_i8_cache.clear(); g_cu_q4_i8_bytes = 0;
    g_cu_xi8_tag = nullptr; rad_cuda_mxfp8_invalidate_x(nullptr); g_cu_flux_mode = 0; g_cu_i32_tag = nullptr;
    rad_cu_vae_i8_cache_clear(); rad_cuda_mxfp8_clear_cache();
    return 0;
}
}
