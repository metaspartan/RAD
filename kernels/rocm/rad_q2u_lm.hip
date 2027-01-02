#include "rad_sudot4_common.cuh"
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static __device__ __host__ __forceinline__ size_t q2u_row_bytes(int nblk) {
    return ((size_t)nblk * 10u + 15u) & ~(size_t)15u;
}

static __device__ __forceinline__ int q2u_level(float w, float sh) {
    int lv = (int)floorf(w / sh + 2.0f);
    return lv < 0 ? 0 : (lv > 3 ? 3 : lv);
}

static __device__ __forceinline__ float q2u_warp_max32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

static __device__ __forceinline__ float q2u_dot_blk(uint2 qw, float dw, const q8_1_blk& xb) {
    uint32_t p0 = qw.x;
    uint32_t p1 = qw.y;
    int32_t s0 = 0;
    int32_t s1 = 0;
    s0 = rad_sudot4(false, (int32_t)(p0 & 0x03030303u), true, xb.q[0], s0, false);
    s1 = rad_sudot4(false, (int32_t)((p0 >> 2) & 0x03030303u), true, xb.q[1], s1, false);
    s0 = rad_sudot4(false, (int32_t)((p0 >> 4) & 0x03030303u), true, xb.q[2], s0, false);
    s1 = rad_sudot4(false, (int32_t)((p0 >> 6) & 0x03030303u), true, xb.q[3], s1, false);
    s0 = rad_sudot4(false, (int32_t)(p1 & 0x03030303u), true, xb.q[4], s0, false);
    s1 = rad_sudot4(false, (int32_t)((p1 >> 2) & 0x03030303u), true, xb.q[5], s1, false);
    s0 = rad_sudot4(false, (int32_t)((p1 >> 4) & 0x03030303u), true, xb.q[6], s0, false);
    s1 = rad_sudot4(false, (int32_t)((p1 >> 6) & 0x03030303u), true, xb.q[7], s1, false);
    return dw * xb.d * ((float)(s0 + s1) - 1.5f * (float)xb.s);
}

static __device__ __forceinline__ float q2u_dot_exact_q8_blk(const uint8_t* bp, const q8_1_blk& xb) {
    uint16_t dh_bits;
    int32_t wq[8];
    if (((uintptr_t)bp & 2u) == 0u) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(bp);
        uint32_t u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3];
        uint32_t u4 = p[4], u5 = p[5], u6 = p[6], u7 = p[7];
        uint32_t u8 = (uint32_t)*reinterpret_cast<const uint16_t*>(bp + 32);
        dh_bits = (uint16_t)(u0 & 0xFFFFu);
        wq[0] = (int32_t)((u0 >> 16) | (u1 << 16));
        wq[1] = (int32_t)((u1 >> 16) | (u2 << 16));
        wq[2] = (int32_t)((u2 >> 16) | (u3 << 16));
        wq[3] = (int32_t)((u3 >> 16) | (u4 << 16));
        wq[4] = (int32_t)((u4 >> 16) | (u5 << 16));
        wq[5] = (int32_t)((u5 >> 16) | (u6 << 16));
        wq[6] = (int32_t)((u6 >> 16) | (u7 << 16));
        wq[7] = (int32_t)((u7 >> 16) | (u8 << 16));
    } else {
        dh_bits = *reinterpret_cast<const uint16_t*>(bp);
        const int32_t* p = reinterpret_cast<const int32_t*>(bp + 2);
        wq[0] = p[0]; wq[1] = p[1]; wq[2] = p[2]; wq[3] = p[3];
        wq[4] = p[4]; wq[5] = p[5]; wq[6] = p[6]; wq[7] = p[7];
    }
    float dw = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
    int32_t s0 = 0;
    int32_t s1 = 0;
    s0 = rad_sudot4(true, wq[0], true, xb.q[0], s0, false);
    s1 = rad_sudot4(true, wq[1], true, xb.q[1], s1, false);
    s0 = rad_sudot4(true, wq[2], true, xb.q[2], s0, false);
    s1 = rad_sudot4(true, wq[3], true, xb.q[3], s1, false);
    s0 = rad_sudot4(true, wq[4], true, xb.q[4], s0, false);
    s1 = rad_sudot4(true, wq[5], true, xb.q[5], s1, false);
    s0 = rad_sudot4(true, wq[6], true, xb.q[6], s0, false);
    s1 = rad_sudot4(true, wq[7], true, xb.q[7], s1, false);
    return dw * xb.d * (float)(s0 + s1);
}

static __device__ __forceinline__ float q2u_dot_exact_q4_soa_blk(const uint8_t* rp, int nblk, int bi, const q8_1_blk& xb) {
    const uint4* wq = reinterpret_cast<const uint4*>(rp);
    const __half* wd = reinterpret_cast<const __half*>(rp + (size_t)nblk * 16u);
    return dot_q4_soa_q8_1_blk(wq[bi], __half2float(wd[bi]), xb);
}

__global__ void rad_q4_0_soa_to_q2u_k(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n, int nblk) {
    int row = blockIdx.x;
    if (row >= n) return;
    size_t src_rb = q4_soa_row_bytes(nblk);
    size_t dst_rb = q2u_row_bytes(nblk);
    const uint8_t* sr = src + (size_t)row * src_rb;
    const uint4* wq = reinterpret_cast<const uint4*>(sr);
    const __half* wd = reinterpret_cast<const __half*>(sr + (size_t)nblk * 16u);
    uint8_t* dr = dst + (size_t)row * dst_rb;
    uint2* dq = reinterpret_cast<uint2*>(dr);
    __half* dd = reinterpret_cast<__half*>(dr + (size_t)nblk * 8u);
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        uint4 qv = wq[bi];
        float d4 = __half2float(wd[bi]);
        uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
        float w[32];
        float amax = 1e-9f;
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t wrd = words[wi];
#pragma unroll
            for (int bj = 0; bj < 4; ++bj) {
                uint8_t by = (uint8_t)((wrd >> (bj * 8)) & 0xFFu);
                float v0 = d4 * (float)((int)(by & 0x0Fu) - 8);
                float v1 = d4 * (float)((int)(by >> 4) - 8);
                w[wi * 4 + bj] = v0;
                w[16 + wi * 4 + bj] = v1;
                amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
            }
        }
        float best_s = amax / 1.5f;
        float best_e = 1e30f;
#pragma unroll
        for (int t = 0; t < 6; ++t) {
            float s = (amax / 1.5f) * (1.0f - 0.1f * (float)t);
            float sh = __half2float(__float2half(s));
            if (sh < 1e-9f) sh = 1e-9f;
            float e = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                float r = ((float)q2u_level(w[i], sh) - 1.5f) * sh - w[i];
                e = fmaf(r, r, e);
            }
            if (e < best_e) {
                best_e = e;
                best_s = s;
            }
        }
        __half hs = __float2half(best_s);
        float sh = __half2float(hs);
        if (sh < 1e-9f) sh = 1e-9f;
        float ww = 0.0f;
        float wr = 0.0f;
        uint32_t p0 = 0;
        uint32_t p1 = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int i0 = g * 4 + c;
                int i1 = 16 + i0;
                int lv0 = q2u_level(w[i0], sh);
                int lv1 = q2u_level(w[i1], sh);
                float r0 = ((float)lv0 - 1.5f) * sh;
                float r1 = ((float)lv1 - 1.5f) * sh;
                ww = fmaf(w[i0], w[i0], fmaf(w[i1], w[i1], ww));
                wr = fmaf(w[i0], r0, fmaf(w[i1], r1, wr));
                p0 |= ((uint32_t)lv0) << (c * 8 + g * 2);
                p1 |= ((uint32_t)lv1) << (c * 8 + g * 2);
            }
        }
        if (wr > 1e-12f) {
            hs = __float2half(sh * sqrtf(ww / wr));
        }
        dq[bi] = make_uint2(p0, p1);
        dd[bi] = hs;
    }
}

__global__ void rad_q4_0_soa_to_q2u_wmma_k(
    const uint8_t* __restrict__ src,
    uint4* __restrict__ q2_q,
    __half* __restrict__ q2_d,
    int n, int k_dim)
{
    int nb = (int)blockIdx.x;
    int kb = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int row = nb * 128 + tid;
    int wid = tid >> 4;
    int col = tid & 15;
    int nblk = k_dim >> 5;
    int k_chunks = k_dim >> 7;
    size_t d_idx = ((size_t)nb * (size_t)k_chunks + (size_t)kb) * 128u + (size_t)tid;
    size_t q_base = (((size_t)nb * (size_t)k_chunks + (size_t)kb) * 8u + (size_t)wid) * 32u;
    if (row >= n) {
        q2_d[d_idx] = __float2half(0.0f);
        q2_q[q_base + col] = make_uint4(0u, 0u, 0u, 0u);
        q2_q[q_base + 16 + col] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const uint8_t* sr = src + (size_t)row * q4_soa_row_bytes(nblk);
    const uint4* wq = reinterpret_cast<const uint4*>(sr);
    const __half* wd = reinterpret_cast<const __half*>(sr + (size_t)nblk * 16u);
    float w[128];
    float amax = 1e-9f;
    for (int sb = 0; sb < 4; ++sb) {
        int bi = kb * 4 + sb;
        uint4 qv = wq[bi];
        float d4 = __half2float(wd[bi]);
        uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t wrd = words[wi];
#pragma unroll
            for (int bj = 0; bj < 4; ++bj) {
                uint8_t by = (uint8_t)((wrd >> (bj * 8)) & 0xFFu);
                float v0 = d4 * (float)((int)(by & 0x0Fu) - 8);
                float v1 = d4 * (float)((int)(by >> 4) - 8);
                w[sb * 32 + wi * 4 + bj] = v0;
                w[sb * 32 + 16 + wi * 4 + bj] = v1;
                amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
            }
        }
    }
    float best_s = amax / 1.5f;
    float best_e = 1e30f;
    for (int t = 0; t < 6; ++t) {
        float s = (amax / 1.5f) * (1.0f - 0.1f * (float)t);
        float sh = __half2float(__float2half(s));
        if (sh < 1e-9f) sh = 1e-9f;
        float e = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float r = ((float)q2u_level(w[i], sh) - 1.5f) * sh - w[i];
            e = fmaf(r, r, e);
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    __half hs = __float2half(best_s);
    float sh = __half2float(hs);
    if (sh < 1e-9f) sh = 1e-9f;
    uint8_t lv[128];
    float ww = 0.0f;
    float wr = 0.0f;
    for (int i = 0; i < 128; ++i) {
        int l = q2u_level(w[i], sh);
        lv[i] = (uint8_t)l;
        float r = ((float)l - 1.5f) * sh;
        ww = fmaf(w[i], w[i], ww);
        wr = fmaf(w[i], r, wr);
    }
    if (wr > 1e-12f) {
        hs = __float2half(sh * sqrtf(ww / wr));
    }
    q2_d[d_idx] = hs;
    for (int half = 0; half < 2; ++half) {
        uint32_t p0_lo = 0u, p1_lo = 0u, p0_hi = 0u, p1_hi = 0u;
        int hbase = half * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int shb = j * 8;
            p0_lo |= ((uint32_t)lv[0 * 16 + hbase + j]
                    | ((uint32_t)lv[1 * 16 + hbase + j] << 2)
                    | ((uint32_t)lv[2 * 16 + hbase + j] << 4)
                    | ((uint32_t)lv[3 * 16 + hbase + j] << 6)) << shb;
            p1_lo |= ((uint32_t)lv[0 * 16 + hbase + 4 + j]
                    | ((uint32_t)lv[1 * 16 + hbase + 4 + j] << 2)
                    | ((uint32_t)lv[2 * 16 + hbase + 4 + j] << 4)
                    | ((uint32_t)lv[3 * 16 + hbase + 4 + j] << 6)) << shb;
            p0_hi |= ((uint32_t)lv[4 * 16 + hbase + j]
                    | ((uint32_t)lv[5 * 16 + hbase + j] << 2)
                    | ((uint32_t)lv[6 * 16 + hbase + j] << 4)
                    | ((uint32_t)lv[7 * 16 + hbase + j] << 6)) << shb;
            p1_hi |= ((uint32_t)lv[4 * 16 + hbase + 4 + j]
                    | ((uint32_t)lv[5 * 16 + hbase + 4 + j] << 2)
                    | ((uint32_t)lv[6 * 16 + hbase + 4 + j] << 4)
                    | ((uint32_t)lv[7 * 16 + hbase + 4 + j] << 6)) << shb;
        }
        q2_q[q_base + half * 16 + col] = make_uint4(p0_lo, p1_lo, p0_hi, p1_hi);
    }
}

__global__ void rad_q8_0_to_q2u_k(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n, int nblk) {
    int row = blockIdx.x;
    if (row >= n) return;
    size_t src_rb = (size_t)nblk * 34u;
    size_t dst_rb = q2u_row_bytes(nblk);
    const uint8_t* sr = src + (size_t)row * src_rb;
    uint8_t* dr = dst + (size_t)row * dst_rb;
    uint2* dq = reinterpret_cast<uint2*>(dr);
    __half* dd = reinterpret_cast<__half*>(dr + (size_t)nblk * 8u);
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const uint8_t* bp = sr + (size_t)bi * 34u;
        uint16_t dh_bits;
        memcpy(&dh_bits, bp, 2);
        float d8 = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
        int8_t q8[32];
        memcpy(q8, bp + 2, 32);
        float w[32];
        float amax = 1e-9f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            float v = d8 * (float)q8[i];
            w[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        float best_s = amax / 1.5f;
        float best_e = 1e30f;
#pragma unroll
        for (int t = 0; t < 6; ++t) {
            float s = (amax / 1.5f) * (1.0f - 0.1f * (float)t);
            float sh = __half2float(__float2half(s));
            if (sh < 1e-9f) sh = 1e-9f;
            float e = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                float r = ((float)q2u_level(w[i], sh) - 1.5f) * sh - w[i];
                e = fmaf(r, r, e);
            }
            if (e < best_e) {
                best_e = e;
                best_s = s;
            }
        }
        __half hs = __float2half(best_s);
        float sh = __half2float(hs);
        if (sh < 1e-9f) sh = 1e-9f;
        float ww = 0.0f;
        float wr = 0.0f;
        uint32_t p0 = 0;
        uint32_t p1 = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int i0 = g * 4 + c;
                int i1 = 16 + i0;
                int lv0 = q2u_level(w[i0], sh);
                int lv1 = q2u_level(w[i1], sh);
                float r0 = ((float)lv0 - 1.5f) * sh;
                float r1 = ((float)lv1 - 1.5f) * sh;
                ww = fmaf(w[i0], w[i0], fmaf(w[i1], w[i1], ww));
                wr = fmaf(w[i0], r0, fmaf(w[i1], r1, wr));
                p0 |= ((uint32_t)lv0) << (c * 8 + g * 2);
                p1 |= ((uint32_t)lv1) << (c * 8 + g * 2);
            }
        }
        if (wr > 1e-12f) {
            hs = __float2half(sh * sqrtf(ww / wr));
        }
        dq[bi] = make_uint2(p0, p1);
        dd[bi] = hs;
    }
}

__global__ void rad_q8_0_to_q2u_wmma_k(
    const uint8_t* __restrict__ src,
    uint4* __restrict__ q2_q,
    __half* __restrict__ q2_d,
    int n, int k_dim)
{
    int nb = (int)blockIdx.x;
    int kb = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int row = nb * 128 + tid;
    int wid = tid >> 4;
    int col = tid & 15;
    int nblk = k_dim >> 5;
    int k_chunks = k_dim >> 7;
    size_t d_idx = ((size_t)nb * (size_t)k_chunks + (size_t)kb) * 128u + (size_t)tid;
    size_t q_base = (((size_t)nb * (size_t)k_chunks + (size_t)kb) * 8u + (size_t)wid) * 32u;
    if (row >= n) {
        q2_d[d_idx] = __float2half(0.0f);
        q2_q[q_base + col] = make_uint4(0u, 0u, 0u, 0u);
        q2_q[q_base + 16 + col] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const uint8_t* sr = src + (size_t)row * (size_t)nblk * 34u;
    float w[128];
    float amax = 1e-9f;
    for (int sb = 0; sb < 4; ++sb) {
        const uint8_t* bp = sr + (size_t)(kb * 4 + sb) * 34u;
        uint16_t dh_bits;
        memcpy(&dh_bits, bp, 2);
        float d8 = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
        int8_t q8[32];
        memcpy(q8, bp + 2, 32);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            float v = d8 * (float)q8[i];
            w[sb * 32 + i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }
    float best_s = amax / 1.5f;
    float best_e = 1e30f;
    for (int t = 0; t < 6; ++t) {
        float s = (amax / 1.5f) * (1.0f - 0.1f * (float)t);
        float sh = __half2float(__float2half(s));
        if (sh < 1e-9f) sh = 1e-9f;
        float e = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float r = ((float)q2u_level(w[i], sh) - 1.5f) * sh - w[i];
            e = fmaf(r, r, e);
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    __half hs = __float2half(best_s);
    float sh = __half2float(hs);
    if (sh < 1e-9f) sh = 1e-9f;
    uint8_t lv[128];
    float ww = 0.0f;
    float wr = 0.0f;
    for (int i = 0; i < 128; ++i) {
        int l = q2u_level(w[i], sh);
        lv[i] = (uint8_t)l;
        float r = ((float)l - 1.5f) * sh;
        ww = fmaf(w[i], w[i], ww);
        wr = fmaf(w[i], r, wr);
    }
    if (wr > 1e-12f) {
        hs = __float2half(sh * sqrtf(ww / wr));
    }
    q2_d[d_idx] = hs;
    for (int half = 0; half < 2; ++half) {
        uint32_t p0_lo = 0u, p1_lo = 0u, p0_hi = 0u, p1_hi = 0u;
        int hbase = half * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int shb = j * 8;
            p0_lo |= ((uint32_t)lv[0 * 16 + hbase + j]
                    | ((uint32_t)lv[1 * 16 + hbase + j] << 2)
                    | ((uint32_t)lv[2 * 16 + hbase + j] << 4)
                    | ((uint32_t)lv[3 * 16 + hbase + j] << 6)) << shb;
            p1_lo |= ((uint32_t)lv[0 * 16 + hbase + 4 + j]
                    | ((uint32_t)lv[1 * 16 + hbase + 4 + j] << 2)
                    | ((uint32_t)lv[2 * 16 + hbase + 4 + j] << 4)
                    | ((uint32_t)lv[3 * 16 + hbase + 4 + j] << 6)) << shb;
            p0_hi |= ((uint32_t)lv[4 * 16 + hbase + j]
                    | ((uint32_t)lv[5 * 16 + hbase + j] << 2)
                    | ((uint32_t)lv[6 * 16 + hbase + j] << 4)
                    | ((uint32_t)lv[7 * 16 + hbase + j] << 6)) << shb;
            p1_hi |= ((uint32_t)lv[4 * 16 + hbase + 4 + j]
                    | ((uint32_t)lv[5 * 16 + hbase + 4 + j] << 2)
                    | ((uint32_t)lv[6 * 16 + hbase + 4 + j] << 4)
                    | ((uint32_t)lv[7 * 16 + hbase + 4 + j] << 6)) << shb;
        }
        q2_q[q_base + half * 16 + col] = make_uint4(p0_lo, p1_lo, p0_hi, p1_hi);
    }
}

__global__ void rad_q2u_quant_x128_k(
    const float* __restrict__ x_f32,
    int32_t* __restrict__ xq128,
    float* __restrict__ xd128,
    float* __restrict__ x15_128,
    int k_dim, int b_cnt)
{
    int kb = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int lane = (int)threadIdx.x;
    int k_chunks = k_dim >> 7;
    if (kb >= k_chunks || t >= b_cnt) return;
    int k_off = kb * 128 + lane * 4;
    float4 xv = *reinterpret_cast<const float4*>(x_f32 + (size_t)t * (size_t)k_dim + k_off);
    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
    amax = q2u_warp_max32(amax);
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(xv.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(xv.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(xv.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(xv.w * inv)));
    size_t cid = (size_t)t * (size_t)k_chunks + (size_t)kb;
    xq128[cid * 32u + (size_t)lane] = pack4_i8((int8_t)q0, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    int32_t qsum = s_warp_sum32_i(q0 + q1 + q2 + q3);
    if (lane == 0) {
        xd128[cid] = d;
        x15_128[cid] = 1.5f * (float)qsum;
    }
}

template <int NT, bool NEED_CONF>
__global__ __launch_bounds__(256, 4) void rad_q2u_screen_wmma_k(
    const uint4* __restrict__ q2_q,
    const __half* __restrict__ q2_d,
    const int32_t* __restrict__ xq128,
    const float* __restrict__ xd128,
    const float* __restrict__ x15_128,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    float* __restrict__ tile_max,
    float* __restrict__ tile_sum,
    int n_eff, int k_chunks, int n_tiles)
{
    int nb = (int)blockIdx.x;
    if (nb * 128 >= n_eff) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;

#if RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    int t_load = (src_a < NT) ? src_a : 0;
    const int32_t* xq_row = xq128 + (size_t)t_load * (size_t)k_chunks * 32u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    size_t nb_chunk_base = (size_t)nb * (size_t)k_chunks;
    const uint4* q_ptr_lo = q2_q + (nb_chunk_base * 8u + (size_t)wid) * 32u + col;
    const uint4* q_ptr_hi = q_ptr_lo + 16;
    const __half* d_ptr = q2_d + nb_chunk_base * 128u + (size_t)wid * 16u + col;

    uint4 qv_lo_cur = q_ptr_lo[0];
    uint4 qv_hi_cur = q_ptr_hi[0];
    __half dh_cur = d_ptr[0];

    for (int kb = 0; kb < k_chunks; ++kb) {
        uint4 qv_lo_nxt = (kb + 1 < k_chunks) ? q_ptr_lo[(size_t)(kb + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        uint4 qv_hi_nxt = (kb + 1 < k_chunks) ? q_ptr_hi[(size_t)(kb + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        __half dh_nxt = (kb + 1 < k_chunks) ? d_ptr[(size_t)(kb + 1) * 128u] : __float2half(0.0f);

        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t* xk = xq_row + (size_t)kb * 32u;
        uint32_t pl0 = qv_lo_cur.x, pl1 = qv_lo_cur.y, pl2 = qv_lo_cur.z, pl3 = qv_lo_cur.w;
        uint32_t ph0 = qv_hi_cur.x, ph1 = qv_hi_cur.y, ph2 = qv_hi_cur.z, ph3 = qv_hi_cur.w;

        {
            wmma_i4_v bf = {(int32_t)(pl0 & 0x03030303u), (int32_t)(pl1 & 0x03030303u), (int32_t)(ph0 & 0x03030303u), (int32_t)(ph1 & 0x03030303u)};
            wmma_i4_v af = {xk[0], xk[1], xk[2], xk[3]};
            ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(af, bf, ci);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl0 >> 2) & 0x03030303u), (int32_t)((pl1 >> 2) & 0x03030303u), (int32_t)((ph0 >> 2) & 0x03030303u), (int32_t)((ph1 >> 2) & 0x03030303u)};
            wmma_i4_v af = {xk[4], xk[5], xk[6], xk[7]};
            ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(af, bf, ci);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl0 >> 4) & 0x03030303u), (int32_t)((pl1 >> 4) & 0x03030303u), (int32_t)((ph0 >> 4) & 0x03030303u), (int32_t)((ph1 >> 4) & 0x03030303u)};
            wmma_i4_v af = {xk[8], xk[9], xk[10], xk[11]};
            ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(af, bf, ci);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl0 >> 6) & 0x03030303u), (int32_t)((pl1 >> 6) & 0x03030303u), (int32_t)((ph0 >> 6) & 0x03030303u), (int32_t)((ph1 >> 6) & 0x03030303u)};
            wmma_i4_v af = {xk[12], xk[13], xk[14], xk[15]};
            ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(af, bf, ci);
        }
        {
            wmma_i4_v bf = {(int32_t)(pl2 & 0x03030303u), (int32_t)(pl3 & 0x03030303u), (int32_t)(ph2 & 0x03030303u), (int32_t)(ph3 & 0x03030303u)};
            wmma_i4_v af = {xk[16], xk[17], xk[18], xk[19]};
            ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(af, bf, ci);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl2 >> 2) & 0x03030303u), (int32_t)((pl3 >> 2) & 0x03030303u), (int32_t)((ph2 >> 2) & 0x03030303u), (int32_t)((ph3 >> 2) & 0x03030303u)};
            wmma_i4_v af = {xk[20], xk[21], xk[22], xk[23]};
            ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(af, bf, ci);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl2 >> 4) & 0x03030303u), (int32_t)((pl3 >> 4) & 0x03030303u), (int32_t)((ph2 >> 4) & 0x03030303u), (int32_t)((ph3 >> 4) & 0x03030303u)};
            wmma_i4_v af = {xk[24], xk[25], xk[26], xk[27]};
            ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(af, bf, ci);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl2 >> 6) & 0x03030303u), (int32_t)((pl3 >> 6) & 0x03030303u), (int32_t)((ph2 >> 6) & 0x03030303u), (int32_t)((ph3 >> 6) & 0x03030303u)};
            wmma_i4_v af = {xk[28], xk[29], xk[30], xk[31]};
            ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(af, bf, ci);
        }

        float dw = __half2float(dh_cur);
        if constexpr (NT <= 8) {
            if (half == 0) {
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    size_t sid = (size_t)i * (size_t)k_chunks + (size_t)kb;
                    acc[i] = fmaf(dw * xd128[sid], (float)ci[i] - x15_128[sid], acc[i]);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lt = half * 8 + i;
                if (lt < NT) {
                    size_t sid = (size_t)lt * (size_t)k_chunks + (size_t)kb;
                    acc[i] = fmaf(dw * xd128[sid], (float)ci[i] - x15_128[sid], acc[i]);
                }
            }
        }
        qv_lo_cur = qv_lo_nxt;
        qv_hi_cur = qv_hi_nxt;
        dh_cur = dh_nxt;
    }
#else
    int t_load = (col < NT) ? col : 0;
    const int32_t* xq_row = xq128 + (size_t)t_load * (size_t)k_chunks * 32u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    size_t nb_chunk_base = (size_t)nb * (size_t)k_chunks;
    const uint4* q_ptr = q2_q + (nb_chunk_base * 8u + (size_t)wid) * 32u + lane;
    const __half* d_ptr = q2_d + nb_chunk_base * 128u + (size_t)wid * 16u + col;

    uint4 qv_cur = q_ptr[0];
    __half dh_cur = d_ptr[0];

    for (int kb = 0; kb < k_chunks; ++kb) {
        uint4 qv_nxt = (kb + 1 < k_chunks) ? q_ptr[(size_t)(kb + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        __half dh_nxt = (kb + 1 < k_chunks) ? d_ptr[(size_t)(kb + 1) * 128u] : __float2half(0.0f);

        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t* xk = xq_row + (size_t)kb * 32u + half * 2;
        uint32_t p0 = qv_cur.x, p1 = qv_cur.y, p2 = qv_cur.z, p3 = qv_cur.w;

        {
            wmma_i2_v bf = {(int32_t)(p0 & 0x03030303u), (int32_t)(p1 & 0x03030303u)};
            wmma_i2_v af = {xk[0], xk[1]};
            ci = rad_wmma_i32_16x16x16_iu8(true, af, false, bf, ci, false);
        }
        {
            wmma_i2_v bf = {(int32_t)((p0 >> 2) & 0x03030303u), (int32_t)((p1 >> 2) & 0x03030303u)};
            wmma_i2_v af = {xk[4], xk[5]};
            ci = rad_wmma_i32_16x16x16_iu8(true, af, false, bf, ci, false);
        }
        {
            wmma_i2_v bf = {(int32_t)((p0 >> 4) & 0x03030303u), (int32_t)((p1 >> 4) & 0x03030303u)};
            wmma_i2_v af = {xk[8], xk[9]};
            ci = rad_wmma_i32_16x16x16_iu8(true, af, false, bf, ci, false);
        }
        {
            wmma_i2_v bf = {(int32_t)((p0 >> 6) & 0x03030303u), (int32_t)((p1 >> 6) & 0x03030303u)};
            wmma_i2_v af = {xk[12], xk[13]};
            ci = rad_wmma_i32_16x16x16_iu8(true, af, false, bf, ci, false);
        }
        {
            wmma_i2_v bf = {(int32_t)(p2 & 0x03030303u), (int32_t)(p3 & 0x03030303u)};
            wmma_i2_v af = {xk[16], xk[17]};
            ci = rad_wmma_i32_16x16x16_iu8(true, af, false, bf, ci, false);
        }
        {
            wmma_i2_v bf = {(int32_t)((p2 >> 2) & 0x03030303u), (int32_t)((p3 >> 2) & 0x03030303u)};
            wmma_i2_v af = {xk[20], xk[21]};
            ci = rad_wmma_i32_16x16x16_iu8(true, af, false, bf, ci, false);
        }
        {
            wmma_i2_v bf = {(int32_t)((p2 >> 4) & 0x03030303u), (int32_t)((p3 >> 4) & 0x03030303u)};
            wmma_i2_v af = {xk[24], xk[25]};
            ci = rad_wmma_i32_16x16x16_iu8(true, af, false, bf, ci, false);
        }
        {
            wmma_i2_v bf = {(int32_t)((p2 >> 6) & 0x03030303u), (int32_t)((p3 >> 6) & 0x03030303u)};
            wmma_i2_v af = {xk[28], xk[29]};
            ci = rad_wmma_i32_16x16x16_iu8(true, af, false, bf, ci, false);
        }

        float dw = __half2float(dh_cur);
        if constexpr (NT <= 8) {
            if (half == 0) {
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    size_t sid = (size_t)i * (size_t)k_chunks + (size_t)kb;
                    acc[i] = fmaf(dw * xd128[sid], (float)ci[i] - x15_128[sid], acc[i]);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lt = half * 8 + i;
                if (lt < NT) {
                    size_t sid = (size_t)lt * (size_t)k_chunks + (size_t)kb;
                    acc[i] = fmaf(dw * xd128[sid], (float)ci[i] - x15_128[sid], acc[i]);
                }
            }
        }
        qv_cur = qv_nxt;
        dh_cur = dh_nxt;
    }
#endif

    __shared__ float sm_sc[NT][129];
    if constexpr (NT <= 8) {
        if (half == 0) {
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                sm_sc[i][wid * 16 + col] = acc[i];
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < NT) sm_sc[lt][wid * 16 + col] = acc[i];
        }
    }
    __syncthreads();

    int total_tasks = NT * 4;
    for (int idx = wid; idx < total_tasks; idx += 8) {
        int m = idx >> 2;
        int sub_t = idx & 3;
        int tile = nb * 4 + sub_t;
        if (tile >= n_tiles) continue;
        int row_base = tile * 32;
        int r = row_base + lane;
        bool valid = (r < n_eff);
        float v = valid ? sm_sc[m][sub_t * 32 + lane] : -1e30f;
        float tmax = q2u_warp_max32(v);
        float tsum = 0.0f;
        if constexpr (NEED_CONF) {
            tsum = s_warp_sum32(valid ? expf(v - tmax) : 0.0f);
        }
        float v1 = tmax;
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
        uint64_t m1 = (__ballot(valid && v == v1) >> (tid & 32)) & 0xFFFFFFFFULL;
#else
        uint64_t m1 = (uint64_t)__ballot(valid && v == v1) & 0xFFFFFFFFULL;
#endif
        int i1 = (m1 != 0ULL) ? (__ffsll((long long)m1) - 1) : 0;

        float v_rem = (valid && lane != i1) ? v : -1e30f;
        float v2 = q2u_warp_max32(v_rem);
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
        uint64_t m2 = (__ballot(valid && lane != i1 && v_rem == v2) >> (tid & 32)) & 0xFFFFFFFFULL;
#else
        uint64_t m2 = (uint64_t)__ballot(valid && lane != i1 && v_rem == v2) & 0xFFFFFFFFULL;
#endif
        int i2 = (m2 != 0ULL) ? (__ffsll((long long)m2) - 1) : i1;

        if (lane == 0) {
            size_t base = ((size_t)m * (size_t)n_tiles + (size_t)tile) * 2u;
            cand_scores[base + 0] = v1;
            cand_ids[base + 0] = row_base + i1;
            cand_scores[base + 1] = v2;
            cand_ids[base + 1] = row_base + i2;
            tile_max[(size_t)m * (size_t)n_tiles + (size_t)tile] = tmax;
            if constexpr (NEED_CONF) {
                tile_sum[(size_t)m * (size_t)n_tiles + (size_t)tile] = tsum;
            }
        }
    }
}

template <bool NEED_CONF>
__global__ __launch_bounds__(256, 4) void rad_q2u_screen_wmma_b17_32_k(
    const uint4* __restrict__ q2_q,
    const __half* __restrict__ q2_d,
    const int32_t* __restrict__ xq128,
    const float* __restrict__ xd128,
    const float* __restrict__ x15_128,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    float* __restrict__ tile_max,
    float* __restrict__ tile_sum,
    int n_eff, int k_chunks, int n_tiles, int nt)
{
    int nb = (int)blockIdx.x;
    if (nb * 128 >= n_eff) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    size_t nb_chunk_base = (size_t)nb * (size_t)k_chunks;
    __shared__ union {
        struct {
            float xd[32][33];
            float x15[32][33];
        } s;
        float sc[16][129];
    } sm;
    bool use_sm_scale = (k_chunks <= 32);
    if (use_sm_scale) {
        int tot_s = nt * k_chunks;
        for (int idx = tid; idx < tot_s; idx += 256) {
            int t_i = idx / k_chunks;
            int k_i = idx - t_i * k_chunks;
            sm.s.xd[t_i][k_i] = xd128[idx];
            sm.s.x15[t_i][k_i] = x15_128[idx];
        }
        __syncthreads();
    }

#if RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    const int32_t* xq_row0 = xq128 + (size_t)src_a * (size_t)k_chunks * 32u;
    int t_load1 = (16 + src_a < nt) ? (16 + src_a) : 0;
    const int32_t* xq_row1 = xq128 + (size_t)t_load1 * (size_t)k_chunks * 32u;
    const uint4* q_ptr_lo = q2_q + (nb_chunk_base * 8u + (size_t)wid) * 32u + col;
    const uint4* q_ptr_hi = q_ptr_lo + 16;
    const __half* d_ptr = q2_d + nb_chunk_base * 128u + (size_t)wid * 16u + col;
    uint4 qv_lo_cur = q_ptr_lo[0];
    uint4 qv_hi_cur = q_ptr_hi[0];
    __half dh_cur = d_ptr[0];
    for (int kb = 0; kb < k_chunks; ++kb) {
        uint4 qv_lo_nxt = (kb + 1 < k_chunks) ? q_ptr_lo[(size_t)(kb + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        uint4 qv_hi_nxt = (kb + 1 < k_chunks) ? q_ptr_hi[(size_t)(kb + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        __half dh_nxt = (kb + 1 < k_chunks) ? d_ptr[(size_t)(kb + 1) * 128u] : __float2half(0.0f);
        wmma_i8_v ci0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i8_v ci1 = {0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t* xk0 = xq_row0 + (size_t)kb * 32u;
        const int32_t* xk1 = xq_row1 + (size_t)kb * 32u;
        uint32_t pl0 = qv_lo_cur.x, pl1 = qv_lo_cur.y, pl2 = qv_lo_cur.z, pl3 = qv_lo_cur.w;
        uint32_t ph0 = qv_hi_cur.x, ph1 = qv_hi_cur.y, ph2 = qv_hi_cur.z, ph3 = qv_hi_cur.w;
        {
            wmma_i4_v bf = {(int32_t)(pl0 & 0x03030303u), (int32_t)(pl1 & 0x03030303u), (int32_t)(ph0 & 0x03030303u), (int32_t)(ph1 & 0x03030303u)};
            ci0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk0[0], xk0[1], xk0[2], xk0[3]}, bf, ci0);
            ci1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk1[0], xk1[1], xk1[2], xk1[3]}, bf, ci1);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl0 >> 2) & 0x03030303u), (int32_t)((pl1 >> 2) & 0x03030303u), (int32_t)((ph0 >> 2) & 0x03030303u), (int32_t)((ph1 >> 2) & 0x03030303u)};
            ci0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk0[4], xk0[5], xk0[6], xk0[7]}, bf, ci0);
            ci1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk1[4], xk1[5], xk1[6], xk1[7]}, bf, ci1);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl0 >> 4) & 0x03030303u), (int32_t)((pl1 >> 4) & 0x03030303u), (int32_t)((ph0 >> 4) & 0x03030303u), (int32_t)((ph1 >> 4) & 0x03030303u)};
            ci0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk0[8], xk0[9], xk0[10], xk0[11]}, bf, ci0);
            ci1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk1[8], xk1[9], xk1[10], xk1[11]}, bf, ci1);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl0 >> 6) & 0x03030303u), (int32_t)((pl1 >> 6) & 0x03030303u), (int32_t)((ph0 >> 6) & 0x03030303u), (int32_t)((ph1 >> 6) & 0x03030303u)};
            ci0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk0[12], xk0[13], xk0[14], xk0[15]}, bf, ci0);
            ci1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk1[12], xk1[13], xk1[14], xk1[15]}, bf, ci1);
        }
        {
            wmma_i4_v bf = {(int32_t)(pl2 & 0x03030303u), (int32_t)(pl3 & 0x03030303u), (int32_t)(ph2 & 0x03030303u), (int32_t)(ph3 & 0x03030303u)};
            ci0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk0[16], xk0[17], xk0[18], xk0[19]}, bf, ci0);
            ci1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk1[16], xk1[17], xk1[18], xk1[19]}, bf, ci1);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl2 >> 2) & 0x03030303u), (int32_t)((pl3 >> 2) & 0x03030303u), (int32_t)((ph2 >> 2) & 0x03030303u), (int32_t)((ph3 >> 2) & 0x03030303u)};
            ci0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk0[20], xk0[21], xk0[22], xk0[23]}, bf, ci0);
            ci1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk1[20], xk1[21], xk1[22], xk1[23]}, bf, ci1);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl2 >> 4) & 0x03030303u), (int32_t)((pl3 >> 4) & 0x03030303u), (int32_t)((ph2 >> 4) & 0x03030303u), (int32_t)((ph3 >> 4) & 0x03030303u)};
            ci0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk0[24], xk0[25], xk0[26], xk0[27]}, bf, ci0);
            ci1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk1[24], xk1[25], xk1[26], xk1[27]}, bf, ci1);
        }
        {
            wmma_i4_v bf = {(int32_t)((pl2 >> 6) & 0x03030303u), (int32_t)((pl3 >> 6) & 0x03030303u), (int32_t)((ph2 >> 6) & 0x03030303u), (int32_t)((ph3 >> 6) & 0x03030303u)};
            ci0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk0[28], xk0[29], xk0[30], xk0[31]}, bf, ci0);
            ci1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk1[28], xk1[29], xk1[30], xk1[31]}, bf, ci1);
        }
        float dw = __half2float(dh_cur);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt0 = half * 8 + i;
            size_t sid0 = (size_t)lt0 * (size_t)k_chunks + (size_t)kb;
            acc0[i] = fmaf(dw * xd128[sid0], (float)ci0[i] - x15_128[sid0], acc0[i]);
            int lt1 = 16 + lt0;
            if (lt1 < nt) {
                size_t sid1 = (size_t)lt1 * (size_t)k_chunks + (size_t)kb;
                acc1[i] = fmaf(dw * xd128[sid1], (float)ci1[i] - x15_128[sid1], acc1[i]);
            }
        }
        qv_lo_cur = qv_lo_nxt;
        qv_hi_cur = qv_hi_nxt;
        dh_cur = dh_nxt;
    }
#else
    const int2* xq_row0 = reinterpret_cast<const int2*>(xq128 + (size_t)col * (size_t)k_chunks * 32u) + half;
    int t_load1 = (16 + col < nt) ? (16 + col) : 0;
    const int2* xq_row1 = reinterpret_cast<const int2*>(xq128 + (size_t)t_load1 * (size_t)k_chunks * 32u) + half;
    const uint4* q_ptr = q2_q + (nb_chunk_base * 8u + (size_t)wid) * 32u + lane;
    const __half* d_ptr = q2_d + nb_chunk_base * 128u + (size_t)wid * 16u + col;
    uint4 qv_cur = q_ptr[0];
    __half dh_cur = d_ptr[0];
#pragma unroll 1
    for (int kb = 0; kb < k_chunks; ++kb) {
        uint4 qv_nxt = (kb + 1 < k_chunks) ? q_ptr[(size_t)(kb + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        __half dh_nxt = (kb + 1 < k_chunks) ? d_ptr[(size_t)(kb + 1) * 128u] : __float2half(0.0f);
        const int2* xk0 = xq_row0 + (size_t)kb * 16u;
        const int2* xk1 = xq_row1 + (size_t)kb * 16u;
        uint32_t pa[2] = {qv_cur.x, qv_cur.z};
        uint32_t pb[2] = {qv_cur.y, qv_cur.w};
        float dw = __half2float(dh_cur);
        {
            wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
            for (int s = 0; s < 2; ++s) {
                uint32_t q0 = pa[s], q1 = pb[s];
                int o = s * 8;
                { int2 v = xk0[o + 0]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)(q0 & 0x03030303u), (int32_t)(q1 & 0x03030303u)}), ci, false); }
                { int2 v = xk0[o + 2]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)((q0 >> 2) & 0x03030303u), (int32_t)((q1 >> 2) & 0x03030303u)}), ci, false); }
                { int2 v = xk0[o + 4]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)((q0 >> 4) & 0x03030303u), (int32_t)((q1 >> 4) & 0x03030303u)}), ci, false); }
                { int2 v = xk0[o + 6]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)((q0 >> 6) & 0x03030303u), (int32_t)((q1 >> 6) & 0x03030303u)}), ci, false); }
            }
            if (use_sm_scale) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int lt0 = half * 8 + i;
                    acc0[i] = fmaf(dw * sm.s.xd[lt0][kb], (float)ci[i] - sm.s.x15[lt0][kb], acc0[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int lt0 = half * 8 + i;
                    size_t sid0 = (size_t)lt0 * (size_t)k_chunks + (size_t)kb;
                    acc0[i] = fmaf(dw * xd128[sid0], (float)ci[i] - x15_128[sid0], acc0[i]);
                }
            }
        }
        {
            wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
            for (int s = 0; s < 2; ++s) {
                uint32_t q0 = pa[s], q1 = pb[s];
                int o = s * 8;
                { int2 v = xk1[o + 0]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)(q0 & 0x03030303u), (int32_t)(q1 & 0x03030303u)}), ci, false); }
                { int2 v = xk1[o + 2]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)((q0 >> 2) & 0x03030303u), (int32_t)((q1 >> 2) & 0x03030303u)}), ci, false); }
                { int2 v = xk1[o + 4]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)((q0 >> 4) & 0x03030303u), (int32_t)((q1 >> 4) & 0x03030303u)}), ci, false); }
                { int2 v = xk1[o + 6]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)((q0 >> 6) & 0x03030303u), (int32_t)((q1 >> 6) & 0x03030303u)}), ci, false); }
            }
            if (use_sm_scale) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int lt1 = 16 + half * 8 + i;
                    if (lt1 < nt) acc1[i] = fmaf(dw * sm.s.xd[lt1][kb], (float)ci[i] - sm.s.x15[lt1][kb], acc1[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int lt1 = 16 + half * 8 + i;
                    if (lt1 < nt) {
                        size_t sid1 = (size_t)lt1 * (size_t)k_chunks + (size_t)kb;
                        acc1[i] = fmaf(dw * xd128[sid1], (float)ci[i] - x15_128[sid1], acc1[i]);
                    }
                }
            }
        }
        qv_cur = qv_nxt;
        dh_cur = dh_nxt;
    }
#endif

    if (use_sm_scale) __syncthreads();
    for (int p = 0; p < 2; ++p) {
        int m_base = p * 16;
        int m_cnt = (p == 0) ? 16 : (nt - 16);
        if (p == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.sc[half * 8 + i][wid * 16 + col] = acc0[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lt = half * 8 + i;
                if (lt < m_cnt) sm.sc[lt][wid * 16 + col] = acc1[i];
            }
        }
        __syncthreads();
        int total_tasks = m_cnt * 4;
        for (int idx = wid; idx < total_tasks; idx += 8) {
            int lm = idx >> 2;
            int m = m_base + lm;
            int sub_t = idx & 3;
            int tile = nb * 4 + sub_t;
            if (tile >= n_tiles) continue;
            int row_base = tile * 32;
            int r = row_base + lane;
            bool valid = (r < n_eff);
            float v = valid ? sm.sc[lm][sub_t * 32 + lane] : -1e30f;
            float tmax = q2u_warp_max32(v);
            float tsum = 0.0f;
            if constexpr (NEED_CONF) {
                tsum = s_warp_sum32(valid ? expf(v - tmax) : 0.0f);
            }
            float v1 = tmax;
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
            uint64_t m1 = (__ballot(valid && v == v1) >> (tid & 32)) & 0xFFFFFFFFULL;
#else
            uint64_t m1 = (uint64_t)__ballot(valid && v == v1) & 0xFFFFFFFFULL;
#endif
            int i1 = (m1 != 0ULL) ? (__ffsll((long long)m1) - 1) : 0;
            float v_rem = (valid && lane != i1) ? v : -1e30f;
            float v2 = q2u_warp_max32(v_rem);
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
            uint64_t m2 = (__ballot(valid && lane != i1 && v_rem == v2) >> (tid & 32)) & 0xFFFFFFFFULL;
#else
            uint64_t m2 = (uint64_t)__ballot(valid && lane != i1 && v_rem == v2) & 0xFFFFFFFFULL;
#endif
            int i2 = (m2 != 0ULL) ? (__ffsll((long long)m2) - 1) : i1;
            if (lane == 0) {
                size_t base = ((size_t)m * (size_t)n_tiles + (size_t)tile) * 2u;
                cand_scores[base + 0] = v1;
                cand_ids[base + 0] = row_base + i1;
                cand_scores[base + 1] = v2;
                cand_ids[base + 1] = row_base + i2;
                tile_max[(size_t)m * (size_t)n_tiles + (size_t)tile] = tmax;
                if constexpr (NEED_CONF) {
                    tile_sum[(size_t)m * (size_t)n_tiles + (size_t)tile] = tsum;
                }
            }
        }
        if (p == 0) __syncthreads();
    }
}

template <bool NEED_CONF>
__global__ __launch_bounds__(256, 2) void rad_q2u_screen_wmma_b33_64_k(
    const uint4* __restrict__ q2_q,
    const __half* __restrict__ q2_d,
    const int32_t* __restrict__ xq128,
    const float* __restrict__ xd128,
    const float* __restrict__ x15_128,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    float* __restrict__ tile_max,
    float* __restrict__ tile_sum,
    int n_eff, int k_chunks, int n_tiles, int nt)
{
    int nb = (int)blockIdx.x;
    if (nb * 128 >= n_eff) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    size_t nb_chunk_base = (size_t)nb * (size_t)k_chunks;
    __shared__ union {
        struct {
            float xd[64][49];
            float x15[64][49];
        } s;
        float sc[16][129];
    } sm;
    bool use_sm_scale = (k_chunks <= 48);
    if (use_sm_scale) {
        int tot_s = nt * k_chunks;
        for (int idx = tid; idx < tot_s; idx += 256) {
            int t_i = idx / k_chunks;
            int k_i = idx - t_i * k_chunks;
            sm.s.xd[t_i][k_i] = xd128[idx];
            sm.s.x15[t_i][k_i] = x15_128[idx];
        }
        __syncthreads();
    }

#if RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    const int32_t* xq_rows[4];
    xq_rows[0] = xq128 + (size_t)src_a * (size_t)k_chunks * 32u;
    xq_rows[1] = xq128 + (size_t)((16 + src_a < nt) ? (16 + src_a) : 0) * (size_t)k_chunks * 32u;
    xq_rows[2] = xq128 + (size_t)((32 + src_a < nt) ? (32 + src_a) : 0) * (size_t)k_chunks * 32u;
    xq_rows[3] = xq128 + (size_t)((48 + src_a < nt) ? (48 + src_a) : 0) * (size_t)k_chunks * 32u;
    const uint4* q_ptr_lo = q2_q + (nb_chunk_base * 8u + (size_t)wid) * 32u + col;
    const uint4* q_ptr_hi = q_ptr_lo + 16;
    const __half* d_ptr = q2_d + nb_chunk_base * 128u + (size_t)wid * 16u + col;
    uint4 qv_lo_cur = q_ptr_lo[0];
    uint4 qv_hi_cur = q_ptr_hi[0];
    __half dh_cur = d_ptr[0];
    for (int kb = 0; kb < k_chunks; ++kb) {
        uint4 qv_lo_nxt = (kb + 1 < k_chunks) ? q_ptr_lo[(size_t)(kb + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        uint4 qv_hi_nxt = (kb + 1 < k_chunks) ? q_ptr_hi[(size_t)(kb + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        __half dh_nxt = (kb + 1 < k_chunks) ? d_ptr[(size_t)(kb + 1) * 128u] : __float2half(0.0f);
        uint32_t pl0 = qv_lo_cur.x, pl1 = qv_lo_cur.y, pl2 = qv_lo_cur.z, pl3 = qv_lo_cur.w;
        uint32_t ph0 = qv_hi_cur.x, ph1 = qv_hi_cur.y, ph2 = qv_hi_cur.z, ph3 = qv_hi_cur.w;
        float dw = __half2float(dh_cur);
        for (int p = 0; p < 4; ++p) {
            if (p * 16 >= nt) break;
            const int32_t* xk = xq_rows[p] + (size_t)kb * 32u;
            wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
            { wmma_i4_v bf = {(int32_t)(pl0 & 0x03030303u), (int32_t)(pl1 & 0x03030303u), (int32_t)(ph0 & 0x03030303u), (int32_t)(ph1 & 0x03030303u)}; ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk[0], xk[1], xk[2], xk[3]}, bf, ci); }
            { wmma_i4_v bf = {(int32_t)((pl0 >> 2) & 0x03030303u), (int32_t)((pl1 >> 2) & 0x03030303u), (int32_t)((ph0 >> 2) & 0x03030303u), (int32_t)((ph1 >> 2) & 0x03030303u)}; ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk[4], xk[5], xk[6], xk[7]}, bf, ci); }
            { wmma_i4_v bf = {(int32_t)((pl0 >> 4) & 0x03030303u), (int32_t)((pl1 >> 4) & 0x03030303u), (int32_t)((ph0 >> 4) & 0x03030303u), (int32_t)((ph1 >> 4) & 0x03030303u)}; ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk[8], xk[9], xk[10], xk[11]}, bf, ci); }
            { wmma_i4_v bf = {(int32_t)((pl0 >> 6) & 0x03030303u), (int32_t)((pl1 >> 6) & 0x03030303u), (int32_t)((ph0 >> 6) & 0x03030303u), (int32_t)((ph1 >> 6) & 0x03030303u)}; ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk[12], xk[13], xk[14], xk[15]}, bf, ci); }
            { wmma_i4_v bf = {(int32_t)(pl2 & 0x03030303u), (int32_t)(pl3 & 0x03030303u), (int32_t)(ph2 & 0x03030303u), (int32_t)(ph3 & 0x03030303u)}; ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk[16], xk[17], xk[18], xk[19]}, bf, ci); }
            { wmma_i4_v bf = {(int32_t)((pl2 >> 2) & 0x03030303u), (int32_t)((pl3 >> 2) & 0x03030303u), (int32_t)((ph2 >> 2) & 0x03030303u), (int32_t)((ph3 >> 2) & 0x03030303u)}; ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk[20], xk[21], xk[22], xk[23]}, bf, ci); }
            { wmma_i4_v bf = {(int32_t)((pl2 >> 4) & 0x03030303u), (int32_t)((pl3 >> 4) & 0x03030303u), (int32_t)((ph2 >> 4) & 0x03030303u), (int32_t)((ph3 >> 4) & 0x03030303u)}; ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk[24], xk[25], xk[26], xk[27]}, bf, ci); }
            { wmma_i4_v bf = {(int32_t)((pl2 >> 6) & 0x03030303u), (int32_t)((pl3 >> 6) & 0x03030303u), (int32_t)((ph2 >> 6) & 0x03030303u), (int32_t)((ph3 >> 6) & 0x03030303u)}; ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(wmma_i4_v{xk[28], xk[29], xk[30], xk[31]}, bf, ci); }
            float* accp = (p == 0) ? acc0 : ((p == 1) ? acc1 : ((p == 2) ? acc2 : acc3));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lt = p * 16 + half * 8 + i;
                if (lt < nt) {
                    size_t sid = (size_t)lt * (size_t)k_chunks + (size_t)kb;
                    accp[i] = fmaf(dw * xd128[sid], (float)ci[i] - x15_128[sid], accp[i]);
                }
            }
        }
        qv_lo_cur = qv_lo_nxt;
        qv_hi_cur = qv_hi_nxt;
        dh_cur = dh_nxt;
    }
#else
    const int2* xq_row0 = reinterpret_cast<const int2*>(xq128 + (size_t)col * (size_t)k_chunks * 32u) + half;
    const int2* xq_row1 = reinterpret_cast<const int2*>(xq128 + (size_t)((16 + col < nt) ? (16 + col) : 0) * (size_t)k_chunks * 32u) + half;
    const int2* xq_row2 = reinterpret_cast<const int2*>(xq128 + (size_t)((32 + col < nt) ? (32 + col) : 0) * (size_t)k_chunks * 32u) + half;
    const int2* xq_row3 = reinterpret_cast<const int2*>(xq128 + (size_t)((48 + col < nt) ? (48 + col) : 0) * (size_t)k_chunks * 32u) + half;
    const uint4* q_ptr = q2_q + (nb_chunk_base * 8u + (size_t)wid) * 32u + lane;
    const __half* d_ptr = q2_d + nb_chunk_base * 128u + (size_t)wid * 16u + col;
    uint4 qv_cur = q_ptr[0];
    __half dh_cur = d_ptr[0];
    bool has3 = (nt > 48);
#pragma unroll 1
    for (int kb = 0; kb < k_chunks; ++kb) {
        uint4 qv_nxt = (kb + 1 < k_chunks) ? q_ptr[(size_t)(kb + 1) * 256u] : make_uint4(0u, 0u, 0u, 0u);
        __half dh_nxt = (kb + 1 < k_chunks) ? d_ptr[(size_t)(kb + 1) * 128u] : __float2half(0.0f);
        uint32_t pa[2] = {qv_cur.x, qv_cur.z};
        uint32_t pb[2] = {qv_cur.y, qv_cur.w};
        float dw = __half2float(dh_cur);
        auto run_chunk = [&](const int2* xk, float* accp, int t_off) {
            wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
            for (int s = 0; s < 2; ++s) {
                uint32_t q0 = pa[s], q1 = pb[s];
                int o = s * 8;
                { int2 v = xk[o + 0]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)(q0 & 0x03030303u), (int32_t)(q1 & 0x03030303u)}), ci, false); }
                { int2 v = xk[o + 2]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)((q0 >> 2) & 0x03030303u), (int32_t)((q1 >> 2) & 0x03030303u)}), ci, false); }
                { int2 v = xk[o + 4]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)((q0 >> 4) & 0x03030303u), (int32_t)((q1 >> 4) & 0x03030303u)}), ci, false); }
                { int2 v = xk[o + 6]; ci = rad_wmma_i32_16x16x16_iu8(true, (wmma_i2_v{v.x, v.y}), false, (wmma_i2_v{(int32_t)((q0 >> 6) & 0x03030303u), (int32_t)((q1 >> 6) & 0x03030303u)}), ci, false); }
            }
            if (use_sm_scale) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int lt = t_off + half * 8 + i;
                    if (lt < nt) accp[i] = fmaf(dw * sm.s.xd[lt][kb], (float)ci[i] - sm.s.x15[lt][kb], accp[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int lt = t_off + half * 8 + i;
                    if (lt < nt) {
                        size_t sid = (size_t)lt * (size_t)k_chunks + (size_t)kb;
                        accp[i] = fmaf(dw * xd128[sid], (float)ci[i] - x15_128[sid], accp[i]);
                    }
                }
            }
        };
        run_chunk(xq_row0 + (size_t)kb * 16u, acc0, 0);
        run_chunk(xq_row1 + (size_t)kb * 16u, acc1, 16);
        run_chunk(xq_row2 + (size_t)kb * 16u, acc2, 32);
        if (has3) run_chunk(xq_row3 + (size_t)kb * 16u, acc3, 48);
        qv_cur = qv_nxt;
        dh_cur = dh_nxt;
    }
#endif

    if (use_sm_scale) __syncthreads();
    for (int p = 0; p < 4; ++p) {
        int m_base = p * 16;
        int m_cnt = min(16, nt - m_base);
        if (m_cnt <= 0) break;
        const float* accp = (p == 0) ? acc0 : ((p == 1) ? acc1 : ((p == 2) ? acc2 : acc3));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < m_cnt) sm.sc[lt][wid * 16 + col] = accp[i];
        }
        __syncthreads();
        int total_tasks = m_cnt * 4;
        for (int idx = wid; idx < total_tasks; idx += 8) {
            int lm = idx >> 2;
            int m = m_base + lm;
            int sub_t = idx & 3;
            int tile = nb * 4 + sub_t;
            if (tile >= n_tiles) continue;
            int row_base = tile * 32;
            int r = row_base + lane;
            bool valid = (r < n_eff);
            float v = valid ? sm.sc[lm][sub_t * 32 + lane] : -1e30f;
            float tmax = q2u_warp_max32(v);
            float tsum = 0.0f;
            if constexpr (NEED_CONF) {
                tsum = s_warp_sum32(valid ? expf(v - tmax) : 0.0f);
            }
            float v1 = tmax;
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
            uint64_t m1 = (__ballot(valid && v == v1) >> (tid & 32)) & 0xFFFFFFFFULL;
#else
            uint64_t m1 = (uint64_t)__ballot(valid && v == v1) & 0xFFFFFFFFULL;
#endif
            int i1 = (m1 != 0ULL) ? (__ffsll((long long)m1) - 1) : 0;
            float v_rem = (valid && lane != i1) ? v : -1e30f;
            float v2 = q2u_warp_max32(v_rem);
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
            uint64_t m2 = (__ballot(valid && lane != i1 && v_rem == v2) >> (tid & 32)) & 0xFFFFFFFFULL;
#else
            uint64_t m2 = (uint64_t)__ballot(valid && lane != i1 && v_rem == v2) & 0xFFFFFFFFULL;
#endif
            int i2 = (m2 != 0ULL) ? (__ffsll((long long)m2) - 1) : i1;
            if (lane == 0) {
                size_t base = ((size_t)m * (size_t)n_tiles + (size_t)tile) * 2u;
                cand_scores[base + 0] = v1;
                cand_ids[base + 0] = row_base + i1;
                cand_scores[base + 1] = v2;
                cand_ids[base + 1] = row_base + i2;
                tile_max[(size_t)m * (size_t)n_tiles + (size_t)tile] = tmax;
                if constexpr (NEED_CONF) {
                    tile_sum[(size_t)m * (size_t)n_tiles + (size_t)tile] = tsum;
                }
            }
        }
        if (p < 3) __syncthreads();
    }
}

__global__ void rad_q2u_gather_subset_k(
    const uint8_t* __restrict__ q2_full,
    const int* __restrict__ sub_ids,
    uint8_t* __restrict__ q2_sub,
    int n_sub, int start_idx, int row_u4)
{
    int idx = start_idx + (int)blockIdx.x;
    if (idx >= n_sub) return;
    int src_row = sub_ids[idx];
    const uint4* sp = reinterpret_cast<const uint4*>(q2_full + (size_t)src_row * (size_t)row_u4 * 16u);
    uint4* dp = reinterpret_cast<uint4*>(q2_sub + (size_t)idx * (size_t)row_u4 * 16u);
    for (int i = threadIdx.x; i < row_u4; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

__global__ void rad_q2u_gather_wmma_sub_k(
    const uint4* __restrict__ src_q,
    const __half* __restrict__ src_d,
    const int* __restrict__ sub_ids,
    uint4* __restrict__ dst_q,
    __half* __restrict__ dst_d,
    int n_sub, int k_chunks)
{
    int nb = (int)blockIdx.x;
    int kb = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int dst_row = nb * 128 + tid;
    int wid = tid >> 4;
    int col = tid & 15;
    size_t dd_idx = ((size_t)nb * (size_t)k_chunks + (size_t)kb) * 128u + (size_t)tid;
    size_t dq_base = (((size_t)nb * (size_t)k_chunks + (size_t)kb) * 8u + (size_t)wid) * 32u + (size_t)col;
    if (dst_row >= n_sub) {
        dst_d[dd_idx] = __float2half(0.0f);
        dst_q[dq_base] = make_uint4(0u, 0u, 0u, 0u);
        dst_q[dq_base + 16u] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    int src_row = sub_ids[dst_row];
    int s_nb = src_row >> 7;
    int s_tid = src_row & 127;
    int s_wid = s_tid >> 4;
    int s_col = s_tid & 15;
    size_t sd_idx = ((size_t)s_nb * (size_t)k_chunks + (size_t)kb) * 128u + (size_t)s_tid;
    size_t sq_base = (((size_t)s_nb * (size_t)k_chunks + (size_t)kb) * 8u + (size_t)s_wid) * 32u + (size_t)s_col;
    dst_d[dd_idx] = src_d[sd_idx];
    dst_q[dq_base] = src_q[sq_base];
    dst_q[dq_base + 16u] = src_q[sq_base + 16u];
}

template <int NT, bool NEED_CONF>
__global__ void rad_q2u_screen_topk_k(
    const uint8_t* __restrict__ q2w,
    const q8_1_blk* __restrict__ Xq,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    float* __restrict__ tile_max,
    float* __restrict__ tile_sum,
    int n_eff, int nblk, int n_tiles)
{
    int tile = (int)blockIdx.x;
    int row_base = tile * 32;
    if (row_base >= n_eff) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    size_t rbytes = q2u_row_bytes(nblk);

    const uint2* wq[4];
    const __half* wd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int r = min(row_base + wid * 4 + j, n_eff - 1);
        const uint8_t* rp = q2w + (size_t)r * rbytes;
        wq[j] = reinterpret_cast<const uint2*>(rp);
        wd[j] = reinterpret_cast<const __half*>(rp + (size_t)nblk * 8u);
    }

    float a0[NT], a1[NT], a2[NT], a3[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f;
    }

    if constexpr (NT == 1) {
        for (int bi = lane; bi < nblk; bi += 32) {
            q8_1_blk xb = Xq[bi];
            a0[0] += q2u_dot_blk(wq[0][bi], __half2float(wd[0][bi]), xb);
            a1[0] += q2u_dot_blk(wq[1][bi], __half2float(wd[1][bi]), xb);
            a2[0] += q2u_dot_blk(wq[2][bi], __half2float(wd[2][bi]), xb);
            a3[0] += q2u_dot_blk(wq[3][bi], __half2float(wd[3][bi]), xb);
        }
    } else {
        __shared__ q8_1_blk smx[NT][32];
        for (int b0 = 0; b0 < nblk; b0 += 32) {
            int bi = b0 + lane;
            for (int m = wid; m < NT; m += 8) {
                if (bi < nblk) smx[m][lane] = Xq[(size_t)m * nblk + bi];
            }
            __syncthreads();
            if (bi < nblk) {
                uint2 q0 = wq[0][bi], q1 = wq[1][bi], q2 = wq[2][bi], q3 = wq[3][bi];
                float d0 = __half2float(wd[0][bi]), d1 = __half2float(wd[1][bi]);
                float d2 = __half2float(wd[2][bi]), d3 = __half2float(wd[3][bi]);
#pragma unroll
                for (int m = 0; m < NT; ++m) {
                    q8_1_blk xb = smx[m][lane];
                    a0[m] += q2u_dot_blk(q0, d0, xb);
                    a1[m] += q2u_dot_blk(q1, d1, xb);
                    a2[m] += q2u_dot_blk(q2, d2, xb);
                    a3[m] += q2u_dot_blk(q3, d3, xb);
                }
            }
            __syncthreads();
        }
    }

    __shared__ float sm_sc[NT][32];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = s_warp_sum32(a0[m]);
        float v1 = s_warp_sum32(a1[m]);
        float v2 = s_warp_sum32(a2[m]);
        float v3 = s_warp_sum32(a3[m]);
        if (lane == 0) {
            int o = wid * 4;
            sm_sc[m][o + 0] = v0;
            sm_sc[m][o + 1] = v1;
            sm_sc[m][o + 2] = v2;
            sm_sc[m][o + 3] = v3;
        }
    }
    __syncthreads();

    for (int m = wid; m < NT; m += 8) {
        int r = row_base + lane;
        bool valid = (r < n_eff);
        float v = valid ? sm_sc[m][lane] : -1e30f;
        float tmax = q2u_warp_max32(v);
        float tsum = 0.0f;
        if constexpr (NEED_CONF) {
            tsum = s_warp_sum32(valid ? expf(v - tmax) : 0.0f);
        }

        float v1 = tmax;
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
        uint64_t m1 = (__ballot(valid && v == v1) >> (tid & 32)) & 0xFFFFFFFFULL;
#else
        uint64_t m1 = (uint64_t)__ballot(valid && v == v1) & 0xFFFFFFFFULL;
#endif
        int i1 = (m1 != 0ULL) ? (__ffsll((long long)m1) - 1) : 0;

        float v_rem = (valid && lane != i1) ? v : -1e30f;
        float v2 = q2u_warp_max32(v_rem);
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
        uint64_t m2 = (__ballot(valid && lane != i1 && v_rem == v2) >> (tid & 32)) & 0xFFFFFFFFULL;
#else
        uint64_t m2 = (uint64_t)__ballot(valid && lane != i1 && v_rem == v2) & 0xFFFFFFFFULL;
#endif
        int i2 = (m2 != 0ULL) ? (__ffsll((long long)m2) - 1) : i1;

        if (lane == 0) {
            size_t base = ((size_t)m * n_tiles + (size_t)tile) * 2u;
            cand_scores[base + 0] = v1;
            cand_ids[base + 0] = row_base + i1;
            cand_scores[base + 1] = v2;
            cand_ids[base + 1] = row_base + i2;
            tile_max[(size_t)m * n_tiles + (size_t)tile] = tmax;
            if constexpr (NEED_CONF) {
                tile_sum[(size_t)m * n_tiles + (size_t)tile] = tsum;
            }
        }
    }
}

template <int NT, bool NEED_CONF>
__global__ void rad_q2u_screen_topk_lv_k(
    const uint8_t* __restrict__ q2w,
    const q8_1_blk* __restrict__ Xq,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    float* __restrict__ tile_max,
    float* __restrict__ tile_sum,
    int n_eff, int nblk, int n_tiles)
{
    int tile = (int)blockIdx.x;
    int row_base = tile * 32;
    if (row_base >= n_eff) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    size_t rbytes = q2u_row_bytes(nblk);

    int r0 = min(row_base + wid * 2 + 0, n_eff - 1);
    int r1 = min(row_base + wid * 2 + 1, n_eff - 1);
    const uint8_t* rp0 = q2w + (size_t)r0 * rbytes;
    const uint8_t* rp1 = q2w + (size_t)r1 * rbytes;
    const uint2* wq0 = reinterpret_cast<const uint2*>(rp0);
    const uint2* wq1 = reinterpret_cast<const uint2*>(rp1);
    const __half* wd0 = reinterpret_cast<const __half*>(rp0 + (size_t)nblk * 8u);
    const __half* wd1 = reinterpret_cast<const __half*>(rp1 + (size_t)nblk * 8u);

    float a0[NT], a1[NT];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        a0[m] = 0.0f; a1[m] = 0.0f;
    }

    __shared__ q8_1_blk smx[NT][32];
    uint2 q0_cur = (lane < nblk) ? wq0[lane] : make_uint2(0, 0);
    uint2 q1_cur = (lane < nblk) ? wq1[lane] : make_uint2(0, 0);
    float d0_cur = (lane < nblk) ? __half2float(wd0[lane]) : 0.0f;
    float d1_cur = (lane < nblk) ? __half2float(wd1[lane]) : 0.0f;
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        int bi_n = b0 + 32 + lane;
        for (int m = wid; m < NT; m += 16) {
            if (bi < nblk) smx[m][lane] = Xq[(size_t)m * nblk + bi];
        }
        __syncthreads();
        uint2 q0_nxt = (bi_n < nblk) ? wq0[bi_n] : make_uint2(0, 0);
        uint2 q1_nxt = (bi_n < nblk) ? wq1[bi_n] : make_uint2(0, 0);
        float d0_nxt = (bi_n < nblk) ? __half2float(wd0[bi_n]) : 0.0f;
        float d1_nxt = (bi_n < nblk) ? __half2float(wd1[bi_n]) : 0.0f;
        if (bi < nblk) {
            uint2 q0 = q0_cur, q1 = q1_cur;
            float d0 = d0_cur, d1 = d1_cur;
            int32_t a0_0 = (int32_t)(q0.x & 0x03030303u), a0_1 = (int32_t)((q0.x >> 2) & 0x03030303u);
            int32_t a0_2 = (int32_t)((q0.x >> 4) & 0x03030303u), a0_3 = (int32_t)((q0.x >> 6) & 0x03030303u);
            int32_t a0_4 = (int32_t)(q0.y & 0x03030303u), a0_5 = (int32_t)((q0.y >> 2) & 0x03030303u);
            int32_t a0_6 = (int32_t)((q0.y >> 4) & 0x03030303u), a0_7 = (int32_t)((q0.y >> 6) & 0x03030303u);
            int32_t a1_0 = (int32_t)(q1.x & 0x03030303u), a1_1 = (int32_t)((q1.x >> 2) & 0x03030303u);
            int32_t a1_2 = (int32_t)((q1.x >> 4) & 0x03030303u), a1_3 = (int32_t)((q1.x >> 6) & 0x03030303u);
            int32_t a1_4 = (int32_t)(q1.y & 0x03030303u), a1_5 = (int32_t)((q1.y >> 2) & 0x03030303u);
            int32_t a1_6 = (int32_t)((q1.y >> 4) & 0x03030303u), a1_7 = (int32_t)((q1.y >> 6) & 0x03030303u);
#pragma unroll
            for (int m = 0; m < NT; ++m) {
                q8_1_blk xb = smx[m][lane];
                int32_t s0a = 0, s0b = 0, s1a = 0, s1b = 0;
                s0a = rad_sudot4(false, a0_0, true, xb.q[0], s0a, false);
                s1a = rad_sudot4(false, a1_0, true, xb.q[0], s1a, false);
                s0b = rad_sudot4(false, a0_1, true, xb.q[1], s0b, false);
                s1b = rad_sudot4(false, a1_1, true, xb.q[1], s1b, false);
                s0a = rad_sudot4(false, a0_2, true, xb.q[2], s0a, false);
                s1a = rad_sudot4(false, a1_2, true, xb.q[2], s1a, false);
                s0b = rad_sudot4(false, a0_3, true, xb.q[3], s0b, false);
                s1b = rad_sudot4(false, a1_3, true, xb.q[3], s1b, false);
                s0a = rad_sudot4(false, a0_4, true, xb.q[4], s0a, false);
                s1a = rad_sudot4(false, a1_4, true, xb.q[4], s1a, false);
                s0b = rad_sudot4(false, a0_5, true, xb.q[5], s0b, false);
                s1b = rad_sudot4(false, a1_5, true, xb.q[5], s1b, false);
                s0a = rad_sudot4(false, a0_6, true, xb.q[6], s0a, false);
                s1a = rad_sudot4(false, a1_6, true, xb.q[6], s1a, false);
                s0b = rad_sudot4(false, a0_7, true, xb.q[7], s0b, false);
                s1b = rad_sudot4(false, a1_7, true, xb.q[7], s1b, false);
                float x15 = 1.5f * (float)xb.s;
                a0[m] = fmaf(d0 * xb.d, (float)(s0a + s0b) - x15, a0[m]);
                a1[m] = fmaf(d1 * xb.d, (float)(s1a + s1b) - x15, a1[m]);
            }
        }
        q0_cur = q0_nxt; q1_cur = q1_nxt; d0_cur = d0_nxt; d1_cur = d1_nxt;
        __syncthreads();
    }

    __shared__ float sm_sc[NT][32];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = s_warp_sum32(a0[m]);
        float v1 = s_warp_sum32(a1[m]);
        if (lane == 0) {
            sm_sc[m][wid * 2 + 0] = v0;
            sm_sc[m][wid * 2 + 1] = v1;
        }
    }
    __syncthreads();

    if (wid < NT) {
        int m = wid;
        int r = row_base + lane;
        bool valid = (r < n_eff);
        float v = valid ? sm_sc[m][lane] : -1e30f;
        float tmax = q2u_warp_max32(v);
        float tsum = 0.0f;
        if constexpr (NEED_CONF) {
            tsum = s_warp_sum32(valid ? expf(v - tmax) : 0.0f);
        }

        float v1 = tmax;
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
        uint64_t m1 = (__ballot(valid && v == v1) >> (tid & 32)) & 0xFFFFFFFFULL;
#else
        uint64_t m1 = (uint64_t)__ballot(valid && v == v1) & 0xFFFFFFFFULL;
#endif
        int i1 = (m1 != 0ULL) ? (__ffsll((long long)m1) - 1) : 0;

        float v_rem = (valid && lane != i1) ? v : -1e30f;
        float v2 = q2u_warp_max32(v_rem);
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
        uint64_t m2 = (__ballot(valid && lane != i1 && v_rem == v2) >> (tid & 32)) & 0xFFFFFFFFULL;
#else
        uint64_t m2 = (uint64_t)__ballot(valid && lane != i1 && v_rem == v2) & 0xFFFFFFFFULL;
#endif
        int i2 = (m2 != 0ULL) ? (__ffsll((long long)m2) - 1) : i1;

        if (lane == 0) {
            size_t base = ((size_t)m * n_tiles + (size_t)tile) * 2u;
            cand_scores[base + 0] = v1;
            cand_ids[base + 0] = row_base + i1;
            cand_scores[base + 1] = v2;
            cand_ids[base + 1] = row_base + i2;
            tile_max[(size_t)m * n_tiles + (size_t)tile] = tmax;
            if constexpr (NEED_CONF) {
                tile_sum[(size_t)m * n_tiles + (size_t)tile] = tsum;
            }
        }
    }
}

static __device__ __forceinline__ float q2u_prng_u01(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return (float)(x >> 40) * (1.0f / 16777216.0f);
}

__global__ void rad_q2u_rescore_exact_k(
    const uint8_t* __restrict__ w_exact_q8,
    const q8_1_blk* __restrict__ Xq,
    const float* __restrict__ cand_scores,
    const int* __restrict__ cand_ids,
    const float* __restrict__ tile_max,
    const float* __restrict__ tile_sum,
    const int* __restrict__ sub_ids,
    int* __restrict__ tok_out,
    float* __restrict__ conf_out,
    int n_tiles, int nblk, int target_m, int w_fmt,
    float softcap, float temp, int top_k, float top_p, float min_p, uint64_t seed)
{
    int m = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float sm_red[16];
    __shared__ int sm_wid[16];
    __shared__ int sm_hist[256];
    __shared__ int sm_cands[512];
    __shared__ float sm_exact[512];
    __shared__ float sm_top_v[64];
    __shared__ int sm_top_i[64];
    __shared__ float sm_probs[64];
    __shared__ int sm_cnt;
    __shared__ int sm_cut_bin;
    __shared__ float sm_gmax;
    __shared__ float sm_gsum;

    const float* tm_p = tile_max + (size_t)m * n_tiles;
    const float* ts_p = tile_sum + (size_t)m * n_tiles;
    float lmax = -1e30f;
    for (int ti = tid; ti < n_tiles; ti += 512) {
        lmax = fmaxf(lmax, tm_p[ti]);
    }
    lmax = q2u_warp_max32(lmax);
    if (lane == 0) sm_red[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? sm_red[lane] : -1e30f;
        v = q2u_warp_max32(v);
        if (lane == 0) sm_gmax = v;
    }
    __syncthreads();
    float gmax = sm_gmax;

    if (conf_out && top_k != -16) {
        float lsum = 0.0f;
        for (int ti = tid; ti < n_tiles; ti += 512) {
            lsum += ts_p[ti] * expf(tm_p[ti] - gmax);
        }
        lsum = s_warp_sum32(lsum);
        if (lane == 0) sm_red[wid] = lsum;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 16) ? sm_red[lane] : 0.0f;
            v = s_warp_sum32(v);
            if (lane == 0) sm_gsum = v;
        }
    } else if (tid == 0) {
        sm_gsum = 1.0f;
    }
    if (tid < 256) sm_hist[tid] = 0;
    if (tid == 0) sm_cnt = 0;
    __syncthreads();

    int n_cands_in = n_tiles * 2;
    const float* cs_p = cand_scores + (size_t)m * n_cands_in;
    const int* ci_p = cand_ids + (size_t)m * n_cands_in;
    for (int i = tid; i < n_cands_in; i += 512) {
        float sc = cs_p[i];
        int bin = (sc > -1e20f) ? (int)((gmax - sc) * 8.0f) : 255;
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        atomicAdd(&sm_hist[bin], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int cb = 255;
        for (int b = 0; b < 256; ++b) {
            acc += sm_hist[b];
            if (acc >= target_m) {
                cb = b;
                break;
            }
        }
        sm_cut_bin = cb;
    }
    __syncthreads();
    int cut_bin = sm_cut_bin;

    for (int i = tid; i < n_cands_in; i += 512) {
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = (int)((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin < cut_bin) {
            int dst = atomicAdd(&sm_cnt, 1);
            if (dst < 512) {
                int rid = ci_p[i];
                sm_cands[dst] = sub_ids ? sub_ids[rid] : rid;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < n_cands_in; i += 512) {
        if (sm_cnt >= 512) break;
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = (int)((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin == cut_bin) {
            int dst = atomicAdd(&sm_cnt, 1);
            if (dst < 512) {
                int rid = ci_p[i];
                sm_cands[dst] = sub_ids ? sub_ids[rid] : rid;
            }
        }
    }
    __syncthreads();

    int n_cand = sm_cnt;
    if (n_cand > 512) n_cand = 512;
    if (n_cand <= 0) {
        if (tid == 0) {
            tok_out[m] = 0;
            if (conf_out) conf_out[m] = 0.0f;
        }
        return;
    }

    size_t row_rb = (w_fmt == 4) ? q4_soa_row_bytes(nblk) : ((size_t)nblk * 34u);
    const q8_1_blk* xrow = Xq + (size_t)m * nblk;
    for (int ci = wid; ci < n_cand; ci += 16) {
        int row = sm_cands[ci];
        const uint8_t* rp = w_exact_q8 + (size_t)row * row_rb;
        float acc = 0.0f;
        if (w_fmt == 4) {
            for (int bi = lane; bi < nblk; bi += 32) {
                acc += q2u_dot_exact_q4_soa_blk(rp, nblk, bi, xrow[bi]);
            }
        } else {
            for (int bi = lane; bi < nblk; bi += 32) {
                acc += q2u_dot_exact_q8_blk(rp + (size_t)bi * 34u, xrow[bi]);
            }
        }
        float val = s_warp_sum32(acc);
        if (lane == 0) {
            if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
            sm_exact[ci] = val;
        }
    }
    __syncthreads();

    if (top_k == -16) {
        float my_v = (tid < n_cand) ? sm_exact[tid] : -1e30f;
        int my_id = (tid < n_cand) ? sm_cands[tid] : 0x7fffffff;
        for (int r = 0; r < 16; ++r) {
            float bv = my_v;
            int bi = my_id;
            int bs = tid;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                int oi = __shfl_xor(bi, off, 32);
                int os = __shfl_xor(bs, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bs = os;
                }
            }
            if (lane == 0) {
                sm_red[wid] = bv;
                sm_wid[wid] = bs;
            }
            __syncthreads();
            if (wid == 0) {
                float wv = (lane < 16) ? sm_red[lane] : -1e30f;
                int ws = (lane < 16) ? sm_wid[lane] : 0;
                int wi = (lane < 16 && ws < n_cand) ? sm_cands[ws] : 0x7fffffff;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor(wv, off, 32);
                    int oi = __shfl_xor(wi, off, 32);
                    int os = __shfl_xor(ws, off, 32);
                    if (ov > wv || (ov == wv && oi < wi)) {
                        wv = ov;
                        wi = oi;
                        ws = os;
                    }
                }
                if (lane == 0) {
                    sm_top_v[r] = wv;
                    sm_top_i[r] = (wv > -1e29f) ? wi : 0;
                    sm_cut_bin = ws;
                }
            }
            __syncthreads();
            if (tid == sm_cut_bin) {
                my_v = -1e30f;
                my_id = 0x7fffffff;
            }
        }
        if (tid < 16) {
            int out_base = m * 16;
            tok_out[out_base + tid] = sm_top_i[tid];
            if (conf_out) conf_out[out_base + tid] = sm_top_v[tid];
        }
        return;
    }

    if (temp <= 1e-5f) {
        float bval = (tid < n_cand) ? sm_exact[tid] : -1e30f;
        int bid = (tid < n_cand) ? sm_cands[tid] : 0x7fffffff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bval, off, 32);
            int oi = __shfl_xor(bid, off, 32);
            if (ov > bval || (ov == bval && oi < bid)) {
                bval = ov;
                bid = oi;
            }
        }
        if (lane == 0) {
            sm_red[wid] = bval;
            sm_wid[wid] = bid;
        }
        __syncthreads();
        if (wid == 0) {
            float fv = (lane < 16) ? sm_red[lane] : -1e30f;
            int fi = (lane < 16) ? sm_wid[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor(fv, off, 32);
                int oi = __shfl_xor(fi, off, 32);
                if (ov > fv || (ov == fv && oi < fi)) {
                    fv = ov;
                    fi = oi;
                }
            }
            if (lane == 0) {
                tok_out[m] = fi;
                if (conf_out) {
                    float p = expf(fv - gmax) / fmaxf(sm_gsum, 1e-12f);
                    conf_out[m] = p > 1.0f ? 1.0f : (p < 0.0f ? 0.0f : p);
                }
            }
        }
        return;
    }

    if (tid == 0) {
        int eff_k = (top_k > 0 && top_k < n_cand) ? top_k : n_cand;
        if (eff_k > 64) eff_k = 64;
        for (int k = 0; k < eff_k; ++k) {
            sm_top_v[k] = -1e30f;
            sm_top_i[k] = -1;
        }
        for (int ci = 0; ci < n_cand; ++ci) {
            float v = sm_exact[ci];
            int rid = sm_cands[ci];
            if (v > sm_top_v[eff_k - 1]) {
                int pos = eff_k - 1;
                while (pos > 0 && (v > sm_top_v[pos - 1] || (v == sm_top_v[pos - 1] && rid < sm_top_i[pos - 1]))) {
                    sm_top_v[pos] = sm_top_v[pos - 1];
                    sm_top_i[pos] = sm_top_i[pos - 1];
                    --pos;
                }
                sm_top_v[pos] = v;
                sm_top_i[pos] = rid;
            }
        }
        float max_v = sm_top_v[0];
        float inv_t = 1.0f / temp;
        float psum = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            if (sm_top_i[k] < 0) { sm_probs[k] = 0.0f; continue; }
            float p = expf((sm_top_v[k] - max_v) * inv_t);
            sm_probs[k] = p;
            psum += p;
        }
        float inv_s = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
        float p0_max = sm_probs[0] * inv_s;
        float min_thr = (min_p > 0.0f) ? (min_p * p0_max) : 0.0f;
        float cum = 0.0f;
        int keep = 0;
        for (int k = 0; k < eff_k; ++k) {
            if (sm_top_i[k] < 0) break;
            float pk = sm_probs[k] * inv_s;
            if (k > 0 && min_thr > 0.0f && pk < min_thr) break;
            sm_probs[k] = pk;
            cum += pk;
            keep = k + 1;
            if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
        }
        uint64_t row_seed = seed ^ ((uint64_t)m * 0x9e3779b97f4a7c15ULL);
        float best_score = -1.0f;
        int chosen = sm_top_i[0];
        float chosen_v = sm_top_v[0];
        for (int k = 0; k < keep; ++k) {
            if (sm_probs[k] <= 0.0f) continue;
            float u = q2u_prng_u01(row_seed ^ ((uint64_t)(uint32_t)sm_top_i[k] * 0xbf58476d1ce4e5b9ULL));
            u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
            float sc = sm_probs[k] / (-logf(u));
            if (sc > best_score) {
                best_score = sc;
                chosen = sm_top_i[k];
                chosen_v = sm_top_v[k];
            }
        }
        tok_out[m] = chosen;
        if (conf_out) {
            float p = expf(chosen_v - gmax) / fmaxf(sm_gsum, 1e-12f);
            conf_out[m] = p > 1.0f ? 1.0f : (p < 0.0f ? 0.0f : p);
        }
    }
}

struct Q2uRowSampleParam {
    int row_idx;
    int top_k;
    float temp;
    float top_p;
    float min_p;
    int target_m;
    uint64_t seed;
};

__global__ void rad_q2u_rescore_exact_multi_k(
    const uint8_t* __restrict__ w_exact_q8,
    const q8_1_blk* __restrict__ Xq,
    const float* __restrict__ cand_scores,
    const int* __restrict__ cand_ids,
    const float* __restrict__ tile_max,
    const float* __restrict__ tile_sum,
    const Q2uRowSampleParam* __restrict__ params,
    int* __restrict__ tok_out,
    int n_tiles, int nblk, int w_fmt, float softcap)
{
    int bi_idx = (int)blockIdx.x;
    Q2uRowSampleParam prm = params[bi_idx];
    int m = prm.row_idx;
    float temp = prm.temp;
    int top_k = prm.top_k;
    float top_p = prm.top_p;
    float min_p = prm.min_p;
    int target_m = prm.target_m;
    uint64_t seed = prm.seed;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float sm_red[16];
    __shared__ int sm_wid[16];
    __shared__ int sm_hist[256];
    __shared__ int sm_cands[512];
    __shared__ float sm_exact[512];
    __shared__ float sm_top_v[64];
    __shared__ int sm_top_i[64];
    __shared__ float sm_probs[64];
    __shared__ int sm_cnt;
    __shared__ int sm_cut_bin;
    __shared__ float sm_gmax;

    const float* tm_p = tile_max + (size_t)m * n_tiles;
    float lmax = -1e30f;
    for (int ti = tid; ti < n_tiles; ti += 512) {
        lmax = fmaxf(lmax, tm_p[ti]);
    }
    lmax = q2u_warp_max32(lmax);
    if (lane == 0) sm_red[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? sm_red[lane] : -1e30f;
        v = q2u_warp_max32(v);
        if (lane == 0) sm_gmax = v;
    }
    if (tid < 256) sm_hist[tid] = 0;
    if (tid == 0) sm_cnt = 0;
    __syncthreads();
    float gmax = sm_gmax;

    int n_cands_in = n_tiles * 2;
    const float* cs_p = cand_scores + (size_t)m * n_cands_in;
    const int* ci_p = cand_ids + (size_t)m * n_cands_in;
    for (int i = tid; i < n_cands_in; i += 512) {
        float sc = cs_p[i];
        int bin = (sc > -1e20f) ? (int)((gmax - sc) * 8.0f) : 255;
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        atomicAdd(&sm_hist[bin], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        int cb = 255;
        for (int b = 0; b < 256; ++b) {
            acc += sm_hist[b];
            if (acc >= target_m) {
                cb = b;
                break;
            }
        }
        sm_cut_bin = cb;
    }
    __syncthreads();
    int cut_bin = sm_cut_bin;
    for (int i = tid; i < n_cands_in; i += 512) {
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = (int)((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin < cut_bin) {
            int dst = atomicAdd(&sm_cnt, 1);
            if (dst < 512) sm_cands[dst] = ci_p[i];
        }
    }
    __syncthreads();
    for (int i = tid; i < n_cands_in; i += 512) {
        if (sm_cnt >= 512) break;
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = (int)((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin == cut_bin) {
            int dst = atomicAdd(&sm_cnt, 1);
            if (dst < 512) sm_cands[dst] = ci_p[i];
        }
    }
    __syncthreads();

    int n_cand = sm_cnt;
    if (n_cand > 512) n_cand = 512;
    if (n_cand <= 0) {
        if (tid == 0) tok_out[m] = 0;
        return;
    }

    size_t row_rb = (w_fmt == 4) ? q4_soa_row_bytes(nblk) : ((size_t)nblk * 34u);
    const q8_1_blk* xrow = Xq + (size_t)m * nblk;
    for (int ci = wid; ci < n_cand; ci += 16) {
        int row = sm_cands[ci];
        const uint8_t* rp = w_exact_q8 + (size_t)row * row_rb;
        float acc = 0.0f;
        if (w_fmt == 4) {
            for (int bi = lane; bi < nblk; bi += 32) {
                acc += q2u_dot_exact_q4_soa_blk(rp, nblk, bi, xrow[bi]);
            }
        } else {
            for (int bi = lane; bi < nblk; bi += 32) {
                acc += q2u_dot_exact_q8_blk(rp + (size_t)bi * 34u, xrow[bi]);
            }
        }
        float val = s_warp_sum32(acc);
        if (lane == 0) {
            if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
            sm_exact[ci] = val;
        }
    }
    __syncthreads();

    if (temp <= 1e-5f) {
        float bval = (tid < n_cand) ? sm_exact[tid] : -1e30f;
        int bid = (tid < n_cand) ? sm_cands[tid] : 0x7fffffff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bval, off, 32);
            int oi = __shfl_xor(bid, off, 32);
            if (ov > bval || (ov == bval && oi < bid)) { bval = ov; bid = oi; }
        }
        if (lane == 0) { sm_red[wid] = bval; sm_wid[wid] = bid; }
        __syncthreads();
        if (wid == 0) {
            float fv = (lane < 16) ? sm_red[lane] : -1e30f;
            int fi = (lane < 16) ? sm_wid[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor(fv, off, 32);
                int oi = __shfl_xor(fi, off, 32);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) tok_out[m] = fi;
        }
        return;
    }

    if (tid == 0) {
        int eff_k = (top_k > 0 && top_k < n_cand) ? top_k : n_cand;
        if (eff_k > 64) eff_k = 64;
        for (int k = 0; k < eff_k; ++k) {
            sm_top_v[k] = -1e30f;
            sm_top_i[k] = -1;
        }
        for (int ci = 0; ci < n_cand; ++ci) {
            float v = sm_exact[ci];
            int rid = sm_cands[ci];
            if (v > sm_top_v[eff_k - 1]) {
                int pos = eff_k - 1;
                while (pos > 0 && (v > sm_top_v[pos - 1] || (v == sm_top_v[pos - 1] && rid < sm_top_i[pos - 1]))) {
                    sm_top_v[pos] = sm_top_v[pos - 1];
                    sm_top_i[pos] = sm_top_i[pos - 1];
                    --pos;
                }
                sm_top_v[pos] = v;
                sm_top_i[pos] = rid;
            }
        }
        float max_v = sm_top_v[0];
        float inv_t = 1.0f / temp;
        float psum = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            if (sm_top_i[k] < 0) { sm_probs[k] = 0.0f; continue; }
            float p = expf((sm_top_v[k] - max_v) * inv_t);
            sm_probs[k] = p;
            psum += p;
        }
        float inv_s = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
        float p0_max = sm_probs[0] * inv_s;
        float min_thr = (min_p > 0.0f) ? (min_p * p0_max) : 0.0f;
        float cum = 0.0f;
        int keep = 0;
        for (int k = 0; k < eff_k; ++k) {
            if (sm_top_i[k] < 0) break;
            float pk = sm_probs[k] * inv_s;
            if (k > 0 && min_thr > 0.0f && pk < min_thr) break;
            sm_probs[k] = pk;
            cum += pk;
            keep = k + 1;
            if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
        }
        float best_score = -1.0f;
        int chosen = sm_top_i[0];
        for (int k = 0; k < keep; ++k) {
            if (sm_probs[k] <= 0.0f) continue;
            float u = q2u_prng_u01(seed ^ ((uint64_t)(uint32_t)sm_top_i[k] * 0xbf58476d1ce4e5b9ULL));
            u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
            float sc = sm_probs[k] / (-logf(u));
            if (sc > best_score) {
                best_score = sc;
                chosen = sm_top_i[k];
            }
        }
        tok_out[m] = chosen;
    }
}

static Q2uRowSampleParam* g_q2u_sample_params = nullptr;
static Q2uRowSampleParam* g_q2u_sample_params_host = nullptr;
static size_t g_q2u_sample_params_cap = 0;
static int g_q2u_sample_params_slot = 0;

struct RocmQ2uCacheEntry {
    const uint8_t* src;
    uint8_t* q2_full;
    uint8_t* q2_sub;
    int* sub_ids_dev;
    uint4* q2_wmma_q;
    __half* q2_wmma_d;
    uint4* q2_wmma_sub_q;
    __half* q2_wmma_sub_d;
    int n;
    int k;
    int w_fmt;
    int sub_cap;
    int sub_len;
    int wmma_sub_cap;
};

struct RocmQ2uScratch {
    hipStream_t stream;
    float* cand_scores;
    int* cand_ids;
    float* tile_max;
    float* tile_sum;
    int32_t* xq128;
    float* xd128;
    float* x15_128;
    int* res_cands;
    float* res_exact;
    int* res_ncand;
    float* res_gmax;
    float* res_gsum;
    size_t cap_tiles;
    size_t cap_x128_chunks;
};

static RocmQ2uCacheEntry g_q2u_cache[8] = {};
static int g_q2u_count = 0;
static RocmQ2uScratch g_q2u_sc = {};

static bool q2u_is_capturing(hipStream_t s) {
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(s, &st) == hipSuccess && st != hipStreamCaptureStatusNone;
}

static RocmQ2uScratch* q2u_ensure_scratch(hipStream_t s, size_t need_tiles, size_t need_x128_chunks) {
    if (need_tiles <= g_q2u_sc.cap_tiles && need_x128_chunks <= g_q2u_sc.cap_x128_chunks && g_q2u_sc.cand_scores && g_q2u_sc.xq128 && g_q2u_sc.res_cands) return &g_q2u_sc;
    if (q2u_is_capturing(s)) return nullptr;
    if (g_q2u_sc.cand_scores) (void)hipFree(g_q2u_sc.cand_scores);
    if (g_q2u_sc.cand_ids) (void)hipFree(g_q2u_sc.cand_ids);
    if (g_q2u_sc.tile_max) (void)hipFree(g_q2u_sc.tile_max);
    if (g_q2u_sc.tile_sum) (void)hipFree(g_q2u_sc.tile_sum);
    if (g_q2u_sc.xq128) (void)hipFree(g_q2u_sc.xq128);
    if (g_q2u_sc.xd128) (void)hipFree(g_q2u_sc.xd128);
    if (g_q2u_sc.x15_128) (void)hipFree(g_q2u_sc.x15_128);
    if (g_q2u_sc.res_cands) (void)hipFree(g_q2u_sc.res_cands);
    if (g_q2u_sc.res_exact) (void)hipFree(g_q2u_sc.res_exact);
    if (g_q2u_sc.res_ncand) (void)hipFree(g_q2u_sc.res_ncand);
    if (g_q2u_sc.res_gmax) (void)hipFree(g_q2u_sc.res_gmax);
    if (g_q2u_sc.res_gsum) (void)hipFree(g_q2u_sc.res_gsum);
    g_q2u_sc = {};
    size_t alloc_x = need_x128_chunks > 4096u ? need_x128_chunks : 4096u;
    if (hipMalloc(&g_q2u_sc.cand_scores, need_tiles * 2u * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.cand_ids, need_tiles * 2u * sizeof(int)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.tile_max, need_tiles * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.tile_sum, need_tiles * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.xq128, alloc_x * 32u * sizeof(int32_t)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.xd128, alloc_x * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.x15_128, alloc_x * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.res_cands, 256u * 512u * sizeof(int)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.res_exact, 256u * 512u * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.res_ncand, 256u * sizeof(int)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.res_gmax, 256u * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.res_gsum, 256u * sizeof(float)) != hipSuccess) return nullptr;
    g_q2u_sc.cap_tiles = need_tiles;
    g_q2u_sc.cap_x128_chunks = alloc_x;
    return &g_q2u_sc;
}

static RocmQ2uCacheEntry* q2u_get_entry(hipStream_t s, const uint8_t* src, int w_fmt, int n, int k) {
    for (int i = 0; i < g_q2u_count; ++i) {
        if (g_q2u_cache[i].src == src && g_q2u_cache[i].w_fmt == w_fmt && g_q2u_cache[i].n == n && g_q2u_cache[i].k == k) {
            return &g_q2u_cache[i];
        }
    }
    if (q2u_is_capturing(s)) return nullptr;
    uint4* wq = nullptr;
    __half* wd = nullptr;
#if defined(RAD_GFX12) || defined(RAD_HAS_WMMA)
    static int use_wmma = -1;
    if (use_wmma < 0) {
        const char* ev = getenv("RAD_Q2U_WMMA");
        if (ev && ev[0] == '0') {
            use_wmma = 0;
        } else {
            int dev = 0;
            hipDeviceProp_t prop{};
            if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
                use_wmma = (prop.warpSize == 32 && prop.major >= 11) ? 1 : 0;
            } else {
                use_wmma = 0;
            }
        }
    }
    if (use_wmma && (k & 127) == 0) {
        int n_nb = (n + 127) >> 7;
        int k_chunks = k >> 7;
        size_t q_bytes = (size_t)n_nb * (size_t)k_chunks * 256u * sizeof(uint4);
        size_t d_bytes = (size_t)n_nb * (size_t)k_chunks * 128u * sizeof(__half);
        if (hipMalloc(&wq, q_bytes) == hipSuccess && hipMalloc(&wd, d_bytes) == hipSuccess) {
            if (w_fmt == 4) {
                rad_q4_0_soa_to_q2u_wmma_k<<<dim3(n_nb, k_chunks), dim3(128), 0, s>>>(src, wq, wd, n, k);
            } else {
                rad_q8_0_to_q2u_wmma_k<<<dim3(n_nb, k_chunks), dim3(128), 0, s>>>(src, wq, wd, n, k);
            }
        } else {
            if (wq) (void)hipFree(wq);
            if (wd) (void)hipFree(wd);
            wq = nullptr;
            wd = nullptr;
        }
    }
#endif
    uint8_t* dst = nullptr;
    if (!wq || !wd) {
        int nblk = k >> 5;
        size_t bytes = (size_t)n * q2u_row_bytes(nblk);
        if (hipMalloc(&dst, bytes) != hipSuccess || !dst) return nullptr;
        int tpb = (nblk < 256) ? ((nblk + 31) & ~31) : 256;
        if (tpb < 32) tpb = 32;
        if (w_fmt == 4) {
            rad_q4_0_soa_to_q2u_k<<<dim3(n), dim3(tpb), 0, s>>>(src, dst, n, nblk);
        } else {
            rad_q8_0_to_q2u_k<<<dim3(n), dim3(tpb), 0, s>>>(src, dst, n, nblk);
        }
    }
    (void)hipStreamSynchronize(s);
    int slot = g_q2u_count;
    if (slot < 8) {
        ++g_q2u_count;
    } else {
        slot = 0;
        if (g_q2u_cache[0].q2_full) (void)hipFree(g_q2u_cache[0].q2_full);
        if (g_q2u_cache[0].q2_sub) (void)hipFree(g_q2u_cache[0].q2_sub);
        if (g_q2u_cache[0].sub_ids_dev) (void)hipFree(g_q2u_cache[0].sub_ids_dev);
        if (g_q2u_cache[0].q2_wmma_q) (void)hipFree(g_q2u_cache[0].q2_wmma_q);
        if (g_q2u_cache[0].q2_wmma_d) (void)hipFree(g_q2u_cache[0].q2_wmma_d);
        if (g_q2u_cache[0].q2_wmma_sub_q) (void)hipFree(g_q2u_cache[0].q2_wmma_sub_q);
        if (g_q2u_cache[0].q2_wmma_sub_d) (void)hipFree(g_q2u_cache[0].q2_wmma_sub_d);
    }
    g_q2u_cache[slot] = {src, dst, nullptr, nullptr, wq, wd, nullptr, nullptr, n, k, w_fmt, 0, 0, 0};
    return &g_q2u_cache[slot];
}

extern "C" void rad_rocm_q2u_lm_clear() {
    for (int i = 0; i < g_q2u_count; ++i) {
        if (g_q2u_cache[i].q2_full) (void)hipFree(g_q2u_cache[i].q2_full);
        if (g_q2u_cache[i].q2_sub) (void)hipFree(g_q2u_cache[i].q2_sub);
        if (g_q2u_cache[i].sub_ids_dev) (void)hipFree(g_q2u_cache[i].sub_ids_dev);
        if (g_q2u_cache[i].q2_wmma_q) (void)hipFree(g_q2u_cache[i].q2_wmma_q);
        if (g_q2u_cache[i].q2_wmma_d) (void)hipFree(g_q2u_cache[i].q2_wmma_d);
        if (g_q2u_cache[i].q2_wmma_sub_q) (void)hipFree(g_q2u_cache[i].q2_wmma_sub_q);
        if (g_q2u_cache[i].q2_wmma_sub_d) (void)hipFree(g_q2u_cache[i].q2_wmma_sub_d);
        g_q2u_cache[i] = {};
    }
    g_q2u_count = 0;
    if (g_q2u_sc.cand_scores) (void)hipFree(g_q2u_sc.cand_scores);
    if (g_q2u_sc.cand_ids) (void)hipFree(g_q2u_sc.cand_ids);
    if (g_q2u_sc.tile_max) (void)hipFree(g_q2u_sc.tile_max);
    if (g_q2u_sc.tile_sum) (void)hipFree(g_q2u_sc.tile_sum);
    if (g_q2u_sc.xq128) (void)hipFree(g_q2u_sc.xq128);
    if (g_q2u_sc.xd128) (void)hipFree(g_q2u_sc.xd128);
    if (g_q2u_sc.x15_128) (void)hipFree(g_q2u_sc.x15_128);
    if (g_q2u_sc.res_cands) (void)hipFree(g_q2u_sc.res_cands);
    if (g_q2u_sc.res_exact) (void)hipFree(g_q2u_sc.res_exact);
    if (g_q2u_sc.res_ncand) (void)hipFree(g_q2u_sc.res_ncand);
    if (g_q2u_sc.res_gmax) (void)hipFree(g_q2u_sc.res_gmax);
    if (g_q2u_sc.res_gsum) (void)hipFree(g_q2u_sc.res_gsum);
    g_q2u_sc = {};
    if (g_q2u_sample_params) { (void)hipFree(g_q2u_sample_params); g_q2u_sample_params = nullptr; g_q2u_sample_params_cap = 0; }
    if (g_q2u_sample_params_host) { (void)hipHostFree(g_q2u_sample_params_host); g_q2u_sample_params_host = nullptr; }
}

__global__ void rad_q2u_select_cands_k(
    const float* __restrict__ cand_scores,
    const int* __restrict__ cand_ids,
    const float* __restrict__ tile_max,
    const float* __restrict__ tile_sum,
    const int* __restrict__ sub_ids,
    const Q2uRowSampleParam* __restrict__ params,
    int* __restrict__ out_cands,
    int* __restrict__ out_ncand,
    float* __restrict__ out_gmax,
    float* __restrict__ out_gsum,
    int n_tiles, int target_m_imm, int need_gsum)
{
    int bi_idx = (int)blockIdx.x;
    int m = params ? params[bi_idx].row_idx : bi_idx;
    int target_m = params ? params[bi_idx].target_m : target_m_imm;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float sm_red[16];
    __shared__ int sm_hist[256];
    __shared__ int sm_cnt;
    __shared__ int sm_cut_bin;
    __shared__ float sm_gmax;

    const float* tm_p = tile_max + (size_t)m * n_tiles;
    float lmax = -1e30f;
    for (int ti = tid; ti < n_tiles; ti += 512) lmax = fmaxf(lmax, tm_p[ti]);
    lmax = q2u_warp_max32(lmax);
    if (lane == 0) sm_red[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? sm_red[lane] : -1e30f;
        v = q2u_warp_max32(v);
        if (lane == 0) {
            sm_gmax = v;
            out_gmax[bi_idx] = v;
        }
    }
    if (tid < 256) sm_hist[tid] = 0;
    if (tid == 0) sm_cnt = 0;
    __syncthreads();
    float gmax = sm_gmax;

    if (need_gsum) {
        const float* ts_p = tile_sum + (size_t)m * n_tiles;
        float lsum = 0.0f;
        for (int ti = tid; ti < n_tiles; ti += 512) lsum += ts_p[ti] * expf(tm_p[ti] - gmax);
        lsum = s_warp_sum32(lsum);
        if (lane == 0) sm_red[wid] = lsum;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 16) ? sm_red[lane] : 0.0f;
            v = s_warp_sum32(v);
            if (lane == 0) out_gsum[bi_idx] = v;
        }
    } else if (tid == 0) {
        out_gsum[bi_idx] = 1.0f;
    }

    int n_cands_in = n_tiles * 2;
    const float* cs_p = cand_scores + (size_t)m * n_cands_in;
    const int* ci_p = cand_ids + (size_t)m * n_cands_in;
    for (int i = tid; i < n_cands_in; i += 512) {
        float sc = cs_p[i];
        int bin = (sc > -1e20f) ? (int)((gmax - sc) * 8.0f) : 255;
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        atomicAdd(&sm_hist[bin], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        int cb = 255;
        for (int b = 0; b < 256; ++b) {
            acc += sm_hist[b];
            if (acc >= target_m) {
                cb = b;
                break;
            }
        }
        sm_cut_bin = cb;
    }
    __syncthreads();
    int cut_bin = sm_cut_bin;
    int* dst_c = out_cands + (size_t)bi_idx * 512u;
    for (int i = tid; i < n_cands_in; i += 512) {
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = (int)((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin < cut_bin) {
            int dst = atomicAdd(&sm_cnt, 1);
            if (dst < 512) {
                int rid = ci_p[i];
                dst_c[dst] = sub_ids ? sub_ids[rid] : rid;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < n_cands_in; i += 512) {
        if (sm_cnt >= 512) break;
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = (int)((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin == cut_bin) {
            int dst = atomicAdd(&sm_cnt, 1);
            if (dst < 512) {
                int rid = ci_p[i];
                dst_c[dst] = sub_ids ? sub_ids[rid] : rid;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int nc = sm_cnt;
        out_ncand[bi_idx] = (nc > 512) ? 512 : nc;
    }
}

__global__ void rad_q2u_rescore_cands_k(
    const uint8_t* __restrict__ w_exact_q8,
    const q8_1_blk* __restrict__ Xq,
    const Q2uRowSampleParam* __restrict__ params,
    const int* __restrict__ cands,
    const int* __restrict__ ncand_arr,
    float* __restrict__ exact_out,
    int nblk, int w_fmt, float softcap)
{
    int bi_idx = (int)blockIdx.y;
    int n_cand = ncand_arr[bi_idx];
    if (n_cand <= 0) return;
    int m = params ? params[bi_idx].row_idx : bi_idx;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g_wid = (int)blockIdx.x * 8 + wid;
    int g_stride = (int)gridDim.x * 8;
    const int* c_row = cands + (size_t)bi_idx * 512u;
    float* e_row = exact_out + (size_t)bi_idx * 512u;
    size_t row_rb = (w_fmt == 4) ? q4_soa_row_bytes(nblk) : ((size_t)nblk * 34u);
    const q8_1_blk* xrow = Xq + (size_t)m * (size_t)nblk;
    for (int ci = g_wid; ci < n_cand; ci += g_stride) {
        int row = c_row[ci];
        const uint8_t* rp = w_exact_q8 + (size_t)row * row_rb;
        float acc = 0.0f;
        if (w_fmt == 4) {
            for (int bi = lane; bi < nblk; bi += 32) {
                acc += q2u_dot_exact_q4_soa_blk(rp, nblk, bi, xrow[bi]);
            }
        } else {
            for (int bi = lane; bi < nblk; bi += 32) {
                acc += q2u_dot_exact_q8_blk(rp + (size_t)bi * 34u, xrow[bi]);
            }
        }
        float val = s_warp_sum32(acc);
        if (lane == 0) {
            if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
            e_row[ci] = val;
        }
    }
}

__global__ void rad_q2u_sample_cands_k(
    const int* __restrict__ cands,
    const float* __restrict__ exact_in,
    const int* __restrict__ ncand_arr,
    const float* __restrict__ gmax_arr,
    const float* __restrict__ gsum_arr,
    const Q2uRowSampleParam* __restrict__ params,
    int* __restrict__ tok_out,
    float* __restrict__ conf_out,
    float temp_imm, int top_k_imm, float top_p_imm, float min_p_imm, uint64_t seed_imm)
{
    int bi_idx = (int)blockIdx.x;
    int m = params ? params[bi_idx].row_idx : bi_idx;
    float temp = params ? params[bi_idx].temp : temp_imm;
    int top_k = params ? params[bi_idx].top_k : top_k_imm;
    float top_p = params ? params[bi_idx].top_p : top_p_imm;
    float min_p = params ? params[bi_idx].min_p : min_p_imm;
    uint64_t seed = params ? params[bi_idx].seed : seed_imm;
    int n_cand = ncand_arr[bi_idx];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (n_cand <= 0) {
        if (tid == 0) {
            if (top_k == -16) {
                for (int r = 0; r < 16; ++r) {
                    tok_out[m * 16 + r] = 0;
                    if (conf_out) conf_out[m * 16 + r] = -1e30f;
                }
            } else {
                tok_out[m] = 0;
                if (conf_out) conf_out[m] = 0.0f;
            }
        }
        return;
    }

    __shared__ float sm_red[16];
    __shared__ int sm_wid[16];
    __shared__ int sm_cands[512];
    __shared__ float sm_exact[512];
    __shared__ float sm_top_v[64];
    __shared__ int sm_top_i[64];
    __shared__ float sm_probs[64];
    __shared__ int sm_cut_bin;

    const int* c_row = cands + (size_t)bi_idx * 512u;
    const float* e_row = exact_in + (size_t)bi_idx * 512u;
    if (tid < n_cand) {
        sm_cands[tid] = c_row[tid];
        sm_exact[tid] = e_row[tid];
    }
    __syncthreads();

    float gmax = gmax_arr[bi_idx];
    float gsum = gsum_arr[bi_idx];

    if (top_k == -16) {
        float my_v = (tid < n_cand) ? sm_exact[tid] : -1e30f;
        int my_id = (tid < n_cand) ? sm_cands[tid] : 0x7fffffff;
        for (int r = 0; r < 16; ++r) {
            float bv = my_v;
            int bi = my_id;
            int bs = tid;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                int oi = __shfl_xor(bi, off, 32);
                int os = __shfl_xor(bs, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
            }
            if (lane == 0) { sm_red[wid] = bv; sm_wid[wid] = bs; }
            __syncthreads();
            if (wid == 0) {
                float wv = (lane < 16) ? sm_red[lane] : -1e30f;
                int ws = (lane < 16) ? sm_wid[lane] : 0;
                int wi = (lane < 16 && ws < n_cand) ? sm_cands[ws] : 0x7fffffff;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor(wv, off, 32);
                    int oi = __shfl_xor(wi, off, 32);
                    int os = __shfl_xor(ws, off, 32);
                    if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; ws = os; }
                }
                if (lane == 0) {
                    sm_top_v[r] = wv;
                    sm_top_i[r] = (wv > -1e29f) ? wi : 0;
                    sm_cut_bin = ws;
                }
            }
            __syncthreads();
            if (tid == sm_cut_bin) { my_v = -1e30f; my_id = 0x7fffffff; }
        }
        if (tid < 16) {
            int out_base = m * 16;
            tok_out[out_base + tid] = sm_top_i[tid];
            if (conf_out) conf_out[out_base + tid] = sm_top_v[tid];
        }
        return;
    }

    if (temp <= 1e-5f) {
        float bval = (tid < n_cand) ? sm_exact[tid] : -1e30f;
        int bid = (tid < n_cand) ? sm_cands[tid] : 0x7fffffff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bval, off, 32);
            int oi = __shfl_xor(bid, off, 32);
            if (ov > bval || (ov == bval && oi < bid)) { bval = ov; bid = oi; }
        }
        if (lane == 0) { sm_red[wid] = bval; sm_wid[wid] = bid; }
        __syncthreads();
        if (wid == 0) {
            float fv = (lane < 16) ? sm_red[lane] : -1e30f;
            int fi = (lane < 16) ? sm_wid[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor(fv, off, 32);
                int oi = __shfl_xor(fi, off, 32);
                if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
            }
            if (lane == 0) {
                tok_out[m] = fi;
                if (conf_out) {
                    float p = expf(fv - gmax) / fmaxf(gsum, 1e-12f);
                    conf_out[m] = p > 1.0f ? 1.0f : (p < 0.0f ? 0.0f : p);
                }
            }
        }
        return;
    }

    int eff_k = (top_k > 0 && top_k < n_cand) ? top_k : n_cand;
    if (eff_k > 64) eff_k = 64;
    float my_v = (tid < n_cand) ? sm_exact[tid] : -1e30f;
    int my_id = (tid < n_cand) ? sm_cands[tid] : 0x7fffffff;
    for (int r = 0; r < eff_k; ++r) {
        float bv = my_v;
        int bi = my_id;
        int bs = tid;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int oi = __shfl_xor(bi, off, 32);
            int os = __shfl_xor(bs, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0) { sm_red[wid] = bv; sm_wid[wid] = bs; }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 16) ? sm_red[lane] : -1e30f;
            int ws = (lane < 16) ? sm_wid[lane] : 0;
            int wi = (lane < 16 && ws < n_cand) ? sm_cands[ws] : 0x7fffffff;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor(wv, off, 32);
                int oi = __shfl_xor(wi, off, 32);
                int os = __shfl_xor(ws, off, 32);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; ws = os; }
            }
            if (lane == 0) {
                sm_top_v[r] = wv;
                sm_top_i[r] = (wv > -1e29f) ? wi : -1;
                sm_cut_bin = ws;
            }
        }
        __syncthreads();
        if (tid == sm_cut_bin) { my_v = -1e30f; my_id = 0x7fffffff; }
    }
    if (tid == 0) {
        float max_v = sm_top_v[0];
        float inv_t = 1.0f / temp;
        float psum = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            if (sm_top_i[k] < 0) { sm_probs[k] = 0.0f; continue; }
            float p = expf((sm_top_v[k] - max_v) * inv_t);
            sm_probs[k] = p;
            psum += p;
        }
        float inv_s = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
        float p0_max = sm_probs[0] * inv_s;
        float min_thr = (min_p > 0.0f) ? (min_p * p0_max) : 0.0f;
        float cum = 0.0f;
        int keep = 0;
        for (int k = 0; k < eff_k; ++k) {
            if (sm_top_i[k] < 0) break;
            float pk = sm_probs[k] * inv_s;
            if (k > 0 && min_thr > 0.0f && pk < min_thr) break;
            sm_probs[k] = pk;
            cum += pk;
            keep = k + 1;
            if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
        }
        uint64_t row_seed = params ? seed : (seed ^ ((uint64_t)m * 0x9e3779b97f4a7c15ULL));
        float best_score = -1.0f;
        int chosen = sm_top_i[0];
        float chosen_v = sm_top_v[0];
        for (int k = 0; k < keep; ++k) {
            if (sm_probs[k] <= 0.0f) continue;
            float u = q2u_prng_u01(row_seed ^ ((uint64_t)(uint32_t)sm_top_i[k] * 0xbf58476d1ce4e5b9ULL));
            u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
            float sc = sm_probs[k] / (-logf(u));
            if (sc > best_score) {
                best_score = sc;
                chosen = sm_top_i[k];
                chosen_v = sm_top_v[k];
            }
        }
        tok_out[m] = chosen;
        if (conf_out) {
            float p = expf(chosen_v - gmax) / fmaxf(gsum, 1e-12f);
            conf_out[m] = p > 1.0f ? 1.0f : (p < 0.0f ? 0.0f : p);
        }
    }
}

static void q2u_launch_rescore_parallel(
    hipStream_t s, const uint8_t* w_exact, int w_fmt, const q8_1_blk* xqb,
    const float* cand_scores, const int* cand_ids, const float* tile_max, const float* tile_sum,
    const int* sub_ids, const Q2uRowSampleParam* params, int* tok_out, float* conf_out,
    int n_rows, int n_tiles, int nblk, int target_m, float softcap,
    float temp, int top_k, float top_p, float min_p, uint64_t seed)
{
    if (g_q2u_sc.res_cands && g_q2u_sc.res_exact && n_rows >= 1 && n_rows <= 256) {
        int need_gsum = (conf_out != nullptr && top_k != -16) ? 1 : 0;
        int n_wg = (n_rows <= 4) ? 16 : ((n_rows <= 16) ? 8 : 4);
        rad_q2u_select_cands_k<<<dim3(n_rows), dim3(512), 0, s>>>(
            cand_scores, cand_ids, tile_max, tile_sum, sub_ids, params,
            g_q2u_sc.res_cands, g_q2u_sc.res_ncand, g_q2u_sc.res_gmax, g_q2u_sc.res_gsum,
            n_tiles, target_m, need_gsum);
        rad_q2u_rescore_cands_k<<<dim3(n_wg, n_rows), dim3(256), 0, s>>>(
            w_exact, xqb, params, g_q2u_sc.res_cands, g_q2u_sc.res_ncand,
            g_q2u_sc.res_exact, nblk, w_fmt, softcap);
        rad_q2u_sample_cands_k<<<dim3(n_rows), dim3(512), 0, s>>>(
            g_q2u_sc.res_cands, g_q2u_sc.res_exact, g_q2u_sc.res_ncand,
            g_q2u_sc.res_gmax, g_q2u_sc.res_gsum, params, tok_out, conf_out,
            temp, top_k, top_p, min_p, seed);
        return;
    }
    if (params) {
        rad_q2u_rescore_exact_multi_k<<<dim3(n_rows), dim3(512), 0, s>>>(
            w_exact, xqb, cand_scores, cand_ids, tile_max, tile_sum, params, tok_out, n_tiles, nblk, w_fmt, softcap);
    } else {
        rad_q2u_rescore_exact_k<<<dim3(n_rows), dim3(512), 0, s>>>(
            w_exact, xqb, cand_scores, cand_ids, tile_max, tile_sum, sub_ids, tok_out, conf_out,
            n_tiles, nblk, target_m, w_fmt, softcap, temp, top_k, top_p, min_p, seed);
    }
}

extern "C" int rad_llm_q2u_subset_pack(
    hipStream_t s, const uint8_t* w_exact, int n_vocab, int k_dim,
    const int* d_sub_ids, int n_sub, int start_idx)
{
    if (!w_exact || !d_sub_ids || n_vocab < 65536 || (k_dim & 31) != 0 || n_sub <= 0) return 1;
    RocmQ2uCacheEntry* e = nullptr;
    for (int i = 0; i < g_q2u_count; ++i) {
        if (g_q2u_cache[i].src == w_exact && g_q2u_cache[i].n == n_vocab && g_q2u_cache[i].k == k_dim) {
            e = &g_q2u_cache[i];
            break;
        }
    }
    if (!e) e = q2u_get_entry(s, w_exact, 8, n_vocab, k_dim);
    if (!e) return 1;
    int nblk = k_dim >> 5;
    size_t rb = q2u_row_bytes(nblk);
    int row_u4 = (int)(rb >> 4);
    if (n_sub > e->sub_cap) {
        if (e->q2_sub) (void)hipFree(e->q2_sub);
        if (e->sub_ids_dev) (void)hipFree(e->sub_ids_dev);
        e->q2_sub = nullptr;
        e->sub_ids_dev = nullptr;
        e->sub_cap = 0;
        int cap = (n_sub + 511) & ~511;
        if (e->q2_full != nullptr) {
            if (hipMalloc(&e->q2_sub, (size_t)cap * rb) != hipSuccess) return 1;
        }
        if (hipMalloc(&e->sub_ids_dev, (size_t)cap * sizeof(int)) != hipSuccess) return 1;
        e->sub_cap = cap;
    }
    int cnt = n_sub - start_idx;
    if (cnt <= 0) return 0;
    (void)hipMemcpyAsync(e->sub_ids_dev + start_idx, d_sub_ids + start_idx, (size_t)cnt * sizeof(int), hipMemcpyDeviceToDevice, s);
    if (e->q2_full != nullptr && e->q2_sub != nullptr) {
        int tpb = row_u4 < 256 ? ((row_u4 + 31) & ~31) : 256;
        if (tpb < 32) tpb = 32;
        rad_q2u_gather_subset_k<<<dim3(cnt), dim3(tpb), 0, s>>>(e->q2_full, e->sub_ids_dev, e->q2_sub, n_sub, start_idx, row_u4);
    }
    e->sub_len = n_sub;
    if (e->q2_wmma_q && e->q2_wmma_d && (k_dim & 127) == 0) {
        int n_nb_sub = (n_sub + 127) >> 7;
        int k_chunks = k_dim >> 7;
        if (n_sub > e->wmma_sub_cap) {
            if (e->q2_wmma_sub_q) (void)hipFree(e->q2_wmma_sub_q);
            if (e->q2_wmma_sub_d) (void)hipFree(e->q2_wmma_sub_d);
            e->q2_wmma_sub_q = nullptr;
            e->q2_wmma_sub_d = nullptr;
            e->wmma_sub_cap = 0;
            int wcap = (n_sub + 511) & ~511;
            int wnb = (wcap + 127) >> 7;
            size_t qb = (size_t)wnb * (size_t)k_chunks * 256u * sizeof(uint4);
            size_t db = (size_t)wnb * (size_t)k_chunks * 128u * sizeof(__half);
            if (hipMalloc(&e->q2_wmma_sub_q, qb) == hipSuccess && hipMalloc(&e->q2_wmma_sub_d, db) == hipSuccess) {
                e->wmma_sub_cap = wcap;
            } else {
                if (e->q2_wmma_sub_q) (void)hipFree(e->q2_wmma_sub_q);
                if (e->q2_wmma_sub_d) (void)hipFree(e->q2_wmma_sub_d);
                e->q2_wmma_sub_q = nullptr;
                e->q2_wmma_sub_d = nullptr;
            }
        }
        if (e->q2_wmma_sub_q && e->q2_wmma_sub_d && n_sub <= e->wmma_sub_cap) {
            rad_q2u_gather_wmma_sub_k<<<dim3(n_nb_sub, k_chunks), dim3(128), 0, s>>>(
                e->q2_wmma_q, e->q2_wmma_d, e->sub_ids_dev, e->q2_wmma_sub_q, e->q2_wmma_sub_d, n_sub, k_chunks);
        }
    }
    return 0;
}

__global__ void rad_q2u_screen_topk_chunk32_k(
    const uint8_t* __restrict__ q2w,
    const q8_1_blk* __restrict__ Xq,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    float* __restrict__ tile_max,
    float* __restrict__ tile_sum,
    int n_eff, int nblk, int n_tiles, int b_act)
{
    int m_base = (int)blockIdx.x * 32;
    int tile = (int)blockIdx.y;
    int row_base = tile * 32;
    if (m_base >= b_act || row_base >= n_eff) return;
    int m_cnt = min(32, b_act - m_base);
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    size_t rbytes = q2u_row_bytes(nblk);

    int r0 = min(row_base + wid * 2 + 0, n_eff - 1);
    int r1 = min(row_base + wid * 2 + 1, n_eff - 1);
    const uint8_t* rp0 = q2w + (size_t)r0 * rbytes;
    const uint8_t* rp1 = q2w + (size_t)r1 * rbytes;
    const uint2* wq0 = reinterpret_cast<const uint2*>(rp0);
    const uint2* wq1 = reinterpret_cast<const uint2*>(rp1);
    const __half* wd0 = reinterpret_cast<const __half*>(rp0 + (size_t)nblk * 8u);
    const __half* wd1 = reinterpret_cast<const __half*>(rp1 + (size_t)nblk * 8u);

    float a0[32] = {}, a1[32] = {};
    __shared__ union {
        q8_1_blk smx[32][32];
        float sm_sc[32][33];
    } sm;
    for (int b0 = 0; b0 < nblk; b0 += 32) {
        int bi = b0 + lane;
        for (int lm = wid; lm < m_cnt; lm += 16) {
            if (bi < nblk) sm.smx[lm][lane] = Xq[(size_t)(m_base + lm) * nblk + bi];
        }
        __syncthreads();
        if (bi < nblk) {
            uint2 q0 = wq0[bi], q1 = wq1[bi];
            float d0 = __half2float(wd0[bi]), d1 = __half2float(wd1[bi]);
#pragma unroll
            for (int lm = 0; lm < 32; ++lm) {
                if (lm < m_cnt) {
                    const q8_1_blk& xb = sm.smx[lm][lane];
                    a0[lm] += q2u_dot_blk(q0, d0, xb);
                    a1[lm] += q2u_dot_blk(q1, d1, xb);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int lm = 0; lm < 32; ++lm) {
        if (lm < m_cnt) {
            float v0 = s_warp_sum32(a0[lm]);
            float v1 = s_warp_sum32(a1[lm]);
            if (lane == 0) {
                sm.sm_sc[lm][wid * 2 + 0] = v0;
                sm.sm_sc[lm][wid * 2 + 1] = v1;
            }
        }
    }
    __syncthreads();

    for (int lm = wid; lm < m_cnt; lm += 16) {
        int m = m_base + lm;
        int r = row_base + lane;
        bool valid = (r < n_eff);
        float v = valid ? sm.sm_sc[lm][lane] : -1e30f;
        float b1 = v;
        int i1 = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(b1, off, 32);
            int oi = __shfl_xor(i1, off, 32);
            if (ov > b1 || (ov == b1 && oi < i1)) { b1 = ov; i1 = oi; }
        }
        float tsum = s_warp_sum32(valid ? expf(v - b1) : 0.0f);
        float b2 = (valid && lane != i1) ? v : -1e30f;
        int i2 = (valid && lane != i1) ? lane : i1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(b2, off, 32);
            int oi = __shfl_xor(i2, off, 32);
            if (ov > b2 || (ov == b2 && oi < i2)) { b2 = ov; i2 = oi; }
        }
        if (lane == 0) {
            size_t base = ((size_t)m * (size_t)n_tiles + (size_t)tile) * 2u;
            cand_scores[base + 0] = b1;
            cand_ids[base + 0] = row_base + i1;
            cand_scores[base + 1] = b2;
            cand_ids[base + 1] = row_base + i2;
            tile_max[(size_t)m * (size_t)n_tiles + (size_t)tile] = b1;
            tile_sum[(size_t)m * (size_t)n_tiles + (size_t)tile] = tsum;
        }
    }
}

extern "C" int rad_llm_lm_head_screen_sample(
    hipStream_t s, const uint8_t* w_exact, int w_fmt, const void* xq, const float* x_f32,
    int n_vocab, int k_dim, int b, int use_subset, int n_sub,
    float softcap, float temp, int top_k, float top_p, float min_p, uint64_t seed,
    int* d_tok_out, float* d_conf_out)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char* ev = getenv("RAD_SCREEN_LM_HEAD");
        enabled = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (!enabled || (w_fmt != 8 && w_fmt != 4) || n_vocab < 65536 || (k_dim & 31) != 0 || b < 0 || b > 1024) {
        return 1;
    }
    if (b > 128) {
        if (use_subset == -1 || !xq) return 1;
        int nblk_c = k_dim >> 5;
        int os = (top_k == -16) ? 16 : 1;
        const q8_1_blk* xq_base = reinterpret_cast<const q8_1_blk*>(xq);
        for (int off = 0; off < b; off += 128) {
            int cur = (b - off > 128) ? 128 : (b - off);
            uint64_t cseed = seed ^ ((uint64_t)off * 0x9e3779b97f4a7c15ULL);
            int rc = rad_llm_lm_head_screen_sample(
                s, w_exact, w_fmt,
                xq_base + (size_t)off * (size_t)nblk_c,
                x_f32 ? (x_f32 + (size_t)off * (size_t)k_dim) : nullptr,
                n_vocab, k_dim, cur, use_subset, n_sub,
                softcap, temp, top_k, top_p, min_p, cseed,
                d_tok_out + (size_t)off * (size_t)os,
                d_conf_out ? (d_conf_out + (size_t)off * (size_t)os) : nullptr);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if (b == 0) {
        RocmQ2uCacheEntry* e = q2u_get_entry(s, w_exact, w_fmt, n_vocab, k_dim);
        if (!e || (!e->q2_full && !(e->q2_wmma_q && e->q2_wmma_d))) return 1;
        size_t full_tiles = (size_t)((n_vocab + 31) / 32);
        size_t need_x = (size_t)128u * (size_t)((k_dim + 127) >> 7);
        return q2u_ensure_scratch(s, (size_t)128u * full_tiles, need_x) ? 0 : 1;
    }
    if (!xq) return 1;
    if (use_subset == -1) {
        int n_tiles = (n_vocab + 31) / 32;
        if (n_sub < 0 || !g_q2u_sc.cand_scores || (size_t)(n_sub + b) * (size_t)n_tiles > g_q2u_sc.cap_tiles) return 1;
        int nblk = k_dim >> 5;
        size_t t_off = (size_t)n_sub * (size_t)n_tiles;
        size_t c_off = t_off * 2u;
        const q8_1_blk* xqb = reinterpret_cast<const q8_1_blk*>(xq) + (size_t)n_sub * (size_t)nblk;
        int target_m = (top_k == -16) ? 256 : ((temp > 1e-5f) ? ((top_k > 0 && top_k * 8 > 256) ? min(512, top_k * 8) : 256) : 128);
        q2u_launch_rescore_parallel(
            s, w_exact, w_fmt, xqb, g_q2u_sc.cand_scores + c_off, g_q2u_sc.cand_ids + c_off, g_q2u_sc.tile_max + t_off, g_q2u_sc.tile_sum + t_off,
            nullptr, nullptr, d_tok_out, d_conf_out, b, n_tiles, nblk, target_m, softcap, temp, top_k, top_p, min_p, seed);
        return 0;
    }
    RocmQ2uCacheEntry* e = q2u_get_entry(s, w_exact, w_fmt, n_vocab, k_dim);
    if (!e || (!e->q2_full && !(e->q2_wmma_q && e->q2_wmma_d))) return 1;

    const uint8_t* w_use = e->q2_full;
    const int* sub_ids = nullptr;
    int n_eff = n_vocab;
    if (use_subset != 0 && n_sub > 0) {
        if (use_subset == 2 && (e->q2_sub || (e->q2_wmma_sub_q && e->q2_wmma_sub_d && n_sub <= e->wmma_sub_cap)) && e->sub_ids_dev && n_sub <= e->sub_len) {
            w_use = e->q2_sub;
            sub_ids = e->sub_ids_dev;
            n_eff = n_sub;
        } else if (n_sub < n_vocab) {
            n_eff = n_sub;
        }
    }
    int n_tiles = (n_eff + 31) / 32;
    size_t full_tiles = (size_t)((n_vocab + 31) / 32);
    size_t need_tiles = (size_t)128u * full_tiles;
    if ((size_t)b * (size_t)n_tiles > need_tiles) need_tiles = (size_t)b * (size_t)n_tiles;
    size_t need_x = (size_t)max(128, b) * (size_t)((k_dim + 127) >> 7);
    RocmQ2uScratch* sc = q2u_ensure_scratch(s, need_tiles, need_x);
    if (!sc) return 1;

    int nblk = k_dim >> 5;
    const q8_1_blk* xqb = reinterpret_cast<const q8_1_blk*>(xq);
    bool need_conf = (d_conf_out != nullptr && top_k != -16);
    bool used_wmma = false;
#if defined(RAD_GFX12) || defined(RAD_HAS_WMMA)
    const uint4* wmma_q_use = (sub_ids == nullptr && n_eff == n_vocab)
        ? e->q2_wmma_q
        : ((sub_ids != nullptr && n_eff <= e->wmma_sub_cap) ? e->q2_wmma_sub_q : nullptr);
    const __half* wmma_d_use = (sub_ids == nullptr && n_eff == n_vocab)
        ? e->q2_wmma_d
        : ((sub_ids != nullptr && n_eff <= e->wmma_sub_cap) ? e->q2_wmma_sub_d : nullptr);
    if (b >= 1 && b <= 128 && (k_dim & 127) == 0 && x_f32 != nullptr && wmma_q_use != nullptr && wmma_d_use != nullptr) {
        int k_chunks = k_dim >> 7;
        int n_nb = (n_eff + 127) >> 7;
        rad_q2u_quant_x128_k<<<dim3(k_chunks, b), dim3(32), 0, s>>>(x_f32, sc->xq128, sc->xd128, sc->x15_128, k_dim, b);
        dim3 gw(n_nb, 1);
        dim3 thw(256);
        for (int b_off = 0; b_off < b; b_off += 32) {
            int cb = (b - b_off > 32) ? 32 : (b - b_off);
            const int32_t* xq_c = sc->xq128 + (size_t)b_off * (size_t)k_chunks * 32u;
            const float* xd_c = sc->xd128 + (size_t)b_off * (size_t)k_chunks;
            const float* x15_c = sc->x15_128 + (size_t)b_off * (size_t)k_chunks;
            float* cs_c = sc->cand_scores + (size_t)b_off * (size_t)n_tiles * 2u;
            int* ci_c = sc->cand_ids + (size_t)b_off * (size_t)n_tiles * 2u;
            float* tm_c = sc->tile_max + (size_t)b_off * (size_t)n_tiles;
            float* ts_c = sc->tile_sum + (size_t)b_off * (size_t)n_tiles;
            if (cb > 16) {
                if (!need_conf) {
                    rad_q2u_screen_wmma_b17_32_k<false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles, cb);
                } else {
                    rad_q2u_screen_wmma_b17_32_k<true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles, cb);
                }
            } else if (!need_conf) {
                switch (cb) {
                    case 1: rad_q2u_screen_wmma_k<1, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 2: rad_q2u_screen_wmma_k<2, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 3: rad_q2u_screen_wmma_k<3, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 4: rad_q2u_screen_wmma_k<4, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 5: rad_q2u_screen_wmma_k<5, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 6: rad_q2u_screen_wmma_k<6, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 7: rad_q2u_screen_wmma_k<7, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 8: rad_q2u_screen_wmma_k<8, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 9: rad_q2u_screen_wmma_k<9, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 10: rad_q2u_screen_wmma_k<10, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 11: rad_q2u_screen_wmma_k<11, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 12: rad_q2u_screen_wmma_k<12, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 13: rad_q2u_screen_wmma_k<13, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 14: rad_q2u_screen_wmma_k<14, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 15: rad_q2u_screen_wmma_k<15, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 16: rad_q2u_screen_wmma_k<16, false><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    default: break;
                }
            } else {
                switch (cb) {
                    case 1: rad_q2u_screen_wmma_k<1, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 2: rad_q2u_screen_wmma_k<2, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 3: rad_q2u_screen_wmma_k<3, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 4: rad_q2u_screen_wmma_k<4, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 5: rad_q2u_screen_wmma_k<5, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 6: rad_q2u_screen_wmma_k<6, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 7: rad_q2u_screen_wmma_k<7, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 8: rad_q2u_screen_wmma_k<8, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 9: rad_q2u_screen_wmma_k<9, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 10: rad_q2u_screen_wmma_k<10, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 11: rad_q2u_screen_wmma_k<11, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 12: rad_q2u_screen_wmma_k<12, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 13: rad_q2u_screen_wmma_k<13, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 14: rad_q2u_screen_wmma_k<14, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 15: rad_q2u_screen_wmma_k<15, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    case 16: rad_q2u_screen_wmma_k<16, true><<<gw, thw, 0, s>>>(wmma_q_use, wmma_d_use, xq_c, xd_c, x15_c, cs_c, ci_c, tm_c, ts_c, n_eff, k_chunks, n_tiles); break;
                    default: break;
                }
            }
        }
        used_wmma = true;
    }
#endif
    dim3 g(n_tiles, 1);
    dim3 th(256);
    dim3 th512(512);
    if (!used_wmma) {
        if (!w_use) return 1;
        if (b > 16) {
            int n_mb = (b + 31) / 32;
            rad_q2u_screen_topk_chunk32_k<<<dim3(n_mb, n_tiles), dim3(512), 0, s>>>(
                w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles, b);
        } else if (!need_conf) {
            switch (b) {
                case 1: rad_q2u_screen_topk_k<1, false><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 2: rad_q2u_screen_topk_k<2, false><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 3: rad_q2u_screen_topk_k<3, false><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 4: rad_q2u_screen_topk_k<4, false><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 5: rad_q2u_screen_topk_k<5, false><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 6: rad_q2u_screen_topk_lv_k<6, false><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 7: rad_q2u_screen_topk_lv_k<7, false><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 8: rad_q2u_screen_topk_lv_k<8, false><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 9: rad_q2u_screen_topk_lv_k<9, false><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 10: rad_q2u_screen_topk_lv_k<10, false><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 11: rad_q2u_screen_topk_lv_k<11, false><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 12: rad_q2u_screen_topk_lv_k<12, false><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 13: rad_q2u_screen_topk_lv_k<13, false><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 14: rad_q2u_screen_topk_lv_k<14, false><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 15: rad_q2u_screen_topk_lv_k<15, false><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 16: rad_q2u_screen_topk_lv_k<16, false><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                default: return 1;
            }
        } else {
            switch (b) {
                case 1: rad_q2u_screen_topk_k<1, true><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 2: rad_q2u_screen_topk_k<2, true><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 3: rad_q2u_screen_topk_k<3, true><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 4: rad_q2u_screen_topk_k<4, true><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 5: rad_q2u_screen_topk_k<5, true><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 6: rad_q2u_screen_topk_lv_k<6, true><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 7: rad_q2u_screen_topk_lv_k<7, true><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 8: rad_q2u_screen_topk_lv_k<8, true><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 9: rad_q2u_screen_topk_lv_k<9, true><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 10: rad_q2u_screen_topk_lv_k<10, true><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 11: rad_q2u_screen_topk_lv_k<11, true><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 12: rad_q2u_screen_topk_lv_k<12, true><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 13: rad_q2u_screen_topk_lv_k<13, true><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 14: rad_q2u_screen_topk_lv_k<14, true><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 15: rad_q2u_screen_topk_lv_k<15, true><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                case 16: rad_q2u_screen_topk_lv_k<16, true><<<g, th512, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
                default: return 1;
            }
        }
    }
    if (top_k == -2) return 0;
    int target_m = (top_k == -16) ? 256 : ((temp > 1e-5f) ? ((top_k > 0 && top_k * 8 > 256) ? min(512, top_k * 8) : 256) : 128);
    q2u_launch_rescore_parallel(
        s, w_exact, w_fmt, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum,
        sub_ids, nullptr, d_tok_out, d_conf_out, b, n_tiles, nblk, target_m,
        softcap, temp, top_k, top_p, min_p, seed);
    return 0;
}

extern "C" int rad_llm_lm_head_screen_sample_multi(
    hipStream_t s, const uint8_t* w_exact, int w_fmt, const void* xq,
    int n_vocab, int k_dim, float softcap,
    const int* row_idxs, const float* temps, const int* top_ks, const float* top_ps,
    const float* min_ps, const uint64_t* seeds, int n_rows, int* d_tok_out)
{
    if (!w_exact || (w_fmt != 8 && w_fmt != 4) || !xq || !row_idxs || !d_tok_out || n_rows <= 0 || n_rows > 256 || (k_dim & 31) != 0) return 1;
    int n_tiles = (n_vocab + 31) / 32;
    if (!g_q2u_sc.cand_scores || !g_q2u_sc.cand_ids || !g_q2u_sc.tile_max) return 1;
    int max_row = 0;
    Q2uRowSampleParam h_prm[256];
    for (int i = 0; i < n_rows; ++i) {
        int r = row_idxs[i];
        if (r < 0) return 1;
        if (r > max_row) max_row = r;
        float t = temps[i];
        int tk = top_ks[i];
        int tm = (t > 1e-5f) ? ((tk > 0 && tk * 8 > 256) ? min(512, tk * 8) : 256) : 128;
        h_prm[i] = {r, tk, t, top_ps[i], min_ps[i], tm, seeds[i]};
    }
    if ((size_t)(max_row + 1) * (size_t)n_tiles > g_q2u_sc.cap_tiles) return 1;
    if ((size_t)n_rows > g_q2u_sample_params_cap || !g_q2u_sample_params_host) {
        if (q2u_is_capturing(s)) return 1;
        if (g_q2u_sample_params) (void)hipFree(g_q2u_sample_params);
        if (g_q2u_sample_params_host) (void)hipHostFree(g_q2u_sample_params_host);
        g_q2u_sample_params = nullptr;
        g_q2u_sample_params_host = nullptr;
        g_q2u_sample_params_cap = 0;
        size_t alloc = 256u;
        if (hipMalloc(&g_q2u_sample_params, alloc * sizeof(Q2uRowSampleParam)) != hipSuccess) return 1;
        if (hipHostMalloc(reinterpret_cast<void**>(&g_q2u_sample_params_host), alloc * 8u * sizeof(Q2uRowSampleParam), 0) != hipSuccess) {
            (void)hipFree(g_q2u_sample_params);
            g_q2u_sample_params = nullptr;
            return 1;
        }
        g_q2u_sample_params_cap = alloc;
        g_q2u_sample_params_slot = 0;
    }
    int slot = g_q2u_sample_params_slot & 7;
    g_q2u_sample_params_slot = (slot + 1) & 7;
    Q2uRowSampleParam* hp = g_q2u_sample_params_host + (size_t)slot * 256u;
    for (int i = 0; i < n_rows; ++i) hp[i] = h_prm[i];
    if (hipMemcpyAsync(g_q2u_sample_params, hp, (size_t)n_rows * sizeof(Q2uRowSampleParam), hipMemcpyHostToDevice, s) != hipSuccess) return 1;
    q2u_launch_rescore_parallel(
        s, w_exact, w_fmt, reinterpret_cast<const q8_1_blk*>(xq),
        g_q2u_sc.cand_scores, g_q2u_sc.cand_ids, g_q2u_sc.tile_max, g_q2u_sc.tile_sum,
        nullptr, g_q2u_sample_params, d_tok_out, nullptr, n_rows, n_tiles, k_dim >> 5, 256,
        softcap, 0.0f, 0, 1.0f, 0.0f, 0ULL);
    return 0;
}

__global__ void hip_cap_pack_f32_k(
    const float* __restrict__ src, float* __restrict__ dst,
    int n_embd, int n_cap, int ci, int skip, int keep)
{
    int t = blockIdx.y;
    if (t >= keep) return;
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = n_embd >> 2;
    if (idx4 < n4) {
        const float4* sp = reinterpret_cast<const float4*>(src + (size_t)(skip + t) * (size_t)n_embd);
        float4* dp = reinterpret_cast<float4*>(dst + ((size_t)t * (size_t)n_cap + (size_t)ci) * (size_t)n_embd);
        dp[idx4] = sp[idx4];
    }
}

extern "C" int rad_llm_cap_pack_f32(
    void* s_v, const float* src, float* dst,
    int n_embd, int n_cap, int ci, int skip, int keep)
{
    if (!src || !dst || n_embd <= 0 || (n_embd & 3) != 0 || n_cap <= 0 || ci < 0 || ci >= n_cap || keep <= 0) return 1;
    int n4 = n_embd >> 2;
    hip_cap_pack_f32_k<<<dim3((n4 + 255) / 256, keep), dim3(256), 0, (hipStream_t)s_v>>>(
        src, dst, n_embd, n_cap, ci, skip, keep);
    return 0;
}

struct HipCapPath64 { int idx[64]; };

__global__ void hip_cap_gather_f32_k(
    const float* __restrict__ src, float* __restrict__ dst,
    HipCapPath64 path, int cap_b, int n_embd, int n_cap, int n_tok)
{
    int ci = blockIdx.y;
    int i = blockIdx.z;
    if (ci >= n_cap || i >= n_tok) return;
    int t = path.idx[i];
    if (t < 0 || t >= cap_b) return;
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = n_embd >> 2;
    if (idx4 < n4) {
        const float4* sp = reinterpret_cast<const float4*>(src + ((size_t)ci * (size_t)cap_b + (size_t)t) * (size_t)n_embd);
        float4* dp = reinterpret_cast<float4*>(dst + ((size_t)i * (size_t)n_cap + (size_t)ci) * (size_t)n_embd);
        dp[idx4] = sp[idx4];
    }
}

__global__ void hip_gather_u32_idx_k(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
    HipCapPath64 path, int src_n, int n_tok)
{
    int i = threadIdx.x;
    if (i < n_tok) {
        int idx = path.idx[i];
        dst[i] = (idx >= 0 && idx < src_n) ? src[idx] : 0u;
    }
}

extern "C" int rad_llm_copy_u32(void* s_v, void* dst, const void* src, int n_u32);

extern "C" int rad_llm_cap_gather_f32(
    void* s_v, const float* src, float* dst,
    const int* path_host, int cap_b, int n_embd, int n_cap, int n_tok)
{
    if (!src || !dst || n_embd <= 0 || n_tok <= 0) return 1;
    if (n_cap == -1 && !path_host) {
        return rad_llm_copy_u32(s_v, dst, src, n_embd * n_tok);
    }
    if (n_cap == -2 && path_host && n_embd == 1 && n_tok <= 64) {
        HipCapPath64 p{};
        for (int i = 0; i < n_tok; ++i) p.idx[i] = path_host[i];
        hip_gather_u32_idx_k<<<dim3(1), dim3(64), 0, (hipStream_t)s_v>>>(
            reinterpret_cast<const uint32_t*>(src), reinterpret_cast<uint32_t*>(dst), p, cap_b, n_tok);
        return 0;
    }
    if (!path_host || (n_embd & 3) != 0 || n_cap <= 0) return 1;
    int n4 = n_embd >> 2;
    hipStream_t s = (hipStream_t)s_v;
    for (int off = 0; off < n_tok; off += 64) {
        int cur = (n_tok - off > 64) ? 64 : (n_tok - off);
        HipCapPath64 p{};
        for (int i = 0; i < cur; ++i) p.idx[i] = path_host[off + i];
        hip_cap_gather_f32_k<<<dim3((n4 + 255) / 256, n_cap, cur), dim3(256), 0, s>>>(
            src, dst + (size_t)off * (size_t)n_cap * (size_t)n_embd, p, cap_b, n_embd, n_cap, cur);
    }
    return 0;
}

extern "C" int rad_rocm_kv_ring_mask(const void* ptr);

struct HipKvMultiArgs16 { __half* kc[16]; __half* vc[16]; __half* const* d_kc; __half* const* d_vc; const int* d_off; const int* d_len; int off[16]; int len[16]; int cap[16]; int ring_mask; };
struct HipGdnMultiArgs16 { float* conv[16]; float* ssm[16]; float* const* d_conv; float* const* d_ssm; const int* d_off; const int* d_len; int off[16]; int len[16]; };
struct HipMultiGqa16 { const __half* kc[16]; const __half* vc[16]; const __half* const* d_kc; const __half* const* d_vc; const int* d_off; const int* d_len; int off[16]; int len[16]; int pos0[16]; int ring_mask; };

static __device__ __forceinline__ float4 hip_load4_f16(const float* base, size_t elem_off, int lane) {
    const uint2* p = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(base) + elem_off);
    uint2 v = p[lane];
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

static __device__ __forceinline__ void hip_store4_f16(float* base, size_t elem_off, int lane, float4 v) {
    uint2* p = reinterpret_cast<uint2*>(reinterpret_cast<__half*>(base) + elem_off);
    __half2 a = __float22half2_rn(make_float2(v.x, v.y));
    __half2 b = __float22half2_rn(make_float2(v.z, v.w));
    p[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

__global__ void hip_qk_norm_rope_kv_multi_k(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    HipKvMultiArgs16 args, const int* __restrict__ d_pos, const int* __restrict__ d_kv_pos,
    int n_users, int n_head, int n_head_kv, int dh, int rope_dim, float rope_theta, float eps, int neox, float norm_offset, int store_kv)
{
    int h = blockIdx.x, lt = blockIdx.y, u = blockIdx.z;
    if (u >= n_users) return;
    int ku = args.d_len ? args.d_len[u] : args.len[u];
    if (lt >= ku) return;
    int uoff = args.d_off ? args.d_off[u] : args.off[u];
    int t = uoff + lt, lane = threadIdx.x, pos = d_pos[t], kv_pos = d_kv_pos[t], max_ctx = args.cap[u], half_r = rope_dim >> 1;
    __shared__ float sm_v[256];
    if (h < n_head) {
        float* qh = q + ((size_t)t * n_head + h) * dh;
        float sq = 0.0f;
        for (int d = lane; d < dh; d += 32) { float val = qh[d]; sm_v[d] = val; sq += val * val; }
        sq = s_warp_sum32(sq);
        if (q_norm_w != nullptr) {
            float inv = rsqrtf(sq / (float)dh + eps);
            for (int d = lane; d < dh; d += 32) sm_v[d] = sm_v[d] * inv * (q_norm_w[d] + norm_offset);
            __syncthreads();
        }
        if (neox == 2) {
            int half_dh = dh >> 1;
            for (int d = lane; d < dh; d += 32) qh[d] = sm_v[d];
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)dh), c = cosf(ang), s = sinf(ang);
                float x0 = sm_v[i], x1 = sm_v[i + half_dh];
                qh[i] = x0 * c - x1 * s; qh[i + half_dh] = x0 * s + x1 * c;
            }
        } else {
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)rope_dim), c = cosf(ang), s = sinf(ang);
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
        sq = s_warp_sum32(sq);
        if (k_norm_w != nullptr) {
            float inv = rsqrtf(sq / (float)dh + eps);
            for (int d = lane; d < dh; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
            __syncthreads();
        }
        if (neox == 2) {
            int half_dh = dh >> 1;
            for (int d = lane; d < dh; d += 32) kh[d] = sm_v[d];
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)dh), c = cosf(ang), s = sinf(ang);
                float x0 = sm_v[i], x1 = sm_v[i + half_dh], r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
                kh[i] = r0; kh[i + half_dh] = r1; sm_v[i] = r0; sm_v[i + half_dh] = r1;
            }
        } else {
            for (int i = lane; i < half_r; i += 32) {
                float ang = (float)pos * powf(rope_theta, -2.0f * (float)i / (float)rope_dim), c = cosf(ang), s = sinf(ang);
                int i0 = neox ? i : (2 * i), i1 = neox ? (i + half_r) : (2 * i + 1);
                float x0 = sm_v[i0], x1 = sm_v[i1], r0 = x0 * c - x1 * s, r1 = x0 * s + x1 * c;
                kh[i0] = r0; kh[i1] = r1; sm_v[i0] = r0; sm_v[i1] = r1;
            }
            for (int d = rope_dim + lane; d < dh; d += 32) kh[d] = sm_v[d];
        }
        __syncthreads();
        if (store_kv && kv_pos >= 0 && (args.ring_mask != 0 || kv_pos < max_ctx)) {
            __half* kc = args.d_kc ? args.d_kc[u] : args.kc[u];
            __half* vc = args.d_vc ? args.d_vc[u] : args.vc[u];
            int slot = args.ring_mask ? (kv_pos & args.ring_mask) : kv_pos;
            size_t off = ((size_t)slot * n_head_kv + kh_idx) * dh;
            for (int d = lane; d < dh; d += 32) { kc[off + d] = __float2half(sm_v[d]); vc[off + d] = __float2half(vh[d]); }
        }
    }
}

__global__ void hip_gdn_conv_silu_chain_multi_roll_v4_k(
    const float* __restrict__ prev_qkv_raw, const int* __restrict__ d_prev_offs, const int* __restrict__ d_prev_accs,
    const float* __restrict__ qkv_raw, const float* __restrict__ conv_w, HipGdnMultiArgs16 args,
    float* __restrict__ qkv_out, int conv_dim, int n_users)
{
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int u = blockIdx.y;
    int cd4 = conv_dim >> 2;
    if (c4 >= cd4 || u >= n_users) return;
    int ku = args.d_len ? args.d_len[u] : args.len[u];
    if (ku <= 0) return;
    int uoff = args.d_off ? args.d_off[u] : args.off[u];
    float4* cs4 = reinterpret_cast<float4*>(args.d_conv ? args.d_conv[u] : args.conv[u]);
    float4 h0 = cs4[(size_t)0 * cd4 + c4];
    float4 h1 = cs4[(size_t)1 * cd4 + c4];
    float4 h2 = cs4[(size_t)2 * cd4 + c4];
    int p_acc = (prev_qkv_raw && d_prev_accs) ? d_prev_accs[u] : 0;
    if (p_acc > 0) {
        const float4* pqr4 = reinterpret_cast<const float4*>(prev_qkv_raw + (size_t)d_prev_offs[u] * (size_t)conv_dim);
        int t_beg = (p_acc > 3) ? (p_acc - 3) : 0;
        for (int t = t_beg; t < p_acc; ++t) {
            float4 x = pqr4[(size_t)t * cd4 + c4];
            h0 = h1; h1 = h2; h2 = x;
        }
        cs4[(size_t)0 * cd4 + c4] = h0;
        cs4[(size_t)1 * cd4 + c4] = h1;
        cs4[(size_t)2 * cd4 + c4] = h2;
    }
    const float4* qr4 = reinterpret_cast<const float4*>(qkv_raw + (size_t)uoff * (size_t)conv_dim);
    float4* qo4 = reinterpret_cast<float4*>(qkv_out + (size_t)uoff * (size_t)conv_dim);
    const float4* cw4 = reinterpret_cast<const float4*>(conv_w) + (size_t)c4 * 4u;
    float4 wa = cw4[0], wb = cw4[1], wc = cw4[2], wd = cw4[3];
    float4 w0 = make_float4(wa.x, wb.x, wc.x, wd.x);
    float4 w1 = make_float4(wa.y, wb.y, wc.y, wd.y);
    float4 w2 = make_float4(wa.z, wb.z, wc.z, wd.z);
    float4 w3 = make_float4(wa.w, wb.w, wc.w, wd.w);
    for (int t = 0; t < ku; ++t) {
        float4 x = qr4[(size_t)t * cd4 + c4];
        float a0 = fmaf(h0.x, w0.x, fmaf(h1.x, w1.x, fmaf(h2.x, w2.x, x.x * w3.x)));
        float a1 = fmaf(h0.y, w0.y, fmaf(h1.y, w1.y, fmaf(h2.y, w2.y, x.y * w3.y)));
        float a2 = fmaf(h0.z, w0.z, fmaf(h1.z, w1.z, fmaf(h2.z, w2.z, x.z * w3.z)));
        float a3 = fmaf(h0.w, w0.w, fmaf(h1.w, w1.w, fmaf(h2.w, w2.w, x.w * w3.w)));
        qo4[(size_t)t * cd4 + c4] = make_float4(
            a0 / (1.0f + __expf(-a0)),
            a1 / (1.0f + __expf(-a1)),
            a2 / (1.0f + __expf(-a2)),
            a3 / (1.0f + __expf(-a3)));
        h0 = h1; h1 = h2; h2 = x;
    }
}

__global__ void hip_gdn_conv_silu_chain_multi_roll_k(
    const float* __restrict__ prev_qkv_raw, const int* __restrict__ d_prev_offs, const int* __restrict__ d_prev_accs,
    const float* __restrict__ qkv_raw, const float* __restrict__ conv_w, HipGdnMultiArgs16 args,
    float* __restrict__ qkv_out, int conv_dim, int d_conv, int n_users)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x, u = blockIdx.y;
    if (c >= conv_dim || u >= n_users) return;
    int ku = args.d_len ? args.d_len[u] : args.len[u];
    if (ku <= 0) return;
    int uoff = args.d_off ? args.d_off[u] : args.off[u];
    float* cs = args.d_conv ? args.d_conv[u] : args.conv[u];
    int hist = d_conv - 1;
    float h0 = (hist >= 1) ? cs[(size_t)0 * conv_dim + c] : 0.0f;
    float h1 = (hist >= 2) ? cs[(size_t)1 * conv_dim + c] : 0.0f;
    float h2 = (hist >= 3) ? cs[(size_t)2 * conv_dim + c] : 0.0f;
    int p_acc = (prev_qkv_raw && d_prev_accs) ? d_prev_accs[u] : 0;
    if (p_acc > 0) {
        const float* pqr = prev_qkv_raw + (size_t)d_prev_offs[u] * (size_t)conv_dim;
        for (int t = 0; t < p_acc; ++t) { float x = pqr[(size_t)t * conv_dim + c]; h0 = h1; h1 = h2; h2 = x; }
        if (hist >= 1) cs[(size_t)0 * conv_dim + c] = h0;
        if (hist >= 2) cs[(size_t)1 * conv_dim + c] = h1;
        if (hist >= 3) cs[(size_t)2 * conv_dim + c] = h2;
    }
    const float* qr = qkv_raw + (size_t)uoff * (size_t)conv_dim;
    float* qo = qkv_out + (size_t)uoff * (size_t)conv_dim;
    const float* wc = conv_w + (size_t)c * (size_t)d_conv;
    float w0 = wc[0], w1 = (d_conv > 1) ? wc[1] : 0.0f, w2 = (d_conv > 2) ? wc[2] : 0.0f, w3 = (d_conv > 3) ? wc[3] : 0.0f;
    for (int t = 0; t < ku; ++t) {
        float x = qr[(size_t)t * conv_dim + c];
        float acc = (d_conv == 4) ? fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))) : (x * w0);
        qo[(size_t)t * conv_dim + c] = acc / (1.0f + __expf(-acc));
        h0 = h1; h1 = h2; h2 = x;
    }
}

static __device__ __forceinline__ void hip_store_q8_1_lane8(void* out_q8_v, size_t blk_idx, float4 v, int lane) {
    int grp_lane = lane & 7;
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    int qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor(qsum, 1, 32);
    qsum += __shfl_xor(qsum, 2, 32);
    qsum += __shfl_xor(qsum, 4, 32);
    int32_t pk = (int32_t)(((uint32_t)(uint8_t)(int8_t)q0) | (((uint32_t)(uint8_t)(int8_t)q1) << 8) | (((uint32_t)(uint8_t)(int8_t)q2) << 16) | (((uint32_t)(uint8_t)(int8_t)q3) << 24));
    int32_t* dst = reinterpret_cast<int32_t*>(out_q8_v) + blk_idx * 10u;
    if (grp_lane == 0) {
        dst[0] = __float_as_int(d);
        dst[1] = qsum;
    }
    dst[2 + grp_lane] = pk;
}

__global__ void hip_copy_u32_k(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void hip_copy_u128_k(uint4* __restrict__ dst, const uint4* __restrict__ src, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) dst[i] = src[i];
}

extern "C" int rad_llm_copy_u32(void* s_v, void* dst, const void* src, int n_u32) {
    if (!dst || !src || n_u32 <= 0) return 1;
    hipStream_t s = (hipStream_t)s_v;
    if ((n_u32 & 3) == 0 && ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u)) {
        int n4 = n_u32 >> 2;
        hip_copy_u128_k<<<dim3((n4 + 255) / 256), dim3(256), 0, s>>>(
            reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(src), n4);
    } else {
        hip_copy_u32_k<<<dim3((n_u32 + 255) / 256), dim3(256), 0, s>>>(
            reinterpret_cast<uint32_t*>(dst), reinterpret_cast<const uint32_t*>(src), n_u32);
    }
    return 0;
}

template<int MAX_T>
__global__ __launch_bounds__(512, 3) void hip_gdn_fused_conv_recur_1v_128_k(
    const float* __restrict__ prev_qkv_raw, const float* __restrict__ prev_qkv_conv,
    const float* __restrict__ prev_alpha, const float* __restrict__ prev_beta,
    const int* __restrict__ d_prev_offs, const int* __restrict__ d_prev_accs,
    const float* __restrict__ qkv_raw, const float* __restrict__ conv_w, float* __restrict__ qkv_conv,
    const float* __restrict__ z, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_norm,
    HipGdnMultiArgs16 args, float* __restrict__ out, void* __restrict__ out_q8,
    int n_k_heads, int n_v_heads, int n_users, float eps, int state_f16)
{
    int u = blockIdx.x, hv = blockIdx.y;
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    if (u >= n_users || hv >= n_v_heads) return;
    int ku = args.d_len ? args.d_len[u] : args.len[u];
    if (ku <= 0) return;
    int v_per_k = n_v_heads / nk;
    int hk = (n_k_heads < 0) ? (hv / v_per_k) : (hv % nk);
    bool is_first_v = (n_k_heads < 0) ? ((hv % v_per_k) == 0) : (hv < nk);
    int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31, row0 = sg * 8;
    int q_dim = nk * 128, v_dim = n_v_heads * 128, conv_dim = q_dim * 2 + v_dim;
    int cd4 = conv_dim >> 2;
    int uoff = args.d_off ? args.d_off[u] : args.off[u];
    int p_acc = (prev_qkv_raw && d_prev_accs) ? d_prev_accs[u] : 0;
    float* ssm_state = args.d_ssm ? args.d_ssm[u] : args.ssm[u];
    float4* cs4 = reinterpret_cast<float4*>(args.d_conv ? args.d_conv[u] : args.conv[u]);
    const float4* qr4 = reinterpret_cast<const float4*>(qkv_raw + (size_t)uoff * (size_t)conv_dim);
    float4* qo4 = qkv_conv ? reinterpret_cast<float4*>(qkv_conv + (size_t)uoff * (size_t)conv_dim) : nullptr;
    float aeps = fabsf(eps);
    int use_sig = (eps < 0.0f) ? 1 : 0;

    __shared__ float4 sm_q[MAX_T][32];
    __shared__ float4 sm_k[MAX_T][32];
    __shared__ float4 sm_v[MAX_T][32];
    __shared__ union {
        float y[MAX_T][128];
        float4 pk[MAX_T][32];
    } sm_yp;
    __shared__ float sm_sc[MAX_T][3];

    if (sg < 3) {
        int c4_base = (sg == 0) ? (hk * 32)
            : ((sg == 1) ? ((nk + hk) * 32) : ((2 * nk + hv) * 32));
        bool do_write = (sg == 2) || is_first_v;
        int c4 = c4_base + lane;
        float4 h0 = cs4[(size_t)0 * cd4 + c4];
        float4 h1 = cs4[(size_t)1 * cd4 + c4];
        float4 h2 = cs4[(size_t)2 * cd4 + c4];
        if (p_acc > 0) {
            const float4* pqr4 = reinterpret_cast<const float4*>(prev_qkv_raw + (size_t)d_prev_offs[u] * (size_t)conv_dim);
            int t_beg = (p_acc > 3) ? (p_acc - 3) : 0;
            for (int t = t_beg; t < p_acc; ++t) {
                float4 x = pqr4[(size_t)t * cd4 + c4];
                h0 = h1; h1 = h2; h2 = x;
            }
            if (do_write) {
                cs4[(size_t)0 * cd4 + c4] = h0;
                cs4[(size_t)1 * cd4 + c4] = h1;
                cs4[(size_t)2 * cd4 + c4] = h2;
            }
        }
        const float4* cw4 = reinterpret_cast<const float4*>(conv_w) + (size_t)c4 * 4u;
        float4 wa = cw4[0], wb = cw4[1], wc = cw4[2], wd = cw4[3];
        float4 w0 = make_float4(wa.x, wb.x, wc.x, wd.x);
        float4 w1 = make_float4(wa.y, wb.y, wc.y, wd.y);
        float4 w2 = make_float4(wa.z, wb.z, wc.z, wd.z);
        float4 w3 = make_float4(wa.w, wb.w, wc.w, wd.w);
        for (int t = 0; t < ku; ++t) {
            float4 x = qr4[(size_t)t * cd4 + c4];
            float a0 = fmaf(h0.x, w0.x, fmaf(h1.x, w1.x, fmaf(h2.x, w2.x, x.x * w3.x)));
            float a1 = fmaf(h0.y, w0.y, fmaf(h1.y, w1.y, fmaf(h2.y, w2.y, x.y * w3.y)));
            float a2 = fmaf(h0.z, w0.z, fmaf(h1.z, w1.z, fmaf(h2.z, w2.z, x.z * w3.z)));
            float a3 = fmaf(h0.w, w0.w, fmaf(h1.w, w1.w, fmaf(h2.w, w2.w, x.w * w3.w)));
            float4 sv = make_float4(
                a0 / (1.0f + __expf(-a0)),
                a1 / (1.0f + __expf(-a1)),
                a2 / (1.0f + __expf(-a2)),
                a3 / (1.0f + __expf(-a3)));
            if (qo4 && do_write) qo4[(size_t)t * cd4 + c4] = sv;
            if (t < MAX_T) {
                if (sg == 0) {
                    float inv_q = rsqrtf(s_warp_sum32(sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w) + aeps) * 0.08838834764831845f;
                    sm_q[t][lane] = make_float4(sv.x * inv_q, sv.y * inv_q, sv.z * inv_q, sv.w * inv_q);
                } else if (sg == 1) {
                    float inv_k = rsqrtf(s_warp_sum32(sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w) + aeps);
                    sm_k[t][lane] = make_float4(sv.x * inv_k, sv.y * inv_k, sv.z * inv_k, sv.w * inv_k);
                } else {
                    sm_v[t][lane] = sv;
                }
            }
            h0 = h1; h1 = h2; h2 = x;
        }
    }

    float sa = ssm_a[hv], dt_b = ssm_dt[hv];
    size_t h_off = (size_t)hv * 16384u;
    float4 sr[8];
    if (state_f16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = hip_load4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane];
    }

    int p_acc_ssm = (prev_qkv_conv && d_prev_accs) ? d_prev_accs[u] : 0;
    if (p_acc_ssm > 0) {
        int p_off = d_prev_offs[u];
        const float* pqkv = prev_qkv_conv + (size_t)p_off * (size_t)conv_dim;
        const float* pa_u = prev_alpha + (size_t)p_off * (size_t)n_v_heads;
        const float* pb_u = prev_beta + (size_t)p_off * (size_t)n_v_heads;
        for (int p0 = 0; p0 < p_acc_ssm; p0 += MAX_T) {
            int pblk = min(MAX_T, p_acc_ssm - p0);
            if (sg < pblk) {
                int t = p0 + sg;
                const float* qt = pqkv + (size_t)t * (size_t)conv_dim;
                float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
                float inv_k = rsqrtf(s_warp_sum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + aeps);
                sm_yp.pk[sg][lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
                if (lane == 0) {
                    float a_in = pa_u[(size_t)t * n_v_heads + hv] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
                    sm_sc[sg][0] = __expf(sa * sp);
                    sm_sc[sg][1] = 1.0f / (1.0f + __expf(-pb_u[(size_t)t * n_v_heads + hv]));
                }
            }
            __syncthreads();
            for (int j = 0; j < pblk; ++j) {
                const float* qt = pqkv + (size_t)(p0 + j) * (size_t)conv_dim;
                float4 kv = sm_yp.pk[j][lane]; float decay = sm_sc[j][0], bv = sm_sc[j][1];
                const float4* vh4 = reinterpret_cast<const float4*>(qt + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0);
                {
                    float4 vh0 = vh4[0];
                    float d0, d1, d2, d3;
                    sr[0].x *= decay; sr[0].y *= decay; sr[0].z *= decay; sr[0].w *= decay;
                    d0 = fmaf(sr[0].x, kv.x, fmaf(sr[0].y, kv.y, fmaf(sr[0].z, kv.z, sr[0].w * kv.w)));
                    sr[1].x *= decay; sr[1].y *= decay; sr[1].z *= decay; sr[1].w *= decay;
                    d1 = fmaf(sr[1].x, kv.x, fmaf(sr[1].y, kv.y, fmaf(sr[1].z, kv.z, sr[1].w * kv.w)));
                    sr[2].x *= decay; sr[2].y *= decay; sr[2].z *= decay; sr[2].w *= decay;
                    d2 = fmaf(sr[2].x, kv.x, fmaf(sr[2].y, kv.y, fmaf(sr[2].z, kv.z, sr[2].w * kv.w)));
                    sr[3].x *= decay; sr[3].y *= decay; sr[3].z *= decay; sr[3].w *= decay;
                    d3 = fmaf(sr[3].x, kv.x, fmaf(sr[3].y, kv.y, fmaf(sr[3].z, kv.z, sr[3].w * kv.w)));
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_xor(d0, off, 32); d1 += __shfl_xor(d1, off, 32);
                        d2 += __shfl_xor(d2, off, 32); d3 += __shfl_xor(d3, off, 32);
                    }
                    d0 = (vh0.x - d0) * bv; d1 = (vh0.y - d1) * bv; d2 = (vh0.z - d2) * bv; d3 = (vh0.w - d3) * bv;
                    sr[0].x = fmaf(kv.x, d0, sr[0].x); sr[0].y = fmaf(kv.y, d0, sr[0].y); sr[0].z = fmaf(kv.z, d0, sr[0].z); sr[0].w = fmaf(kv.w, d0, sr[0].w);
                    sr[1].x = fmaf(kv.x, d1, sr[1].x); sr[1].y = fmaf(kv.y, d1, sr[1].y); sr[1].z = fmaf(kv.z, d1, sr[1].z); sr[1].w = fmaf(kv.w, d1, sr[1].w);
                    sr[2].x = fmaf(kv.x, d2, sr[2].x); sr[2].y = fmaf(kv.y, d2, sr[2].y); sr[2].z = fmaf(kv.z, d2, sr[2].z); sr[2].w = fmaf(kv.w, d2, sr[2].w);
                    sr[3].x = fmaf(kv.x, d3, sr[3].x); sr[3].y = fmaf(kv.y, d3, sr[3].y); sr[3].z = fmaf(kv.z, d3, sr[3].z); sr[3].w = fmaf(kv.w, d3, sr[3].w);
                }
                {
                    float4 vh1 = vh4[1];
                    float d0, d1, d2, d3;
                    sr[4].x *= decay; sr[4].y *= decay; sr[4].z *= decay; sr[4].w *= decay;
                    d0 = fmaf(sr[4].x, kv.x, fmaf(sr[4].y, kv.y, fmaf(sr[4].z, kv.z, sr[4].w * kv.w)));
                    sr[5].x *= decay; sr[5].y *= decay; sr[5].z *= decay; sr[5].w *= decay;
                    d1 = fmaf(sr[5].x, kv.x, fmaf(sr[5].y, kv.y, fmaf(sr[5].z, kv.z, sr[5].w * kv.w)));
                    sr[6].x *= decay; sr[6].y *= decay; sr[6].z *= decay; sr[6].w *= decay;
                    d2 = fmaf(sr[6].x, kv.x, fmaf(sr[6].y, kv.y, fmaf(sr[6].z, kv.z, sr[6].w * kv.w)));
                    sr[7].x *= decay; sr[7].y *= decay; sr[7].z *= decay; sr[7].w *= decay;
                    d3 = fmaf(sr[7].x, kv.x, fmaf(sr[7].y, kv.y, fmaf(sr[7].z, kv.z, sr[7].w * kv.w)));
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_xor(d0, off, 32); d1 += __shfl_xor(d1, off, 32);
                        d2 += __shfl_xor(d2, off, 32); d3 += __shfl_xor(d3, off, 32);
                    }
                    d0 = (vh1.x - d0) * bv; d1 = (vh1.y - d1) * bv; d2 = (vh1.z - d2) * bv; d3 = (vh1.w - d3) * bv;
                    sr[4].x = fmaf(kv.x, d0, sr[4].x); sr[4].y = fmaf(kv.y, d0, sr[4].y); sr[4].z = fmaf(kv.z, d0, sr[4].z); sr[4].w = fmaf(kv.w, d0, sr[4].w);
                    sr[5].x = fmaf(kv.x, d1, sr[5].x); sr[5].y = fmaf(kv.y, d1, sr[5].y); sr[5].z = fmaf(kv.z, d1, sr[5].z); sr[5].w = fmaf(kv.w, d1, sr[5].w);
                    sr[6].x = fmaf(kv.x, d2, sr[6].x); sr[6].y = fmaf(kv.y, d2, sr[6].y); sr[6].z = fmaf(kv.z, d2, sr[6].z); sr[6].w = fmaf(kv.w, d2, sr[6].w);
                    sr[7].x = fmaf(kv.x, d3, sr[7].x); sr[7].y = fmaf(kv.y, d3, sr[7].y); sr[7].z = fmaf(kv.z, d3, sr[7].z); sr[7].w = fmaf(kv.w, d3, sr[7].w);
                }
            }
            if (p0 + MAX_T < p_acc_ssm) __syncthreads();
        }
        if (state_f16) {
#pragma unroll
            for (int i = 0; i < 8; ++i) hip_store4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i];
        }
    }
    __syncthreads();

    for (int t0 = 0; t0 < ku; t0 += MAX_T) {
        int tblk = min(MAX_T, ku - t0);
        if (t0 > 0) {
            __syncthreads();
            if (sg < tblk) {
                int t = uoff + t0 + sg;
                const float* qt = qkv_conv + (size_t)t * (size_t)conv_dim;
                float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
                float inv_q = rsqrtf(s_warp_sum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + aeps) * 0.08838834764831845f;
                float4 qn = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
                sm_q[sg][lane] = qn;
                float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
                float inv_k = rsqrtf(s_warp_sum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + aeps);
                float4 kn = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
                sm_k[sg][lane] = kn;
                float kq = s_warp_sum32(fmaf(qn.x, kn.x, fmaf(qn.y, kn.y, fmaf(qn.z, kn.z, qn.w * kn.w))));
                if (lane == 0) sm_sc[sg][2] = kq;
            }
        } else {
            if (sg < tblk) {
                float4 qn = sm_q[sg][lane], kn = sm_k[sg][lane];
                float kq = s_warp_sum32(fmaf(qn.x, kn.x, fmaf(qn.y, kn.y, fmaf(qn.z, kn.z, qn.w * kn.w))));
                if (lane == 0) sm_sc[sg][2] = kq;
            }
        }
        if (sg < tblk && lane == 0) {
            int t = uoff + t0 + sg;
            float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
            float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
            sm_sc[sg][0] = __expf(sa * sp);
            sm_sc[sg][1] = 1.0f / (1.0f + __expf(-beta[(size_t)t * n_v_heads + hv]));
        }
        __syncthreads();
        for (int j = 0; j < tblk; ++j) {
            float4 qv = sm_q[j][lane], kv = sm_k[j][lane];
            float decay = sm_sc[j][0], bv = sm_sc[j][1], kq = sm_sc[j][2];
            bool need_up = (t0 + j + 1 < ku);
            float4 vy0, vy1;
            if (t0 == 0) {
                vy0 = sm_v[j][sg * 2 + 0];
                vy1 = sm_v[j][sg * 2 + 1];
            } else {
                const float* qt = qkv_conv + (size_t)(uoff + t0 + j) * (size_t)conv_dim;
                const float4* vh4 = reinterpret_cast<const float4*>(qt + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0);
                vy0 = vh4[0];
                vy1 = vh4[1];
            }
            auto step4 = [&](int r_i, float4 vy) {
                sr[r_i].x *= decay; sr[r_i].y *= decay; sr[r_i].z *= decay; sr[r_i].w *= decay;
                sr[r_i + 1].x *= decay; sr[r_i + 1].y *= decay; sr[r_i + 1].z *= decay; sr[r_i + 1].w *= decay;
                sr[r_i + 2].x *= decay; sr[r_i + 2].y *= decay; sr[r_i + 2].z *= decay; sr[r_i + 2].w *= decay;
                sr[r_i + 3].x *= decay; sr[r_i + 3].y *= decay; sr[r_i + 3].z *= decay; sr[r_i + 3].w *= decay;
                float a0 = fmaf(sr[r_i].x, kv.x, fmaf(sr[r_i].y, kv.y, fmaf(sr[r_i].z, kv.z, sr[r_i].w * kv.w)));
                float a1 = fmaf(sr[r_i + 1].x, kv.x, fmaf(sr[r_i + 1].y, kv.y, fmaf(sr[r_i + 1].z, kv.z, sr[r_i + 1].w * kv.w)));
                float a2 = fmaf(sr[r_i + 2].x, kv.x, fmaf(sr[r_i + 2].y, kv.y, fmaf(sr[r_i + 2].z, kv.z, sr[r_i + 2].w * kv.w)));
                float a3 = fmaf(sr[r_i + 3].x, kv.x, fmaf(sr[r_i + 3].y, kv.y, fmaf(sr[r_i + 3].z, kv.z, sr[r_i + 3].w * kv.w)));
                float b0 = fmaf(sr[r_i].x, qv.x, fmaf(sr[r_i].y, qv.y, fmaf(sr[r_i].z, qv.z, sr[r_i].w * qv.w)));
                float b1 = fmaf(sr[r_i + 1].x, qv.x, fmaf(sr[r_i + 1].y, qv.y, fmaf(sr[r_i + 1].z, qv.z, sr[r_i + 1].w * qv.w)));
                float b2 = fmaf(sr[r_i + 2].x, qv.x, fmaf(sr[r_i + 2].y, qv.y, fmaf(sr[r_i + 2].z, qv.z, sr[r_i + 2].w * qv.w)));
                float b3 = fmaf(sr[r_i + 3].x, qv.x, fmaf(sr[r_i + 3].y, qv.y, fmaf(sr[r_i + 3].z, qv.z, sr[r_i + 3].w * qv.w)));
#pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) {
                    a0 += __shfl_xor(a0, sh, 32); a1 += __shfl_xor(a1, sh, 32);
                    a2 += __shfl_xor(a2, sh, 32); a3 += __shfl_xor(a3, sh, 32);
                    b0 += __shfl_xor(b0, sh, 32); b1 += __shfl_xor(b1, sh, 32);
                    b2 += __shfl_xor(b2, sh, 32); b3 += __shfl_xor(b3, sh, 32);
                }
                float d0 = (vy.x - a0) * bv, d1 = (vy.y - a1) * bv;
                float d2 = (vy.z - a2) * bv, d3 = (vy.w - a3) * bv;
                if (lane == 0) {
                    sm_yp.y[j][row0 + r_i] = fmaf(d0, kq, b0);
                    sm_yp.y[j][row0 + r_i + 1] = fmaf(d1, kq, b1);
                    sm_yp.y[j][row0 + r_i + 2] = fmaf(d2, kq, b2);
                    sm_yp.y[j][row0 + r_i + 3] = fmaf(d3, kq, b3);
                }
                if (need_up) {
                    sr[r_i].x = fmaf(kv.x, d0, sr[r_i].x); sr[r_i].y = fmaf(kv.y, d0, sr[r_i].y); sr[r_i].z = fmaf(kv.z, d0, sr[r_i].z); sr[r_i].w = fmaf(kv.w, d0, sr[r_i].w);
                    sr[r_i + 1].x = fmaf(kv.x, d1, sr[r_i + 1].x); sr[r_i + 1].y = fmaf(kv.y, d1, sr[r_i + 1].y); sr[r_i + 1].z = fmaf(kv.z, d1, sr[r_i + 1].z); sr[r_i + 1].w = fmaf(kv.w, d1, sr[r_i + 1].w);
                    sr[r_i + 2].x = fmaf(kv.x, d2, sr[r_i + 2].x); sr[r_i + 2].y = fmaf(kv.y, d2, sr[r_i + 2].y); sr[r_i + 2].z = fmaf(kv.z, d2, sr[r_i + 2].z); sr[r_i + 2].w = fmaf(kv.w, d2, sr[r_i + 2].w);
                    sr[r_i + 3].x = fmaf(kv.x, d3, sr[r_i + 3].x); sr[r_i + 3].y = fmaf(kv.y, d3, sr[r_i + 3].y); sr[r_i + 3].z = fmaf(kv.z, d3, sr[r_i + 3].z); sr[r_i + 3].w = fmaf(kv.w, d3, sr[r_i + 3].w);
                }
            };
            step4(0, vy0);
            step4(4, vy1);
        }
        __syncthreads();
        if (sg < tblk) {
            size_t base = ((size_t)(uoff + t0 + sg) * n_v_heads + hv) * 128u;
            float4 yo = reinterpret_cast<const float4*>(sm_yp.y[sg])[lane];
            float inv = rsqrtf(s_warp_sum32(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w) * (1.0f / 128.0f) + aeps);
            float4 wv_norm = reinterpret_cast<const float4*>(ssm_norm)[lane];
            float4 zv = reinterpret_cast<const float4*>(z + base)[lane];
            float4 ov = make_float4(
                yo.x * inv * wv_norm.x * (use_sig ? (1.0f / (1.0f + __expf(-zv.x))) : (zv.x / (1.0f + __expf(-zv.x)))),
                yo.y * inv * wv_norm.y * (use_sig ? (1.0f / (1.0f + __expf(-zv.y))) : (zv.y / (1.0f + __expf(-zv.y)))),
                yo.z * inv * wv_norm.z * (use_sig ? (1.0f / (1.0f + __expf(-zv.z))) : (zv.z / (1.0f + __expf(-zv.z)))),
                yo.w * inv * wv_norm.w * (use_sig ? (1.0f / (1.0f + __expf(-zv.w))) : (zv.w / (1.0f + __expf(-zv.w)))));
            if (out_q8) {
                size_t blk_idx = ((size_t)(uoff + t0 + sg) * (size_t)n_v_heads + (size_t)hv) * 4u + (size_t)(lane >> 3);
                hip_store_q8_1_lane8(out_q8, blk_idx, ov, lane);
            } else {
                reinterpret_cast<float4*>(out + base)[lane] = ov;
            }
        }
    }
}

template<int MAX_T>
__global__ __launch_bounds__(512, 4) void hip_gdn_recur_chain_multi_roll_128_k(
    const float* __restrict__ prev_qkv_conv, const float* __restrict__ prev_alpha, const float* __restrict__ prev_beta,
    const int* __restrict__ d_prev_offs, const int* __restrict__ d_prev_accs,
    const float* __restrict__ qkv_conv, const float* __restrict__ z, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_norm,
    HipGdnMultiArgs16 args, float* __restrict__ out, void* __restrict__ out_q8, int n_k_heads, int n_v_heads, int n_users, float eps, int state_f16)
{
    int u = blockIdx.x, hv = blockIdx.y;
    if (hv >= n_v_heads || u >= n_users) return;
    int ku = args.d_len ? args.d_len[u] : args.len[u];
    if (ku <= 0) return;
    float* ssm_state = args.d_ssm ? args.d_ssm[u] : args.ssm[u];
    int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31, row0 = sg * 8;
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * 128, v_dim = n_v_heads * 128, conv_dim = q_dim * 2 + v_dim;
    float aeps = fabsf(eps), sa = ssm_a[hv], dt_b = ssm_dt[hv];
    int use_sig = (eps < 0.0f) ? 1 : 0;
    size_t h_off = (size_t)hv * 16384u;
    __shared__ float4 sm_q[MAX_T][32], sm_k[MAX_T][32], sm_v[MAX_T][32];
    __shared__ float sm_y[MAX_T][128], sm_sc[MAX_T][3];
    float4 sr[8];
    if (state_f16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = hip_load4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane);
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
        for (int p0 = 0; p0 < p_acc; p0 += MAX_T) {
            int pblk = min(MAX_T, p_acc - p0);
            if (sg < pblk) {
                int t = p0 + sg;
                const float* qt = pqkv + (size_t)t * (size_t)conv_dim;
                float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
                float inv_k = rsqrtf(s_warp_sum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + aeps);
                sm_k[sg][lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
                sm_v[sg][lane] = reinterpret_cast<const float4*>(qt + (size_t)(q_dim * 2) + (size_t)hv * 128u)[lane];
                if (lane == 0) {
                    float a_in = pa_u[(size_t)t * n_v_heads + hv] + dt_b;
                    float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
                    sm_sc[sg][0] = __expf(sa * sp);
                    sm_sc[sg][1] = 1.0f / (1.0f + __expf(-pb_u[(size_t)t * n_v_heads + hv]));
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int j = 0; j < pblk; ++j) {
                float4 kv = sm_k[j][lane]; float decay = sm_sc[j][0], bv = sm_sc[j][1];
                {
                    float4 vh0 = sm_v[j][sg * 2 + 0];
                    float d0, d1, d2, d3;
                    sr[0].x *= decay; sr[0].y *= decay; sr[0].z *= decay; sr[0].w *= decay;
                    d0 = fmaf(sr[0].x, kv.x, fmaf(sr[0].y, kv.y, fmaf(sr[0].z, kv.z, sr[0].w * kv.w)));
                    sr[1].x *= decay; sr[1].y *= decay; sr[1].z *= decay; sr[1].w *= decay;
                    d1 = fmaf(sr[1].x, kv.x, fmaf(sr[1].y, kv.y, fmaf(sr[1].z, kv.z, sr[1].w * kv.w)));
                    sr[2].x *= decay; sr[2].y *= decay; sr[2].z *= decay; sr[2].w *= decay;
                    d2 = fmaf(sr[2].x, kv.x, fmaf(sr[2].y, kv.y, fmaf(sr[2].z, kv.z, sr[2].w * kv.w)));
                    sr[3].x *= decay; sr[3].y *= decay; sr[3].z *= decay; sr[3].w *= decay;
                    d3 = fmaf(sr[3].x, kv.x, fmaf(sr[3].y, kv.y, fmaf(sr[3].z, kv.z, sr[3].w * kv.w)));
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_xor(d0, off, 32); d1 += __shfl_xor(d1, off, 32);
                        d2 += __shfl_xor(d2, off, 32); d3 += __shfl_xor(d3, off, 32);
                    }
                    d0 = (vh0.x - d0) * bv; d1 = (vh0.y - d1) * bv; d2 = (vh0.z - d2) * bv; d3 = (vh0.w - d3) * bv;
                    sr[0].x = fmaf(kv.x, d0, sr[0].x); sr[0].y = fmaf(kv.y, d0, sr[0].y); sr[0].z = fmaf(kv.z, d0, sr[0].z); sr[0].w = fmaf(kv.w, d0, sr[0].w);
                    sr[1].x = fmaf(kv.x, d1, sr[1].x); sr[1].y = fmaf(kv.y, d1, sr[1].y); sr[1].z = fmaf(kv.z, d1, sr[1].z); sr[1].w = fmaf(kv.w, d1, sr[1].w);
                    sr[2].x = fmaf(kv.x, d2, sr[2].x); sr[2].y = fmaf(kv.y, d2, sr[2].y); sr[2].z = fmaf(kv.z, d2, sr[2].z); sr[2].w = fmaf(kv.w, d2, sr[2].w);
                    sr[3].x = fmaf(kv.x, d3, sr[3].x); sr[3].y = fmaf(kv.y, d3, sr[3].y); sr[3].z = fmaf(kv.z, d3, sr[3].z); sr[3].w = fmaf(kv.w, d3, sr[3].w);
                }
                {
                    float4 vh1 = sm_v[j][sg * 2 + 1];
                    float d0, d1, d2, d3;
                    sr[4].x *= decay; sr[4].y *= decay; sr[4].z *= decay; sr[4].w *= decay;
                    d0 = fmaf(sr[4].x, kv.x, fmaf(sr[4].y, kv.y, fmaf(sr[4].z, kv.z, sr[4].w * kv.w)));
                    sr[5].x *= decay; sr[5].y *= decay; sr[5].z *= decay; sr[5].w *= decay;
                    d1 = fmaf(sr[5].x, kv.x, fmaf(sr[5].y, kv.y, fmaf(sr[5].z, kv.z, sr[5].w * kv.w)));
                    sr[6].x *= decay; sr[6].y *= decay; sr[6].z *= decay; sr[6].w *= decay;
                    d2 = fmaf(sr[6].x, kv.x, fmaf(sr[6].y, kv.y, fmaf(sr[6].z, kv.z, sr[6].w * kv.w)));
                    sr[7].x *= decay; sr[7].y *= decay; sr[7].z *= decay; sr[7].w *= decay;
                    d3 = fmaf(sr[7].x, kv.x, fmaf(sr[7].y, kv.y, fmaf(sr[7].z, kv.z, sr[7].w * kv.w)));
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        d0 += __shfl_xor(d0, off, 32); d1 += __shfl_xor(d1, off, 32);
                        d2 += __shfl_xor(d2, off, 32); d3 += __shfl_xor(d3, off, 32);
                    }
                    d0 = (vh1.x - d0) * bv; d1 = (vh1.y - d1) * bv; d2 = (vh1.z - d2) * bv; d3 = (vh1.w - d3) * bv;
                    sr[4].x = fmaf(kv.x, d0, sr[4].x); sr[4].y = fmaf(kv.y, d0, sr[4].y); sr[4].z = fmaf(kv.z, d0, sr[4].z); sr[4].w = fmaf(kv.w, d0, sr[4].w);
                    sr[5].x = fmaf(kv.x, d1, sr[5].x); sr[5].y = fmaf(kv.y, d1, sr[5].y); sr[5].z = fmaf(kv.z, d1, sr[5].z); sr[5].w = fmaf(kv.w, d1, sr[5].w);
                    sr[6].x = fmaf(kv.x, d2, sr[6].x); sr[6].y = fmaf(kv.y, d2, sr[6].y); sr[6].z = fmaf(kv.z, d2, sr[6].z); sr[6].w = fmaf(kv.w, d2, sr[6].w);
                    sr[7].x = fmaf(kv.x, d3, sr[7].x); sr[7].y = fmaf(kv.y, d3, sr[7].y); sr[7].z = fmaf(kv.z, d3, sr[7].z); sr[7].w = fmaf(kv.w, d3, sr[7].w);
                }
            }
            if (p0 + MAX_T < p_acc) __syncthreads();
        }
        if (state_f16) {
#pragma unroll
            for (int i = 0; i < 8; ++i) hip_store4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane, sr[i]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i];
        }
    }
    int off = args.d_off ? args.d_off[u] : args.off[u];
    for (int t0 = 0; t0 < ku; t0 += MAX_T) {
        int tblk = min(MAX_T, ku - t0);
        if (p_acc > 0 || t0 > 0) __syncthreads();
        if (sg < tblk) {
            int t = off + t0 + sg;
            const float* qt = qkv_conv + (size_t)t * (size_t)conv_dim;
            float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
            float inv_q = rsqrtf(s_warp_sum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + aeps) * 0.08838834764831845f;
            float4 qn = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
            sm_q[sg][lane] = qn;
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float inv_k = rsqrtf(s_warp_sum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + aeps);
            float4 kn = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
            sm_k[sg][lane] = kn;
            sm_v[sg][lane] = reinterpret_cast<const float4*>(qt + (size_t)(q_dim * 2) + (size_t)hv * 128u)[lane];
            float kq = s_warp_sum32(fmaf(qn.x, kn.x, fmaf(qn.y, kn.y, fmaf(qn.z, kn.z, qn.w * kn.w))));
            if (lane == 0) {
                float a_in = alpha[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
                sm_sc[sg][0] = __expf(sa * sp);
                sm_sc[sg][1] = 1.0f / (1.0f + __expf(-beta[(size_t)t * n_v_heads + hv]));
                sm_sc[sg][2] = kq;
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int j = 0; j < tblk; ++j) {
            float4 qv = sm_q[j][lane], kv = sm_k[j][lane];
            float decay = sm_sc[j][0], bv = sm_sc[j][1], kq = sm_sc[j][2];
            bool need_up = (t0 + j + 1 < ku);
            auto step4 = [&](int r_i, float4 vy) {
                sr[r_i].x *= decay; sr[r_i].y *= decay; sr[r_i].z *= decay; sr[r_i].w *= decay;
                sr[r_i + 1].x *= decay; sr[r_i + 1].y *= decay; sr[r_i + 1].z *= decay; sr[r_i + 1].w *= decay;
                sr[r_i + 2].x *= decay; sr[r_i + 2].y *= decay; sr[r_i + 2].z *= decay; sr[r_i + 2].w *= decay;
                sr[r_i + 3].x *= decay; sr[r_i + 3].y *= decay; sr[r_i + 3].z *= decay; sr[r_i + 3].w *= decay;
                float a0 = fmaf(sr[r_i].x, kv.x, fmaf(sr[r_i].y, kv.y, fmaf(sr[r_i].z, kv.z, sr[r_i].w * kv.w)));
                float a1 = fmaf(sr[r_i + 1].x, kv.x, fmaf(sr[r_i + 1].y, kv.y, fmaf(sr[r_i + 1].z, kv.z, sr[r_i + 1].w * kv.w)));
                float a2 = fmaf(sr[r_i + 2].x, kv.x, fmaf(sr[r_i + 2].y, kv.y, fmaf(sr[r_i + 2].z, kv.z, sr[r_i + 2].w * kv.w)));
                float a3 = fmaf(sr[r_i + 3].x, kv.x, fmaf(sr[r_i + 3].y, kv.y, fmaf(sr[r_i + 3].z, kv.z, sr[r_i + 3].w * kv.w)));
                float b0 = fmaf(sr[r_i].x, qv.x, fmaf(sr[r_i].y, qv.y, fmaf(sr[r_i].z, qv.z, sr[r_i].w * qv.w)));
                float b1 = fmaf(sr[r_i + 1].x, qv.x, fmaf(sr[r_i + 1].y, qv.y, fmaf(sr[r_i + 1].z, qv.z, sr[r_i + 1].w * qv.w)));
                float b2 = fmaf(sr[r_i + 2].x, qv.x, fmaf(sr[r_i + 2].y, qv.y, fmaf(sr[r_i + 2].z, qv.z, sr[r_i + 2].w * qv.w)));
                float b3 = fmaf(sr[r_i + 3].x, qv.x, fmaf(sr[r_i + 3].y, qv.y, fmaf(sr[r_i + 3].z, qv.z, sr[r_i + 3].w * qv.w)));
#pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) {
                    a0 += __shfl_xor(a0, sh, 32); a1 += __shfl_xor(a1, sh, 32);
                    a2 += __shfl_xor(a2, sh, 32); a3 += __shfl_xor(a3, sh, 32);
                    b0 += __shfl_xor(b0, sh, 32); b1 += __shfl_xor(b1, sh, 32);
                    b2 += __shfl_xor(b2, sh, 32); b3 += __shfl_xor(b3, sh, 32);
                }
                float d0 = (vy.x - a0) * bv, d1 = (vy.y - a1) * bv;
                float d2 = (vy.z - a2) * bv, d3 = (vy.w - a3) * bv;
                if (lane == 0) {
                    sm_y[j][row0 + r_i] = fmaf(d0, kq, b0);
                    sm_y[j][row0 + r_i + 1] = fmaf(d1, kq, b1);
                    sm_y[j][row0 + r_i + 2] = fmaf(d2, kq, b2);
                    sm_y[j][row0 + r_i + 3] = fmaf(d3, kq, b3);
                }
                if (need_up) {
                    sr[r_i].x = fmaf(kv.x, d0, sr[r_i].x); sr[r_i].y = fmaf(kv.y, d0, sr[r_i].y); sr[r_i].z = fmaf(kv.z, d0, sr[r_i].z); sr[r_i].w = fmaf(kv.w, d0, sr[r_i].w);
                    sr[r_i + 1].x = fmaf(kv.x, d1, sr[r_i + 1].x); sr[r_i + 1].y = fmaf(kv.y, d1, sr[r_i + 1].y); sr[r_i + 1].z = fmaf(kv.z, d1, sr[r_i + 1].z); sr[r_i + 1].w = fmaf(kv.w, d1, sr[r_i + 1].w);
                    sr[r_i + 2].x = fmaf(kv.x, d2, sr[r_i + 2].x); sr[r_i + 2].y = fmaf(kv.y, d2, sr[r_i + 2].y); sr[r_i + 2].z = fmaf(kv.z, d2, sr[r_i + 2].z); sr[r_i + 2].w = fmaf(kv.w, d2, sr[r_i + 2].w);
                    sr[r_i + 3].x = fmaf(kv.x, d3, sr[r_i + 3].x); sr[r_i + 3].y = fmaf(kv.y, d3, sr[r_i + 3].y); sr[r_i + 3].z = fmaf(kv.z, d3, sr[r_i + 3].z); sr[r_i + 3].w = fmaf(kv.w, d3, sr[r_i + 3].w);
                }
            };
            step4(0, sm_v[j][sg * 2 + 0]);
            step4(4, sm_v[j][sg * 2 + 1]);
        }
        __syncthreads();
        if (sg < tblk) {
            size_t base = ((size_t)(off + t0 + sg) * n_v_heads + hv) * 128u;
            float4 yo = reinterpret_cast<const float4*>(sm_y[sg])[lane];
            float inv = rsqrtf(s_warp_sum32(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w) * (1.0f / 128.0f) + aeps);
            float4 wv_norm = reinterpret_cast<const float4*>(ssm_norm)[lane];
            float4 zv = reinterpret_cast<const float4*>(z + base)[lane];
            float4 ov = make_float4(
                yo.x * inv * wv_norm.x * (use_sig ? (1.0f / (1.0f + __expf(-zv.x))) : (zv.x / (1.0f + __expf(-zv.x)))),
                yo.y * inv * wv_norm.y * (use_sig ? (1.0f / (1.0f + __expf(-zv.y))) : (zv.y / (1.0f + __expf(-zv.y)))),
                yo.z * inv * wv_norm.z * (use_sig ? (1.0f / (1.0f + __expf(-zv.z))) : (zv.z / (1.0f + __expf(-zv.z)))),
                yo.w * inv * wv_norm.w * (use_sig ? (1.0f / (1.0f + __expf(-zv.w))) : (zv.w / (1.0f + __expf(-zv.w)))));
            if (out_q8) {
                size_t blk_idx = ((size_t)(off + t0 + sg) * (size_t)n_v_heads + (size_t)hv) * 4u + (size_t)(lane >> 3);
                hip_store_q8_1_lane8(out_q8, blk_idx, ov, lane);
            } else {
                reinterpret_cast<float4*>(out + base)[lane] = ov;
            }
        }
    }
}

__global__ void hip_gdn_commit_conv_multi_k(const float* __restrict__ qkv_raw, HipGdnMultiArgs16 args, int conv_dim, int d_conv, int n_users) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, u = blockIdx.y;
    if (c >= conv_dim || u >= n_users) return;
    int acc = args.len[u];
    if (acc <= 0) return;
    float* cs = args.d_conv ? args.d_conv[u] : args.conv[u];
    int hist = d_conv - 1;
    float h0 = (hist >= 1) ? cs[(size_t)0 * conv_dim + c] : 0.0f;
    float h1 = (hist >= 2) ? cs[(size_t)1 * conv_dim + c] : 0.0f;
    float h2 = (hist >= 3) ? cs[(size_t)2 * conv_dim + c] : 0.0f;
    const float* qr = qkv_raw + (size_t)args.off[u] * (size_t)conv_dim;
    for (int t = 0; t < acc; ++t) { float x = qr[(size_t)t * conv_dim + c]; h0 = h1; h1 = h2; h2 = x; }
    if (hist >= 1) cs[(size_t)0 * conv_dim + c] = h0;
    if (hist >= 2) cs[(size_t)1 * conv_dim + c] = h1;
    if (hist >= 3) cs[(size_t)2 * conv_dim + c] = h2;
}

__global__ void hip_gdn_commit_ssm_multi_128_k(
    const float* __restrict__ qkv_conv, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt, HipGdnMultiArgs16 args,
    int n_k_heads, int n_v_heads, int n_users, float eps, int state_f16)
{
    int hv = blockIdx.x, u = blockIdx.y;
    if (hv >= n_v_heads || u >= n_users) return;
    int acc = args.len[u];
    if (acc <= 0) return;
    float* ssm_state = args.d_ssm ? args.d_ssm[u] : args.ssm[u];
    int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31, row0 = sg * 8;
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * 128, v_dim = n_v_heads * 128, conv_dim = q_dim * 2 + v_dim;
    float aeps = fabsf(eps), sa = ssm_a[hv], dt_b = ssm_dt[hv];
    size_t h_off = (size_t)hv * 16384u;
    __shared__ float4 sm_k[32]; __shared__ float sm_sc[2];
    float4 sr[8];
    if (state_f16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = hip_load4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane];
    }
    int off = args.off[u];
    const float* pqkv = qkv_conv + (size_t)off * (size_t)conv_dim;
    const float* pa_u = alpha + (size_t)off * (size_t)n_v_heads;
    const float* pb_u = beta + (size_t)off * (size_t)n_v_heads;
    for (int t = 0; t < acc; ++t) {
        const float* qt = pqkv + (size_t)t * (size_t)conv_dim;
        if (sg == 0) {
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float inv_k = rsqrtf(s_warp_sum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + aeps);
            sm_k[lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
            if (lane == 0) {
                float a_in = pa_u[(size_t)t * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
                sm_sc[0] = expf(sa * sp);
                sm_sc[1] = 1.0f / (1.0f + expf(-pb_u[(size_t)t * n_v_heads + hv]));
            }
        }
        __syncthreads();
        float4 kv = sm_k[lane]; float decay = sm_sc[0], bv = sm_sc[1];
        const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0;
        float4 vh0 = reinterpret_cast<const float4*>(vh)[0], vh1 = reinterpret_cast<const float4*>(vh)[1];
        float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sr[i].x *= decay; sr[i].y *= decay; sr[i].z *= decay; sr[i].w *= decay;
            float km = s_warp_sum32(sr[i].x * kv.x + sr[i].y * kv.y + sr[i].z * kv.z + sr[i].w * kv.w);
            float di = (v_arr[i] - km) * bv;
            sr[i].x = fmaf(kv.x, di, sr[i].x); sr[i].y = fmaf(kv.y, di, sr[i].y);
            sr[i].z = fmaf(kv.z, di, sr[i].z); sr[i].w = fmaf(kv.w, di, sr[i].w);
        }
        __syncthreads();
    }
    if (state_f16) { for (int i = 0; i < 8; ++i) hip_store4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane, sr[i]); }
    else { for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i]; }
}

extern "C" int rad_rocm_gdn_state_f16_flag();

template <int D_LANES>
__global__ void hip_gqa_tree_multi_k(
    const float* __restrict__ q,
    HipMultiGqa16 args,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ out,
    const int* __restrict__ d_kv_pos,
    int n_users, int n_head, int n_head_kv, int dh,
    int swa_window, float softcap, int use_dpos)
{
    int u = blockIdx.z;
    if (u >= n_users) return;
    int kh = blockIdx.x;
    int ku = args.d_len ? args.d_len[u] : args.len[u];
    int uoff = args.d_off ? args.d_off[u] : args.off[u];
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
            int slot = args.ring_mask ? (s_load & args.ring_mask) : s_load;
            size_t off = ((size_t)slot * n_head_kv + kh) * dh;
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
                dot = s_warp_sum32(dot);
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

static float* g_gqa_multi_sk = nullptr;
static size_t g_gqa_multi_sk_cap = 0;

__global__ void hip_gqa_tree_multi_splitk4_128_k(
    const float* __restrict__ q,
    HipMultiGqa16 args,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ sk_buf,
    const int* __restrict__ d_kv_pos,
    int n_users, int max_ku, int n_head, int n_head_kv,
    int swa_window, float softcap, int use_dpos)
{
    int sp = blockIdx.z & 3;
    int u = blockIdx.z >> 2;
    if (u >= n_users) return;
    int kh = blockIdx.x;
    int ku = args.d_len ? args.d_len[u] : args.len[u];
    int uoff = args.d_off ? args.d_off[u] : args.off[u];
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
    int span = end_all - start_all;
    int chunk = (span + 3) >> 2;
    int s_beg = start_all + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);
    const __half* kc = args.d_kc ? args.d_kc[u] : args.kc[u];
    const __half* vc = args.d_vc ? args.d_vc[u] : args.vc[u];
    const float LOG2E = 1.4426950408889634f;
    float scale = 0.08838834764831845f * (softcap > 0.0f ? 1.0f : LOG2E);
    uint64_t anc = (active && d_tree_anc != nullptr) ? d_tree_anc[t] : ~0ULL;

    float4 q_r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        float4 qv = reinterpret_cast<const float4*>(q + ((size_t)(uoff + t) * n_head + h) * 128u)[lane];
        q_r = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
    }
    float4 o_r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __shared__ __half sm_k[8 * 128];
    __shared__ __half sm_v[8 * 128];
    float m_loc = -1e30f, l_loc = 0.0f;
    for (int s0 = s_beg; s0 < s_end; s0 += 8) {
        int s_load = s0 + wid;
        if (s_load < s_end) {
            int slot = args.ring_mask ? (s_load & args.ring_mask) : s_load;
            size_t off = ((size_t)slot * n_head_kv + kh) * 128u;
            reinterpret_cast<uint2*>(sm_k + wid * 128)[lane] = reinterpret_cast<const uint2*>(kc + off)[lane];
            reinterpret_cast<uint2*>(sm_v + wid * 128)[lane] = reinterpret_cast<const uint2*>(vc + off)[lane];
        }
        __syncthreads();
        if (active) {
            int tile_n = s_end - s0;
            if (tile_n > 8) tile_n = 8;
            for (int k = 0; k < tile_n; ++k) {
                int s = s0 + k;
                if (s >= pos0 && (((anc >> (uint32_t)(s - pos0)) & 1ULL) == 0ULL)) continue;
                uint2 ku2 = reinterpret_cast<const uint2*>(sm_k + k * 128)[lane];
                float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&ku2.x));
                float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&ku2.y));
                float dot = fmaf(q_r.x, k0.x, fmaf(q_r.y, k0.y, fmaf(q_r.z, k1.x, q_r.w * k1.y)));
                dot = s_warp_sum32(dot);
                if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap) * LOG2E;
                uint2 vu2 = reinterpret_cast<const uint2*>(sm_v + k * 128)[lane];
                float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vu2.x));
                float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vu2.y));
                if (dot > m_loc) {
                    float eo = exp2f(m_loc - dot);
                    l_loc = fmaf(l_loc, eo, 1.0f);
                    m_loc = dot;
                    o_r.x = fmaf(o_r.x, eo, v0.x);
                    o_r.y = fmaf(o_r.y, eo, v0.y);
                    o_r.z = fmaf(o_r.z, eo, v1.x);
                    o_r.w = fmaf(o_r.w, eo, v1.y);
                } else {
                    float ec = exp2f(dot - m_loc);
                    l_loc += ec;
                    o_r.x = fmaf(ec, v0.x, o_r.x);
                    o_r.y = fmaf(ec, v0.y, o_r.y);
                    o_r.z = fmaf(ec, v1.x, o_r.z);
                    o_r.w = fmaf(ec, v1.y, o_r.w);
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        size_t slot = ((((size_t)u * (size_t)max_ku + (size_t)t) * (size_t)n_head + (size_t)h) * 4u + (size_t)sp) * 132u;
        reinterpret_cast<float4*>(sk_buf + slot)[lane] = o_r;
        if (lane == 0) {
            sk_buf[slot + 128u] = m_loc;
            sk_buf[slot + 129u] = l_loc;
        }
    }
}

__global__ void hip_gqa_tree_multi_splitk4_red_128_k(
    const float* __restrict__ sk_buf,
    HipMultiGqa16 args,
    float* __restrict__ out,
    void* __restrict__ out_q8,
    int n_users, int max_ku, int n_head)
{
    int h = blockIdx.x, t = blockIdx.y, u = blockIdx.z;
    if (u >= n_users || h >= n_head) return;
    int ku = args.d_len ? args.d_len[u] : args.len[u];
    if (t >= ku) return;
    int uoff = args.d_off ? args.d_off[u] : args.off[u];
    int lane = threadIdx.x;
    size_t base_slot = (((size_t)u * (size_t)max_ku + (size_t)t) * (size_t)n_head + (size_t)h) * 4u;
    const float* p0 = sk_buf + (base_slot + 0u) * 132u;
    const float* p1 = sk_buf + (base_slot + 1u) * 132u;
    const float* p2 = sk_buf + (base_slot + 2u) * 132u;
    const float* p3 = sk_buf + (base_slot + 3u) * 132u;
    float m0 = p0[128u], l0 = p0[129u];
    float m1 = p1[128u], l1 = p1[129u];
    float m2 = p2[128u], l2 = p2[129u];
    float m3 = p3[128u], l3 = p3[129u];
    float mm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    float w0 = (l0 > 0.0f) ? exp2f(m0 - mm) : 0.0f;
    float w1 = (l1 > 0.0f) ? exp2f(m1 - mm) : 0.0f;
    float w2 = (l2 > 0.0f) ? exp2f(m2 - mm) : 0.0f;
    float w3 = (l3 > 0.0f) ? exp2f(m3 - mm) : 0.0f;
    float lt = w0 * l0 + w1 * l1 + w2 * l2 + w3 * l3;
    float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
    float4 v0 = reinterpret_cast<const float4*>(p0)[lane];
    float4 v1 = reinterpret_cast<const float4*>(p1)[lane];
    float4 v2 = reinterpret_cast<const float4*>(p2)[lane];
    float4 v3 = reinterpret_cast<const float4*>(p3)[lane];
    float4 ov = make_float4(
        (w0 * v0.x + w1 * v1.x + w2 * v2.x + w3 * v3.x) * inv_l,
        (w0 * v0.y + w1 * v1.y + w2 * v2.y + w3 * v3.y) * inv_l,
        (w0 * v0.z + w1 * v1.z + w2 * v2.z + w3 * v3.z) * inv_l,
        (w0 * v0.w + w1 * v1.w + w2 * v2.w + w3 * v3.w) * inv_l);
    if (out_q8) {
        size_t blk_idx = ((size_t)(uoff + t) * (size_t)n_head + (size_t)h) * 4u + (size_t)(lane >> 3);
        hip_store_q8_1_lane8(out_q8, blk_idx, ov, lane);
    } else {
        reinterpret_cast<float4*>(out + ((size_t)(uoff + t) * (size_t)n_head + (size_t)h) * 128u)[lane] = ov;
    }
}

extern "C" void rad_rocm_invalidate_xi8(const void* xq);

extern "C" int rad_llm_gqa_tree_dpos_multi(
    void* s_v, const float* q, const uint16_t* const* kc_ptrs, const uint16_t* const* vc_ptrs,
    const int* offsets, const int* lengths, const int* pos0_imms, const uint64_t* d_tree_anc,
    float* out, const int* d_kv_pos, int n_users, int max_ku, int n_head, int n_head_kv,
    int dh, int swa_window, float softcap, int use_dpos)
{
    bool dp_ol = (n_users <= -1000);
    bool dp = (n_users < 0);
    int nu = dp_ol ? -(n_users + 1000) : (dp ? -n_users : n_users);
    bool want_q8 = (dh == -128);
    int adh = want_q8 ? 128 : dh;
    if (nu < 1 || nu > 256 || max_ku <= 0 || adh <= 0 || adh > 256 || n_head_kv <= 0) return 1;
    int ny = ((n_head / n_head_kv) * max_ku + 7) / 8;
    hipStream_t s = (hipStream_t)s_v;
    bool try_sk4 = (adh == 128 && n_head_kv <= 8 && nu >= 1 && max_ku <= 16);
    size_t sk_need = try_sk4 ? ((size_t)((nu < 16) ? nu : 16) * (size_t)max_ku * (size_t)n_head * 4u * 132u * sizeof(float)) : 0u;
    if (try_sk4 && sk_need > g_gqa_multi_sk_cap) {
        hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(s, &cst) == hipSuccess && cst != hipStreamCaptureStatusNone) {
            try_sk4 = false;
        } else {
            size_t alloc_b = (sk_need > (16ULL << 20)) ? sk_need : (16ULL << 20);
            if (g_gqa_multi_sk) { (void)hipFree(g_gqa_multi_sk); g_gqa_multi_sk = nullptr; g_gqa_multi_sk_cap = 0; }
            if (hipMalloc(&g_gqa_multi_sk, alloc_b) == hipSuccess) g_gqa_multi_sk_cap = alloc_b;
            else try_sk4 = false;
        }
    }
    bool use_sk4 = (try_sk4 && g_gqa_multi_sk && sk_need <= g_gqa_multi_sk_cap);
    if (want_q8 && !use_sk4) return 1;
    if (want_q8) rad_rocm_invalidate_xi8(out);
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        HipMultiGqa16 args{};
        args.ring_mask = rad_rocm_kv_ring_mask(dp ? (const void*)kc_ptrs : (const void*)kc_ptrs[u0]);
        if (dp) {
            args.d_kc = reinterpret_cast<const __half* const*>(kc_ptrs) + u0;
            args.d_vc = reinterpret_cast<const __half* const*>(vc_ptrs) + u0;
        }
        if (dp_ol) {
            args.d_off = offsets + u0;
            args.d_len = lengths + u0;
        }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) { args.kc[i] = reinterpret_cast<const __half*>(kc_ptrs[u]); args.vc[i] = reinterpret_cast<const __half*>(vc_ptrs[u]); }
            if (!dp_ol) { args.off[i] = offsets[u]; args.len[i] = lengths[u]; }
            args.pos0[i] = pos0_imms ? pos0_imms[u] : 0;
        }
        if (use_sk4) {
            hip_gqa_tree_multi_splitk4_128_k<<<dim3(n_head_kv, ny, cnt * 4), dim3(256), 0, s>>>(
                q, args, d_tree_anc, g_gqa_multi_sk, d_kv_pos, cnt, max_ku, n_head, n_head_kv, swa_window, softcap, use_dpos);
            hip_gqa_tree_multi_splitk4_red_128_k<<<dim3(n_head, max_ku, cnt), dim3(32), 0, s>>>(
                g_gqa_multi_sk, args, out, want_q8 ? reinterpret_cast<void*>(out) : nullptr, cnt, max_ku, n_head);
        } else {
            dim3 g(n_head_kv, ny, cnt);
            if (adh <= 64) hip_gqa_tree_multi_k<2><<<g, dim3(256), 0, s>>>(q, args, d_tree_anc, out, d_kv_pos, cnt, n_head, n_head_kv, adh, swa_window, softcap, use_dpos);
            else if (adh <= 128) hip_gqa_tree_multi_k<4><<<g, dim3(256), 0, s>>>(q, args, d_tree_anc, out, d_kv_pos, cnt, n_head, n_head_kv, adh, swa_window, softcap, use_dpos);
            else hip_gqa_tree_multi_k<8><<<g, dim3(256), 0, s>>>(q, args, d_tree_anc, out, d_kv_pos, cnt, n_head, n_head_kv, adh, swa_window, softcap, use_dpos);
        }
    }
    return 0;
}

extern "C" int rad_llm_qk_norm_rope_kv_multi(
    void* s_v, float* q, float* k, const float* v, const float* q_norm_w, const float* k_norm_w,
    uint16_t* const* kc_ptrs, uint16_t* const* vc_ptrs, const int* offsets, const int* lengths, const int* cap_ctxs,
    const int* d_pos, const int* d_kv_pos, int n_users, int max_ku, int n_head, int n_head_kv, int dh,
    int rope_dim, float rope_theta, float eps, int neox, float norm_offset, int store_kv)
{
    bool dp_ol = (n_users <= -1000);
    bool dp = (n_users < 0);
    int nu = dp_ol ? -(n_users + 1000) : (dp ? -n_users : n_users);
    if (nu <= 0 || nu > 256 || max_ku <= 0 || dh > 256) return 1;
    hipStream_t s = (hipStream_t)s_v;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        HipKvMultiArgs16 args{};
        args.ring_mask = store_kv ? rad_rocm_kv_ring_mask(dp ? (const void*)kc_ptrs : (const void*)kc_ptrs[u0]) : 0;
        if (dp) {
            args.d_kc = reinterpret_cast<__half* const*>(kc_ptrs) + u0;
            args.d_vc = reinterpret_cast<__half* const*>(vc_ptrs) + u0;
        }
        if (dp_ol) {
            args.d_off = offsets + u0;
            args.d_len = lengths + u0;
        }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) { args.kc[i] = reinterpret_cast<__half*>(kc_ptrs[u]); args.vc[i] = reinterpret_cast<__half*>(vc_ptrs[u]); }
            if (!dp_ol) { args.off[i] = offsets[u]; args.len[i] = lengths[u]; }
            args.cap[i] = cap_ctxs[u];
        }
        hip_qk_norm_rope_kv_multi_k<<<dim3(n_head + n_head_kv, max_ku, cnt), dim3(32), 0, s>>>(
            q, k, v, q_norm_w, k_norm_w, args, d_pos, d_kv_pos, cnt, n_head, n_head_kv, dh, rope_dim, rope_theta, eps, neox, norm_offset, store_kv);
    }
    return 0;
}

extern "C" void rad_rocm_invalidate_xi8(const void* xq);

extern "C" int rad_llm_gdn_recur_chain_multi_roll_q8(
    void* s_v, const float* prev_qkv_raw, const float* prev_qkv_conv, const float* prev_alpha, const float* prev_beta,
    const int* d_prev_offs, const int* d_prev_accs, const float* qkv_raw, const float* conv_w, float* qkv_conv,
    const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    float* const* conv_ptrs, float* const* ssm_ptrs, const int* offsets, const int* lengths,
    float* out, void* out_q8, int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_users, float eps)
{
    bool dp_ol = (n_users <= -1000);
    bool dp = (n_users < 0);
    int nu = dp_ol ? -(n_users + 1000) : (dp ? -n_users : n_users);
    if (head_dim != 128 || d_conv != 4 || nu <= 0 || nu > 256) return 1;
    if (out_q8) rad_rocm_invalidate_xi8(out_q8);
    hipStream_t s = (hipStream_t)s_v;
    int sf16 = rad_rocm_gdn_state_f16_flag();
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        HipGdnMultiArgs16 args{};
        if (dp) {
            args.d_conv = conv_ptrs + u0;
            args.d_ssm = ssm_ptrs + u0;
        }
        if (dp_ol) {
            args.d_off = offsets + u0;
            args.d_len = lengths + u0;
        }
        int max_l = dp_ol ? 8 : 0;
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) { args.conv[i] = conv_ptrs[u]; args.ssm[i] = ssm_ptrs[u]; }
            if (!dp_ol) {
                args.off[i] = offsets[u]; args.len[i] = lengths[u];
                if (lengths[u] > max_l) max_l = lengths[u];
            }
        }
        const int* po = d_prev_offs ? (d_prev_offs + u0) : nullptr;
        const int* pa = d_prev_accs ? (d_prev_accs + u0) : nullptr;
        static int gdn_fuse_max_u = -1;
        if (gdn_fuse_max_u < 0) {
            const char* ev = getenv("RAD_GDN_FUSE_MAX_U");
            gdn_fuse_max_u = (ev && ev[0]) ? atoi(ev) : 1;
        }
        int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
        if (gdn_fuse_max_u > 0 && cnt <= gdn_fuse_max_u && d_conv == 4 && (conv_dim & 3) == 0 && nk > 0 && (n_v_heads % nk) == 0) {
            if (max_l <= 4) {
                hip_gdn_fused_conv_recur_1v_128_k<4><<<dim3(cnt, n_v_heads), dim3(512), 0, s>>>(
                    prev_qkv_raw, prev_qkv_conv, prev_alpha, prev_beta, po, pa,
                    qkv_raw, conv_w, qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm,
                    args, out, out_q8, n_k_heads, n_v_heads, cnt, eps, sf16);
            } else if (max_l <= 6) {
                hip_gdn_fused_conv_recur_1v_128_k<6><<<dim3(cnt, n_v_heads), dim3(512), 0, s>>>(
                    prev_qkv_raw, prev_qkv_conv, prev_alpha, prev_beta, po, pa,
                    qkv_raw, conv_w, qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm,
                    args, out, out_q8, n_k_heads, n_v_heads, cnt, eps, sf16);
            } else {
                hip_gdn_fused_conv_recur_1v_128_k<8><<<dim3(cnt, n_v_heads), dim3(512), 0, s>>>(
                    prev_qkv_raw, prev_qkv_conv, prev_alpha, prev_beta, po, pa,
                    qkv_raw, conv_w, qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm,
                    args, out, out_q8, n_k_heads, n_v_heads, cnt, eps, sf16);
            }
            continue;
        }
        if (d_conv == 4 && (conv_dim & 3) == 0) {
            int cd4 = conv_dim >> 2;
            hip_gdn_conv_silu_chain_multi_roll_v4_k<<<dim3((cd4 + 255) / 256, cnt), dim3(256), 0, s>>>(
                prev_qkv_raw, po, pa, qkv_raw, conv_w, args, qkv_conv, conv_dim, cnt);
        } else {
            hip_gdn_conv_silu_chain_multi_roll_k<<<dim3((conv_dim + 255) / 256, cnt), dim3(256), 0, s>>>(
                prev_qkv_raw, po, pa, qkv_raw, conv_w, args, qkv_conv, conv_dim, d_conv, cnt);
        }
        static int gdn_roll_t = -1;
        if (gdn_roll_t < 0) {
            const char* ev = getenv("RAD_GDN_ROLL_T");
            gdn_roll_t = (ev && ev[0]) ? atoi(ev) : 6;
        }
        if (max_l <= 4 || (max_l <= 8 && gdn_roll_t == 4)) {
            hip_gdn_recur_chain_multi_roll_128_k<4><<<dim3(cnt, n_v_heads), dim3(512), 0, s>>>(
                prev_qkv_conv, prev_alpha, prev_beta, po, pa,
                qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, args, out, out_q8, n_k_heads, n_v_heads, cnt, eps, sf16);
        } else if (max_l <= 6 || (max_l <= 8 && gdn_roll_t == 6)) {
            hip_gdn_recur_chain_multi_roll_128_k<6><<<dim3(cnt, n_v_heads), dim3(512), 0, s>>>(
                prev_qkv_conv, prev_alpha, prev_beta, po, pa,
                qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, args, out, out_q8, n_k_heads, n_v_heads, cnt, eps, sf16);
        } else if (max_l <= 8) {
            hip_gdn_recur_chain_multi_roll_128_k<8><<<dim3(cnt, n_v_heads), dim3(512), 0, s>>>(
                prev_qkv_conv, prev_alpha, prev_beta, po, pa,
                qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, args, out, out_q8, n_k_heads, n_v_heads, cnt, eps, sf16);
        } else {
            hip_gdn_recur_chain_multi_roll_128_k<16><<<dim3(cnt, n_v_heads), dim3(512), 0, s>>>(
                prev_qkv_conv, prev_alpha, prev_beta, po, pa,
                qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, args, out, out_q8, n_k_heads, n_v_heads, cnt, eps, sf16);
        }
    }
    return 0;
}

extern "C" int rad_llm_gdn_recur_chain_multi_roll(
    void* s_v, const float* prev_qkv_raw, const float* prev_qkv_conv, const float* prev_alpha, const float* prev_beta,
    const int* d_prev_offs, const int* d_prev_accs, const float* qkv_raw, const float* conv_w, float* qkv_conv,
    const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    float* const* conv_ptrs, float* const* ssm_ptrs, const int* offsets, const int* lengths,
    float* out, int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_users, float eps)
{
    bool want_q8 = (head_dim == -128);
    int hd = want_q8 ? 128 : head_dim;
    void* out_q8 = want_q8 ? reinterpret_cast<void*>(out) : nullptr;
    return rad_llm_gdn_recur_chain_multi_roll_q8(
        s_v, prev_qkv_raw, prev_qkv_conv, prev_alpha, prev_beta,
        d_prev_offs, d_prev_accs, qkv_raw, conv_w, qkv_conv,
        z, alpha, beta, ssm_a, ssm_dt, ssm_norm,
        conv_ptrs, ssm_ptrs, offsets, lengths,
        out, out_q8, conv_dim, d_conv, n_k_heads, n_v_heads, hd, n_users, eps);
}

extern "C" int rad_llm_gdn_recur_chain_multi(
    void* s_v, const float* qkv_raw, const float* conv_w, float* qkv_conv,
    const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    float* const* conv_ptrs, float* const* ssm_ptrs, const int* offsets, const int* lengths,
    float* out, int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_users, float eps)
{
    return rad_llm_gdn_recur_chain_multi_roll(
        s_v, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        qkv_raw, conv_w, qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm,
        conv_ptrs, ssm_ptrs, offsets, lengths, out, conv_dim, d_conv, n_k_heads, n_v_heads, head_dim, n_users, eps);
}

extern "C" int rad_llm_gdn_commit_path_multi(
    void* s_v, const float* qkv_raw, const float* qkv_conv, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, float* const* conv_ptrs, float* const* ssm_ptrs,
    const int* offsets, const int* acc_lens, int conv_dim, int d_conv, int n_k_heads, int n_v_heads, int head_dim, int n_users, float eps)
{
    if (head_dim != 128 || d_conv > 8 || n_users <= 0 || n_users > 256) return 1;
    hipStream_t s = (hipStream_t)s_v;
    int sf16 = rad_rocm_gdn_state_f16_flag();
    for (int u0 = 0; u0 < n_users; u0 += 16) {
        int cnt = (n_users - u0 > 16) ? 16 : (n_users - u0);
        HipGdnMultiArgs16 args{};
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            args.conv[i] = conv_ptrs[u]; args.ssm[i] = ssm_ptrs[u]; args.off[i] = offsets[u]; args.len[i] = acc_lens[u];
        }
        hip_gdn_commit_conv_multi_k<<<dim3((conv_dim + 255) / 256, cnt), dim3(256), 0, s>>>(qkv_raw, args, conv_dim, d_conv, cnt);
        hip_gdn_commit_ssm_multi_128_k<<<dim3(n_v_heads, cnt), dim3(512), 0, s>>>(qkv_conv, alpha, beta, ssm_a, ssm_dt, args, n_k_heads, n_v_heads, cnt, eps, sf16);
    }
    return 0;
}

__global__ void rad_llm_sample_topk_topp_k(
    const float* __restrict__ logits,
    int* __restrict__ d_out_tok,
    int vocab,
    int b_cnt,
    float temp,
    int top_k,
    float top_p,
    float min_p,
    uint64_t seed
) {
    int row = blockIdx.x;
    if (row >= b_cnt) return;
    int tid = threadIdx.x;
    const float* row_l = logits + (size_t)row * vocab;
    __shared__ float cand_v[1024];
    __shared__ int cand_i[1024];
    __shared__ float top_v[64];
    __shared__ int top_i[64];
    __shared__ float red_v[8];
    __shared__ int red_i[8];

    if (temp <= 1e-5f) {
        float bv = -1e30f;
        int bi = 0;
        for (int i = tid; i < vocab; i += 256) {
            float v = row_l[i];
            if (v > bv) {
                bv = v;
                bi = i;
            }
        }
        int wid = tid >> 5;
        int lane = tid & 31;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            red_v[wid] = bv;
            red_i[wid] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = red_v[0];
            int fi = red_i[0];
            for (int w = 1; w < 8; ++w) {
                if (red_v[w] > fv || (red_v[w] == fv && red_i[w] < fi)) {
                    fv = red_v[w];
                    fi = red_i[w];
                }
            }
            d_out_tok[row] = fi;
        }
        return;
    }

    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int ti[4] = {0, 0, 0, 0};
    for (int i = tid; i < vocab; i += 256) {
        float v = row_l[i];
        if (v > tv[3]) {
            int pos = 3;
            while (pos > 0 && v > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }
    for (int j = 0; j < 4; ++j) {
        cand_v[tid * 4 + j] = tv[j];
        cand_i[tid * 4 + j] = ti[j];
    }
    __syncthreads();

    int k_eff = (top_k > 0 && top_k <= 64) ? top_k : 64;
    if (k_eff > vocab) k_eff = vocab;
    int wid = tid >> 5;
    int lane = tid & 31;
    for (int r = 0; r < k_eff; ++r) {
        float bv = -1e30f;
        int bslot = -1;
        for (int c = tid; c < 1024; c += 256) {
            float v = cand_v[c];
            if (v > bv) {
                bv = v;
                bslot = c;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int os = __shfl_xor(bslot, off, 32);
            if (ov > bv) {
                bv = ov;
                bslot = os;
            }
        }
        if (lane == 0) {
            red_v[wid] = bv;
            red_i[wid] = bslot;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = red_v[0];
            int fs = red_i[0];
            for (int w = 1; w < 8; ++w) {
                if (red_v[w] > fv) {
                    fv = red_v[w];
                    fs = red_i[w];
                }
            }
            top_v[r] = fv;
            top_i[r] = (fs >= 0) ? cand_i[fs] : 0;
            if (fs >= 0) cand_v[fs] = -1e30f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float inv_t = 1.0f / temp;
        float vmax = top_v[0];
        float probs[64];
        float sum_p = 0.0f;
        for (int r = 0; r < k_eff; ++r) {
            float p = expf((top_v[r] - vmax) * inv_t);
            probs[r] = p;
            sum_p += p;
        }
        float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
        for (int r = 0; r < k_eff; ++r) probs[r] *= inv_sum;
        if (min_p > 0.0f) {
            float cut = min_p * probs[0];
            for (int r = 1; r < k_eff; ++r) {
                if (probs[r] < cut) probs[r] = 0.0f;
            }
        }
        int keep = k_eff;
        if (top_p > 0.0f && top_p < 1.0f) {
            float cdf = 0.0f;
            for (int r = 0; r < k_eff; ++r) {
                cdf += probs[r];
                if (cdf >= top_p) {
                    keep = r + 1;
                    break;
                }
            }
        }
        uint64_t row_seed = seed ^ ((uint64_t)row * 0x9e3779b97f4a7c15ULL);
        float best_score = -1.0f;
        int chosen = top_i[0];
        for (int r = 0; r < keep; ++r) {
            if (probs[r] <= 0.0f) continue;
            uint64_t z = (row_seed ^ ((uint64_t)(uint32_t)top_i[r] * 0xbf58476d1ce4e5b9ULL)) + 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            float u = fminf(fmaxf((float)(z >> 40) * (1.0f / 16777216.0f), 1e-7f), 1.0f - 1e-7f);
            float sc = probs[r] / (-logf(u));
            if (sc > best_score) {
                best_score = sc;
                chosen = top_i[r];
            }
        }
        d_out_tok[row] = chosen;
    }
}

extern "C" int rad_llm_sample_topk_topp(hipStream_t s, const float* logits, int* d_out_tok, int vocab, int b, float temp, int top_k, float top_p, float min_p, uint64_t seed) {
    rad_llm_sample_topk_topp_k<<<dim3(b), dim3(256), 0, s>>>(
        logits, d_out_tok, vocab, b, temp, top_k, top_p, min_p, seed);
    return 0;
}

extern "C" int rad_llm_bf16_suppress(int) { return 0; }
extern "C" void rad_llm_nvfp4_allow_w(const void*) {}
extern "C" void rad_llm_nvfp3_allow_w(const void*) {}
extern "C" void rad_llm_qsa_kmx_invalidate(const void*) {}
struct HipPleCommitMulti16 { float* conv[16]; float* const* d_conv; int off[16]; int acc[16]; };

__global__ void hip_ple_conv_commit_multi_k(
    const float* __restrict__ gv_normed, const int* __restrict__ d_path,
    HipPleCommitMulti16 args, int hc_dim, int hist, int n_users)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x, u = blockIdx.y;
    if (c >= hc_dim || u >= n_users) return;
    int n_acc = args.acc[u];
    if (n_acc <= 0) return;
    const float* gv = gv_normed + (size_t)args.off[u] * (size_t)hc_dim;
    float* cs = args.d_conv ? args.d_conv[u] : args.conv[u];
    float ns[16];
    for (int h = 0; h < hist; ++h) {
        int pos = n_acc + h - hist;
        ns[h] = (pos >= 0) ? gv[(size_t)d_path[pos] * (size_t)hc_dim + c]
                           : cs[(size_t)(hist + pos) * (size_t)hc_dim + c];
    }
    for (int h = 0; h < hist; ++h) cs[(size_t)h * (size_t)hc_dim + c] = ns[h];
}

struct HipPleTreeMulti16 { const float* conv[16]; const float* const* d_conv; const int* d_off; const int* d_len; int off[16]; int len[16]; };

__global__ void hip_ple_conv_add_tree_multi_k(
    const float* __restrict__ gv, const float* __restrict__ gv_normed,
    const float* __restrict__ conv_w, HipPleTreeMulti16 args, const int* __restrict__ d_parent,
    float* __restrict__ streams, int hc_dim, int kern, int dil, int n_users)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, u = blockIdx.z;
    if (c >= hc_dim || u >= n_users) return;
    int ku = args.d_len ? args.d_len[u] : args.len[u];
    if (t >= ku) return;
    int uoff = args.d_off ? args.d_off[u] : args.off[u];
    int hist = (kern - 1) * dil, taps[8], cur = t;
    taps[kern - 1] = cur;
    for (int step = 1; step <= hist; ++step) {
        cur = (cur >= 0) ? d_parent[cur] : (cur - 1);
        if ((step % dil) == 0) taps[kern - 1 - (step / dil)] = cur;
    }
    const float* cs = args.d_conv ? args.d_conv[u] : args.conv[u];
    const float* cw = conv_w + (size_t)c * (size_t)kern;
    size_t off_e = (size_t)uoff * (size_t)hc_dim;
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

struct HipQsaPrepKMulti16 { uint16_t* kr[16]; uint16_t* kp[16]; uint16_t* const* d_kr; uint16_t* const* d_kp; const uint64_t* d_cap; const int* d_off; const int* d_len; int off[16]; int len[16]; int cap[16]; };

__global__ void hip_qsa_prep_k_multi_k(
    const float* __restrict__ k_raw_in, const float* __restrict__ k_norm_w,
    HipQsaPrepKMulti16 args, const int* __restrict__ d_pos, const int* __restrict__ d_kv_pos,
    int n_users, int idx_dim, int kpool, int rope_dim, int max_ctx, float rope_theta, float eps, int neox, float norm_offset)
{
    int u = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (u >= n_users) return;
    int mctx = args.d_cap ? (int)args.d_cap[u] : (args.cap[u] > 0 ? args.cap[u] : max_ctx);
    int ku = args.d_len ? args.d_len[u] : args.len[u];
    int off = args.d_off ? args.d_off[u] : args.off[u];
    int pool_cap = (mctx + kpool - 1) / kpool + 16;
    __half* k_raw = reinterpret_cast<__half*>(args.d_kr ? args.d_kr[u] : args.kr[u]);
    int8_t* kp_q = reinterpret_cast<int8_t*>(args.d_kp ? args.d_kp[u] : args.kp[u]);
    float* kp_s = reinterpret_cast<float*>(kp_q + (size_t)pool_cap * (size_t)idx_dim);
    __shared__ float sm_v[8][128];
    float log_th = logf(rope_theta), inv_kp = 1.0f / (float)kpool;
    for (int lt = wid; lt < ku; lt += 8) {
        int t = off + lt, kv_pos = d_kv_pos[t];
        if (kv_pos < 0 || kv_pos >= mctx) continue;
        const float* kin = k_raw_in + (size_t)t * (size_t)idx_dim;
        __half* kdst = k_raw + (size_t)(kv_pos & 16383) * (size_t)idx_dim;
        for (int d = lane; d < idx_dim; d += 32) kdst[d] = __float2half(kin[d]);
    }
    __syncthreads();
    volatile float* sv = sm_v[wid];
    for (int lt = wid; lt < ku; lt += 8) {
        int t = off + lt, kv_pos = d_kv_pos[t];
        if (kv_pos < 0 || kv_pos >= mctx) continue;
        if (((kv_pos + 1) % kpool) == 0) {
            const float* kin = k_raw_in + (size_t)t * (size_t)idx_dim;
            int blk = kv_pos / kpool, base_kv = blk * kpool, p0 = max(0, d_pos[t] - (kpool - 1));
            float sq = 0.0f;
            for (int d = lane; d < idx_dim; d += 32) {
                float acc = kin[d];
                for (int m = 0; m < kpool - 1; ++m) acc += __half2float(k_raw[(size_t)((base_kv + m) & 16383) * (size_t)idx_dim + d]);
                float v = acc * inv_kp; sv[d] = v; sq = fmaf(v, v, sq);
            }
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
            if (k_norm_w != nullptr) {
                float inv = rsqrtf(sq / (float)idx_dim + eps);
                for (int d = lane; d < idx_dim; d += 32) sv[d] = sv[d] * inv * (k_norm_w[d] + norm_offset);
            }
            int half_r = rope_dim >> 1, half_dh = idx_dim >> 1;
            float inv_d = -2.0f / (float)(neox == 2 ? idx_dim : rope_dim);
            for (int i = lane; i < half_r; i += 32) {
                float s_v, c_v; sincosf((float)p0 * __expf(log_th * ((float)i * inv_d)), &s_v, &c_v);
                int i0 = (neox == 2) ? i : (neox ? i : (2 * i));
                int i1 = (neox == 2) ? (i + half_dh) : (neox ? (i + half_r) : (2 * i + 1));
                float x0 = sv[i0], x1 = sv[i1];
                sv[i0] = x0 * c_v - x1 * s_v; sv[i1] = x0 * s_v + x1 * c_v;
            }
            float am = 0.0f;
            for (int d = lane; d < idx_dim; d += 32) am = fmaxf(am, fabsf(sv[d]));
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
            float so = (am > 1e-12f) ? (am / 127.0f) : 0.0f, is = (am > 1e-12f) ? (127.0f / am) : 0.0f;
            int8_t* dq = kp_q + (size_t)blk * (size_t)idx_dim;
            for (int d = lane; d < idx_dim; d += 32) {
                int qv = __float2int_rn(sv[d] * is);
                dq[d] = (int8_t)(qv > 127 ? 127 : (qv < -127 ? -127 : qv));
            }
            if (lane == 0) kp_s[blk] = so;
        }
    }
}

__global__ void hip_moe_ep_mask_k(int* __restrict__ d_itop, float* __restrict__ d_wtop, int total_pairs, int exp_start, int exp_count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_pairs) return;
    int e = d_itop[i];
    if (e >= exp_start && e < exp_start + exp_count) {
        d_itop[i] = e - exp_start;
    } else {
        d_itop[i] = -1;
        d_wtop[i] = 0.0f;
    }
}

extern "C" int rad_llm_ple_conv_commit_multi(
    void* s_v, const float* gv_normed, const int* d_path,
    float* const* conv_ptrs, const int* offs, const int* accs,
    int hc_dim, int hist, int n_users)
{
    if (n_users <= 0 || n_users > 256 || hist <= 0 || hist > 16 || hc_dim <= 0) return 1;
    hipStream_t s = (hipStream_t)s_v;
    for (int u0 = 0; u0 < n_users; u0 += 16) {
        int cnt = (n_users - u0 > 16) ? 16 : (n_users - u0);
        HipPleCommitMulti16 args{};
        for (int i = 0; i < cnt; ++i) { int u = u0 + i; args.conv[i] = conv_ptrs[u]; args.off[i] = offs[u]; args.acc[i] = accs[u]; }
        hip_ple_conv_commit_multi_k<<<dim3((hc_dim + 255) / 256, cnt), dim3(256), 0, s>>>(
            gv_normed, d_path, args, hc_dim, hist, cnt);
    }
    return 0;
}

extern "C" int rad_llm_ple_conv_add_tree_multi(
    void* s_v, const float* gv, const float* gv_normed, const float* conv_w,
    const float* const* conv_ptrs, const int* offs, const int* lens, const int* d_parent,
    float* streams, int hc_dim, int kern, int dil, int n_users, int max_ku)
{
    bool dp_ol = (n_users <= -1000);
    bool dp = (n_users < 0);
    int nu = dp_ol ? -(n_users + 1000) : (dp ? -n_users : n_users);
    if (nu < 1 || nu > 256 || max_ku <= 0 || kern <= 0 || kern > 8 || hc_dim <= 0) return 1;
    hipStream_t s = (hipStream_t)s_v;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        HipPleTreeMulti16 args{};
        if (dp) args.d_conv = conv_ptrs + u0;
        if (dp_ol) { args.d_off = offs + u0; args.d_len = lens + u0; }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) args.conv[i] = conv_ptrs[u];
            if (!dp_ol) { args.off[i] = offs[u]; args.len[i] = lens[u]; }
        }
        hip_ple_conv_add_tree_multi_k<<<dim3((hc_dim + 255) / 256, max_ku, cnt), dim3(256), 0, s>>>(
            gv, gv_normed, conv_w, args, d_parent, streams, hc_dim, kern, dil, cnt);
    }
    return 0;
}

extern "C" int rad_llm_qsa_prep_k_multi(
    void* s_v, const float* k_raw_in, const float* k_norm_w,
    uint16_t* const* kr_ptrs, uint16_t* const* kp_ptrs, const int* offs, const int* lens,
    const int* d_pos, const int* d_kv_pos, int n_users, int idx_dim, int kpool,
    int rope_dim, int max_ctx, float rope_theta, float eps, int neox, float norm_offset)
{
    bool dp_ol = (n_users <= -1000);
    bool dp = (n_users < 0);
    int nu = dp_ol ? -(n_users + 1000) : (dp ? -n_users : n_users);
    if (nu < 1 || nu > 256 || idx_dim != 128 || kpool < 2 || kpool > 16) return 1;
    hipStream_t s = (hipStream_t)s_v;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        HipQsaPrepKMulti16 args{};
        if (dp) { args.d_kr = kr_ptrs + u0; args.d_kp = kp_ptrs + u0; }
        if (dp_ol) { args.d_off = offs + u0; args.d_len = lens + u0; }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) { args.kr[i] = kr_ptrs[u]; args.kp[i] = kp_ptrs[u]; }
            if (!dp_ol) { args.off[i] = offs[u]; args.len[i] = lens[u]; }
        }
        hip_qsa_prep_k_multi_k<<<dim3(cnt), dim3(256), 0, s>>>(
            k_raw_in, k_norm_w, args, d_pos, d_kv_pos, cnt, idx_dim, kpool, rope_dim, max_ctx, rope_theta, eps, neox, norm_offset);
    }
    return 0;
}

extern "C" int rad_llm_qsa_prep_k_multi_caps(
    void* s_v, const float* k_raw_in, const float* k_norm_w,
    uint16_t* const* kr_ptrs, uint16_t* const* kp_ptrs, const int* offs, const int* lens,
    const uint64_t* caps, const int* d_pos, const int* d_kv_pos, int n_users, int idx_dim, int kpool,
    int rope_dim, float rope_theta, float eps, int neox, float norm_offset)
{
    bool dp_ol = (n_users <= -1000);
    bool dp = (n_users < 0);
    int nu = dp_ol ? -(n_users + 1000) : (dp ? -n_users : n_users);
    if (nu < 1 || nu > 256 || idx_dim != 128 || kpool < 2 || kpool > 16 || !caps) return 1;
    hipStream_t s = (hipStream_t)s_v;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        HipQsaPrepKMulti16 args{};
        if (dp) { args.d_kr = kr_ptrs + u0; args.d_kp = kp_ptrs + u0; args.d_cap = caps + u0; }
        if (dp_ol) { args.d_off = offs + u0; args.d_len = lens + u0; }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) { args.kr[i] = kr_ptrs[u]; args.kp[i] = kp_ptrs[u]; args.cap[i] = (int)caps[u]; }
            if (!dp_ol) { args.off[i] = offs[u]; args.len[i] = lens[u]; }
        }
        hip_qsa_prep_k_multi_k<<<dim3(cnt), dim3(256), 0, s>>>(
            k_raw_in, k_norm_w, args, d_pos, d_kv_pos, cnt, idx_dim, kpool, rope_dim, 0, rope_theta, eps, neox, norm_offset);
    }
    return 0;
}

extern "C" int rad_llm_multi_dev_ptrs_supported() { return 2; }

extern "C" int rad_llm_moe_ep_mask(void* s_v, int* d_itop, float* d_wtop, int total_pairs, int exp_start, int exp_count) {
    if (total_pairs <= 0) return 0;
    hip_moe_ep_mask_k<<<dim3((total_pairs + 255) / 256), dim3(256), 0, (hipStream_t)s_v>>>(
        d_itop, d_wtop, total_pairs, exp_start, exp_count);
    return 0;
}
extern "C" int rad_llm_moe_iq_supported() { return 0; }
extern "C" int rad_llm_moe_iq_init_tables(const uint64_t*, const uint64_t*, const uint64_t*, const uint32_t*, const uint32_t*, const uint16_t*, const uint8_t*, const int8_t*) { return 1; }
extern "C" int rad_llm_moe_gu_act_iq(void*, const uint8_t*, const uint8_t*, const float*, const int*, void*, int, int, int, int, int, int, int) { return 1; }
extern "C" int rad_llm_moe_dn_iq(void*, const uint8_t*, const void*, const int*, const float*, float*, int, int, int, int, int) { return 1; }
extern "C" int rad_llm_moe_gu_act_grouped_iq(void*, const uint8_t*, const uint8_t*, const float*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int, int, int) { return 1; }
extern "C" int rad_llm_moe_dn_grouped_iq(void*, const uint8_t*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, int) { return 1; }

__global__ void rad_rocm_moe_route_and_group_256_k(
    const float* __restrict__ logits,
    int* __restrict__ d_itop,
    float* __restrict__ d_wtop,
    int* __restrict__ d_act_exps,
    int* __restrict__ d_exp_offsets,
    int* __restrict__ d_exp_pairs,
    int* __restrict__ d_n_act,
    int n_exp, int topk, int b_cnt, float scale)
{
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    __shared__ int s_cnt[256];
    __shared__ int s_pos[256];
    __shared__ int sm_itop[64][8];
    __shared__ float sm_vtop[64][8];
    __shared__ int sm_wa[8];
    __shared__ int sm_wo[8];
    s_cnt[tid] = 0;
    __syncthreads();
    for (int t = wid; t < b_cnt; t += 8) {
        const float* lr = logits + (size_t)t * (size_t)n_exp;
        float s0 = (lane + 0 < n_exp) ? lr[lane + 0] : -1e30f;
        float s1 = (lane + 32 < n_exp) ? lr[lane + 32] : -1e30f;
        float s2 = (lane + 64 < n_exp) ? lr[lane + 64] : -1e30f;
        float s3 = (lane + 96 < n_exp) ? lr[lane + 96] : -1e30f;
        float s4 = (lane + 128 < n_exp) ? lr[lane + 128] : -1e30f;
        float s5 = (lane + 160 < n_exp) ? lr[lane + 160] : -1e30f;
        float s6 = (lane + 192 < n_exp) ? lr[lane + 192] : -1e30f;
        float s7 = (lane + 224 < n_exp) ? lr[lane + 224] : -1e30f;
        for (int k = 0; k < topk; ++k) {
            float lv = s0; int li = lane;
            if (s1 > lv) { lv = s1; li = lane + 32; }
            if (s2 > lv) { lv = s2; li = lane + 64; }
            if (s3 > lv) { lv = s3; li = lane + 96; }
            if (s4 > lv) { lv = s4; li = lane + 128; }
            if (s5 > lv) { lv = s5; li = lane + 160; }
            if (s6 > lv) { lv = s6; li = lane + 192; }
            if (s7 > lv) { lv = s7; li = lane + 224; }
            float bv = lv; int bi = li;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                int oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == (bi & 31)) {
                int wj = bi >> 5;
                if (wj == 0) s0 = -1e30f;
                else if (wj == 1) s1 = -1e30f;
                else if (wj == 2) s2 = -1e30f;
                else if (wj == 3) s3 = -1e30f;
                else if (wj == 4) s4 = -1e30f;
                else if (wj == 5) s5 = -1e30f;
                else if (wj == 6) s6 = -1e30f;
                else if (wj == 7) s7 = -1e30f;
            }
            if (lane == 0) {
                sm_itop[t][k] = bi;
                sm_vtop[t][k] = bv;
                if (bi >= 0 && bi < n_exp) atomicAdd(&s_cnt[bi], 1);
            }
        }
        float m0 = sm_vtop[t][0];
        float ev = (lane < topk) ? __expf(sm_vtop[t][lane] - m0) : 0.0f;
        float ssum = ev;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) ssum += __shfl_xor(ssum, off, 32);
        float inv = (ssum > 0.0f) ? (scale / ssum) : scale;
        if (lane < topk) {
            size_t ob = (size_t)t * (size_t)topk + (size_t)lane;
            d_itop[ob] = sm_itop[t][lane];
            d_wtop[ob] = ev * inv;
        }
    }
    __syncthreads();
    int c = (tid < n_exp) ? s_cnt[tid] : 0;
    int act = (c > 0) ? 1 : 0;
    int p_act = act, p_off = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int va = __shfl_up(p_act, off, 32);
        int vo = __shfl_up(p_off, off, 32);
        if (lane >= off) { p_act += va; p_off += vo; }
    }
    if (lane == 31) { sm_wa[wid] = p_act; sm_wo[wid] = p_off; }
    __syncthreads();
    if (tid == 0) {
        int sa = 0, so = 0;
        for (int w = 0; w < 8; ++w) {
            int ta = sm_wa[w], to = sm_wo[w];
            sm_wa[w] = sa; sm_wo[w] = so;
            sa += ta; so += to;
        }
        d_exp_offsets[sa] = so;
        d_n_act[0] = sa;
    }
    __syncthreads();
    if (act) {
        int na_i = sm_wa[wid] + p_act - 1;
        int of_i = sm_wo[wid] + p_off - c;
        d_act_exps[na_i] = tid;
        d_exp_offsets[na_i] = of_i;
        s_pos[tid] = of_i;
    }
    __syncthreads();
    int total_pairs = b_cnt * topk;
    for (int p = tid; p < total_pairs; p += 256) {
        int t = p / topk;
        int k = p - t * topk;
        int e = sm_itop[t][k];
        if (e >= 0 && e < n_exp) {
            int dst = atomicAdd(&s_pos[e], 1);
            d_exp_pairs[dst] = p;
        }
    }
}

__global__ void rad_rocm_moe_route_and_group_1024_k(
    const float* __restrict__ logits,
    int* __restrict__ d_itop,
    float* __restrict__ d_wtop,
    int* __restrict__ d_act_exps,
    int* __restrict__ d_exp_offsets,
    int* __restrict__ d_exp_pairs,
    int* __restrict__ d_n_act,
    int n_exp, int topk, int b_cnt, float scale)
{
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    __shared__ int s_cnt[256];
    __shared__ int s_pos[256];
    __shared__ int sm_itop[128][8];
    __shared__ float sm_vtop[128][8];
    __shared__ int sm_wa[8];
    __shared__ int sm_wo[8];
    if (tid < 256) s_cnt[tid] = 0;
    __syncthreads();
    for (int t = wid; t < b_cnt; t += 32) {
        const float* lr = logits + (size_t)t * (size_t)n_exp;
        float s0 = (lane + 0 < n_exp) ? lr[lane + 0] : -1e30f;
        float s1 = (lane + 32 < n_exp) ? lr[lane + 32] : -1e30f;
        float s2 = (lane + 64 < n_exp) ? lr[lane + 64] : -1e30f;
        float s3 = (lane + 96 < n_exp) ? lr[lane + 96] : -1e30f;
        float s4 = (lane + 128 < n_exp) ? lr[lane + 128] : -1e30f;
        float s5 = (lane + 160 < n_exp) ? lr[lane + 160] : -1e30f;
        float s6 = (lane + 192 < n_exp) ? lr[lane + 192] : -1e30f;
        float s7 = (lane + 224 < n_exp) ? lr[lane + 224] : -1e30f;
        for (int k = 0; k < topk; ++k) {
            float lv = s0; int li = lane;
            if (s1 > lv) { lv = s1; li = lane + 32; }
            if (s2 > lv) { lv = s2; li = lane + 64; }
            if (s3 > lv) { lv = s3; li = lane + 96; }
            if (s4 > lv) { lv = s4; li = lane + 128; }
            if (s5 > lv) { lv = s5; li = lane + 160; }
            if (s6 > lv) { lv = s6; li = lane + 192; }
            if (s7 > lv) { lv = s7; li = lane + 224; }
            float bv = lv; int bi = li;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor(bv, off, 32);
                int oi = __shfl_xor(bi, off, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == (bi & 31)) {
                int wj = bi >> 5;
                if (wj == 0) s0 = -1e30f;
                else if (wj == 1) s1 = -1e30f;
                else if (wj == 2) s2 = -1e30f;
                else if (wj == 3) s3 = -1e30f;
                else if (wj == 4) s4 = -1e30f;
                else if (wj == 5) s5 = -1e30f;
                else if (wj == 6) s6 = -1e30f;
                else if (wj == 7) s7 = -1e30f;
            }
            if (lane == 0) {
                sm_itop[t][k] = bi;
                sm_vtop[t][k] = bv;
                if (bi >= 0 && bi < n_exp) atomicAdd(&s_cnt[bi], 1);
            }
        }
        float m0 = sm_vtop[t][0];
        float ev = (lane < topk) ? __expf(sm_vtop[t][lane] - m0) : 0.0f;
        float ssum = ev;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) ssum += __shfl_xor(ssum, off, 32);
        float inv = (ssum > 0.0f) ? (scale / ssum) : scale;
        if (lane < topk) {
            size_t ob = (size_t)t * (size_t)topk + (size_t)lane;
            d_itop[ob] = sm_itop[t][lane];
            d_wtop[ob] = ev * inv;
        }
    }
    __syncthreads();
    int c = (tid < n_exp) ? s_cnt[tid] : 0;
    int a = (c > 0) ? 1 : 0;
    int pa = a, po = c;
    if (tid < 256) {
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int va = __shfl_up(pa, off, 32), vo = __shfl_up(po, off, 32);
            if (lane >= off) { pa += va; po += vo; }
        }
        if (lane == 31) {
            sm_wa[wid] = pa; sm_wo[wid] = po;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int sa = 0, so = 0;
        for (int w = 0; w < 8; ++w) {
            int ta = sm_wa[w], to = sm_wo[w];
            sm_wa[w] = sa; sm_wo[w] = so;
            sa += ta; so += to;
        }
        d_exp_offsets[sa] = so;
        d_n_act[0] = sa;
    }
    __syncthreads();
    if (tid < 256 && c > 0) {
        int na_i = sm_wa[wid] + pa - 1;
        int of_i = sm_wo[wid] + po - c;
        d_act_exps[na_i] = tid;
        d_exp_offsets[na_i] = of_i;
        s_pos[tid] = of_i;
    }
    __syncthreads();
    int total_pairs = b_cnt * topk;
    for (int p = tid; p < total_pairs; p += 1024) {
        int t = p / topk;
        int k = p - t * topk;
        int e = sm_itop[t][k];
        if (e >= 0 && e < n_exp) {
            int dst = atomicAdd(&s_pos[e], 1);
            d_exp_pairs[dst] = p;
        }
    }
}

extern "C" int rad_llm_moe_route_and_group(
    hipStream_t s, const float* logits,
    int* d_itop, float* d_wtop,
    int* d_act_exps, int* d_exp_offsets, int* d_exp_pairs, int* d_n_act,
    int n_exp, int topk, int b, float scale)
{
    if (b < 1 || b > 128 || n_exp < 1 || n_exp > 256 || topk < 1 || topk > 8) return 1;
    if (b > 8) {
        rad_rocm_moe_route_and_group_1024_k<<<dim3(1), dim3(1024), 0, s>>>(
            logits, d_itop, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
            n_exp, topk, b, scale);
    } else {
        rad_rocm_moe_route_and_group_256_k<<<dim3(1), dim3(256), 0, s>>>(
            logits, d_itop, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
            n_exp, topk, b, scale);
    }
    return 0;
}
