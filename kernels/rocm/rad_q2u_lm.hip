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
    int n_tiles, int nblk, int target_m,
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

    size_t q8_rb = (size_t)nblk * 34u;
    const q8_1_blk* xrow = Xq + (size_t)m * nblk;
    for (int ci = wid; ci < n_cand; ci += 16) {
        int row = sm_cands[ci];
        const uint8_t* rp = w_exact_q8 + (size_t)row * q8_rb;
        float acc = 0.0f;
        for (int bi = lane; bi < nblk; bi += 32) {
            acc += q2u_dot_exact_q8_blk(rp + (size_t)bi * 34u, xrow[bi]);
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
    if (need_tiles <= g_q2u_sc.cap_tiles && need_x128_chunks <= g_q2u_sc.cap_x128_chunks && g_q2u_sc.cand_scores && g_q2u_sc.xq128) return &g_q2u_sc;
    if (q2u_is_capturing(s)) return nullptr;
    if (g_q2u_sc.cand_scores) (void)hipFree(g_q2u_sc.cand_scores);
    if (g_q2u_sc.cand_ids) (void)hipFree(g_q2u_sc.cand_ids);
    if (g_q2u_sc.tile_max) (void)hipFree(g_q2u_sc.tile_max);
    if (g_q2u_sc.tile_sum) (void)hipFree(g_q2u_sc.tile_sum);
    if (g_q2u_sc.xq128) (void)hipFree(g_q2u_sc.xq128);
    if (g_q2u_sc.xd128) (void)hipFree(g_q2u_sc.xd128);
    if (g_q2u_sc.x15_128) (void)hipFree(g_q2u_sc.x15_128);
    g_q2u_sc = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0};
    size_t alloc_x = need_x128_chunks > 4096u ? need_x128_chunks : 4096u;
    if (hipMalloc(&g_q2u_sc.cand_scores, need_tiles * 2u * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.cand_ids, need_tiles * 2u * sizeof(int)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.tile_max, need_tiles * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.tile_sum, need_tiles * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.xq128, alloc_x * 32u * sizeof(int32_t)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.xd128, alloc_x * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.x15_128, alloc_x * sizeof(float)) != hipSuccess) return nullptr;
    g_q2u_sc.cap_tiles = need_tiles;
    g_q2u_sc.cap_x128_chunks = alloc_x;
    return &g_q2u_sc;
}

static RocmQ2uCacheEntry* q2u_get_entry(hipStream_t s, const uint8_t* src, int n, int k) {
    for (int i = 0; i < g_q2u_count; ++i) {
        if (g_q2u_cache[i].src == src && g_q2u_cache[i].n == n && g_q2u_cache[i].k == k) {
            return &g_q2u_cache[i];
        }
    }
    if (q2u_is_capturing(s)) return nullptr;
    int nblk = k >> 5;
    size_t bytes = (size_t)n * q2u_row_bytes(nblk);
    uint8_t* dst = nullptr;
    if (hipMalloc(&dst, bytes) != hipSuccess || !dst) return nullptr;
    int tpb = (nblk < 256) ? ((nblk + 31) & ~31) : 256;
    if (tpb < 32) tpb = 32;
    rad_q8_0_to_q2u_k<<<dim3(n), dim3(tpb), 0, s>>>(src, dst, n, nblk);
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
            rad_q8_0_to_q2u_wmma_k<<<dim3(n_nb, k_chunks), dim3(128), 0, s>>>(src, wq, wd, n, k);
        } else {
            if (wq) (void)hipFree(wq);
            if (wd) (void)hipFree(wd);
            wq = nullptr;
            wd = nullptr;
        }
    }
#endif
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
    g_q2u_cache[slot] = {src, dst, nullptr, nullptr, wq, wd, nullptr, nullptr, n, k, 0, 0, 0};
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
    g_q2u_sc = {};
}

extern "C" int rad_llm_q2u_subset_pack(
    hipStream_t s, const uint8_t* w_exact, int n_vocab, int k_dim,
    const int* d_sub_ids, int n_sub, int start_idx)
{
    if (!w_exact || !d_sub_ids || n_vocab < 65536 || (k_dim & 31) != 0 || n_sub <= 0) return 1;
    RocmQ2uCacheEntry* e = q2u_get_entry(s, w_exact, n_vocab, k_dim);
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
        if (hipMalloc(&e->q2_sub, (size_t)cap * rb) != hipSuccess) return 1;
        if (hipMalloc(&e->sub_ids_dev, (size_t)cap * sizeof(int)) != hipSuccess) return 1;
        e->sub_cap = cap;
    }
    int cnt = n_sub - start_idx;
    if (cnt <= 0) return 0;
    (void)hipMemcpyAsync(e->sub_ids_dev + start_idx, d_sub_ids + start_idx, (size_t)cnt * sizeof(int), hipMemcpyDeviceToDevice, s);
    int tpb = row_u4 < 256 ? ((row_u4 + 31) & ~31) : 256;
    if (tpb < 32) tpb = 32;
    rad_q2u_gather_subset_k<<<dim3(cnt), dim3(tpb), 0, s>>>(e->q2_full, e->sub_ids_dev, e->q2_sub, n_sub, start_idx, row_u4);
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
    if (!enabled || w_fmt != 8 || n_vocab < 65536 || (k_dim & 31) != 0 || b < 0 || b > 1024) {
        return 1;
    }
    if (b > 64) {
        if (use_subset == -1 || !xq) return 1;
        int nblk_c = k_dim >> 5;
        int os = (top_k == -16) ? 16 : 1;
        const q8_1_blk* xq_base = reinterpret_cast<const q8_1_blk*>(xq);
        for (int off = 0; off < b; off += 64) {
            int cur = (b - off > 64) ? 64 : (b - off);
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
        RocmQ2uCacheEntry* e = q2u_get_entry(s, w_exact, n_vocab, k_dim);
        if (!e || !e->q2_full) return 1;
        size_t full_tiles = (size_t)((n_vocab + 31) / 32);
        size_t need_x = (size_t)64u * (size_t)((k_dim + 127) >> 7);
        return q2u_ensure_scratch(s, (size_t)64u * full_tiles, need_x) ? 0 : 1;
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
        rad_q2u_rescore_exact_k<<<dim3(b), dim3(512), 0, s>>>(
            w_exact, xqb, g_q2u_sc.cand_scores + c_off, g_q2u_sc.cand_ids + c_off, g_q2u_sc.tile_max + t_off, g_q2u_sc.tile_sum + t_off,
            nullptr, d_tok_out, d_conf_out, n_tiles, nblk, target_m, softcap, temp, top_k, top_p, min_p, seed);
        return 0;
    }
    RocmQ2uCacheEntry* e = q2u_get_entry(s, w_exact, n_vocab, k_dim);
    if (!e || !e->q2_full) return 1;

    const uint8_t* w_use = e->q2_full;
    const int* sub_ids = nullptr;
    int n_eff = n_vocab;
    if (use_subset != 0 && n_sub > 0) {
        if (use_subset == 2 && e->q2_sub && e->sub_ids_dev && n_sub <= e->sub_len) {
            w_use = e->q2_sub;
            sub_ids = e->sub_ids_dev;
            n_eff = n_sub;
        } else if (n_sub < n_vocab) {
            n_eff = n_sub;
        }
    }
    int n_tiles = (n_eff + 31) / 32;
    size_t full_tiles = (size_t)((n_vocab + 31) / 32);
    size_t need_tiles = (size_t)64u * full_tiles;
    if ((size_t)b * (size_t)n_tiles > need_tiles) need_tiles = (size_t)b * (size_t)n_tiles;
    size_t need_x = (size_t)max(64, b) * (size_t)((k_dim + 127) >> 7);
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
    if (b >= 1 && b <= 64 && (k_dim & 127) == 0 && x_f32 != nullptr && wmma_q_use != nullptr && wmma_d_use != nullptr) {
        int k_chunks = k_dim >> 7;
        int n_nb = (n_eff + 127) >> 7;
        rad_q2u_quant_x128_k<<<dim3(k_chunks, b), dim3(32), 0, s>>>(x_f32, sc->xq128, sc->xd128, sc->x15_128, k_dim, b);
        dim3 gw(n_nb, 1);
        dim3 thw(256);
        for (int b_off = 0; b_off < b; b_off += 16) {
            int cb = (b - b_off > 16) ? 16 : (b - b_off);
            const int32_t* xq_c = sc->xq128 + (size_t)b_off * (size_t)k_chunks * 32u;
            const float* xd_c = sc->xd128 + (size_t)b_off * (size_t)k_chunks;
            const float* x15_c = sc->x15_128 + (size_t)b_off * (size_t)k_chunks;
            float* cs_c = sc->cand_scores + (size_t)b_off * (size_t)n_tiles * 2u;
            int* ci_c = sc->cand_ids + (size_t)b_off * (size_t)n_tiles * 2u;
            float* tm_c = sc->tile_max + (size_t)b_off * (size_t)n_tiles;
            float* ts_c = sc->tile_sum + (size_t)b_off * (size_t)n_tiles;
            if (!need_conf) {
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
    int target_m = (top_k == -16) ? 256 : ((temp > 1e-5f) ? ((top_k > 0 && top_k * 8 > 256) ? min(512, top_k * 8) : 256) : 128);
    rad_q2u_rescore_exact_k<<<dim3(b), dim3(512), 0, s>>>(
        w_exact, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum,
        sub_ids, d_tok_out, d_conf_out, n_tiles, nblk, target_m,
        softcap, temp, top_k, top_p, min_p, seed);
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

extern "C" int rad_llm_cap_gather_f32(
    void* s_v, const float* src, float* dst,
    const int* path_host, int cap_b, int n_embd, int n_cap, int n_tok)
{
    if (!src || !dst || !path_host || n_embd <= 0 || (n_embd & 3) != 0 || n_cap <= 0 || n_tok <= 0) return 1;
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

struct HipKvMultiArgs16 { __half* kc[16]; __half* vc[16]; __half* const* d_kc; __half* const* d_vc; int off[16]; int len[16]; int cap[16]; };
struct HipGdnMultiArgs16 { float* conv[16]; float* ssm[16]; float* const* d_conv; float* const* d_ssm; int off[16]; int len[16]; };
struct HipMultiGqa16 { const __half* kc[16]; const __half* vc[16]; const __half* const* d_kc; const __half* const* d_vc; int off[16]; int len[16]; int pos0[16]; };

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
    if (u >= n_users || lt >= args.len[u]) return;
    int t = args.off[u] + lt, lane = threadIdx.x, pos = d_pos[t], kv_pos = d_kv_pos[t], max_ctx = args.cap[u], half_r = rope_dim >> 1;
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
        if (store_kv && kv_pos >= 0 && kv_pos < max_ctx) {
            __half* kc = args.d_kc ? args.d_kc[u] : args.kc[u];
            __half* vc = args.d_vc ? args.d_vc[u] : args.vc[u];
            size_t off = ((size_t)kv_pos * n_head_kv + kh_idx) * dh;
            for (int d = lane; d < dh; d += 32) { kc[off + d] = __float2half(sm_v[d]); vc[off + d] = __float2half(vh[d]); }
        }
    }
}

__global__ void hip_gdn_conv_silu_chain_multi_roll_k(
    const float* __restrict__ prev_qkv_raw, const int* __restrict__ d_prev_offs, const int* __restrict__ d_prev_accs,
    const float* __restrict__ qkv_raw, const float* __restrict__ conv_w, HipGdnMultiArgs16 args,
    float* __restrict__ qkv_out, int conv_dim, int d_conv, int n_users)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x, u = blockIdx.y;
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
        const float* pqr = prev_qkv_raw + (size_t)d_prev_offs[u] * (size_t)conv_dim;
        for (int t = 0; t < p_acc; ++t) { float x = pqr[(size_t)t * conv_dim + c]; h0 = h1; h1 = h2; h2 = x; }
        if (hist >= 1) cs[(size_t)0 * conv_dim + c] = h0;
        if (hist >= 2) cs[(size_t)1 * conv_dim + c] = h1;
        if (hist >= 3) cs[(size_t)2 * conv_dim + c] = h2;
    }
    const float* qr = qkv_raw + (size_t)args.off[u] * (size_t)conv_dim;
    float* qo = qkv_out + (size_t)args.off[u] * (size_t)conv_dim;
    const float* wc = conv_w + (size_t)c * (size_t)d_conv;
    float w0 = wc[0], w1 = (d_conv > 1) ? wc[1] : 0.0f, w2 = (d_conv > 2) ? wc[2] : 0.0f, w3 = (d_conv > 3) ? wc[3] : 0.0f;
    for (int t = 0; t < ku; ++t) {
        float x = qr[(size_t)t * conv_dim + c];
        float acc = (d_conv == 4) ? fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3))) : (x * w0);
        qo[(size_t)t * conv_dim + c] = acc / (1.0f + __expf(-acc));
        h0 = h1; h1 = h2; h2 = x;
    }
}

__global__ void hip_gdn_recur_chain_multi_roll_128_k(
    const float* __restrict__ prev_qkv_conv, const float* __restrict__ prev_alpha, const float* __restrict__ prev_beta,
    const int* __restrict__ d_prev_offs, const int* __restrict__ d_prev_accs,
    const float* __restrict__ qkv_conv, const float* __restrict__ z, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_norm,
    HipGdnMultiArgs16 args, float* __restrict__ out, int n_k_heads, int n_v_heads, int n_users, float eps, int state_f16)
{
    int hv = blockIdx.x, u = blockIdx.y;
    if (hv >= n_v_heads || u >= n_users) return;
    int ku = args.len[u];
    if (ku <= 0) return;
    float* ssm_state = args.d_ssm ? args.d_ssm[u] : args.ssm[u];
    int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31, row0 = sg * 8;
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * 128, v_dim = n_v_heads * 128, conv_dim = q_dim * 2 + v_dim;
    float aeps = fabsf(eps), sa = ssm_a[hv], dt_b = ssm_dt[hv];
    int use_sig = (eps < 0.0f) ? 1 : 0;
    size_t h_off = (size_t)hv * 16384u;
    __shared__ float4 sm_q[16][32], sm_k[16][32];
    __shared__ float sm_y[16][128], sm_sc[16][2];
    float4 wv_norm = reinterpret_cast<const float4*>(ssm_norm)[lane];
    float4 sr[8];
    if (state_f16) { for (int i = 0; i < 8; ++i) sr[i] = hip_load4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane); }
    else { for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane]; }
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
                float inv_k = rsqrtf(s_warp_sum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + aeps);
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
                float4 kv = sm_k[j][lane]; float decay = sm_sc[j][0], bv = sm_sc[j][1];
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
            }
            if (p0 + 16 < p_acc) __syncthreads();
        }
        if (state_f16) { for (int i = 0; i < 8; ++i) hip_store4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane, sr[i]); }
        else { for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane] = sr[i]; }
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
            float inv_q = rsqrtf(s_warp_sum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + aeps) * 0.08838834764831845f;
            sm_q[sg][lane] = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float inv_k = rsqrtf(s_warp_sum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + aeps);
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
            float4 qv = sm_q[j][lane], kv = sm_k[j][lane]; float decay = sm_sc[j][0], bv = sm_sc[j][1];
            const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * 128u + row0;
            float4 vh0 = reinterpret_cast<const float4*>(vh)[0], vh1 = reinterpret_cast<const float4*>(vh)[1];
            float v_arr[8] = {vh0.x, vh0.y, vh0.z, vh0.w, vh1.x, vh1.y, vh1.z, vh1.w};
            float yv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sr[i].x *= decay; sr[i].y *= decay; sr[i].z *= decay; sr[i].w *= decay;
                float km = s_warp_sum32(sr[i].x * kv.x + sr[i].y * kv.y + sr[i].z * kv.z + sr[i].w * kv.w);
                float di = (v_arr[i] - km) * bv;
                sr[i].x = fmaf(kv.x, di, sr[i].x); sr[i].y = fmaf(kv.y, di, sr[i].y);
                sr[i].z = fmaf(kv.z, di, sr[i].z); sr[i].w = fmaf(kv.w, di, sr[i].w);
                yv[i] = s_warp_sum32(sr[i].x * qv.x + sr[i].y * qv.y + sr[i].z * qv.z + sr[i].w * qv.w);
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
            float inv = rsqrtf(s_warp_sum32(yo.x * yo.x + yo.y * yo.y + yo.z * yo.z + yo.w * yo.w) * (1.0f / 128.0f) + aeps);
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
    if (state_f16) { for (int i = 0; i < 8; ++i) sr[i] = hip_load4_f16(ssm_state, h_off + (size_t)(row0 + i) * 128u, lane); }
    else { for (int i = 0; i < 8; ++i) sr[i] = reinterpret_cast<const float4*>(ssm_state + h_off + (size_t)(row0 + i) * 128u)[lane]; }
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
    int ku = args.len[u];
    int uoff = args.off[u];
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
            size_t off = ((size_t)s_load * n_head_kv + kh) * dh;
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

extern "C" int rad_llm_gqa_tree_dpos_multi(
    void* s_v, const float* q, const uint16_t* const* kc_ptrs, const uint16_t* const* vc_ptrs,
    const int* offsets, const int* lengths, const int* pos0_imms, const uint64_t* d_tree_anc,
    float* out, const int* d_kv_pos, int n_users, int max_ku, int n_head, int n_head_kv,
    int dh, int swa_window, float softcap, int use_dpos)
{
    bool dp = (n_users < 0); int nu = dp ? -n_users : n_users;
    if (nu < 1 || nu > 256 || max_ku <= 0 || dh <= 0 || dh > 256 || n_head_kv <= 0) return 1;
    int ny = ((n_head / n_head_kv) * max_ku + 7) / 8;
    hipStream_t s = (hipStream_t)s_v;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        HipMultiGqa16 args{};
        if (dp) {
            args.d_kc = reinterpret_cast<const __half* const*>(kc_ptrs) + u0;
            args.d_vc = reinterpret_cast<const __half* const*>(vc_ptrs) + u0;
        }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) { args.kc[i] = reinterpret_cast<const __half*>(kc_ptrs[u]); args.vc[i] = reinterpret_cast<const __half*>(vc_ptrs[u]); }
            args.off[i] = offsets[u]; args.len[i] = lengths[u]; args.pos0[i] = pos0_imms ? pos0_imms[u] : 0;
        }
        dim3 g(n_head_kv, ny, cnt);
        if (dh <= 64) hip_gqa_tree_multi_k<2><<<g, dim3(256), 0, s>>>(q, args, d_tree_anc, out, d_kv_pos, cnt, n_head, n_head_kv, dh, swa_window, softcap, use_dpos);
        else if (dh <= 128) hip_gqa_tree_multi_k<4><<<g, dim3(256), 0, s>>>(q, args, d_tree_anc, out, d_kv_pos, cnt, n_head, n_head_kv, dh, swa_window, softcap, use_dpos);
        else hip_gqa_tree_multi_k<8><<<g, dim3(256), 0, s>>>(q, args, d_tree_anc, out, d_kv_pos, cnt, n_head, n_head_kv, dh, swa_window, softcap, use_dpos);
    }
    return 0;
}

extern "C" int rad_llm_qk_norm_rope_kv_multi(
    void* s_v, float* q, float* k, const float* v, const float* q_norm_w, const float* k_norm_w,
    uint16_t* const* kc_ptrs, uint16_t* const* vc_ptrs, const int* offsets, const int* lengths, const int* cap_ctxs,
    const int* d_pos, const int* d_kv_pos, int n_users, int max_ku, int n_head, int n_head_kv, int dh,
    int rope_dim, float rope_theta, float eps, int neox, float norm_offset, int store_kv)
{
    bool dp = (n_users < 0); int nu = dp ? -n_users : n_users;
    if (nu <= 0 || nu > 256 || max_ku <= 0 || dh > 256) return 1;
    hipStream_t s = (hipStream_t)s_v;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        HipKvMultiArgs16 args{};
        if (dp) {
            args.d_kc = reinterpret_cast<__half* const*>(kc_ptrs) + u0;
            args.d_vc = reinterpret_cast<__half* const*>(vc_ptrs) + u0;
        }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) { args.kc[i] = reinterpret_cast<__half*>(kc_ptrs[u]); args.vc[i] = reinterpret_cast<__half*>(vc_ptrs[u]); }
            args.off[i] = offsets[u]; args.len[i] = lengths[u]; args.cap[i] = cap_ctxs[u];
        }
        hip_qk_norm_rope_kv_multi_k<<<dim3(n_head + n_head_kv, max_ku, cnt), dim3(32), 0, s>>>(
            q, k, v, q_norm_w, k_norm_w, args, d_pos, d_kv_pos, cnt, n_head, n_head_kv, dh, rope_dim, rope_theta, eps, neox, norm_offset, store_kv);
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
    bool dp = (n_users < 0); int nu = dp ? -n_users : n_users;
    if (head_dim != 128 || d_conv != 4 || nu <= 0 || nu > 256) return 1;
    hipStream_t s = (hipStream_t)s_v;
    int sf16 = rad_rocm_gdn_state_f16_flag();
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        HipGdnMultiArgs16 args{};
        if (dp) {
            args.d_conv = conv_ptrs + u0;
            args.d_ssm = ssm_ptrs + u0;
        }
        for (int i = 0; i < cnt; ++i) {
            int u = u0 + i;
            if (!dp) { args.conv[i] = conv_ptrs[u]; args.ssm[i] = ssm_ptrs[u]; }
            args.off[i] = offsets[u]; args.len[i] = lengths[u];
        }
        const int* po = d_prev_offs ? (d_prev_offs + u0) : nullptr;
        const int* pa = d_prev_accs ? (d_prev_accs + u0) : nullptr;
        hip_gdn_conv_silu_chain_multi_roll_k<<<dim3((conv_dim + 255) / 256, cnt), dim3(256), 0, s>>>(
            prev_qkv_raw, po, pa, qkv_raw, conv_w, args, qkv_conv, conv_dim, d_conv, cnt);
        hip_gdn_recur_chain_multi_roll_128_k<<<dim3(n_v_heads, cnt), dim3(512), 0, s>>>(
            prev_qkv_conv, prev_alpha, prev_beta, po, pa,
            qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, args, out, n_k_heads, n_v_heads, cnt, eps, sf16);
    }
    return 0;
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
extern "C" void rad_llm_precompute_shared_gate(void*, const float*, const float*, int, int) {}
extern "C" int rad_llm_hc_ring_prefill(void*, int, const float*, const float*, const float*, const float*, float*, float*, const float*, const uint8_t*, int, int, int, const uint8_t*, int, float*, void*, int, int, int, float, int) { return 1; }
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

struct HipPleTreeMulti16 { const float* conv[16]; const float* const* d_conv; int off[16]; int len[16]; };

__global__ void hip_ple_conv_add_tree_multi_k(
    const float* __restrict__ gv, const float* __restrict__ gv_normed,
    const float* __restrict__ conv_w, HipPleTreeMulti16 args, const int* __restrict__ d_parent,
    float* __restrict__ streams, int hc_dim, int kern, int dil, int n_users)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, u = blockIdx.z;
    if (c >= hc_dim || u >= n_users || t >= args.len[u]) return;
    int hist = (kern - 1) * dil, taps[8], cur = t;
    taps[kern - 1] = cur;
    for (int step = 1; step <= hist; ++step) {
        cur = (cur >= 0) ? d_parent[cur] : (cur - 1);
        if ((step % dil) == 0) taps[kern - 1 - (step / dil)] = cur;
    }
    const float* cs = args.d_conv ? args.d_conv[u] : args.conv[u];
    const float* cw = conv_w + (size_t)c * (size_t)kern;
    size_t off_e = (size_t)args.off[u] * (size_t)hc_dim;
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

struct HipQsaPrepKMulti16 { uint16_t* kr[16]; uint16_t* kp[16]; uint16_t* const* d_kr; uint16_t* const* d_kp; int off[16]; int len[16]; };

__global__ void hip_qsa_prep_k_multi_k(
    const float* __restrict__ k_raw_in, const float* __restrict__ k_norm_w,
    HipQsaPrepKMulti16 args, const int* __restrict__ d_pos, const int* __restrict__ d_kv_pos,
    int n_users, int idx_dim, int kpool, int rope_dim, int max_ctx, float rope_theta, float eps, int neox, float norm_offset)
{
    int u = blockIdx.x, lane = threadIdx.x;
    if (u >= n_users) return;
    int ku = args.len[u], off = args.off[u], pool_cap = (max_ctx + kpool - 1) / kpool + 16;
    __half* k_raw = reinterpret_cast<__half*>(args.d_kr ? args.d_kr[u] : args.kr[u]);
    int8_t* kp_q = reinterpret_cast<int8_t*>(args.d_kp ? args.d_kp[u] : args.kp[u]);
    float* kp_s = reinterpret_cast<float*>(kp_q + (size_t)pool_cap * (size_t)idx_dim);
    __shared__ float sm_v[128];
    float log_th = logf(rope_theta), inv_kp = 1.0f / (float)kpool;
    for (int lt = 0; lt < ku; ++lt) {
        int t = off + lt, kv_pos = d_kv_pos[t];
        if (kv_pos < 0 || kv_pos >= max_ctx) continue;
        const float* kin = k_raw_in + (size_t)t * (size_t)idx_dim;
        __half* kdst = k_raw + (size_t)(kv_pos & 16383) * (size_t)idx_dim;
        for (int d = lane; d < idx_dim; d += 32) kdst[d] = __float2half(kin[d]);
        if (((kv_pos + 1) % kpool) == 0) {
            __syncthreads();
            int blk = kv_pos / kpool, base_kv = blk * kpool, p0 = max(0, d_pos[t] - (kpool - 1));
            float sq = 0.0f;
            for (int d = lane; d < idx_dim; d += 32) {
                float acc = kin[d];
                for (int m = 0; m < kpool - 1; ++m) acc += __half2float(k_raw[(size_t)((base_kv + m) & 16383) * (size_t)idx_dim + d]);
                float v = acc * inv_kp; sm_v[d] = v; sq = fmaf(v, v, sq);
            }
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
            if (k_norm_w != nullptr) {
                float inv = rsqrtf(sq / (float)idx_dim + eps);
                for (int d = lane; d < idx_dim; d += 32) sm_v[d] = sm_v[d] * inv * (k_norm_w[d] + norm_offset);
                __syncthreads();
            }
            int half_r = rope_dim >> 1, half_dh = idx_dim >> 1;
            float inv_d = -2.0f / (float)(neox == 2 ? idx_dim : rope_dim);
            for (int i = lane; i < half_r; i += 32) {
                float s_v, c_v; sincosf((float)p0 * __expf(log_th * ((float)i * inv_d)), &s_v, &c_v);
                int i0 = (neox == 2) ? i : (neox ? i : (2 * i));
                int i1 = (neox == 2) ? (i + half_dh) : (neox ? (i + half_r) : (2 * i + 1));
                float x0 = sm_v[i0], x1 = sm_v[i1];
                sm_v[i0] = x0 * c_v - x1 * s_v; sm_v[i1] = x0 * s_v + x1 * c_v;
            }
            __syncthreads();
            float am = 0.0f;
            for (int d = lane; d < idx_dim; d += 32) am = fmaxf(am, fabsf(sm_v[d]));
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
            float so = (am > 1e-12f) ? (am / 127.0f) : 0.0f, is = (am > 1e-12f) ? (127.0f / am) : 0.0f;
            int8_t* dq = kp_q + (size_t)blk * (size_t)idx_dim;
            for (int d = lane; d < idx_dim; d += 32) {
                int qv = __float2int_rn(sm_v[d] * is);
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
    bool dp = (n_users < 0); int nu = dp ? -n_users : n_users;
    if (nu < 1 || nu > 256 || max_ku <= 0 || kern <= 0 || kern > 8 || hc_dim <= 0) return 1;
    hipStream_t s = (hipStream_t)s_v;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        HipPleTreeMulti16 args{};
        if (dp) args.d_conv = conv_ptrs + u0;
        for (int i = 0; i < cnt; ++i) { int u = u0 + i; if (!dp) args.conv[i] = conv_ptrs[u]; args.off[i] = offs[u]; args.len[i] = lens[u]; }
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
    bool dp = (n_users < 0); int nu = dp ? -n_users : n_users;
    if (nu < 1 || nu > 256 || idx_dim != 128 || kpool < 2 || kpool > 16) return 1;
    hipStream_t s = (hipStream_t)s_v;
    for (int u0 = 0; u0 < nu; u0 += 16) {
        int cnt = (nu - u0 > 16) ? 16 : (nu - u0);
        HipQsaPrepKMulti16 args{};
        if (dp) { args.d_kr = kr_ptrs + u0; args.d_kp = kp_ptrs + u0; }
        for (int i = 0; i < cnt; ++i) { int u = u0 + i; if (!dp) { args.kr[i] = kr_ptrs[u]; args.kp[i] = kp_ptrs[u]; } args.off[i] = offs[u]; args.len[i] = lens[u]; }
        hip_qsa_prep_k_multi_k<<<dim3(cnt), dim3(32), 0, s>>>(
            k_raw_in, k_norm_w, args, d_pos, d_kv_pos, cnt, idx_dim, kpool, rope_dim, max_ctx, rope_theta, eps, neox, norm_offset);
    }
    return 0;
}

extern "C" int rad_llm_multi_dev_ptrs_supported() { return 1; }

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
    __shared__ int sm_itop[32][8];
    __shared__ float sm_vtop[32][8];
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
        float ev = (lane < topk) ? expf(sm_vtop[t][lane] - m0) : 0.0f;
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

extern "C" int rad_llm_moe_route_and_group(
    hipStream_t s, const float* logits,
    int* d_itop, float* d_wtop,
    int* d_act_exps, int* d_exp_offsets, int* d_exp_pairs, int* d_n_act,
    int n_exp, int topk, int b, float scale)
{
    if (b < 1 || b > 32 || n_exp < 1 || n_exp > 256 || topk < 1 || topk > 8) return 1;
    rad_rocm_moe_route_and_group_256_k<<<dim3(1), dim3(256), 0, s>>>(
        logits, d_itop, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        n_exp, topk, b, scale);
    return 0;
}
