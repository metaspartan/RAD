#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace {

struct q8_1_blk_q2u {
    float d;
    int s;
    int8_t q[32];
};

static __device__ __host__ __forceinline__ size_t cu_q2u_row_bytes(int nblk) {
    return ((size_t)nblk * 10u + 15u) & ~(size_t)15u;
}

static __device__ __forceinline__ float cu_q2u_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float cu_q2u_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ int cu_q2u_level(float w, float sh) {
    int lv = __float2int_rd(w / sh + 2.0f);
    return lv < 0 ? 0 : (lv > 3 ? 3 : lv);
}

static __device__ __forceinline__ float cu_q2u_dot_blk(uint2 qw, float dw, const q8_1_blk_q2u& xb) {
    const int32_t* xq = reinterpret_cast<const int32_t*>(xb.q);
    uint32_t p0 = qw.x;
    uint32_t p1 = qw.y;
    int32_t s0 = 0, s1 = 0;
    s0 = __dp4a((int32_t)(p0 & 0x03030303u), xq[0], s0);
    s1 = __dp4a((int32_t)((p0 >> 2) & 0x03030303u), xq[1], s1);
    s0 = __dp4a((int32_t)((p0 >> 4) & 0x03030303u), xq[2], s0);
    s1 = __dp4a((int32_t)((p0 >> 6) & 0x03030303u), xq[3], s1);
    s0 = __dp4a((int32_t)(p1 & 0x03030303u), xq[4], s0);
    s1 = __dp4a((int32_t)((p1 >> 2) & 0x03030303u), xq[5], s1);
    s0 = __dp4a((int32_t)((p1 >> 4) & 0x03030303u), xq[6], s0);
    s1 = __dp4a((int32_t)((p1 >> 6) & 0x03030303u), xq[7], s1);
    return dw * xb.d * ((float)(s0 + s1) - 1.5f * (float)xb.s);
}

static __device__ __forceinline__ float cu_q2u_dot_exact_q8_blk(const uint8_t* bp, const q8_1_blk_q2u& xb) {
    uintptr_t addr = reinterpret_cast<uintptr_t>(bp);
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(addr & ~(uintptr_t)3u);
    const int32_t* xq = reinterpret_cast<const int32_t*>(xb.q);
    int32_t s = 0;
    uint16_t dh_bits;
    if ((addr & 2u) == 0u) {
        uint32_t cur = p4[0];
        dh_bits = (uint16_t)(cur & 0xFFFFu);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t nxt = p4[g + 1];
            s = __dp4a((int32_t)__funnelshift_r(cur, nxt, 16), xq[g], s);
            cur = nxt;
        }
    } else {
        dh_bits = (uint16_t)(p4[0] >> 16);
#pragma unroll
        for (int g = 0; g < 8; ++g) s = __dp4a((int32_t)p4[g + 1], xq[g], s);
    }
    return __half2float(__ushort_as_half(dh_bits)) * xb.d * (float)s;
}

static __device__ __forceinline__ float cu_q2u_prng_u01(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return (float)((x >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

__global__ void cu_q8_0_to_q2u_k(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int n, int nblk)
{
    int row = blockIdx.x;
    if (row >= n) return;
    size_t src_rb = (size_t)nblk * 34u;
    size_t dst_rb = cu_q2u_row_bytes(nblk);
    const uint8_t* sr = src + (size_t)row * src_rb;
    uint8_t* dr = dst + (size_t)row * dst_rb;
    uint2* dq = reinterpret_cast<uint2*>(dr);
    __half* dd = reinterpret_cast<__half*>(dr + (size_t)nblk * 8u);
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        const uint8_t* bp = sr + (size_t)bi * 34u;
        uint16_t dh_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d8 = __half2float(__ushort_as_half(dh_bits));
        float w[32];
        float amax = 1e-9f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            float v = d8 * (float)(int8_t)bp[2 + i];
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
                float r = ((float)cu_q2u_level(w[i], sh) - 1.5f) * sh - w[i];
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
        uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int i0 = g * 4 + c;
                int i1 = 16 + i0;
                int lv0 = cu_q2u_level(w[i0], sh);
                int lv1 = cu_q2u_level(w[i1], sh);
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

__global__ void cu_q2u_gather_subset_k(
    const uint8_t* __restrict__ q2_full,
    const int* __restrict__ sub_ids,
    uint8_t* __restrict__ q2_sub,
    int n_sub, int start_idx, int row_u4)
{
    int idx = start_idx + blockIdx.x;
    if (idx >= n_sub) return;
    int src_row = sub_ids[idx];
    const uint4* sp = reinterpret_cast<const uint4*>(q2_full + (size_t)src_row * (size_t)row_u4 * 16u);
    uint4* dp = reinterpret_cast<uint4*>(q2_sub + (size_t)idx * (size_t)row_u4 * 16u);
    for (int i = threadIdx.x; i < row_u4; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

template <int NT>
__global__ void cu_q2u_screen_topk_k(
    const uint8_t* __restrict__ q2w,
    const q8_1_blk_q2u* __restrict__ xq,
    float* __restrict__ cand_scores,
    int* __restrict__ cand_ids,
    float* __restrict__ tile_max,
    float* __restrict__ tile_sum,
    int n_eff, int nblk, int n_tiles)
{
    int tile = blockIdx.x;
    int row_base = tile * 32;
    if (row_base >= n_eff) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    size_t rbytes = cu_q2u_row_bytes(nblk);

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
            q8_1_blk_q2u xb = xq[bi];
            a0[0] += cu_q2u_dot_blk(wq[0][bi], __half2float(wd[0][bi]), xb);
            a1[0] += cu_q2u_dot_blk(wq[1][bi], __half2float(wd[1][bi]), xb);
            a2[0] += cu_q2u_dot_blk(wq[2][bi], __half2float(wd[2][bi]), xb);
            a3[0] += cu_q2u_dot_blk(wq[3][bi], __half2float(wd[3][bi]), xb);
        }
    } else {
        __shared__ q8_1_blk_q2u smx[NT][32];
        for (int b0 = 0; b0 < nblk; b0 += 32) {
            int bi = b0 + lane;
            for (int m = wid; m < NT; m += 8) {
                if (bi < nblk) smx[m][lane] = xq[(size_t)m * nblk + bi];
            }
            __syncthreads();
            if (bi < nblk) {
                uint2 q0 = wq[0][bi], q1 = wq[1][bi], q2 = wq[2][bi], q3 = wq[3][bi];
                float d0 = __half2float(wd[0][bi]), d1 = __half2float(wd[1][bi]);
                float d2 = __half2float(wd[2][bi]), d3 = __half2float(wd[3][bi]);
#pragma unroll
                for (int m = 0; m < NT; ++m) {
                    const q8_1_blk_q2u& xb = smx[m][lane];
                    a0[m] += cu_q2u_dot_blk(q0, d0, xb);
                    a1[m] += cu_q2u_dot_blk(q1, d1, xb);
                    a2[m] += cu_q2u_dot_blk(q2, d2, xb);
                    a3[m] += cu_q2u_dot_blk(q3, d3, xb);
                }
            }
            __syncthreads();
        }
    }

    __shared__ float sm_sc[NT][32];
#pragma unroll
    for (int m = 0; m < NT; ++m) {
        float v0 = cu_q2u_warp_sum(a0[m]);
        float v1 = cu_q2u_warp_sum(a1[m]);
        float v2 = cu_q2u_warp_sum(a2[m]);
        float v3 = cu_q2u_warp_sum(a3[m]);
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
        float b1 = v;
        int i1 = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, b1, off);
            int oi = __shfl_xor_sync(0xffffffffu, i1, off);
            if (ov > b1 || (ov == b1 && oi < i1)) { b1 = ov; i1 = oi; }
        }
        float tsum = cu_q2u_warp_sum(valid ? expf(v - b1) : 0.0f);
        float b2 = (valid && lane != i1) ? v : -1e30f;
        int i2 = (valid && lane != i1) ? lane : i1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, b2, off);
            int oi = __shfl_xor_sync(0xffffffffu, i2, off);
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

__global__ void cu_q2u_screen_topk_mma_k(
    const uint8_t* __restrict__ q2w, const q8_1_blk_q2u* __restrict__ xq,
    float* __restrict__ cand_scores, int* __restrict__ cand_ids,
    float* __restrict__ tile_max, float* __restrict__ tile_sum,
    int n_eff, int nblk, int n_tiles, int b_act)
{
    int tile = (int)blockIdx.x, row_base = tile * 32;
    if (row_base >= n_eff) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, rw = wid & 1, mw = wid >> 1;
    int group = lane >> 2, t4 = lane & 3, n_mg_tot = (b_act + 7) >> 3;
    int n_mg = (mw < n_mg_tot ? 1 : 0) + (mw + 4 < n_mg_tot ? 1 : 0);
    size_t rbytes = cu_q2u_row_bytes(nblk);
    float acc[2][4] = {{0}};
    __shared__ union {
        struct { uint2 wq[32][17]; __half wd[32][18]; int32_t xq[4][64][8]; float xd[4][64]; float x15s[4][64]; } blk;
        float sm_sc[64][33];
    } sm;
    int w_col = tid & 15, w_row0 = tid >> 4, lane_w = tid & 7, slot0 = tid >> 3, sh = t4 * 2;
    int gr0 = min(row_base + w_row0, n_eff - 1), gr1 = min(row_base + w_row0 + 16, n_eff - 1);
    const uint8_t *rp_l0 = q2w + (size_t)gr0 * rbytes, *rp_l1 = q2w + (size_t)gr1 * rbytes;
    int r0_loc = rw * 16 + group, r1_loc = r0_loc + 8;
    for (int b16 = 0; b16 < nblk; b16 += 16) {
        int nb16 = min(16, nblk - b16);
        if (w_col < nb16) {
            sm.blk.wq[w_row0][w_col] = reinterpret_cast<const uint2*>(rp_l0)[b16 + w_col];
            sm.blk.wd[w_row0][w_col] = reinterpret_cast<const __half*>(rp_l0 + (size_t)nblk * 8u)[b16 + w_col];
            sm.blk.wq[w_row0 + 16][w_col] = reinterpret_cast<const uint2*>(rp_l1)[b16 + w_col];
            sm.blk.wd[w_row0 + 16][w_col] = reinterpret_cast<const __half*>(rp_l1 + (size_t)nblk * 8u)[b16 + w_col];
        }
        for (int sub = 0; sub < nb16; sub += 4) {
            int nb = min(4, nb16 - sub), tot = nb * b_act;
            for (int s = slot0; s < tot; s += 32) {
                int bb = s / b_act, m = s - bb * b_act;
                const q8_1_blk_q2u& xb = xq[(size_t)m * nblk + (b16 + sub + bb)];
                sm.blk.xq[bb][m][lane_w] = reinterpret_cast<const int32_t*>(xb.q)[lane_w];
                if (lane_w == 0) { float d = xb.d; sm.blk.xd[bb][m] = d; sm.blk.x15s[bb][m] = -1.5f * d * (float)xb.s; }
            }
            __syncthreads();
            if (n_mg > 0) {
                for (int bb = 0; bb < nb; ++bb) {
                    uint2 qw0 = sm.blk.wq[r0_loc][sub + bb], qw1 = sm.blk.wq[r1_loc][sub + bb];
                    float dw0 = __half2float(sm.blk.wd[r0_loc][sub + bb]), dw1 = __half2float(sm.blk.wd[r1_loc][sub + bb]);
                    uint32_t a0 = (qw0.x >> sh) & 0x03030303u, a2 = (qw0.y >> sh) & 0x03030303u;
                    uint32_t a1 = (qw1.x >> sh) & 0x03030303u, a3 = (qw1.y >> sh) & 0x03030303u;
                    for (int mg = 0; mg < n_mg; ++mg) {
                        int gm = (mw + mg * 4) * 8, tm = gm + group;
                        uint32_t b0_r = (tm < b_act) ? (uint32_t)sm.blk.xq[bb][tm][t4] : 0u;
                        uint32_t b1_r = (tm < b_act) ? (uint32_t)sm.blk.xq[bb][tm][4 + t4] : 0u;
                        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#if __CUDA_ARCH__ >= 800
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_r), "r"(b1_r));
#else
                        int om0_f = gm + t4 * 2;
                        for (int k4 = 0; k4 < 4; ++k4) {
                            uint32_t w0l = (qw0.x >> (k4 * 2)) & 0x03030303u, w0h = (qw0.y >> (k4 * 2)) & 0x03030303u;
                            uint32_t w1l = (qw1.x >> (k4 * 2)) & 0x03030303u, w1h = (qw1.y >> (k4 * 2)) & 0x03030303u;
                            if (om0_f < b_act) { c0 = __dp4a((int32_t)w0l, sm.blk.xq[bb][om0_f][k4], c0); c0 = __dp4a((int32_t)w0h, sm.blk.xq[bb][om0_f][4 + k4], c0); c2 = __dp4a((int32_t)w1l, sm.blk.xq[bb][om0_f][k4], c2); c2 = __dp4a((int32_t)w1h, sm.blk.xq[bb][om0_f][4 + k4], c2); }
                            if (om0_f + 1 < b_act) { c1 = __dp4a((int32_t)w0l, sm.blk.xq[bb][om0_f + 1][k4], c1); c1 = __dp4a((int32_t)w0h, sm.blk.xq[bb][om0_f + 1][4 + k4], c1); c3 = __dp4a((int32_t)w1l, sm.blk.xq[bb][om0_f + 1][k4], c3); c3 = __dp4a((int32_t)w1h, sm.blk.xq[bb][om0_f + 1][4 + k4], c3); }
                        }
#endif
                        int om0 = gm + t4 * 2;
                        float xd0 = (om0 < b_act) ? sm.blk.xd[bb][om0] : 0.0f, xs0 = (om0 < b_act) ? sm.blk.x15s[bb][om0] : 0.0f;
                        float xd1 = (om0 + 1 < b_act) ? sm.blk.xd[bb][om0 + 1] : 0.0f, xs1 = (om0 + 1 < b_act) ? sm.blk.x15s[bb][om0 + 1] : 0.0f;
                        acc[mg][0] = fmaf(dw0, fmaf((float)c0, xd0, xs0), acc[mg][0]); acc[mg][1] = fmaf(dw0, fmaf((float)c1, xd1, xs1), acc[mg][1]);
                        acc[mg][2] = fmaf(dw1, fmaf((float)c2, xd0, xs0), acc[mg][2]); acc[mg][3] = fmaf(dw1, fmaf((float)c3, xd1, xs1), acc[mg][3]);
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int mg = 0; mg < n_mg; ++mg) {
        int om0 = (mw + mg * 4) * 8 + t4 * 2;
        if (om0 < b_act) { sm.sm_sc[om0][r0_loc] = acc[mg][0]; sm.sm_sc[om0][r1_loc] = acc[mg][2]; }
        if (om0 + 1 < b_act) { sm.sm_sc[om0 + 1][r0_loc] = acc[mg][1]; sm.sm_sc[om0 + 1][r1_loc] = acc[mg][3]; }
    }
    __syncthreads();
    for (int m = wid; m < b_act; m += 8) {
        int r = row_base + lane; bool valid = (r < n_eff);
        float v = valid ? sm.sm_sc[m][lane] : -1e30f; float b1 = v; int i1 = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, b1, off); int oi = __shfl_xor_sync(0xffffffffu, i1, off);
            if (ov > b1 || (ov == b1 && oi < i1)) { b1 = ov; i1 = oi; }
        }
        float tsum = cu_q2u_warp_sum(valid ? expf(v - b1) : 0.0f);
        float b2 = (valid && lane != i1) ? v : -1e30f; int i2 = (valid && lane != i1) ? lane : i1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, b2, off); int oi = __shfl_xor_sync(0xffffffffu, i2, off);
            if (ov > b2 || (ov == b2 && oi < i2)) { b2 = ov; i2 = oi; }
        }
        if (lane == 0) {
            size_t base = ((size_t)m * (size_t)n_tiles + (size_t)tile) * 2u;
            cand_scores[base + 0] = b1; cand_ids[base + 0] = row_base + i1;
            cand_scores[base + 1] = b2; cand_ids[base + 1] = row_base + i2;
            tile_max[(size_t)m * (size_t)n_tiles + (size_t)tile] = b1;
            tile_sum[(size_t)m * (size_t)n_tiles + (size_t)tile] = tsum;
        }
    }
}

__global__ void cu_q2u_rescore_exact_k(
    const uint8_t* __restrict__ w_exact_q8,
    const q8_1_blk_q2u* __restrict__ xq,
    const float* __restrict__ cand_scores,
    const int* __restrict__ cand_ids,
    const float* __restrict__ tile_max,
    const float* __restrict__ tile_sum,
    const int* __restrict__ sub_ids,
    int* __restrict__ tok_out,
    float* __restrict__ conf_out,
    int n_tiles, int n_vocab, int nblk, int target_m,
    float softcap, float temp, int top_k, float top_p, float min_p, uint64_t seed)
{
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float sm_red[8];
    __shared__ int sm_wid[8];
    __shared__ float sm_gmax;
    __shared__ float sm_gsum;
    __shared__ uint32_t sm_hist[256];
    __shared__ int sm_cut_bin;
    __shared__ uint32_t sm_cnt;
    __shared__ int sm_cands[512];
    __shared__ float sm_exact[512];

    const float* tm_p = tile_max + (size_t)m * (size_t)n_tiles;
    const float* ts_p = tile_sum + (size_t)m * (size_t)n_tiles;
    float lmax = -1e30f;
    for (int ti = tid; ti < n_tiles; ti += 256) {
        lmax = fmaxf(lmax, tm_p[ti]);
    }
    lmax = cu_q2u_warp_max(lmax);
    if (lane == 0) sm_red[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm_red[lane] : -1e30f;
        v = cu_q2u_warp_max(v);
        if (lane == 0) sm_gmax = v;
    }
    __syncthreads();
    float gmax = sm_gmax;

    float lsum = 0.0f;
    for (int ti = tid; ti < n_tiles; ti += 256) {
        lsum += ts_p[ti] * expf(tm_p[ti] - gmax);
    }
    lsum = cu_q2u_warp_sum(lsum);
    if (lane == 0) sm_red[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm_red[lane] : 0.0f;
        v = cu_q2u_warp_sum(v);
        if (lane == 0) sm_gsum = v;
    }
    sm_hist[tid] = 0u;
    if (tid == 0) sm_cnt = 0u;
    __syncthreads();

    int n_cands_in = n_tiles * 2;
    const float* cs_p = cand_scores + (size_t)m * (size_t)n_cands_in;
    const int* ci_p = cand_ids + (size_t)m * (size_t)n_cands_in;
    for (int i = tid; i < n_cands_in; i += 256) {
        float sc = cs_p[i];
        int bin = (sc > -1e20f) ? __float2int_rd((gmax - sc) * 8.0f) : 255;
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        atomicAdd(&sm_hist[bin], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int cb = 255;
        for (int bi = 0; bi < 256; ++bi) {
            acc += sm_hist[bi];
            if ((int)acc >= target_m) { cb = bi; break; }
        }
        sm_cut_bin = cb;
    }
    __syncthreads();
    int cut_bin = sm_cut_bin;

    for (int i = tid; i < n_cands_in; i += 256) {
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = __float2int_rd((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin < cut_bin) {
            uint32_t dst = atomicAdd(&sm_cnt, 1u);
            if (dst < 512u) {
                int rid = ci_p[i];
                sm_cands[dst] = sub_ids ? sub_ids[rid] : rid;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < n_cands_in; i += 256) {
        if (sm_cnt >= 512u) break;
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = __float2int_rd((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin == cut_bin) {
            uint32_t dst = atomicAdd(&sm_cnt, 1u);
            if (dst < 512u) {
                int rid = ci_p[i];
                sm_cands[dst] = sub_ids ? sub_ids[rid] : rid;
            }
        }
    }
    __syncthreads();

    int n_cand = (int)sm_cnt;
    if (n_cand > 504) n_cand = 504;
    if (n_vocab == 248320 && sub_ids == nullptr) {
        if (tid == 0) {
            const int ctrl[7] = {248044, 248045, 248046, 248058, 248059, 248068, 248069};
            for (int k = 0; k < 7; ++k) {
                int c = ctrl[k];
                bool seen = false;
                for (int j = 0; j < n_cand; ++j) {
                    if (sm_cands[j] == c) { seen = true; break; }
                }
                if (!seen && n_cand < 512) sm_cands[n_cand++] = c;
            }
            sm_cnt = (uint32_t)n_cand;
        }
        __syncthreads();
        n_cand = (int)sm_cnt;
    }
    if (n_cand <= 0) {
        if (tid == 0) {
            tok_out[m] = 0;
            if (conf_out) conf_out[m] = 0.0f;
        }
        return;
    }

    size_t q8_rb = (size_t)nblk * 34u;
    const q8_1_blk_q2u* xrow = xq + (size_t)m * (size_t)nblk;
    for (int ci = wid; ci < n_cand; ci += 8) {
        int row = sm_cands[ci];
        const uint8_t* rp = w_exact_q8 + (size_t)row * q8_rb;
        float acc = 0.0f;
        for (int bi = lane; bi < nblk; bi += 32) {
            q8_1_blk_q2u xb = xrow[bi];
            acc += cu_q2u_dot_exact_q8_blk(rp + (size_t)bi * 34u, xb);
        }
        float val = cu_q2u_warp_sum(acc);
        if (lane == 0) {
            if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
            sm_exact[ci] = val;
        }
    }
    __syncthreads();

    if (top_k == -16) {
        if (tid == 0) {
            float top_v[16];
            int top_i[16];
            for (int k = 0; k < 16; ++k) {
                top_v[k] = -1e30f;
                top_i[k] = -1;
            }
            for (int ci = 0; ci < n_cand; ++ci) {
                float v = sm_exact[ci];
                int rid = sm_cands[ci];
                if (v > top_v[15]) {
                    int pos = 15;
                    while (pos > 0 && (v > top_v[pos - 1] || (v == top_v[pos - 1] && rid < top_i[pos - 1]))) {
                        top_v[pos] = top_v[pos - 1];
                        top_i[pos] = top_i[pos - 1];
                        --pos;
                    }
                    top_v[pos] = v;
                    top_i[pos] = rid;
                }
            }
            int out_base = m * 16;
            for (int k = 0; k < 16; ++k) {
                tok_out[out_base + k] = (top_i[k] >= 0) ? top_i[k] : 0;
                if (conf_out) conf_out[out_base + k] = top_v[k];
            }
        }
        return;
    }

    if (temp <= 1e-5f) {
        float bval = -1e30f;
        int bid = 0x7fffffff;
        for (int ci = tid; ci < n_cand; ci += 256) {
            float v = sm_exact[ci];
            int rid = sm_cands[ci];
            if (v > bval || (v == bval && rid < bid)) { bval = v; bid = rid; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bval, off);
            int oi = __shfl_xor_sync(0xffffffffu, bid, off);
            if (ov > bval || (ov == bval && oi < bid)) { bval = ov; bid = oi; }
        }
        if (lane == 0) { sm_red[wid] = bval; sm_wid[wid] = bid; }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_red[0];
            int fi = sm_wid[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_red[w] > fv || (sm_red[w] == fv && sm_wid[w] < fi)) { fv = sm_red[w]; fi = sm_wid[w]; }
            }
            tok_out[m] = fi;
            if (conf_out) {
                float pr = expf(fv - gmax) / fmaxf(sm_gsum, 1e-12f);
                conf_out[m] = fminf(1.0f, fmaxf(0.0f, pr));
            }
        }
        return;
    }

    if (tid == 0) {
        int eff_k = (top_k > 0 && top_k < n_cand) ? top_k : n_cand;
        if (eff_k > 64) eff_k = 64;
        float top_v[64];
        int top_i[64];
        for (int k = 0; k < eff_k; ++k) { top_v[k] = -1e30f; top_i[k] = -1; }
        for (int ci = 0; ci < n_cand; ++ci) {
            float v = sm_exact[ci];
            int rid = sm_cands[ci];
            if (v > top_v[eff_k - 1]) {
                int pos = eff_k - 1;
                while (pos > 0 && (v > top_v[pos - 1] || (v == top_v[pos - 1] && rid < top_i[pos - 1]))) {
                    top_v[pos] = top_v[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    --pos;
                }
                top_v[pos] = v;
                top_i[pos] = rid;
            }
        }
        float max_v = top_v[0];
        float inv_t = 1.0f / temp;
        float probs[64];
        float psum = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            if (top_i[k] < 0) { probs[k] = 0.0f; continue; }
            float pr = expf((top_v[k] - max_v) * inv_t);
            probs[k] = pr;
            psum += pr;
        }
        float inv_s = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
        float p0_max = probs[0] * inv_s;
        float min_thr = (min_p > 0.0f) ? (min_p * p0_max) : 0.0f;
        float cum = 0.0f;
        int keep = 0;
        for (int k = 0; k < eff_k; ++k) {
            if (top_i[k] < 0) break;
            float pk = probs[k] * inv_s;
            if (k > 0 && min_thr > 0.0f && pk < min_thr) break;
            probs[k] = pk;
            cum += pk;
            keep = k + 1;
            if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
        }
        uint64_t row_seed = seed ^ ((uint64_t)m * 0x9e3779b97f4a7c15ULL);
        float best_score = -1.0f;
        int chosen = top_i[0];
        float chosen_v = top_v[0];
        for (int k = 0; k < keep; ++k) {
            if (probs[k] <= 0.0f) continue;
            float u = cu_q2u_prng_u01(row_seed ^ ((uint64_t)(uint32_t)top_i[k] * 0xbf58476d1ce4e5b9ULL));
            u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
            float sc = probs[k] / (-logf(u));
            if (sc > best_score) {
                best_score = sc;
                chosen = top_i[k];
                chosen_v = top_v[k];
            }
        }
        tok_out[m] = chosen;
        if (conf_out) {
            float pr = expf(chosen_v - gmax) / fmaxf(sm_gsum, 1e-12f);
            conf_out[m] = fminf(1.0f, fmaxf(0.0f, pr));
        }
    }
}

template <int NT>
__global__ __launch_bounds__(256, 2) void cu_q2u_screen_topk_mma_ks_k(
    const uint8_t* __restrict__ q2w, const q8_1_blk_q2u* __restrict__ xq,
    float* __restrict__ cand_scores, int* __restrict__ cand_ids,
    float* __restrict__ tile_max, float* __restrict__ tile_sum,
    int n_eff, int nblk, int n_tiles, int b_act)
{
    constexpr int BN = NT * 8;
    constexpr int KW = (NT == 1) ? 4 : 2;
    constexpr int BPK = 16 / KW;
    int tile = (int)blockIdx.x, row_base = tile * 32;
    if (row_base >= n_eff) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int rw = wid & 1;
    int mw = (NT == 1) ? 0 : ((wid >> 1) & 1);
    int kw = (NT == 1) ? (wid >> 1) : (wid >> 2);
    int group = lane >> 2, t4 = lane & 3, sh = t4 * 2;
    size_t rbytes = cu_q2u_row_bytes(nblk);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    __shared__ union {
        struct {
            uint2 wq[32][17];
            __half wd[32][18];
            int32_t xq[16][BN][8];
            float xd[16][BN];
            float x15s[16][BN];
        } blk;
        float red[KW][BN][33];
    } sm;
    int w_col = tid & 15, w_row0 = tid >> 4, lane_w = tid & 7, slot0 = tid >> 3;
    int gr0 = min(row_base + w_row0, n_eff - 1), gr1 = min(row_base + w_row0 + 16, n_eff - 1);
    const uint8_t *rp_l0 = q2w + (size_t)gr0 * rbytes, *rp_l1 = q2w + (size_t)gr1 * rbytes;
    int r0_loc = rw * 16 + group, r1_loc = r0_loc + 8;
    int gm = mw * 8;
    int tm = gm + group;
    int om0 = gm + t4 * 2;
    for (int b16 = 0; b16 < nblk; b16 += 16) {
        int nb16 = min(16, nblk - b16);
        if (w_col < nb16) {
            sm.blk.wq[w_row0][w_col] = reinterpret_cast<const uint2*>(rp_l0)[b16 + w_col];
            sm.blk.wd[w_row0][w_col] = reinterpret_cast<const __half*>(rp_l0 + (size_t)nblk * 8u)[b16 + w_col];
            sm.blk.wq[w_row0 + 16][w_col] = reinterpret_cast<const uint2*>(rp_l1)[b16 + w_col];
            sm.blk.wd[w_row0 + 16][w_col] = reinterpret_cast<const __half*>(rp_l1 + (size_t)nblk * 8u)[b16 + w_col];
        }
        int tot = nb16 * b_act;
        for (int s = slot0; s < tot; s += 32) {
            int bb = s / b_act, m = s - bb * b_act;
            const q8_1_blk_q2u& xb = xq[(size_t)m * nblk + (b16 + bb)];
            sm.blk.xq[bb][m][lane_w] = reinterpret_cast<const int32_t*>(xb.q)[lane_w];
            if (lane_w == 0) {
                float d = xb.d;
                sm.blk.xd[bb][m] = d;
                sm.blk.x15s[bb][m] = -1.5f * d * (float)xb.s;
            }
        }
        __syncthreads();
        if (gm < b_act) {
            int bb0 = kw * BPK;
            int bb1 = min(nb16, bb0 + BPK);
            for (int bb = bb0; bb < bb1; ++bb) {
                uint2 qw0 = sm.blk.wq[r0_loc][bb], qw1 = sm.blk.wq[r1_loc][bb];
                float dw0 = __half2float(sm.blk.wd[r0_loc][bb]), dw1 = __half2float(sm.blk.wd[r1_loc][bb]);
                uint32_t a0 = (qw0.x >> sh) & 0x03030303u, a2 = (qw0.y >> sh) & 0x03030303u;
                uint32_t a1 = (qw1.x >> sh) & 0x03030303u, a3 = (qw1.y >> sh) & 0x03030303u;
                uint32_t b0_r = (tm < b_act) ? (uint32_t)sm.blk.xq[bb][tm][t4] : 0u;
                uint32_t b1_r = (tm < b_act) ? (uint32_t)sm.blk.xq[bb][tm][4 + t4] : 0u;
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#if __CUDA_ARCH__ >= 800
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_r), "r"(b1_r));
#else
                for (int g4 = 0; g4 < 4; ++g4) {
                    uint32_t w0l = (qw0.x >> (g4 * 2)) & 0x03030303u, w0h = (qw0.y >> (g4 * 2)) & 0x03030303u;
                    uint32_t w1l = (qw1.x >> (g4 * 2)) & 0x03030303u, w1h = (qw1.y >> (g4 * 2)) & 0x03030303u;
                    if (om0 < b_act) { c0 = __dp4a((int32_t)w0l, sm.blk.xq[bb][om0][g4], c0); c0 = __dp4a((int32_t)w0h, sm.blk.xq[bb][om0][4 + g4], c0); c2 = __dp4a((int32_t)w1l, sm.blk.xq[bb][om0][g4], c2); c2 = __dp4a((int32_t)w1h, sm.blk.xq[bb][om0][4 + g4], c2); }
                    if (om0 + 1 < b_act) { c1 = __dp4a((int32_t)w0l, sm.blk.xq[bb][om0 + 1][g4], c1); c1 = __dp4a((int32_t)w0h, sm.blk.xq[bb][om0 + 1][4 + g4], c1); c3 = __dp4a((int32_t)w1l, sm.blk.xq[bb][om0 + 1][g4], c3); c3 = __dp4a((int32_t)w1h, sm.blk.xq[bb][om0 + 1][4 + g4], c3); }
                }
#endif
                float xd0 = (om0 < b_act) ? sm.blk.xd[bb][om0] : 0.0f, xs0 = (om0 < b_act) ? sm.blk.x15s[bb][om0] : 0.0f;
                float xd1 = (om0 + 1 < b_act) ? sm.blk.xd[bb][om0 + 1] : 0.0f, xs1 = (om0 + 1 < b_act) ? sm.blk.x15s[bb][om0 + 1] : 0.0f;
                acc0 = fmaf(dw0, fmaf((float)c0, xd0, xs0), acc0);
                acc1 = fmaf(dw0, fmaf((float)c1, xd1, xs1), acc1);
                acc2 = fmaf(dw1, fmaf((float)c2, xd0, xs0), acc2);
                acc3 = fmaf(dw1, fmaf((float)c3, xd1, xs1), acc3);
            }
        }
        __syncthreads();
    }
    if (gm < b_act) {
        if (om0 < b_act) { sm.red[kw][om0][r0_loc] = acc0; sm.red[kw][om0][r1_loc] = acc2; }
        if (om0 + 1 < b_act) { sm.red[kw][om0 + 1][r0_loc] = acc1; sm.red[kw][om0 + 1][r1_loc] = acc3; }
    }
    __syncthreads();
    for (int m = wid; m < b_act; m += 8) {
        int r = row_base + lane;
        bool valid = (r < n_eff);
        float v = -1e30f;
        if (valid) {
            float sum = sm.red[0][m][lane] + sm.red[1][m][lane];
            if constexpr (KW == 4) sum += sm.red[2][m][lane] + sm.red[3][m][lane];
            v = sum;
        }
        float b1 = v; int i1 = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, b1, off); int oi = __shfl_xor_sync(0xffffffffu, i1, off);
            if (ov > b1 || (ov == b1 && oi < i1)) { b1 = ov; i1 = oi; }
        }
        float tsum = cu_q2u_warp_sum(valid ? expf(v - b1) : 0.0f);
        float b2 = (valid && lane != i1) ? v : -1e30f; int i2 = (valid && lane != i1) ? lane : i1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, b2, off); int oi = __shfl_xor_sync(0xffffffffu, i2, off);
            if (ov > b2 || (ov == b2 && oi < i2)) { b2 = ov; i2 = oi; }
        }
        if (lane == 0) {
            size_t base = ((size_t)m * (size_t)n_tiles + (size_t)tile) * 2u;
            cand_scores[base + 0] = b1; cand_ids[base + 0] = row_base + i1;
            cand_scores[base + 1] = b2; cand_ids[base + 1] = row_base + i2;
            tile_max[(size_t)m * (size_t)n_tiles + (size_t)tile] = b1;
            tile_sum[(size_t)m * (size_t)n_tiles + (size_t)tile] = tsum;
        }
    }
}

struct CudaQ2uEntry {
    const uint8_t* src;
    uint8_t* q2_full;
    uint8_t* q2_sub;
    int* sub_ids_dev;
    int n;
    int k;
    int sub_cap;
    int sub_len;
};

struct CudaQ2uScratch {
    cudaStream_t stream;
    float* cand_scores;
    int* cand_ids;
    float* tile_max;
    float* tile_sum;
    size_t cap_tiles;
};

static CudaQ2uEntry g_cu_q2u[8] = {};
static int g_cu_q2u_cnt = 0;
static CudaQ2uScratch g_cu_q2u_sc = {};

static bool cu_q2u_is_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}

static CudaQ2uScratch* cu_q2u_ensure_scratch(cudaStream_t s, size_t need_tiles) {
    if (need_tiles <= g_cu_q2u_sc.cap_tiles && g_cu_q2u_sc.cand_scores) return &g_cu_q2u_sc;
    if (cu_q2u_is_capturing(s)) return nullptr;
    if (g_cu_q2u_sc.cand_scores) cudaFree(g_cu_q2u_sc.cand_scores);
    if (g_cu_q2u_sc.cand_ids) cudaFree(g_cu_q2u_sc.cand_ids);
    if (g_cu_q2u_sc.tile_max) cudaFree(g_cu_q2u_sc.tile_max);
    if (g_cu_q2u_sc.tile_sum) cudaFree(g_cu_q2u_sc.tile_sum);
    g_cu_q2u_sc = {nullptr, nullptr, nullptr, nullptr, nullptr, 0};
    if (cudaMalloc(&g_cu_q2u_sc.cand_scores, need_tiles * 2u * sizeof(float)) != cudaSuccess) return nullptr;
    if (cudaMalloc(&g_cu_q2u_sc.cand_ids, need_tiles * 2u * sizeof(int)) != cudaSuccess) return nullptr;
    if (cudaMalloc(&g_cu_q2u_sc.tile_max, need_tiles * sizeof(float)) != cudaSuccess) return nullptr;
    if (cudaMalloc(&g_cu_q2u_sc.tile_sum, need_tiles * sizeof(float)) != cudaSuccess) return nullptr;
    g_cu_q2u_sc.cap_tiles = need_tiles;
    return &g_cu_q2u_sc;
}

static CudaQ2uEntry* cu_q2u_get(cudaStream_t s, const uint8_t* src, int n, int k) {
    for (int i = 0; i < g_cu_q2u_cnt; ++i) {
        if (g_cu_q2u[i].src == src && g_cu_q2u[i].n == n && g_cu_q2u[i].k == k) return &g_cu_q2u[i];
    }
    if (cu_q2u_is_capturing(s)) return nullptr;
    int nblk = k >> 5;
    size_t bytes = (size_t)n * cu_q2u_row_bytes(nblk);
    uint8_t* dst = nullptr;
    if (cudaMalloc(&dst, bytes) != cudaSuccess || !dst) return nullptr;
    int tpb = (nblk < 256) ? ((nblk + 31) & ~31) : 256;
    if (tpb < 32) tpb = 32;
    cu_q8_0_to_q2u_k<<<dim3(n), dim3(tpb), 0, s>>>(src, dst, n, nblk);
    cudaStreamSynchronize(s);
    int slot = g_cu_q2u_cnt;
    if (slot < 8) {
        ++g_cu_q2u_cnt;
    } else {
        slot = 0;
        if (g_cu_q2u[0].q2_full) cudaFree(g_cu_q2u[0].q2_full);
        if (g_cu_q2u[0].q2_sub) cudaFree(g_cu_q2u[0].q2_sub);
        if (g_cu_q2u[0].sub_ids_dev) cudaFree(g_cu_q2u[0].sub_ids_dev);
    }
    g_cu_q2u[slot] = {src, dst, nullptr, nullptr, n, k, 0, 0};
    return &g_cu_q2u[slot];
}

}

extern "C" int rad_llm_q2u_subset_pack(
    void* s_v, const uint8_t* w_exact, int n_vocab, int k_dim,
    const int* d_sub_ids, int n_sub, int start_idx)
{
    cudaStream_t s = (cudaStream_t)s_v;
    if (!w_exact || !d_sub_ids || n_vocab < 65536 || (k_dim & 31) != 0 || n_sub <= 0) return 1;
    CudaQ2uEntry* e = cu_q2u_get(s, w_exact, n_vocab, k_dim);
    if (!e) return 1;
    int nblk = k_dim >> 5;
    size_t rb = cu_q2u_row_bytes(nblk);
    int row_u4 = (int)(rb >> 4);
    if (n_sub > e->sub_cap) {
        if (e->q2_sub) cudaFree(e->q2_sub);
        if (e->sub_ids_dev) cudaFree(e->sub_ids_dev);
        e->q2_sub = nullptr;
        e->sub_ids_dev = nullptr;
        e->sub_cap = 0;
        int cap = (n_sub + 511) & ~511;
        if (cudaMalloc(&e->q2_sub, (size_t)cap * rb) != cudaSuccess) return 1;
        if (cudaMalloc(&e->sub_ids_dev, (size_t)cap * sizeof(int)) != cudaSuccess) return 1;
        e->sub_cap = cap;
    }
    int cnt = n_sub - start_idx;
    if (cnt <= 0) return 0;
    cudaMemcpyAsync(e->sub_ids_dev + start_idx, d_sub_ids + start_idx, (size_t)cnt * sizeof(int), cudaMemcpyDeviceToDevice, s);
    int tpb = row_u4 < 256 ? ((row_u4 + 31) & ~31) : 256;
    if (tpb < 32) tpb = 32;
    cu_q2u_gather_subset_k<<<dim3(cnt), dim3(tpb), 0, s>>>(e->q2_full, e->sub_ids_dev, e->q2_sub, n_sub, start_idx, row_u4);
    e->sub_len = n_sub;
    return 0;
}

extern "C" int rad_llm_lm_head_screen_sample(
    void* s_v, const uint8_t* w_exact, int w_fmt, const void* xq, const float* x_f32,
    int n_vocab, int k_dim, int b, int use_subset, int n_sub,
    float softcap, float temp, int top_k, float top_p, float min_p, uint64_t seed,
    int* d_tok_out, float* d_conf_out)
{
    (void)x_f32;
    cudaStream_t s = (cudaStream_t)s_v;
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
        const q8_1_blk_q2u* xq_base = reinterpret_cast<const q8_1_blk_q2u*>(xq);
        for (int off = 0; off < b; off += 64) {
            int cur = (b - off > 64) ? 64 : (b - off);
            uint64_t cseed = seed ^ ((uint64_t)off * 0x9e3779b97f4a7c15ULL);
            int rc = rad_llm_lm_head_screen_sample(
                s_v, w_exact, w_fmt,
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
        CudaQ2uEntry* e = cu_q2u_get(s, w_exact, n_vocab, k_dim);
        if (!e || !e->q2_full) return 1;
        size_t big_tiles = (size_t)((n_vocab + 31) / 32);
        return cu_q2u_ensure_scratch(s, (size_t)64u * big_tiles) ? 0 : 1;
    }
    if (!xq) return 1;
    if (use_subset == -1) {
        int n_tiles = (n_vocab + 31) / 32;
        if (n_sub < 0 || !g_cu_q2u_sc.cand_scores || (size_t)(n_sub + b) * (size_t)n_tiles > g_cu_q2u_sc.cap_tiles) return 1;
        int nblk = k_dim >> 5;
        size_t t_off = (size_t)n_sub * (size_t)n_tiles;
        size_t c_off = t_off * 2u;
        const q8_1_blk_q2u* xqb = reinterpret_cast<const q8_1_blk_q2u*>(xq) + (size_t)n_sub * (size_t)nblk;
        int target_m = (top_k == -16) ? 256 : ((temp > 1e-5f) ? ((top_k > 0 && top_k * 8 > 256) ? (top_k * 8 > 512 ? 512 : top_k * 8) : 256) : 192);
        cu_q2u_rescore_exact_k<<<dim3(b), dim3(256), 0, s>>>(
            w_exact, xqb, g_cu_q2u_sc.cand_scores + c_off, g_cu_q2u_sc.cand_ids + c_off, g_cu_q2u_sc.tile_max + t_off, g_cu_q2u_sc.tile_sum + t_off,
            nullptr, d_tok_out, d_conf_out, n_tiles, n_vocab, nblk, target_m, softcap, temp, top_k, top_p, min_p, seed);
        return 0;
    }
    CudaQ2uEntry* e = cu_q2u_get(s, w_exact, n_vocab, k_dim);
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
    size_t big_tiles = (size_t)((n_vocab + 31) / 32);
    size_t need_tiles = (size_t)64u * big_tiles;
    if ((size_t)b * (size_t)n_tiles > need_tiles) need_tiles = (size_t)b * (size_t)n_tiles;
    CudaQ2uScratch* sc = cu_q2u_ensure_scratch(s, need_tiles);
    if (!sc) return 1;
    int nblk = k_dim >> 5;
    const q8_1_blk_q2u* xqb = reinterpret_cast<const q8_1_blk_q2u*>(xq);
    if (b >= 4 && b <= 8) {
        cu_q2u_screen_topk_mma_ks_k<1><<<dim3(n_tiles), dim3(256), 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles, b);
    } else if (b >= 9 && b <= 16) {
        cu_q2u_screen_topk_mma_ks_k<2><<<dim3(n_tiles), dim3(256), 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles, b);
    } else if (b > 16) {
        cu_q2u_screen_topk_mma_k<<<dim3(n_tiles), dim3(256), 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles, b);
    } else {
        dim3 g(n_tiles, 1);
        dim3 th(256);
        switch (b) {
            case 1: cu_q2u_screen_topk_k<1><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
            case 2: cu_q2u_screen_topk_k<2><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
            case 3: cu_q2u_screen_topk_k<3><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
            default: return 1;
        }
    }
    if (top_k == -2) return 0;
    int target_m = (top_k == -16) ? (sub_ids ? 128 : 256) : ((temp > 1e-5f) ? ((top_k > 0 && top_k * 8 > 256) ? (top_k * 8 > 512 ? 512 : top_k * 8) : 256) : 192);
    cu_q2u_rescore_exact_k<<<dim3(b), dim3(256), 0, s>>>(
        w_exact, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum,
        sub_ids, d_tok_out, d_conf_out, n_tiles, n_vocab, nblk, target_m,
        softcap, temp, top_k, top_p, min_p, seed);
    return 0;
}

namespace {

struct CuQ2uRowSampleParam {
    int row_idx;
    int top_k;
    float temp;
    float top_p;
    float min_p;
    int target_m;
    uint64_t seed;
};

static CuQ2uRowSampleParam* g_cu_q2u_mparams_dev = nullptr;
static CuQ2uRowSampleParam* g_cu_q2u_mparams_host = nullptr;
static int g_cu_q2u_mparams_slot = 0;

__global__ void cu_q2u_rescore_exact_multi_k(
    const uint8_t* __restrict__ w_exact_q8,
    const q8_1_blk_q2u* __restrict__ xq,
    const float* __restrict__ cand_scores,
    const int* __restrict__ cand_ids,
    const float* __restrict__ tile_max,
    const CuQ2uRowSampleParam* __restrict__ params,
    int* __restrict__ tok_out,
    int n_tiles, int n_vocab, int nblk, float softcap)
{
    int bi_item = blockIdx.x;
    CuQ2uRowSampleParam prm = params[bi_item];
    int m = prm.row_idx;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float sm_red[8];
    __shared__ int sm_wid[8];
    __shared__ float sm_gmax;
    __shared__ uint32_t sm_hist[256];
    __shared__ int sm_cut_bin;
    __shared__ uint32_t sm_cnt;
    __shared__ int sm_cands[512];
    __shared__ float sm_exact[512];

    const float* tm_p = tile_max + (size_t)m * (size_t)n_tiles;
    float lmax = -1e30f;
    for (int ti = tid; ti < n_tiles; ti += 256) {
        lmax = fmaxf(lmax, tm_p[ti]);
    }
    lmax = cu_q2u_warp_max(lmax);
    if (lane == 0) sm_red[wid] = lmax;
    sm_hist[tid] = 0u;
    if (tid == 0) sm_cnt = 0u;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm_red[lane] : -1e30f;
        v = cu_q2u_warp_max(v);
        if (lane == 0) sm_gmax = v;
    }
    __syncthreads();
    float gmax = sm_gmax;

    int n_cands_in = n_tiles * 2;
    const float* cs_p = cand_scores + (size_t)m * (size_t)n_cands_in;
    const int* ci_p = cand_ids + (size_t)m * (size_t)n_cands_in;
    for (int i = tid; i < n_cands_in; i += 256) {
        float sc = cs_p[i];
        int bin = (sc > -1e20f) ? __float2int_rd((gmax - sc) * 8.0f) : 255;
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        atomicAdd(&sm_hist[bin], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int cb = 255;
        for (int bi = 0; bi < 256; ++bi) {
            acc += sm_hist[bi];
            if ((int)acc >= prm.target_m) { cb = bi; break; }
        }
        sm_cut_bin = cb;
    }
    __syncthreads();
    int cut_bin = sm_cut_bin;

    for (int i = tid; i < n_cands_in; i += 256) {
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = __float2int_rd((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin < cut_bin) {
            uint32_t dst = atomicAdd(&sm_cnt, 1u);
            if (dst < 512u) sm_cands[dst] = ci_p[i];
        }
    }
    __syncthreads();
    for (int i = tid; i < n_cands_in; i += 256) {
        if (sm_cnt >= 512u) break;
        float sc = cs_p[i];
        if (sc <= -1e20f) continue;
        int bin = __float2int_rd((gmax - sc) * 8.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        if (bin == cut_bin) {
            uint32_t dst = atomicAdd(&sm_cnt, 1u);
            if (dst < 512u) sm_cands[dst] = ci_p[i];
        }
    }
    __syncthreads();

    int n_cand = (int)sm_cnt;
    if (n_cand > 504) n_cand = 504;
    if (n_vocab == 248320) {
        if (tid == 0) {
            const int ctrl[7] = {248044, 248045, 248046, 248058, 248059, 248068, 248069};
            for (int k = 0; k < 7; ++k) {
                int c = ctrl[k];
                bool seen = false;
                for (int j = 0; j < n_cand; ++j) {
                    if (sm_cands[j] == c) { seen = true; break; }
                }
                if (!seen && n_cand < 512) sm_cands[n_cand++] = c;
            }
            sm_cnt = (uint32_t)n_cand;
        }
        __syncthreads();
        n_cand = (int)sm_cnt;
    }
    if (n_cand <= 0) {
        if (tid == 0) tok_out[m] = 0;
        return;
    }

    size_t q8_rb = (size_t)nblk * 34u;
    const q8_1_blk_q2u* xrow = xq + (size_t)m * (size_t)nblk;
    for (int ci = wid; ci < n_cand; ci += 8) {
        int row = sm_cands[ci];
        const uint8_t* rp = w_exact_q8 + (size_t)row * q8_rb;
        float acc = 0.0f;
        for (int bi = lane; bi < nblk; bi += 32) {
            q8_1_blk_q2u xb = xrow[bi];
            acc += cu_q2u_dot_exact_q8_blk(rp + (size_t)bi * 34u, xb);
        }
        float val = cu_q2u_warp_sum(acc);
        if (lane == 0) {
            if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
            sm_exact[ci] = val;
        }
    }
    __syncthreads();

    if (prm.temp <= 1e-5f) {
        float bval = -1e30f;
        int bid = 0x7fffffff;
        for (int ci = tid; ci < n_cand; ci += 256) {
            float v = sm_exact[ci];
            int rid = sm_cands[ci];
            if (v > bval || (v == bval && rid < bid)) { bval = v; bid = rid; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bval, off);
            int oi = __shfl_xor_sync(0xffffffffu, bid, off);
            if (ov > bval || (ov == bval && oi < bid)) { bval = ov; bid = oi; }
        }
        if (lane == 0) { sm_red[wid] = bval; sm_wid[wid] = bid; }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_red[0];
            int fi = sm_wid[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_red[w] > fv || (sm_red[w] == fv && sm_wid[w] < fi)) { fv = sm_red[w]; fi = sm_wid[w]; }
            }
            tok_out[m] = fi;
        }
        return;
    }

    if (tid == 0) {
        int eff_k = (prm.top_k > 0 && prm.top_k < n_cand) ? prm.top_k : n_cand;
        if (eff_k > 64) eff_k = 64;
        float top_v[64];
        int top_i[64];
        for (int k = 0; k < eff_k; ++k) { top_v[k] = -1e30f; top_i[k] = -1; }
        for (int ci = 0; ci < n_cand; ++ci) {
            float v = sm_exact[ci];
            int rid = sm_cands[ci];
            if (v > top_v[eff_k - 1]) {
                int pos = eff_k - 1;
                while (pos > 0 && (v > top_v[pos - 1] || (v == top_v[pos - 1] && rid < top_i[pos - 1]))) {
                    top_v[pos] = top_v[pos - 1];
                    top_i[pos] = top_i[pos - 1];
                    --pos;
                }
                top_v[pos] = v;
                top_i[pos] = rid;
            }
        }
        float max_v = top_v[0];
        float inv_t = 1.0f / prm.temp;
        float probs[64];
        float psum = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            if (top_i[k] < 0) { probs[k] = 0.0f; continue; }
            float pr = expf((top_v[k] - max_v) * inv_t);
            probs[k] = pr;
            psum += pr;
        }
        float inv_s = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
        float p0_max = probs[0] * inv_s;
        float min_thr = (prm.min_p > 0.0f) ? (prm.min_p * p0_max) : 0.0f;
        float cum = 0.0f;
        int keep = 0;
        for (int k = 0; k < eff_k; ++k) {
            if (top_i[k] < 0) break;
            float pk = probs[k] * inv_s;
            if (k > 0 && min_thr > 0.0f && pk < min_thr) break;
            probs[k] = pk;
            cum += pk;
            keep = k + 1;
            if (prm.top_p > 0.0f && prm.top_p < 1.0f && cum >= prm.top_p) break;
        }
        uint64_t row_seed = prm.seed;
        float best_score = -1.0f;
        int chosen = top_i[0];
        for (int k = 0; k < keep; ++k) {
            if (probs[k] <= 0.0f) continue;
            float u = cu_q2u_prng_u01(row_seed ^ ((uint64_t)(uint32_t)top_i[k] * 0xbf58476d1ce4e5b9ULL));
            u = fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f);
            float sc = probs[k] / (-logf(u));
            if (sc > best_score) {
                best_score = sc;
                chosen = top_i[k];
            }
        }
        tok_out[m] = chosen;
    }
}

}

extern "C" int rad_llm_lm_head_screen_sample_multi(
    void* s_v, const uint8_t* w_exact, int w_fmt, const void* xq,
    int n_vocab, int k_dim, float softcap,
    const int* row_idxs, const float* temps, const int* top_ks, const float* top_ps,
    const float* min_ps, const uint64_t* seeds, int n_rows, int* d_tok_out)
{
    if (!w_exact || w_fmt != 8 || !xq || !row_idxs || !d_tok_out || n_rows <= 0 || n_rows > 256 || (k_dim & 31) != 0) return 1;
    int n_tiles = (n_vocab + 31) / 32;
    if (!g_cu_q2u_sc.cand_scores || !g_cu_q2u_sc.cand_ids || !g_cu_q2u_sc.tile_max) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    int max_row = 0;
    CuQ2uRowSampleParam h_prm[256];
    for (int i = 0; i < n_rows; ++i) {
        int r = row_idxs[i];
        if (r < 0) return 1;
        if (r > max_row) max_row = r;
        float t = temps[i];
        int tk = top_ks[i];
        int tm = (t > 1e-5f) ? ((tk > 0 && tk * 8 > 256) ? (tk * 8 > 512 ? 512 : tk * 8) : 256) : 192;
        h_prm[i] = {r, tk, t, top_ps[i], min_ps[i], tm, seeds[i]};
    }
    if ((size_t)(max_row + 1) * (size_t)n_tiles > g_cu_q2u_sc.cap_tiles) return 1;
    if (!g_cu_q2u_mparams_dev || !g_cu_q2u_mparams_host) {
        if (cu_q2u_is_capturing(s)) return 1;
        if (!g_cu_q2u_mparams_dev && cudaMalloc(&g_cu_q2u_mparams_dev, 256u * sizeof(CuQ2uRowSampleParam)) != cudaSuccess) return 1;
        if (!g_cu_q2u_mparams_host && cudaHostAlloc(&g_cu_q2u_mparams_host, 256u * 8u * sizeof(CuQ2uRowSampleParam), cudaHostAllocDefault) != cudaSuccess) return 1;
        g_cu_q2u_mparams_slot = 0;
    }
    int slot = g_cu_q2u_mparams_slot & 7;
    g_cu_q2u_mparams_slot = (slot + 1) & 7;
    CuQ2uRowSampleParam* hp = g_cu_q2u_mparams_host + (size_t)slot * 256u;
    memcpy(hp, h_prm, (size_t)n_rows * sizeof(CuQ2uRowSampleParam));
    if (cudaMemcpyAsync(g_cu_q2u_mparams_dev, hp, (size_t)n_rows * sizeof(CuQ2uRowSampleParam), cudaMemcpyHostToDevice, s) != cudaSuccess) return 1;
    cu_q2u_rescore_exact_multi_k<<<dim3(n_rows), dim3(256), 0, s>>>(
        w_exact, reinterpret_cast<const q8_1_blk_q2u*>(xq),
        g_cu_q2u_sc.cand_scores, g_cu_q2u_sc.cand_ids, g_cu_q2u_sc.tile_max,
        g_cu_q2u_mparams_dev, d_tok_out, n_tiles, n_vocab, k_dim >> 5, softcap);
    return 0;
}

__global__ void cu_cap_pack_f32_k(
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
    cu_cap_pack_f32_k<<<dim3((n4 + 255) / 256, keep), dim3(256), 0, (cudaStream_t)s_v>>>(
        src, dst, n_embd, n_cap, ci, skip, keep);
    return 0;
}

struct CuCapPath64 { int idx[64]; };

__global__ void cu_cap_gather_f32_k(
    const float* __restrict__ src, float* __restrict__ dst,
    CuCapPath64 path, int cap_b, int n_embd, int n_cap, int n_tok)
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
    cudaStream_t s = (cudaStream_t)s_v;
    for (int off = 0; off < n_tok; off += 64) {
        int cur = (n_tok - off > 64) ? 64 : (n_tok - off);
        CuCapPath64 p{};
        for (int i = 0; i < cur; ++i) p.idx[i] = path_host[off + i];
        cu_cap_gather_f32_k<<<dim3((n4 + 255) / 256, n_cap, cur), dim3(256), 0, s>>>(
            src, dst + (size_t)off * (size_t)n_cap * (size_t)n_embd, p, cap_b, n_embd, n_cap, cur);
    }
    return 0;
}

template <int BM>
__global__ void cu_gemm_i8_scaled_smalln_k(
    const int8_t* __restrict__ wa, const float* __restrict__ swa, int na, float* __restrict__ ya,
    const int8_t* __restrict__ wb, const float* __restrict__ swb, int nb, float* __restrict__ yb,
    const int8_t* __restrict__ wc, const float* __restrict__ swc, int nc, float* __restrict__ yc,
    const int8_t* __restrict__ X, const float* __restrict__ sx, int k, int b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NW_N = (BM == 32) ? 2 : 1;
    constexpr int BN_T = 4 / NW_N;
    int row_g = (int)blockIdx.x * BM;
    const int8_t* W; const float* sw; float* Y; int n; int row_base;
    if (row_g < na) { W = wa; sw = swa; Y = ya; n = na; row_base = row_g; }
    else if (row_g < na + nb) { W = wb; sw = swb; Y = yb; n = nb; row_base = row_g - na; }
    else { W = wc; sw = swc; Y = yc; n = nc; row_base = row_g - na - nb; }
    if (row_base >= n) return;
    int n_steps = k >> 7;
    int sk = (int)gridDim.y;
    int sb = (int)blockIdx.y;
    int step0 = (n_steps * sb) / sk;
    int step1 = (n_steps * (sb + 1)) / sk;
    if (step0 >= step1) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (BM == 32) ? (wid & 1) : wid;
    int wn = (BM == 32) ? (wid >> 1) : 0;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 3;
    int c_l = tid & 7;

    __shared__ union {
        struct {
            uint32_t w[2][BM][32];
            uint32_t x[2][32][32];
        } inp;
        float out[32][BM + 1];
    } sm;

    int32_t c0[BN_T], c1[BN_T], c2[BN_T], c3[BN_T];
#pragma unroll
    for (int ti = 0; ti < BN_T; ++ti) {
        c0[ti] = 0; c1[ti] = 0; c2[ti] = 0; c3[ti] = 0;
    }

    bool w_ok0 = (row_base + r_l < n);
    bool w_ok1 = (row_base + r_l + 16 < n);
    bool w_ok2 = (BM == 64) && (row_base + r_l + 32 < n);
    bool w_ok3 = (BM == 64) && (row_base + r_l + 48 < n);
    bool x_ok0 = (r_l < b);
    bool x_ok1 = (r_l + 16 < b);
    const int8_t* wp0 = W + (size_t)(row_base + r_l) * (size_t)k;
    const int8_t* wp1 = W + (size_t)(row_base + r_l + 16) * (size_t)k;
    const int8_t* wp2 = W + (size_t)(row_base + r_l + 32) * (size_t)k;
    const int8_t* wp3 = W + (size_t)(row_base + r_l + 48) * (size_t)k;
    const int8_t* xp0 = X + (size_t)r_l * (size_t)k;
    const int8_t* xp1 = X + (size_t)(r_l + 16) * (size_t)k;
    int swz_c = c_l ^ (r_l & 7);

    auto load_w = [&](int st, int row_off, bool ok, const int8_t* ptr, size_t off) {
        uint32_t* dst = &sm.inp.w[st][r_l + row_off][swz_c * 4];
        if (ok) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(ptr + off));
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_x = [&](int st, int row_off, bool ok, const int8_t* ptr, size_t off) {
        uint32_t* dst = &sm.inp.x[st][r_l + row_off][swz_c * 4];
        if (ok) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(ptr + off));
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_stage = [&](int st, int step) {
        size_t off = ((size_t)step << 7) + ((size_t)c_l << 4);
        load_w(st, 0, w_ok0, wp0, off);
        load_w(st, 16, w_ok1, wp1, off);
        if constexpr (BM == 64) { load_w(st, 32, w_ok2, wp2, off); load_w(st, 48, w_ok3, wp3, off); }
        load_x(st, 0, x_ok0, xp0, off);
        load_x(st, 16, x_ok1, xp1, off);
        asm volatile("cp.async.commit_group;\n" ::);
    };

    load_stage(0, step0);
    for (int step = step0; step < step1; ++step) {
        int cur = (step - step0) & 1;
        if (step + 1 < step1) {
            load_stage(cur ^ 1, step + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t b0[BN_T], b1[BN_T];
#pragma unroll
            for (int ti = 0; ti < BN_T; ti += 2) {
                int br = wn * 16 + (ti + (lane >> 4)) * 8 + (lane & 7);
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[cur][br][(bc ^ (br & 7)) * 4]));
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0[ti]), "=r"(b1[ti]), "=r"(b0[ti + 1]), "=r"(b1[ti + 1])
                    : "r"(ba));
            }
            int ar = wm * 16 + (lane & 15);
            int ac = ks * 2 + (lane >> 4);
            uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[cur][ar][(ac ^ (ar & 7)) * 4]));
            uint32_t a0, a1, a2, a3;
            asm volatile(
                "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(aa));
#pragma unroll
            for (int ti = 0; ti < BN_T; ++ti) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0[ti]), "=r"(c1[ti]), "=r"(c2[ti]), "=r"(c3[ti])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[ti]), "r"(b1[ti]),
                      "r"(c0[ti]), "r"(c1[ti]), "r"(c2[ti]), "r"(c3[ti]));
            }
        }
        __syncthreads();
    }

    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;
    float sw0 = (row_base + wr0 < n) ? sw[row_base + wr0] : 0.0f;
    float sw1 = (row_base + wr1 < n) ? sw[row_base + wr1] : 0.0f;
#pragma unroll
    for (int ti = 0; ti < BN_T; ++ti) {
        int t_local = wn * 16 + ti * 8 + tid4 * 2;
        float sx0 = (t_local < b) ? sx[t_local] : 0.0f;
        float sx1 = (t_local + 1 < b) ? sx[t_local + 1] : 0.0f;
        sm.out[t_local][wr0] = (float)c0[ti] * sw0 * sx0;
        sm.out[t_local][wr1] = (float)c2[ti] * sw1 * sx0;
        sm.out[t_local + 1][wr0] = (float)c1[ti] * sw0 * sx1;
        sm.out[t_local + 1][wr1] = (float)c3[ti] * sw1 * sx1;
    }
    __syncthreads();

    if (sk == 1) {
        constexpr int C4M = (BM == 64) ? 15 : 7, MSH = (BM == 64) ? 4 : 3, MST = (BM == 64) ? 8 : 16;
        int col4 = tid & C4M, m0 = tid >> MSH;
        if (row_base + col4 * 4 < n) {
#pragma unroll
            for (int m = m0; m < 32; m += MST) if (m < b) {
                const float* sp = &sm.out[m][col4 * 4];
                *reinterpret_cast<float4*>(Y + (size_t)m * (size_t)n + row_base + col4 * 4) = make_float4(sp[0], sp[1], sp[2], sp[3]);
            }
        }
    } else {
        constexpr int CM = (BM == 64) ? 63 : 31, MSH = (BM == 64) ? 6 : 5, MST = (BM == 64) ? 2 : 4;
        int col = tid & CM, m0 = tid >> MSH;
        if (row_base + col < n) {
#pragma unroll
            for (int m = m0; m < 32; m += MST) if (m < b) atomicAdd(Y + (size_t)m * (size_t)n + row_base + col, sm.out[m][col]);
        }
    }
#endif
}

template <int NT8>
__global__ void cu_gemm_f16w_f32x_m16_n32_k(
    const __half* __restrict__ wa, const __half* __restrict__ wb,
    const float* __restrict__ x, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k_dim, int b_cnt)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int n_tot = n_a + n_b, row_base = (int)blockIdx.x * 16, tb0 = (int)blockIdx.y * (NT8 * 8);
    if (row_base >= n_tot || tb0 >= b_cnt) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int wc = (lane & 7) * 8, r_sub = lane >> 3, xc = (lane & 15) * 4, x_sub = lane >> 4;
    __shared__ __half sm_w[4][16][72];
    __shared__ __half sm_x[4][8][72];
    __shared__ float sm_red[4][32][4];
    float c0[NT8], c1[NT8], c2[NT8], c3[NT8];
#pragma unroll
    for (int ti = 0; ti < NT8; ++ti) { c0[ti] = 0.0f; c1[ti] = 0.0f; c2[ti] = 0.0f; c3[ti] = 0.0f; }
    __half2 z2 = __float2half2_rn(0.0f);
    for (int k0 = wid * 64; k0 < k_dim; k0 += 256) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            int wr = p * 4 + r_sub, gr = row_base + wr;
            if (gr < n_a) *reinterpret_cast<uint4*>(&sm_w[wid][wr][wc]) = *reinterpret_cast<const uint4*>(wa + (size_t)gr * (size_t)k_dim + k0 + wc);
            else if (wb != nullptr && gr < n_tot) *reinterpret_cast<uint4*>(&sm_w[wid][wr][wc]) = *reinterpret_cast<const uint4*>(wb + (size_t)(gr - n_a) * (size_t)k_dim + k0 + wc);
            else *reinterpret_cast<uint4*>(&sm_w[wid][wr][wc]) = make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int ti = 0; ti < NT8; ++ti) {
            int tb = tb0 + ti * 8;
            if (tb >= b_cnt) break;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                int xr = p * 2 + x_sub;
                __half2* dx2 = reinterpret_cast<__half2*>(&sm_x[wid][xr][xc]);
                if (tb + xr < b_cnt) {
                    float4 fv = *reinterpret_cast<const float4*>(x + (size_t)(tb + xr) * (size_t)k_dim + k0 + xc);
                    dx2[0] = __float22half2_rn(make_float2(fv.x, fv.y));
                    dx2[1] = __float22half2_rn(make_float2(fv.z, fv.w));
                } else { dx2[0] = z2; dx2[1] = z2; }
            }
            __syncwarp();
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                uint32_t wa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_w[wid][lane & 15][ks + ((lane >> 4) * 8)])), a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(wa_addr));
                uint32_t xb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_x[wid][lane & 7][ks + (((lane >> 3) & 1) * 8)])), b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(xb_addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=f"(c0[ti]), "=f"(c1[ti]), "=f"(c2[ti]), "=f"(c3[ti])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0[ti]), "f"(c1[ti]), "f"(c2[ti]), "f"(c3[ti]));
            }
            __syncwarp();
        }
    }
    int r_out0 = row_base + gid, r_out1 = r_out0 + 8;
#pragma unroll
    for (int ti = 0; ti < NT8; ++ti) {
        int tb = tb0 + ti * 8;
        if (tb >= b_cnt) break;
        sm_red[wid][lane][0] = c0[ti]; sm_red[wid][lane][1] = c1[ti]; sm_red[wid][lane][2] = c2[ti]; sm_red[wid][lane][3] = c3[ti];
        __syncthreads();
        if (wid == 0) {
            float s0 = c0[ti] + sm_red[1][lane][0] + sm_red[2][lane][0] + sm_red[3][lane][0];
            float s1 = c1[ti] + sm_red[1][lane][1] + sm_red[2][lane][1] + sm_red[3][lane][1];
            float s2 = c2[ti] + sm_red[1][lane][2] + sm_red[2][lane][2] + sm_red[3][lane][2];
            float s3 = c3[ti] + sm_red[1][lane][3] + sm_red[2][lane][3] + sm_red[3][lane][3];
            int t0 = tb + tid4 * 2, t1 = t0 + 1;
            if (t0 < b_cnt) {
                if (r_out0 < n_a) ya[(size_t)t0 * n_a + r_out0] = s0; else if (yb && r_out0 < n_tot) yb[(size_t)t0 * n_b + (r_out0 - n_a)] = s0;
                if (r_out1 < n_a) ya[(size_t)t0 * n_a + r_out1] = s2; else if (yb && r_out1 < n_tot) yb[(size_t)t0 * n_b + (r_out1 - n_a)] = s2;
            }
            if (t1 < b_cnt) {
                if (r_out0 < n_a) ya[(size_t)t1 * n_a + r_out0] = s1; else if (yb && r_out0 < n_tot) yb[(size_t)t1 * n_b + (r_out0 - n_a)] = s1;
                if (r_out1 < n_a) ya[(size_t)t1 * n_a + r_out1] = s3; else if (yb && r_out1 < n_tot) yb[(size_t)t1 * n_b + (r_out1 - n_a)] = s3;
            }
        }
        if (ti + 1 < NT8) __syncthreads();
    }
#endif
}

template <int BM>
__global__ void cu_gemm_i8_scaled_b64_k(
    const int8_t* __restrict__ wa, const float* __restrict__ swa, int na, float* __restrict__ ya,
    const int8_t* __restrict__ wb, const float* __restrict__ swb, int nb, float* __restrict__ yb,
    const int8_t* __restrict__ wc, const float* __restrict__ swc, int nc, float* __restrict__ yc,
    const int8_t* __restrict__ X, const float* __restrict__ sx, int k, int b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int row_g = (int)blockIdx.x * BM;
    const int8_t* W; const float* sw; float* Y; int n; int row_base;
    if (row_g < na) { W = wa; sw = swa; Y = ya; n = na; row_base = row_g; }
    else if (row_g < na + nb) { W = wb; sw = swb; Y = yb; n = nb; row_base = row_g - na; }
    else { W = wc; sw = swc; Y = yc; n = nc; row_base = row_g - na - nb; }
    if (row_base >= n) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (BM == 32) ? (wid & 1) : (wid & 3);
    int wn = (BM == 32) ? (wid >> 1) : (wid >> 2);
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;

    __shared__ union {
        struct {
            uint32_t w[2][BM][16];
            uint32_t x[2][64][16];
        } inp;
        float out[64][BM + 1];
    } sm;

    int32_t c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
    bool w_ok0 = (row_base + r_l < n);
    bool x_ok0 = (r_l < b);
    bool x_ok1 = (BM == 32) && (r_l + 32 < b);
    const int8_t* wp0 = W + (size_t)(row_base + r_l) * (size_t)k;
    const int8_t* xp0 = X + (size_t)r_l * (size_t)k;
    const int8_t* xp1 = X + (size_t)(r_l + 32) * (size_t)k;
    int n_steps = k >> 6;
    int swz_c = c_l ^ (r_l & 3);

    auto load_stage = [&](int st, int step) {
        size_t off = ((size_t)step * 64u) + (size_t)c_l * 16u;
        uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l][swz_c * 4]));
        uint32_t dx0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l][swz_c * 4]));
        if (w_ok0) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wp0 + off));
        } else {
            *reinterpret_cast<uint4*>(&sm.inp.w[st][r_l][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (x_ok0) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx0), "l"(xp0 + off));
        } else {
            *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (BM == 32) {
            uint32_t dx1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l + 32][swz_c * 4]));
            if (x_ok1) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx1), "l"(xp1 + off));
            } else {
                *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l + 32][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    if (n_steps > 0) load_stage(0, 0);
    for (int step = 0; step < n_steps; ++step) {
        int cur = step & 1;
        if (step + 1 < n_steps) {
            load_stage(cur ^ 1, step + 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t b0[4], b1[4];
#pragma unroll
            for (int ti = 0; ti < 4; ti += 2) {
                int br = wn * 32 + (ti + (lane >> 4)) * 8 + (lane & 7);
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[cur][br][(bc ^ (br & 3)) * 4]));
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0[ti]), "=r"(b1[ti]), "=r"(b0[ti + 1]), "=r"(b1[ti + 1])
                    : "r"(ba));
            }
            int ar = wm * 16 + (lane & 15);
            int ac = ks * 2 + (lane >> 4);
            uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[cur][ar][(ac ^ (ar & 3)) * 4]));
            uint32_t a0, a1, a2, a3;
            asm volatile(
                "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(aa));
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                    : "=r"(c0[ti]), "=r"(c1[ti]), "=r"(c2[ti]), "=r"(c3[ti])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[ti]), "r"(b1[ti]),
                      "r"(c0[ti]), "r"(c1[ti]), "r"(c2[ti]), "r"(c3[ti]));
            }
        }
        __syncthreads();
    }

    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;
    float sw0 = (row_base + wr0 < n) ? sw[row_base + wr0] : 0.0f;
    float sw1 = (row_base + wr1 < n) ? sw[row_base + wr1] : 0.0f;
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        int t_local = wn * 32 + ti * 8 + tid4 * 2;
        float sx0 = (t_local < b) ? sx[t_local] : 0.0f;
        float sx1 = (t_local + 1 < b) ? sx[t_local + 1] : 0.0f;
        sm.out[t_local][wr0] = (float)c0[ti] * sw0 * sx0;
        sm.out[t_local][wr1] = (float)c2[ti] * sw1 * sx0;
        sm.out[t_local + 1][wr0] = (float)c1[ti] * sw0 * sx1;
        sm.out[t_local + 1][wr1] = (float)c3[ti] * sw1 * sx1;
    }
    __syncthreads();

    if constexpr (BM == 64) {
        int col4 = tid & 15;
        int m0 = tid >> 4;
        if (row_base + col4 * 4 < n) {
#pragma unroll
            for (int m = m0; m < 64; m += 16) {
                if (m < b) {
                    const float* sp = &sm.out[m][col4 * 4];
                    *reinterpret_cast<float4*>(Y + (size_t)m * (size_t)n + row_base + col4 * 4) =
                        make_float4(sp[0], sp[1], sp[2], sp[3]);
                }
            }
        }
    } else {
        int col4 = tid & 7;
        int m0 = tid >> 3;
        if (row_base + col4 * 4 < n) {
#pragma unroll
            for (int m = m0; m < 64; m += 16) {
                if (m < b) {
                    const float* sp = &sm.out[m][col4 * 4];
                    *reinterpret_cast<float4*>(Y + (size_t)m * (size_t)n + row_base + col4 * 4) =
                        make_float4(sp[0], sp[1], sp[2], sp[3]);
                }
            }
        }
    }
#endif
}

extern "C" int rad_cu_prepare_xi8_from_q8(void* s_v, const void* xq, int k, int b, const int8_t** out_x, const float** out_sx);

static inline int smalln_choose_sk(int gx, int k) {
    if (gx >= 48 || k < 2048) return 1;
    int sk = (96 + gx - 1) / gx;
    int max_sk = k / 512;
    if (max_sk > 8) max_sk = 8;
    if (sk > max_sk) sk = max_sk;
    return sk < 1 ? 1 : sk;
}

extern "C" int rad_cuda_gemm_i8_scaled_smalln(
    void* s_v, const int8_t* W, const float* sw, const int8_t* X, const float* sx, float* Y,
    int n, int k, int b)
{
    cudaStream_t s = (cudaStream_t)s_v;
    if (b <= 32) {
        if ((k & 127) != 0) return 1;
        bool bm64 = (n >= 3072);
        int gx = bm64 ? ((n + 63) / 64) : ((n + 31) / 32);
        int sk = smalln_choose_sk(gx, k);
        if (sk > 1) cudaMemsetAsync(Y, 0, (size_t)b * (size_t)n * sizeof(float), s);
        if (bm64) {
            cu_gemm_i8_scaled_smalln_k<64><<<dim3(gx, sk), dim3(128), 0, s>>>(W, sw, n, Y, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, X, sx, k, b);
        } else {
            cu_gemm_i8_scaled_smalln_k<32><<<dim3(gx, sk), dim3(128), 0, s>>>(W, sw, n, Y, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, X, sx, k, b);
        }
    } else {
        if (n < 3072) {
            cu_gemm_i8_scaled_b64_k<32><<<dim3((n + 31) / 32, 1), dim3(128), 0, s>>>(W, sw, n, Y, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, X, sx, k, b);
        } else {
            cu_gemm_i8_scaled_b64_k<64><<<dim3((n + 63) / 64, 1), dim3(256), 0, s>>>(W, sw, n, Y, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, X, sx, k, b);
        }
    }
    return 0;
}

extern "C" int rad_cuda_gemm_i8_multi_q8in(
    void* s_v,
    const int8_t* wa, const float* swa, int na, float* ya,
    const int8_t* wb, const float* swb, int nb, float* yb,
    const int8_t* wc, const float* swc, int nc, float* yc,
    const void* xq, int k, int b)
{
    if ((k & 127) != 0 || b < 16 || b > 64 || (na & 63) != 0 || (nb & 63) != 0 || (nc & 63) != 0) return 1;
    const int8_t* xi8 = nullptr;
    const float* sx = nullptr;
    if (!rad_cu_prepare_xi8_from_q8(s_v, xq, k, b, &xi8, &sx)) return 1;
    int n_tot = na + nb + nc;
    cudaStream_t s = (cudaStream_t)s_v;
    if (b <= 32) {
        bool bm64 = (n_tot >= 3072);
        int gx = bm64 ? ((n_tot + 63) / 64) : ((n_tot + 31) / 32);
        int sk = smalln_choose_sk(gx, k);
        if (sk > 1) {
            if (na > 0) cudaMemsetAsync(ya, 0, (size_t)b * (size_t)na * sizeof(float), s);
            if (nb > 0) cudaMemsetAsync(yb, 0, (size_t)b * (size_t)nb * sizeof(float), s);
            if (nc > 0) cudaMemsetAsync(yc, 0, (size_t)b * (size_t)nc * sizeof(float), s);
        }
        if (bm64) {
            cu_gemm_i8_scaled_smalln_k<64><<<dim3(gx, sk), dim3(128), 0, s>>>(wa, swa, na, ya, wb, swb, nb, yb, wc, swc, nc, yc, xi8, sx, k, b);
        } else {
            cu_gemm_i8_scaled_smalln_k<32><<<dim3(gx, sk), dim3(128), 0, s>>>(wa, swa, na, ya, wb, swb, nb, yb, wc, swc, nc, yc, xi8, sx, k, b);
        }
    } else {
        if (n_tot < 3072) {
            cu_gemm_i8_scaled_b64_k<32><<<dim3((n_tot + 31) / 32, 1), dim3(128), 0, s>>>(wa, swa, na, ya, wb, swb, nb, yb, wc, swc, nc, yc, xi8, sx, k, b);
        } else {
            cu_gemm_i8_scaled_b64_k<64><<<dim3((n_tot + 63) / 64, 1), dim3(256), 0, s>>>(wa, swa, na, ya, wb, swb, nb, yb, wc, swc, nc, yc, xi8, sx, k, b);
        }
    }
    return 0;
}

extern "C" int rad_cuda_gemm_f16w_f32x_m16_n32(
    void* s_v, const __half* wa, const __half* wb, const float* x, float* ya, float* yb,
    int n_a, int n_b, int k, int b)
{
    int gx = (n_a + n_b + 15) / 16;
    cudaStream_t s = (cudaStream_t)s_v;
    cu_gemm_f16w_f32x_m16_n32_k<1><<<dim3(gx, (b + 7) / 8), dim3(128), 0, s>>>(wa, wb, x, ya, yb, n_a, n_b, k, b);
    return 0;
}

template <int QG>
__global__ void cu_qsa_gqa8_mma_dh256_smallq_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    const uint64_t* __restrict__ d_tree_anc,
    const uint32_t* __restrict__ grp_union,
    const int* __restrict__ grp_union_cnt,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, float softcap, int is_tree)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int QR = QG * 8;
    constexpr int NTH = (QG == 4) ? 256 : 128;
    constexpr int NW = NTH >> 5;
    constexpr int WM_MASK = (QG == 4) ? 1 : 0;
    constexpr int WD_SH = (QG == 4) ? 1 : 0;
    constexpr int Q_SH = (QG == 4) ? 2 : 1;
    constexpr int Q_MASK = QG - 1;
    constexpr size_t USTRIDE = (QG == 4) ? 2048u : 1024u;
    int kh = blockIdx.x;
    int grp = (!is_tree && grp_union == nullptr) ? ((gridDim.y - 1) - blockIdx.y) : blockIdx.y;
    int t_blk = grp * QG;
    if (kh >= n_head_kv || t_blk >= b_cnt) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & WM_MASK;
    int wd = wid >> WD_SH;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int ng = min(QG, b_cnt - t_blk);
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (pos0 + t_blk + ng);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;
    size_t stride_kv = (size_t)n_head_kv * 256u;

    extern __shared__ char dyn_sm[];
    constexpr size_t off_kv = (size_t)QR * 256u * sizeof(__half);
    constexpr size_t sz_kv = 2u * 32u * 128u * sizeof(__half);
    constexpr size_t off_p = off_kv + sz_kv;
    constexpr size_t off_m = off_p + (size_t)QR * 32u * sizeof(__half);
    constexpr size_t off_l = off_m + (size_t)QR * sizeof(float);
    constexpr size_t off_a = off_l + (size_t)QR * sizeof(float);
    constexpr size_t off_tp = off_a + (size_t)QR * sizeof(float);
    constexpr size_t off_tm = off_tp + 32u * sizeof(int);
    constexpr size_t off_vn = off_tm + 32u * sizeof(uint16_t);
    __half (*smQ)[256] = reinterpret_cast<__half (*)[256]>(dyn_sm);
    __half (*sm_kv)[128] = reinterpret_cast<__half (*)[128]>(dyn_sm + off_kv);
    float (*sm_s0)[32] = reinterpret_cast<float (*)[32]>(dyn_sm + off_kv);
    __half (*smP)[32] = reinterpret_cast<__half (*)[32]>(dyn_sm + off_p);
    float* smM = reinterpret_cast<float*>(dyn_sm + off_m);
    float* smL = reinterpret_cast<float*>(dyn_sm + off_l);
    float* smAlpha = reinterpret_cast<float*>(dyn_sm + off_a);
    int* sm_tpos = reinterpret_cast<int*>(dyn_sm + off_tp);
    uint16_t* sm_tmask = reinterpret_cast<uint16_t*>(dyn_sm + off_tm);
    uint32_t* sm_vneed = reinterpret_cast<uint32_t*>(dyn_sm + off_vn);

    for (int idx = tid; idx < QR * 32; idx += NTH) {
        int r = idx >> 5;
        int c8 = idx & 31;
        int hl = r >> Q_SH;
        int m = r & Q_MASK;
        __half2* dq = reinterpret_cast<__half2*>(&smQ[r][(c8 ^ (r & 7)) * 8]);
        if (m < ng) {
            const float4* qp = reinterpret_cast<const float4*>(
                Q + (size_t)(t_blk + m) * stride_q + (size_t)(kh * 8 + hl) * 256u + c8 * 8);
            float4 q0 = qp[0], q1 = qp[1];
            dq[0] = __float22half2_rn(make_float2(q0.x, q0.y));
            dq[1] = __float22half2_rn(make_float2(q0.z, q0.w));
            dq[2] = __float22half2_rn(make_float2(q1.x, q1.y));
            dq[3] = __float22half2_rn(make_float2(q1.z, q1.w));
        } else {
            __half2 z = __float2half2_rn(0.0f);
            dq[0] = z; dq[1] = z; dq[2] = z; dq[3] = z;
        }
    }
    if (tid < QR) { smM[tid] = -1e30f; smL[tid] = 0.0f; smAlpha[tid] = 1.0f; }
    __syncthreads();

    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f; }

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const uint32_t* usrc = (grp_union != nullptr) ? (grp_union + (size_t)grp * USTRIDE) : nullptr;
    int r0 = wm * 16 + gid;
    int r1 = r0 + 8;

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? n_iter_end : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        bool check_mask = use_sparse;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * kpool;
                if (tid < 32) {
                    int bl = tid / kpool, sb = tid % kpool;
                    if (bl < nb) {
                        uint32_t e = usrc[idx + bl];
                        sm_tpos[tid] = (int)((e >> 8) * (uint32_t)kpool + (uint32_t)sb);
                        sm_tmask[tid] = (uint16_t)(e & 0xFFu);
                    } else { sm_tpos[tid] = -1; sm_tmask[tid] = 0u; }
                }
            } else if (phase == 1) {
                n_kv = min(32, l_end - idx);
                if (tid < 32) {
                    int ks = (tid < n_kv) ? (idx + tid) : -1;
                    sm_tpos[tid] = ks;
                    if (is_tree) sm_tmask[tid] = 0xFFFFu;
                    else {
                        uint16_t m = 0u;
                        if (ks >= 0) {
                            for (int g = 0; g < ng; ++g) {
                                int nv_g = (pos0 + t_blk + g + 1) / kpool;
                                if (ks >= nv_g * kpool && ks <= pos0 + t_blk + g) m |= (uint16_t)(1u << g);
                            }
                        }
                        sm_tmask[tid] = m;
                    }
                }
            } else {
                n_kv = min(32, l_end - idx);
                if (tid < 32) sm_tpos[tid] = (tid < n_kv) ? (idx + tid) : -1;
            }
            if (tid == 0) *sm_vneed = 0u;
            __syncthreads();

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                int d_off = hd * 128;
                __half (*sm_k)[128] = sm_kv + hd * 32;
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c8 = li & 15, ks = (j < n_kv) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_k[j][(c8 ^ (j & 7)) * 8]));
                    if (ks >= 0) { const void* sp = K_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + d_off + c8 * 8; asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp)); }
                    else *reinterpret_cast<uint4*>(&sm_k[j][(c8 ^ (j & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
                asm volatile("cp.async.commit_group;\n");
            }
#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                int d_off = hd * 128; __half (*sm_k)[128] = sm_kv + hd * 32;
                if (hd == 0) asm volatile("cp.async.wait_group 1;\n"); else asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                int qr = wm * 16 + (lane & 15);
                int kr = wd * 8 + (lane & 7);
#pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    int qc8 = ((d_off + kk) >> 3) + (lane >> 4);
                    uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qc8 ^ (qr & 7)) * 8])), a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                    int kc8 = (kk >> 3) + ((lane >> 3) & 1);
                    uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_k[kr][(kc8 ^ (kr & 7)) * 8])), b0, b1;
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(kb_addr));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" : "=f"(s0[0]), "=f"(s0[1]), "=f"(s0[2]), "=f"(s0[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(s0[0]), "f"(s0[1]), "f"(s0[2]), "f"(s0[3]));
                }
            }
            __syncthreads();

            sm_s0[r0][wd * 8 + tid4 * 2] = s0[0];
            sm_s0[r0][wd * 8 + tid4 * 2 + 1] = s0[1];
            sm_s0[r1][wd * 8 + tid4 * 2] = s0[2];
            sm_s0[r1][wd * 8 + tid4 * 2 + 1] = s0[3];
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[lane] : -1;
            uint16_t tmsk = (lane < n_kv) ? sm_tmask[lane] : 0u;
            for (int r = wid; r < QR; r += NW) {
                int m = r & Q_MASK;
                if (m >= ng) { smP[r][lane] = __float2half(0.0f); if (lane == 0) smAlpha[r] = 1.0f; continue; }
                int q_idx = t_blk + m;
                int q_pos = pos0 + q_idx;
                bool ok = (ks >= 0);
                if (ok && check_mask && ((tmsk & (uint16_t)(1u << m)) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) {
                        uint64_t anc = (d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;
                        if (ks >= pos0 && (((anc >> (ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                    } else if (ks > q_pos) ok = false;
                }
                float sc = ok ? (sm_s0[r][lane] * scale) : -1e30f;
                if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                float sc_l2 = ok ? (sc * log2e) : -1e30f;
                float row_m = cu_q2u_warp_max(sc_l2);
                float old_m = smM[r];
                float new_m = fmaxf(old_m, row_m);
                bool need = (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                if (need) {
                    float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                    bool keep_k = (ok && sc_l2 >= new_m - 24.0f);
                    uint32_t kmask = __ballot_sync(0xffffffffu, keep_k);
                    if (lane == 0 && kmask) atomicOr(sm_vneed, kmask);
                    float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                    float row_l = cu_q2u_warp_sum(pv);
                    smP[r][lane] = __float2half(pv);
                    if (lane == 0) { smM[r] = new_m; smL[r] = smL[r] * alpha + row_l; smAlpha[r] = alpha; }
                } else {
                    smP[r][lane] = __float2half(0.0f);
                    if (lane == 0) smAlpha[r] = 1.0f;
                }
            }
            __syncthreads();

            uint32_t vneed = *sm_vneed;
            if (vneed == 0u) continue;

            float al0 = smAlpha[r0], al1 = smAlpha[r1];
            if (al0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
            }
            if (al1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
            }

            uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][tid4 * 2]);
            uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][tid4 * 2]);
            uint32_t pa2_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][8 + tid4 * 2]);
            uint32_t pa3_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][8 + tid4 * 2]);
            uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][16 + tid4 * 2]);
            uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][16 + tid4 * 2]);
            uint32_t pa2_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][24 + tid4 * 2]);
            uint32_t pa3_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][24 + tid4 * 2]);
#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                int d_off = hd * 128; __half (*sm_v)[128] = sm_kv + hd * 32;
#pragma unroll
                for (int li = tid; li < 32 * 16; li += NTH) {
                    int j = li >> 4, c8 = li & 15, ks_v = (j < n_kv && ((vneed >> j) & 1u)) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[j][(c8 ^ (j & 7)) * 8]));
                    if (ks_v >= 0) { const void* sp = V_cache + (size_t)ks_v * stride_kv + (size_t)kh * 256u + d_off + c8 * 8; asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp)); }
                    else *reinterpret_cast<uint4*>(&sm_v[j][(c8 ^ (j & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
                asm volatile("cp.async.commit_group;\n");
            }
#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                __half (*sm_v)[128] = sm_kv + hd * 32;
                if (hd == 0) asm volatile("cp.async.wait_group 1;\n"); else asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                int vr0 = lane & 15, vr1 = 16 + (lane & 15);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int vc8 = wd * 4 + j;
                    uint32_t sm_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr0][(vc8 ^ (vr0 & 7)) * 8])), vb0, vb1;
                    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(sm_a0));
                    int oi = hd * 4 + j;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" : "=f"(o[oi][0]), "=f"(o[oi][1]), "=f"(o[oi][2]), "=f"(o[oi][3]) : "r"(pa0_0), "r"(pa1_0), "r"(pa2_0), "r"(pa3_0), "r"(vb0), "r"(vb1), "f"(o[oi][0]), "f"(o[oi][1]), "f"(o[oi][2]), "f"(o[oi][3]));
                    uint32_t sm_a1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr1][(vc8 ^ (vr1 & 7)) * 8])), vb2, vb3;
                    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb2), "=r"(vb3) : "r"(sm_a1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" : "=f"(o[oi][0]), "=f"(o[oi][1]), "=f"(o[oi][2]), "=f"(o[oi][3]) : "r"(pa0_1), "r"(pa1_1), "r"(pa2_1), "r"(pa3_1), "r"(vb2), "r"(vb3), "f"(o[oi][0]), "f"(o[oi][1]), "f"(o[oi][2]), "f"(o[oi][3]));
                }
            }
            __syncthreads();
        }
    }

    int hl0 = r0 >> Q_SH, m0 = r0 & Q_MASK;
    if (m0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)(t_blk + m0) * stride_q + (size_t)(kh * 8 + hl0) * 256u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d0 = wd * 32 + j * 8 + tid4 * 2;
            dst0[d0] = o[j][0] * inv0; dst0[d0 + 1] = o[j][1] * inv0;
            dst0[128 + d0] = o[4 + j][0] * inv0; dst0[128 + d0 + 1] = o[4 + j][1] * inv0;
        }
    }
    int hl1 = r1 >> Q_SH, m1 = r1 & Q_MASK;
    if (m1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + m1) * stride_q + (size_t)(kh * 8 + hl1) * 256u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d0 = wd * 32 + j * 8 + tid4 * 2;
            dst1[d0] = o[j][2] * inv1; dst1[d0 + 1] = o[j][3] * inv1;
            dst1[128 + d0] = o[4 + j][2] * inv1; dst1[128 + d0 + 1] = o[4 + j][3] * inv1;
        }
    }
#endif
}

__global__ void cu_qsa_gqa8_mma_dh256_qg1_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    const uint64_t* __restrict__ d_tree_anc,
    const int* __restrict__ top_blocks,
    const int* __restrict__ n_sel,
    float* __restrict__ out,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv, int max_ctx,
    int kpool, int top_k_blocks, float softcap, int is_tree)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int kh = blockIdx.x;
    int t_idx = blockIdx.y;
    if (kh >= n_head_kv || t_idx >= b_cnt) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wk = wid & 1;
    int wh = wid >> 1;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int q_pos = pos0 + t_idx;
    int max_end_tok = is_tree ? (pos0 + b_cnt) : (q_pos + 1);
    if (max_end_tok > max_ctx) max_end_tok = max_ctx;
    const float scale = 0.0625f;
    const float log2e = 1.4426950408889634f;
    size_t stride_q = (size_t)n_head * 256u;
    size_t stride_kv = (size_t)n_head_kv * 256u;

    __shared__ __align__(16) __half smQ[8][256];
    __shared__ union {
        __half kv[64][128];
        float s0[16][32];
    } sm_u;
    __shared__ __align__(16) __half smP[8][40];
    __shared__ float smM[8];
    __shared__ float smL[8];
    __shared__ float smAlpha[8];
    __shared__ int sm_tpos[32];
    __shared__ uint32_t sm_vneed;

    for (int idx = tid; idx < 8 * 32; idx += 128) {
        int r = idx >> 5;
        int c8 = idx & 31;
        __half2* dq = reinterpret_cast<__half2*>(&smQ[r][(c8 ^ (r & 7)) * 8]);
        const float4* qp = reinterpret_cast<const float4*>(
            Q + (size_t)t_idx * stride_q + (size_t)(kh * 8 + r) * 256u + c8 * 8);
        float4 q0 = qp[0], q1 = qp[1];
        dq[0] = __float22half2_rn(make_float2(q0.x, q0.y));
        dq[1] = __float22half2_rn(make_float2(q0.z, q0.w));
        dq[2] = __float22half2_rn(make_float2(q1.x, q1.y));
        dq[3] = __float22half2_rn(make_float2(q1.z, q1.w));
    }
    if (tid < 8) { smM[tid] = -1e30f; smL[tid] = 0.0f; smAlpha[tid] = 1.0f; }
    __syncthreads();

    float o[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f; }

    int ns = (n_sel != nullptr) ? n_sel[t_idx] : 0;
    bool use_sparse = (ns > 0 && top_blocks != nullptr);
    const int* tb_src = use_sparse ? (top_blocks + (size_t)t_idx * (size_t)top_k_blocks) : nullptr;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((q_pos + 1) / kpool) * kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);

    for (int pi = 0; pi < (has_tail ? 2 : 1); ++pi) {
        int phase = has_tail ? (1 - pi) : 0;
        int l_beg = (phase == 0) ? 0 : tail_beg;
        int l_end = (phase == 0) ? (use_sparse ? ns : max_end_tok) : max_end_tok;
        int l_step = (phase == 0) ? step : 32;
        for (int idx = l_beg; idx < l_end; idx += l_step) {
            int n_kv;
            if (phase == 0 && use_sparse) {
                int nb = min(l_step, l_end - idx);
                n_kv = nb * kpool;
                if (tid < 32) {
                    int bl = tid / kpool, sb = tid % kpool;
                    sm_tpos[tid] = (bl < nb) ? (tb_src[idx + bl] * kpool + sb) : -1;
                }
            } else {
                n_kv = min(32, l_end - idx);
                if (tid < 32) sm_tpos[tid] = (tid < n_kv) ? (idx + tid) : -1;
            }
            if (tid == 0) sm_vneed = 0u;
            __syncthreads();

#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                int d_off = hd * 128;
                __half (*sm_k)[128] = sm_u.kv + hd * 32;
#pragma unroll
                for (int li = tid; li < 32 * 16; li += 128) {
                    int j = li >> 4, c8 = li & 15, ks = (j < n_kv) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_k[j][(c8 ^ (j & 7)) * 8]));
                    if (ks >= 0) { const void* sp = K_cache + (size_t)ks * stride_kv + (size_t)kh * 256u + d_off + c8 * 8; asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp)); }
                    else *reinterpret_cast<uint4*>(&sm_k[j][(c8 ^ (j & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n");
            __syncthreads();

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            __half (*sm_k)[128] = sm_u.kv + wh * 32;
            int kr = wk * 16 + (lane & 15);
            int qr = lane & 7;
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                int kc8 = (kk >> 3) + (lane >> 4);
                uint32_t ka_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_k[kr][(kc8 ^ (kr & 7)) * 8])), a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(ka_addr));
                int qc8 = ((wh * 128 + kk) >> 3) + ((lane >> 3) & 1);
                uint32_t qb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qc8 ^ (qr & 7)) * 8])), b0, b1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(qb_addr));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" : "=f"(s0[0]), "=f"(s0[1]), "=f"(s0[2]), "=f"(s0[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(s0[0]), "f"(s0[1]), "f"(s0[2]), "f"(s0[3]));
            }
            __syncthreads();

            int k0 = wk * 16 + gid;
            int k1 = k0 + 8;
            int h0 = wh * 8 + tid4 * 2;
            sm_u.s0[h0][k0] = s0[0];
            sm_u.s0[h0 + 1][k0] = s0[1];
            sm_u.s0[h0][k1] = s0[2];
            sm_u.s0[h0 + 1][k1] = s0[3];
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[lane] : -1;
            bool ok = (ks >= 0);
            if (ok) {
                if (is_tree) {
                    uint64_t anc = (d_tree_anc != nullptr) ? d_tree_anc[t_idx] : ~0ULL;
                    if (ks >= pos0 && (((anc >> (ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                } else if (ks > q_pos) ok = false;
            }
            for (int h = wid; h < 8; h += 4) {
                float sc = ok ? ((sm_u.s0[h][lane] + sm_u.s0[8 + h][lane]) * scale) : -1e30f;
                if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                float sc_l2 = ok ? (sc * log2e) : -1e30f;
                float row_m = cu_q2u_warp_max(sc_l2);
                float old_m = smM[h];
                float new_m = fmaxf(old_m, row_m);
                bool need = (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                if (need) {
                    float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                    bool keep_k = (ok && sc_l2 >= new_m - 24.0f);
                    uint32_t kmask = __ballot_sync(0xffffffffu, keep_k);
                    if (lane == 0 && kmask) atomicOr(&sm_vneed, kmask);
                    float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                    float row_l = cu_q2u_warp_sum(pv);
                    smP[h][lane] = __float2half(pv);
                    if (lane == 0) { smM[h] = new_m; smL[h] = smL[h] * alpha + row_l; smAlpha[h] = alpha; }
                } else {
                    smP[h][lane] = __float2half(0.0f);
                    if (lane == 0) smAlpha[h] = 1.0f;
                }
            }
            __syncthreads();

            uint32_t vneed = sm_vneed;
            if (vneed == 0u) continue;

            float al0 = smAlpha[tid4 * 2], al1 = smAlpha[tid4 * 2 + 1];
            if (al0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { o[j][0] *= al0; o[j][2] *= al0; }
            }
            if (al1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { o[j][1] *= al1; o[j][3] *= al1; }
            }

#pragma unroll
            for (int hd = 0; hd < 2; ++hd) {
                int d_off = hd * 128;
                __half (*sm_v)[128] = sm_u.kv + hd * 32;
#pragma unroll
                for (int li = tid; li < 32 * 16; li += 128) {
                    int j = li >> 4, c8 = li & 15, ks_v = (j < n_kv && ((vneed >> j) & 1u)) ? sm_tpos[j] : -1;
                    uint32_t da = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[j][(c8 ^ (j & 7)) * 8]));
                    if (ks_v >= 0) { const void* sp = V_cache + (size_t)ks_v * stride_kv + (size_t)kh * 256u + d_off + c8 * 8; asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(da), "l"(sp)); }
                    else *reinterpret_cast<uint4*>(&sm_v[j][(c8 ^ (j & 7)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n");
            __syncthreads();

            __half (*sm_v)[128] = sm_u.kv + wh * 32;
            int pr = lane & 7;
#pragma unroll
            for (int ks_i = 0; ks_i < 2; ++ks_i) {
                int k_off = ks_i * 16;
                int pc = k_off + ((lane >> 3) & 1) * 8;
                uint32_t pb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smP[pr][pc])), pb0, pb1;
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(pb0), "=r"(pb1) : "r"(pb_addr));
                int vr = k_off + ((lane >> 4) * 8) + (lane & 7);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int vc8 = wk * 8 + j * 2 + ((lane >> 3) & 1);
                    uint32_t va_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr][(vc8 ^ (vr & 7)) * 8])), va0, va1, va2, va3;
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(va0), "=r"(va1), "=r"(va2), "=r"(va3) : "r"(va_addr));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" : "=f"(o[j][0]), "=f"(o[j][1]), "=f"(o[j][2]), "=f"(o[j][3]) : "r"(va0), "r"(va1), "r"(va2), "r"(va3), "r"(pb0), "r"(pb1), "f"(o[j][0]), "f"(o[j][1]), "f"(o[j][2]), "f"(o[j][3]));
                }
            }
            __syncthreads();
        }
    }

    int h0 = tid4 * 2, h1 = h0 + 1;
    float inv0 = (smL[h0] > 0.0f) ? (1.0f / smL[h0]) : 0.0f;
    float inv1 = (smL[h1] > 0.0f) ? (1.0f / smL[h1]) : 0.0f;
    float* dst0 = out + (size_t)t_idx * stride_q + (size_t)(kh * 8 + h0) * 256u;
    float* dst1 = out + (size_t)t_idx * stride_q + (size_t)(kh * 8 + h1) * 256u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int d0 = wh * 128 + wk * 64 + j * 16 + gid;
        int d1 = d0 + 8;
        dst0[d0] = o[j][0] * inv0;
        dst0[d1] = o[j][2] * inv0;
        dst1[d0] = o[j][1] * inv1;
        dst1[d1] = o[j][3] * inv1;
    }
#endif
}

extern "C" int rad_cuda_qsa_gqa8_mma_dh256_qg1(
    void* s_v, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, const int* top_blocks, const int* n_sel,
    float* out, const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv,
    int max_ctx, int kpool, int top_k_blocks, float softcap, int is_tree)
{
    if (n_head_kv <= 0 || n_head != n_head_kv * 8 || b < 16 || (32 % kpool) != 0) return 1;
    cu_qsa_gqa8_mma_dh256_qg1_k<<<dim3(n_head_kv, b), dim3(128), 0, (cudaStream_t)s_v>>>(
        q, kc, vc, d_tree_anc, top_blocks, n_sel, out, d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, top_k_blocks, softcap, is_tree);
    return 0;
}

extern "C" int rad_cuda_qsa_gqa8_mma_dh256_smallq(
    void* s_v, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, const uint32_t* grp_union, const int* grp_union_cnt,
    float* out, const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv,
    int max_ctx, int kpool, float softcap, int is_tree, int qg)
{
    if (n_head_kv <= 0 || n_head != n_head_kv * 8 || b < 16 || (32 % kpool) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    if (qg == 4) {
        int n_grps = (b + 3) / 4;
        cu_qsa_gqa8_mma_dh256_smallq_k<4><<<dim3(n_head_kv, n_grps), dim3(256), 35840, s>>>(
            q, kc, vc, d_tree_anc, grp_union, grp_union_cnt, out, d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
        return 0;
    }
    if (qg == 2) {
        int n_grps = (b + 1) / 2;
        cu_qsa_gqa8_mma_dh256_smallq_k<2><<<dim3(n_head_kv, n_grps), dim3(128), 26624, s>>>(
            q, kc, vc, d_tree_anc, grp_union, grp_union_cnt, out, d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kpool, softcap, is_tree);
        return 0;
    }
    return 1;
}
__global__ void rad_cuda_moe_route_and_group_256_k(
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
    __shared__ int sm_itop[8][8];
    __shared__ float sm_vtop[8][8];
    __shared__ int sm_wa[8];
    __shared__ int sm_wo[8];
    s_cnt[tid] = 0;
    __syncthreads();
    if (wid < b_cnt) {
        const float* lr = logits + (size_t)wid * (size_t)n_exp;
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
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int oi = __shfl_xor_sync(0xffffffffu, bi, off);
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
                sm_itop[wid][k] = bi;
                sm_vtop[wid][k] = bv;
                if (bi >= 0 && bi < n_exp) atomicAdd(&s_cnt[bi], 1);
            }
        }
        __syncwarp();
        float m0 = sm_vtop[wid][0];
        float ev = (lane < topk) ? expf(sm_vtop[wid][lane] - m0) : 0.0f;
        float ssum = ev;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) ssum += __shfl_xor_sync(0xffffffffu, ssum, off);
        float inv = (ssum > 0.0f) ? (scale / ssum) : scale;
        if (lane < topk) {
            size_t ob = (size_t)wid * (size_t)topk + (size_t)lane;
            d_itop[ob] = sm_itop[wid][lane];
            d_wtop[ob] = ev * inv;
        }
    }
    __syncthreads();
    int c = (tid < n_exp) ? s_cnt[tid] : 0;
    int act = (c > 0) ? 1 : 0;
    int p_act = act, p_off = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int va = __shfl_up_sync(0xffffffffu, p_act, off);
        int vo = __shfl_up_sync(0xffffffffu, p_off, off);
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
    if (tid < total_pairs) {
        int t = tid / topk;
        int k = tid - t * topk;
        int e = sm_itop[t][k];
        if (e >= 0 && e < n_exp) {
            int dst = atomicAdd(&s_pos[e], 1);
            d_exp_pairs[dst] = tid;
        }
    }
}

extern "C" int rad_llm_moe_route_and_group(
    void* s_v, const float* logits,
    int* d_itop, float* d_wtop,
    int* d_act_exps, int* d_exp_offsets, int* d_exp_pairs, int* d_n_act,
    int n_exp, int topk, int b, float scale)
{
    if (b < 1 || b > 8 || n_exp < 1 || n_exp > 256 || topk < 1 || topk > 8) return 1;
    rad_cuda_moe_route_and_group_256_k<<<dim3(1), dim3(256), 0, (cudaStream_t)s_v>>>(
        logits, d_itop, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        n_exp, topk, b, scale);
    return 0;
}
