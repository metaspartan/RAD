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
    memcpy(&dh_bits, bp, 2);
    float dw = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
    int32_t wq[8];
    memcpy(wq, bp + 2, 32);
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

template <int NT>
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
        float tsum = s_warp_sum32(valid ? expf(v - tmax) : 0.0f);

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
            tile_sum[(size_t)m * n_tiles + (size_t)tile] = tsum;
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

    __shared__ float sm_red[8];
    __shared__ int sm_hist[256];
    __shared__ int sm_cands[512];
    __shared__ float sm_exact[512];
    __shared__ int sm_cnt;
    __shared__ int sm_cut_bin;
    __shared__ float sm_gmax;
    __shared__ float sm_gsum;

    const float* tm_p = tile_max + (size_t)m * n_tiles;
    const float* ts_p = tile_sum + (size_t)m * n_tiles;
    float lmax = -1e30f;
    for (int ti = tid; ti < n_tiles; ti += 256) {
        lmax = fmaxf(lmax, tm_p[ti]);
    }
    lmax = q2u_warp_max32(lmax);
    if (lane == 0) sm_red[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm_red[lane] : -1e30f;
        v = q2u_warp_max32(v);
        if (lane == 0) sm_gmax = v;
    }
    __syncthreads();
    float gmax = sm_gmax;

    float lsum = 0.0f;
    for (int ti = tid; ti < n_tiles; ti += 256) {
        lsum += ts_p[ti] * expf(tm_p[ti] - gmax);
    }
    lsum = s_warp_sum32(lsum);
    if (lane == 0) sm_red[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm_red[lane] : 0.0f;
        v = s_warp_sum32(v);
        if (lane == 0) sm_gsum = v;
    }
    sm_hist[tid] = 0;
    if (tid == 0) sm_cnt = 0;
    __syncthreads();

    int n_cands_in = n_tiles * 2;
    const float* cs_p = cand_scores + (size_t)m * n_cands_in;
    const int* ci_p = cand_ids + (size_t)m * n_cands_in;
    for (int i = tid; i < n_cands_in; i += 256) {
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

    for (int i = tid; i < n_cands_in; i += 256) {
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
    for (int i = tid; i < n_cands_in; i += 256) {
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
    for (int ci = wid; ci < n_cand; ci += 8) {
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
            if (v > bval || (v == bval && rid < bid)) {
                bval = v;
                bid = rid;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bval, off, 32);
            int oi = __shfl_xor(bid, off, 32);
            if (ov > bval || (ov == bval && oi < bid)) {
                bval = ov;
                bid = oi;
            }
        }
        __shared__ int sm_wid[8];
        if (lane == 0) {
            sm_red[wid] = bval;
            sm_wid[wid] = bid;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_red[0];
            int fi = sm_wid[0];
            for (int w = 1; w < 8; ++w) {
                if (sm_red[w] > fv || (sm_red[w] == fv && sm_wid[w] < fi)) {
                    fv = sm_red[w];
                    fi = sm_wid[w];
                }
            }
            tok_out[m] = fi;
            if (conf_out) {
                float p = expf(fv - gmax) / fmaxf(sm_gsum, 1e-12f);
                conf_out[m] = p > 1.0f ? 1.0f : (p < 0.0f ? 0.0f : p);
            }
        }
        return;
    }

    if (tid == 0) {
        int eff_k = (top_k > 0 && top_k < n_cand) ? top_k : n_cand;
        if (eff_k > 64) eff_k = 64;
        float top_v[64];
        int top_i[64];
        for (int k = 0; k < eff_k; ++k) {
            top_v[k] = -1e30f;
            top_i[k] = -1;
        }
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
            float p = expf((top_v[k] - max_v) * inv_t);
            probs[k] = p;
            psum += p;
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
            float u = q2u_prng_u01(row_seed ^ ((uint64_t)(uint32_t)top_i[k] * 0xbf58476d1ce4e5b9ULL));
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
    int n;
    int k;
    int sub_cap;
    int sub_len;
};

struct RocmQ2uScratch {
    hipStream_t stream;
    float* cand_scores;
    int* cand_ids;
    float* tile_max;
    float* tile_sum;
    size_t cap_tiles;
};

static RocmQ2uCacheEntry g_q2u_cache[8] = {};
static int g_q2u_count = 0;
static RocmQ2uScratch g_q2u_sc = {};

static bool q2u_is_capturing(hipStream_t s) {
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(s, &st) == hipSuccess && st != hipStreamCaptureStatusNone;
}

static RocmQ2uScratch* q2u_ensure_scratch(hipStream_t s, size_t need_tiles) {
    if (need_tiles <= g_q2u_sc.cap_tiles && g_q2u_sc.cand_scores) return &g_q2u_sc;
    if (q2u_is_capturing(s)) return nullptr;
    if (g_q2u_sc.cand_scores) (void)hipFree(g_q2u_sc.cand_scores);
    if (g_q2u_sc.cand_ids) (void)hipFree(g_q2u_sc.cand_ids);
    if (g_q2u_sc.tile_max) (void)hipFree(g_q2u_sc.tile_max);
    if (g_q2u_sc.tile_sum) (void)hipFree(g_q2u_sc.tile_sum);
    g_q2u_sc = {nullptr, nullptr, nullptr, nullptr, nullptr, 0};
    if (hipMalloc(&g_q2u_sc.cand_scores, need_tiles * 2u * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.cand_ids, need_tiles * 2u * sizeof(int)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.tile_max, need_tiles * sizeof(float)) != hipSuccess) return nullptr;
    if (hipMalloc(&g_q2u_sc.tile_sum, need_tiles * sizeof(float)) != hipSuccess) return nullptr;
    g_q2u_sc.cap_tiles = need_tiles;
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
    (void)hipStreamSynchronize(s);
    int slot = g_q2u_count;
    if (slot < 8) {
        ++g_q2u_count;
    } else {
        slot = 0;
        if (g_q2u_cache[0].q2_full) (void)hipFree(g_q2u_cache[0].q2_full);
        if (g_q2u_cache[0].q2_sub) (void)hipFree(g_q2u_cache[0].q2_sub);
        if (g_q2u_cache[0].sub_ids_dev) (void)hipFree(g_q2u_cache[0].sub_ids_dev);
    }
    g_q2u_cache[slot] = {src, dst, nullptr, nullptr, n, k, 0, 0};
    return &g_q2u_cache[slot];
}

extern "C" void rad_rocm_q2u_lm_clear() {
    for (int i = 0; i < g_q2u_count; ++i) {
        if (g_q2u_cache[i].q2_full) (void)hipFree(g_q2u_cache[i].q2_full);
        if (g_q2u_cache[i].q2_sub) (void)hipFree(g_q2u_cache[i].q2_sub);
        if (g_q2u_cache[i].sub_ids_dev) (void)hipFree(g_q2u_cache[i].sub_ids_dev);
        g_q2u_cache[i] = {};
    }
    g_q2u_count = 0;
    if (g_q2u_sc.cand_scores) (void)hipFree(g_q2u_sc.cand_scores);
    if (g_q2u_sc.cand_ids) (void)hipFree(g_q2u_sc.cand_ids);
    if (g_q2u_sc.tile_max) (void)hipFree(g_q2u_sc.tile_max);
    if (g_q2u_sc.tile_sum) (void)hipFree(g_q2u_sc.tile_sum);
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
    return 0;
}

extern "C" int rad_llm_lm_head_screen_sample(
    hipStream_t s, const uint8_t* w_exact, int w_fmt, const void* xq, const float* x_f32,
    int n_vocab, int k_dim, int b, int use_subset, int n_sub,
    float softcap, float temp, int top_k, float top_p, float min_p, uint64_t seed,
    int* d_tok_out, float* d_conf_out)
{
    (void)x_f32;
    static int enabled = -1;
    if (enabled < 0) {
        const char* ev = getenv("RAD_SCREEN_LM_HEAD");
        enabled = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (!enabled || w_fmt != 8 || n_vocab < 65536 || (k_dim & 31) != 0 || b < 0 || b > 16) {
        return 1;
    }
    if (b == 0) {
        RocmQ2uCacheEntry* e = q2u_get_entry(s, w_exact, n_vocab, k_dim);
        if (!e || !e->q2_full) return 1;
        size_t full_tiles = (size_t)((n_vocab + 31) / 32);
        return q2u_ensure_scratch(s, (size_t)16u * full_tiles) ? 0 : 1;
    }
    if (!xq) return 1;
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
    size_t need_tiles = (size_t)16u * full_tiles;
    if ((size_t)b * (size_t)n_tiles > need_tiles) need_tiles = (size_t)b * (size_t)n_tiles;
    RocmQ2uScratch* sc = q2u_ensure_scratch(s, need_tiles);
    if (!sc) return 1;

    int nblk = k_dim >> 5;
    const q8_1_blk* xqb = reinterpret_cast<const q8_1_blk*>(xq);
    dim3 g(n_tiles, 1);
    dim3 th(256);
    switch (b) {
        case 1: rad_q2u_screen_topk_k<1><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 2: rad_q2u_screen_topk_k<2><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 3: rad_q2u_screen_topk_k<3><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 4: rad_q2u_screen_topk_k<4><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 5: rad_q2u_screen_topk_k<5><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 6: rad_q2u_screen_topk_k<6><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 7: rad_q2u_screen_topk_k<7><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 8: rad_q2u_screen_topk_k<8><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 9: rad_q2u_screen_topk_k<9><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 10: rad_q2u_screen_topk_k<10><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 11: rad_q2u_screen_topk_k<11><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 12: rad_q2u_screen_topk_k<12><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 13: rad_q2u_screen_topk_k<13><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 14: rad_q2u_screen_topk_k<14><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 15: rad_q2u_screen_topk_k<15><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        case 16: rad_q2u_screen_topk_k<16><<<g, th, 0, s>>>(w_use, xqb, sc->cand_scores, sc->cand_ids, sc->tile_max, sc->tile_sum, n_eff, nblk, n_tiles); break;
        default: return 1;
    }
    int target_m = (top_k == -16) ? 256 : ((temp > 1e-5f) ? ((top_k > 0 && top_k * 8 > 256) ? min(512, top_k * 8) : 256) : 128);
    rad_q2u_rescore_exact_k<<<dim3(b), dim3(256), 0, s>>>(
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
    if (!src || !dst || !path_host || n_embd <= 0 || (n_embd & 3) != 0 || n_cap <= 0 || n_tok <= 0 || n_tok > 64) return 1;
    HipCapPath64 p{};
    for (int i = 0; i < n_tok; ++i) p.idx[i] = path_host[i];
    int n4 = n_embd >> 2;
    hip_cap_gather_f32_k<<<dim3((n4 + 255) / 256, n_cap, n_tok), dim3(256), 0, (hipStream_t)s_v>>>(
        src, dst, p, cap_b, n_embd, n_cap, n_tok);
    return 0;
}

extern "C" int rad_llm_qk_norm_rope_kv_multi(
    void*, float*, float*, const float*, const float*, const float*,
    uint16_t* const*, uint16_t* const*, const int*, const int*, const int*,
    const int*, const int*, int, int, int, int, int, int, float, float, int, float, int) { return 1; }

extern "C" int rad_llm_gdn_recur_chain_multi_roll(
    void*, const float*, const float*, const float*, const float*, const int*, const int*,
    const float*, const float*, float*, const float*, const float*, const float*,
    const float*, const float*, const float*, float* const*, float* const*, const int*, const int*,
    float*, int, int, int, int, int, int, float) { return 1; }

extern "C" int rad_llm_bf16_suppress(int) { return 0; }
extern "C" int rad_llm_moe_iq_supported() { return 0; }
extern "C" int rad_llm_moe_iq_init_tables(const uint64_t*, const uint64_t*, const uint64_t*, const uint32_t*, const uint32_t*, const uint16_t*, const uint8_t*, const int8_t*) { return 1; }
extern "C" int rad_llm_moe_gu_act_iq(void*, const uint8_t*, const uint8_t*, const float*, const int*, void*, int, int, int, int, int, int, int) { return 1; }
extern "C" int rad_llm_moe_dn_iq(void*, const uint8_t*, const void*, const int*, const float*, float*, int, int, int, int, int) { return 1; }
extern "C" int rad_llm_moe_gu_act_grouped_iq(void*, const uint8_t*, const uint8_t*, const float*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int, int, int) { return 1; }
extern "C" int rad_llm_moe_dn_grouped_iq(void*, const uint8_t*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int, int) { return 1; }
