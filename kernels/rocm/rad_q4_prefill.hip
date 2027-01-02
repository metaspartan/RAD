#include "rad_wmma_common.cuh"
#include <stdlib.h>

static __device__ __forceinline__ void q4p_store_q8_1_warp(w_q8_1_blk* dst, float v, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(v * inv)));
    int32_t qsum = qi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor(qsum, off, 32);
    int q1 = __shfl_down(qi, 1, 32);
    int q2 = __shfl_down(qi, 2, 32);
    int q3 = __shfl_down(qi, 3, 32);
    int32_t p4 = w_p4i8_top((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    int32_t qword = __shfl(p4, (lane - 2) << 2, 32);
    if (lane < 10) {
        int32_t w = (lane == 0) ? __float_as_int(d) : ((lane == 1) ? qsum : qword);
        reinterpret_cast<int32_t*>(dst)[lane] = w;
    }
}

static w_q8_1_blk* g_rocm_moe_xq_g = nullptr;
static size_t g_rocm_moe_xq_g_cap = 0;

static w_q8_1_blk* rocm_ensure_moe_xq(hipStream_t s, int total_pairs, int nblk) {
    size_t need = (size_t)total_pairs * (size_t)nblk * sizeof(w_q8_1_blk);
    if (need > g_rocm_moe_xq_g_cap) {
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) return nullptr;
        if (g_rocm_moe_xq_g) (void)hipFree(g_rocm_moe_xq_g);
        size_t alloc = need < (32ULL * 1024ULL * 1024ULL) ? (32ULL * 1024ULL * 1024ULL) : need;
        if (hipMalloc(&g_rocm_moe_xq_g, alloc) != hipSuccess) {
            g_rocm_moe_xq_g = nullptr;
            g_rocm_moe_xq_g_cap = 0;
            return nullptr;
        }
        g_rocm_moe_xq_g_cap = alloc;
    }
    return g_rocm_moe_xq_g;
}

__global__ void rad_rocm_moe_gather_xq_k(
    const w_q8_1_blk* __restrict__ xq,
    const int* __restrict__ d_exp_pairs,
    w_q8_1_blk* __restrict__ xq_out,
    int nblk, int topk, int total_pairs)
{
    int idx = blockIdx.x;
    if (idx >= total_pairs) return;
    int tok = d_exp_pairs[idx] / topk;
    int n_i32 = nblk * 10;
    const int32_t* src = reinterpret_cast<const int32_t*>(xq + (size_t)tok * nblk);
    int32_t* dst = reinterpret_cast<int32_t*>(xq_out + (size_t)idx * nblk);
    for (int i = threadIdx.x; i < n_i32; i += blockDim.x) {
        dst[i] = src[i];
    }
}

static __device__ __forceinline__ int32_t q4p_s4_nib(uint32_t v) {
    return (int32_t)((v & 0x07070707u) | (((~v >> 3) & 0x01010101u) * 0xF8u));
}

__launch_bounds__(256, 3)
__global__ void rad_rocm_moe_gu_act_grouped_wmma_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const w_q8_1_blk* __restrict__ xq_g,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    w_q8_1_blk* __restrict__ act_q8,
    int n_ff, int k_dim, int topk, int act_kind, int is_gathered, int gz)
{
    int z_id = blockIdx.x % gz;
    int n_tile = blockIdx.x / gz;
    int ai = blockIdx.y;
    int row_base = n_tile * 64;
    if (row_base >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int is_up = warp >> 2;
    int m_off = (warp & 3) * 16;

    int nblk = k_dim >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg = w_gate_exps + (size_t)eid * ebytes;
    const uint8_t* wu = w_up_exps + (size_t)eid * ebytes;

    __shared__ union {
        struct {
            uint4 wg[4][64];
            uint4 wu[4][64];
            float dg[4][64];
            float du[4][64];
            int2 xq[4][4][64];
            float xd[4][64];
            int32_t xs[4][64];
        } k;
        struct {
            _Float16 g[64][64];
            _Float16 u[64][64];
        } o;
    } sm;
    __shared__ int sm_pair[64];
    __shared__ int sm_tok[64];

    int r_c = tid >> 2;
    int kb_c = tid & 3;
    int r_g = min(row_base + r_c, n_ff - 1);
    const uint4* gq_r = reinterpret_cast<const uint4*>(wg + (size_t)r_g * rbytes);
    const __half* gd_r = reinterpret_cast<const __half*>(wg + (size_t)r_g * rbytes + (size_t)nblk * 16u);
    const uint4* uq_r = reinterpret_cast<const uint4*>(wu + (size_t)r_g * rbytes);
    const __half* ud_r = reinterpret_cast<const __half*>(wu + (size_t)r_g * rbytes + (size_t)nblk * 16u);

    int z_cnt = gz;
    for (int cur = p0 + z_id * 64; cur < p1; cur += z_cnt * 64) {
        int cnt = min(64, p1 - cur);
        if (tid < 64) {
            int pr = (tid < cnt) ? d_exp_pairs[cur + tid] : d_exp_pairs[cur];
            sm_pair[tid] = pr;
            sm_tok[tid] = pr / topk;
        }
        __syncthreads();

        float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        int x_row = is_gathered ? (cur + r_c) : sm_tok[r_c];
        bool x_ok = (r_c < cnt);

        uint4 p_wg = make_uint4(0, 0, 0, 0), p_wu = make_uint4(0, 0, 0, 0);
        float p_dg = 0.0f, p_du = 0.0f;
        w_q8_1_blk p_xb;
        p_xb.d = 0.0f; p_xb.s = 0;

        auto prefetch_b = [&](int b0_v) {
            int bi = b0_v + kb_c;
            if (bi < nblk) {
                p_wg = gq_r[bi];
                p_dg = __half2float(gd_r[bi]);
                p_wu = uq_r[bi];
                p_du = __half2float(ud_r[bi]);
                if (x_ok) p_xb = xq_g[(size_t)x_row * nblk + bi];
            } else {
                p_wg = make_uint4(0, 0, 0, 0);
                p_dg = 0.0f;
                p_wu = make_uint4(0, 0, 0, 0);
                p_du = 0.0f;
                p_xb.d = 0.0f;
                p_xb.s = 0;
            }
        };
        auto commit_b = [&]() {
            sm.k.wg[kb_c][r_c] = p_wg;
            sm.k.dg[kb_c][r_c] = p_dg;
            sm.k.wu[kb_c][r_c] = p_wu;
            sm.k.du[kb_c][r_c] = p_du;
            if (x_ok) {
                sm.k.xq[kb_c][0][r_c] = make_int2(p_xb.q[0], p_xb.q[1]);
                sm.k.xq[kb_c][1][r_c] = make_int2(p_xb.q[2], p_xb.q[3]);
                sm.k.xq[kb_c][2][r_c] = make_int2(p_xb.q[4], p_xb.q[5]);
                sm.k.xq[kb_c][3][r_c] = make_int2(p_xb.q[6], p_xb.q[7]);
                sm.k.xd[kb_c][r_c] = p_xb.d;
                sm.k.xs[kb_c][r_c] = 8 * p_xb.s;
            }
        };

        prefetch_b(0);
        commit_b();
        __syncthreads();

        for (int b0 = 0; b0 < nblk; b0 += 4) {
            if (b0 + 4 < nblk) prefetch_b(b0 + 4);

#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                if (b0 + kb >= nblk) break;
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 qv = is_up ? sm.k.wu[kb][m_off + src_a] : sm.k.wg[kb][m_off + src_a];
                wmma_i4_v a_lo = {(int32_t)(qv.x & 0x0F0F0F0Fu), (int32_t)(qv.y & 0x0F0F0F0Fu), (int32_t)(qv.z & 0x0F0F0F0Fu), (int32_t)(qv.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((qv.x >> 4) & 0x0F0F0F0Fu), (int32_t)((qv.y >> 4) & 0x0F0F0F0Fu), (int32_t)((qv.z >> 4) & 0x0F0F0F0Fu), (int32_t)((qv.w >> 4) & 0x0F0F0F0Fu)};

                int2 x0l0 = sm.k.xq[kb][0][col], x0l1 = sm.k.xq[kb][1][col], x0h0 = sm.k.xq[kb][2][col], x0h1 = sm.k.xq[kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v c0 = {0, 0, 0, 0, 0, 0, 0, 0};
                c0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b0_lo, c0);
                c0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b0_hi, c0);

                wmma_i8_v c1 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 16) {
                    int2 x1l0 = sm.k.xq[kb][0][16 + col], x1l1 = sm.k.xq[kb][1][16 + col], x1h0 = sm.k.xq[kb][2][16 + col], x1h1 = sm.k.xq[kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    c1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b1_lo, c1);
                    c1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b1_hi, c1);
                }
                wmma_i8_v c2 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 32) {
                    int2 x2l0 = sm.k.xq[kb][0][32 + col], x2l1 = sm.k.xq[kb][1][32 + col], x2h0 = sm.k.xq[kb][2][32 + col], x2h1 = sm.k.xq[kb][3][32 + col];
                    wmma_i4_v b2_lo = {x2l0.x, x2l0.y, x2l1.x, x2l1.y};
                    wmma_i4_v b2_hi = {x2h0.x, x2h0.y, x2h1.x, x2h1.y};
                    c2 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b2_lo, c2);
                    c2 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b2_hi, c2);
                }
                wmma_i8_v c3 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 48) {
                    int2 x3l0 = sm.k.xq[kb][0][48 + col], x3l1 = sm.k.xq[kb][1][48 + col], x3h0 = sm.k.xq[kb][2][48 + col], x3h1 = sm.k.xq[kb][3][48 + col];
                    wmma_i4_v b3_lo = {x3l0.x, x3l0.y, x3l1.x, x3l1.y};
                    wmma_i4_v b3_hi = {x3h0.x, x3h0.y, x3h1.x, x3h1.y};
                    c3 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b3_lo, c3);
                    c3 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b3_hi, c3);
                }
#else
                uint4 qv = is_up ? sm.k.wu[kb][m_off + col] : sm.k.wg[kb][m_off + col];
                uint32_t w0 = half ? qv.z : qv.x;
                uint32_t w1 = half ? qv.w : qv.y;
                wmma_i2_v a_lo = {q4p_s4_nib(w0), q4p_s4_nib(w1)};
                wmma_i2_v a_hi = {q4p_s4_nib(w0 >> 4), q4p_s4_nib(w1 >> 4)};

                int2 x0l = sm.k.xq[kb][half][col];
                int2 x0h = sm.k.xq[kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v c0 = {0, 0, 0, 0, 0, 0, 0, 0};
                c0 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b0_lo, c0, false);
                c0 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b0_hi, c0, false);

                wmma_i8_v c1 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 16) {
                    int2 x1l = sm.k.xq[kb][half][16 + col];
                    int2 x1h = sm.k.xq[kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    c1 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b1_lo, c1, false);
                    c1 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b1_hi, c1, false);
                }
                wmma_i8_v c2 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 32) {
                    int2 x2l = sm.k.xq[kb][half][32 + col];
                    int2 x2h = sm.k.xq[kb][2 + half][32 + col];
                    wmma_i2_v b2_lo = {x2l.x, x2l.y};
                    wmma_i2_v b2_hi = {x2h.x, x2h.y};
                    c2 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b2_lo, c2, false);
                    c2 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b2_hi, c2, false);
                }
                wmma_i8_v c3 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 48) {
                    int2 x3l = sm.k.xq[kb][half][48 + col];
                    int2 x3h = sm.k.xq[kb][2 + half][48 + col];
                    wmma_i2_v b3_lo = {x3l.x, x3l.y};
                    wmma_i2_v b3_hi = {x3h.x, x3h.y};
                    c3 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b3_lo, c3, false);
                    c3 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b3_hi, c3, false);
                }
#endif

                float xd0 = sm.k.xd[kb][col];
                const float* dp = is_up ? sm.k.du[kb] : sm.k.dg[kb];
                float d_row[8];
#if RAD_ROCM_IS_GFX11
                int32_t xs0 = sm.k.xs[kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d_row[i] = dp[m_off + half * 8 + i];
                    acc0[i] = fmaf(d_row[i] * xd0, (float)(c0[i] - xs0), acc0[i]);
                }
                if (cnt > 16) {
                    float xd1 = sm.k.xd[kb][16 + col];
                    int32_t xs1 = sm.k.xs[kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc1[i] = fmaf(d_row[i] * xd1, (float)(c1[i] - xs1), acc1[i]);
                    }
                }
                if (cnt > 32) {
                    float xd2 = sm.k.xd[kb][32 + col];
                    int32_t xs2 = sm.k.xs[kb][32 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc2[i] = fmaf(d_row[i] * xd2, (float)(c2[i] - xs2), acc2[i]);
                    }
                }
                if (cnt > 48) {
                    float xd3 = sm.k.xd[kb][48 + col];
                    int32_t xs3 = sm.k.xs[kb][48 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc3[i] = fmaf(d_row[i] * xd3, (float)(c3[i] - xs3), acc3[i]);
                    }
                }
#else
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d_row[i] = dp[m_off + half * 8 + i];
                    acc0[i] = fmaf(d_row[i] * xd0, (float)c0[i], acc0[i]);
                }
                if (cnt > 16) {
                    float xd1 = sm.k.xd[kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc1[i] = fmaf(d_row[i] * xd1, (float)c1[i], acc1[i]);
                    }
                }
                if (cnt > 32) {
                    float xd2 = sm.k.xd[kb][32 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc2[i] = fmaf(d_row[i] * xd2, (float)c2[i], acc2[i]);
                    }
                }
                if (cnt > 48) {
                    float xd3 = sm.k.xd[kb][48 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc3[i] = fmaf(d_row[i] * xd3, (float)c3[i], acc3[i]);
                    }
                }
#endif
            }
            if (b0 + 4 < nblk) {
                __syncthreads();
                commit_b();
                __syncthreads();
            }
        }
        __syncthreads();

        _Float16 (*sm_dst)[64] = is_up ? sm.o.u : sm.o.g;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = m_off + half * 8 + i;
            if (col < cnt) sm_dst[col][r] = (_Float16)acc0[i];
            if (16 + col < cnt) sm_dst[16 + col][r] = (_Float16)acc1[i];
            if (32 + col < cnt) sm_dst[32 + col][r] = (_Float16)acc2[i];
            if (48 + col < cnt) sm_dst[48 + col][r] = (_Float16)acc3[i];
        }
        __syncthreads();

        for (int m = warp; m < cnt; m += 8) {
            int pr = sm_pair[m];
            for (int sub = 0; sub < 2; ++sub) {
                int c_off = sub * 32 + lane;
                float g = (float)sm.o.g[m][c_off];
                float u = (float)sm.o.u[m][c_off];
                float act = (act_kind == 1)
                    ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + __expf(-g)));
                float y = (row_base + c_off < n_ff) ? (act * u) : 0.0f;
                if (n_tile * 2 + sub < ff_nblk) {
                    q4p_store_q8_1_warp(act_q8 + (size_t)pr * ff_nblk + (n_tile * 2 + sub), y, lane);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void rad_rocm_moe_dn_grouped_wmma_k(
    const uint8_t* __restrict__ w_down_exps,
    const w_q8_1_blk* __restrict__ act_q8,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    int n_embd, int n_ff, int gz)
{
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int z_id = blockIdx.x % gz;
    int row_base = (blockIdx.x / gz) * 64;
    if (row_base >= n_embd) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int m_off = warp * 16;

    int nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_embd * rbytes;
    const uint8_t* wd = w_down_exps + (size_t)eid * ebytes;

    __shared__ uint4 sm_w[2][64];
    __shared__ float sm_d[2][64];
    __shared__ int2 sm_xq[2][4][64];
    __shared__ float sm_xd[2][64];
    __shared__ int32_t sm_xs[2][64];
    __shared__ int sm_pair[64];
    __shared__ float sm_wt[64];

    int r_w = tid >> 1;
    int kb_w = tid & 1;
    int r_g = min(row_base + r_w, n_embd - 1);
    const uint4* wq_r = reinterpret_cast<const uint4*>(wd + (size_t)r_g * rbytes);
    const __half* wd_r = reinterpret_cast<const __half*>(wd + (size_t)r_g * rbytes + (size_t)nblk * 16u);
    int t_c = tid >> 1;
    int kb_x = tid & 1;

    int z_cnt = gz;
    for (int cur = p0 + z_id * 64; cur < p1; cur += z_cnt * 64) {
        int cnt = min(64, p1 - cur);
        if (tid < 64) {
            int pr = (tid < cnt) ? d_exp_pairs[cur + tid] : d_exp_pairs[cur];
            sm_pair[tid] = pr;
            sm_wt[tid] = (tid < cnt) ? d_wtop[pr] : 0.0f;
        }
        __syncthreads();

        float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        int pr_c = sm_pair[t_c];
        bool x_ok = (t_c < cnt);
        uint4 p_w = make_uint4(0, 0, 0, 0);
        float p_d = 0.0f;
        w_q8_1_blk p_xb;
        p_xb.d = 0.0f; p_xb.s = 0;

        auto prefetch_dn = [&](int b0_v) {
            int bi = b0_v + kb_w;
            if (bi < nblk) {
                p_w = wq_r[bi];
                p_d = __half2float(wd_r[bi]);
                if (x_ok) p_xb = act_q8[(size_t)pr_c * nblk + bi];
            } else {
                p_w = make_uint4(0, 0, 0, 0);
                p_d = 0.0f;
                p_xb.d = 0.0f;
                p_xb.s = 0;
            }
        };
        auto commit_dn = [&]() {
            sm_w[kb_w][r_w] = p_w;
            sm_d[kb_w][r_w] = p_d;
            if (x_ok) {
                sm_xq[kb_x][0][t_c] = make_int2(p_xb.q[0], p_xb.q[1]);
                sm_xq[kb_x][1][t_c] = make_int2(p_xb.q[2], p_xb.q[3]);
                sm_xq[kb_x][2][t_c] = make_int2(p_xb.q[4], p_xb.q[5]);
                sm_xq[kb_x][3][t_c] = make_int2(p_xb.q[6], p_xb.q[7]);
                sm_xd[kb_x][t_c] = p_xb.d;
                sm_xs[kb_x][t_c] = 8 * p_xb.s;
            }
        };

        prefetch_dn(0);
        commit_dn();
        __syncthreads();

        for (int b0 = 0; b0 < nblk; b0 += 2) {
            if (b0 + 2 < nblk) prefetch_dn(b0 + 2);

#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                if (b0 + kb >= nblk) break;
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 qv = sm_w[kb][m_off + src_a];
                wmma_i4_v a_lo = {(int32_t)(qv.x & 0x0F0F0F0Fu), (int32_t)(qv.y & 0x0F0F0F0Fu), (int32_t)(qv.z & 0x0F0F0F0Fu), (int32_t)(qv.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((qv.x >> 4) & 0x0F0F0F0Fu), (int32_t)((qv.y >> 4) & 0x0F0F0F0Fu), (int32_t)((qv.z >> 4) & 0x0F0F0F0Fu), (int32_t)((qv.w >> 4) & 0x0F0F0F0Fu)};

                int2 x0l0 = sm_xq[kb][0][col], x0l1 = sm_xq[kb][1][col], x0h0 = sm_xq[kb][2][col], x0h1 = sm_xq[kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v c0 = {0, 0, 0, 0, 0, 0, 0, 0};
                c0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b0_lo, c0);
                c0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b0_hi, c0);

                wmma_i8_v c1 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 16) {
                    int2 x1l0 = sm_xq[kb][0][16 + col], x1l1 = sm_xq[kb][1][16 + col], x1h0 = sm_xq[kb][2][16 + col], x1h1 = sm_xq[kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    c1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b1_lo, c1);
                    c1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b1_hi, c1);
                }
                wmma_i8_v c2 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 32) {
                    int2 x2l0 = sm_xq[kb][0][32 + col], x2l1 = sm_xq[kb][1][32 + col], x2h0 = sm_xq[kb][2][32 + col], x2h1 = sm_xq[kb][3][32 + col];
                    wmma_i4_v b2_lo = {x2l0.x, x2l0.y, x2l1.x, x2l1.y};
                    wmma_i4_v b2_hi = {x2h0.x, x2h0.y, x2h1.x, x2h1.y};
                    c2 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b2_lo, c2);
                    c2 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b2_hi, c2);
                }
                wmma_i8_v c3 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 48) {
                    int2 x3l0 = sm_xq[kb][0][48 + col], x3l1 = sm_xq[kb][1][48 + col], x3h0 = sm_xq[kb][2][48 + col], x3h1 = sm_xq[kb][3][48 + col];
                    wmma_i4_v b3_lo = {x3l0.x, x3l0.y, x3l1.x, x3l1.y};
                    wmma_i4_v b3_hi = {x3h0.x, x3h0.y, x3h1.x, x3h1.y};
                    c3 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b3_lo, c3);
                    c3 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b3_hi, c3);
                }
#else
                uint4 qv = sm_w[kb][m_off + col];
                uint32_t w0 = half ? qv.z : qv.x;
                uint32_t w1 = half ? qv.w : qv.y;
                wmma_i2_v a_lo = {q4p_s4_nib(w0), q4p_s4_nib(w1)};
                wmma_i2_v a_hi = {q4p_s4_nib(w0 >> 4), q4p_s4_nib(w1 >> 4)};

                int2 x0l = sm_xq[kb][half][col];
                int2 x0h = sm_xq[kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v c0 = {0, 0, 0, 0, 0, 0, 0, 0};
                c0 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b0_lo, c0, false);
                c0 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b0_hi, c0, false);

                wmma_i8_v c1 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 16) {
                    int2 x1l = sm_xq[kb][half][16 + col];
                    int2 x1h = sm_xq[kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    c1 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b1_lo, c1, false);
                    c1 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b1_hi, c1, false);
                }
                wmma_i8_v c2 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 32) {
                    int2 x2l = sm_xq[kb][half][32 + col];
                    int2 x2h = sm_xq[kb][2 + half][32 + col];
                    wmma_i2_v b2_lo = {x2l.x, x2l.y};
                    wmma_i2_v b2_hi = {x2h.x, x2h.y};
                    c2 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b2_lo, c2, false);
                    c2 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b2_hi, c2, false);
                }
                wmma_i8_v c3 = {0, 0, 0, 0, 0, 0, 0, 0};
                if (cnt > 48) {
                    int2 x3l = sm_xq[kb][half][48 + col];
                    int2 x3h = sm_xq[kb][2 + half][48 + col];
                    wmma_i2_v b3_lo = {x3l.x, x3l.y};
                    wmma_i2_v b3_hi = {x3h.x, x3h.y};
                    c3 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b3_lo, c3, false);
                    c3 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b3_hi, c3, false);
                }
#endif

                float xd0 = sm_xd[kb][col];
                float d_row[8];
#if RAD_ROCM_IS_GFX11
                int32_t xs0 = sm_xs[kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d_row[i] = sm_d[kb][m_off + half * 8 + i];
                    acc0[i] = fmaf(d_row[i] * xd0, (float)(c0[i] - xs0), acc0[i]);
                }
                if (cnt > 16) {
                    float xd1 = sm_xd[kb][16 + col];
                    int32_t xs1 = sm_xs[kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc1[i] = fmaf(d_row[i] * xd1, (float)(c1[i] - xs1), acc1[i]);
                    }
                }
                if (cnt > 32) {
                    float xd2 = sm_xd[kb][32 + col];
                    int32_t xs2 = sm_xs[kb][32 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc2[i] = fmaf(d_row[i] * xd2, (float)(c2[i] - xs2), acc2[i]);
                    }
                }
                if (cnt > 48) {
                    float xd3 = sm_xd[kb][48 + col];
                    int32_t xs3 = sm_xs[kb][48 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc3[i] = fmaf(d_row[i] * xd3, (float)(c3[i] - xs3), acc3[i]);
                    }
                }
#else
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d_row[i] = sm_d[kb][m_off + half * 8 + i];
                    acc0[i] = fmaf(d_row[i] * xd0, (float)c0[i], acc0[i]);
                }
                if (cnt > 16) {
                    float xd1 = sm_xd[kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc1[i] = fmaf(d_row[i] * xd1, (float)c1[i], acc1[i]);
                    }
                }
                if (cnt > 32) {
                    float xd2 = sm_xd[kb][32 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc2[i] = fmaf(d_row[i] * xd2, (float)c2[i], acc2[i]);
                    }
                }
                if (cnt > 48) {
                    float xd3 = sm_xd[kb][48 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc3[i] = fmaf(d_row[i] * xd3, (float)c3[i], acc3[i]);
                    }
                }
#endif
            }
            if (b0 + 2 < nblk) {
                __syncthreads();
                commit_dn();
                __syncthreads();
            }
        }

        int r_out = row_base + m_off + half * 8;
        auto store_slot = [&](int slot_idx, const float acc[8]) {
            if (slot_idx >= cnt) return;
            int pr = sm_pair[slot_idx];
            float wt = sm_wt[slot_idx];
            size_t ob = (size_t)pr * n_embd + (size_t)r_out;
            if (((n_embd & 7) == 0) && r_out + 8 <= n_embd) {
                __half2 p0 = __halves2half2(__float2half(wt * acc[0]), __float2half(wt * acc[1]));
                __half2 p1 = __halves2half2(__float2half(wt * acc[2]), __float2half(wt * acc[3]));
                __half2 p2 = __halves2half2(__float2half(wt * acc[4]), __float2half(wt * acc[5]));
                __half2 p3 = __halves2half2(__float2half(wt * acc[6]), __float2half(wt * acc[7]));
                uint4 pk = make_uint4(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1), *reinterpret_cast<uint32_t*>(&p2), *reinterpret_cast<uint32_t*>(&p3));
                *reinterpret_cast<uint4*>(slots_f16 + ob) = pk;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (r_out + i < n_embd) slots_f16[ob + i] = __float2half(wt * acc[i]);
                }
            }
        };
        store_slot(col, acc0);
        store_slot(16 + col, acc1);
        store_slot(32 + col, acc2);
        store_slot(48 + col, acc3);
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2) void rad_rocm_moe_dn_grouped_slots256_k(
    const uint8_t* __restrict__ w_down_exps,
    const w_q8_1_blk* __restrict__ act_q8,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    int n_embd, int n_ff)
{
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    int tot = p1 - p0;
    if (tot <= 0) return;
    int row_base = blockIdx.x * 64;
    if (row_base >= n_embd) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_embd * rbytes;
    const uint8_t* we = w_down_exps + (size_t)eid * ebytes;
    __shared__ __half sm_out[16][64];
    if (tot == 1) {
        int half_id = lane >> 4;
        int hl = lane & 15;
        int hwid = wid * 2 + half_id;
        int pr0 = d_exp_pairs[p0];
        float w0 = d_wtop[pr0];
        w_q8_1_blk xb = {};
        if (hl < nblk) xb = act_q8[(size_t)pr0 * nblk + hl];
        int32_t x8 = 8 * xb.s;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int r_local = hwid + k * 16;
            int row = row_base + r_local;
            float acc = 0.0f;
            if (row < n_embd && hl < nblk) {
                const uint8_t* wr = we + (size_t)row * rbytes;
                uint4 wv = reinterpret_cast<const uint4*>(wr)[hl];
                float wdv = __half2float(reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u)[hl]);
                int32_t s0 = 0, s1 = 0;
                s0 = rad_sudot4(false, (int32_t)(wv.x & 0x0F0F0F0Fu), true, xb.q[0], s0, false);
                s1 = rad_sudot4(false, (int32_t)(wv.y & 0x0F0F0F0Fu), true, xb.q[1], s1, false);
                s0 = rad_sudot4(false, (int32_t)(wv.z & 0x0F0F0F0Fu), true, xb.q[2], s0, false);
                s1 = rad_sudot4(false, (int32_t)(wv.w & 0x0F0F0F0Fu), true, xb.q[3], s1, false);
                s0 = rad_sudot4(false, (int32_t)((wv.x >> 4) & 0x0F0F0F0Fu), true, xb.q[4], s0, false);
                s1 = rad_sudot4(false, (int32_t)((wv.y >> 4) & 0x0F0F0F0Fu), true, xb.q[5], s1, false);
                s0 = rad_sudot4(false, (int32_t)((wv.z >> 4) & 0x0F0F0F0Fu), true, xb.q[6], s0, false);
                s1 = rad_sudot4(false, (int32_t)((wv.w >> 4) & 0x0F0F0F0Fu), true, xb.q[7], s1, false);
                acc = wdv * xb.d * (float)((s0 + s1) - x8);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
            if (hl == 0) sm_out[0][r_local] = __float2half(w0 * acc);
        }
        __syncthreads();
        if (tid < 16) {
            int c0 = row_base + tid * 4;
            if (c0 + 3 < n_embd) {
                *reinterpret_cast<uint2*>(slots_f16 + (size_t)pr0 * n_embd + c0) = *reinterpret_cast<const uint2*>(&sm_out[0][tid * 4]);
            } else {
                for (int i = 0; i < 4; ++i) {
                    if (c0 + i < n_embd) slots_f16[(size_t)pr0 * n_embd + c0 + i] = sm_out[0][tid * 4 + i];
                }
            }
        }
        return;
    }
    if (tot == 2) {
        int half_id = lane >> 4;
        int hl = lane & 15;
        int hwid = wid * 2 + half_id;
        int pr0 = d_exp_pairs[p0], pr1 = d_exp_pairs[p0 + 1];
        float w0 = d_wtop[pr0], w1 = d_wtop[pr1];
        w_q8_1_blk xb0 = {}, xb1 = {};
        if (hl < nblk) {
            xb0 = act_q8[(size_t)pr0 * nblk + hl];
            xb1 = act_q8[(size_t)pr1 * nblk + hl];
        }
        int32_t x8_0 = 8 * xb0.s, x8_1 = 8 * xb1.s;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int r_local = hwid + k * 16;
            int row = row_base + r_local;
            float acc0 = 0.0f, acc1 = 0.0f;
            if (row < n_embd && hl < nblk) {
                const uint8_t* wr = we + (size_t)row * rbytes;
                uint4 wv = reinterpret_cast<const uint4*>(wr)[hl];
                float wdv = __half2float(reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u)[hl]);
                int32_t wl0 = (int32_t)(wv.x & 0x0F0F0F0Fu), wl1 = (int32_t)(wv.y & 0x0F0F0F0Fu);
                int32_t wl2 = (int32_t)(wv.z & 0x0F0F0F0Fu), wl3 = (int32_t)(wv.w & 0x0F0F0F0Fu);
                int32_t wh0 = (int32_t)((wv.x >> 4) & 0x0F0F0F0Fu), wh1 = (int32_t)((wv.y >> 4) & 0x0F0F0F0Fu);
                int32_t wh2 = (int32_t)((wv.z >> 4) & 0x0F0F0F0Fu), wh3 = (int32_t)((wv.w >> 4) & 0x0F0F0F0Fu);
                int32_t s0 = 0, s1 = 0, t0 = 0, t1 = 0;
                s0 = rad_sudot4(false, wl0, true, xb0.q[0], s0, false); t0 = rad_sudot4(false, wl0, true, xb1.q[0], t0, false);
                s1 = rad_sudot4(false, wl1, true, xb0.q[1], s1, false); t1 = rad_sudot4(false, wl1, true, xb1.q[1], t1, false);
                s0 = rad_sudot4(false, wl2, true, xb0.q[2], s0, false); t0 = rad_sudot4(false, wl2, true, xb1.q[2], t0, false);
                s1 = rad_sudot4(false, wl3, true, xb0.q[3], s1, false); t1 = rad_sudot4(false, wl3, true, xb1.q[3], t1, false);
                s0 = rad_sudot4(false, wh0, true, xb0.q[4], s0, false); t0 = rad_sudot4(false, wh0, true, xb1.q[4], t0, false);
                s1 = rad_sudot4(false, wh1, true, xb0.q[5], s1, false); t1 = rad_sudot4(false, wh1, true, xb1.q[5], t1, false);
                s0 = rad_sudot4(false, wh2, true, xb0.q[6], s0, false); t0 = rad_sudot4(false, wh2, true, xb1.q[6], t0, false);
                s1 = rad_sudot4(false, wh3, true, xb0.q[7], s1, false); t1 = rad_sudot4(false, wh3, true, xb1.q[7], t1, false);
                acc0 = wdv * xb0.d * (float)((s0 + s1) - x8_0);
                acc1 = wdv * xb1.d * (float)((t0 + t1) - x8_1);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                acc0 += __shfl_xor(acc0, off, 32);
                acc1 += __shfl_xor(acc1, off, 32);
            }
            if (hl == 0) {
                sm_out[0][r_local] = __float2half(w0 * acc0);
                sm_out[1][r_local] = __float2half(w1 * acc1);
            }
        }
        __syncthreads();
        if (tid < 32) {
            int tk = tid >> 4;
            int j4 = tid & 15;
            int pr = (tk == 0) ? pr0 : pr1;
            int c0 = row_base + j4 * 4;
            if (c0 + 3 < n_embd) {
                *reinterpret_cast<uint2*>(slots_f16 + (size_t)pr * n_embd + c0) = *reinterpret_cast<const uint2*>(&sm_out[tk][j4 * 4]);
            } else {
                for (int i = 0; i < 4; ++i) {
                    if (c0 + i < n_embd) slots_f16[(size_t)pr * n_embd + c0 + i] = sm_out[tk][j4 * 4 + i];
                }
            }
        }
        return;
    }
    if (tot >= 3 && tot <= 4 && nblk <= 16) {
        int half_id = lane >> 4;
        int hl = lane & 15;
        int hwid = wid * 2 + half_id;
        int pr0 = d_exp_pairs[p0], pr1 = d_exp_pairs[p0 + 1], pr2 = d_exp_pairs[p0 + 2];
        int pr3 = (tot == 4) ? d_exp_pairs[p0 + 3] : pr2;
        float w0 = d_wtop[pr0], w1 = d_wtop[pr1], w2 = d_wtop[pr2], w3 = (tot == 4) ? d_wtop[pr3] : 0.0f;
        w_q8_1_blk xb0 = {}, xb1 = {}, xb2 = {}, xb3 = {};
        if (hl < nblk) {
            xb0 = act_q8[(size_t)pr0 * nblk + hl];
            xb1 = act_q8[(size_t)pr1 * nblk + hl];
            xb2 = act_q8[(size_t)pr2 * nblk + hl];
            if (tot == 4) xb3 = act_q8[(size_t)pr3 * nblk + hl];
        }
        int32_t x8_0 = 8 * xb0.s, x8_1 = 8 * xb1.s, x8_2 = 8 * xb2.s, x8_3 = 8 * xb3.s;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int r_local = hwid + k * 16;
            int row = row_base + r_local;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (row < n_embd && hl < nblk) {
                const uint8_t* wr = we + (size_t)row * rbytes;
                uint4 wv = reinterpret_cast<const uint4*>(wr)[hl];
                float wdv = __half2float(reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u)[hl]);
                int32_t wl0 = (int32_t)(wv.x & 0x0F0F0F0Fu), wl1 = (int32_t)(wv.y & 0x0F0F0F0Fu);
                int32_t wl2 = (int32_t)(wv.z & 0x0F0F0F0Fu), wl3 = (int32_t)(wv.w & 0x0F0F0F0Fu);
                int32_t wh0 = (int32_t)((wv.x >> 4) & 0x0F0F0F0Fu), wh1 = (int32_t)((wv.y >> 4) & 0x0F0F0F0Fu);
                int32_t wh2 = (int32_t)((wv.z >> 4) & 0x0F0F0F0Fu), wh3 = (int32_t)((wv.w >> 4) & 0x0F0F0F0Fu);
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                s0 = rad_sudot4(false, wl0, true, xb0.q[0], s0, false);
                s1 = rad_sudot4(false, wl0, true, xb1.q[0], s1, false);
                s2 = rad_sudot4(false, wl0, true, xb2.q[0], s2, false);
                if (tot == 4) s3 = rad_sudot4(false, wl0, true, xb3.q[0], s3, false);
                s0 = rad_sudot4(false, wl1, true, xb0.q[1], s0, false);
                s1 = rad_sudot4(false, wl1, true, xb1.q[1], s1, false);
                s2 = rad_sudot4(false, wl1, true, xb2.q[1], s2, false);
                if (tot == 4) s3 = rad_sudot4(false, wl1, true, xb3.q[1], s3, false);
                s0 = rad_sudot4(false, wl2, true, xb0.q[2], s0, false);
                s1 = rad_sudot4(false, wl2, true, xb1.q[2], s1, false);
                s2 = rad_sudot4(false, wl2, true, xb2.q[2], s2, false);
                if (tot == 4) s3 = rad_sudot4(false, wl2, true, xb3.q[2], s3, false);
                s0 = rad_sudot4(false, wl3, true, xb0.q[3], s0, false);
                s1 = rad_sudot4(false, wl3, true, xb1.q[3], s1, false);
                s2 = rad_sudot4(false, wl3, true, xb2.q[3], s2, false);
                if (tot == 4) s3 = rad_sudot4(false, wl3, true, xb3.q[3], s3, false);
                s0 = rad_sudot4(false, wh0, true, xb0.q[4], s0, false);
                s1 = rad_sudot4(false, wh0, true, xb1.q[4], s1, false);
                s2 = rad_sudot4(false, wh0, true, xb2.q[4], s2, false);
                if (tot == 4) s3 = rad_sudot4(false, wh0, true, xb3.q[4], s3, false);
                s0 = rad_sudot4(false, wh1, true, xb0.q[5], s0, false);
                s1 = rad_sudot4(false, wh1, true, xb1.q[5], s1, false);
                s2 = rad_sudot4(false, wh1, true, xb2.q[5], s2, false);
                if (tot == 4) s3 = rad_sudot4(false, wh1, true, xb3.q[5], s3, false);
                s0 = rad_sudot4(false, wh2, true, xb0.q[6], s0, false);
                s1 = rad_sudot4(false, wh2, true, xb1.q[6], s1, false);
                s2 = rad_sudot4(false, wh2, true, xb2.q[6], s2, false);
                if (tot == 4) s3 = rad_sudot4(false, wh2, true, xb3.q[6], s3, false);
                s0 = rad_sudot4(false, wh3, true, xb0.q[7], s0, false);
                s1 = rad_sudot4(false, wh3, true, xb1.q[7], s1, false);
                s2 = rad_sudot4(false, wh3, true, xb2.q[7], s2, false);
                if (tot == 4) s3 = rad_sudot4(false, wh3, true, xb3.q[7], s3, false);
                acc0 = wdv * xb0.d * (float)(s0 - x8_0);
                acc1 = wdv * xb1.d * (float)(s1 - x8_1);
                acc2 = wdv * xb2.d * (float)(s2 - x8_2);
                if (tot == 4) acc3 = wdv * xb3.d * (float)(s3 - x8_3);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                acc0 += __shfl_xor(acc0, off, 32);
                acc1 += __shfl_xor(acc1, off, 32);
                acc2 += __shfl_xor(acc2, off, 32);
                if (tot == 4) acc3 += __shfl_xor(acc3, off, 32);
            }
            if (hl == 0) {
                sm_out[0][r_local] = __float2half(w0 * acc0);
                sm_out[1][r_local] = __float2half(w1 * acc1);
                sm_out[2][r_local] = __float2half(w2 * acc2);
                if (tot == 4) sm_out[3][r_local] = __float2half(w3 * acc3);
            }
        }
        __syncthreads();
        if (tid < tot * 16) {
            int tk = tid >> 4;
            int j4 = tid & 15;
            int pr = (tk == 0) ? pr0 : ((tk == 1) ? pr1 : ((tk == 2) ? pr2 : pr3));
            int c0 = row_base + j4 * 4;
            if (c0 + 3 < n_embd) {
                *reinterpret_cast<uint2*>(slots_f16 + (size_t)pr * n_embd + c0) = *reinterpret_cast<const uint2*>(&sm_out[tk][j4 * 4]);
            } else {
                for (int i = 0; i < 4; ++i) {
                    if (c0 + i < n_embd) slots_f16[(size_t)pr * n_embd + c0 + i] = sm_out[tk][j4 * 4 + i];
                }
            }
        }
        return;
    }
    __shared__ union {
        struct {
            uint4 wq[2][4][64];
            float dw[2][4][64];
            int2 xq[2][4][4][16];
            float xd[2][4][16];
            int32_t xs[2][4][16];
        } k;
        float red[16][64];
    } sm;
    __shared__ int sm_pr[16];
    __shared__ float sm_w[16];
    int col = lane & 15;
    int half = lane >> 4;
    int r_loc = tid >> 2;
    int kb_load = tid & 3;
    int r_g = min(row_base + r_loc, n_embd - 1);
    const uint8_t* wr = we + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    int wk = wid >> 2;
    int wm = wid & 3;
    int m0 = wm * 16;
    bool load_x = (r_loc < 16);
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < cnt) {
            int pr = d_exp_pairs[cur + tid];
            sm_pr[tid] = pr;
            sm_w[tid] = d_wtop[pr];
        }
        __syncthreads();
        int t_pr = (load_x && r_loc < cnt) ? sm_pr[r_loc] : sm_pr[0];
        const w_q8_1_blk* xr = act_q8 + (size_t)t_pr * nblk;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint4 pw = make_uint4(0, 0, 0, 0);
        float pd = 0.0f;
        w_q8_1_blk pxb = {};
        auto prefetch_g = [&](int b0) {
            int b = b0 + kb_load;
            if (b < nblk) {
                pw = qr[b];
                pd = __half2float(dr[b]);
                if (load_x) pxb = xr[b];
            } else {
                pw = make_uint4(0, 0, 0, 0);
                pd = 0.0f;
                if (load_x) { pxb.d = 0.0f; pxb.s = 0; }
            }
        };
        auto commit_lds = [&](int buf) {
            sm.k.wq[buf][kb_load][r_loc] = pw;
            sm.k.dw[buf][kb_load][r_loc] = pd;
            if (load_x) {
                sm.k.xq[buf][kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
                sm.k.xq[buf][kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
                sm.k.xq[buf][kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
                sm.k.xq[buf][kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
                sm.k.xd[buf][kb_load][r_loc] = pxb.d;
                sm.k.xs[buf][kb_load][r_loc] = 8 * pxb.s;
            }
        };
        if (nblk > 0) {
            prefetch_g(0);
            commit_lds(0);
            __syncthreads();
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 4, ++step) {
                int cb = step & 1;
                int nb = cb ^ 1;
                if (b0 + 4 < nblk) prefetch_g(b0 + 4);
#pragma unroll
                for (int kbi = 0; kbi < 2; ++kbi) {
                    int kb = wk * 2 + kbi;
#if RAD_ROCM_IS_GFX11
                    int src_a = rad_gfx11_src_a(col);
                    uint4 q4 = sm.k.wq[cb][kb][m0 + src_a];
                    wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                    wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                    int2 xl0 = sm.k.xq[cb][kb][0][col], xl1 = sm.k.xq[cb][kb][1][col];
                    int2 xh0 = sm.k.xq[cb][kb][2][col], xh1 = sm.k.xq[cb][kb][3][col];
                    wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                    wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                    wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                    cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                    float xd0 = sm.k.xd[cb][kb][col];
                    int32_t xs0 = sm.k.xs[cb][kb][col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm.k.dw[cb][kb][m0 + half * 8 + i];
                        acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                    }
#else
                    uint4 q4 = sm.k.wq[cb][kb][m0 + col];
                    uint32_t w0 = half ? q4.z : q4.x;
                    uint32_t w1 = half ? q4.w : q4.y;
                    wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                    wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                    int2 xl = sm.k.xq[cb][kb][half][col];
                    int2 xh = sm.k.xq[cb][kb][2 + half][col];
                    wmma_i2_v b_lo = {xl.x, xl.y};
                    wmma_i2_v b_hi = {xh.x, xh.y};
                    wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                    cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                    float xd0 = sm.k.xd[cb][kb][col];
                    int32_t xs0 = sm.k.xs[cb][kb][col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm.k.dw[cb][kb][m0 + half * 8 + i];
                        acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                    }
#endif
                }
                if (b0 + 4 < nblk) { commit_lds(nb); __syncthreads(); }
            }
        }
        __syncthreads();
        if (wk == 1 && col < cnt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sm.red[col][m0 + half * 8 + i] = acc[i];
            }
        }
        __syncthreads();
        if (wk == 0 && col < cnt) {
            float wt = sm_w[col];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sm_out[col][m0 + half * 8 + i] = __float2half(wt * (acc[i] + sm.red[col][m0 + half * 8 + i]));
            }
        }
        __syncthreads();
        if (lane < 16) {
            for (int c = wid; c < cnt; c += 8) {
                int pr = sm_pr[c];
                int c0 = row_base + lane * 4;
                if (c0 + 3 < n_embd) {
                    *reinterpret_cast<uint2*>(slots_f16 + (size_t)pr * n_embd + c0) = *reinterpret_cast<const uint2*>(&sm_out[c][lane * 4]);
                } else {
                    for (int i = 0; i < 4; ++i) {
                        if (c0 + i < n_embd) slots_f16[(size_t)pr * n_embd + c0 + i] = sm_out[c][lane * 4 + i];
                    }
                }
            }
        }
        if (cur + 16 < p1) __syncthreads();
    }
}

__global__ __launch_bounds__(128, 4) void rad_rocm_moe_dn_grouped_slots_k(
    const uint8_t* __restrict__ w_down_exps,
    const w_q8_1_blk* __restrict__ act_q8,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    int n_embd, int n_ff,
    const uint8_t* __restrict__ sh_wd,
    const w_q8_1_blk* __restrict__ sh_act_q8,
    float* __restrict__ sh_out,
    int sh_b, int wmma_min)
{
    int ai_raw = blockIdx.y;
    int row_base = blockIdx.x * 64;
    if (row_base >= n_embd) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    bool is_sh = (sh_b > 0 && ai_raw == 0);
    int p0, p1;
    const uint8_t* we;
    const w_q8_1_blk* x_in;
    if (is_sh) {
        p0 = 0;
        p1 = sh_b;
        we = sh_wd;
        x_in = sh_act_q8;
    } else {
        int ai = (sh_b > 0) ? (ai_raw - 1) : ai_raw;
        if (ai >= d_n_act[0]) return;
        int eid = d_act_exps[ai];
        p0 = d_exp_offsets[ai];
        p1 = d_exp_offsets[ai + 1];
        if (p0 >= p1) return;
        size_t ebytes = (size_t)n_embd * rbytes;
        we = w_down_exps + (size_t)eid * ebytes;
        x_in = act_q8;
    }
    int tot = p1 - p0;
    __shared__ __half sm_out[16][64];
    __shared__ uint4 sm_wq[2][2][65];
    w_q8_1_blk (*sm_x4)[16] = reinterpret_cast<w_q8_1_blk (*)[16]>(sm_wq);
    if (!is_sh && tot == 1) {
        int half_id = lane >> 4;
        int hl = lane & 15;
        int hwid = wid * 2 + half_id;
        int pr0 = d_exp_pairs[p0];
        float w0 = d_wtop[pr0];
        w_q8_1_blk xb = {};
        if (hl < nblk) xb = act_q8[(size_t)pr0 * nblk + hl];
        int32_t x8 = 8 * xb.s;
        uint4 cur_wv = make_uint4(0u, 0u, 0u, 0u);
        __half cur_wdh = __float2half(0.0f);
        if (row_base + hwid < n_embd && hl < nblk) {
            const uint8_t* wr0 = we + (size_t)(row_base + hwid) * rbytes;
            cur_wv = reinterpret_cast<const uint4*>(wr0)[hl];
            cur_wdh = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16u)[hl];
        }
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            int r_local = hwid + k * 8;
            int row = row_base + r_local;
            uint4 nxt_wv = make_uint4(0u, 0u, 0u, 0u);
            __half nxt_wdh = __float2half(0.0f);
            int nr = row + 8;
            if (k + 1 < 8 && nr < n_embd && hl < nblk) {
                const uint8_t* wrn = we + (size_t)nr * rbytes;
                nxt_wv = reinterpret_cast<const uint4*>(wrn)[hl];
                nxt_wdh = reinterpret_cast<const __half*>(wrn + (size_t)nblk * 16u)[hl];
            }
            float acc = 0.0f;
            if (row < n_embd && hl < nblk) {
                uint4 wv = cur_wv;
                float wdv = __half2float(cur_wdh);
                int32_t s0 = 0, s1 = 0;
                s0 = rad_sudot4(false, (int32_t)(wv.x & 0x0F0F0F0Fu), true, xb.q[0], s0, false);
                s1 = rad_sudot4(false, (int32_t)(wv.y & 0x0F0F0F0Fu), true, xb.q[1], s1, false);
                s0 = rad_sudot4(false, (int32_t)(wv.z & 0x0F0F0F0Fu), true, xb.q[2], s0, false);
                s1 = rad_sudot4(false, (int32_t)(wv.w & 0x0F0F0F0Fu), true, xb.q[3], s1, false);
                s0 = rad_sudot4(false, (int32_t)((wv.x >> 4) & 0x0F0F0F0Fu), true, xb.q[4], s0, false);
                s1 = rad_sudot4(false, (int32_t)((wv.y >> 4) & 0x0F0F0F0Fu), true, xb.q[5], s1, false);
                s0 = rad_sudot4(false, (int32_t)((wv.z >> 4) & 0x0F0F0F0Fu), true, xb.q[6], s0, false);
                s1 = rad_sudot4(false, (int32_t)((wv.w >> 4) & 0x0F0F0F0Fu), true, xb.q[7], s1, false);
                acc = wdv * xb.d * (float)((s0 + s1) - x8);
            }
            cur_wv = nxt_wv;
            cur_wdh = nxt_wdh;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
            if (hl == 0) sm_out[0][r_local] = __float2half(w0 * acc);
        }
        __syncthreads();
        if (tid < 16) {
            int c0 = row_base + tid * 4;
            if (c0 + 3 < n_embd) {
                *reinterpret_cast<uint2*>(slots_f16 + (size_t)pr0 * n_embd + c0) = *reinterpret_cast<const uint2*>(&sm_out[0][tid * 4]);
            } else {
                for (int i = 0; i < 4; ++i) {
                    if (c0 + i < n_embd) slots_f16[(size_t)pr0 * n_embd + c0 + i] = sm_out[0][tid * 4 + i];
                }
            }
        }
        return;
    }
    if (!is_sh && tot == 2) {
        int half_id = lane >> 4;
        int hl = lane & 15;
        int hwid = wid * 2 + half_id;
        int pr0 = d_exp_pairs[p0], pr1 = d_exp_pairs[p0 + 1];
        float w0 = d_wtop[pr0], w1 = d_wtop[pr1];
        w_q8_1_blk xb0 = {}, xb1 = {};
        if (hl < nblk) {
            xb0 = act_q8[(size_t)pr0 * nblk + hl];
            xb1 = act_q8[(size_t)pr1 * nblk + hl];
        }
        int32_t x80 = 8 * xb0.s, x81 = 8 * xb1.s;
        uint4 cur_wv = make_uint4(0u, 0u, 0u, 0u);
        __half cur_wdh = __float2half(0.0f);
        if (row_base + hwid < n_embd && hl < nblk) {
            const uint8_t* wr0 = we + (size_t)(row_base + hwid) * rbytes;
            cur_wv = reinterpret_cast<const uint4*>(wr0)[hl];
            cur_wdh = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16u)[hl];
        }
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            int r_local = hwid + k * 8;
            int row = row_base + r_local;
            uint4 nxt_wv = make_uint4(0u, 0u, 0u, 0u);
            __half nxt_wdh = __float2half(0.0f);
            int nr = row + 8;
            if (k + 1 < 8 && nr < n_embd && hl < nblk) {
                const uint8_t* wrn = we + (size_t)nr * rbytes;
                nxt_wv = reinterpret_cast<const uint4*>(wrn)[hl];
                nxt_wdh = reinterpret_cast<const __half*>(wrn + (size_t)nblk * 16u)[hl];
            }
            float acc0 = 0.0f, acc1 = 0.0f;
            if (row < n_embd && hl < nblk) {
                uint4 wv = cur_wv;
                float wdv = __half2float(cur_wdh);
                int32_t wl0 = (int32_t)(wv.x & 0x0F0F0F0Fu), wl1 = (int32_t)(wv.y & 0x0F0F0F0Fu);
                int32_t wl2 = (int32_t)(wv.z & 0x0F0F0F0Fu), wl3 = (int32_t)(wv.w & 0x0F0F0F0Fu);
                int32_t wh0 = (int32_t)((wv.x >> 4) & 0x0F0F0F0Fu), wh1 = (int32_t)((wv.y >> 4) & 0x0F0F0F0Fu);
                int32_t wh2 = (int32_t)((wv.z >> 4) & 0x0F0F0F0Fu), wh3 = (int32_t)((wv.w >> 4) & 0x0F0F0F0Fu);
                int32_t s0 = 0, s1 = 0, t0 = 0, t1 = 0;
                s0 = rad_sudot4(false, wl0, true, xb0.q[0], s0, false); t0 = rad_sudot4(false, wl0, true, xb1.q[0], t0, false);
                s1 = rad_sudot4(false, wl1, true, xb0.q[1], s1, false); t1 = rad_sudot4(false, wl1, true, xb1.q[1], t1, false);
                s0 = rad_sudot4(false, wl2, true, xb0.q[2], s0, false); t0 = rad_sudot4(false, wl2, true, xb1.q[2], t0, false);
                s1 = rad_sudot4(false, wl3, true, xb0.q[3], s1, false); t1 = rad_sudot4(false, wl3, true, xb1.q[3], t1, false);
                s0 = rad_sudot4(false, wh0, true, xb0.q[4], s0, false); t0 = rad_sudot4(false, wh0, true, xb1.q[4], t0, false);
                s1 = rad_sudot4(false, wh1, true, xb0.q[5], s1, false); t1 = rad_sudot4(false, wh1, true, xb1.q[5], t1, false);
                s0 = rad_sudot4(false, wh2, true, xb0.q[6], s0, false); t0 = rad_sudot4(false, wh2, true, xb1.q[6], t0, false);
                s1 = rad_sudot4(false, wh3, true, xb0.q[7], s1, false); t1 = rad_sudot4(false, wh3, true, xb1.q[7], t1, false);
                acc0 = wdv * xb0.d * (float)((s0 + s1) - x80);
                acc1 = wdv * xb1.d * (float)((t0 + t1) - x81);
            }
            cur_wv = nxt_wv;
            cur_wdh = nxt_wdh;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                acc0 += __shfl_xor(acc0, off, 32);
                acc1 += __shfl_xor(acc1, off, 32);
            }
            if (hl == 0) {
                sm_out[0][r_local] = __float2half(w0 * acc0);
                sm_out[1][r_local] = __float2half(w1 * acc1);
            }
        }
        __syncthreads();
        if (tid < 32) {
            int tk = tid >> 4;
            int j4 = tid & 15;
            int pr = (tk == 0) ? pr0 : pr1;
            int c0 = row_base + j4 * 4;
            if (c0 + 3 < n_embd) {
                *reinterpret_cast<uint2*>(slots_f16 + (size_t)pr * n_embd + c0) = *reinterpret_cast<const uint2*>(&sm_out[tk][j4 * 4]);
            } else {
                for (int i = 0; i < 4; ++i) {
                    if (c0 + i < n_embd) slots_f16[(size_t)pr * n_embd + c0 + i] = sm_out[tk][j4 * 4 + i];
                }
            }
        }
        return;
    }
    if (!is_sh && tot >= 3 && tot < wmma_min && tot <= 4 && nblk <= 16) {
        int half_id = lane >> 4;
        int hl = lane & 15;
        int hwid = wid * 2 + half_id;
        int pr0 = d_exp_pairs[p0], pr1 = d_exp_pairs[p0 + 1], pr2 = d_exp_pairs[p0 + 2];
        int pr3 = (tot == 4) ? d_exp_pairs[p0 + 3] : pr2;
        float w0 = d_wtop[pr0], w1 = d_wtop[pr1], w2 = d_wtop[pr2], w3 = (tot == 4) ? d_wtop[pr3] : 0.0f;
        if (tid < tot * 16) {
            int tm = tid >> 4;
            int tb = tid & 15;
            int pr = (tm == 0) ? pr0 : ((tm == 1) ? pr1 : ((tm == 2) ? pr2 : pr3));
            if (tb < nblk) sm_x4[tm][tb] = act_q8[(size_t)pr * nblk + tb];
            else { sm_x4[tm][tb].d = 0.0f; sm_x4[tm][tb].s = 0; }
        }
        __syncthreads();
        uint4 cur_wv = make_uint4(0u, 0u, 0u, 0u);
        __half cur_wdh = __float2half(0.0f);
        if (row_base + hwid < n_embd && hl < nblk) {
            const uint8_t* wr0 = we + (size_t)(row_base + hwid) * rbytes;
            cur_wv = reinterpret_cast<const uint4*>(wr0)[hl];
            cur_wdh = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16u)[hl];
        }
#pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            int r_local = hwid + k * 8;
            int row = row_base + r_local;
            uint4 nxt_wv = make_uint4(0u, 0u, 0u, 0u);
            __half nxt_wdh = __float2half(0.0f);
            int nr = row + 8;
            if (k + 1 < 8 && nr < n_embd && hl < nblk) {
                const uint8_t* wrn = we + (size_t)nr * rbytes;
                nxt_wv = reinterpret_cast<const uint4*>(wrn)[hl];
                nxt_wdh = reinterpret_cast<const __half*>(wrn + (size_t)nblk * 16u)[hl];
            }
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            if (row < n_embd && hl < nblk) {
                uint4 wv = cur_wv;
                float wdv = __half2float(cur_wdh);
                int32_t wl0 = (int32_t)(wv.x & 0x0F0F0F0Fu), wl1 = (int32_t)(wv.y & 0x0F0F0F0Fu);
                int32_t wl2 = (int32_t)(wv.z & 0x0F0F0F0Fu), wl3 = (int32_t)(wv.w & 0x0F0F0F0Fu);
                int32_t wh0 = (int32_t)((wv.x >> 4) & 0x0F0F0F0Fu), wh1 = (int32_t)((wv.y >> 4) & 0x0F0F0F0Fu);
                int32_t wh2 = (int32_t)((wv.z >> 4) & 0x0F0F0F0Fu), wh3 = (int32_t)((wv.w >> 4) & 0x0F0F0F0Fu);
                auto dot_m = [&](int tm) -> float {
                    const w_q8_1_blk& xb = sm_x4[tm][hl];
                    int32_t s0 = 0, s1 = 0;
                    s0 = rad_sudot4(false, wl0, true, xb.q[0], s0, false);
                    s1 = rad_sudot4(false, wl1, true, xb.q[1], s1, false);
                    s0 = rad_sudot4(false, wl2, true, xb.q[2], s0, false);
                    s1 = rad_sudot4(false, wl3, true, xb.q[3], s1, false);
                    s0 = rad_sudot4(false, wh0, true, xb.q[4], s0, false);
                    s1 = rad_sudot4(false, wh1, true, xb.q[5], s1, false);
                    s0 = rad_sudot4(false, wh2, true, xb.q[6], s0, false);
                    s1 = rad_sudot4(false, wh3, true, xb.q[7], s1, false);
                    return wdv * xb.d * (float)((s0 + s1) - 8 * xb.s);
                };
                acc0 = dot_m(0);
                acc1 = dot_m(1);
                acc2 = dot_m(2);
                if (tot == 4) acc3 = dot_m(3);
            }
            cur_wv = nxt_wv;
            cur_wdh = nxt_wdh;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                acc0 += __shfl_xor(acc0, off, 32);
                acc1 += __shfl_xor(acc1, off, 32);
                acc2 += __shfl_xor(acc2, off, 32);
                if (tot == 4) acc3 += __shfl_xor(acc3, off, 32);
            }
            if (hl == 0) {
                sm_out[0][r_local] = __float2half(w0 * acc0);
                sm_out[1][r_local] = __float2half(w1 * acc1);
                sm_out[2][r_local] = __float2half(w2 * acc2);
                if (tot == 4) sm_out[3][r_local] = __float2half(w3 * acc3);
            }
        }
        __syncthreads();
        if (tid < tot * 16) {
            int tk = tid >> 4;
            int j4 = tid & 15;
            int pr = (tk == 0) ? pr0 : ((tk == 1) ? pr1 : ((tk == 2) ? pr2 : pr3));
            int c0 = row_base + j4 * 4;
            if (c0 + 3 < n_embd) {
                *reinterpret_cast<uint2*>(slots_f16 + (size_t)pr * n_embd + c0) = *reinterpret_cast<const uint2*>(&sm_out[tk][j4 * 4]);
            } else {
                for (int i = 0; i < 4; ++i) {
                    if (c0 + i < n_embd) slots_f16[(size_t)pr * n_embd + c0 + i] = sm_out[tk][j4 * 4 + i];
                }
            }
        }
        return;
    }
    __shared__ float sm_dw[2][2][68];
    __shared__ int2 sm_xq[2][2][4][17];
    __shared__ float sm_xd[2][2][17];
    __shared__ int32_t sm_xs[2][2][17];
    __shared__ int sm_pr[16];
    __shared__ float sm_w[16];
    int col = lane & 15;
    int half = lane >> 4;
    int r_loc = tid >> 1;
    int kb_load = tid & 1;
    int r_g = min(row_base + r_loc, n_embd - 1);
    const uint8_t* wr = we + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    int m0 = wid * 16;
    bool load_x = (r_loc < 16);
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < cnt) {
            int pr = is_sh ? (cur + tid) : d_exp_pairs[cur + tid];
            sm_pr[tid] = pr;
            sm_w[tid] = is_sh ? 1.0f : d_wtop[pr];
        }
        __syncthreads();
        int t_pr = (load_x && r_loc < cnt) ? sm_pr[r_loc] : sm_pr[0];
        const w_q8_1_blk* xr = x_in + (size_t)t_pr * nblk;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint4 pw = make_uint4(0, 0, 0, 0);
        float pd = 0.0f;
        w_q8_1_blk pxb = {};
        auto prefetch_g = [&](int b0) {
            int b = b0 + kb_load;
            if (b < nblk) {
                pw = qr[b];
                pd = __half2float(dr[b]);
                if (load_x) pxb = xr[b];
            } else {
                pw = make_uint4(0, 0, 0, 0);
                pd = 0.0f;
                if (load_x) { pxb.d = 0.0f; pxb.s = 0; }
            }
        };
        auto commit_lds = [&](int buf) {
            sm_wq[buf][kb_load][r_loc] = pw;
            sm_dw[buf][kb_load][r_loc] = pd;
            if (load_x) {
                sm_xq[buf][kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
                sm_xq[buf][kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
                sm_xq[buf][kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
                sm_xq[buf][kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
                sm_xd[buf][kb_load][r_loc] = pxb.d;
                sm_xs[buf][kb_load][r_loc] = 8 * pxb.s;
            }
        };
        if (nblk > 0) {
            prefetch_g(0);
            commit_lds(0);
            __syncthreads();
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
                int cb = step & 1;
                int nb = cb ^ 1;
                if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                    int src_a = rad_gfx11_src_a(col);
                    uint4 q4 = sm_wq[cb][kb][m0 + src_a];
                    wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                    wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                    int2 xl0 = sm_xq[cb][kb][0][col], xl1 = sm_xq[cb][kb][1][col];
                    int2 xh0 = sm_xq[cb][kb][2][col], xh1 = sm_xq[cb][kb][3][col];
                    wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                    wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                    wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                    cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                    float xd0 = sm_xd[cb][kb][col];
                    int32_t xs0 = sm_xs[cb][kb][col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cb][kb][m0 + half * 8 + i];
                        acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                    }
#else
                    uint2 q2 = reinterpret_cast<const uint2*>(&sm_wq[cb][kb][m0 + col])[half];
                    wmma_i2_v a_lo = {(int32_t)(q2.x & 0x0F0F0F0Fu), (int32_t)(q2.y & 0x0F0F0F0Fu)};
                    wmma_i2_v a_hi = {(int32_t)((q2.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q2.y >> 4) & 0x0F0F0F0Fu)};
                    int2 xl = sm_xq[cb][kb][half][col];
                    int2 xh = sm_xq[cb][kb][2 + half][col];
                    wmma_i2_v b_lo = {xl.x, xl.y};
                    wmma_i2_v b_hi = {xh.x, xh.y};
                    wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                    cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                    float xd0 = sm_xd[cb][kb][col];
                    int32_t xs0 = sm_xs[cb][kb][col];
                    const float4* dwp = reinterpret_cast<const float4*>(&sm_dw[cb][kb][m0 + half * 8]);
                    float4 dw0 = dwp[0], dw1 = dwp[1];
                    acc[0] = fmaf(dw0.x * xd0, (float)(cv[0] - xs0), acc[0]);
                    acc[1] = fmaf(dw0.y * xd0, (float)(cv[1] - xs0), acc[1]);
                    acc[2] = fmaf(dw0.z * xd0, (float)(cv[2] - xs0), acc[2]);
                    acc[3] = fmaf(dw0.w * xd0, (float)(cv[3] - xs0), acc[3]);
                    acc[4] = fmaf(dw1.x * xd0, (float)(cv[4] - xs0), acc[4]);
                    acc[5] = fmaf(dw1.y * xd0, (float)(cv[5] - xs0), acc[5]);
                    acc[6] = fmaf(dw1.z * xd0, (float)(cv[6] - xs0), acc[6]);
                    acc[7] = fmaf(dw1.w * xd0, (float)(cv[7] - xs0), acc[7]);
#endif
                }
                if (b0 + 2 < nblk) { commit_lds(nb); __syncthreads(); }
            }
        }
        if (is_sh) {
            __syncthreads();
            float (*sm_sh)[64] = reinterpret_cast<float (*)[64]>(sm_wq);
            if (col < cnt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sm_sh[col][m0 + half * 8 + i] = acc[i];
                }
            }
            __syncthreads();
            if (lane < 16) {
                for (int c = wid; c < cnt; c += 4) {
                    int c0 = row_base + lane * 4;
                    if (c0 + 3 < n_embd) {
                        *reinterpret_cast<float4*>(sh_out + (size_t)(cur + c) * n_embd + c0) = *reinterpret_cast<const float4*>(&sm_sh[c][lane * 4]);
                    } else {
                        for (int i = 0; i < 4; ++i) {
                            if (c0 + i < n_embd) sh_out[(size_t)(cur + c) * n_embd + c0 + i] = sm_sh[c][lane * 4 + i];
                        }
                    }
                }
            }
        } else {
            if (col < cnt) {
                float wt = sm_w[col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sm_out[col][m0 + half * 8 + i] = __float2half(wt * acc[i]);
                }
            }
            __syncthreads();
            if (lane < 16) {
                for (int c = wid; c < cnt; c += 4) {
                    int pr = sm_pr[c];
                    int c0 = row_base + lane * 4;
                    if (c0 + 3 < n_embd) {
                        *reinterpret_cast<uint2*>(slots_f16 + (size_t)pr * n_embd + c0) = *reinterpret_cast<const uint2*>(&sm_out[c][lane * 4]);
                    } else {
                        for (int i = 0; i < 4; ++i) {
                            if (c0 + i < n_embd) slots_f16[(size_t)pr * n_embd + c0 + i] = sm_out[c][lane * 4 + i];
                        }
                    }
                }
            }
        }
        if (cur + 16 < p1) __syncthreads();
    }
}

__global__ void rad_rocm_moe_slot_reduce_f16_k(
    const __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    int n_embd, int topk, int b_cnt)
{
    int tok = blockIdx.y;
    int i4 = blockIdx.x * 128 + threadIdx.x;
    int n4 = n_embd >> 2;
    if (tok >= b_cnt || i4 >= n4) return;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    size_t p_base = (size_t)tok * topk;
    for (int k = 0; k < topk; ++k) {
        const uint2 v = reinterpret_cast<const uint2*>(slots_f16 + (p_base + k) * n_embd)[i4];
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
    }
    reinterpret_cast<float4*>(out_f32 + (size_t)tok * n_embd)[i4] = make_float4(s0, s1, s2, s3);
}

static __half* g_rocm_moe_slots_sm = nullptr;
static size_t g_rocm_moe_slots_sm_cap = 0;
static __half* g_rocm_moe_slots_pf = nullptr;
static size_t g_rocm_moe_slots_pf_cap = 0;
static const float* g_rocm_moe_defer_out = nullptr;
static const __half* g_rocm_moe_pending_slots = nullptr;
static float* g_rocm_moe_pending_out = nullptr;
static int g_rocm_moe_pending_topk = 0;
static int g_rocm_moe_pending_btok = 0;

extern "C" void rad_llm_moe_defer_reduce(const float* out_f32, int enable) {
    g_rocm_moe_defer_out = (enable != 0) ? out_f32 : nullptr;
}

extern "C" int rad_rocm_moe_take_pending_slots(const float* out_f32, const __half** slots_out, int* topk_out) {
    if (g_rocm_moe_pending_slots != nullptr && g_rocm_moe_pending_out == out_f32) {
        *slots_out = g_rocm_moe_pending_slots;
        *topk_out = g_rocm_moe_pending_topk;
        g_rocm_moe_pending_slots = nullptr;
        g_rocm_moe_pending_out = nullptr;
        g_rocm_moe_pending_topk = 0;
        g_rocm_moe_pending_btok = 0;
        g_rocm_moe_defer_out = nullptr;
        return 1;
    }
    *slots_out = nullptr;
    *topk_out = 0;
    return 0;
}

extern "C" void rad_rocm_moe_flush_pending_slots(hipStream_t s, const float* out_f32, int n_embd, int b_tok) {
    if (g_rocm_moe_pending_slots != nullptr && g_rocm_moe_pending_out == out_f32) {
        const __half* slots = g_rocm_moe_pending_slots;
        float* dst = g_rocm_moe_pending_out;
        int topk = g_rocm_moe_pending_topk;
        int bt = (g_rocm_moe_pending_btok > 0) ? g_rocm_moe_pending_btok : b_tok;
        g_rocm_moe_pending_slots = nullptr;
        g_rocm_moe_pending_out = nullptr;
        g_rocm_moe_pending_topk = 0;
        g_rocm_moe_pending_btok = 0;
        g_rocm_moe_defer_out = nullptr;
        rad_rocm_moe_slot_reduce_f16_k<<<dim3(((n_embd >> 2) + 127) / 128, bt), dim3(128), 0, s>>>(
            slots, dst, n_embd, topk, bt);
    }
}

static __half* rocm_ensure_moe_slots(hipStream_t s, int total_pairs, int n_embd, int use_wmma) {
    size_t need = (size_t)total_pairs * (size_t)n_embd * sizeof(__half);
    __half*& buf = use_wmma ? g_rocm_moe_slots_pf : g_rocm_moe_slots_sm;
    size_t& cap = use_wmma ? g_rocm_moe_slots_pf_cap : g_rocm_moe_slots_sm_cap;
    if (need > cap) {
        hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(s, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) {
            return nullptr;
        }
        if (buf) (void)hipFree(buf);
        size_t min_alloc = use_wmma ? (64ULL * 1024ULL * 1024ULL) : (16ULL * 1024ULL * 1024ULL);
        size_t alloc = need < min_alloc ? min_alloc : need;
        if (hipMalloc(&buf, alloc) != hipSuccess) {
            buf = nullptr;
            cap = 0;
            return nullptr;
        }
        cap = alloc;
    }
    return buf;
}

static __device__ __forceinline__ int32_t q4p_u32_lo_fp8(uint32_t w, float ds, float n8_ds) {
    float f0 = fmaf((float)(w & 0xFu), ds, n8_ds);
    float f1 = fmaf((float)((w >> 8) & 0xFu), ds, n8_ds);
    float f2 = fmaf((float)((w >> 16) & 0xFu), ds, n8_ds);
    float f3 = fmaf((float)((w >> 24) & 0xFu), ds, n8_ds);
    return rad_pack4_fp8(f0, f1, f2, f3);
}

static __device__ __forceinline__ int32_t q4p_i8x4_fp8(int32_t q, float ds) {
    float f0 = fminf(fmaxf((float)(int8_t)(q & 0xFF) * ds, -448.0f), 448.0f);
    float f1 = fminf(fmaxf((float)(int8_t)((q >> 8) & 0xFF) * ds, -448.0f), 448.0f);
    float f2 = fminf(fmaxf((float)(int8_t)((q >> 16) & 0xFF) * ds, -448.0f), 448.0f);
    float f3 = fminf(fmaxf((float)(int8_t)((q >> 24) & 0xFF) * ds, -448.0f), 448.0f);
    return rad_pack4_fp8(f0, f1, f2, f3);
}

extern "C" const float* rad_rocm_get_hc_f32_alias(const void* q8_tag, int k, int b);

__global__ void rad_rocm_moe_gather_f32_to_fp8_k(
    const float* __restrict__ x_f32,
    const int* __restrict__ d_exp_pairs,
    uint8_t* __restrict__ xq_fp8_out,
    int k_dim, int topk, int total_pairs)
{
    int idx = blockIdx.x;
    if (idx >= total_pairs) return;
    int tok = d_exp_pairs[idx] / topk;
    const float4* src = reinterpret_cast<const float4*>(x_f32 + (size_t)tok * (size_t)k_dim);
    uint2* dst = reinterpret_cast<uint2*>(xq_fp8_out + (size_t)idx * (size_t)k_dim);
    int n8 = k_dim >> 3;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        float4 a = src[i * 2 + 0];
        float4 b = src[i * 2 + 1];
        uint32_t p0 = (uint32_t)rad_pack4_fp8(
            fminf(fmaxf(a.x * 4.0f, -448.0f), 448.0f),
            fminf(fmaxf(a.y * 4.0f, -448.0f), 448.0f),
            fminf(fmaxf(a.z * 4.0f, -448.0f), 448.0f),
            fminf(fmaxf(a.w * 4.0f, -448.0f), 448.0f));
        uint32_t p1 = (uint32_t)rad_pack4_fp8(
            fminf(fmaxf(b.x * 4.0f, -448.0f), 448.0f),
            fminf(fmaxf(b.y * 4.0f, -448.0f), 448.0f),
            fminf(fmaxf(b.z * 4.0f, -448.0f), 448.0f),
            fminf(fmaxf(b.w * 4.0f, -448.0f), 448.0f));
        dst[i] = make_uint2(p0, p1);
    }
}

__global__ void rad_rocm_moe_gather_xq_fp8_k(
    const w_q8_1_blk* __restrict__ xq,
    const int* __restrict__ d_exp_pairs,
    uint8_t* __restrict__ xq_fp8_out,
    int nblk, int topk, int total_pairs)
{
    int idx = blockIdx.x;
    if (idx >= total_pairs) return;
    int tok = d_exp_pairs[idx] / topk;
    const w_q8_1_blk* src = xq + (size_t)tok * nblk;
    uint4* dst = reinterpret_cast<uint4*>(xq_fp8_out + (size_t)idx * (size_t)nblk * 32u);
    for (int bi = threadIdx.x; bi < nblk; bi += blockDim.x) {
        w_q8_1_blk xb = src[bi];
        float xs = xb.d * 4.0f;
        dst[bi * 2 + 0] = make_uint4(
            (uint32_t)q4p_i8x4_fp8(xb.q[0], xs), (uint32_t)q4p_i8x4_fp8(xb.q[1], xs),
            (uint32_t)q4p_i8x4_fp8(xb.q[2], xs), (uint32_t)q4p_i8x4_fp8(xb.q[3], xs));
        dst[bi * 2 + 1] = make_uint4(
            (uint32_t)q4p_i8x4_fp8(xb.q[4], xs), (uint32_t)q4p_i8x4_fp8(xb.q[5], xs),
            (uint32_t)q4p_i8x4_fp8(xb.q[6], xs), (uint32_t)q4p_i8x4_fp8(xb.q[7], xs));
    }
}

static const void* g_rocm_moe_act_fp8_tag = nullptr;
static int* g_rocm_moe_tasks = nullptr;
static int g_rocm_moe_tasks_cap = 0;

static int* rocm_ensure_moe_tasks(hipStream_t s, int max_tasks) {
    if (max_tasks > g_rocm_moe_tasks_cap) {
        hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(s, &cst) == hipSuccess && cst != hipStreamCaptureStatusNone) return nullptr;
        int cap = max_tasks > 2048 ? max_tasks : 2048;
        if (g_rocm_moe_tasks) { (void)hipFree(g_rocm_moe_tasks); g_rocm_moe_tasks = nullptr; g_rocm_moe_tasks_cap = 0; }
        if (hipMalloc(&g_rocm_moe_tasks, (size_t)(4 + cap * 3) * sizeof(int)) != hipSuccess) return nullptr;
        g_rocm_moe_tasks_cap = cap;
    }
    return g_rocm_moe_tasks;
}

__global__ void rad_rocm_moe_build_tasks_k(
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_n_act,
    int* __restrict__ d_tasks,
    int max_tasks, int chunk_toks)
{
    int tid = threadIdx.x;
    int na = d_n_act[0];
    __shared__ int sm_cnt;
    if (tid == 0) sm_cnt = 0;
    __syncthreads();
    for (int ai = tid; ai < na; ai += 256) {
        int p0 = d_exp_offsets[ai];
        int p1 = d_exp_offsets[ai + 1];
        int len = p1 - p0;
        if (len <= 0) continue;
        int n_full = len / chunk_toks;
        if (chunk_toks == 64) {
            int nt = (len + 63) >> 6;
            int base = atomicAdd(&sm_cnt, nt);
            for (int k = 0; k < nt; ++k) {
                int t = base + k;
                if (t < max_tasks) {
                    int c0 = p0 + k * 64;
                    int c1 = (c0 + 64 < p1) ? (c0 + 64) : p1;
                    d_tasks[4 + t * 3 + 0] = ai;
                    d_tasks[4 + t * 3 + 1] = c0;
                    d_tasks[4 + t * 3 + 2] = c1;
                }
            }
        } else {
            int rem = len - n_full * chunk_toks;
            int n_big = n_full + (rem > 64 ? 1 : 0);
            if (n_big > 0) {
                int base = atomicAdd(&sm_cnt, n_big);
                for (int k = 0; k < n_big; ++k) {
                    int t = base + k;
                    if (t < max_tasks) {
                        int c0 = p0 + k * chunk_toks;
                        int c1 = (c0 + chunk_toks < p1) ? (c0 + chunk_toks) : p1;
                        d_tasks[4 + t * 3 + 0] = ai;
                        d_tasks[4 + t * 3 + 1] = c0;
                        d_tasks[4 + t * 3 + 2] = c1;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (chunk_toks > 64) {
        for (int ai = tid; ai < na; ai += 256) {
            int p0 = d_exp_offsets[ai];
            int p1 = d_exp_offsets[ai + 1];
            int len = p1 - p0;
            if (len <= 0) continue;
            int n_full = len / chunk_toks;
            int rem = len - n_full * chunk_toks;
            if (rem > 0 && rem <= 64) {
                int t = atomicAdd(&sm_cnt, 1);
                if (t < max_tasks) {
                    d_tasks[4 + t * 3 + 0] = ai;
                    d_tasks[4 + t * 3 + 1] = p0 + n_full * chunk_toks;
                    d_tasks[4 + t * 3 + 2] = p1;
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        int tot = sm_cnt;
        d_tasks[0] = (tot < max_tasks) ? tot : max_tasks;
    }
}

__launch_bounds__(256, 2)
__global__ void rad_rocm_moe_gu_act_grouped_fp8_wmma_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const uint8_t* __restrict__ xq_fp8_g,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    const int* __restrict__ d_tasks,
    void* __restrict__ act_out,
    int n_ff, int k_dim, int topk, int act_kind, int gz, int out_fp8)
{
    int z_id, n_tile, ai, p0, p1;
    if (d_tasks != nullptr) {
        n_tile = blockIdx.x;
        z_id = 0;
        int tid_task = blockIdx.y;
        if (tid_task >= d_tasks[0]) return;
        ai = d_tasks[4 + tid_task * 3 + 0];
        p0 = d_tasks[4 + tid_task * 3 + 1];
        p1 = d_tasks[4 + tid_task * 3 + 2];
    } else {
        z_id = blockIdx.x % gz;
        n_tile = blockIdx.x / gz;
        ai = blockIdx.y;
        if (ai >= d_n_act[0]) return;
        p0 = d_exp_offsets[ai];
        p1 = d_exp_offsets[ai + 1];
    }
    int row_base = n_tile * 64;
    if (row_base >= n_ff || p0 >= p1) return;
    int eid = d_act_exps[ai];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int is_up = warp >> 2;
    int m_off = (warp & 3) * 16;

    int nblk = k_dim >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg = w_gate_exps + (size_t)eid * ebytes;
    const uint8_t* wu = w_up_exps + (size_t)eid * ebytes;

    __shared__ __align__(16) union {
        struct {
            uint4 wg[2][2][65];
            uint4 wu[2][2][65];
            __half dg[2][2][65];
            __half du[2][2][65];
            uint2 xq[2][2][4][65];
        } k;
        struct {
            _Float16 g[64][66];
            _Float16 u[64][66];
        } o;
    } sm;
    __shared__ int sm_pair[64];

    int r_w = (tid & 127) >> 1;
    int kb_w = tid & 1;
    int is_x_ld = tid >> 7;
    int r_g = min(row_base + r_w, n_ff - 1);
    const uint4* gq_r = reinterpret_cast<const uint4*>(wg + (size_t)r_g * rbytes);
    const __half* gd_r = reinterpret_cast<const __half*>(wg + (size_t)r_g * rbytes + (size_t)nblk * 16u);
    const uint4* uq_r = reinterpret_cast<const uint4*>(wu + (size_t)r_g * rbytes);
    const __half* ud_r = reinterpret_cast<const __half*>(wu + (size_t)r_g * rbytes + (size_t)nblk * 16u);

    for (int cur = p0 + z_id * 64; cur < p1; cur += gz * 64) {
        int cnt = min(64, p1 - cur);
        if (!out_fp8 && tid < 64) {
            sm_pair[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : d_exp_pairs[cur];
        }
        if (!out_fp8) __syncthreads();

        wmma_f8_v acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f8_v acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f8_v acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f8_v acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        bool x_ok = (r_w < cnt);
        const uint4* xq_r = reinterpret_cast<const uint4*>(xq_fp8_g + (size_t)(cur + (x_ok ? r_w : 0)) * (size_t)k_dim);

        uint4 p_wg = make_uint4(0u, 0u, 0u, 0u), p_wu = make_uint4(0u, 0u, 0u, 0u);
        __half p_dg = __float2half(0.0f), p_du = __float2half(0.0f);
        uint4 p_x0 = make_uint4(0u, 0u, 0u, 0u), p_x1 = make_uint4(0u, 0u, 0u, 0u);

        auto prefetch_b = [&](int b0_v) {
            int bi = b0_v + kb_w;
            if (!is_x_ld) {
                p_wg = gq_r[bi];
                p_dg = gd_r[bi];
                p_wu = uq_r[bi];
                p_du = ud_r[bi];
            } else {
                if (x_ok) {
                    p_x0 = xq_r[bi * 2 + 0];
                    p_x1 = xq_r[bi * 2 + 1];
                } else {
                    p_x0 = make_uint4(0u, 0u, 0u, 0u);
                    p_x1 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto commit_b = [&](int buf) {
            if (!is_x_ld) {
                sm.k.wg[buf][kb_w][r_w] = p_wg;
                sm.k.dg[buf][kb_w][r_w] = p_dg;
                sm.k.wu[buf][kb_w][r_w] = p_wu;
                sm.k.du[buf][kb_w][r_w] = p_du;
            } else {
                sm.k.xq[buf][kb_w][0][r_w] = make_uint2(p_x0.x, p_x0.y);
                sm.k.xq[buf][kb_w][1][r_w] = make_uint2(p_x0.z, p_x0.w);
                sm.k.xq[buf][kb_w][2][r_w] = make_uint2(p_x1.x, p_x1.y);
                sm.k.xq[buf][kb_w][3][r_w] = make_uint2(p_x1.z, p_x1.w);
            }
        };

        prefetch_b(0);
        commit_b(0);
        __syncthreads();

        if (cnt > 48) {
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
                int cb = step & 1;
                int nb = cb ^ 1;
                if (b0 + 2 < nblk) prefetch_b(b0 + 2);
#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    const uint4* wptr = is_up ? &sm.k.wu[cb][kb][m_off + col] : &sm.k.wg[cb][kb][m_off + col];
                    uint2 w2 = reinterpret_cast<const uint2*>(wptr)[half];
                    float ds = __half2float(is_up ? sm.k.du[cb][kb][m_off + col] : sm.k.dg[cb][kb][m_off + col]) * 64.0f;
                    uint2 x0l = sm.k.xq[cb][kb][half][col];
                    uint2 x0h = sm.k.xq[cb][kb][2 + half][col];
                    uint2 x1l = sm.k.xq[cb][kb][half][16 + col];
                    uint2 x1h = sm.k.xq[cb][kb][2 + half][16 + col];
                    uint2 x2l = sm.k.xq[cb][kb][half][32 + col];
                    uint2 x2h = sm.k.xq[cb][kb][2 + half][32 + col];
                    uint2 x3l = sm.k.xq[cb][kb][half][48 + col];
                    uint2 x3h = sm.k.xq[cb][kb][2 + half][48 + col];
                    float n8_ds = -8.0f * ds;
                    wmma_i2_v a_lo = {q4p_u32_lo_fp8(w2.x, ds, n8_ds), q4p_u32_lo_fp8(w2.y, ds, n8_ds)};
                    wmma_i2_v a_hi = {q4p_u32_lo_fp8(w2.x >> 4, ds, n8_ds), q4p_u32_lo_fp8(w2.y >> 4, ds, n8_ds)};
                    rad_s_setprio(1);
                    rad_sched_barrier();
                    acc0 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x0l.x, (int32_t)x0l.y}, acc0);
                    acc0 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x0h.x, (int32_t)x0h.y}, acc0);
                    acc1 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x1l.x, (int32_t)x1l.y}, acc1);
                    acc1 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x1h.x, (int32_t)x1h.y}, acc1);
                    acc2 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x2l.x, (int32_t)x2l.y}, acc2);
                    acc2 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x2h.x, (int32_t)x2h.y}, acc2);
                    acc3 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x3l.x, (int32_t)x3l.y}, acc3);
                    acc3 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x3h.x, (int32_t)x3h.y}, acc3);
                    rad_sched_barrier();
                    rad_s_setprio(0);
                }
                if (b0 + 2 < nblk) {
                    commit_b(nb);
                    __syncthreads();
                }
            }
        } else {
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
                int cb = step & 1;
                int nb = cb ^ 1;
                if (b0 + 2 < nblk) prefetch_b(b0 + 2);
#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    const uint4* wptr = is_up ? &sm.k.wu[cb][kb][m_off + col] : &sm.k.wg[cb][kb][m_off + col];
                    uint2 w2 = reinterpret_cast<const uint2*>(wptr)[half];
                    float ds = __half2float(is_up ? sm.k.du[cb][kb][m_off + col] : sm.k.dg[cb][kb][m_off + col]) * 64.0f;
                    float n8_ds = -8.0f * ds;
                    wmma_i2_v a_lo = {q4p_u32_lo_fp8(w2.x, ds, n8_ds), q4p_u32_lo_fp8(w2.y, ds, n8_ds)};
                    wmma_i2_v a_hi = {q4p_u32_lo_fp8(w2.x >> 4, ds, n8_ds), q4p_u32_lo_fp8(w2.y >> 4, ds, n8_ds)};
                    uint2 x0l = sm.k.xq[cb][kb][half][col];
                    uint2 x0h = sm.k.xq[cb][kb][2 + half][col];
                    acc0 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x0l.x, (int32_t)x0l.y}, acc0);
                    acc0 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x0h.x, (int32_t)x0h.y}, acc0);
                    if (cnt > 16) {
                        uint2 x1l = sm.k.xq[cb][kb][half][16 + col];
                        uint2 x1h = sm.k.xq[cb][kb][2 + half][16 + col];
                        acc1 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x1l.x, (int32_t)x1l.y}, acc1);
                        acc1 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x1h.x, (int32_t)x1h.y}, acc1);
                    }
                    if (cnt > 32) {
                        uint2 x2l = sm.k.xq[cb][kb][half][32 + col];
                        uint2 x2h = sm.k.xq[cb][kb][2 + half][32 + col];
                        acc2 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x2l.x, (int32_t)x2l.y}, acc2);
                        acc2 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x2h.x, (int32_t)x2h.y}, acc2);
                    }
                }
                if (b0 + 2 < nblk) {
                    commit_b(nb);
                    __syncthreads();
                }
            }
        }
        __syncthreads();

        const float inv_sc = 1.0f / 256.0f;
        _Float16 (*sm_dst)[66] = is_up ? sm.o.u : sm.o.g;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = m_off + half * 8 + i;
            if (col < cnt) sm_dst[col][r] = (_Float16)(acc0[i] * inv_sc);
            if (16 + col < cnt) sm_dst[16 + col][r] = (_Float16)(acc1[i] * inv_sc);
            if (32 + col < cnt) sm_dst[32 + col][r] = (_Float16)(acc2[i] * inv_sc);
            if (48 + col < cnt) sm_dst[48 + col][r] = (_Float16)(acc3[i] * inv_sc);
        }
        __syncthreads();

        if (out_fp8) {
            uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(act_out);
            for (int m = warp; m < cnt; m += 8) {
                int dst_row = cur + m;
                int c0 = lane * 2;
                float g0 = (float)sm.o.g[m][c0 + 0], u0 = (float)sm.o.u[m][c0 + 0];
                float g1 = (float)sm.o.g[m][c0 + 1], u1 = (float)sm.o.u[m][c0 + 1];
                float a0 = (act_kind == 1)
                    ? (0.5f * g0 * (1.0f + tanhf(0.7978845608f * (g0 + 0.044715f * g0 * g0 * g0))))
                    : (g0 / (1.0f + __expf(-g0)));
                float a1 = (act_kind == 1)
                    ? (0.5f * g1 * (1.0f + tanhf(0.7978845608f * (g1 + 0.044715f * g1 * g1 * g1))))
                    : (g1 / (1.0f + __expf(-g1)));
                float y0 = fminf(fmaxf(a0 * u0 * 0.5f, -448.0f), 448.0f);
                float y1 = fminf(fmaxf(a1 * u1 * 0.5f, -448.0f), 448.0f);
                float y2 = __shfl_down(y0, 1, 32);
                float y3 = __shfl_down(y1, 1, 32);
                if ((lane & 1) == 0) {
                    *reinterpret_cast<int32_t*>(act_fp8 + (size_t)dst_row * (size_t)n_ff + (size_t)row_base + c0) =
                        rad_pack4_fp8(y0, y1, y2, y3);
                }
            }
        } else {
            w_q8_1_blk* act_q8 = reinterpret_cast<w_q8_1_blk*>(act_out);
            for (int m = warp; m < cnt; m += 8) {
                int pr = sm_pair[m];
                for (int sub = 0; sub < 2; ++sub) {
                    int c_off = sub * 32 + lane;
                    float g = (float)sm.o.g[m][c_off];
                    float u = (float)sm.o.u[m][c_off];
                    float act = (act_kind == 1)
                        ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                        : (g / (1.0f + __expf(-g)));
                    float y = (row_base + c_off < n_ff) ? (act * u) : 0.0f;
                    if (n_tile * 2 + sub < ff_nblk) {
                        q4p_store_q8_1_warp(act_q8 + (size_t)pr * ff_nblk + (n_tile * 2 + sub), y, lane);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__launch_bounds__(256, 3)
__global__ void rad_rocm_moe_gu_act_grouped_fp8_wmma128_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const uint8_t* __restrict__ xq_fp8_g,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_tasks,
    void* __restrict__ act_out,
    int n_ff, int k_dim, int act_kind, int out_fp8)
{
    int n_tile = blockIdx.x;
    int tid_task = blockIdx.y;
    if (tid_task >= d_tasks[0]) return;
    int ai = d_tasks[4 + tid_task * 3 + 0];
    int p0 = d_tasks[4 + tid_task * 3 + 1];
    int p1 = d_tasks[4 + tid_task * 3 + 2];
    int row_base = n_tile * 32;
    if (row_base >= n_ff || p0 >= p1) return;
    int eid = d_act_exps[ai];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int is_up = warp >> 2;
    int t_half = (warp >> 1) & 1;
    int m_off = (warp & 1) * 16;

    int nblk = k_dim >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg = w_gate_exps + (size_t)eid * ebytes;
    const uint8_t* wu = w_up_exps + (size_t)eid * ebytes;

    __shared__ __align__(16) union {
        struct {
            uint4 wg[2][32];
            uint4 wu[2][32];
            float dg[2][32];
            float du[2][32];
            uint2 xq[2][4][128];
        } k;
        struct {
            _Float16 g[128][34];
            _Float16 u[128][34];
        } o;
    } sm;
    __shared__ int sm_pair[128];

    int is_x_ld = tid >> 7;
    int is_w_ld = (tid < 64);
    int is_wu_ld = (tid >> 5) & 1;
    int r_w = tid & 31;
    int t_x = tid & 127;
    int r_g = min(row_base + r_w, n_ff - 1);
    const uint8_t* w_base = is_wu_ld ? wu : wg;
    const uint4* wq_r = reinterpret_cast<const uint4*>(w_base + (size_t)r_g * rbytes);
    const __half* wd_r = reinterpret_cast<const __half*>(w_base + (size_t)r_g * rbytes + (size_t)nblk * 16u);

    for (int cur = p0; cur < p1; cur += 128) {
        int cnt = min(128, p1 - cur);
        if (tid < 128) {
            sm_pair[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : d_exp_pairs[cur];
        }
        __syncthreads();

        wmma_f8_v acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f8_v acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f8_v acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f8_v acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        bool x_ok = (t_x < cnt);
        const uint4* xq_r = reinterpret_cast<const uint4*>(xq_fp8_g + (size_t)(cur + (x_ok ? t_x : 0)) * (size_t)k_dim);

        uint4 p_w = make_uint4(0u, 0u, 0u, 0u);
        float p_d = 0.0f;
        uint4 p_x0 = make_uint4(0u, 0u, 0u, 0u), p_x1 = make_uint4(0u, 0u, 0u, 0u);

        auto prefetch_b = [&](int bi) {
            if (is_w_ld) {
                p_w = wq_r[bi];
                p_d = __half2float(wd_r[bi]) * 64.0f;
            } else if (is_x_ld) {
                if (x_ok) {
                    p_x0 = xq_r[bi * 2 + 0];
                    p_x1 = xq_r[bi * 2 + 1];
                } else {
                    p_x0 = make_uint4(0u, 0u, 0u, 0u);
                    p_x1 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto commit_b = [&](int buf) {
            if (is_w_ld) {
                if (is_wu_ld) {
                    sm.k.wu[buf][r_w] = p_w;
                    sm.k.du[buf][r_w] = p_d;
                } else {
                    sm.k.wg[buf][r_w] = p_w;
                    sm.k.dg[buf][r_w] = p_d;
                }
            } else if (is_x_ld) {
                sm.k.xq[buf][0][t_x] = make_uint2(p_x0.x, p_x0.y);
                sm.k.xq[buf][1][t_x] = make_uint2(p_x0.z, p_x0.w);
                sm.k.xq[buf][2][t_x] = make_uint2(p_x1.x, p_x1.y);
                sm.k.xq[buf][3][t_x] = make_uint2(p_x1.z, p_x1.w);
            }
        };

        prefetch_b(0);
        commit_b(0);
        __syncthreads();

        int t_off = t_half * 64;
        int c_rem = cnt - t_off;
        for (int bi = 0; bi < nblk; ++bi) {
            int cb = bi & 1;
            int nb = cb ^ 1;
            if (bi + 1 < nblk) prefetch_b(bi + 1);
            if (c_rem > 0) {
                uint4 qv = is_up ? sm.k.wu[cb][m_off + col] : sm.k.wg[cb][m_off + col];
                float ds = is_up ? sm.k.du[cb][m_off + col] : sm.k.dg[cb][m_off + col];
                float n8_ds = -8.0f * ds;
                uint32_t w0 = half ? qv.z : qv.x;
                uint32_t w1 = half ? qv.w : qv.y;
                wmma_i2_v a_lo = {q4p_u32_lo_fp8(w0, ds, n8_ds), q4p_u32_lo_fp8(w1, ds, n8_ds)};
                wmma_i2_v a_hi = {q4p_u32_lo_fp8(w0 >> 4, ds, n8_ds), q4p_u32_lo_fp8(w1 >> 4, ds, n8_ds)};

                uint2 x0l = sm.k.xq[cb][half][t_off + col];
                uint2 x0h = sm.k.xq[cb][2 + half][t_off + col];
                acc0 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x0l.x, (int32_t)x0l.y}, acc0);
                acc0 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x0h.x, (int32_t)x0h.y}, acc0);
                if (c_rem > 16) {
                    uint2 x1l = sm.k.xq[cb][half][t_off + 16 + col];
                    uint2 x1h = sm.k.xq[cb][2 + half][t_off + 16 + col];
                    acc1 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x1l.x, (int32_t)x1l.y}, acc1);
                    acc1 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x1h.x, (int32_t)x1h.y}, acc1);
                }
                if (c_rem > 32) {
                    uint2 x2l = sm.k.xq[cb][half][t_off + 32 + col];
                    uint2 x2h = sm.k.xq[cb][2 + half][t_off + 32 + col];
                    acc2 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x2l.x, (int32_t)x2l.y}, acc2);
                    acc2 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x2h.x, (int32_t)x2h.y}, acc2);
                }
                if (c_rem > 48) {
                    uint2 x3l = sm.k.xq[cb][half][t_off + 48 + col];
                    uint2 x3h = sm.k.xq[cb][2 + half][t_off + 48 + col];
                    acc3 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x3l.x, (int32_t)x3l.y}, acc3);
                    acc3 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x3h.x, (int32_t)x3h.y}, acc3);
                }
            }
            if (bi + 1 < nblk) {
                commit_b(nb);
                __syncthreads();
            }
        }
        __syncthreads();

        const float inv_sc = 1.0f / 256.0f;
        _Float16 (*sm_dst)[34] = is_up ? sm.o.u : sm.o.g;
        if (c_rem > 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = m_off + half * 8 + i;
                if (col < c_rem) sm_dst[t_off + col][r] = (_Float16)(acc0[i] * inv_sc);
                if (16 + col < c_rem) sm_dst[t_off + 16 + col][r] = (_Float16)(acc1[i] * inv_sc);
                if (32 + col < c_rem) sm_dst[t_off + 32 + col][r] = (_Float16)(acc2[i] * inv_sc);
                if (48 + col < c_rem) sm_dst[t_off + 48 + col][r] = (_Float16)(acc3[i] * inv_sc);
            }
        }
        __syncthreads();

        if (out_fp8) {
            uint8_t* act_fp8 = reinterpret_cast<uint8_t*>(act_out);
            for (int m = warp; m < cnt; m += 8) {
                int dst_row = cur + m;
                if (lane < 8) {
                    int c0 = lane * 4;
                    float yv[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float g = (float)sm.o.g[m][c0 + j];
                        float u = (float)sm.o.u[m][c0 + j];
                        float act = (act_kind == 1)
                            ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                            : (g / (1.0f + __expf(-g)));
                        yv[j] = fminf(fmaxf(act * u * 0.5f, -448.0f), 448.0f);
                    }
                    *reinterpret_cast<int32_t*>(act_fp8 + (size_t)dst_row * (size_t)n_ff + (size_t)row_base + c0) =
                        rad_pack4_fp8(yv[0], yv[1], yv[2], yv[3]);
                }
            }
        } else {
            w_q8_1_blk* act_q8 = reinterpret_cast<w_q8_1_blk*>(act_out);
            for (int m = warp; m < cnt; m += 8) {
                int pr = sm_pair[m];
                float g = (float)sm.o.g[m][lane];
                float u = (float)sm.o.u[m][lane];
                float act = (act_kind == 1)
                    ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + __expf(-g)));
                float y = (row_base + lane < n_ff) ? (act * u) : 0.0f;
                if (n_tile < ff_nblk) {
                    q4p_store_q8_1_warp(act_q8 + (size_t)pr * ff_nblk + n_tile, y, lane);
                }
            }
        }
        __syncthreads();
    }
}

__launch_bounds__(128, 4)
__global__ void rad_rocm_moe_dn_grouped_fp8_wmma_k(
    const uint8_t* __restrict__ w_down_exps,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    const int* __restrict__ d_tasks,
    __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk, int gz)
{
    int z_id, row_base, ai, p0, p1;
    if (d_tasks != nullptr) {
        z_id = 0;
        row_base = blockIdx.x * 64;
        int tid_task = blockIdx.y;
        if (tid_task >= d_tasks[0]) return;
        ai = d_tasks[4 + tid_task * 3 + 0];
        p0 = d_tasks[4 + tid_task * 3 + 1];
        p1 = d_tasks[4 + tid_task * 3 + 2];
    } else {
        ai = blockIdx.y;
        if (ai >= d_n_act[0]) return;
        z_id = blockIdx.x % gz;
        row_base = (blockIdx.x / gz) * 64;
        p0 = d_exp_offsets[ai];
        p1 = d_exp_offsets[ai + 1];
    }
    if (row_base >= n_embd || p0 >= p1) return;
    int eid = d_act_exps[ai];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int m_off = warp * 16;

    int nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_embd * rbytes;
    const uint8_t* wd = w_down_exps + (size_t)eid * ebytes;

    __shared__ __align__(16) uint4 sm_w[2][2][64];
    __shared__ float sm_d[2][2][64];
    __shared__ __align__(16) uint2 sm_xq[2][2][4][64];
    __shared__ int sm_pair[64];
    __shared__ float sm_wt[64];

    int r_c = tid >> 1;
    int kb_c = tid & 1;
    int r_g = min(row_base + r_c, n_embd - 1);
    const uint4* wq_r = reinterpret_cast<const uint4*>(wd + (size_t)r_g * rbytes);
    const __half* wd_r = reinterpret_cast<const __half*>(wd + (size_t)r_g * rbytes + (size_t)nblk * 16u);

    for (int cur = p0 + z_id * 64; cur < p1; cur += gz * 64) {
        int cnt = min(64, p1 - cur);
        if (tid < 64) {
            int pr = (tid < cnt) ? d_exp_pairs[cur + tid] : d_exp_pairs[cur];
            sm_pair[tid] = pr;
            sm_wt[tid] = (tid < cnt) ? d_wtop[pr] : 0.0f;
        }
        __syncthreads();

        wmma_f8_v acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f8_v acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f8_v acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f8_v acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        bool ok0 = (r_c < cnt);
        const uint4* xp0 = reinterpret_cast<const uint4*>(act_fp8 + (size_t)(cur + (ok0 ? r_c : 0)) * (size_t)n_ff);

        uint4 pw = make_uint4(0u, 0u, 0u, 0u);
        float pd = 0.0f;
        uint4 px0 = make_uint4(0u, 0u, 0u, 0u), px1 = make_uint4(0u, 0u, 0u, 0u);
        auto prefetch_b = [&](int b0_v) {
            int bi = b0_v + kb_c;
            pw = wq_r[bi];
            pd = __half2float(wd_r[bi]) * 64.0f;
            if (ok0) {
                px0 = xp0[bi * 2 + 0];
                px1 = xp0[bi * 2 + 1];
            } else {
                px0 = make_uint4(0u, 0u, 0u, 0u);
                px1 = make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto commit_b = [&](int buf) {
            sm_w[buf][kb_c][r_c] = pw;
            sm_d[buf][kb_c][r_c] = pd;
            sm_xq[buf][kb_c][0][r_c] = make_uint2(px0.x, px0.y);
            sm_xq[buf][kb_c][1][r_c] = make_uint2(px0.z, px0.w);
            sm_xq[buf][kb_c][2][r_c] = make_uint2(px1.x, px1.y);
            sm_xq[buf][kb_c][3][r_c] = make_uint2(px1.z, px1.w);
        };

        prefetch_b(0);
        commit_b(0);
        __syncthreads();

        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cb = step & 1;
            int nb = cb ^ 1;
            if (b0 + 2 < nblk) prefetch_b(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                uint4 qv = sm_w[cb][kb][m_off + col];
                float ds = sm_d[cb][kb][m_off + col];
                float n8_ds = -8.0f * ds;
                uint32_t w0 = half ? qv.z : qv.x;
                uint32_t w1 = half ? qv.w : qv.y;
                wmma_i2_v a_lo = {q4p_u32_lo_fp8(w0, ds, n8_ds), q4p_u32_lo_fp8(w1, ds, n8_ds)};
                wmma_i2_v a_hi = {q4p_u32_lo_fp8(w0 >> 4, ds, n8_ds), q4p_u32_lo_fp8(w1 >> 4, ds, n8_ds)};

                uint2 x0l = sm_xq[cb][kb][half][col];
                uint2 x0h = sm_xq[cb][kb][2 + half][col];
                acc0 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x0l.x, (int32_t)x0l.y}, acc0);
                acc0 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x0h.x, (int32_t)x0h.y}, acc0);
                if (cnt > 16) {
                    uint2 x1l = sm_xq[cb][kb][half][16 + col];
                    uint2 x1h = sm_xq[cb][kb][2 + half][16 + col];
                    acc1 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x1l.x, (int32_t)x1l.y}, acc1);
                    acc1 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x1h.x, (int32_t)x1h.y}, acc1);
                }
                if (cnt > 32) {
                    uint2 x2l = sm_xq[cb][kb][half][32 + col];
                    uint2 x2h = sm_xq[cb][kb][2 + half][32 + col];
                    acc2 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x2l.x, (int32_t)x2l.y}, acc2);
                    acc2 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x2h.x, (int32_t)x2h.y}, acc2);
                }
                if (cnt > 48) {
                    uint2 x3l = sm_xq[cb][kb][half][48 + col];
                    uint2 x3h = sm_xq[cb][kb][2 + half][48 + col];
                    acc3 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x3l.x, (int32_t)x3l.y}, acc3);
                    acc3 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x3h.x, (int32_t)x3h.y}, acc3);
                }
            }
            if (b0 + 2 < nblk) {
                commit_b(nb);
                __syncthreads();
            }
        }
        __syncthreads();

        int r_out = row_base + m_off + half * 8;
        auto store_slot = [&](int slot_idx, wmma_f8_v acc) {
            if (slot_idx >= cnt) return;
            int pr = sm_pair[slot_idx];
            float wt = sm_wt[slot_idx] * (1.0f / 32.0f);
            if (out_f32 != nullptr) {
                int tok = pr / topk;
                float* dst = out_f32 + (size_t)tok * (size_t)n_embd + (size_t)r_out;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (r_out + i < n_embd) atomicAdd(dst + i, wt * acc[i]);
                }
            } else {
                size_t ob = (size_t)pr * n_embd + (size_t)r_out;
                if (((n_embd & 7) == 0) && r_out + 8 <= n_embd) {
                    __half2 p0 = __halves2half2(__float2half(wt * acc[0]), __float2half(wt * acc[1]));
                    __half2 p1 = __halves2half2(__float2half(wt * acc[2]), __float2half(wt * acc[3]));
                    __half2 p2 = __halves2half2(__float2half(wt * acc[4]), __float2half(wt * acc[5]));
                    __half2 p3 = __halves2half2(__float2half(wt * acc[6]), __float2half(wt * acc[7]));
                    uint4 pk = make_uint4(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1), *reinterpret_cast<uint32_t*>(&p2), *reinterpret_cast<uint32_t*>(&p3));
                    *reinterpret_cast<uint4*>(slots_f16 + ob) = pk;
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (r_out + i < n_embd) slots_f16[ob + i] = __float2half(wt * acc[i]);
                    }
                }
            }
        };
        store_slot(col, acc0);
        store_slot(16 + col, acc1);
        store_slot(32 + col, acc2);
        store_slot(48 + col, acc3);
        __syncthreads();
    }
}

__launch_bounds__(256, 2)
__global__ void rad_rocm_moe_gu_act_grouped_fp8_128_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const uint8_t* __restrict__ xq_fp8_g,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_n_act,
    const int* __restrict__ d_tasks,
    uint8_t* __restrict__ act_fp8,
    int n_ff, int k_dim, int act_kind, int gz)
{
    int z_id, row_base, ai, p0, p1;
    if (d_tasks != nullptr) {
        z_id = 0;
        row_base = blockIdx.x * 128;
        int tid_task = blockIdx.y;
        if (tid_task >= d_tasks[0]) return;
        ai = d_tasks[4 + tid_task * 3 + 0];
        p0 = d_tasks[4 + tid_task * 3 + 1];
        p1 = d_tasks[4 + tid_task * 3 + 2];
    } else {
        ai = blockIdx.y;
        if (ai >= d_n_act[0]) return;
        z_id = blockIdx.x % gz;
        row_base = (blockIdx.x / gz) * 128;
        p0 = d_exp_offsets[ai];
        p1 = d_exp_offsets[ai + 1];
    }
    if (row_base >= n_ff || p0 >= p1) return;
    int eid = d_act_exps[ai];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int m_off = warp * 16;

    int nblk = k_dim >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg = w_gate_exps + (size_t)eid * ebytes;
    const uint8_t* wu = w_up_exps + (size_t)eid * ebytes;

    __shared__ __align__(16) union {
        struct {
            uint4 wg[2][2][128];
            uint4 wu[2][2][128];
            __half dg[2][2][128];
            __half du[2][2][128];
            uint2 xq[2][2][4][64];
        } k;
        uint8_t act[64][144];
    } sm;

    int r_w = tid >> 1;
    int kb_w = tid & 1;
    int r_g = min(row_base + r_w, n_ff - 1);
    const uint4* gq_r = reinterpret_cast<const uint4*>(wg + (size_t)r_g * rbytes);
    const __half* gd_r = reinterpret_cast<const __half*>(wg + (size_t)r_g * rbytes + (size_t)nblk * 16u);
    const uint4* uq_r = reinterpret_cast<const uint4*>(wu + (size_t)r_g * rbytes);
    const __half* ud_r = reinterpret_cast<const __half*>(wu + (size_t)r_g * rbytes + (size_t)nblk * 16u);
    bool is_x = (tid < 128);
    int r_x = tid >> 1;

    for (int cur = p0 + z_id * 64; cur < p1; cur += gz * 64) {
        int cnt = min(64, p1 - cur);
        bool x_ok = is_x && (r_x < cnt);
        const uint4* xq_r = reinterpret_cast<const uint4*>(xq_fp8_g + (size_t)(cur + (x_ok ? r_x : 0)) * (size_t)k_dim);

        uint4 p_wg = make_uint4(0u, 0u, 0u, 0u), p_wu = make_uint4(0u, 0u, 0u, 0u);
        __half p_dg = __float2half(0.0f), p_du = __float2half(0.0f);
        uint4 p_x0 = make_uint4(0u, 0u, 0u, 0u), p_x1 = make_uint4(0u, 0u, 0u, 0u);

        auto prefetch_b = [&](int b0_v) {
            int bi = b0_v + kb_w;
            p_wg = gq_r[bi];
            p_dg = gd_r[bi];
            p_wu = uq_r[bi];
            p_du = ud_r[bi];
            if (is_x) {
                if (x_ok) {
                    p_x0 = xq_r[bi * 2 + 0];
                    p_x1 = xq_r[bi * 2 + 1];
                } else {
                    p_x0 = make_uint4(0u, 0u, 0u, 0u);
                    p_x1 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto commit_b = [&](int buf) {
            sm.k.wg[buf][kb_w][r_w] = p_wg;
            sm.k.dg[buf][kb_w][r_w] = p_dg;
            sm.k.wu[buf][kb_w][r_w] = p_wu;
            sm.k.du[buf][kb_w][r_w] = p_du;
            if (is_x) {
                sm.k.xq[buf][kb_w][0][r_x] = make_uint2(p_x0.x, p_x0.y);
                sm.k.xq[buf][kb_w][1][r_x] = make_uint2(p_x0.z, p_x0.w);
                sm.k.xq[buf][kb_w][2][r_x] = make_uint2(p_x1.x, p_x1.y);
                sm.k.xq[buf][kb_w][3][r_x] = make_uint2(p_x1.z, p_x1.w);
            }
        };

        wmma_f8_v ag0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f8_v ag2 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, ag3 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f8_v au0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f8_v au2 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, au3 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

        prefetch_b(0);
        commit_b(0);
        __syncthreads();

        if (cnt > 48) {
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
                int cb = step & 1, nb = cb ^ 1;
                if (b0 + 2 < nblk) prefetch_b(b0 + 2);
#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    uint4 qg = sm.k.wg[cb][kb][m_off + col];
                    float dsg = __half2float(sm.k.dg[cb][kb][m_off + col]) * 64.0f;
                    float n8g = -8.0f * dsg;
                    uint32_t wg0 = half ? qg.z : qg.x, wg1 = half ? qg.w : qg.y;
                    uint4 qu = sm.k.wu[cb][kb][m_off + col];
                    float dsu = __half2float(sm.k.du[cb][kb][m_off + col]) * 64.0f;
                    float n8u = -8.0f * dsu;
                    uint32_t wu0 = half ? qu.z : qu.x, wu1 = half ? qu.w : qu.y;
                    {
                        wmma_i2_v ag_lo = {q4p_u32_lo_fp8(wg0, dsg, n8g), q4p_u32_lo_fp8(wg1, dsg, n8g)};
                        wmma_i2_v au_lo = {q4p_u32_lo_fp8(wu0, dsu, n8u), q4p_u32_lo_fp8(wu1, dsu, n8u)};
                        uint2 x0l = sm.k.xq[cb][kb][half][col], x1l = sm.k.xq[cb][kb][half][16 + col];
                        uint2 x2l = sm.k.xq[cb][kb][half][32 + col], x3l = sm.k.xq[cb][kb][half][48 + col];
                        wmma_i2_v b0l = {(int32_t)x0l.x, (int32_t)x0l.y}, b1l = {(int32_t)x1l.x, (int32_t)x1l.y};
                        wmma_i2_v b2l = {(int32_t)x2l.x, (int32_t)x2l.y}, b3l = {(int32_t)x3l.x, (int32_t)x3l.y};
                        ag0 = rad_wmma_f32_16x16x16_fp8(ag_lo, b0l, ag0); ag1 = rad_wmma_f32_16x16x16_fp8(ag_lo, b1l, ag1);
                        ag2 = rad_wmma_f32_16x16x16_fp8(ag_lo, b2l, ag2); ag3 = rad_wmma_f32_16x16x16_fp8(ag_lo, b3l, ag3);
                        au0 = rad_wmma_f32_16x16x16_fp8(au_lo, b0l, au0); au1 = rad_wmma_f32_16x16x16_fp8(au_lo, b1l, au1);
                        au2 = rad_wmma_f32_16x16x16_fp8(au_lo, b2l, au2); au3 = rad_wmma_f32_16x16x16_fp8(au_lo, b3l, au3);
                    }
                    {
                        wmma_i2_v ag_hi = {q4p_u32_lo_fp8(wg0 >> 4, dsg, n8g), q4p_u32_lo_fp8(wg1 >> 4, dsg, n8g)};
                        wmma_i2_v au_hi = {q4p_u32_lo_fp8(wu0 >> 4, dsu, n8u), q4p_u32_lo_fp8(wu1 >> 4, dsu, n8u)};
                        uint2 x0h = sm.k.xq[cb][kb][2 + half][col], x1h = sm.k.xq[cb][kb][2 + half][16 + col];
                        uint2 x2h = sm.k.xq[cb][kb][2 + half][32 + col], x3h = sm.k.xq[cb][kb][2 + half][48 + col];
                        wmma_i2_v b0h = {(int32_t)x0h.x, (int32_t)x0h.y}, b1h = {(int32_t)x1h.x, (int32_t)x1h.y};
                        wmma_i2_v b2h = {(int32_t)x2h.x, (int32_t)x2h.y}, b3h = {(int32_t)x3h.x, (int32_t)x3h.y};
                        ag0 = rad_wmma_f32_16x16x16_fp8(ag_hi, b0h, ag0); ag1 = rad_wmma_f32_16x16x16_fp8(ag_hi, b1h, ag1);
                        ag2 = rad_wmma_f32_16x16x16_fp8(ag_hi, b2h, ag2); ag3 = rad_wmma_f32_16x16x16_fp8(ag_hi, b3h, ag3);
                        au0 = rad_wmma_f32_16x16x16_fp8(au_hi, b0h, au0); au1 = rad_wmma_f32_16x16x16_fp8(au_hi, b1h, au1);
                        au2 = rad_wmma_f32_16x16x16_fp8(au_hi, b2h, au2); au3 = rad_wmma_f32_16x16x16_fp8(au_hi, b3h, au3);
                    }
                }
                if (b0 + 2 < nblk) { commit_b(nb); __syncthreads(); }
            }
        } else {
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
                int cb = step & 1, nb = cb ^ 1;
                if (b0 + 2 < nblk) prefetch_b(b0 + 2);
#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    uint4 qg = sm.k.wg[cb][kb][m_off + col];
                    float dsg = __half2float(sm.k.dg[cb][kb][m_off + col]) * 64.0f;
                    float n8g = -8.0f * dsg;
                    uint32_t wg0 = half ? qg.z : qg.x, wg1 = half ? qg.w : qg.y;
                    wmma_i2_v ag_lo = {q4p_u32_lo_fp8(wg0, dsg, n8g), q4p_u32_lo_fp8(wg1, dsg, n8g)};
                    wmma_i2_v ag_hi = {q4p_u32_lo_fp8(wg0 >> 4, dsg, n8g), q4p_u32_lo_fp8(wg1 >> 4, dsg, n8g)};
                    uint4 qu = sm.k.wu[cb][kb][m_off + col];
                    float dsu = __half2float(sm.k.du[cb][kb][m_off + col]) * 64.0f;
                    float n8u = -8.0f * dsu;
                    uint32_t wu0 = half ? qu.z : qu.x, wu1 = half ? qu.w : qu.y;
                    wmma_i2_v au_lo = {q4p_u32_lo_fp8(wu0, dsu, n8u), q4p_u32_lo_fp8(wu1, dsu, n8u)};
                    wmma_i2_v au_hi = {q4p_u32_lo_fp8(wu0 >> 4, dsu, n8u), q4p_u32_lo_fp8(wu1 >> 4, dsu, n8u)};
                    {
                        uint2 x0l = sm.k.xq[cb][kb][half][col], x0h = sm.k.xq[cb][kb][2 + half][col];
                        wmma_i2_v b0l = {(int32_t)x0l.x, (int32_t)x0l.y}, b0h = {(int32_t)x0h.x, (int32_t)x0h.y};
                        ag0 = rad_wmma_f32_16x16x16_fp8(ag_lo, b0l, ag0); ag0 = rad_wmma_f32_16x16x16_fp8(ag_hi, b0h, ag0);
                        au0 = rad_wmma_f32_16x16x16_fp8(au_lo, b0l, au0); au0 = rad_wmma_f32_16x16x16_fp8(au_hi, b0h, au0);
                    }
                    if (cnt > 16) {
                        uint2 x1l = sm.k.xq[cb][kb][half][16 + col], x1h = sm.k.xq[cb][kb][2 + half][16 + col];
                        wmma_i2_v b1l = {(int32_t)x1l.x, (int32_t)x1l.y}, b1h = {(int32_t)x1h.x, (int32_t)x1h.y};
                        ag1 = rad_wmma_f32_16x16x16_fp8(ag_lo, b1l, ag1); ag1 = rad_wmma_f32_16x16x16_fp8(ag_hi, b1h, ag1);
                        au1 = rad_wmma_f32_16x16x16_fp8(au_lo, b1l, au1); au1 = rad_wmma_f32_16x16x16_fp8(au_hi, b1h, au1);
                    }
                    if (cnt > 32) {
                        uint2 x2l = sm.k.xq[cb][kb][half][32 + col], x2h = sm.k.xq[cb][kb][2 + half][32 + col];
                        wmma_i2_v b2l = {(int32_t)x2l.x, (int32_t)x2l.y}, b2h = {(int32_t)x2h.x, (int32_t)x2h.y};
                        ag2 = rad_wmma_f32_16x16x16_fp8(ag_lo, b2l, ag2); ag2 = rad_wmma_f32_16x16x16_fp8(ag_hi, b2h, ag2);
                        au2 = rad_wmma_f32_16x16x16_fp8(au_lo, b2l, au2); au2 = rad_wmma_f32_16x16x16_fp8(au_hi, b2h, au2);
                    }
                }
                if (b0 + 2 < nblk) { commit_b(nb); __syncthreads(); }
            }
        }
        __syncthreads();

        const float inv_sc = 1.0f / 256.0f;
        int c_off = m_off + half * 8;
        auto pack_tok = [&](int tok, wmma_f8_v gv, wmma_f8_v uv) {
            if (tok >= cnt) return;
            float y[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float g = gv[i] * inv_sc;
                float u = uv[i] * inv_sc;
                float act = (act_kind == 1)
                    ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
                    : (g / (1.0f + __expf(-g)));
                y[i] = fminf(fmaxf(act * u * 0.5f, -448.0f), 448.0f);
            }
            int32_t p0 = rad_pack4_fp8(y[0], y[1], y[2], y[3]);
            int32_t p1 = rad_pack4_fp8(y[4], y[5], y[6], y[7]);
            *reinterpret_cast<uint2*>(&sm.act[tok][c_off]) = make_uint2((uint32_t)p0, (uint32_t)p1);
        };
        pack_tok(col, ag0, au0);
        pack_tok(16 + col, ag1, au1);
        pack_tok(32 + col, ag2, au2);
        pack_tok(48 + col, ag3, au3);
        __syncthreads();

        int c16 = (tid & 7) << 4;
        for (int t = tid >> 3; t < cnt; t += 32) {
            *reinterpret_cast<uint4*>(act_fp8 + (size_t)(cur + t) * (size_t)n_ff + (size_t)row_base + c16) =
                *reinterpret_cast<const uint4*>(&sm.act[t][c16]);
        }
        __syncthreads();
    }
}

__launch_bounds__(256, 3)
__global__ void rad_rocm_moe_dn_grouped_fp8_128_k(
    const uint8_t* __restrict__ w_down_exps,
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    const int* __restrict__ d_tasks,
    __half* __restrict__ slots_f16,
    int n_embd, int n_ff, int gz)
{
    int z_id, row_base, ai, p0, p1;
    if (d_tasks != nullptr) {
        z_id = 0;
        row_base = blockIdx.x * 128;
        int tid_task = blockIdx.y;
        if (tid_task >= d_tasks[0]) return;
        ai = d_tasks[4 + tid_task * 3 + 0];
        p0 = d_tasks[4 + tid_task * 3 + 1];
        p1 = d_tasks[4 + tid_task * 3 + 2];
    } else {
        ai = blockIdx.y;
        if (ai >= d_n_act[0]) return;
        z_id = blockIdx.x % gz;
        row_base = (blockIdx.x / gz) * 128;
        p0 = d_exp_offsets[ai];
        p1 = d_exp_offsets[ai + 1];
    }
    if (row_base >= n_embd || p0 >= p1) return;
    int eid = d_act_exps[ai];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int m_off = warp * 16;

    int nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_embd * rbytes;
    const uint8_t* wd = w_down_exps + (size_t)eid * ebytes;

    __shared__ __align__(16) union {
        struct {
            uint4 w[2][2][129];
            __half d[2][2][129];
            uint2 xq[2][2][4][65];
        } k;
        __half out[64][136];
    } sm;
    __shared__ int sm_pair[64];
    __shared__ float sm_wt[64];

    int r_c = tid >> 1;
    int kb_c = tid & 1;
    int r_g = min(row_base + r_c, n_embd - 1);
    const uint4* wq_r = reinterpret_cast<const uint4*>(wd + (size_t)r_g * rbytes);
    const __half* wd_r = reinterpret_cast<const __half*>(wd + (size_t)r_g * rbytes + (size_t)nblk * 16u);
    bool is_x = (tid < 128);
    int r_x = tid >> 1;

    for (int cur = p0 + z_id * 64; cur < p1; cur += gz * 64) {
        int cnt = min(64, p1 - cur);
        if (tid < 64) {
            int pr = (tid < cnt) ? d_exp_pairs[cur + tid] : d_exp_pairs[cur];
            sm_pair[tid] = pr;
            sm_wt[tid] = (tid < cnt) ? d_wtop[pr] : 0.0f;
        }
        __syncthreads();

        wmma_f8_v acc0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f8_v acc1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f8_v acc2 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        wmma_f8_v acc3 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        bool ok0 = is_x && (r_x < cnt);
        const uint4* xp0 = reinterpret_cast<const uint4*>(act_fp8 + (size_t)(cur + (ok0 ? r_x : 0)) * (size_t)n_ff);

        uint4 pw = make_uint4(0u, 0u, 0u, 0u);
        __half pd = __float2half(0.0f);
        uint4 px0 = make_uint4(0u, 0u, 0u, 0u), px1 = make_uint4(0u, 0u, 0u, 0u);
        auto prefetch_b = [&](int b0_v) {
            int bi = b0_v + kb_c;
            pw = wq_r[bi];
            pd = wd_r[bi];
            if (is_x) {
                if (ok0) {
                    px0 = xp0[bi * 2 + 0];
                    px1 = xp0[bi * 2 + 1];
                } else {
                    px0 = make_uint4(0u, 0u, 0u, 0u);
                    px1 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto commit_b = [&](int buf) {
            sm.k.w[buf][kb_c][r_c] = pw;
            sm.k.d[buf][kb_c][r_c] = pd;
            if (is_x) {
                sm.k.xq[buf][kb_c][0][r_x] = make_uint2(px0.x, px0.y);
                sm.k.xq[buf][kb_c][1][r_x] = make_uint2(px0.z, px0.w);
                sm.k.xq[buf][kb_c][2][r_x] = make_uint2(px1.x, px1.y);
                sm.k.xq[buf][kb_c][3][r_x] = make_uint2(px1.z, px1.w);
            }
        };

        prefetch_b(0);
        commit_b(0);
        __syncthreads();

        if (cnt > 48) {
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
                int cb = step & 1, nb = cb ^ 1;
                if (b0 + 2 < nblk) prefetch_b(b0 + 2);
#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    uint2 w2 = reinterpret_cast<const uint2*>(&sm.k.w[cb][kb][m_off + col])[half];
                    float ds = __half2float(sm.k.d[cb][kb][m_off + col]) * 64.0f;
                    float n8_ds = -8.0f * ds;
                    wmma_i2_v a_lo = {q4p_u32_lo_fp8(w2.x, ds, n8_ds), q4p_u32_lo_fp8(w2.y, ds, n8_ds)};
                    wmma_i2_v a_hi = {q4p_u32_lo_fp8(w2.x >> 4, ds, n8_ds), q4p_u32_lo_fp8(w2.y >> 4, ds, n8_ds)};
                    uint2 x0l = sm.k.xq[cb][kb][half][col], x0h = sm.k.xq[cb][kb][2 + half][col];
                    uint2 x1l = sm.k.xq[cb][kb][half][16 + col], x1h = sm.k.xq[cb][kb][2 + half][16 + col];
                    uint2 x2l = sm.k.xq[cb][kb][half][32 + col], x2h = sm.k.xq[cb][kb][2 + half][32 + col];
                    uint2 x3l = sm.k.xq[cb][kb][half][48 + col], x3h = sm.k.xq[cb][kb][2 + half][48 + col];
                    rad_s_setprio(1);
                    rad_sched_barrier();
                    acc0 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x0l.x, (int32_t)x0l.y}, acc0);
                    acc0 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x0h.x, (int32_t)x0h.y}, acc0);
                    acc1 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x1l.x, (int32_t)x1l.y}, acc1);
                    acc1 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x1h.x, (int32_t)x1h.y}, acc1);
                    acc2 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x2l.x, (int32_t)x2l.y}, acc2);
                    acc2 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x2h.x, (int32_t)x2h.y}, acc2);
                    acc3 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x3l.x, (int32_t)x3l.y}, acc3);
                    acc3 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x3h.x, (int32_t)x3h.y}, acc3);
                    rad_sched_barrier();
                    rad_s_setprio(0);
                }
                if (b0 + 2 < nblk) { commit_b(nb); __syncthreads(); }
            }
        } else {
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
                int cb = step & 1, nb = cb ^ 1;
                if (b0 + 2 < nblk) prefetch_b(b0 + 2);
#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    uint2 w2 = reinterpret_cast<const uint2*>(&sm.k.w[cb][kb][m_off + col])[half];
                    float ds = __half2float(sm.k.d[cb][kb][m_off + col]) * 64.0f;
                    float n8_ds = -8.0f * ds;
                    wmma_i2_v a_lo = {q4p_u32_lo_fp8(w2.x, ds, n8_ds), q4p_u32_lo_fp8(w2.y, ds, n8_ds)};
                    wmma_i2_v a_hi = {q4p_u32_lo_fp8(w2.x >> 4, ds, n8_ds), q4p_u32_lo_fp8(w2.y >> 4, ds, n8_ds)};
                    uint2 x0l = sm.k.xq[cb][kb][half][col], x0h = sm.k.xq[cb][kb][2 + half][col];
                    acc0 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x0l.x, (int32_t)x0l.y}, acc0);
                    acc0 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x0h.x, (int32_t)x0h.y}, acc0);
                    if (cnt > 16) {
                        uint2 x1l = sm.k.xq[cb][kb][half][16 + col], x1h = sm.k.xq[cb][kb][2 + half][16 + col];
                        acc1 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x1l.x, (int32_t)x1l.y}, acc1);
                        acc1 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x1h.x, (int32_t)x1h.y}, acc1);
                    }
                    if (cnt > 32) {
                        uint2 x2l = sm.k.xq[cb][kb][half][32 + col], x2h = sm.k.xq[cb][kb][2 + half][32 + col];
                        acc2 = rad_wmma_f32_16x16x16_fp8(a_lo, wmma_i2_v{(int32_t)x2l.x, (int32_t)x2l.y}, acc2);
                        acc2 = rad_wmma_f32_16x16x16_fp8(a_hi, wmma_i2_v{(int32_t)x2h.x, (int32_t)x2h.y}, acc2);
                    }
                }
                if (b0 + 2 < nblk) { commit_b(nb); __syncthreads(); }
            }
        }
        __syncthreads();

        int c_off = m_off + half * 8;
        auto stage_slot = [&](int slot_idx, wmma_f8_v acc) {
            if (slot_idx >= cnt) return;
            float wt = sm_wt[slot_idx] * (1.0f / 32.0f);
            __half2 p0 = __halves2half2(__float2half(wt * acc[0]), __float2half(wt * acc[1]));
            __half2 p1 = __halves2half2(__float2half(wt * acc[2]), __float2half(wt * acc[3]));
            __half2 p2 = __halves2half2(__float2half(wt * acc[4]), __float2half(wt * acc[5]));
            __half2 p3 = __halves2half2(__float2half(wt * acc[6]), __float2half(wt * acc[7]));
            *reinterpret_cast<uint4*>(&sm.out[slot_idx][c_off]) = make_uint4(
                *reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1),
                *reinterpret_cast<uint32_t*>(&p2), *reinterpret_cast<uint32_t*>(&p3));
        };
        stage_slot(col, acc0);
        stage_slot(16 + col, acc1);
        stage_slot(32 + col, acc2);
        stage_slot(48 + col, acc3);
        __syncthreads();

        int c8 = (tid & 15) << 3;
        for (int t = tid >> 4; t < cnt; t += 16) {
            int pr = sm_pair[t];
            *reinterpret_cast<uint4*>(slots_f16 + (size_t)pr * (size_t)n_embd + (size_t)row_base + c8) =
                *reinterpret_cast<const uint4*>(&sm.out[t][c8]);
        }
        __syncthreads();
    }
}

extern "C" int rad_rocm_moe_gu_act_grouped_wmma(
    hipStream_t s, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    void* act_q8, int n_ff, int k_dim, int topk, int n_exp, int total_pairs, int act_kind)
{
    g_rocm_moe_act_fp8_tag = nullptr;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    int nblk = k_dim >> 5;
    const w_q8_1_blk* xq_in = reinterpret_cast<const w_q8_1_blk*>(xq);
    w_q8_1_blk* xq_g = (total_pairs >= 256) ? rocm_ensure_moe_xq(s, total_pairs, nblk) : nullptr;
    int gz = (total_pairs >= 49152) ? 4 : ((total_pairs >= 12288) ? 2 : 1);
    if (xq_g != nullptr && rad_rocm_device_is_gfx12() && (nblk & 1) == 0 && act_kind != 3) {
        uint8_t* xq_fp8 = reinterpret_cast<uint8_t*>(xq_g);
        int out_fp8 = ((n_ff & 127) == 0) ? 1 : 0;
        static int use_wl = -1;
        static int use_t128 = -1;
        static int use_gu128 = -1;
        static int wl_chunk = 64;
        if (use_wl < 0) {
            const char* ev = getenv("RAD_MOE_WORKLIST");
            use_wl = (ev && ev[0] == '0') ? 0 : 1;
            const char* e128 = getenv("RAD_MOE_T128");
            use_t128 = (e128 && e128[0] != '0') ? 1 : 0;
            const char* eg128 = getenv("RAD_MOE_GU128");
            use_gu128 = (eg128 && eg128[0] != '0') ? 1 : 0;
            const char* ec = getenv("RAD_MOE_TASK_CHUNK");
            if (ec && atoi(ec) >= 64) wl_chunk = (atoi(ec) + 63) & ~63;
            else if (use_t128) wl_chunk = 128;
        }
        const float* hc_f32 = (topk > 0) ? rad_rocm_get_hc_f32_alias(xq, k_dim, total_pairs / topk) : nullptr;
        if (hc_f32 != nullptr && (k_dim & 7) == 0) {
            rad_rocm_moe_gather_f32_to_fp8_k<<<dim3(total_pairs), dim3(128), 0, s>>>(hc_f32, d_exp_pairs, xq_fp8, k_dim, topk, total_pairs);
        } else {
            rad_rocm_moe_gather_xq_fp8_k<<<dim3(total_pairs), dim3(64), 0, s>>>(xq_in, d_exp_pairs, xq_fp8, nblk, topk, total_pairs);
        }
        static int wl_min_pairs = -1;
        if (wl_min_pairs < 0) {
            const char* ew = getenv("RAD_MOE_WL_MIN_PAIRS");
            wl_min_pairs = (ew && ew[0]) ? atoi(ew) : 2048;
        }
        if (use_wl && total_pairs >= wl_min_pairs) {
            int max_t = gy + (total_pairs + wl_chunk - 1) / wl_chunk + 4;
            int* d_tasks = rocm_ensure_moe_tasks(s, max_t);
            if (d_tasks != nullptr) {
                rad_rocm_moe_build_tasks_k<<<dim3(1), dim3(256), 0, s>>>(d_exp_offsets, d_n_act, d_tasks, max_t, wl_chunk);
                if (use_t128 && wl_chunk >= 128) {
                    rad_rocm_moe_gu_act_grouped_fp8_wmma128_k<<<dim3((n_ff + 31) / 32, max_t, 1), dim3(256), 0, s>>>(
                        w_gate_exps, w_up_exps, xq_fp8,
                        d_act_exps, d_exp_pairs, d_tasks,
                        act_q8, n_ff, k_dim, act_kind, out_fp8);
                } else if (use_gu128 && out_fp8 && (n_ff & 127) == 0) {
                    rad_rocm_moe_gu_act_grouped_fp8_128_k<<<dim3(n_ff / 128, max_t, 1), dim3(256), 0, s>>>(
                        w_gate_exps, w_up_exps, xq_fp8,
                        d_act_exps, d_exp_offsets, d_n_act, d_tasks,
                        reinterpret_cast<uint8_t*>(act_q8), n_ff, k_dim, act_kind, 1);
                } else {
                    rad_rocm_moe_gu_act_grouped_fp8_wmma_k<<<dim3((n_ff + 63) / 64, max_t, 1), dim3(256), 0, s>>>(
                        w_gate_exps, w_up_exps, xq_fp8,
                        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, d_tasks,
                        act_q8, n_ff, k_dim, topk, act_kind, 1, out_fp8);
                }
                if (out_fp8) g_rocm_moe_act_fp8_tag = act_q8;
                return 0;
            }
        }
        static int force_gz1 = -1;
        if (force_gz1 < 0) {
            const char* ev = getenv("RAD_MOE_GZ1");
            force_gz1 = (ev && ev[0] != '0') ? 1 : 0;
        }
        int gz_fp8 = force_gz1 ? 1 : gz;
        if (use_gu128 && out_fp8 && (n_ff & 127) == 0) {
            rad_rocm_moe_gu_act_grouped_fp8_128_k<<<dim3((n_ff / 128) * gz_fp8, gy, 1), dim3(256), 0, s>>>(
                w_gate_exps, w_up_exps, xq_fp8,
                d_act_exps, d_exp_offsets, d_n_act, nullptr,
                reinterpret_cast<uint8_t*>(act_q8), n_ff, k_dim, act_kind, gz_fp8);
        } else {
            rad_rocm_moe_gu_act_grouped_fp8_wmma_k<<<dim3(((n_ff + 63) / 64) * gz_fp8, gy, 1), dim3(256), 0, s>>>(
                w_gate_exps, w_up_exps, xq_fp8,
                d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, nullptr,
                act_q8, n_ff, k_dim, topk, act_kind, gz_fp8, out_fp8);
        }
        if (out_fp8) g_rocm_moe_act_fp8_tag = act_q8;
        return 0;
    }
    int is_g = 0;
    if (xq_g != nullptr) {
        rad_rocm_moe_gather_xq_k<<<dim3(total_pairs), dim3(256), 0, s>>>(xq_in, d_exp_pairs, xq_g, nblk, topk, total_pairs);
        xq_in = xq_g;
        is_g = 1;
    }
    rad_rocm_moe_gu_act_grouped_wmma_k<<<dim3(((n_ff + 63) / 64) * gz, gy, 1), dim3(256), 0, s>>>(
        w_gate_exps, w_up_exps, xq_in,
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        reinterpret_cast<w_q8_1_blk*>(act_q8), n_ff, k_dim, topk, act_kind, is_g, gz);
    return 0;
}

extern "C" int rad_rocm_moe_dn_grouped_wmma(
    hipStream_t s, const uint8_t* w_down_exps, const void* act_q8, const float* d_wtop,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    float* out_f32, int n_embd, int n_ff, int topk, int n_exp, int total_pairs, int use_wmma)
{
    const void* fp8_tag = g_rocm_moe_act_fp8_tag;
    g_rocm_moe_act_fp8_tag = nullptr;
    int run_fp8 = (fp8_tag == act_q8 && rad_rocm_device_is_gfx12() && (n_ff & 127) == 0) ? 1 : 0;
    __half* slots = rocm_ensure_moe_slots(s, total_pairs, n_embd, (use_wmma || run_fp8) ? 1 : 0);
    if (!slots) return 1;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
    if (run_fp8) {
        static int use_dn_atomic = -1;
        if (use_dn_atomic < 0) {
            const char* ev = getenv("RAD_MOE_DN_ATOMIC");
            use_dn_atomic = (ev && ev[0] != '0') ? 1 : 0;
        }
        int do_atomic = (use_dn_atomic && b_tok >= 64 && topk > 0) ? 1 : 0;
        if (do_atomic) {
            (void)hipMemsetAsync(out_f32, 0, (size_t)b_tok * (size_t)n_embd * sizeof(float), s);
        }
        static int use_dn_wl = -1;
        static int use_dn128 = -1;
        if (use_dn_wl < 0) {
            const char* ev = getenv("RAD_MOE_DN_WORKLIST");
            use_dn_wl = (ev && ev[0] == '0') ? 0 : 1;
            const char* ed128 = getenv("RAD_MOE_DN128");
            use_dn128 = (ed128 && ed128[0] == '0') ? 0 : 1;
        }
        static int dn_wl_min_pairs = -1;
        if (dn_wl_min_pairs < 0) {
            const char* ew = getenv("RAD_MOE_WL_MIN_PAIRS");
            dn_wl_min_pairs = (ew && ew[0]) ? atoi(ew) : 2048;
        }
        if (use_dn_wl && total_pairs >= dn_wl_min_pairs && g_rocm_moe_tasks != nullptr) {
            int max_t = gy + (total_pairs + 63) / 64 + 4;
            if (max_t > g_rocm_moe_tasks_cap) max_t = g_rocm_moe_tasks_cap;
            if (max_t > 0) {
                if (use_dn128 && !do_atomic && (n_embd & 127) == 0) {
                    rad_rocm_moe_dn_grouped_fp8_128_k<<<dim3(n_embd / 128, max_t, 1), dim3(256), 0, s>>>(
                        w_down_exps, reinterpret_cast<const uint8_t*>(act_q8), d_wtop,
                        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, g_rocm_moe_tasks,
                        slots, n_embd, n_ff, 1);
                } else {
                    rad_rocm_moe_dn_grouped_fp8_wmma_k<<<dim3((n_embd + 63) / 64, max_t, 1), dim3(128), 0, s>>>(
                        w_down_exps, reinterpret_cast<const uint8_t*>(act_q8), d_wtop,
                        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, g_rocm_moe_tasks,
                        do_atomic ? nullptr : slots, do_atomic ? out_f32 : nullptr, n_embd, n_ff, topk, 1);
                }
            } else {
                int gz = (total_pairs >= 49152) ? 4 : ((total_pairs >= 12288) ? 2 : 1);
                rad_rocm_moe_dn_grouped_fp8_wmma_k<<<dim3(((n_embd + 63) / 64) * gz, gy, 1), dim3(128), 0, s>>>(
                    w_down_exps, reinterpret_cast<const uint8_t*>(act_q8), d_wtop,
                    d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, nullptr,
                    do_atomic ? nullptr : slots, do_atomic ? out_f32 : nullptr, n_embd, n_ff, topk, gz);
            }
        } else {
            int gz = (total_pairs >= 49152) ? 4 : ((total_pairs >= 12288) ? 2 : 1);
            static int force_gz1 = -1;
            if (force_gz1 < 0) {
                const char* ev = getenv("RAD_MOE_GZ1");
                force_gz1 = (ev && ev[0] != '0') ? 1 : 0;
            }
            int gz_fp8 = force_gz1 ? 1 : gz;
            if (use_dn128 && !do_atomic && (n_embd & 127) == 0) {
                rad_rocm_moe_dn_grouped_fp8_128_k<<<dim3((n_embd / 128) * gz_fp8, gy, 1), dim3(256), 0, s>>>(
                    w_down_exps, reinterpret_cast<const uint8_t*>(act_q8), d_wtop,
                    d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, nullptr,
                    slots, n_embd, n_ff, gz_fp8);
            } else {
                rad_rocm_moe_dn_grouped_fp8_wmma_k<<<dim3(((n_embd + 63) / 64) * gz_fp8, gy, 1), dim3(128), 0, s>>>(
                    w_down_exps, reinterpret_cast<const uint8_t*>(act_q8), d_wtop,
                    d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, nullptr,
                    do_atomic ? nullptr : slots, do_atomic ? out_f32 : nullptr, n_embd, n_ff, topk, gz_fp8);
            }
        }
        if (do_atomic) return 0;
    } else if (use_wmma) {
        int gz = (total_pairs >= 49152) ? 4 : ((total_pairs >= 12288) ? 2 : 1);
        rad_rocm_moe_dn_grouped_wmma_k<<<dim3(((n_embd + 63) / 64) * gz, gy, 1), dim3(128), 0, s>>>(
            w_down_exps, reinterpret_cast<const w_q8_1_blk*>(act_q8), d_wtop,
            d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots, n_embd, n_ff, gz);
    } else {
        static int dn256 = -1;
        if (dn256 < 0) {
            const char* ev = getenv("RAD_MOE_DN256");
            dn256 = (ev && ev[0] == '1') ? 1 : 0;
        }
        if (dn256) {
            rad_rocm_moe_dn_grouped_slots256_k<<<dim3((n_embd + 63) / 64, gy), dim3(256), 0, s>>>(
                w_down_exps, reinterpret_cast<const w_q8_1_blk*>(act_q8), d_wtop,
                d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots, n_embd, n_ff);
        } else {
            static int dn_wm = -1;
            if (dn_wm < 0) {
                const char* ev = getenv("RAD_MOE_DN_WMMA_MIN");
                dn_wm = (ev && ev[0]) ? atoi(ev) : 3;
                if (dn_wm < 2 || dn_wm > 5) dn_wm = 3;
            }
            rad_rocm_moe_dn_grouped_slots_k<<<dim3((n_embd + 63) / 64, gy), dim3(128), 0, s>>>(
                w_down_exps, reinterpret_cast<const w_q8_1_blk*>(act_q8), d_wtop,
                d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots, n_embd, n_ff,
                nullptr, nullptr, nullptr, 0, dn_wm);
        }
    }
    if (g_rocm_moe_defer_out == out_f32 && n_embd == 2048 && topk >= 1 && topk <= 16 && b_tok >= 2) {
        g_rocm_moe_pending_slots = slots;
        g_rocm_moe_pending_out = out_f32;
        g_rocm_moe_pending_topk = topk;
        g_rocm_moe_pending_btok = b_tok;
        g_rocm_moe_defer_out = nullptr;
        return 0;
    }
    g_rocm_moe_defer_out = nullptr;
    rad_rocm_moe_slot_reduce_f16_k<<<dim3(((n_embd >> 2) + 127) / 128, b_tok), dim3(128), 0, s>>>(
        slots, out_f32, n_embd, topk, b_tok);
    return 0;
}

extern "C" int rad_llm_moe_dn_grouped_sh_q4_0(
    hipStream_t s, const uint8_t* w_down_exps, const void* act_q8, const float* d_wtop,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    float* out_f32, int n_embd, int n_ff, int topk, int n_exp, int total_pairs,
    const uint8_t* sh_wd, const void* sh_act_q8, float* sh_out, int sh_b)
{
    int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
    if (b_tok < 2 || !sh_wd || !sh_act_q8 || !sh_out || sh_b <= 0 || (n_embd & 3) != 0 || (n_ff >> 5) > 16) {
        return 1;
    }
    static int fuse_sh = -1;
    if (fuse_sh < 0) {
        const char* ev = getenv("RAD_MOE_FUSE_SHARED");
        fuse_sh = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (!fuse_sh) return 1;
    g_rocm_moe_act_fp8_tag = nullptr;
    __half* slots = rocm_ensure_moe_slots(s, total_pairs, n_embd, 0);
    if (!slots) return 1;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    static int dn_wm_sh = -1;
    if (dn_wm_sh < 0) {
        const char* ev = getenv("RAD_MOE_DN_WMMA_MIN");
        dn_wm_sh = (ev && ev[0]) ? atoi(ev) : 3;
        if (dn_wm_sh < 2 || dn_wm_sh > 5) dn_wm_sh = 3;
    }
    rad_rocm_moe_dn_grouped_slots_k<<<dim3((n_embd + 63) / 64, gy + 1), dim3(128), 0, s>>>(
        w_down_exps, reinterpret_cast<const w_q8_1_blk*>(act_q8), d_wtop,
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots, n_embd, n_ff,
        sh_wd, reinterpret_cast<const w_q8_1_blk*>(sh_act_q8), sh_out, sh_b, dn_wm_sh);
    if (g_rocm_moe_defer_out == out_f32 && n_embd == 2048 && topk >= 1 && topk <= 16 && b_tok >= 2) {
        g_rocm_moe_pending_slots = slots;
        g_rocm_moe_pending_out = out_f32;
        g_rocm_moe_pending_topk = topk;
        g_rocm_moe_pending_btok = b_tok;
        g_rocm_moe_defer_out = nullptr;
        return 0;
    }
    g_rocm_moe_defer_out = nullptr;
    rad_rocm_moe_slot_reduce_f16_k<<<dim3(((n_embd >> 2) + 127) / 128, b_tok), dim3(128), 0, s>>>(
        slots, out_f32, n_embd, topk, b_tok);
    return 0;
}

#if RAD_ROCM_IS_GFX12
typedef __bf16 gdn_h_t;
typedef wmma_bf8_v gdn_wmma_v;
static __device__ __forceinline__ gdn_h_t gdn_f2h(float v) { return (__bf16)v; }
static __device__ __forceinline__ float gdn_h2f(gdn_h_t v) { return (float)v; }
static __device__ __forceinline__ wmma_f8_v gdn_wmma_16x16x16(gdn_wmma_v a, gdn_wmma_v b, wmma_f8_v c) {
    return rad_wmma_f32_16x16x16_bf16(a, b, c);
}
#else
typedef _Float16 gdn_h_t;
typedef wmma_h8_v gdn_wmma_v;
static __device__ __forceinline__ gdn_h_t gdn_f2h(float v) { return (_Float16)v; }
static __device__ __forceinline__ float gdn_h2f(gdn_h_t v) { return (float)v; }
static __device__ __forceinline__ wmma_f8_v gdn_wmma_16x16x16(gdn_wmma_v a, gdn_wmma_v b, wmma_f8_v c) {
    return rad_wmma_f32_16x16x16_f16(a, b, c);
}
#endif

__launch_bounds__(128, 3)
__global__ void rocm_gdn_chunk32_prep_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    uint16_t* __restrict__ W_buf_u,
    uint16_t* __restrict__ U_buf_u,
    uint16_t* __restrict__ Q_buf_u,
    uint16_t* __restrict__ K_buf_u,
    uint16_t* __restrict__ M_buf_u,
    float* __restrict__ decay_buf,
    int n_k_heads, int n_v_heads, int b_cnt, int n_chunks, float eps)
{
    int hv = blockIdx.x;
    int c = blockIdx.y;
    if (c >= n_chunks || hv >= n_v_heads) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = wid >> 1;
    int wn = wid & 1;

    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * 128;
    int v_dim = n_v_heads * 128;
    int conv_dim = q_dim * 2 + v_dim;
    int t0 = c * 32;
    int ct = min(32, b_cnt - t0);
    float q_scale = rsqrtf(128.0f);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];

    __shared__ __align__(16) gdn_h_t sm_k[32][136];
    __shared__ __align__(16) gdn_h_t sm_kt[128][40];
    __shared__ __align__(16) union {
        gdn_h_t q[32][136];
        struct {
            float A[32][33];
            float T[32][33];
        } at;
    } sm_u;
    __shared__ __align__(16) gdn_h_t sm_Th[32][40];
    __shared__ float sm_g[32];
    __shared__ float sm_G[32];
    __shared__ float sm_beta[32];
    __shared__ float sm_eg[32];
    __shared__ float sm_beg[32];
    __shared__ float sm_eg_k[32];

    for (int i = wid; i < 32; i += 4) {
        if (i < ct) {
            const float* qt = qkv_conv + (size_t)(t0 + i) * conv_dim;
            float4 qv = reinterpret_cast<const float4*>(qt + (size_t)hk * 128u)[lane];
            float4 kv = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * 128u)[lane];
            float qq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
            float kk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qq += __shfl_xor(qq, off, 32);
                kk += __shfl_xor(kk, off, 32);
            }
            float inv_q = rsqrtf(qq + eps) * q_scale;
            float inv_k = rsqrtf(kk + eps);
            gdn_h_t* qp = sm_u.q[i] + lane * 4;
            gdn_h_t* kp = sm_k[i] + lane * 4;
            qp[0] = gdn_f2h(qv.x * inv_q); qp[1] = gdn_f2h(qv.y * inv_q);
            qp[2] = gdn_f2h(qv.z * inv_q); qp[3] = gdn_f2h(qv.w * inv_q);
            kp[0] = gdn_f2h(kv.x * inv_k); kp[1] = gdn_f2h(kv.y * inv_k);
            kp[2] = gdn_f2h(kv.z * inv_k); kp[3] = gdn_f2h(kv.w * inv_k);
            if (lane == 0) {
                float a_in = alpha[(size_t)(t0 + i) * n_v_heads + hv] + dt_b;
                float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
                sm_g[i] = fminf(sa * sp, 0.0f);
                sm_beta[i] = 1.0f / (1.0f + __expf(-beta[(size_t)(t0 + i) * n_v_heads + hv]));
            }
        } else {
            gdn_h_t* qp = sm_u.q[i] + lane * 4;
            gdn_h_t* kp = sm_k[i] + lane * 4;
            qp[0] = gdn_f2h(0.0f); qp[1] = gdn_f2h(0.0f); qp[2] = gdn_f2h(0.0f); qp[3] = gdn_f2h(0.0f);
            kp[0] = gdn_f2h(0.0f); kp[1] = gdn_f2h(0.0f); kp[2] = gdn_f2h(0.0f); kp[3] = gdn_f2h(0.0f);
            if (lane == 0) { sm_g[i] = 0.0f; sm_beta[i] = 0.0f; }
        }
    }
    __syncthreads();

    if (wid == 0) {
        float acc = sm_g[lane];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up(acc, off, 32);
            if (lane >= off) acc += up;
        }
        sm_G[lane] = acc;
        float G_end = __shfl(acc, ct - 1, 32);
        if (lane == 0) { decay_buf[(size_t)hv * n_chunks + c] = __expf(fmaxf(G_end, -80.0f)); }
        float eg = (lane < ct) ? __expf(fmaxf(acc, -80.0f)) : 0.0f;
        sm_eg[lane] = eg;
        sm_beg[lane] = sm_beta[lane] * eg;
        sm_eg_k[lane] = (lane < ct) ? __expf(fmaxf(G_end - acc, -80.0f)) : 0.0f;
    }
    __syncthreads();

    size_t ch_idx = (size_t)hv * n_chunks + c;
    gdn_h_t* W_out = reinterpret_cast<gdn_h_t*>(W_buf_u) + ch_idx * 4096u;
    gdn_h_t* U_out = reinterpret_cast<gdn_h_t*>(U_buf_u) + ch_idx * 4096u;
    gdn_h_t* Q_out = reinterpret_cast<gdn_h_t*>(Q_buf_u) + ch_idx * 4096u;
    gdn_h_t* K_out = reinterpret_cast<gdn_h_t*>(K_buf_u) + ch_idx * 4096u;
    gdn_h_t* M_out = reinterpret_cast<gdn_h_t*>(M_buf_u) + ch_idx * 1024u;

#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        int idx = k * 128 + tid;
        int r = idx >> 4;
        int c8 = (idx & 15) << 3;
        float egi = sm_eg[r];
        float egki = sm_eg_k[r];
        gdn_h_t q8[8], k8[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            q8[j] = gdn_f2h(gdn_h2f(sm_u.q[r][c8 + j]) * egi);
            k8[j] = gdn_f2h(gdn_h2f(sm_k[r][c8 + j]) * egki);
        }
        reinterpret_cast<uint4*>(Q_out)[idx] = *reinterpret_cast<const uint4*>(q8);
        reinterpret_cast<uint4*>(K_out)[idx] = *reinterpret_cast<const uint4*>(k8);
    }

    int m0 = wm * 16;
    int n0 = wn * 16;
    wmma_f8_v ak = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v mq = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    for (int kk = 0; kk < 128; kk += 16) {
        wmma_h16_v ak_a = rad_gfx11_load_h16(&sm_k[m0 + src_a][kk]);
        wmma_h16_v ak_b = rad_gfx11_load_h16(&sm_k[n0 + col][kk]);
        wmma_h16_v mq_a = rad_gfx11_load_h16(&sm_u.q[m0 + src_a][kk]);
        ak = rad_wmma_f32_16x16x16_f16_gfx11(ak_a, ak_b, ak);
        mq = rad_wmma_f32_16x16x16_f16_gfx11(mq_a, ak_b, mq);
    }
#else
    for (int kk = 0; kk < 128; kk += 16) {
        gdn_wmma_v ak_a, ak_b, mq_a;
        *reinterpret_cast<uint4*>(&ak_a) = *reinterpret_cast<const uint4*>(&sm_k[m0 + col][kk + half * 8]);
        *reinterpret_cast<uint4*>(&ak_b) = *reinterpret_cast<const uint4*>(&sm_k[n0 + col][kk + half * 8]);
        *reinterpret_cast<uint4*>(&mq_a) = *reinterpret_cast<const uint4*>(&sm_u.q[m0 + col][kk + half * 8]);
        ak = gdn_wmma_16x16x16(ak_a, ak_b, ak);
        mq = gdn_wmma_16x16x16(mq_a, ak_b, mq);
    }
#endif
    __syncthreads();

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        int i = m0 + half * 8 + r;
        int j = n0 + col;
        if (j <= i && i < ct) {
            float eg = __expf(fmaxf(sm_G[i] - sm_G[j], -80.0f));
            sm_u.at.A[i][j] = (j < i) ? (sm_beta[i] * eg * ak[r]) : 0.0f;
            sm_Th[i][j] = gdn_f2h(eg * mq[r]);
        } else {
            sm_u.at.A[i][j] = 0.0f;
            sm_Th[i][j] = gdn_f2h(0.0f);
        }
    }
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        int idx = k * 128 + tid;
        int r = idx >> 4;
        int c8 = (idx & 15) << 3;
        float begi = sm_beg[r];
#pragma unroll
        for (int j = 0; j < 8; ++j) sm_kt[c8 + j][r] = gdn_f2h(gdn_h2f(sm_k[r][c8 + j]) * begi);
    }
    __syncthreads();
    reinterpret_cast<uint4*>(M_out)[tid] = *reinterpret_cast<const uint4*>(&sm_Th[tid >> 2][(tid & 3) << 3]);
    __syncthreads();

    if (wid < 2 && lane < 16) {
        int off = wid * 16;
        int j = lane;
        for (int i = 0; i < 16; ++i) {
            float tv = 0.0f;
            if (i == j) tv = 1.0f;
            else if (i > j) {
                float s = 0.0f;
                for (int m = j; m < i; ++m) s = fmaf(sm_u.at.A[off + i][off + m], sm_u.at.T[off + m][off + j], s);
                tv = -s;
            }
            sm_u.at.T[off + i][off + j] = tv;
            sm_Th[off + i][off + j] = gdn_f2h(tv);
        }
    } else if (wid == 2) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx = k * 32 + lane;
            sm_Th[idx >> 4][16 + (idx & 15)] = gdn_f2h(0.0f);
        }
    }
    __syncthreads();

#pragma unroll
    for (int e = 0; e < 2; ++e) {
        int idx = e * 128 + tid;
        int r = idx >> 4;
        int c16 = idx & 15;
        float s = 0.0f;
        for (int m = c16; m < 16; ++m) s = fmaf(sm_u.at.A[16 + r][m], sm_u.at.T[m][c16], s);
        sm_u.at.T[r][16 + c16] = s;
    }
    __syncthreads();

#pragma unroll
    for (int e = 0; e < 2; ++e) {
        int idx = e * 128 + tid;
        int r = idx >> 4;
        int c16 = idx & 15;
        float s = 0.0f;
        for (int m = 0; m <= r; ++m) s = fmaf(sm_u.at.T[16 + r][16 + m], sm_u.at.T[m][16 + c16], s);
        sm_Th[16 + r][c16] = gdn_f2h(-s);
    }
    __syncthreads();

#if !RAD_ROCM_IS_GFX11
    gdn_wmma_v th_a0, th_a1;
    *reinterpret_cast<uint4*>(&th_a0) = *reinterpret_cast<const uint4*>(&sm_Th[m0 + col][half * 8]);
    *reinterpret_cast<uint4*>(&th_a1) = *reinterpret_cast<const uint4*>(&sm_Th[m0 + col][16 + half * 8]);
#endif
#pragma unroll
    for (int ds = 0; ds < 4; ++ds) {
        int d0 = wn * 64 + ds * 16;
        wmma_f8_v wa = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if RAD_ROCM_IS_GFX11
        for (int kk = 0; kk < 32; kk += 16) {
            wmma_h16_v a = rad_gfx11_load_h16(&sm_Th[m0 + src_a][kk]);
            wmma_h16_v b = rad_gfx11_load_h16(&sm_kt[d0 + col][kk]);
            wa = rad_wmma_f32_16x16x16_f16_gfx11(a, b, wa);
        }
#else
        gdn_wmma_v b0, b1;
        *reinterpret_cast<uint4*>(&b0) = *reinterpret_cast<const uint4*>(&sm_kt[d0 + col][half * 8]);
        *reinterpret_cast<uint4*>(&b1) = *reinterpret_cast<const uint4*>(&sm_kt[d0 + col][16 + half * 8]);
        wa = gdn_wmma_16x16x16(th_a0, b0, wa);
        wa = gdn_wmma_16x16x16(th_a1, b1, wa);
#endif
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            sm_u.q[m0 + half * 8 + r][d0 + col] = gdn_f2h(wa[r]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 128 + tid;
        reinterpret_cast<uint4*>(W_out)[idx] = *reinterpret_cast<const uint4*>(&sm_u.q[idx >> 4][(idx & 15) << 3]);
    }
    __syncthreads();

    for (int i = wid; i < 32; i += 4) {
        int d4 = lane * 4;
        if (i < ct) {
            const float* vh = qkv_conv + (size_t)(t0 + i) * conv_dim + (size_t)(q_dim * 2) + (size_t)hv * 128u;
            float4 vv = reinterpret_cast<const float4*>(vh)[lane];
            float bi = sm_beta[i];
            sm_kt[d4][i] = gdn_f2h(vv.x * bi);
            sm_kt[d4 + 1][i] = gdn_f2h(vv.y * bi);
            sm_kt[d4 + 2][i] = gdn_f2h(vv.z * bi);
            sm_kt[d4 + 3][i] = gdn_f2h(vv.w * bi);
        } else {
            sm_kt[d4][i] = gdn_f2h(0.0f);
            sm_kt[d4 + 1][i] = gdn_f2h(0.0f);
            sm_kt[d4 + 2][i] = gdn_f2h(0.0f);
            sm_kt[d4 + 3][i] = gdn_f2h(0.0f);
        }
    }
    __syncthreads();

#pragma unroll
    for (int ds = 0; ds < 4; ++ds) {
        int d0 = wn * 64 + ds * 16;
        wmma_f8_v ua = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if RAD_ROCM_IS_GFX11
        for (int kk = 0; kk < 32; kk += 16) {
            wmma_h16_v a = rad_gfx11_load_h16(&sm_Th[m0 + src_a][kk]);
            wmma_h16_v b = rad_gfx11_load_h16(&sm_kt[d0 + col][kk]);
            ua = rad_wmma_f32_16x16x16_f16_gfx11(a, b, ua);
        }
#else
        gdn_wmma_v b0, b1;
        *reinterpret_cast<uint4*>(&b0) = *reinterpret_cast<const uint4*>(&sm_kt[d0 + col][half * 8]);
        *reinterpret_cast<uint4*>(&b1) = *reinterpret_cast<const uint4*>(&sm_kt[d0 + col][16 + half * 8]);
        ua = gdn_wmma_16x16x16(th_a0, b0, ua);
        ua = gdn_wmma_16x16x16(th_a1, b1, ua);
#endif
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            sm_k[m0 + half * 8 + r][d0 + col] = gdn_f2h(ua[r]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx = k * 128 + tid;
        reinterpret_cast<uint4*>(U_out)[idx] = *reinterpret_cast<const uint4*>(&sm_k[idx >> 4][(idx & 15) << 3]);
    }
}

__launch_bounds__(128, 2)
__global__ void rocm_gdn_chunk32_state_wmma_k(
    const uint16_t* __restrict__ W_buf_u,
    const uint16_t* __restrict__ U_buf_u,
    const uint16_t* __restrict__ Q_buf_u,
    const uint16_t* __restrict__ K_buf_u,
    const uint16_t* __restrict__ M_buf_u,
    const float* __restrict__ decay_buf,
    float* __restrict__ ssm_state,
    float* __restrict__ out,
    int n_v_heads, int b_cnt, int n_chunks, int state_f16)
{
    int r_blk = blockIdx.x;
    int hv = blockIdx.y;
    int row0 = r_blk * 32;
    if (hv >= n_v_heads || row0 >= 128) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;

    __shared__ __align__(16) gdn_h_t sm_Sh[32][136];
    __shared__ __align__(16) union {
        gdn_h_t X[32][136];
        gdn_h_t Kt[128][32];
        float O[32][32];
    } sm_u;
    __shared__ __align__(16) gdn_h_t sm_Ut[32][40];
    __shared__ __align__(16) gdn_h_t sm_M[32][40];
    __shared__ int sm_nz;

    if (tid == 0) sm_nz = 0;
    __syncthreads();

    int m0 = wm * 16;
    int n0 = wn * 16;
    int d_off = wn * 64;
    size_t h_off = (size_t)hv * 16384u;
    float s_reg[4][8];
    int local_nz = 0;
    if (state_f16) {
        const _Float16* ssm_h = reinterpret_cast<const _Float16*>(ssm_state);
#pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            int dc = d_off + ds * 16 + col;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = m0 + half * 8 + i;
                float sv = (float)ssm_h[h_off + (size_t)(row0 + r) * 128u + dc];
                if (sv != 0.0f) local_nz = 1;
                s_reg[ds][i] = sv;
                sm_Sh[r][dc] = gdn_f2h(sv);
            }
        }
    } else {
#pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            int dc = d_off + ds * 16 + col;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = m0 + half * 8 + i;
                float sv = ssm_state[h_off + (size_t)(row0 + r) * 128u + dc];
                if (sv != 0.0f) local_nz = 1;
                s_reg[ds][i] = sv;
                sm_Sh[r][dc] = gdn_f2h(sv);
            }
        }
    }
    if (local_nz) atomicOr(&sm_nz, 1);
    __syncthreads();

    const gdn_h_t* W_buf = reinterpret_cast<const gdn_h_t*>(W_buf_u);
    const gdn_h_t* U_buf = reinterpret_cast<const gdn_h_t*>(U_buf_u);
    const gdn_h_t* Q_buf = reinterpret_cast<const gdn_h_t*>(Q_buf_u);
    const gdn_h_t* K_buf = reinterpret_cast<const gdn_h_t*>(K_buf_u);
    const gdn_h_t* M_buf = reinterpret_cast<const gdn_h_t*>(M_buf_u);

    int ut = tid >> 2;
    int uc8 = (tid & 3) << 3;
    int tk_u = n0 + col;
    int r0_u = m0 + half * 8;
    bool init_zero = (sm_nz == 0);

    for (int c = 0; c < n_chunks; ++c) {
        size_t ch_idx = (size_t)hv * n_chunks + c;
        const gdn_h_t* Wc = W_buf + ch_idx * 4096u;
        const gdn_h_t* Uc = U_buf + ch_idx * 4096u;
        const gdn_h_t* Qc = Q_buf + ch_idx * 4096u;
        const gdn_h_t* Kc = K_buf + ch_idx * 4096u;
        const gdn_h_t* Mc = M_buf + ch_idx * 1024u;
        float dec = decay_buf[ch_idx];
        int t0 = c * 32;
        int ct = min(32, b_cnt - t0);
        bool skip_s = (c == 0 && init_zero);

        uint4 u8_raw = *reinterpret_cast<const uint4*>(Uc + tk_u * 128 + row0 + r0_u);
        const gdn_h_t* u8_h = reinterpret_cast<const gdn_h_t*>(&u8_raw);
        if (skip_s) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sm_Ut[r0_u + i][tk_u] = u8_h[i];
            }
            *reinterpret_cast<uint4*>(&sm_M[ut][uc8]) = reinterpret_cast<const uint4*>(Mc)[tid];
            __syncthreads();
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int idx = k * 128 + tid;
                *reinterpret_cast<uint4*>(&sm_u.X[idx >> 4][(idx & 15) << 3]) = reinterpret_cast<const uint4*>(Wc)[idx];
            }
            __syncthreads();

            wmma_f8_v ws_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if RAD_ROCM_IS_GFX11
            int src_a = rad_gfx11_src_a(col);
            for (int kk = 0; kk < 128; kk += 16) {
                wmma_h16_v a = rad_gfx11_load_h16(&sm_Sh[m0 + src_a][kk]);
                wmma_h16_v b = rad_gfx11_load_h16(&sm_u.X[n0 + col][kk]);
                ws_acc = rad_wmma_f32_16x16x16_f16_gfx11(a, b, ws_acc);
            }
#else
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                gdn_wmma_v a, b;
                *reinterpret_cast<uint4*>(&a) = *reinterpret_cast<const uint4*>(&sm_Sh[m0 + col][kk + half * 8]);
                *reinterpret_cast<uint4*>(&b) = *reinterpret_cast<const uint4*>(&sm_u.X[n0 + col][kk + half * 8]);
                ws_acc = gdn_wmma_16x16x16(a, b, ws_acc);
            }
#endif
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sm_Ut[r0_u + i][tk_u] = gdn_f2h(gdn_h2f(u8_h[i]) - ws_acc[i]);
            }
            __syncthreads();

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int idx = k * 128 + tid;
                *reinterpret_cast<uint4*>(&sm_u.X[idx >> 4][(idx & 15) << 3]) = reinterpret_cast<const uint4*>(Qc)[idx];
            }
            *reinterpret_cast<uint4*>(&sm_M[ut][uc8]) = reinterpret_cast<const uint4*>(Mc)[tid];
            __syncthreads();
        }

        wmma_f8_v o_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if RAD_ROCM_IS_GFX11
        int src_a = rad_gfx11_src_a(col);
        if (!skip_s) {
            for (int kk = 0; kk < 128; kk += 16) {
                wmma_h16_v a = rad_gfx11_load_h16(&sm_Sh[m0 + src_a][kk]);
                wmma_h16_v b = rad_gfx11_load_h16(&sm_u.X[n0 + col][kk]);
                o_acc = rad_wmma_f32_16x16x16_f16_gfx11(a, b, o_acc);
            }
        }
        for (int kk = 0; kk < 32; kk += 16) {
            wmma_h16_v a = rad_gfx11_load_h16(&sm_Ut[m0 + src_a][kk]);
            wmma_h16_v b = rad_gfx11_load_h16(&sm_M[n0 + col][kk]);
            o_acc = rad_wmma_f32_16x16x16_f16_gfx11(a, b, o_acc);
        }
#else
        if (!skip_s) {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                gdn_wmma_v a, b;
                *reinterpret_cast<uint4*>(&a) = *reinterpret_cast<const uint4*>(&sm_Sh[m0 + col][kk + half * 8]);
                *reinterpret_cast<uint4*>(&b) = *reinterpret_cast<const uint4*>(&sm_u.X[n0 + col][kk + half * 8]);
                o_acc = gdn_wmma_16x16x16(a, b, o_acc);
            }
        }
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            gdn_wmma_v a, b;
            *reinterpret_cast<uint4*>(&a) = *reinterpret_cast<const uint4*>(&sm_Ut[m0 + col][kk + half * 8]);
            *reinterpret_cast<uint4*>(&b) = *reinterpret_cast<const uint4*>(&sm_M[n0 + col][kk + half * 8]);
            o_acc = gdn_wmma_16x16x16(a, b, o_acc);
        }
#endif
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm_u.O[n0 + col][m0 + half * 8 + i] = o_acc[i];
        }
        __syncthreads();
        if (ut < ct) {
            float* od = out + ((size_t)(t0 + ut) * n_v_heads + hv) * 128u + row0 + uc8;
            reinterpret_cast<float4*>(od)[0] = *reinterpret_cast<const float4*>(&sm_u.O[ut][uc8]);
            reinterpret_cast<float4*>(od)[1] = *reinterpret_cast<const float4*>(&sm_u.O[ut][uc8 + 4]);
        }
        __syncthreads();

#if RAD_ROCM_IS_GFX11
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 128 + tid;
            *reinterpret_cast<uint4*>(&sm_u.X[idx >> 4][(idx & 15) << 3]) = reinterpret_cast<const uint4*>(Kc)[idx];
        }
#else
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = k * 128 + tid;
            int tk = idx >> 4;
            int d_base = (idx & 15) << 3;
            int tc = tk >> 3;
            int ti = tk & 7;
            uint4 kv = reinterpret_cast<const uint4*>(Kc)[idx];
            const gdn_h_t* kh = reinterpret_cast<const gdn_h_t*>(&kv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int dd = d_base + j;
                int swc = tc ^ (dd & 3) ^ ((dd >> 3) & 3);
                sm_u.Kt[dd][(swc << 3) | ti] = kh[j];
            }
        }
#endif
        __syncthreads();

#if !RAD_ROCM_IS_GFX11
        gdn_wmma_v a_u0, a_u1;
        *reinterpret_cast<uint4*>(&a_u0) = *reinterpret_cast<const uint4*>(&sm_Ut[m0 + col][half * 8]);
        *reinterpret_cast<uint4*>(&a_u1) = *reinterpret_cast<const uint4*>(&sm_Ut[m0 + col][16 + half * 8]);
#endif
#pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            int d0 = d_off + ds * 16;
            wmma_f8_v su = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if RAD_ROCM_IS_GFX11
            for (int kk = 0; kk < 32; kk += 16) {
                wmma_h16_v a = rad_gfx11_load_h16(&sm_Ut[m0 + src_a][kk]);
                wmma_h16_v b;
#pragma unroll
                for (int j = 0; j < 16; ++j) b[j] = sm_u.X[kk + j][d0 + col];
                su = rad_wmma_f32_16x16x16_f16_gfx11(a, b, su);
            }
#else
            int dd = d0 + col;
            int s0 = half ^ (dd & 3) ^ ((dd >> 3) & 3);
            int s1 = (2 + half) ^ (dd & 3) ^ ((dd >> 3) & 3);
            gdn_wmma_v b0, b1;
            *reinterpret_cast<uint4*>(&b0) = *reinterpret_cast<const uint4*>(&sm_u.Kt[dd][s0 << 3]);
            *reinterpret_cast<uint4*>(&b1) = *reinterpret_cast<const uint4*>(&sm_u.Kt[dd][s1 << 3]);
            su = gdn_wmma_16x16x16(a_u0, b0, su);
            su = gdn_wmma_16x16x16(a_u1, b1, su);
#endif
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = m0 + half * 8 + i;
                int dc = d0 + col;
                float nv = skip_s ? su[i] : fmaf(s_reg[ds][i], dec, su[i]);
                s_reg[ds][i] = nv;
                sm_Sh[r][dc] = gdn_f2h(nv);
            }
        }
        __syncthreads();
    }

    if (state_f16) {
        _Float16* ssm_h = reinterpret_cast<_Float16*>(ssm_state);
#pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            int dc = d_off + ds * 16 + col;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = m0 + half * 8 + i;
                ssm_h[h_off + (size_t)(row0 + r) * 128u + dc] = (_Float16)s_reg[ds][i];
            }
        }
    } else {
#pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            int dc = d_off + ds * 16 + col;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = m0 + half * 8 + i;
                ssm_state[h_off + (size_t)(row0 + r) * 128u + dc] = s_reg[ds][i];
            }
        }
    }
}

static void* g_rocm_gdn_scratch = nullptr;
static size_t g_rocm_gdn_scratch_cap = 0;

extern "C" int rad_rocm_gdn_recur_chunk32(
    hipStream_t s, const float* qkv_conv, const float* alpha, const float* beta,
    const float* ssm_a, const float* ssm_dt, float* ssm_state, float* out,
    int n_k_heads, int n_v_heads, int head_dim, int b, float eps)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char* ev = getenv("RAD_GDN_CHUNK");
        enabled = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (!enabled || head_dim != 128 || b < 32) return 0;
    int n_chunks = (b + 31) >> 5;
    size_t nhc = (size_t)n_v_heads * (size_t)n_chunks;
    size_t sz_mat = nhc * 4096u * sizeof(uint16_t);
    size_t sz_m = nhc * 1024u * sizeof(uint16_t);
    size_t sz_dec = nhc * sizeof(float);
    size_t need = sz_mat * 4u + sz_m + sz_dec + 256u;
    if (need > g_rocm_gdn_scratch_cap) {
        hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(s, &cst) == hipSuccess && cst != hipStreamCaptureStatusNone) return 0;
        size_t alloc_nhc = (size_t)n_v_heads * (size_t)((n_chunks > 128) ? n_chunks : 128);
        size_t alloc_need = alloc_nhc * (4096u * 4u + 1024u) * sizeof(uint16_t) + alloc_nhc * sizeof(float) + 256u;
        if (alloc_need < need) alloc_need = need;
        if (g_rocm_gdn_scratch) (void)hipFree(g_rocm_gdn_scratch);
        if (hipMalloc(&g_rocm_gdn_scratch, alloc_need) != hipSuccess) {
            g_rocm_gdn_scratch = nullptr;
            g_rocm_gdn_scratch_cap = 0;
            return 0;
        }
        g_rocm_gdn_scratch_cap = alloc_need;
    }
    uint8_t* base = reinterpret_cast<uint8_t*>(g_rocm_gdn_scratch);
    uint16_t* W_buf = reinterpret_cast<uint16_t*>(base);
    uint16_t* U_buf = reinterpret_cast<uint16_t*>(base + sz_mat);
    uint16_t* Q_buf = reinterpret_cast<uint16_t*>(base + sz_mat * 2u);
    uint16_t* K_buf = reinterpret_cast<uint16_t*>(base + sz_mat * 3u);
    uint16_t* M_buf = reinterpret_cast<uint16_t*>(base + sz_mat * 4u);
    float* decay_buf = reinterpret_cast<float*>(base + sz_mat * 4u + sz_m);
    rocm_gdn_chunk32_prep_k<<<dim3(n_v_heads, n_chunks), dim3(128), 0, s>>>(
        qkv_conv, alpha, beta, ssm_a, ssm_dt,
        W_buf, U_buf, Q_buf, K_buf, M_buf, decay_buf,
        n_k_heads, n_v_heads, b, n_chunks, fabsf(eps));
    extern int rad_rocm_gdn_state_f16_flag();
    int sf16 = rad_rocm_gdn_state_f16_flag();
    rocm_gdn_chunk32_state_wmma_k<<<dim3(4, n_v_heads), dim3(128), 0, s>>>(
        W_buf, U_buf, Q_buf, K_buf, M_buf, decay_buf,
        ssm_state, out, n_v_heads, b, n_chunks, sf16);
    return 1;
}

__global__ void rocm_f32_to_f16_k(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

template<int NB>
__global__ void rocm_gemm_w16_x32_k(
    const __half* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int n, int k)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= n) return;
    int k8 = k >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * k);
    float acc[NB];
#pragma unroll
    for (int m = 0; m < NB; ++m) acc[m] = 0.0f;
    for (int j = lane; j < k8; j += 32) {
        uint4 wv = wr[j];
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 w0 = __half22float2(wh[0]);
        float2 w1 = __half22float2(wh[1]);
        float2 w2 = __half22float2(wh[2]);
        float2 w3 = __half22float2(wh[3]);
#pragma unroll
        for (int m = 0; m < NB; ++m) {
            const float4* xr = reinterpret_cast<const float4*>(X + (size_t)m * k);
            float4 x0 = xr[j * 2 + 0];
            float4 x1 = xr[j * 2 + 1];
            acc[m] = fmaf(w0.x, x0.x, acc[m]);
            acc[m] = fmaf(w0.y, x0.y, acc[m]);
            acc[m] = fmaf(w1.x, x0.z, acc[m]);
            acc[m] = fmaf(w1.y, x0.w, acc[m]);
            acc[m] = fmaf(w2.x, x1.x, acc[m]);
            acc[m] = fmaf(w2.y, x1.y, acc[m]);
            acc[m] = fmaf(w3.x, x1.z, acc[m]);
            acc[m] = fmaf(w3.y, x1.w, acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < NB; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) Y[(size_t)m * n + row] = v;
    }
}

struct RocmW16CacheEntry {
    const float* key;
    __half* val;
    size_t elems;
};

static RocmW16CacheEntry g_rocm_w16_cache[256];
static int g_rocm_w16_cnt = 0;

static __half* rocm_get_cached_w16(hipStream_t s, const float* W, int n, int k) {
    size_t elems = (size_t)n * (size_t)k;
    for (int i = 0; i < g_rocm_w16_cnt; ++i) {
        if (g_rocm_w16_cache[i].key == W && g_rocm_w16_cache[i].elems == elems) {
            return g_rocm_w16_cache[i].val;
        }
    }
    if (g_rocm_w16_cnt >= 256) return nullptr;
    __half* wh = nullptr;
    if (hipMalloc(&wh, elems * sizeof(__half)) != hipSuccess || !wh) return nullptr;
    rocm_f32_to_f16_k<<<dim3((unsigned)((elems + 255u) / 256u)), dim3(256), 0, s>>>(W, wh, elems);
    g_rocm_w16_cache[g_rocm_w16_cnt++] = RocmW16CacheEntry{W, wh, elems};
    return wh;
}

template<int ROWS_PER_WG>
__global__ void rocm_gemm_w16_x32_tile8_k(
    const __half* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_WG + wid;
    int t0 = blockIdx.y * 8;
    if (row >= n || t0 >= B) return;
    int nt = min(8, B - t0);
    int k8 = k >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * k);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (nt == 8) {
        for (int j = lane; j < k8; j += 32) {
            uint4 wv = wr[j];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float2 w0 = __half22float2(wh[0]);
            float2 w1 = __half22float2(wh[1]);
            float2 w2 = __half22float2(wh[2]);
            float2 w3 = __half22float2(wh[3]);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float4* xr = reinterpret_cast<const float4*>(X + (size_t)(t0 + m) * k);
                float4 x0 = xr[j * 2 + 0];
                float4 x1 = xr[j * 2 + 1];
                acc[m] = fmaf(w0.x, x0.x, acc[m]);
                acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x0.z, acc[m]);
                acc[m] = fmaf(w1.y, x0.w, acc[m]);
                acc[m] = fmaf(w2.x, x1.x, acc[m]);
                acc[m] = fmaf(w2.y, x1.y, acc[m]);
                acc[m] = fmaf(w3.x, x1.z, acc[m]);
                acc[m] = fmaf(w3.y, x1.w, acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) Y[(size_t)(t0 + m) * n + row] = v;
        }
    } else {
        for (int j = lane; j < k8; j += 32) {
            uint4 wv = wr[j];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float2 w0 = __half22float2(wh[0]);
            float2 w1 = __half22float2(wh[1]);
            float2 w2 = __half22float2(wh[2]);
            float2 w3 = __half22float2(wh[3]);
            for (int m = 0; m < nt; ++m) {
                const float4* xr = reinterpret_cast<const float4*>(X + (size_t)(t0 + m) * k);
                float4 x0 = xr[j * 2 + 0];
                float4 x1 = xr[j * 2 + 1];
                acc[m] = fmaf(w0.x, x0.x, acc[m]);
                acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x0.z, acc[m]);
                acc[m] = fmaf(w1.y, x0.w, acc[m]);
                acc[m] = fmaf(w2.x, x1.x, acc[m]);
                acc[m] = fmaf(w2.y, x1.y, acc[m]);
                acc[m] = fmaf(w3.x, x1.z, acc[m]);
                acc[m] = fmaf(w3.y, x1.w, acc[m]);
            }
        }
        for (int m = 0; m < nt; ++m) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) Y[(size_t)(t0 + m) * n + row] = v;
        }
    }
}

template<int ROWS_PER_WG>
__global__ void rocm_gemm_w16_x32_tile16_k(
    const __half* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * ROWS_PER_WG + wid;
    int t0 = blockIdx.y * 16;
    if (row >= n || t0 >= B) return;
    int nt = min(16, B - t0);
    int k8 = k >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * k);
    float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (nt == 16) {
        for (int j = lane; j < k8; j += 32) {
            uint4 wv = wr[j];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float2 w0 = __half22float2(wh[0]);
            float2 w1 = __half22float2(wh[1]);
            float2 w2 = __half22float2(wh[2]);
            float2 w3 = __half22float2(wh[3]);
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const float4* xr = reinterpret_cast<const float4*>(X + (size_t)(t0 + m) * k);
                float4 x0 = xr[j * 2 + 0];
                float4 x1 = xr[j * 2 + 1];
                acc[m] = fmaf(w0.x, x0.x, acc[m]);
                acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x0.z, acc[m]);
                acc[m] = fmaf(w1.y, x0.w, acc[m]);
                acc[m] = fmaf(w2.x, x1.x, acc[m]);
                acc[m] = fmaf(w2.y, x1.y, acc[m]);
                acc[m] = fmaf(w3.x, x1.z, acc[m]);
                acc[m] = fmaf(w3.y, x1.w, acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) Y[(size_t)(t0 + m) * n + row] = v;
        }
    } else {
        for (int j = lane; j < k8; j += 32) {
            uint4 wv = wr[j];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float2 w0 = __half22float2(wh[0]);
            float2 w1 = __half22float2(wh[1]);
            float2 w2 = __half22float2(wh[2]);
            float2 w3 = __half22float2(wh[3]);
            for (int m = 0; m < nt; ++m) {
                const float4* xr = reinterpret_cast<const float4*>(X + (size_t)(t0 + m) * k);
                float4 x0 = xr[j * 2 + 0];
                float4 x1 = xr[j * 2 + 1];
                acc[m] = fmaf(w0.x, x0.x, acc[m]);
                acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x0.z, acc[m]);
                acc[m] = fmaf(w1.y, x0.w, acc[m]);
                acc[m] = fmaf(w2.x, x1.x, acc[m]);
                acc[m] = fmaf(w2.y, x1.y, acc[m]);
                acc[m] = fmaf(w3.x, x1.z, acc[m]);
                acc[m] = fmaf(w3.y, x1.w, acc[m]);
            }
        }
        for (int m = 0; m < nt; ++m) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) Y[(size_t)(t0 + m) * n + row] = v;
        }
    }
}

extern "C" const __half* rad_rocm_get_cached_w16_ptr(hipStream_t s, const float* W, int n, int k);

__global__ __launch_bounds__(256, 4) void rocm_gemm_w16_wmma_b32_k(
    const __half* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int blk_row0 = blockIdx.x * 16;
    int t0 = blockIdx.y * 16;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int wk = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int r_g = min(blk_row0 + col, n - 1);
    int t_g = min(t0 + col, B - 1);
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)r_g * (size_t)k);
    const float4* xr = reinterpret_cast<const float4*>(X + (size_t)t_g * (size_t)k);
    wmma_f8_v cv = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int k8 = k >> 3;
    for (int j0 = wk * 2 + half; j0 < k8; j0 += 16) {
        uint4 wv = wr[j0];
        wmma_h8_v av;
        __builtin_memcpy(&av, &wv, 16);
        float4 x0 = xr[j0 * 2 + 0];
        float4 x1 = xr[j0 * 2 + 1];
        __half2 h0 = __float22half2_rn(make_float2(x0.x, x0.y));
        __half2 h1 = __float22half2_rn(make_float2(x0.z, x0.w));
        __half2 h2 = __float22half2_rn(make_float2(x1.x, x1.y));
        __half2 h3 = __float22half2_rn(make_float2(x1.z, x1.w));
        uint4 xv = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2),
            *reinterpret_cast<const uint32_t*>(&h3));
        wmma_h8_v bv;
        __builtin_memcpy(&bv, &xv, 16);
        cv = rad_wmma_f32_16x16x16_f16(av, bv, cv);
    }
    __shared__ float sm_red[7][16][17];
    if (wk > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_red[wk - 1][col][half * 8 + i] = cv[i];
    }
    __syncthreads();
    if (wk == 0 && t0 + col < B) {
        float* yt = Y + (size_t)(t0 + col) * (size_t)n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + half * 8 + i;
            if (r < n) {
                float s = cv[i] + sm_red[0][col][half * 8 + i] + sm_red[1][col][half * 8 + i] + sm_red[2][col][half * 8 + i] + sm_red[3][col][half * 8 + i] + sm_red[4][col][half * 8 + i] + sm_red[5][col][half * 8 + i] + sm_red[6][col][half * 8 + i];
                yt[r] = s;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void rocm_gemm_w16_pair_wmma_b32_k(
    const __half* __restrict__ wa,
    const __half* __restrict__ wb,
    const float* __restrict__ X,
    float* __restrict__ ya,
    float* __restrict__ yb,
    int n_a, int n_b, int k, int B)
{
    int ta = (n_a + 15) >> 4;
    bool is_b = (blockIdx.x >= ta);
    const __half* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int n = is_b ? n_b : n_a;
    int blk_row0 = (is_b ? (blockIdx.x - ta) : blockIdx.x) * 16;
    int t0 = blockIdx.y * 16;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int wk = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int r_g = min(blk_row0 + col, n - 1);
    int t_g = min(t0 + col, B - 1);
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)r_g * (size_t)k);
    const float4* xr = reinterpret_cast<const float4*>(X + (size_t)t_g * (size_t)k);
    wmma_f8_v cv = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int k8 = k >> 3;
    for (int j0 = wk * 2 + half; j0 < k8; j0 += 16) {
        uint4 wv = wr[j0];
        wmma_h8_v av;
        __builtin_memcpy(&av, &wv, 16);
        float4 x0 = xr[j0 * 2 + 0];
        float4 x1 = xr[j0 * 2 + 1];
        __half2 h0 = __float22half2_rn(make_float2(x0.x, x0.y));
        __half2 h1 = __float22half2_rn(make_float2(x0.z, x0.w));
        __half2 h2 = __float22half2_rn(make_float2(x1.x, x1.y));
        __half2 h3 = __float22half2_rn(make_float2(x1.z, x1.w));
        uint4 xv = make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2),
            *reinterpret_cast<const uint32_t*>(&h3));
        wmma_h8_v bv;
        __builtin_memcpy(&bv, &xv, 16);
        cv = rad_wmma_f32_16x16x16_f16(av, bv, cv);
    }
    __shared__ float sm_red[7][16][17];
    if (wk > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_red[wk - 1][col][half * 8 + i] = cv[i];
    }
    __syncthreads();
    if (wk == 0 && t0 + col < B) {
        float* yt = Y + (size_t)(t0 + col) * (size_t)n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + half * 8 + i;
            if (r < n) {
                float s = cv[i] + sm_red[0][col][half * 8 + i] + sm_red[1][col][half * 8 + i] + sm_red[2][col][half * 8 + i] + sm_red[3][col][half * 8 + i] + sm_red[4][col][half * 8 + i] + sm_red[5][col][half * 8 + i] + sm_red[6][col][half * 8 + i];
                yt[r] = s;
            }
        }
    }
}

static float* g_rocm_w16_sk_part = nullptr;
static uint32_t* g_rocm_w16_sk_cnt = nullptr;

static bool rocm_ensure_w16_sk_bufs(hipStream_t s) {
    if (g_rocm_w16_sk_part && g_rocm_w16_sk_cnt) return true;
    hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cst) == hipSuccess && cst != hipStreamCaptureStatusNone) return false;
    if (!g_rocm_w16_sk_part) {
        if (hipMalloc(&g_rocm_w16_sk_part, (size_t)32 * 16 * 512 * sizeof(float)) != hipSuccess) {
            g_rocm_w16_sk_part = nullptr;
            return false;
        }
    }
    if (!g_rocm_w16_sk_cnt) {
        if (hipMalloc(&g_rocm_w16_sk_cnt, (size_t)64 * sizeof(uint32_t)) != hipSuccess) {
            g_rocm_w16_sk_cnt = nullptr;
            return false;
        }
        (void)hipMemsetAsync(g_rocm_w16_sk_cnt, 0, (size_t)64 * sizeof(uint32_t), s);
    }
    return true;
}

__global__ __launch_bounds__(128, 4) void rocm_gemm_w16_wmma_b32_sk_k(
    const __half* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    float* __restrict__ part,
    uint32_t* __restrict__ cnt,
    int n, int k, int B, int ks)
{
    int tile = blockIdx.x;
    int s_id = blockIdx.y;
    int blk_row0 = tile * 16;
    if (blk_row0 >= n || s_id >= ks) return;
    int tid = threadIdx.x;
    int wk = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int r_g = min(blk_row0 + col, n - 1);
    int t0_g = min(col, B - 1);
    int t1_g = min(16 + col, B - 1);
    bool has_b1 = (B > 16);
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)r_g * (size_t)k);
    const float4* xr0 = reinterpret_cast<const float4*>(X + (size_t)t0_g * (size_t)k);
    const float4* xr1 = reinterpret_cast<const float4*>(X + (size_t)t1_g * (size_t)k);
    wmma_f8_v cv0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v cv1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int k16 = k >> 4;
    int g_start = (k16 * s_id) / ks;
    int g_end = (k16 * (s_id + 1)) / ks;
    for (int g = g_start + wk; g < g_end; g += 4) {
        int j0 = g * 2 + half;
        uint4 wv = wr[j0];
        wmma_h8_v av;
        __builtin_memcpy(&av, &wv, 16);
        {
            float4 x0 = xr0[j0 * 2 + 0];
            float4 x1 = xr0[j0 * 2 + 1];
            __half2 h0 = __float22half2_rn(make_float2(x0.x, x0.y));
            __half2 h1 = __float22half2_rn(make_float2(x0.z, x0.w));
            __half2 h2 = __float22half2_rn(make_float2(x1.x, x1.y));
            __half2 h3 = __float22half2_rn(make_float2(x1.z, x1.w));
            uint4 xv = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0),
                *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2),
                *reinterpret_cast<const uint32_t*>(&h3));
            wmma_h8_v bv;
            __builtin_memcpy(&bv, &xv, 16);
            cv0 = rad_wmma_f32_16x16x16_f16(av, bv, cv0);
        }
        if (has_b1) {
            float4 x0 = xr1[j0 * 2 + 0];
            float4 x1 = xr1[j0 * 2 + 1];
            __half2 h0 = __float22half2_rn(make_float2(x0.x, x0.y));
            __half2 h1 = __float22half2_rn(make_float2(x0.z, x0.w));
            __half2 h2 = __float22half2_rn(make_float2(x1.x, x1.y));
            __half2 h3 = __float22half2_rn(make_float2(x1.z, x1.w));
            uint4 xv = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0),
                *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2),
                *reinterpret_cast<const uint32_t*>(&h3));
            wmma_h8_v bv;
            __builtin_memcpy(&bv, &xv, 16);
            cv1 = rad_wmma_f32_16x16x16_f16(av, bv, cv1);
        }
    }
    __shared__ float sm_red[3][32][17];
    if (wk > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_red[wk - 1][col][half * 8 + i] = cv0[i];
        if (has_b1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_red[wk - 1][16 + col][half * 8 + i] = cv1[i];
        }
    }
    __syncthreads();
    if (wk == 0) {
        float* pd = part + ((size_t)tile * (size_t)ks + (size_t)s_id) * 512u;
        float* pd0 = pd + (size_t)col * 16u + (size_t)(half * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            pd0[i] = cv0[i] + sm_red[0][col][half * 8 + i] + sm_red[1][col][half * 8 + i] + sm_red[2][col][half * 8 + i];
        }
        if (has_b1) {
            float* pd1 = pd + (size_t)(16 + col) * 16u + (size_t)(half * 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                pd1[i] = cv1[i] + sm_red[0][16 + col][half * 8 + i] + sm_red[1][16 + col][half * 8 + i] + sm_red[2][16 + col][half * 8 + i];
            }
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ int is_last;
    if (tid == 0) {
        uint32_t prev = __hip_atomic_fetch_add(&cnt[tile], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        is_last = (prev + 1u == (uint32_t)ks) ? 1 : 0;
        if (is_last) __hip_atomic_exchange(&cnt[tile], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (is_last) {
        const float* pt = part + (size_t)tile * (size_t)ks * 512u;
        int lim = B * 16;
        for (int idx = tid; idx < lim; idx += 128) {
            int t = idx >> 4;
            int rl = idx & 15;
            int r = blk_row0 + rl;
            if (r < n) {
                float acc = 0.0f;
                for (int s = 0; s < ks; ++s) {
                    acc += __hip_atomic_load(&pt[(size_t)s * 512u + (size_t)idx], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                Y[(size_t)t * (size_t)n + (size_t)r] = acc;
            }
        }
    }
}

__global__ __launch_bounds__(128, 4) void rocm_gemm_w16_pair_wmma_b32_sk_k(
    const __half* __restrict__ wa,
    const __half* __restrict__ wb,
    const float* __restrict__ X,
    float* __restrict__ ya,
    float* __restrict__ yb,
    float* __restrict__ part,
    uint32_t* __restrict__ cnt,
    int n_a, int n_b, int k, int B, int ks)
{
    int tile = blockIdx.x;
    int s_id = blockIdx.y;
    int ta = (n_a + 15) >> 4;
    bool is_b = (tile >= ta);
    const __half* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int n = is_b ? n_b : n_a;
    int blk_row0 = (is_b ? (tile - ta) : tile) * 16;
    if (blk_row0 >= n || s_id >= ks) return;
    int tid = threadIdx.x;
    int wk = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int r_g = min(blk_row0 + col, n - 1);
    int t0_g = min(col, B - 1);
    int t1_g = min(16 + col, B - 1);
    bool has_b1 = (B > 16);
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)r_g * (size_t)k);
    const float4* xr0 = reinterpret_cast<const float4*>(X + (size_t)t0_g * (size_t)k);
    const float4* xr1 = reinterpret_cast<const float4*>(X + (size_t)t1_g * (size_t)k);
    wmma_f8_v cv0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v cv1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int k16 = k >> 4;
    int g_start = (k16 * s_id) / ks;
    int g_end = (k16 * (s_id + 1)) / ks;
    for (int g = g_start + wk; g < g_end; g += 4) {
        int j0 = g * 2 + half;
        uint4 wv = wr[j0];
        wmma_h8_v av;
        __builtin_memcpy(&av, &wv, 16);
        {
            float4 x0 = xr0[j0 * 2 + 0];
            float4 x1 = xr0[j0 * 2 + 1];
            __half2 h0 = __float22half2_rn(make_float2(x0.x, x0.y));
            __half2 h1 = __float22half2_rn(make_float2(x0.z, x0.w));
            __half2 h2 = __float22half2_rn(make_float2(x1.x, x1.y));
            __half2 h3 = __float22half2_rn(make_float2(x1.z, x1.w));
            uint4 xv = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0),
                *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2),
                *reinterpret_cast<const uint32_t*>(&h3));
            wmma_h8_v bv;
            __builtin_memcpy(&bv, &xv, 16);
            cv0 = rad_wmma_f32_16x16x16_f16(av, bv, cv0);
        }
        if (has_b1) {
            float4 x0 = xr1[j0 * 2 + 0];
            float4 x1 = xr1[j0 * 2 + 1];
            __half2 h0 = __float22half2_rn(make_float2(x0.x, x0.y));
            __half2 h1 = __float22half2_rn(make_float2(x0.z, x0.w));
            __half2 h2 = __float22half2_rn(make_float2(x1.x, x1.y));
            __half2 h3 = __float22half2_rn(make_float2(x1.z, x1.w));
            uint4 xv = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0),
                *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2),
                *reinterpret_cast<const uint32_t*>(&h3));
            wmma_h8_v bv;
            __builtin_memcpy(&bv, &xv, 16);
            cv1 = rad_wmma_f32_16x16x16_f16(av, bv, cv1);
        }
    }
    __shared__ float sm_red[3][32][17];
    if (wk > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_red[wk - 1][col][half * 8 + i] = cv0[i];
        if (has_b1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_red[wk - 1][16 + col][half * 8 + i] = cv1[i];
        }
    }
    __syncthreads();
    if (wk == 0) {
        float* pd = part + ((size_t)tile * (size_t)ks + (size_t)s_id) * 512u;
        float* pd0 = pd + (size_t)col * 16u + (size_t)(half * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            pd0[i] = cv0[i] + sm_red[0][col][half * 8 + i] + sm_red[1][col][half * 8 + i] + sm_red[2][col][half * 8 + i];
        }
        if (has_b1) {
            float* pd1 = pd + (size_t)(16 + col) * 16u + (size_t)(half * 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                pd1[i] = cv1[i] + sm_red[0][16 + col][half * 8 + i] + sm_red[1][16 + col][half * 8 + i] + sm_red[2][16 + col][half * 8 + i];
            }
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __shared__ int is_last;
    if (tid == 0) {
        uint32_t prev = __hip_atomic_fetch_add(&cnt[tile], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        is_last = (prev + 1u == (uint32_t)ks) ? 1 : 0;
        if (is_last) __hip_atomic_exchange(&cnt[tile], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (is_last) {
        const float* pt = part + (size_t)tile * (size_t)ks * 512u;
        int lim = B * 16;
        for (int idx = tid; idx < lim; idx += 128) {
            int t = idx >> 4;
            int rl = idx & 15;
            int r = blk_row0 + rl;
            if (r < n) {
                float acc = 0.0f;
                for (int s = 0; s < ks; ++s) {
                    acc += __hip_atomic_load(&pt[(size_t)s * 512u + (size_t)idx], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                Y[(size_t)t * (size_t)n + (size_t)r] = acc;
            }
        }
    }
}

extern "C" int rad_rocm_try_gemm_f32_w16(hipStream_t s, const float* W, const float* X, float* Y, int n, int k, int B) {
    static int enabled = -1;
    if (enabled < 0) {
        const char* ev = getenv("RAD_ROCM_F16_ROUTER");
        enabled = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (!enabled || B < 1 || B > 127 || n < 32 || n > 1024 || k < 512 || (k & 7) != 0) return 0;
    if (B > 8 && n > 256) return 0;
    const __half* wh = rad_rocm_get_cached_w16_ptr(s, W, n, k);
    if (!wh) return 0;
    if (B <= 8) {
        dim3 grid((n + 3) / 4);
        dim3 blk(128);
        switch (B) {
            case 1: rocm_gemm_w16_x32_k<1><<<grid, blk, 0, s>>>(wh, X, Y, n, k); return 1;
            case 2: rocm_gemm_w16_x32_k<2><<<grid, blk, 0, s>>>(wh, X, Y, n, k); return 1;
            case 3: rocm_gemm_w16_x32_k<3><<<grid, blk, 0, s>>>(wh, X, Y, n, k); return 1;
            case 4: rocm_gemm_w16_x32_k<4><<<grid, blk, 0, s>>>(wh, X, Y, n, k); return 1;
            case 5: rocm_gemm_w16_x32_k<5><<<grid, blk, 0, s>>>(wh, X, Y, n, k); return 1;
            case 6: rocm_gemm_w16_x32_k<6><<<grid, blk, 0, s>>>(wh, X, Y, n, k); return 1;
            case 7: rocm_gemm_w16_x32_k<7><<<grid, blk, 0, s>>>(wh, X, Y, n, k); return 1;
            case 8: rocm_gemm_w16_x32_k<8><<<grid, blk, 0, s>>>(wh, X, Y, n, k); return 1;
            default: return 0;
        }
    }
    static int w16_wmma = -1;
    if (w16_wmma < 0) {
        const char* ev = getenv("RAD_W16_WMMA");
        w16_wmma = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (w16_wmma && B >= 12 && (k & 127) == 0 && (n & 15) == 0) {
        int gx = (n + 15) / 16;
        static int w16_sk = -1;
        if (w16_sk < 0) {
            const char* ev = getenv("RAD_W16_SK");
            w16_sk = (ev && ev[0] == '0') ? 0 : 1;
        }
        if (w16_sk && B <= 32 && gx <= 32 && (k >> 4) >= 32 && rocm_ensure_w16_sk_bufs(s)) {
            int ks = (gx <= 4) ? 16 : ((gx <= 8) ? 8 : 4);
            if (ks * 4 > (k >> 4)) ks = (k >> 4) / 4;
            if (ks >= 2) {
                rocm_gemm_w16_wmma_b32_sk_k<<<dim3(gx, ks), dim3(128), 0, s>>>(wh, X, Y, g_rocm_w16_sk_part, g_rocm_w16_sk_cnt, n, k, B, ks);
                return 1;
            }
        }
        rocm_gemm_w16_wmma_b32_k<<<dim3(gx, (B + 15) / 16), dim3(256), 0, s>>>(wh, X, Y, n, k, B);
        return 1;
    }
    int gy = (B + 7) / 8;
    if (n <= 64) {
        rocm_gemm_w16_x32_tile8_k<2><<<dim3((n + 1) / 2, gy), dim3(64), 0, s>>>(wh, X, Y, n, k, B);
    } else {
        rocm_gemm_w16_x32_tile8_k<4><<<dim3((n + 3) / 4, gy), dim3(128), 0, s>>>(wh, X, Y, n, k, B);
    }
    return 1;
}

template<int NB>
__global__ void rocm_gemm_w16_pair_x32_k(
    const __half* __restrict__ wa,
    const __half* __restrict__ wb,
    const float* __restrict__ X,
    float* __restrict__ ya,
    float* __restrict__ yb,
    int n_a, int n_b, int k)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * 4 + wid;
    if (g_row >= n_a + n_b) return;
    bool is_b = (g_row >= n_a);
    int row = is_b ? (g_row - n_a) : g_row;
    const __half* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int n_out = is_b ? n_b : n_a;
    int k8 = k >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * k);
    float acc[NB];
#pragma unroll
    for (int m = 0; m < NB; ++m) acc[m] = 0.0f;
    for (int j = lane; j < k8; j += 32) {
        uint4 wv = wr[j];
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 w0 = __half22float2(wh[0]);
        float2 w1 = __half22float2(wh[1]);
        float2 w2 = __half22float2(wh[2]);
        float2 w3 = __half22float2(wh[3]);
#pragma unroll
        for (int m = 0; m < NB; ++m) {
            const float4* xr = reinterpret_cast<const float4*>(X + (size_t)m * k);
            float4 x0 = xr[j * 2 + 0];
            float4 x1 = xr[j * 2 + 1];
            acc[m] = fmaf(w0.x, x0.x, acc[m]);
            acc[m] = fmaf(w0.y, x0.y, acc[m]);
            acc[m] = fmaf(w1.x, x0.z, acc[m]);
            acc[m] = fmaf(w1.y, x0.w, acc[m]);
            acc[m] = fmaf(w2.x, x1.x, acc[m]);
            acc[m] = fmaf(w2.y, x1.y, acc[m]);
            acc[m] = fmaf(w3.x, x1.z, acc[m]);
            acc[m] = fmaf(w3.y, x1.w, acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < NB; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) Y[(size_t)m * n_out + row] = v;
    }
}

template<int ROWS_PER_WG>
__global__ void rocm_gemm_w16_pair_tile8_k(
    const __half* __restrict__ wa,
    const __half* __restrict__ wb,
    const float* __restrict__ X,
    float* __restrict__ ya,
    float* __restrict__ yb,
    int n_a, int n_b, int k, int B)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g_row = blockIdx.x * ROWS_PER_WG + wid;
    int t0 = blockIdx.y * 8;
    if (g_row >= n_a + n_b || t0 >= B) return;
    bool is_b = (g_row >= n_a);
    int row = is_b ? (g_row - n_a) : g_row;
    const __half* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int n_out = is_b ? n_b : n_a;
    int nt = min(8, B - t0);
    int k8 = k >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * k);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (nt == 8) {
        for (int j = lane; j < k8; j += 32) {
            uint4 wv = wr[j];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float2 w0 = __half22float2(wh[0]);
            float2 w1 = __half22float2(wh[1]);
            float2 w2 = __half22float2(wh[2]);
            float2 w3 = __half22float2(wh[3]);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float4* xr = reinterpret_cast<const float4*>(X + (size_t)(t0 + m) * k);
                float4 x0 = xr[j * 2 + 0];
                float4 x1 = xr[j * 2 + 1];
                acc[m] = fmaf(w0.x, x0.x, acc[m]);
                acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x0.z, acc[m]);
                acc[m] = fmaf(w1.y, x0.w, acc[m]);
                acc[m] = fmaf(w2.x, x1.x, acc[m]);
                acc[m] = fmaf(w2.y, x1.y, acc[m]);
                acc[m] = fmaf(w3.x, x1.z, acc[m]);
                acc[m] = fmaf(w3.y, x1.w, acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) Y[(size_t)(t0 + m) * n_out + row] = v;
        }
    } else {
        for (int j = lane; j < k8; j += 32) {
            uint4 wv = wr[j];
            const __half2* wh = reinterpret_cast<const __half2*>(&wv);
            float2 w0 = __half22float2(wh[0]);
            float2 w1 = __half22float2(wh[1]);
            float2 w2 = __half22float2(wh[2]);
            float2 w3 = __half22float2(wh[3]);
            for (int m = 0; m < nt; ++m) {
                const float4* xr = reinterpret_cast<const float4*>(X + (size_t)(t0 + m) * k);
                float4 x0 = xr[j * 2 + 0];
                float4 x1 = xr[j * 2 + 1];
                acc[m] = fmaf(w0.x, x0.x, acc[m]);
                acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x0.z, acc[m]);
                acc[m] = fmaf(w1.y, x0.w, acc[m]);
                acc[m] = fmaf(w2.x, x1.x, acc[m]);
                acc[m] = fmaf(w2.y, x1.y, acc[m]);
                acc[m] = fmaf(w3.x, x1.z, acc[m]);
                acc[m] = fmaf(w3.y, x1.w, acc[m]);
            }
        }
        for (int m = 0; m < nt; ++m) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
            if (lane == 0) Y[(size_t)(t0 + m) * n_out + row] = v;
        }
    }
}

extern "C" int rad_rocm_try_gemm_f32_w16_pair(
    hipStream_t s, const float* wa, const float* wb, const float* X,
    float* ya, float* yb, int n_a, int n_b, int k, int B)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char* ev = getenv("RAD_ROCM_F16_ROUTER");
        enabled = (ev && ev[0] == '0') ? 0 : 1;
    }
    int n_tot = n_a + n_b;
    if (!enabled || B < 1 || B > 128 || n_a < 1 || n_b < 1 || n_tot > 256 || k < 512 || (k & 7) != 0) return 0;
    const __half* wha = rad_rocm_get_cached_w16_ptr(s, wa, n_a, k);
    const __half* whb = wha ? rad_rocm_get_cached_w16_ptr(s, wb, n_b, k) : nullptr;
    if (!wha || !whb) return 0;
    if (B <= 8) {
        dim3 grid((n_tot + 3) / 4);
        dim3 blk(128);
        switch (B) {
            case 1: rocm_gemm_w16_pair_x32_k<1><<<grid, blk, 0, s>>>(wha, whb, X, ya, yb, n_a, n_b, k); return 1;
            case 2: rocm_gemm_w16_pair_x32_k<2><<<grid, blk, 0, s>>>(wha, whb, X, ya, yb, n_a, n_b, k); return 1;
            case 3: rocm_gemm_w16_pair_x32_k<3><<<grid, blk, 0, s>>>(wha, whb, X, ya, yb, n_a, n_b, k); return 1;
            case 4: rocm_gemm_w16_pair_x32_k<4><<<grid, blk, 0, s>>>(wha, whb, X, ya, yb, n_a, n_b, k); return 1;
            case 5: rocm_gemm_w16_pair_x32_k<5><<<grid, blk, 0, s>>>(wha, whb, X, ya, yb, n_a, n_b, k); return 1;
            case 6: rocm_gemm_w16_pair_x32_k<6><<<grid, blk, 0, s>>>(wha, whb, X, ya, yb, n_a, n_b, k); return 1;
            case 7: rocm_gemm_w16_pair_x32_k<7><<<grid, blk, 0, s>>>(wha, whb, X, ya, yb, n_a, n_b, k); return 1;
            case 8: rocm_gemm_w16_pair_x32_k<8><<<grid, blk, 0, s>>>(wha, whb, X, ya, yb, n_a, n_b, k); return 1;
            default: return 0;
        }
    }
    static int w16_pair_wmma = -1;
    if (w16_pair_wmma < 0) {
        const char* ev = getenv("RAD_W16_WMMA");
        w16_pair_wmma = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (w16_pair_wmma && B >= 12 && (k & 127) == 0 && (n_a & 15) == 0 && (n_b & 15) == 0) {
        int gx = (n_a + 15) / 16 + (n_b + 15) / 16;
        static int w16_sk = -1;
        if (w16_sk < 0) {
            const char* ev = getenv("RAD_W16_SK");
            w16_sk = (ev && ev[0] == '0') ? 0 : 1;
        }
        if (w16_sk && B <= 32 && gx <= 32 && (k >> 4) >= 32 && rocm_ensure_w16_sk_bufs(s)) {
            int ks = (gx <= 4) ? 16 : ((gx <= 8) ? 8 : 4);
            if (ks * 4 > (k >> 4)) ks = (k >> 4) / 4;
            if (ks >= 2) {
                rocm_gemm_w16_pair_wmma_b32_sk_k<<<dim3(gx, ks), dim3(128), 0, s>>>(wha, whb, X, ya, yb, g_rocm_w16_sk_part, g_rocm_w16_sk_cnt, n_a, n_b, k, B, ks);
                return 1;
            }
        }
        rocm_gemm_w16_pair_wmma_b32_k<<<dim3(gx, (B + 15) / 16), dim3(256), 0, s>>>(wha, whb, X, ya, yb, n_a, n_b, k, B);
        return 1;
    }
    int gy = (B + 7) / 8;
    rocm_gemm_w16_pair_tile8_k<2><<<dim3((n_tot + 1) / 2, gy), dim3(64), 0, s>>>(wha, whb, X, ya, yb, n_a, n_b, k, B);
    return 1;
}

extern "C" const __half* rad_rocm_get_cached_w16_ptr(hipStream_t s, const float* W, int n, int k) {
    hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cst) == hipSuccess && cst != hipStreamCaptureStatusNone) {
        size_t elems = (size_t)n * (size_t)k;
        for (int i = 0; i < g_rocm_w16_cnt; ++i) {
            if (g_rocm_w16_cache[i].key == W && g_rocm_w16_cache[i].elems == elems) return g_rocm_w16_cache[i].val;
        }
        return nullptr;
    }
    return rocm_get_cached_w16(s, W, n, k);
}

extern "C" void rad_rocm_w16_cache_clear() {
    for (int i = 0; i < g_rocm_w16_cnt; ++i) {
        if (g_rocm_w16_cache[i].val) (void)hipFree(g_rocm_w16_cache[i].val);
    }
    g_rocm_w16_cnt = 0;
}

static __device__ __forceinline__ float q4p_dot_q4_soa_q8_1(uint4 q4, float dw, const w_q8_1_blk& xb) {
    int32_t s0 = 0, s1 = 0;
    s0 = rad_sudot4(false, (int32_t)(q4.x & 0x0F0F0F0Fu), true, xb.q[0], s0, false);
    s1 = rad_sudot4(false, (int32_t)(q4.y & 0x0F0F0F0Fu), true, xb.q[1], s1, false);
    s0 = rad_sudot4(false, (int32_t)(q4.z & 0x0F0F0F0Fu), true, xb.q[2], s0, false);
    s1 = rad_sudot4(false, (int32_t)(q4.w & 0x0F0F0F0Fu), true, xb.q[3], s1, false);
    s0 = rad_sudot4(false, (int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), true, xb.q[4], s0, false);
    s1 = rad_sudot4(false, (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), true, xb.q[5], s1, false);
    s0 = rad_sudot4(false, (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), true, xb.q[6], s0, false);
    s1 = rad_sudot4(false, (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu), true, xb.q[7], s1, false);
    return dw * xb.d * (float)((s0 + s1) - 8 * xb.s);
}

template<int B>
__global__ __launch_bounds__(256, 4) void rocm_hc_up_fast256_q4_wmma_k(
    const uint8_t* __restrict__ w_up, const w_q8_1_blk* __restrict__ xq,
    const float* __restrict__ norm_buf, float* __restrict__ dst, w_q8_1_blk* __restrict__ q8_out,
    int n_embd, int write_q8)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int m = wid & 3;
    int r_half = wid >> 2;
    int row = row_base + r_half * 16 + col;

    __shared__ w_q8_1_blk smx[B][8];
    if (tid < B * 8) smx[tid >> 3][tid & 7] = xq[tid];
    __syncthreads();

    size_t rbytes = w_q4_soa_row_bytes(8);
    const uint8_t* rp = w_up + ((size_t)m * (size_t)n_embd + (size_t)row) * rbytes;
#if RAD_ROCM_IS_GFX11
    const uint4* wq4 = reinterpret_cast<const uint4*>(rp);
    const __half* wd = reinterpret_cast<const __half*>(rp + 128u);

    int src_a = rad_gfx11_src_a(col);
    int t_load = (src_a < B) ? src_a : 0;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

#pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        uint4 w4 = wq4[bi];
        float dw = __half2float(wd[bi]);
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i4_v b_lo = {(int32_t)(w4.x & 0x0F0F0F0Fu), (int32_t)(w4.y & 0x0F0F0F0Fu), (int32_t)(w4.z & 0x0F0F0F0Fu), (int32_t)(w4.w & 0x0F0F0F0Fu)};
        wmma_i4_v a_lo = {smx[t_load][bi].q[0], smx[t_load][bi].q[1], smx[t_load][bi].q[2], smx[t_load][bi].q[3]};
        ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(a_lo, b_lo, ci);
        wmma_i4_v b_hi = {(int32_t)((w4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((w4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((w4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((w4.w >> 4) & 0x0F0F0F0Fu)};
        wmma_i4_v a_hi = {smx[t_load][bi].q[4], smx[t_load][bi].q[5], smx[t_load][bi].q[6], smx[t_load][bi].q[7]};
        ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(a_hi, b_hi, ci);
        if (half == 0) {
#pragma unroll
            for (int t = 0; t < B; ++t) {
                acc[t] = fmaf(dw * smx[t][bi].d, (float)(ci[t] - 8 * smx[t][bi].s), acc[t]);
            }
        }
    }
#else
    const uint2* wq2 = reinterpret_cast<const uint2*>(rp);
    const __half* wd = reinterpret_cast<const __half*>(rp + 128u);

    int t_load = (col < B) ? col : 0;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

#pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        uint2 w2 = wq2[bi * 2 + half];
        float dw = __half2float(wd[bi]);
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i2_v b_lo = {(int32_t)(w2.x & 0x0F0F0F0Fu), (int32_t)(w2.y & 0x0F0F0F0Fu)};
        wmma_i2_v a_lo = {smx[t_load][bi].q[half * 2], smx[t_load][bi].q[half * 2 + 1]};
        ci = rad_wmma_i32_16x16x16_iu8(true, a_lo, false, b_lo, ci, false);
        wmma_i2_v b_hi = {(int32_t)((w2.x >> 4) & 0x0F0F0F0Fu), (int32_t)((w2.y >> 4) & 0x0F0F0F0Fu)};
        wmma_i2_v a_hi = {smx[t_load][bi].q[4 + half * 2], smx[t_load][bi].q[4 + half * 2 + 1]};
        ci = rad_wmma_i32_16x16x16_iu8(true, a_hi, false, b_hi, ci, false);
        if (half == 0) {
#pragma unroll
            for (int t = 0; t < B; ++t) {
                acc[t] = fmaf(dw * smx[t][bi].d, (float)(ci[t] - 8 * smx[t][bi].s), acc[t]);
            }
        }
    }
#endif

    __shared__ float sm_m[4][B][33];
    if (half == 0) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            float g = 1.0f / (1.0f + __expf(-acc[t]));
            sm_m[m][t][r_half * 16 + col] = norm_buf[((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row] * g;
        }
    }
    __syncthreads();

    if (wid < B) {
        int row_o = row_base + lane;
        float v = (sm_m[0][wid][lane] + sm_m[1][wid][lane] + sm_m[2][wid][lane] + sm_m[3][wid][lane]) * 0.25f;
        dst[(size_t)wid * (size_t)n_embd + (size_t)row_o] = v;
        if (write_q8 && q8_out) {
            q4p_store_q8_1_warp(q8_out + (size_t)wid * (size_t)(n_embd >> 5) + n_tile, v, lane);
        }
    }
}

template<int B>
__global__ __launch_bounds__(256, 4) void rocm_hc_up_fast256_q4_wmma16_k(
    const uint8_t* __restrict__ w_up, const w_q8_1_blk* __restrict__ xq,
    const float* __restrict__ norm_buf, float* __restrict__ dst, w_q8_1_blk* __restrict__ q8_out,
    int n_embd, int write_q8)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int m = wid & 3;
    int r_half = wid >> 2;
    int row = row_base + r_half * 16 + col;

    __shared__ w_q8_1_blk smx[B][8];
    if (tid < B * 8) smx[tid >> 3][tid & 7] = xq[tid];
    __syncthreads();

    size_t rbytes = w_q4_soa_row_bytes(8);
    const uint8_t* rp = w_up + ((size_t)m * (size_t)n_embd + (size_t)row) * rbytes;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if RAD_ROCM_IS_GFX11
    const uint4* wq4 = reinterpret_cast<const uint4*>(rp);
    const __half* wd = reinterpret_cast<const __half*>(rp + 128u);
    int src_a = rad_gfx11_src_a(col);
    int t_load = (src_a < B) ? src_a : 0;
#pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        uint4 w4 = wq4[bi];
        float dw = __half2float(wd[bi]);
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i4_v b_lo = {(int32_t)(w4.x & 0x0F0F0F0Fu), (int32_t)(w4.y & 0x0F0F0F0Fu), (int32_t)(w4.z & 0x0F0F0F0Fu), (int32_t)(w4.w & 0x0F0F0F0Fu)};
        wmma_i4_v a_lo = {smx[t_load][bi].q[0], smx[t_load][bi].q[1], smx[t_load][bi].q[2], smx[t_load][bi].q[3]};
        ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(a_lo, b_lo, ci);
        wmma_i4_v b_hi = {(int32_t)((w4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((w4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((w4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((w4.w >> 4) & 0x0F0F0F0Fu)};
        wmma_i4_v a_hi = {smx[t_load][bi].q[4], smx[t_load][bi].q[5], smx[t_load][bi].q[6], smx[t_load][bi].q[7]};
        ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(a_hi, b_hi, ci);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int t = half * 8 + i;
            if (t < B) acc[i] = fmaf(dw * smx[t][bi].d, (float)(ci[i] - 8 * smx[t][bi].s), acc[i]);
        }
    }
#else
    const uint2* wq2 = reinterpret_cast<const uint2*>(rp);
    const __half* wd = reinterpret_cast<const __half*>(rp + 128u);
    int t_load = (col < B) ? col : 0;
#pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        uint2 w2 = wq2[bi * 2 + half];
        float dw = __half2float(wd[bi]);
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_i2_v b_lo = {(int32_t)(w2.x & 0x0F0F0F0Fu), (int32_t)(w2.y & 0x0F0F0F0Fu)};
        wmma_i2_v a_lo = {smx[t_load][bi].q[half * 2], smx[t_load][bi].q[half * 2 + 1]};
        ci = rad_wmma_i32_16x16x16_iu8(true, a_lo, false, b_lo, ci, false);
        wmma_i2_v b_hi = {(int32_t)((w2.x >> 4) & 0x0F0F0F0Fu), (int32_t)((w2.y >> 4) & 0x0F0F0F0Fu)};
        wmma_i2_v a_hi = {smx[t_load][bi].q[4 + half * 2], smx[t_load][bi].q[4 + half * 2 + 1]};
        ci = rad_wmma_i32_16x16x16_iu8(true, a_hi, false, b_hi, ci, false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int t = half * 8 + i;
            if (t < B) acc[i] = fmaf(dw * smx[t][bi].d, (float)(ci[i] - 8 * smx[t][bi].s), acc[i]);
        }
    }
#endif

    __shared__ float sm_m[4][B][33];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int t = half * 8 + i;
        if (t < B) {
            float g = 1.0f / (1.0f + __expf(-acc[i]));
            sm_m[m][t][r_half * 16 + col] = norm_buf[((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row] * g;
        }
    }
    __syncthreads();

    for (int t = wid; t < B; t += 8) {
        int row_o = row_base + lane;
        float v = (sm_m[0][t][lane] + sm_m[1][t][lane] + sm_m[2][t][lane] + sm_m[3][t][lane]) * 0.25f;
        dst[(size_t)t * (size_t)n_embd + (size_t)row_o] = v;
        if (write_q8 && q8_out) {
            q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(n_embd >> 5) + n_tile, v, lane);
        }
    }
}

extern "C" int rad_rocm_get_hc_norm_bf16(const float* p);

#if !RAD_ROCM_IS_GFX11
__global__ __launch_bounds__(256, 4) void rocm_hc_up_fast256_q4_wmma32_t256_k(
    const uint8_t* __restrict__ w_up, const w_q8_1_blk* __restrict__ xq,
    const float* __restrict__ norm_buf, float* __restrict__ dst, w_q8_1_blk* __restrict__ q8_out,
    int n_embd, int b_cnt, int write_q8, int nbf16)
{
    int n_tile = blockIdx.x;
    int t_off = blockIdx.y * 32;
    int nb = b_cnt - t_off;
    if (nb <= 0) return;
    if (nb > 32) nb = 32;
    int row_base = n_tile * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int r_half = wid >> 2;
    int m = wid & 3;
    int row = row_base + r_half * 16 + col;

    __shared__ union {
        struct {
            int2 xq[8][4][33];
            float xd[8][33];
            int32_t xs[8][33];
        } k;
        float m[4][32][33];
    } sm;
    if (tid < nb * 8) {
        int lt = tid >> 3;
        int bi = tid & 7;
        w_q8_1_blk xb = xq[(size_t)t_off * 8u + (size_t)tid];
        sm.k.xq[bi][0][lt] = make_int2(xb.q[0], xb.q[1]);
        sm.k.xq[bi][1][lt] = make_int2(xb.q[2], xb.q[3]);
        sm.k.xq[bi][2][lt] = make_int2(xb.q[4], xb.q[5]);
        sm.k.xq[bi][3][lt] = make_int2(xb.q[6], xb.q[7]);
        sm.k.xd[bi][lt] = xb.d;
        sm.k.xs[bi][lt] = 8 * xb.s;
    }
    __syncthreads();

    size_t rbytes = w_q4_soa_row_bytes(8);
    const uint8_t* rp = w_up + ((size_t)m * (size_t)n_embd + (size_t)row) * rbytes;
    const uint2* wq2 = reinterpret_cast<const uint2*>(rp);
    uint4 wd_u = *reinterpret_cast<const uint4*>(rp + 128u);
    const __half* wd = reinterpret_cast<const __half*>(&wd_u);
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int t_ld0 = (col < nb) ? col : 0;
    int t_ld1 = (16 + col < nb) ? (16 + col) : 0;
    bool has_hi = (nb > 16);
    uint2 nw = wq2[half];
#pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        uint2 w2 = nw;
        if (bi + 1 < 8) nw = wq2[(bi + 1) * 2 + half];
        float dw = __half2float(wd[bi]);
        wmma_i2_v b_lo = {(int32_t)(w2.x & 0x0F0F0F0Fu), (int32_t)(w2.y & 0x0F0F0F0Fu)};
        wmma_i2_v b_hi = {(int32_t)((w2.x >> 4) & 0x0F0F0F0Fu), (int32_t)((w2.y >> 4) & 0x0F0F0F0Fu)};
        {
            int2 xl = sm.k.xq[bi][half][t_ld0];
            int2 xh = sm.k.xq[bi][2 + half][t_ld0];
            wmma_i2_v a_lo = {xl.x, xl.y};
            wmma_i2_v a_hi = {xh.x, xh.y};
            wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
            ci = rad_wmma_i32_16x16x16_iu8(true, a_lo, false, b_lo, ci, false);
            ci = rad_wmma_i32_16x16x16_iu8(true, a_hi, false, b_hi, ci, false);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lt = half * 8 + i;
                if (lt < nb) acc0[i] = fmaf(dw * sm.k.xd[bi][lt], (float)(ci[i] - sm.k.xs[bi][lt]), acc0[i]);
            }
        }
        if (has_hi) {
            int2 xl = sm.k.xq[bi][half][t_ld1];
            int2 xh = sm.k.xq[bi][2 + half][t_ld1];
            wmma_i2_v a_lo = {xl.x, xl.y};
            wmma_i2_v a_hi = {xh.x, xh.y};
            wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
            ci = rad_wmma_i32_16x16x16_iu8(true, a_lo, false, b_lo, ci, false);
            ci = rad_wmma_i32_16x16x16_iu8(true, a_hi, false, b_hi, ci, false);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lt = 16 + half * 8 + i;
                if (lt < nb) acc1[i] = fmaf(dw * sm.k.xd[bi][lt], (float)(ci[i] - sm.k.xs[bi][lt]), acc1[i]);
            }
        }
    }
    __syncthreads();

    const uint16_t* norm_b16 = reinterpret_cast<const uint16_t*>(norm_buf);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lt = half * 8 + i;
        if (lt < nb) {
            int t = t_off + lt;
            float g = 1.0f / (1.0f + __expf(-acc0[i]));
            size_t nidx = ((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row;
            float nv = nbf16 ? __uint_as_float(((uint32_t)norm_b16[nidx]) << 16) : norm_buf[nidx];
            sm.m[m][lt][r_half * 16 + col] = nv * g;
        }
    }
    if (has_hi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = 16 + half * 8 + i;
            if (lt < nb) {
                int t = t_off + lt;
                float g = 1.0f / (1.0f + __expf(-acc1[i]));
                size_t nidx = ((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row;
                float nv = nbf16 ? __uint_as_float(((uint32_t)norm_b16[nidx]) << 16) : norm_buf[nidx];
                sm.m[m][lt][r_half * 16 + col] = nv * g;
            }
        }
    }
    __syncthreads();
    for (int lt = wid; lt < nb; lt += 8) {
        int t = t_off + lt;
        int row_o = row_base + lane;
        float v = (sm.m[0][lt][lane] + sm.m[1][lt][lane] + sm.m[2][lt][lane] + sm.m[3][lt][lane]) * 0.25f;
        dst[(size_t)t * (size_t)n_embd + (size_t)row_o] = v;
        if (write_q8 && q8_out) {
            q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(n_embd >> 5) + n_tile, v, lane);
        }
    }
}

__global__ __launch_bounds__(256, 6) void rocm_hc_up_fast256_q4_wmma16_t256_k(
    const uint8_t* __restrict__ w_up, const w_q8_1_blk* __restrict__ xq,
    const float* __restrict__ norm_buf, float* __restrict__ dst, w_q8_1_blk* __restrict__ q8_out,
    int n_embd, int b_cnt, int write_q8, int nbf16)
{
    int n_tile = blockIdx.x;
    int t_off = blockIdx.y * 16;
    int nb = b_cnt - t_off;
    if (nb <= 0) return;
    if (nb > 16) nb = 16;
    int row_base = n_tile * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int r_half = wid >> 2;
    int m = wid & 3;
    int row = row_base + r_half * 16 + col;

    __shared__ union {
        struct {
            int2 xq[8][4][17];
            float xd[8][17];
            int32_t xs[8][17];
        } k;
        float m[4][16][33];
    } sm;
    if (tid < nb * 8) {
        int lt = tid >> 3;
        int bi = tid & 7;
        w_q8_1_blk xb = xq[(size_t)t_off * 8u + (size_t)tid];
        sm.k.xq[bi][0][lt] = make_int2(xb.q[0], xb.q[1]);
        sm.k.xq[bi][1][lt] = make_int2(xb.q[2], xb.q[3]);
        sm.k.xq[bi][2][lt] = make_int2(xb.q[4], xb.q[5]);
        sm.k.xq[bi][3][lt] = make_int2(xb.q[6], xb.q[7]);
        sm.k.xd[bi][lt] = xb.d;
        sm.k.xs[bi][lt] = 8 * xb.s;
    }
    __syncthreads();

    size_t rbytes = w_q4_soa_row_bytes(8);
    const uint8_t* rp = w_up + ((size_t)m * (size_t)n_embd + (size_t)row) * rbytes;
    const uint2* wq2 = reinterpret_cast<const uint2*>(rp);
    uint4 wd_u = *reinterpret_cast<const uint4*>(rp + 128u);
    const __half* wd = reinterpret_cast<const __half*>(&wd_u);
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int t_ld0 = (col < nb) ? col : 0;
    uint2 nw = wq2[half];
#pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        uint2 w2 = nw;
        if (bi + 1 < 8) nw = wq2[(bi + 1) * 2 + half];
        float dw = __half2float(wd[bi]);
        wmma_i2_v b_lo = {(int32_t)(w2.x & 0x0F0F0F0Fu), (int32_t)(w2.y & 0x0F0F0F0Fu)};
        wmma_i2_v b_hi = {(int32_t)((w2.x >> 4) & 0x0F0F0F0Fu), (int32_t)((w2.y >> 4) & 0x0F0F0F0Fu)};
        int2 xl = sm.k.xq[bi][half][t_ld0];
        int2 xh = sm.k.xq[bi][2 + half][t_ld0];
        wmma_i2_v a_lo = {xl.x, xl.y};
        wmma_i2_v a_hi = {xh.x, xh.y};
        wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = rad_wmma_i32_16x16x16_iu8(true, a_lo, false, b_lo, ci, false);
        ci = rad_wmma_i32_16x16x16_iu8(true, a_hi, false, b_hi, ci, false);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = half * 8 + i;
            if (lt < nb) acc0[i] = fmaf(dw * sm.k.xd[bi][lt], (float)(ci[i] - sm.k.xs[bi][lt]), acc0[i]);
        }
    }
    const uint16_t* norm_b16 = reinterpret_cast<const uint16_t*>(norm_buf);
    float nvs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lt = half * 8 + i;
        if (lt < nb) {
            int t = t_off + lt;
            size_t nidx = ((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row;
            nvs[i] = nbf16 ? __uint_as_float(((uint32_t)norm_b16[nidx]) << 16) : norm_buf[nidx];
        } else {
            nvs[i] = 0.0f;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int lt = half * 8 + i;
        if (lt < nb) {
            float g = 1.0f / (1.0f + __expf(-acc0[i]));
            sm.m[m][lt][r_half * 16 + col] = nvs[i] * g;
        }
    }
    __syncthreads();
    for (int lt = wid; lt < nb; lt += 8) {
        int t = t_off + lt;
        int row_o = row_base + lane;
        float v = (sm.m[0][lt][lane] + sm.m[1][lt][lane] + sm.m[2][lt][lane] + sm.m[3][lt][lane]) * 0.25f;
        dst[(size_t)t * (size_t)n_embd + (size_t)row_o] = v;
        if (write_q8 && q8_out) {
            q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(n_embd >> 5) + n_tile, v, lane);
        }
    }
}
#endif

__global__ __launch_bounds__(512, 2) void rocm_hc_up_fast256_q4_wmma32_k(
    const uint8_t* __restrict__ w_up, const w_q8_1_blk* __restrict__ xq,
    const float* __restrict__ norm_buf, float* __restrict__ dst, w_q8_1_blk* __restrict__ q8_out,
    int n_embd, int b_cnt, int write_q8, int nbf16)
{
    int n_tile = blockIdx.x;
    int t_off = blockIdx.y * 32;
    int nb = b_cnt - t_off;
    if (nb <= 0) return;
    if (nb > 32) nb = 32;
    int row_base = n_tile * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int t_half = wid >> 3;
    int r_half = (wid >> 2) & 1;
    int m = wid & 3;
    int row = row_base + r_half * 16 + col;

    __shared__ union {
        struct {
            int2 xq[8][4][33];
            float xd[8][33];
            int32_t xs[8][33];
        } k;
        float m[4][32][33];
    } sm;
    if (tid < nb * 8) {
        int lt = tid >> 3;
        int bi = tid & 7;
        w_q8_1_blk xb = xq[(size_t)t_off * 8u + (size_t)tid];
        sm.k.xq[bi][0][lt] = make_int2(xb.q[0], xb.q[1]);
        sm.k.xq[bi][1][lt] = make_int2(xb.q[2], xb.q[3]);
        sm.k.xq[bi][2][lt] = make_int2(xb.q[4], xb.q[5]);
        sm.k.xq[bi][3][lt] = make_int2(xb.q[6], xb.q[7]);
        sm.k.xd[bi][lt] = xb.d;
        sm.k.xs[bi][lt] = 8 * xb.s;
    }
    __syncthreads();

    size_t rbytes = w_q4_soa_row_bytes(8);
    const uint8_t* rp = w_up + ((size_t)m * (size_t)n_embd + (size_t)row) * rbytes;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int tb = t_half * 16;
    if (tb < nb) {
#if RAD_ROCM_IS_GFX11
        const uint4* wq4 = reinterpret_cast<const uint4*>(rp);
        const __half* wd = reinterpret_cast<const __half*>(rp + 128u);
        int src_a = rad_gfx11_src_a(col);
        int t_ld = (tb + src_a < nb) ? (tb + src_a) : 0;
#pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            uint4 w4 = wq4[bi];
            float dw = __half2float(wd[bi]);
            wmma_i4_v b_lo = {(int32_t)(w4.x & 0x0F0F0F0Fu), (int32_t)(w4.y & 0x0F0F0F0Fu), (int32_t)(w4.z & 0x0F0F0F0Fu), (int32_t)(w4.w & 0x0F0F0F0Fu)};
            wmma_i4_v b_hi = {(int32_t)((w4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((w4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((w4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((w4.w >> 4) & 0x0F0F0F0Fu)};
            int2 xl0 = sm.k.xq[bi][0][t_ld], xl1 = sm.k.xq[bi][1][t_ld];
            int2 xh0 = sm.k.xq[bi][2][t_ld], xh1 = sm.k.xq[bi][3][t_ld];
            wmma_i4_v a_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
            wmma_i4_v a_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
            wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
            ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(a_lo, b_lo, ci);
            ci = rad_wmma_i32_16x16x16_iu8_gfx11<true, false>(a_hi, b_hi, ci);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lt = tb + half * 8 + i;
                if (lt < nb) acc[i] = fmaf(dw * sm.k.xd[bi][lt], (float)(ci[i] - sm.k.xs[bi][lt]), acc[i]);
            }
        }
#else
        const uint2* wq2 = reinterpret_cast<const uint2*>(rp);
        const __half* wd = reinterpret_cast<const __half*>(rp + 128u);
        int t_ld = (tb + col < nb) ? (tb + col) : 0;
#pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            uint2 w2 = wq2[bi * 2 + half];
            float dw = __half2float(wd[bi]);
            wmma_i2_v b_lo = {(int32_t)(w2.x & 0x0F0F0F0Fu), (int32_t)(w2.y & 0x0F0F0F0Fu)};
            wmma_i2_v b_hi = {(int32_t)((w2.x >> 4) & 0x0F0F0F0Fu), (int32_t)((w2.y >> 4) & 0x0F0F0F0Fu)};
            int2 xl = sm.k.xq[bi][half][t_ld];
            int2 xh = sm.k.xq[bi][2 + half][t_ld];
            wmma_i2_v a_lo = {xl.x, xl.y};
            wmma_i2_v a_hi = {xh.x, xh.y};
            wmma_i8_v ci = {0, 0, 0, 0, 0, 0, 0, 0};
            ci = rad_wmma_i32_16x16x16_iu8(true, a_lo, false, b_lo, ci, false);
            ci = rad_wmma_i32_16x16x16_iu8(true, a_hi, false, b_hi, ci, false);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lt = tb + half * 8 + i;
                if (lt < nb) acc[i] = fmaf(dw * sm.k.xd[bi][lt], (float)(ci[i] - sm.k.xs[bi][lt]), acc[i]);
            }
        }
#endif
    }
    __syncthreads();

    if (tb < nb) {
        const uint16_t* norm_b16 = reinterpret_cast<const uint16_t*>(norm_buf);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lt = tb + half * 8 + i;
            if (lt < nb) {
                int t = t_off + lt;
                float g = 1.0f / (1.0f + __expf(-acc[i]));
                size_t nidx = ((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row;
                float nv = nbf16 ? __uint_as_float(((uint32_t)norm_b16[nidx]) << 16) : norm_buf[nidx];
                sm.m[m][lt][r_half * 16 + col] = nv * g;
            }
        }
    }
    __syncthreads();
    for (int lt = wid; lt < nb; lt += 16) {
        int t = t_off + lt;
        int row_o = row_base + lane;
        float v = (sm.m[0][lt][lane] + sm.m[1][lt][lane] + sm.m[2][lt][lane] + sm.m[3][lt][lane]) * 0.25f;
        dst[(size_t)t * (size_t)n_embd + (size_t)row_o] = v;
        if (write_q8 && q8_out) {
            q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(n_embd >> 5) + n_tile, v, lane);
        }
    }
}

template<int B>
__global__ void rocm_hc_up_fast256_q4_k(
    const uint8_t* __restrict__ w_up, const w_q8_1_blk* __restrict__ xq,
    const float* __restrict__ norm_buf, float* __restrict__ dst, w_q8_1_blk* __restrict__ q8_out,
    int n_embd, int write_q8)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ w_q8_1_blk smx[B][8];
    if (tid < B * 8) smx[tid >> 3][tid & 7] = xq[tid];
    __syncthreads();
    int m = lane >> 3;
    int bi = lane & 7;
    size_t rbytes = w_q4_soa_row_bytes(8);
    __shared__ float sm_out[B][32];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int row = row_base + wid * 2 + r;
        const uint8_t* rp = w_up + ((size_t)m * (size_t)n_embd + (size_t)row) * rbytes;
        uint4 q4 = reinterpret_cast<const uint4*>(rp)[bi];
        float dw = __half2float(reinterpret_cast<const __half*>(rp + 128u)[bi]);
        int32_t wl0 = (int32_t)(q4.x & 0x0F0F0F0Fu), wl1 = (int32_t)(q4.y & 0x0F0F0F0Fu);
        int32_t wl2 = (int32_t)(q4.z & 0x0F0F0F0Fu), wl3 = (int32_t)(q4.w & 0x0F0F0F0Fu);
        int32_t wh0 = (int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), wh1 = (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu);
        int32_t wh2 = (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), wh3 = (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const w_q8_1_blk& xb = smx[t][bi];
            int32_t s0 = 0, s1 = 0;
            s0 = rad_sudot4(false, wl0, true, xb.q[0], s0, false);
            s1 = rad_sudot4(false, wl1, true, xb.q[1], s1, false);
            s0 = rad_sudot4(false, wl2, true, xb.q[2], s0, false);
            s1 = rad_sudot4(false, wl3, true, xb.q[3], s1, false);
            s0 = rad_sudot4(false, wh0, true, xb.q[4], s0, false);
            s1 = rad_sudot4(false, wh1, true, xb.q[5], s1, false);
            s0 = rad_sudot4(false, wh2, true, xb.q[6], s0, false);
            s1 = rad_sudot4(false, wh3, true, xb.q[7], s1, false);
            float dot = dw * xb.d * (float)((s0 + s1) - 8 * xb.s);
            dot += __shfl_xor(dot, 1, 32);
            dot += __shfl_xor(dot, 2, 32);
            dot += __shfl_xor(dot, 4, 32);
            float contrib = 0.0f;
            if (bi == 0) {
                float g = 1.0f / (1.0f + __expf(-dot));
                contrib = norm_buf[((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row] * g;
            }
            contrib += __shfl_xor(contrib, 8, 32);
            contrib += __shfl_xor(contrib, 16, 32);
            if (lane == 0) sm_out[t][wid * 2 + r] = contrib * 0.25f;
        }
    }
    __syncthreads();
    if (wid < B) {
        int row_o = row_base + lane;
        float v = sm_out[wid][lane];
        dst[(size_t)wid * (size_t)n_embd + (size_t)row_o] = v;
        if (write_q8 && q8_out) {
            q4p_store_q8_1_warp(q8_out + (size_t)wid * (size_t)(n_embd >> 5) + n_tile, v, lane);
        }
    }
}

template<int B>
__global__ void rocm_hc_up_fast_q4_k(
    const uint8_t* __restrict__ w_up, const w_q8_1_blk* __restrict__ xq,
    const float* __restrict__ norm_buf, float* __restrict__ dst, w_q8_1_blk* __restrict__ q8_out,
    int n_embd, int write_q8)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ w_q8_1_blk smx[B][2];
    if (tid < B * 2) smx[tid >> 1][tid & 1] = xq[tid];
    __syncthreads();
    int r_in_w = lane >> 3;
    int m = (lane >> 1) & 3;
    int bi = lane & 1;
    int row = row_base + wid * 4 + r_in_w;
    size_t rbytes = w_q4_soa_row_bytes(2);
    const uint8_t* rp = w_up + ((size_t)m * (size_t)n_embd + (size_t)row) * rbytes;
    uint4 q4 = reinterpret_cast<const uint4*>(rp)[bi];
    float dw = __half2float(reinterpret_cast<const __half*>(rp + 32u)[bi]);
    __shared__ float sm_out[B][32];
#pragma unroll
    for (int t = 0; t < B; ++t) {
        float dot = q4p_dot_q4_soa_q8_1(q4, dw, smx[t][bi]);
        dot += __shfl_xor(dot, 1, 32);
        float contrib = 0.0f;
        if (bi == 0) {
            float g = 1.0f / (1.0f + __expf(-dot));
            contrib = norm_buf[((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row] * g;
        }
        contrib += __shfl_xor(contrib, 2, 32);
        contrib += __shfl_xor(contrib, 4, 32);
        if ((lane & 7) == 0) sm_out[t][wid * 4 + r_in_w] = contrib * 0.25f;
    }
    __syncthreads();
    if (wid < B) {
        int row_o = row_base + lane;
        float v = sm_out[wid][lane];
        dst[(size_t)wid * (size_t)n_embd + (size_t)row_o] = v;
        if (write_q8 && q8_out) {
            q4p_store_q8_1_warp(q8_out + (size_t)wid * (size_t)(n_embd >> 5) + n_tile, v, lane);
        }
    }
}

extern "C" int rad_rocm_hc_up_fast_q4(
    hipStream_t s, const uint8_t* w_up, const void* xq, const float* norm_buf,
    float* dst, void* q8_out, int n_embd, int low_rank, int hc_mult, int b, int write_q8)
{
    if (b < 1 || b > 128 || hc_mult != 4 || (n_embd & 31) != 0) return 1;
    const w_q8_1_blk* xqp = reinterpret_cast<const w_q8_1_blk*>(xq);
    w_q8_1_blk* q8p = reinterpret_cast<w_q8_1_blk*>(q8_out);
    dim3 g((unsigned)(n_embd >> 5)), bk(256), bk512(512);
    if (low_rank == 256) {
#if defined(RAD_GFX12) || defined(RAD_HAS_WMMA)
        static int hc_up_wmma = -1;
        if (hc_up_wmma < 0) {
            int dev = 0;
            hipDeviceProp_t prop{};
            hc_up_wmma = (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.warpSize == 32 && prop.major >= 11) ? 1 : 0;
        }
        if (hc_up_wmma) {
            if (b > 16) {
                int nbf16 = rad_rocm_get_hc_norm_bf16(norm_buf);
#if !RAD_ROCM_IS_GFX11
                static int hcu_b16 = -1;
                if (hcu_b16 < 0) {
                    const char* ev = getenv("RAD_HCU_B16");
                    hcu_b16 = (ev && ev[0] == '0') ? 0 : 1;
                }
                if (hcu_b16 && b <= 64 && rad_rocm_device_is_gfx12()) {
                    rocm_hc_up_fast256_q4_wmma16_t256_k<<<dim3((unsigned)(n_embd >> 5), (unsigned)((b + 15) / 16)), bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, b, write_q8, nbf16);
                    return 0;
                }
                static int hcu_t256 = -1;
                if (hcu_t256 < 0) {
                    const char* ev = getenv("RAD_HCU_T256");
                    hcu_t256 = (ev && ev[0] == '0') ? 0 : 1;
                }
                if (hcu_t256 && rad_rocm_device_is_gfx12()) {
                    rocm_hc_up_fast256_q4_wmma32_t256_k<<<dim3((unsigned)(n_embd >> 5), (unsigned)((b + 31) / 32)), bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, b, write_q8, nbf16);
                    return 0;
                }
#endif
                rocm_hc_up_fast256_q4_wmma32_k<<<dim3((unsigned)(n_embd >> 5), (unsigned)((b + 31) / 32)), bk512, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, b, write_q8, nbf16);
                return 0;
            }
            switch (b) {
                case 1: rocm_hc_up_fast256_q4_wmma_k<1><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 2: rocm_hc_up_fast256_q4_wmma_k<2><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 3: rocm_hc_up_fast256_q4_wmma_k<3><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 4: rocm_hc_up_fast256_q4_wmma_k<4><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 5: rocm_hc_up_fast256_q4_wmma_k<5><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 6: rocm_hc_up_fast256_q4_wmma_k<6><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 7: rocm_hc_up_fast256_q4_wmma_k<7><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 8: rocm_hc_up_fast256_q4_wmma_k<8><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 9: rocm_hc_up_fast256_q4_wmma16_k<9><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 10: rocm_hc_up_fast256_q4_wmma16_k<10><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 11: rocm_hc_up_fast256_q4_wmma16_k<11><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 12: rocm_hc_up_fast256_q4_wmma16_k<12><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 13: rocm_hc_up_fast256_q4_wmma16_k<13><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 14: rocm_hc_up_fast256_q4_wmma16_k<14><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 15: rocm_hc_up_fast256_q4_wmma16_k<15><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                case 16: rocm_hc_up_fast256_q4_wmma16_k<16><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
                default: break;
            }
        }
#endif
        if (b > 8) return 1;
        switch (b) {
            case 1: rocm_hc_up_fast256_q4_k<1><<<g, bk512, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
            case 2: rocm_hc_up_fast256_q4_k<2><<<g, bk512, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
            case 3: rocm_hc_up_fast256_q4_k<3><<<g, bk512, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
            case 4: rocm_hc_up_fast256_q4_k<4><<<g, bk512, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
            case 5: rocm_hc_up_fast256_q4_k<5><<<g, bk512, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
            case 6: rocm_hc_up_fast256_q4_k<6><<<g, bk512, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
            case 7: rocm_hc_up_fast256_q4_k<7><<<g, bk512, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
            case 8: rocm_hc_up_fast256_q4_k<8><<<g, bk512, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
            default: return 1;
        }
    }
    if (low_rank != 64) return 1;
    switch (b) {
        case 1: rocm_hc_up_fast_q4_k<1><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
        case 2: rocm_hc_up_fast_q4_k<2><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
        case 3: rocm_hc_up_fast_q4_k<3><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
        case 4: rocm_hc_up_fast_q4_k<4><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
        case 5: rocm_hc_up_fast_q4_k<5><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
        case 6: rocm_hc_up_fast_q4_k<6><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
        case 7: rocm_hc_up_fast_q4_k<7><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
        case 8: rocm_hc_up_fast_q4_k<8><<<g, bk, 0, s>>>(w_up, xqp, norm_buf, dst, q8p, n_embd, write_q8); return 0;
        default: return 1;
    }
}

__global__ void rad_llm_hc_down_silu_inject_q4_k(
    const uint8_t* __restrict__ w_down, const w_q8_1_blk* __restrict__ xq,
    w_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k_dim, int hc_mult, int b_cnt, int fused_inject)
{
    int n_tile = blockIdx.x, t = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_out || t >= b_cnt) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    const w_q8_1_blk* xqt = xq + (size_t)t * nblk;
    float acc0 = 0.0f, acc1 = 0.0f;
    int r0 = min(row_base + wid * 2, n_out - 1);
    int r1 = min(row_base + wid * 2 + 1, n_out - 1);
    const uint8_t* rp0 = w_down + (size_t)r0 * rbytes;
    const uint8_t* rp1 = w_down + (size_t)r1 * rbytes;
    const uint4* wq0 = reinterpret_cast<const uint4*>(rp0);
    const __half* wd0 = reinterpret_cast<const __half*>(rp0 + (size_t)nblk * 16u);
    const uint4* wq1 = reinterpret_cast<const uint4*>(rp1);
    const __half* wd1 = reinterpret_cast<const __half*>(rp1 + (size_t)nblk * 16u);
    for (int bi = lane; bi < nblk; bi += 32) {
        w_q8_1_blk xb = xqt[bi];
        acc0 += q4p_dot_q4_soa_q8_1(wq0[bi], __half2float(wd0[bi]), xb);
        acc1 += q4p_dot_q4_soa_q8_1(wq1[bi], __half2float(wd1[bi]), xb);
    }
    __shared__ float sm[32];
    float s0 = w_warp_sum32(acc0);
    float s1 = w_warp_sum32(acc1);
    if (lane == 0) {
        sm[wid * 2] = s0;
        sm[wid * 2 + 1] = s1;
    }
    __syncthreads();
    if (tid < 32) {
        int row = row_base + tid;
        float val = sm[tid] / (float)hc_mult;
        if (row_base < low_rank) {
            float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
            q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, tid);
        }
        if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
            inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
        }
    }
}

__global__ void rad_llm_hc_up_collapse_q4_k(
    const uint8_t* __restrict__ w_up, const w_q8_1_blk* __restrict__ xq,
    const float* __restrict__ norm_buf, float* __restrict__ dst, w_q8_1_blk* __restrict__ q8_out,
    int n_embd, int low_rank, int hc_mult, int b_cnt, int write_q8)
{
    int n_tile = blockIdx.x, t = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_embd || t >= b_cnt) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = low_rank >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ w_q8_1_blk smx[32];
    if (tid < nblk && nblk <= 32) smx[tid] = xq[(size_t)t * nblk + tid];
    __syncthreads();
    int m = lane >> 3;
    int bi0 = lane & 7;
    __shared__ float sm_out[32];
    for (int r = 0; r < 4; ++r) {
        int row = row_base + wid * 4 + r;
        float dot_m = 0.0f;
        if (row < n_embd && m < hc_mult) {
            const uint8_t* rp = w_up + ((size_t)m * n_embd + row) * rbytes;
            const uint4* wq = reinterpret_cast<const uint4*>(rp);
            const __half* wd = reinterpret_cast<const __half*>(rp + (size_t)nblk * 16u);
            for (int bi = bi0; bi < nblk; bi += 8) {
                w_q8_1_blk xb = (nblk <= 32) ? smx[bi] : xq[(size_t)t * nblk + bi];
                dot_m += q4p_dot_q4_soa_q8_1(wq[bi], __half2float(wd[bi]), xb);
            }
        }
        dot_m += __shfl_xor(dot_m, 1, 32);
        dot_m += __shfl_xor(dot_m, 2, 32);
        dot_m += __shfl_xor(dot_m, 4, 32);
        float contrib = 0.0f;
        if (bi0 == 0 && m < hc_mult && row < n_embd) {
            float g = 1.0f / (1.0f + __expf(-dot_m));
            contrib = norm_buf[((size_t)t * hc_mult + m) * n_embd + row] * g;
        }
        float tot = w_warp_sum32(contrib);
        if (lane == 0) sm_out[wid * 4 + r] = tot / (float)hc_mult;
    }
    __syncthreads();
    if (tid < 32) {
        int row = row_base + tid;
        float v = (row < n_embd) ? sm_out[tid] : 0.0f;
        if (row < n_embd) dst[(size_t)t * n_embd + row] = v;
        if (write_q8 && q8_out) q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(n_embd >> 5) + n_tile, v, tid);
    }
}

template<int B>
__global__ void rocm_hc_down_fast_q4_k(
    const uint8_t* __restrict__ w_down, const w_q8_1_blk* __restrict__ xq,
    w_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k_dim, int hc_mult, int fused_inject)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    if (row_base >= n_out) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    int r0 = min(row_base + wid * 2, n_out - 1);
    int r1 = min(row_base + wid * 2 + 1, n_out - 1);
    const uint8_t* rp0 = w_down + (size_t)r0 * rbytes;
    const uint8_t* rp1 = w_down + (size_t)r1 * rbytes;
    const uint4* wq0 = reinterpret_cast<const uint4*>(rp0);
    const __half* wd0 = reinterpret_cast<const __half*>(rp0 + (size_t)nblk * 16u);
    const uint4* wq1 = reinterpret_cast<const uint4*>(rp1);
    const __half* wd1 = reinterpret_cast<const __half*>(rp1 + (size_t)nblk * 16u);
    float acc0[B], acc1[B];
#pragma unroll
    for (int t = 0; t < B; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (int bi = lane; bi < nblk; bi += 32) {
        uint4 q0 = wq0[bi], q1 = wq1[bi];
        float d0 = __half2float(wd0[bi]), d1 = __half2float(wd1[bi]);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            w_q8_1_blk xb = xq[(size_t)t * nblk + bi];
            acc0[t] += q4p_dot_q4_soa_q8_1(q0, d0, xb);
            acc1[t] += q4p_dot_q4_soa_q8_1(q1, d1, xb);
        }
    }
    __shared__ float sm[B][32];
#pragma unroll
    for (int t = 0; t < B; ++t) {
        float s0 = w_warp_sum32(acc0[t]);
        float s1 = w_warp_sum32(acc1[t]);
        if (lane == 0) {
            sm[t][wid * 2] = s0;
            sm[t][wid * 2 + 1] = s1;
        }
    }
    __syncthreads();
    if (wid < B) {
        int t = wid;
        int row = row_base + lane;
        float val = sm[t][lane] / (float)hc_mult;
        if (row_base < low_rank) {
            float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
            q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, lane);
        }
        if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
            inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
        }
    }
}

static float* g_rocm_hcd_part = nullptr;
static size_t g_rocm_hcd_part_cap = 0;
static unsigned int* g_rocm_hcd_cnt = nullptr;

template<int B>
__global__ void rocm_hc_down_splitk_q4_k(
    const uint8_t* __restrict__ w_down, const w_q8_1_blk* __restrict__ xq,
    float* __restrict__ part, unsigned int* __restrict__ cnt,
    w_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k_dim, int hc_mult, int fused_inject, int n_splits)
{
    int n_tile = blockIdx.x, sp = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_out || sp >= n_splits) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5;
    int chunk = (nblk + n_splits - 1) / n_splits;
    int b0 = sp * chunk;
    int b1 = min(nblk, b0 + chunk);
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    int r0 = min(row_base + wid * 2, n_out - 1);
    int r1 = min(row_base + wid * 2 + 1, n_out - 1);
    const uint8_t* rp0 = w_down + (size_t)r0 * rbytes;
    const uint8_t* rp1 = w_down + (size_t)r1 * rbytes;
    const uint4* wq0 = reinterpret_cast<const uint4*>(rp0);
    const __half* wd0 = reinterpret_cast<const __half*>(rp0 + (size_t)nblk * 16u);
    const uint4* wq1 = reinterpret_cast<const uint4*>(rp1);
    const __half* wd1 = reinterpret_cast<const __half*>(rp1 + (size_t)nblk * 16u);
    float acc0[B], acc1[B];
#pragma unroll
    for (int t = 0; t < B; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    if constexpr (B == 1) {
        for (int bi = b0 + lane; bi < b1; bi += 32) {
            w_q8_1_blk xb = xq[bi];
            acc0[0] += q4p_dot_q4_soa_q8_1(wq0[bi], __half2float(wd0[bi]), xb);
            acc1[0] += q4p_dot_q4_soa_q8_1(wq1[bi], __half2float(wd1[bi]), xb);
        }
    } else {
        __shared__ w_q8_1_blk smx[B][32];
        for (int k0 = b0; k0 < b1; k0 += 32) {
            int bi = k0 + lane;
            if (wid < B && bi < b1) smx[wid][lane] = xq[(size_t)wid * nblk + bi];
            __syncthreads();
            if (bi < b1) {
                uint4 q0 = wq0[bi], q1 = wq1[bi];
                float d0 = __half2float(wd0[bi]), d1 = __half2float(wd1[bi]);
                int32_t a0_0 = (int32_t)(q0.x & 0x0F0F0F0Fu), a0_1 = (int32_t)(q0.y & 0x0F0F0F0Fu);
                int32_t a0_2 = (int32_t)(q0.z & 0x0F0F0F0Fu), a0_3 = (int32_t)(q0.w & 0x0F0F0F0Fu);
                int32_t a0_4 = (int32_t)((q0.x >> 4) & 0x0F0F0F0Fu), a0_5 = (int32_t)((q0.y >> 4) & 0x0F0F0F0Fu);
                int32_t a0_6 = (int32_t)((q0.z >> 4) & 0x0F0F0F0Fu), a0_7 = (int32_t)((q0.w >> 4) & 0x0F0F0F0Fu);
                int32_t a1_0 = (int32_t)(q1.x & 0x0F0F0F0Fu), a1_1 = (int32_t)(q1.y & 0x0F0F0F0Fu);
                int32_t a1_2 = (int32_t)(q1.z & 0x0F0F0F0Fu), a1_3 = (int32_t)(q1.w & 0x0F0F0F0Fu);
                int32_t a1_4 = (int32_t)((q1.x >> 4) & 0x0F0F0F0Fu), a1_5 = (int32_t)((q1.y >> 4) & 0x0F0F0F0Fu);
                int32_t a1_6 = (int32_t)((q1.z >> 4) & 0x0F0F0F0Fu), a1_7 = (int32_t)((q1.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    const w_q8_1_blk& xb = smx[t][lane];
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
                    acc0[t] = fmaf(d0 * xb.d, (float)((s0a + s0b) - 8 * xb.s), acc0[t]);
                    acc1[t] = fmaf(d1 * xb.d, (float)((s1a + s1b) - 8 * xb.s), acc1[t]);
                }
            }
            if (k0 + 32 < b1) __syncthreads();
        }
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        float s0 = w_warp_sum32(acc0[t]);
        float s1 = w_warp_sum32(acc1[t]);
        if (lane == 0) {
            size_t base = ((size_t)t * (size_t)n_splits + (size_t)sp) * (size_t)n_out;
            part[base + (size_t)r0] = s0;
            if (row_base + wid * 2 + 1 < n_out) part[base + (size_t)r1] = s1;
        }
    }
    if (cnt) {
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        __shared__ int sm_last;
        if (tid == 0) {
            unsigned int prev = __hip_atomic_fetch_add(&cnt[n_tile], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            sm_last = ((int)prev + 1 == n_splits) ? 1 : 0;
            if (sm_last) __hip_atomic_exchange(&cnt[n_tile], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (sm_last && wid < B) {
            int t = wid;
            int row = row_base + lane;
            float sum = 0.0f;
            if (row < n_out) {
                size_t tbase = (size_t)t * (size_t)n_splits * (size_t)n_out + (size_t)row;
                for (int s_i = 0; s_i < n_splits; ++s_i) {
                    sum += __hip_atomic_load(&part[tbase + (size_t)s_i * (size_t)n_out], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            float val = sum / (float)hc_mult;
            if (row_base < low_rank) {
                float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
                q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, lane);
            }
            if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
                inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
            }
        }
    }
}

__global__ void rocm_hc_down_splitk_reduce_b4_k(
    const float* __restrict__ part, w_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int hc_mult, int fused_inject, int n_splits, int B)
{
    int n_tile = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.y * 4 + wid;
    if (t >= B) return;
    int row_base = n_tile * 32;
    int row = row_base + lane;
    float sum = 0.0f;
    if (row < n_out) {
        size_t tbase = (size_t)t * (size_t)n_splits * (size_t)n_out + (size_t)row;
        for (int sp = 0; sp < n_splits; ++sp) sum += part[tbase + (size_t)sp * (size_t)n_out];
    }
    float val = sum / (float)hc_mult;
    if (row_base < low_rank) {
        float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
        q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, lane);
    }
    if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
        inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
    }
}

__global__ void rocm_hc_down_splitk_reduce_k(
    const float* __restrict__ part, w_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int hc_mult, int fused_inject, int n_splits)
{
    int n_tile = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    int row_base = n_tile * 32;
    int row = row_base + lane;
    float sum = 0.0f;
    if (row < n_out) {
        size_t tbase = (size_t)t * (size_t)n_splits * (size_t)n_out + (size_t)row;
        for (int sp = 0; sp < n_splits; ++sp) sum += part[tbase + (size_t)sp * (size_t)n_out];
    }
    float val = sum / (float)hc_mult;
    if (row_base < low_rank) {
        float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
        q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, lane);
    }
    if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
        inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
    }
}

template<bool TWO_N>
__global__ __launch_bounds__(128, 4) void rocm_hc_down_splitk_wmma_q4_k(
    const uint8_t* __restrict__ w_down, const w_q8_1_blk* __restrict__ xq,
    float* __restrict__ part, unsigned int* __restrict__ cnt,
    w_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k_dim, int hc_mult, int fused_inject, int B, int n_splits)
{
    int blk_row0 = blockIdx.x * 64;
    int sp = blockIdx.y;
    int t0 = blockIdx.z * (TWO_N ? 32 : 16);
    if (blk_row0 >= n_out || sp >= n_splits || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int nblk = k_dim >> 5;
    int chunk = ((nblk + n_splits - 1) / n_splits + 1) & ~1;
    int b_beg = sp * chunk;
    int b_end = min(nblk, b_beg + chunk);
    if (b_beg >= b_end) {
        if (t0 + col < B) {
            size_t base = ((size_t)(t0 + col) * (size_t)n_splits + (size_t)sp) * (size_t)n_out;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + warp * 16 + half * 8 + i;
                if (r < n_out) part[base + (size_t)r] = 0.0f;
            }
        }
        if constexpr (TWO_N) {
            if (t0 + 16 + col < B) {
                size_t base = ((size_t)(t0 + 16 + col) * (size_t)n_splits + (size_t)sp) * (size_t)n_out;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int r = blk_row0 + warp * 16 + half * 8 + i;
                    if (r < n_out) part[base + (size_t)r] = 0.0f;
                }
            }
        }
    } else {
        size_t rbytes = w_q4_soa_row_bytes(nblk);
        __shared__ uint4 sm_wq[2][2][64];
        __shared__ float sm_dw[2][2][64];
        __shared__ int2 sm_xq[2][2][4][TWO_N ? 34 : 18];
        __shared__ float sm_xd[2][2][TWO_N ? 32 : 16];
        __shared__ int32_t sm_xs[2][2][TWO_N ? 32 : 16];
        int r_loc = tid >> 1;
        int kb_load = tid & 1;
        int r_g = min(blk_row0 + r_loc, n_out - 1);
        const uint8_t* wr = w_down + (size_t)r_g * rbytes;
        const uint4* qr = reinterpret_cast<const uint4*>(wr);
        const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
        int max_t = TWO_N ? 32 : 16;
        bool load_x = (r_loc < max_t);
        int t_g = min(t0 + (load_x ? r_loc : 0), B - 1);
        const w_q8_1_blk* xr = xq + (size_t)t_g * nblk;
        int m0 = warp * 16;
        float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint4 pw = make_uint4(0, 0, 0, 0);
        float pd = 0.0f;
        w_q8_1_blk pxb = {};
        auto prefetch_g = [&](int b0) {
            int b = b0 + kb_load;
            if (b < b_end) {
                pw = qr[b];
                pd = __half2float(dr[b]);
                if (load_x) pxb = xr[b];
            } else {
                pw = make_uint4(0, 0, 0, 0);
                pd = 0.0f;
                if (load_x) { pxb.d = 0.0f; pxb.s = 0; }
            }
        };
        auto commit_lds = [&](int buf) {
            sm_wq[buf][kb_load][r_loc] = pw;
            sm_dw[buf][kb_load][r_loc] = pd;
            if (load_x) {
                sm_xq[buf][kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
                sm_xq[buf][kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
                sm_xq[buf][kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
                sm_xq[buf][kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
                sm_xd[buf][kb_load][r_loc] = pxb.d;
                sm_xs[buf][kb_load][r_loc] = 8 * pxb.s;
            }
        };
        prefetch_g(b_beg);
        commit_lds(0);
        __syncthreads();
        for (int b0 = b_beg, step = 0; b0 < b_end; b0 += 2, ++step) {
            int cb = step & 1;
            int nb = cb ^ 1;
            if (b0 + 2 < b_end) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[cb][kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 x0l0 = sm_xq[cb][kb][0][col], x0l1 = sm_xq[cb][kb][1][col];
                int2 x0h0 = sm_xq[cb][kb][2][col], x0h1 = sm_xq[cb][kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b0_lo, cv0);
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b0_hi, cv0);
                float xd0 = sm_xd[cb][kb][col];
                int32_t xs0 = sm_xs[cb][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cb][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)(cv0[i] - xs0), acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l0 = sm_xq[cb][kb][0][16 + col], x1l1 = sm_xq[cb][kb][1][16 + col];
                    int2 x1h0 = sm_xq[cb][kb][2][16 + col], x1h1 = sm_xq[cb][kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b1_lo, cv1);
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b1_hi, cv1);
                    float xd1 = sm_xd[cb][kb][16 + col];
                    int32_t xs1 = sm_xs[cb][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cb][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)(cv1[i] - xs1), acc1[i]);
                    }
                }
#else
                uint4 q4 = sm_wq[cb][kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 x0l = sm_xq[cb][kb][half][col];
                int2 x0h = sm_xq[cb][kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b0_lo, cv0, false);
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b0_hi, cv0, false);
                float xd0 = sm_xd[cb][kb][col];
                int32_t xs0 = sm_xs[cb][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cb][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)(cv0[i] - xs0), acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l = sm_xq[cb][kb][half][16 + col];
                    int2 x1h = sm_xq[cb][kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b1_lo, cv1, false);
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b1_hi, cv1, false);
                    float xd1 = sm_xd[cb][kb][16 + col];
                    int32_t xs1 = sm_xs[cb][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cb][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)(cv1[i] - xs1), acc1[i]);
                    }
                }
#endif
            }
            if (b0 + 2 < b_end) { commit_lds(nb); __syncthreads(); }
        }
        if (t0 + col < B) {
            size_t base = ((size_t)(t0 + col) * (size_t)n_splits + (size_t)sp) * (size_t)n_out;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n_out) part[base + (size_t)r] = acc0[i];
            }
        }
        if constexpr (TWO_N) {
            if (t0 + 16 + col < B) {
                size_t base = ((size_t)(t0 + 16 + col) * (size_t)n_splits + (size_t)sp) * (size_t)n_out;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int r = blk_row0 + m0 + half * 8 + i;
                    if (r < n_out) part[base + (size_t)r] = acc1[i];
                }
            }
        }
    }
    if (cnt) {
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        int cnt_idx = blockIdx.z * gridDim.x + blockIdx.x;
        __shared__ int sm_last;
        if (tid == 0) {
            unsigned int prev = __hip_atomic_fetch_add(&cnt[cnt_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            sm_last = ((int)prev + 1 == n_splits) ? 1 : 0;
            if (sm_last) __hip_atomic_exchange(&cnt[cnt_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (sm_last) {
            int t_cnt = min(TWO_N ? 32 : 16, B - t0);
            for (int tile_off = 0; tile_off < 2; ++tile_off) {
                int n_tile = blockIdx.x * 2 + tile_off;
                int row_base = n_tile * 32;
                if (row_base >= n_out) break;
                for (int lt = warp; lt < t_cnt; lt += 4) {
                    int t = t0 + lt;
                    int row = row_base + lane;
                    float sum = 0.0f;
                    if (row < n_out) {
                        size_t tbase = (size_t)t * (size_t)n_splits * (size_t)n_out + (size_t)row;
                        for (int s_i = 0; s_i < n_splits; ++s_i) {
                            sum += __hip_atomic_load(&part[tbase + (size_t)s_i * (size_t)n_out], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                    float val = sum / (float)hc_mult;
                    if (row_base < low_rank) {
                        float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
                        q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, lane);
                    }
                    if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
                        inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 2) void rocm_hc_down_splitk_wmma_b32_q4_k(
    const uint8_t* __restrict__ w_down, const w_q8_1_blk* __restrict__ xq,
    float* __restrict__ part, unsigned int* __restrict__ cnt,
    w_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k_dim, int hc_mult, int fused_inject, int B, int n_splits)
{
    int blk_row0 = blockIdx.x * 64;
    int sp = blockIdx.y;
    int t0 = blockIdx.z * 32;
    if (blk_row0 >= n_out || sp >= n_splits || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int warp_m = warp >> 1;
    int warp_n = warp & 1;
    int m0 = warp_m * 16;
    int t_sub = warp_n * 16;
    int nblk = k_dim >> 5;
    int chunk = ((nblk + n_splits - 1) / n_splits + 3) & ~3;
    int b_beg = sp * chunk;
    int b_end = min(nblk, b_beg + chunk);
    if (b_beg >= b_end) {
        int tc = t0 + t_sub + col;
        if (tc < B) {
            size_t base = ((size_t)tc * (size_t)n_splits + (size_t)sp) * (size_t)n_out;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n_out) part[base + (size_t)r] = 0.0f;
            }
        }
    } else {
        size_t rbytes = w_q4_soa_row_bytes(nblk);
        __shared__ uint4 sm_wq[4][64];
        __shared__ float sm_dw[4][64];
        __shared__ int2 sm_xq[4][4][32];
        __shared__ float sm_xd[4][32];
        __shared__ int32_t sm_xs[4][32];
        int r_loc = tid >> 2;
        int kb_load = tid & 3;
        int r_g = min(blk_row0 + r_loc, n_out - 1);
        const uint8_t* wr = w_down + (size_t)r_g * rbytes;
        const uint4* qr = reinterpret_cast<const uint4*>(wr);
        const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
        bool load_x = (r_loc < 32);
        int t_g = min(t0 + (load_x ? r_loc : 0), B - 1);
        const w_q8_1_blk* xr = xq + (size_t)t_g * nblk;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint4 pw = make_uint4(0, 0, 0, 0);
        float pd = 0.0f;
        w_q8_1_blk pxb = {};
        auto prefetch_g = [&](int b0) {
            int b = b0 + kb_load;
            if (b < b_end) {
                pw = qr[b];
                pd = __half2float(dr[b]);
                if (load_x) pxb = xr[b];
            } else {
                pw = make_uint4(0, 0, 0, 0);
                pd = 0.0f;
                if (load_x) { pxb.d = 0.0f; pxb.s = 0; }
            }
        };
        auto commit_lds = [&]() {
            sm_wq[kb_load][r_loc] = pw;
            sm_dw[kb_load][r_loc] = pd;
            if (load_x) {
                sm_xq[kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
                sm_xq[kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
                sm_xq[kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
                sm_xq[kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
                sm_xd[kb_load][r_loc] = pxb.d;
                sm_xs[kb_load][r_loc] = 8 * pxb.s;
            }
        };
        prefetch_g(b_beg);
        commit_lds();
        __syncthreads();
        for (int b0 = b_beg; b0 < b_end; b0 += 4) {
            if (b0 + 4 < b_end) prefetch_g(b0 + 4);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 xl0 = sm_xq[kb][0][t_sub + col], xl1 = sm_xq[kb][1][t_sub + col];
                int2 xh0 = sm_xq[kb][2][t_sub + col], xh1 = sm_xq[kb][3][t_sub + col];
                wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                float xd = sm_xd[kb][t_sub + col];
                int32_t xs = sm_xs[kb][t_sub + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd, (float)(cv[i] - xs), acc[i]);
                }
#else
                uint4 q4 = sm_wq[kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 xl = sm_xq[kb][half][t_sub + col];
                int2 xh = sm_xq[kb][2 + half][t_sub + col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd = sm_xd[kb][t_sub + col];
                int32_t xs = sm_xs[kb][t_sub + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd, (float)(cv[i] - xs), acc[i]);
                }
#endif
            }
            if (b0 + 4 < b_end) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
        int tc = t0 + t_sub + col;
        if (tc < B) {
            size_t base = ((size_t)tc * (size_t)n_splits + (size_t)sp) * (size_t)n_out;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n_out) part[base + (size_t)r] = acc[i];
            }
        }
    }
    if (cnt) {
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        int cnt_idx = blockIdx.z * gridDim.x + blockIdx.x;
        __shared__ int sm_last;
        if (tid == 0) {
            unsigned int prev = __hip_atomic_fetch_add(&cnt[cnt_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            sm_last = ((int)prev + 1 == n_splits) ? 1 : 0;
            if (sm_last) __hip_atomic_exchange(&cnt[cnt_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (sm_last) {
            int t_cnt = min(32, B - t0);
            for (int tile_off = 0; tile_off < 2; ++tile_off) {
                int n_tile = blockIdx.x * 2 + tile_off;
                int row_base = n_tile * 32;
                if (row_base >= n_out) break;
                for (int lt = warp; lt < t_cnt; lt += 8) {
                    int t = t0 + lt;
                    int row = row_base + lane;
                    float sum = 0.0f;
                    if (row < n_out) {
                        size_t tbase = (size_t)t * (size_t)n_splits * (size_t)n_out + (size_t)row;
                        for (int s_i = 0; s_i < n_splits; ++s_i) {
                            sum += __hip_atomic_load(&part[tbase + (size_t)s_i * (size_t)n_out], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                    float val = sum / (float)hc_mult;
                    if (row_base < low_rank) {
                        float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
                        q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, lane);
                    }
                    if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
                        inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
                    }
                }
            }
        }
    }
}

#if !RAD_ROCM_IS_GFX11
__global__ __launch_bounds__(256, 6) void rocm_hc_down_m32_b8_regw_q4_k(
    const uint8_t* __restrict__ w_down, const w_q8_1_blk* __restrict__ xq,
    w_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k_dim, int hc_mult, int fused_inject, int B)
{
    int n_tile = blockIdx.x;
    int blk_row0 = n_tile * 32;
    int t0 = blockIdx.y * 8;
    if (blk_row0 >= n_out || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 1;
    int wk = warp >> 1;
    int m0 = wm * 16;
    int nblk = k_dim >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            __half dw[8][32];
            int2 xq[8][4][9];
            float xd[8][9];
            int32_t xs[8][9];
        } k;
        float red[4][8][33];
    } sm;
    int r_w = tid >> 3;
    int kb_w = tid & 7;
    int r_g = min(blk_row0 + r_w, n_out - 1);
    const uint8_t* wr_d = w_down + (size_t)r_g * rbytes;
    const __half* dr_d = reinterpret_cast<const __half*>(wr_d + (size_t)nblk * 16u);
    bool is_x = (tid < 64);
    int r_x = is_x ? (tid >> 3) : 0;
    int t_g = min(t0 + r_x, B - 1);
    const w_q8_1_blk* xr = xq + (size_t)t_g * nblk;
    const uint8_t* wr_w = w_down + (size_t)min(blk_row0 + m0 + col, n_out - 1) * rbytes;
    const uint2* qr2_w = reinterpret_cast<const uint2*>(wr_w);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    __half pd;
    w_q8_1_blk pxb;
    uint2 pw0, pw1;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_w;
        pd = dr_d[b];
        if (is_x) pxb = xr[b];
        int wb = b0 + wk * 2;
        pw0 = qr2_w[wb * 2 + half];
        pw1 = qr2_w[(wb + 1) * 2 + half];
    };
    auto commit_lds = [&]() {
        sm.k.dw[kb_w][r_w] = pd;
        if (is_x) {
            sm.k.xq[kb_w][0][r_x] = make_int2(pxb.q[0], pxb.q[1]);
            sm.k.xq[kb_w][1][r_x] = make_int2(pxb.q[2], pxb.q[3]);
            sm.k.xq[kb_w][2][r_x] = make_int2(pxb.q[4], pxb.q[5]);
            sm.k.xq[kb_w][3][r_x] = make_int2(pxb.q[6], pxb.q[7]);
            sm.k.xd[kb_w][r_x] = pxb.d;
            sm.k.xs[kb_w][r_x] = 8 * pxb.s;
        }
    };
    prefetch_g(0);
    commit_lds();
    __syncthreads();
    int col8 = col & 7;
    for (int b0 = 0; b0 < nblk; b0 += 8) {
        uint2 cw0 = pw0, cw1 = pw1;
        if (b0 + 8 < nblk) prefetch_g(b0 + 8);
#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            int kb = wk * 2 + ki;
            uint2 qw = (ki == 0) ? cw0 : cw1;
            wmma_i2_v a_lo = {(int32_t)(qw.x & 0x0F0F0F0Fu), (int32_t)(qw.y & 0x0F0F0F0Fu)};
            wmma_i2_v a_hi = {(int32_t)((qw.x >> 4) & 0x0F0F0F0Fu), (int32_t)((qw.y >> 4) & 0x0F0F0F0Fu)};
            int2 xl = sm.k.xq[kb][half][col8];
            int2 xh = sm.k.xq[kb][2 + half][col8];
            wmma_i2_v b_lo = {xl.x, xl.y};
            wmma_i2_v b_hi = {xh.x, xh.y};
            wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
            cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
            cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
            float xd0 = sm.k.xd[kb][col8];
            int32_t xs0 = sm.k.xs[kb][col8];
            uint4 dwh = *reinterpret_cast<const uint4*>(&sm.k.dw[kb][m0 + half * 8]);
            const __half2* dh2 = reinterpret_cast<const __half2*>(&dwh);
            float2 df0 = __half22float2(dh2[0]);
            float2 df1 = __half22float2(dh2[1]);
            float2 df2 = __half22float2(dh2[2]);
            float2 df3 = __half22float2(dh2[3]);
            acc[0] = fmaf(df0.x * xd0, (float)(cv[0] - xs0), acc[0]);
            acc[1] = fmaf(df0.y * xd0, (float)(cv[1] - xs0), acc[1]);
            acc[2] = fmaf(df1.x * xd0, (float)(cv[2] - xs0), acc[2]);
            acc[3] = fmaf(df1.y * xd0, (float)(cv[3] - xs0), acc[3]);
            acc[4] = fmaf(df2.x * xd0, (float)(cv[4] - xs0), acc[4]);
            acc[5] = fmaf(df2.y * xd0, (float)(cv[5] - xs0), acc[5]);
            acc[6] = fmaf(df3.x * xd0, (float)(cv[6] - xs0), acc[6]);
            acc[7] = fmaf(df3.y * xd0, (float)(cv[7] - xs0), acc[7]);
        }
        if (b0 + 8 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
    }
    __syncthreads();
    if (col < 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm.red[wk][col][m0 + half * 8 + i] = acc[i];
    }
    __syncthreads();
    int t = t0 + warp;
    if (t < B) {
        int row = blk_row0 + lane;
        float sum = (sm.red[0][warp][lane] + sm.red[1][warp][lane]) + (sm.red[2][warp][lane] + sm.red[3][warp][lane]);
        float val = (row < n_out) ? (sum / (float)hc_mult) : 0.0f;
        if (blk_row0 < low_rank) {
            float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
            q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, lane);
        }
        if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
            inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
        }
    }
}

__global__ __launch_bounds__(256, 6) void rocm_hc_down_m32_b32_splitk_regw_q4_k(
    const uint8_t* __restrict__ w_down, const w_q8_1_blk* __restrict__ xq,
    float* __restrict__ part, unsigned int* __restrict__ cnt,
    w_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k_dim, int hc_mult, int fused_inject, int B, int n_splits)
{
    int n_tile = blockIdx.x;
    int blk_row0 = n_tile * 32;
    int sp = blockIdx.y;
    int t0 = blockIdx.z * 32;
    if (blk_row0 >= n_out || sp >= n_splits || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 1;
    int wn = (warp >> 1) & 1;
    int wk = warp >> 2;
    int m0 = wm * 16;
    int t_sub = wn * 16;
    int nblk = k_dim >> 5;
    int chunk = ((nblk + n_splits - 1) / n_splits + 3) & ~3;
    int b_beg = sp * chunk;
    int b_end = min(nblk, b_beg + chunk);
    int t_cnt = min(32, B - t0);
    if (b_beg >= b_end) {
        int row = blk_row0 + lane;
        if (row < n_out) {
            for (int lt = warp; lt < t_cnt; lt += 8) {
                part[((size_t)(t0 + lt) * (size_t)n_splits + (size_t)sp) * (size_t)n_out + (size_t)row] = 0.0f;
            }
        }
    } else {
        size_t rbytes = w_q4_soa_row_bytes(nblk);
        __shared__ union {
            struct {
                __half dw[4][32];
                int2 xq[4][4][33];
                float xd[4][33];
                int32_t xs[4][33];
            } k;
            float red[2][32][33];
        } sm;
        bool is_dw = (tid < 128);
        int r_d = is_dw ? (tid >> 2) : 0;
        int kb_l = tid & 3;
        int r_g = min(blk_row0 + r_d, n_out - 1);
        const uint8_t* wr_d = w_down + (size_t)r_g * rbytes;
        const __half* dr_d = reinterpret_cast<const __half*>(wr_d + (size_t)nblk * 16u);
        int r_x = is_dw ? 0 : ((tid - 128) >> 2);
        int t_g = min(t0 + r_x, B - 1);
        const w_q8_1_blk* xr = xq + (size_t)t_g * nblk;
        const uint8_t* wr_w = w_down + (size_t)min(blk_row0 + m0 + col, n_out - 1) * rbytes;
        const uint2* qr2_w = reinterpret_cast<const uint2*>(wr_w);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        __half pd = __float2half(0.0f);
        w_q8_1_blk pxb = {};
        uint2 pw0 = make_uint2(0u, 0u), pw1 = make_uint2(0u, 0u);
        auto prefetch_g = [&](int b0) {
            int b = b0 + kb_l;
            if (b < b_end) {
                if (is_dw) pd = dr_d[b];
                else pxb = xr[b];
            } else {
                if (is_dw) pd = __float2half(0.0f);
                else { pxb.d = 0.0f; pxb.s = 0; }
            }
            int wb = b0 + wk * 2;
            pw0 = (wb < b_end) ? qr2_w[wb * 2 + half] : make_uint2(0u, 0u);
            pw1 = (wb + 1 < b_end) ? qr2_w[(wb + 1) * 2 + half] : make_uint2(0u, 0u);
        };
        auto commit_lds = [&]() {
            if (is_dw) {
                sm.k.dw[kb_l][r_d] = pd;
            } else {
                sm.k.xq[kb_l][0][r_x] = make_int2(pxb.q[0], pxb.q[1]);
                sm.k.xq[kb_l][1][r_x] = make_int2(pxb.q[2], pxb.q[3]);
                sm.k.xq[kb_l][2][r_x] = make_int2(pxb.q[4], pxb.q[5]);
                sm.k.xq[kb_l][3][r_x] = make_int2(pxb.q[6], pxb.q[7]);
                sm.k.xd[kb_l][r_x] = pxb.d;
                sm.k.xs[kb_l][r_x] = 8 * pxb.s;
            }
        };
        prefetch_g(b_beg);
        commit_lds();
        __syncthreads();
        for (int b0 = b_beg; b0 < b_end; b0 += 4) {
            uint2 cw0 = pw0, cw1 = pw1;
            if (b0 + 4 < b_end) prefetch_g(b0 + 4);
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                int kb = wk * 2 + ki;
                uint2 qw = (ki == 0) ? cw0 : cw1;
                wmma_i2_v a_lo = {(int32_t)(qw.x & 0x0F0F0F0Fu), (int32_t)(qw.y & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((qw.x >> 4) & 0x0F0F0F0Fu), (int32_t)((qw.y >> 4) & 0x0F0F0F0Fu)};
                int2 xl = sm.k.xq[kb][half][t_sub + col];
                int2 xh = sm.k.xq[kb][2 + half][t_sub + col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd0 = sm.k.xd[kb][t_sub + col];
                int32_t xs0 = sm.k.xs[kb][t_sub + col];
                uint4 dwh = *reinterpret_cast<const uint4*>(&sm.k.dw[kb][m0 + half * 8]);
                const __half2* dh2 = reinterpret_cast<const __half2*>(&dwh);
                float2 df0 = __half22float2(dh2[0]);
                float2 df1 = __half22float2(dh2[1]);
                float2 df2 = __half22float2(dh2[2]);
                float2 df3 = __half22float2(dh2[3]);
                acc[0] = fmaf(df0.x * xd0, (float)(cv[0] - xs0), acc[0]);
                acc[1] = fmaf(df0.y * xd0, (float)(cv[1] - xs0), acc[1]);
                acc[2] = fmaf(df1.x * xd0, (float)(cv[2] - xs0), acc[2]);
                acc[3] = fmaf(df1.y * xd0, (float)(cv[3] - xs0), acc[3]);
                acc[4] = fmaf(df2.x * xd0, (float)(cv[4] - xs0), acc[4]);
                acc[5] = fmaf(df2.y * xd0, (float)(cv[5] - xs0), acc[5]);
                acc[6] = fmaf(df3.x * xd0, (float)(cv[6] - xs0), acc[6]);
                acc[7] = fmaf(df3.y * xd0, (float)(cv[7] - xs0), acc[7]);
            }
            if (b0 + 4 < b_end) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) sm.red[wk][t_sub + col][m0 + half * 8 + i] = acc[i];
        __syncthreads();
        int row = blk_row0 + lane;
        if (row < n_out) {
            for (int lt = warp; lt < t_cnt; lt += 8) {
                float pval = sm.red[0][lt][lane] + sm.red[1][lt][lane];
                part[((size_t)(t0 + lt) * (size_t)n_splits + (size_t)sp) * (size_t)n_out + (size_t)row] = pval;
            }
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    int cnt_idx = blockIdx.z * gridDim.x + blockIdx.x;
    __shared__ int sm_last;
    if (tid == 0) {
        unsigned int prev = __hip_atomic_fetch_add(&cnt[cnt_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        sm_last = ((int)prev + 1 == n_splits) ? 1 : 0;
        if (sm_last) __hip_atomic_exchange(&cnt[cnt_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (sm_last) {
        int row = blk_row0 + lane;
        for (int lt = warp; lt < t_cnt; lt += 8) {
            int t = t0 + lt;
            float sum = 0.0f;
            if (row < n_out) {
                size_t tbase = (size_t)t * (size_t)n_splits * (size_t)n_out + (size_t)row;
                for (int s_i = 0; s_i < n_splits; ++s_i) {
                    sum += __hip_atomic_load(&part[tbase + (size_t)s_i * (size_t)n_out], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            float val = sum / (float)hc_mult;
            if (blk_row0 < low_rank) {
                float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
                q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, lane);
            }
            if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
                inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
            }
        }
    }
}
#endif

__global__ __launch_bounds__(512, 2) void rocm_hc_down_m32_b16_single_q4_k(
    const uint8_t* __restrict__ w_down, const w_q8_1_blk* __restrict__ xq,
    w_q8_1_blk* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k_dim, int hc_mult, int fused_inject, int B)
{
    int n_tile = blockIdx.x;
    int blk_row0 = n_tile * 32;
    int t0 = blockIdx.y * 16;
    if (blk_row0 >= n_out || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 1;
    int wk = warp >> 1;
    int m0 = wm * 16;
    int nblk = k_dim >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            uint4 wq[16][33];
            float dw[16][36];
            int2 xq[16][4][17];
            float xd[16][17];
            int32_t xs[16][17];
        } k;
        float red[8][16][33];
    } sm;
    int r_w = tid >> 4;
    int kb_w = tid & 15;
    int r_g = min(blk_row0 + r_w, n_out - 1);
    const uint8_t* wr = w_down + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    bool is_x = (tid < 256);
    int r_x = is_x ? (tid >> 4) : 0;
    int t_g = min(t0 + r_x, B - 1);
    const w_q8_1_blk* xr = xq + (size_t)t_g * nblk;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw;
    float pd;
    w_q8_1_blk pxb;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_w;
        pw = qr[b];
        pd = __half2float(dr[b]);
        if (is_x) pxb = xr[b];
    };
    auto commit_lds = [&]() {
        sm.k.wq[kb_w][r_w] = pw;
        sm.k.dw[kb_w][r_w] = pd;
        if (is_x) {
            sm.k.xq[kb_w][0][r_x] = make_int2(pxb.q[0], pxb.q[1]);
            sm.k.xq[kb_w][1][r_x] = make_int2(pxb.q[2], pxb.q[3]);
            sm.k.xq[kb_w][2][r_x] = make_int2(pxb.q[4], pxb.q[5]);
            sm.k.xq[kb_w][3][r_x] = make_int2(pxb.q[6], pxb.q[7]);
            sm.k.xd[kb_w][r_x] = pxb.d;
            sm.k.xs[kb_w][r_x] = 8 * pxb.s;
        }
    };
    prefetch_g(0);
    commit_lds();
    __syncthreads();
    for (int b0 = 0; b0 < nblk; b0 += 16) {
        if (b0 + 16 < nblk) prefetch_g(b0 + 16);
#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            int kb = wk * 2 + ki;
#if RAD_ROCM_IS_GFX11
            int src_a = rad_gfx11_src_a(col);
            uint4 q4 = sm.k.wq[kb][m0 + src_a];
            wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
            wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
            int2 xl0 = sm.k.xq[kb][0][col], xl1 = sm.k.xq[kb][1][col];
            int2 xh0 = sm.k.xq[kb][2][col], xh1 = sm.k.xq[kb][3][col];
            wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
            wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
            wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
            cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
            cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
            float xd0 = sm.k.xd[kb][col];
            int32_t xs0 = sm.k.xs[kb][col];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float dw_i = sm.k.dw[kb][m0 + half * 8 + i];
                acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
            }
#else
            uint4 q4 = sm.k.wq[kb][m0 + col];
            uint32_t w0 = half ? q4.z : q4.x;
            uint32_t w1 = half ? q4.w : q4.y;
            wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
            wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
            int2 xl = sm.k.xq[kb][half][col];
            int2 xh = sm.k.xq[kb][2 + half][col];
            wmma_i2_v b_lo = {xl.x, xl.y};
            wmma_i2_v b_hi = {xh.x, xh.y};
            wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
            cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
            cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
            float xd0 = sm.k.xd[kb][col];
            int32_t xs0 = sm.k.xs[kb][col];
            const float4* dwp = reinterpret_cast<const float4*>(&sm.k.dw[kb][m0 + half * 8]);
            float4 dw0 = dwp[0], dw1 = dwp[1];
            acc[0] = fmaf(dw0.x * xd0, (float)(cv[0] - xs0), acc[0]);
            acc[1] = fmaf(dw0.y * xd0, (float)(cv[1] - xs0), acc[1]);
            acc[2] = fmaf(dw0.z * xd0, (float)(cv[2] - xs0), acc[2]);
            acc[3] = fmaf(dw0.w * xd0, (float)(cv[3] - xs0), acc[3]);
            acc[4] = fmaf(dw1.x * xd0, (float)(cv[4] - xs0), acc[4]);
            acc[5] = fmaf(dw1.y * xd0, (float)(cv[5] - xs0), acc[5]);
            acc[6] = fmaf(dw1.z * xd0, (float)(cv[6] - xs0), acc[6]);
            acc[7] = fmaf(dw1.w * xd0, (float)(cv[7] - xs0), acc[7]);
#endif
        }
        if (b0 + 16 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) sm.red[wk][col][m0 + half * 8 + i] = acc[i];
    __syncthreads();
    int t = t0 + warp;
    if (t < B) {
        int row = blk_row0 + lane;
        float sum = sm.red[0][warp][lane] + sm.red[1][warp][lane] + sm.red[2][warp][lane] + sm.red[3][warp][lane]
                  + sm.red[4][warp][lane] + sm.red[5][warp][lane] + sm.red[6][warp][lane] + sm.red[7][warp][lane];
        float val = (row < n_out) ? (sum / (float)hc_mult) : 0.0f;
        if (blk_row0 < low_rank) {
            float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
            q4p_store_q8_1_warp(q8_out + (size_t)t * (size_t)(low_rank >> 5) + n_tile, v, lane);
        }
        if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
            inject_g[(size_t)t * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
        }
    }
}

__global__ __launch_bounds__(256, 4) void rocm_hc_down_splitk_wmma_m16_b32_q4_k(
    const uint8_t* __restrict__ w_down, const w_q8_1_blk* __restrict__ xq,
    float* __restrict__ part, int n_out, int k_dim, int B, int n_splits)
{
    int blk_row0 = blockIdx.x * 16;
    int sp = blockIdx.y;
    int t0 = blockIdx.z * 32;
    if (blk_row0 >= n_out || sp >= n_splits || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wk = warp >> 1;
    int wn = warp & 1;
    int n0 = wn * 16;
    int nblk = k_dim >> 5;
    int chunk = ((nblk + n_splits - 1) / n_splits + 3) & ~3;
    int b_beg = sp * chunk;
    int b_end = min(nblk, b_beg + chunk);
    if (b_beg >= b_end) {
        if (wk == 0 && t0 + n0 + col < B) {
            size_t base = ((size_t)(t0 + n0 + col) * (size_t)n_splits + (size_t)sp) * (size_t)n_out;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + half * 8 + i;
                if (r < n_out) part[base + (size_t)r] = 0.0f;
            }
        }
        return;
    }
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            uint4 wq[4][17];
            float dw[4][20];
            int2 xq[4][4][33];
            float xd[4][33];
            int32_t xs[4][33];
        } k;
        float red[3][32][17];
    } sm;
    bool is_w = (tid < 64);
    bool is_x = (tid >= 128);
    int r_w = tid >> 2;
    int r_x = (tid - 128) >> 2;
    int kb_load = tid & 3;
    int r_g = min(blk_row0 + (is_w ? r_w : 0), n_out - 1);
    const uint8_t* wr = w_down + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    int t_g = min(t0 + (is_x ? r_x : 0), B - 1);
    const w_q8_1_blk* xr = xq + (size_t)t_g * nblk;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (is_w) {
            if (b < b_end) { pw = qr[b]; pd = __half2float(dr[b]); }
            else { pw = make_uint4(0, 0, 0, 0); pd = 0.0f; }
        } else if (is_x) {
            if (b < b_end) { pxb = xr[b]; }
            else { pxb.d = 0.0f; pxb.s = 0; }
        }
    };
    auto commit_lds = [&]() {
        if (is_w) {
            sm.k.wq[kb_load][r_w] = pw;
            sm.k.dw[kb_load][r_w] = pd;
        } else if (is_x) {
            sm.k.xq[kb_load][0][r_x] = make_int2(pxb.q[0], pxb.q[1]);
            sm.k.xq[kb_load][1][r_x] = make_int2(pxb.q[2], pxb.q[3]);
            sm.k.xq[kb_load][2][r_x] = make_int2(pxb.q[4], pxb.q[5]);
            sm.k.xq[kb_load][3][r_x] = make_int2(pxb.q[6], pxb.q[7]);
            sm.k.xd[kb_load][r_x] = pxb.d;
            sm.k.xs[kb_load][r_x] = 8 * pxb.s;
        }
    };
    prefetch_g(b_beg);
    commit_lds();
    __syncthreads();
    for (int b0 = b_beg; b0 < b_end; b0 += 4) {
        if (b0 + 4 < b_end) prefetch_g(b0 + 4);
        int kb = wk;
#if RAD_ROCM_IS_GFX11
        int src_a = rad_gfx11_src_a(col);
        uint4 q4 = sm.k.wq[kb][src_a];
        wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
        wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
        int2 xl0 = sm.k.xq[kb][0][n0 + col], xl1 = sm.k.xq[kb][1][n0 + col];
        int2 xh0 = sm.k.xq[kb][2][n0 + col], xh1 = sm.k.xq[kb][3][n0 + col];
        wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
        wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
        wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
        cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
        cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
        float xd0 = sm.k.xd[kb][n0 + col];
        int32_t xs0 = sm.k.xs[kb][n0 + col];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float dw_i = sm.k.dw[kb][half * 8 + i];
            acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
        }
#else
        uint4 q4 = sm.k.wq[kb][col];
        uint32_t w0 = half ? q4.z : q4.x;
        uint32_t w1 = half ? q4.w : q4.y;
        wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
        wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
        int2 xl = sm.k.xq[kb][half][n0 + col];
        int2 xh = sm.k.xq[kb][2 + half][n0 + col];
        wmma_i2_v b_lo = {xl.x, xl.y};
        wmma_i2_v b_hi = {xh.x, xh.y};
        wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
        cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
        cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
        float xd0 = sm.k.xd[kb][n0 + col];
        int32_t xs0 = sm.k.xs[kb][n0 + col];
        const float4* dwp = reinterpret_cast<const float4*>(&sm.k.dw[kb][half * 8]);
        float4 dw0 = dwp[0], dw1 = dwp[1];
        acc[0] = fmaf(dw0.x * xd0, (float)(cv[0] - xs0), acc[0]);
        acc[1] = fmaf(dw0.y * xd0, (float)(cv[1] - xs0), acc[1]);
        acc[2] = fmaf(dw0.z * xd0, (float)(cv[2] - xs0), acc[2]);
        acc[3] = fmaf(dw0.w * xd0, (float)(cv[3] - xs0), acc[3]);
        acc[4] = fmaf(dw1.x * xd0, (float)(cv[4] - xs0), acc[4]);
        acc[5] = fmaf(dw1.y * xd0, (float)(cv[5] - xs0), acc[5]);
        acc[6] = fmaf(dw1.z * xd0, (float)(cv[6] - xs0), acc[6]);
        acc[7] = fmaf(dw1.w * xd0, (float)(cv[7] - xs0), acc[7]);
#endif
        if (b0 + 4 < b_end) { __syncthreads(); commit_lds(); __syncthreads(); }
    }
    __syncthreads();
    if (wk > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm.red[wk - 1][n0 + col][half * 8 + i] = acc[i];
    }
    __syncthreads();
    if (wk == 0 && t0 + n0 + col < B) {
        size_t base = ((size_t)(t0 + n0 + col) * (size_t)n_splits + (size_t)sp) * (size_t)n_out;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + half * 8 + i;
            if (r < n_out) part[base + (size_t)r] = acc[i] + sm.red[0][n0 + col][half * 8 + i] + sm.red[1][n0 + col][half * 8 + i] + sm.red[2][n0 + col][half * 8 + i];
        }
    }
}

extern "C" int rad_llm_hc_down_silu_inject_q4(hipStream_t s, const uint8_t* w_down, const void* xq, void* q8_out, float* inject_g, int n_out, int low_rank, int k_dim, int hc_mult, int b, int fused_inject) {
    if (b < 1 || b > 128 || hc_mult < 1 || hc_mult > 4 || (low_rank & 31) != 0 || (k_dim & 31) != 0 || !q8_out) return 1;
    int n_act = fused_inject ? (low_rank + hc_mult) : low_rank;
    if (n_act > n_out) n_act = n_out;
    const w_q8_1_blk* xqp = reinterpret_cast<const w_q8_1_blk*>(xq);
    w_q8_1_blk* q8p = reinterpret_cast<w_q8_1_blk*>(q8_out);
    int n_tiles = (n_act + 31) / 32;
    static int sk_min_b = -1;
    if (sk_min_b < 0) {
        const char* ev = getenv("RAD_HCD_SK_MIN_B");
        sk_min_b = (ev && ev[0]) ? atoi(ev) : 1;
    }
    static int single_pass = -1;
    if (single_pass < 0) {
        const char* ev = getenv("RAD_HCD_SINGLE_PASS");
        single_pass = (ev && ev[0] == '0') ? 0 : 1;
    }
    auto ensure_hcd_bufs = [&](size_t need_p, size_t min_p) {
        hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
        bool capturing = (hipStreamIsCapturing(s, &cst) == hipSuccess && cst != hipStreamCaptureStatusNone);
        if (!capturing) {
            if (need_p > g_rocm_hcd_part_cap) {
                size_t alloc_p = need_p > min_p ? need_p : min_p;
                if (g_rocm_hcd_part) (void)hipFree(g_rocm_hcd_part);
                if (hipMalloc(&g_rocm_hcd_part, alloc_p) == hipSuccess) g_rocm_hcd_part_cap = alloc_p;
                else { g_rocm_hcd_part = nullptr; g_rocm_hcd_part_cap = 0; }
            }
            if (!g_rocm_hcd_cnt) {
                if (hipMalloc(&g_rocm_hcd_cnt, 256u * sizeof(unsigned int)) == hipSuccess) {
                    (void)hipMemset(g_rocm_hcd_cnt, 0, 256u * sizeof(unsigned int));
                } else {
                    g_rocm_hcd_cnt = nullptr;
                }
            }
        }
    };
    if (b >= sk_min_b && b <= 8 && n_tiles < 32 && k_dim >= 2048) {
        int n_splits = (k_dim >= 4096) ? 8 : 4;
        size_t need_p = (size_t)b * (size_t)n_splits * (size_t)n_act * sizeof(float);
        ensure_hcd_bufs(need_p, 524288u * sizeof(float));
        if (g_rocm_hcd_part && need_p <= g_rocm_hcd_part_cap) {
            unsigned int* cnt_ptr = (single_pass && g_rocm_hcd_cnt && n_tiles <= 256) ? g_rocm_hcd_cnt : nullptr;
            dim3 gs(n_tiles, n_splits), bs(512);
            switch (b) {
                case 1: rocm_hc_down_splitk_q4_k<1><<<gs, bs, 0, s>>>(w_down, xqp, g_rocm_hcd_part, cnt_ptr, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, n_splits); break;
                case 2: rocm_hc_down_splitk_q4_k<2><<<gs, bs, 0, s>>>(w_down, xqp, g_rocm_hcd_part, cnt_ptr, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, n_splits); break;
                case 3: rocm_hc_down_splitk_q4_k<3><<<gs, bs, 0, s>>>(w_down, xqp, g_rocm_hcd_part, cnt_ptr, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, n_splits); break;
                case 4: rocm_hc_down_splitk_q4_k<4><<<gs, bs, 0, s>>>(w_down, xqp, g_rocm_hcd_part, cnt_ptr, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, n_splits); break;
                case 5: rocm_hc_down_splitk_q4_k<5><<<gs, bs, 0, s>>>(w_down, xqp, g_rocm_hcd_part, cnt_ptr, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, n_splits); break;
                case 6: rocm_hc_down_splitk_q4_k<6><<<gs, bs, 0, s>>>(w_down, xqp, g_rocm_hcd_part, cnt_ptr, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, n_splits); break;
                case 7: rocm_hc_down_splitk_q4_k<7><<<gs, bs, 0, s>>>(w_down, xqp, g_rocm_hcd_part, cnt_ptr, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, n_splits); break;
                case 8: rocm_hc_down_splitk_q4_k<8><<<gs, bs, 0, s>>>(w_down, xqp, g_rocm_hcd_part, cnt_ptr, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, n_splits); break;
            }
            if (!cnt_ptr) {
                rocm_hc_down_splitk_reduce_b4_k<<<dim3(n_tiles, (b + 3) / 4), dim3(128), 0, s>>>(g_rocm_hcd_part, q8p, inject_g, n_act, low_rank, hc_mult, fused_inject, n_splits, b);
            }
            return 0;
        }
    }
    static int single_pass_wmma = -1;
    if (single_pass_wmma < 0) {
        const char* ev = getenv("RAD_HCD_SINGLE_PASS_WMMA");
        single_pass_wmma = (ev && ev[0] == '1') ? 1 : 0;
    }
    static int wmma_splits_ov = -1;
    if (wmma_splits_ov < 0) {
        const char* ev = getenv("RAD_HCD_WMMA_SPLITS");
        wmma_splits_ov = (ev && ev[0]) ? atoi(ev) : 0;
    }
    static int hcd_m16 = -1;
    if (hcd_m16 < 0) {
        const char* ev = getenv("RAD_HCD_M16");
        hcd_m16 = (ev && ev[0] == '0') ? 0 : 1;
    }
    static int hcd_single_b32 = -1;
    if (hcd_single_b32 < 0) {
        const char* ev = getenv("RAD_HCD_SINGLE_B32");
        hcd_single_b32 = (ev && ev[0]) ? atoi(ev) : 1;
    }
    if (b >= 9 && b <= 128 && n_tiles < 32 && k_dim >= 2048) {
#if !RAD_ROCM_IS_GFX11
        static int hcd_sk_regw = -1;
        if (hcd_sk_regw < 0) {
            const char* ev = getenv("RAD_HCD_SK_REGW");
            hcd_sk_regw = (ev && ev[0] == '0') ? 0 : 1;
        }
        if (hcd_sk_regw && b >= 17 && b <= 64 && (k_dim & 127) == 0 && rad_rocm_device_is_gfx12()) {
            static int hcd_sk_sp = -1;
            if (hcd_sk_sp < 0) {
                const char* ev = getenv("RAD_HCD_SK_SPLITS");
                hcd_sk_sp = (ev && ev[0]) ? atoi(ev) : 4;
            }
            int n_splits = (hcd_sk_sp > 0) ? hcd_sk_sp : 4;
            int gz = (b + 31) / 32;
            size_t need_p = (size_t)b * (size_t)n_splits * (size_t)n_act * sizeof(float);
            ensure_hcd_bufs(need_p, 524288u * sizeof(float));
            if (g_rocm_hcd_part && need_p <= g_rocm_hcd_part_cap && g_rocm_hcd_cnt && n_tiles * gz <= 256) {
                rocm_hc_down_m32_b32_splitk_regw_q4_k<<<dim3(n_tiles, n_splits, gz), dim3(256), 0, s>>>(
                    w_down, xqp, g_rocm_hcd_part, g_rocm_hcd_cnt, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, b, n_splits);
                return 0;
            }
        }
        static int hcd_b8_regw = -1;
        if (hcd_b8_regw < 0) {
            const char* ev = getenv("RAD_HCD_B8_REGW");
            hcd_b8_regw = (ev && ev[0] == '0') ? 0 : 1;
        }
        if (hcd_b8_regw && b >= 9 && b <= 64 && (k_dim & 255) == 0 && rad_rocm_device_is_gfx12()) {
            rocm_hc_down_m32_b8_regw_q4_k<<<dim3(n_tiles, (b + 7) / 8), dim3(256), 0, s>>>(
                w_down, xqp, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, b);
            return 0;
        }
#endif
        if (hcd_single_b32 > 0 && ((hcd_single_b32 >= 2 && b >= 9) || b > 16) && b <= 64 && (k_dim & 511) == 0) {
            rocm_hc_down_m32_b16_single_q4_k<<<dim3(n_tiles, (b + 15) / 16), dim3(512), 0, s>>>(
                w_down, xqp, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, b);
            return 0;
        }
        if (hcd_m16 && b > 16 && (k_dim & 127) == 0 && !single_pass_wmma) {
            int gx16 = (n_act + 15) / 16;
            int gz = (b + 31) / 32;
            int n_splits = (k_dim >= 4096) ? 4 : 2;
            size_t need_p = (size_t)b * (size_t)n_splits * (size_t)n_act * sizeof(float);
            ensure_hcd_bufs(need_p, 524288u * sizeof(float));
            if (g_rocm_hcd_part && need_p <= g_rocm_hcd_part_cap) {
                rocm_hc_down_splitk_wmma_m16_b32_q4_k<<<dim3(gx16, n_splits, gz), dim3(256), 0, s>>>(w_down, xqp, g_rocm_hcd_part, n_act, k_dim, b, n_splits);
                rocm_hc_down_splitk_reduce_b4_k<<<dim3(n_tiles, (b + 3) / 4), dim3(128), 0, s>>>(g_rocm_hcd_part, q8p, inject_g, n_act, low_rank, hc_mult, fused_inject, n_splits, b);
                return 0;
            }
        }
        int n_splits = (wmma_splits_ov > 0) ? wmma_splits_ov : ((k_dim >= 4096) ? 16 : 8);
        size_t need_p = (size_t)b * (size_t)n_splits * (size_t)n_act * sizeof(float);
        ensure_hcd_bufs(need_p, 524288u * sizeof(float));
        if (g_rocm_hcd_part && need_p <= g_rocm_hcd_part_cap) {
            int gx = (n_act + 63) / 64;
            int gz = (b <= 16) ? 1 : ((b + 31) / 32);
            unsigned int* cnt_ptr = (single_pass_wmma && g_rocm_hcd_cnt && gx * gz <= 256) ? g_rocm_hcd_cnt : nullptr;
            if (b <= 16) {
                dim3 gw(gx, n_splits, 1), bw(128);
                rocm_hc_down_splitk_wmma_q4_k<false><<<gw, bw, 0, s>>>(w_down, xqp, g_rocm_hcd_part, cnt_ptr, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, b, n_splits);
            } else if ((k_dim & 127) == 0) {
                dim3 gw(gx, n_splits, gz), bw(256);
                rocm_hc_down_splitk_wmma_b32_q4_k<<<gw, bw, 0, s>>>(w_down, xqp, g_rocm_hcd_part, cnt_ptr, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, b, n_splits);
            } else {
                dim3 gw(gx, n_splits, gz), bw(128);
                rocm_hc_down_splitk_wmma_q4_k<true><<<gw, bw, 0, s>>>(w_down, xqp, g_rocm_hcd_part, cnt_ptr, q8p, inject_g, n_act, low_rank, k_dim, hc_mult, fused_inject, b, n_splits);
            }
            if (!cnt_ptr) {
                rocm_hc_down_splitk_reduce_b4_k<<<dim3(n_tiles, (b + 3) / 4), dim3(128), 0, s>>>(g_rocm_hcd_part, q8p, inject_g, n_act, low_rank, hc_mult, fused_inject, n_splits, b);
            }
            return 0;
        }
    }
    if (b >= 2 && b <= 8) {
        dim3 g(n_tiles), bk(512);
        switch (b) {
            case 2: rocm_hc_down_fast_q4_k<2><<<g, bk, 0, s>>>(w_down, xqp, q8p, inject_g, n_out, low_rank, k_dim, hc_mult, fused_inject); return 0;
            case 3: rocm_hc_down_fast_q4_k<3><<<g, bk, 0, s>>>(w_down, xqp, q8p, inject_g, n_out, low_rank, k_dim, hc_mult, fused_inject); return 0;
            case 4: rocm_hc_down_fast_q4_k<4><<<g, bk, 0, s>>>(w_down, xqp, q8p, inject_g, n_out, low_rank, k_dim, hc_mult, fused_inject); return 0;
            case 5: rocm_hc_down_fast_q4_k<5><<<g, bk, 0, s>>>(w_down, xqp, q8p, inject_g, n_out, low_rank, k_dim, hc_mult, fused_inject); return 0;
            case 6: rocm_hc_down_fast_q4_k<6><<<g, bk, 0, s>>>(w_down, xqp, q8p, inject_g, n_out, low_rank, k_dim, hc_mult, fused_inject); return 0;
            case 7: rocm_hc_down_fast_q4_k<7><<<g, bk, 0, s>>>(w_down, xqp, q8p, inject_g, n_out, low_rank, k_dim, hc_mult, fused_inject); return 0;
            case 8: rocm_hc_down_fast_q4_k<8><<<g, bk, 0, s>>>(w_down, xqp, q8p, inject_g, n_out, low_rank, k_dim, hc_mult, fused_inject); return 0;
            default: break;
        }
    }
    rad_llm_hc_down_silu_inject_q4_k<<<dim3(n_tiles, b), dim3(512), 0, s>>>(w_down, xqp, q8p, inject_g, n_out, low_rank, k_dim, hc_mult, b, fused_inject);
    return 0;
}

extern "C" int rad_rocm_hc_up_collapse_w8a8(hipStream_t s, const uint8_t* w_up, int is_q8, const void* xq, const float* norm_buf, float* dst, void* q8_out, int n_embd, int low_rank, int hc_mult, int b, int write_q8);

extern "C" int rad_llm_hc_up_collapse_q4(hipStream_t s, const uint8_t* w_up, const void* xq, const float* norm_buf, float* dst, void* q8_out, int n_embd, int low_rank, int hc_mult, int b, int write_q8) {
    int is_q8 = (hc_mult < 0) ? 1 : 0;
    int hm = is_q8 ? -hc_mult : hc_mult;
    if (!is_q8 && b >= 1 && b <= 128 && hm == 4 && low_rank == 256 && (n_embd & 31) == 0) {
        if (rad_rocm_hc_up_fast_q4(s, w_up, xq, norm_buf, dst, q8_out, n_embd, low_rank, hm, b, write_q8) == 0) return 0;
    }
    if (b > 16 && hm == 4 && (n_embd & 31) == 0 && (low_rank & 63) == 0) {
        if (rad_rocm_hc_up_collapse_w8a8(s, w_up, is_q8, xq, norm_buf, dst, q8_out, n_embd, low_rank, hm, b, write_q8) == 0) return 0;
        if (!is_q8 && b <= 128 && rad_rocm_hc_up_fast_q4(s, w_up, xq, norm_buf, dst, q8_out, n_embd, low_rank, hm, b, write_q8) == 0) return 0;
        return 1;
    }
    if (is_q8 || b < 1 || b > 16 || hm < 1 || hm > 4 || (n_embd & 31) != 0 || (low_rank & 31) != 0) return 1;
    if (rad_rocm_hc_up_fast_q4(s, w_up, xq, norm_buf, dst, q8_out, n_embd, low_rank, hm, b, write_q8) == 0) return 0;
    rad_llm_hc_up_collapse_q4_k<<<dim3((n_embd + 31) / 32, b), dim3(256), 0, s>>>(w_up, reinterpret_cast<const w_q8_1_blk*>(xq), norm_buf, dst, reinterpret_cast<w_q8_1_blk*>(q8_out), n_embd, low_rank, hm, b, write_q8);
    return 0;
}

__global__ void rad_rocm_gdn_conv_silu_d4_tile16_k(
    const float* __restrict__ qkv, const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    float* __restrict__ qkv_out, int conv_dim, int b_cnt)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * 16;
    if (c >= conv_dim || t0 >= b_cnt) return;
    float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
    size_t cd = (size_t)conv_dim;
    size_t cu = (size_t)c;
    float v0 = (t0 >= 3) ? qkv[(size_t)(t0 - 3) * cd + cu] : conv_state[(size_t)t0 * cd + cu];
    float v1 = (t0 >= 2) ? qkv[(size_t)(t0 - 2) * cd + cu] : conv_state[(size_t)(t0 + 1) * cd + cu];
    float v2 = (t0 >= 1) ? qkv[(size_t)(t0 - 1) * cd + cu] : conv_state[(size_t)(t0 + 2) * cd + cu];
    int tend = min(t0 + 16, b_cnt);
    for (int t = t0; t < tend; ++t) {
        float v3 = qkv[(size_t)t * cd + cu];
        float acc = fmaf(v0, w4.x, fmaf(v1, w4.y, fmaf(v2, w4.z, v3 * w4.w)));
        qkv_out[(size_t)t * cd + cu] = acc / (1.0f + __expf(-acc));
        v0 = v1; v1 = v2; v2 = v3;
    }
}

extern "C" int rad_rocm_gdn_conv_silu_d4_tile16(hipStream_t s, const float* qkv, const float* conv_w, const float* conv_state, float* qkv_out, int conv_dim, int b) {
    rad_rocm_gdn_conv_silu_d4_tile16_k<<<dim3((conv_dim + 255) / 256, (b + 15) / 16), dim3(256), 0, s>>>(qkv, conv_w, conv_state, qkv_out, conv_dim, b);
    return 0;
}

__global__ void rad_rocm_gqa_tree_splitk_dh256_wmma_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const uint64_t* __restrict__ d_tree_anc,
    float* __restrict__ sk_m,
    float* __restrict__ sk_l,
    float* __restrict__ sk_o,
    const int* __restrict__ d_pos0,
    int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int n_splits
) {
    int kh = blockIdx.x;
    int qblk = blockIdx.y * 64;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int qw = wid & 3;
    int dw = wid >> 2;
    int d_off = dw * 128;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int gqa = n_head / n_head_kv;
    int total_q = gqa * b_cnt;
    int qi = qblk + qw * 16 + col;
    bool vq = (kh < n_head_kv && qi < total_q);
    bool warp_active = (kh < n_head_kv && (qblk + qw * 16) < total_q);
    int t = vq ? (qi / gqa) : 0;
    int h = vq ? (kh * gqa + (qi % gqa)) : 0;
    int pos0 = (d_pos0 != nullptr) ? d_pos0[0] : pos0_imm;
    int end_all = pos0 + b_cnt;
    int start_all = (swa_window > 0 && end_all > swa_window) ? (end_all - swa_window) : 0;
    int span = end_all - start_all;
    int chunk = (span + n_splits - 1) / n_splits;
    int s_beg = start_all + sp * chunk;
    int s_end = min(end_all, s_beg + chunk);
    int stride_kv = n_head_kv * 256;
    const float LOG2E = 1.4426950408889634f;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : LOG2E);
    uint64_t anc = (vq && d_tree_anc != nullptr) ? d_tree_anc[t] : ~0ULL;

#if RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    wmma_h16_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + ((size_t)t * n_head + h) * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1], qv2 = qh4[d4 + 2], qv3 = qh4[d4 + 3];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
            q_reg[db][8] = (_Float16)(qv2.x * q_scale); q_reg[db][9] = (_Float16)(qv2.y * q_scale);
            q_reg[db][10] = (_Float16)(qv2.z * q_scale); q_reg[db][11] = (_Float16)(qv2.w * q_scale);
            q_reg[db][12] = (_Float16)(qv3.x * q_scale); q_reg[db][13] = (_Float16)(qv3.y * q_scale);
            q_reg[db][14] = (_Float16)(qv3.z * q_scale); q_reg[db][15] = (_Float16)(qv3.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#else
    wmma_h8_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + ((size_t)t * n_head + h) * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4];
            float4 qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale);
            q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale);
            q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale);
            q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale);
            q_reg[db][7] = (_Float16)(qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#endif

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ _Float16 sm_k[16][264];
    __shared__ _Float16 sm_vt[256][24];
    __shared__ float sm_s[4][2][32][8];
    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);

    for (int k_base = s_beg; k_base < s_end; k_base += 16) {
        int n_kv = min(16, s_end - k_base);
        for (int idx = tid; idx < 512; idx += 256) {
            int tk = idx >> 5;
            int d8 = (idx & 31) * 8;
            if (tk < n_kv) {
                size_t off = (size_t)(k_base + tk) * stride_kv + (size_t)kh * 256u + d8;
                *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = *reinterpret_cast<const uint4*>(kc_f + off);
            } else {
                *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
                wmma_h16_v kv_v = rad_gfx11_load_h16(&sm_k[src_a][d_off + db * 16]);
                s_v = rad_wmma_f32_16x16x16_f16_gfx11(kv_v, q_reg[db], s_v);
#else
                wmma_h8_v kv_v;
                int dbase = d_off + db * 16 + half * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) kv_v[j] = sm_k[col][dbase + j];
                s_v = rad_wmma_f32_16x16x16_f16(kv_v, q_reg[db], s_v);
#endif
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_s[qw][dw][lane][i] = s_v[i];
        }
        __syncthreads();

        float local_max = -1e30f;
        float sc_arr[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk = half * 8 + i;
            int ks = k_base + tk;
            bool ok = vq && (tk < n_kv);
            if (ok && ks >= pos0) {
                int j = ks - pos0;
                if (((anc >> (uint32_t)j) & 1ULL) == 0ULL) ok = false;
            }
            if (ok) {
                float sc = s_v[i] + sm_s[qw][dw ^ 1][lane][i];
                if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * LOG2E;
                sc_arr[i] = sc;
                local_max = fmaxf(local_max, sc);
            } else {
                sc_arr[i] = -1e30f;
            }
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        bool lane_need = (vq && tile_max > -1e20f && (m_q < -1e29f || tile_max >= m_q - 24.0f));
        if (!__syncthreads_or(lane_need)) continue;

        for (int idx = tid; idx < 512; idx += 256) {
            int tk = idx >> 5;
            int d8 = (idx & 31) * 8;
            if (tk < n_kv) {
                size_t off = (size_t)(k_base + tk) * stride_kv + (size_t)kh * 256u + d8;
                uint4 vv = *reinterpret_cast<const uint4*>(vc_f + off);
                const _Float16* vp = reinterpret_cast<const _Float16*>(&vv);
#pragma unroll
                for (int j = 0; j < 8; ++j) sm_vt[d8 + j][tk] = vp[j];
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) sm_vt[d8 + j][tk] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        if (__any(lane_need)) {
            float m_new = lane_need ? fmaxf(m_q, tile_max) : m_q;
            bool need_rescale = (lane_need && m_q > -1e29f && m_new > m_q);
            float alpha = (!lane_need) ? 1.0f : ((m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f);
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = (lane_need && sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            if (lane_need) {
                l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
                m_q = m_new;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
                }
            }
#if RAD_ROCM_IS_GFX11
            wmma_h16_v p_reg16 = rad_gfx11_pack_h16_from_half8(p_reg, half);
#endif
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
                int d_row = d_off + db * 16 + src_a;
                wmma_h16_v vt_v = rad_gfx11_load_h16(&sm_vt[d_row][0]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16_gfx11(vt_v, p_reg16, o_acc[db]);
#else
                wmma_h8_v vt_v;
                int d_row = d_off + db * 16 + col;
#pragma unroll
                for (int j = 0; j < 8; ++j) vt_v[j] = sm_vt[d_row][half * 8 + j];
                o_acc[db] = rad_wmma_f32_16x16x16_f16(vt_v, p_reg, o_acc[db]);
#endif
            }
        }
        __syncthreads();
    }

    if (vq) {
        size_t sidx = ((size_t)t * n_head + h) * (size_t)n_splits + (size_t)sp;
        if (dw == 0 && half == 0) {
            sk_m[sidx] = m_q;
            sk_l[sidx] = l_q;
        }
        float* op = sk_o + sidx * 256u;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                op[d_off + db * 16 + half * 8 + i] = o_acc[db][i];
            }
        }
    }
}

extern "C" int rad_rocm_gqa_tree_splitk_dh256_wmma(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, float* sk_m, float* sk_l, float* sk_o,
    const int* d_pos0, int pos0_imm, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int n_splits
) {
    int gqa = n_head / n_head_kv;
    int n_qblk = (gqa * b_cnt + 63) / 64;
    rad_rocm_gqa_tree_splitk_dh256_wmma_k<<<dim3(n_head_kv, n_qblk, n_splits), dim3(256), 0, s>>>(
        q, kc, vc, d_tree_anc, sk_m, sk_l, sk_o,
        d_pos0, pos0_imm, b_cnt, n_head, n_head_kv, swa_window, softcap, n_splits
    );
    return 0;
}

__global__ void rad_rocm_gqa_prefill_dh256_wmma256_k(
    const float* __restrict__ q,
    const __half* __restrict__ kc,
    const __half* __restrict__ vc,
    const int* __restrict__ d_mask,
    float* __restrict__ out,
    int pos0, int b_cnt, int n_head, int n_head_kv, int swa_window, float softcap, int use_mask
) {
    int gqa = n_head / n_head_kv;
    int kh = blockIdx.y;
    int h = kh * gqa + blockIdx.x;
    int q_blk = blockIdx.z * 64;
    if (h >= n_head || q_blk >= b_cnt) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int qw = wid & 3;
    int dw = wid >> 2;
    int d_off = dw * 128;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int stride_q = n_head * 256;
    int stride_kv = n_head_kv * 256;
    int q_idx = q_blk + qw * 16 + col;
    bool vq = (q_idx < b_cnt);
    bool warp_active = ((q_blk + qw * 16) < b_cnt);
    int q_pos = pos0 + q_idx;
    int win_lo_q = (swa_window > 0 && q_pos + 1 > swa_window) ? (q_pos + 1 - swa_window) : 0;

    int min_q_pos = pos0 + q_blk;
    int max_q_pos = pos0 + min(q_blk + 63, b_cnt - 1);
    int k_start = (swa_window > 0 && min_q_pos + 1 > swa_window) ? ((min_q_pos + 1 - swa_window) & ~15) : 0;
    int k_end = max_q_pos + 1;

    const float LOG2E = 1.4426950408889634f;
    float q_scale = 0.0625f * (softcap > 0.0f ? 1.0f : LOG2E);
#if RAD_ROCM_IS_GFX11
    int src_a = rad_gfx11_src_a(col);
    wmma_h16_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16) >> 2;
            float4 qv0 = qh4[d4], qv1 = qh4[d4 + 1], qv2 = qh4[d4 + 2], qv3 = qh4[d4 + 3];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale); q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale); q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale); q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale); q_reg[db][7] = (_Float16)(qv1.w * q_scale);
            q_reg[db][8] = (_Float16)(qv2.x * q_scale); q_reg[db][9] = (_Float16)(qv2.y * q_scale);
            q_reg[db][10] = (_Float16)(qv2.z * q_scale); q_reg[db][11] = (_Float16)(qv2.w * q_scale);
            q_reg[db][12] = (_Float16)(qv3.x * q_scale); q_reg[db][13] = (_Float16)(qv3.y * q_scale);
            q_reg[db][14] = (_Float16)(qv3.z * q_scale); q_reg[db][15] = (_Float16)(qv3.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 16; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#else
    wmma_h8_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_q + (size_t)h * 256u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (d_off + db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4];
            float4 qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale);
            q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale);
            q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale);
            q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale);
            q_reg[db][7] = (_Float16)(qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }
#endif

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ _Float16 sm_k[16][264];
    __shared__ _Float16 sm_vt[256][24];
    __shared__ float sm_s[4][2][32][8];
    const _Float16* kc_f = reinterpret_cast<const _Float16*>(kc);
    const _Float16* vc_f = reinterpret_cast<const _Float16*>(vc);

    for (int k_base = k_start; k_base < k_end; k_base += 16) {
        int n_kv = min(16, k_end - k_base);
        for (int idx = tid; idx < 512; idx += 256) {
            int tk = idx >> 5;
            int d8 = (idx & 31) * 8;
            if (tk < n_kv) {
                size_t off = (size_t)(k_base + tk) * stride_kv + (size_t)kh * 256u + d8;
                *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = *reinterpret_cast<const uint4*>(kc_f + off);
                uint4 vv = *reinterpret_cast<const uint4*>(vc_f + off);
                const _Float16* vp = reinterpret_cast<const _Float16*>(&vv);
#pragma unroll
                for (int j = 0; j < 8; ++j) sm_vt[d8 + j][tk] = vp[j];
            } else {
                *reinterpret_cast<uint4*>(&sm_k[tk][d8]) = make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int j = 0; j < 8; ++j) sm_vt[d8 + j][tk] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (warp_active) {
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
                wmma_h16_v kv_v = rad_gfx11_load_h16(&sm_k[src_a][d_off + db * 16]);
                s_v = rad_wmma_f32_16x16x16_f16_gfx11(kv_v, q_reg[db], s_v);
#else
                wmma_h8_v kv_v;
                int dbase = d_off + db * 16 + half * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) kv_v[j] = sm_k[col][dbase + j];
                s_v = rad_wmma_f32_16x16x16_f16(kv_v, q_reg[db], s_v);
#endif
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_s[qw][dw][lane][i] = s_v[i];
        }
        __syncthreads();

        if (warp_active) {
            float local_max = -1e30f;
            float sc_arr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                int ks = k_base + tk;
                bool ok = vq && (tk < n_kv) && (ks <= q_pos) && (ks >= win_lo_q);
                if (ok && use_mask && ks >= pos0 && ks < pos0 + b_cnt && d_mask[ks - pos0] == 0) ok = false;
                if (ok) {
                    float sc = s_v[i] + sm_s[qw][dw ^ 1][lane][i];
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap) * LOG2E;
                    sc_arr[i] = sc;
                    local_max = fmaxf(local_max, sc);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
            float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
            float m_new = fmaxf(m_q, tile_max);
            bool need_rescale = (m_q > -1e29f && m_new > m_q);
            float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = (sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
            m_q = m_new;
            if (alpha != 1.0f) {
#pragma unroll
                for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
            }
#if RAD_ROCM_IS_GFX11
            wmma_h16_v p_reg16 = rad_gfx11_pack_h16_from_half8(p_reg, half);
#endif
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#if RAD_ROCM_IS_GFX11
                int d_row = d_off + db * 16 + src_a;
                wmma_h16_v vt_v = rad_gfx11_load_h16(&sm_vt[d_row][0]);
                o_acc[db] = rad_wmma_f32_16x16x16_f16_gfx11(vt_v, p_reg16, o_acc[db]);
#else
                wmma_h8_v vt_v;
                int d_row = d_off + db * 16 + col;
#pragma unroll
                for (int j = 0; j < 8; ++j) vt_v[j] = sm_vt[d_row][half * 8 + j];
                o_acc[db] = rad_wmma_f32_16x16x16_f16(vt_v, p_reg, o_acc[db]);
#endif
            }
        }
        __syncthreads();
    }

    if (vq) {
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
        float* oh = out + (size_t)q_idx * stride_q + (size_t)h * 256u;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                oh[d_off + db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
            }
        }
    }
}

extern "C" int rad_rocm_gqa_prefill_dh256_wmma256(
    hipStream_t s, const float* q, const __half* kc, const __half* vc,
    const int* d_mask, float* out, int pos0, int b_cnt, int n_head, int n_head_kv,
    int swa_window, float softcap, int use_mask
) {
    int gqa = n_head / n_head_kv;
    rad_rocm_gqa_prefill_dh256_wmma256_k<<<dim3(gqa, n_head_kv, (b_cnt + 63) / 64), dim3(256), 0, s>>>(
        q, kc, vc, d_mask, out, pos0, b_cnt, n_head, n_head_kv, swa_window, softcap, use_mask
    );
    return 0;
}
