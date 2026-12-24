#include "rad_wmma_common.cuh"


extern "C" __global__ void gemm_q4_0_wmma64_k(const uint8_t* __restrict__ W,
                                              const w_q8_1_blk* __restrict__ Xq,
                                              float* __restrict__ Y,
                                              int n, int k, int B) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    if (gridDim.x > 4 && gridDim.y >= 2) {
        int full_strips = gridDim.x >> 2;
        int full_ctas = full_strips * 4 * gridDim.y;
        int lin = blockIdx.y * gridDim.x + blockIdx.x;
        if (lin < full_ctas) {
            int strip = lin / (4 * gridDim.y);
            int rem = lin - strip * (4 * gridDim.y);
            by = rem >> 2;
            bx = (strip << 2) + (rem & 3);
        } else {
            int rem = lin - full_ctas;
            int w_x = gridDim.x - (full_strips << 2);
            by = rem / w_x;
            bx = (full_strips << 2) + (rem - by * w_x);
        }
    }
    int blk_t0 = bx * 64;
    int blk_row0 = by * 128;
    if (blk_row0 >= n || blk_t0 >= B) return;

    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);

    __shared__ union {
        struct {
            uint4 wq[2][2][128];
            float dw[2][2][128];
            int2 xq[2][2][4][66];
            float xd[2][2][64];
            int32_t xs[2][2][64];
        } kloop;
        float out[32][132];
    } sm;

    int r_loc = (tid & 127) >> 1;
    int kb_load = tid & 1;
    int r_g0 = min(blk_row0 + r_loc, n - 1);
    int r_g1 = min(blk_row0 + r_loc + 64, n - 1);
    const uint8_t* wr0 = W + (size_t)r_g0 * rbytes;
    const uint8_t* wr1 = W + (size_t)r_g1 * rbytes;
    const uint4* qr0 = reinterpret_cast<const uint4*>(wr0);
    const uint4* qr1 = reinterpret_cast<const uint4*>(wr1);
    const __half* dr0 = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16);
    const __half* dr1 = reinterpret_cast<const __half*>(wr1 + (size_t)nblk * 16);

    int t_g0 = min(blk_t0 + r_loc, B - 1);
    const w_q8_1_blk* xr0 = Xq + (size_t)t_g0 * nblk;

    int m0 = wm * 32;
    int m1 = m0 + 16;
    int n0 = wn * 32;
    int n1 = n0 + 16;

    float acc00[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc01[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc10[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc11[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint4 pw0 = make_uint4(0, 0, 0, 0), pw1 = make_uint4(0, 0, 0, 0);
    float pd0 = 0.0f, pd1 = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (tid < 128) {
            if (b < nblk) { pw0 = qr0[b]; pd0 = __half2float(dr0[b]); pw1 = qr1[b]; pd1 = __half2float(dr1[b]); }
            else { pw0 = make_uint4(0, 0, 0, 0); pd0 = 0.0f; pw1 = make_uint4(0, 0, 0, 0); pd1 = 0.0f; }
        } else {
            if (b < nblk) { pxb = xr0[b]; } else { pxb.d = 0.0f; pxb.s = 0; }
        }
    };
    auto commit_lds = [&](int buf) {
        if (tid < 128) {
            sm.kloop.wq[buf][kb_load][r_loc] = pw0; sm.kloop.dw[buf][kb_load][r_loc] = pd0;
            sm.kloop.wq[buf][kb_load][r_loc + 64] = pw1; sm.kloop.dw[buf][kb_load][r_loc + 64] = pd1;
        } else {
            sm.kloop.xq[buf][kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
            sm.kloop.xq[buf][kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
            sm.kloop.xq[buf][kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
            sm.kloop.xq[buf][kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
            sm.kloop.xd[buf][kb_load][r_loc] = pxb.d; sm.kloop.xs[buf][kb_load][r_loc] = 8 * pxb.s;
        }
    };

    if (nblk > 0) {
        prefetch_g(0); commit_lds(0);
        __syncthreads();
        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);

#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q0 = sm.kloop.wq[cur][kb][m0 + src_a];
                wmma_i4_v a0_lo = {(int32_t)(q0.x & 0x0F0F0F0Fu), (int32_t)(q0.y & 0x0F0F0F0Fu), (int32_t)(q0.z & 0x0F0F0F0Fu), (int32_t)(q0.w & 0x0F0F0F0Fu)};
                wmma_i4_v a0_hi = {(int32_t)((q0.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q0.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q0.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q0.w >> 4) & 0x0F0F0F0Fu)};

                uint4 q1 = sm.kloop.wq[cur][kb][m1 + src_a];
                wmma_i4_v a1_lo = {(int32_t)(q1.x & 0x0F0F0F0Fu), (int32_t)(q1.y & 0x0F0F0F0Fu), (int32_t)(q1.z & 0x0F0F0F0Fu), (int32_t)(q1.w & 0x0F0F0F0Fu)};
                wmma_i4_v a1_hi = {(int32_t)((q1.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q1.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q1.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q1.w >> 4) & 0x0F0F0F0Fu)};

                int2 x0l0 = sm.kloop.xq[cur][kb][0][n0 + col];
                int2 x0l1 = sm.kloop.xq[cur][kb][1][n0 + col];
                int2 x0h0 = sm.kloop.xq[cur][kb][2][n0 + col];
                int2 x0h1 = sm.kloop.xq[cur][kb][3][n0 + col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};

                wmma_i8_v c00 = {0, 0, 0, 0, 0, 0, 0, 0};
                wmma_i8_v c10 = {0, 0, 0, 0, 0, 0, 0, 0};
                c00 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a0_lo, b0_lo, c00);
                c10 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a1_lo, b0_lo, c10);
                c00 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a0_hi, b0_hi, c00);
                c10 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a1_hi, b0_hi, c10);

                float xd0 = sm.kloop.xd[cur][kb][n0 + col];
                int32_t xs0 = sm.kloop.xs[cur][kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw0 = sm.kloop.dw[cur][kb][m0 + half * 8 + i];
                    float dw1 = sm.kloop.dw[cur][kb][m1 + half * 8 + i];
                    acc00[i] = fmaf(dw0 * xd0, (float)(c00[i] - xs0), acc00[i]);
                    acc10[i] = fmaf(dw1 * xd0, (float)(c10[i] - xs0), acc10[i]);
                }

                int2 x1l0 = sm.kloop.xq[cur][kb][0][n1 + col];
                int2 x1l1 = sm.kloop.xq[cur][kb][1][n1 + col];
                int2 x1h0 = sm.kloop.xq[cur][kb][2][n1 + col];
                int2 x1h1 = sm.kloop.xq[cur][kb][3][n1 + col];
                wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};

                wmma_i8_v c01 = {0, 0, 0, 0, 0, 0, 0, 0};
                wmma_i8_v c11 = {0, 0, 0, 0, 0, 0, 0, 0};
                c01 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a0_lo, b1_lo, c01);
                c11 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a1_lo, b1_lo, c11);
                c01 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a0_hi, b1_hi, c01);
                c11 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a1_hi, b1_hi, c11);
#else
                uint4 q0 = sm.kloop.wq[cur][kb][m0 + col];
                uint32_t w00 = half ? q0.z : q0.x;
                uint32_t w01 = half ? q0.w : q0.y;
                wmma_i2_v a0_lo = {(int32_t)(w00 & 0x0F0F0F0Fu), (int32_t)(w01 & 0x0F0F0F0Fu)};
                wmma_i2_v a0_hi = {(int32_t)((w00 >> 4) & 0x0F0F0F0Fu), (int32_t)((w01 >> 4) & 0x0F0F0F0Fu)};

                uint4 q1 = sm.kloop.wq[cur][kb][m1 + col];
                uint32_t w10 = half ? q1.z : q1.x;
                uint32_t w11 = half ? q1.w : q1.y;
                wmma_i2_v a1_lo = {(int32_t)(w10 & 0x0F0F0F0Fu), (int32_t)(w11 & 0x0F0F0F0Fu)};
                wmma_i2_v a1_hi = {(int32_t)((w10 >> 4) & 0x0F0F0F0Fu), (int32_t)((w11 >> 4) & 0x0F0F0F0Fu)};

                int2 x0l = sm.kloop.xq[cur][kb][half][n0 + col];
                int2 x0h = sm.kloop.xq[cur][kb][2 + half][n0 + col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};

                wmma_i8_v c00 = {0, 0, 0, 0, 0, 0, 0, 0};
                wmma_i8_v c10 = {0, 0, 0, 0, 0, 0, 0, 0};
                c00 = rad_wmma_i32_16x16x16_iu8(false, a0_lo, true, b0_lo, c00, false);
                c10 = rad_wmma_i32_16x16x16_iu8(false, a1_lo, true, b0_lo, c10, false);
                c00 = rad_wmma_i32_16x16x16_iu8(false, a0_hi, true, b0_hi, c00, false);
                c10 = rad_wmma_i32_16x16x16_iu8(false, a1_hi, true, b0_hi, c10, false);

                float xd0 = sm.kloop.xd[cur][kb][n0 + col];
                int32_t xs0 = sm.kloop.xs[cur][kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw0 = sm.kloop.dw[cur][kb][m0 + half * 8 + i];
                    float dw1 = sm.kloop.dw[cur][kb][m1 + half * 8 + i];
                    acc00[i] = fmaf(dw0 * xd0, (float)(c00[i] - xs0), acc00[i]);
                    acc10[i] = fmaf(dw1 * xd0, (float)(c10[i] - xs0), acc10[i]);
                }

                int2 x1l = sm.kloop.xq[cur][kb][half][n1 + col];
                int2 x1h = sm.kloop.xq[cur][kb][2 + half][n1 + col];
                wmma_i2_v b1_lo = {x1l.x, x1l.y};
                wmma_i2_v b1_hi = {x1h.x, x1h.y};

                wmma_i8_v c01 = {0, 0, 0, 0, 0, 0, 0, 0};
                wmma_i8_v c11 = {0, 0, 0, 0, 0, 0, 0, 0};
                c01 = rad_wmma_i32_16x16x16_iu8(false, a0_lo, true, b1_lo, c01, false);
                c11 = rad_wmma_i32_16x16x16_iu8(false, a1_lo, true, b1_lo, c11, false);
                c01 = rad_wmma_i32_16x16x16_iu8(false, a0_hi, true, b1_hi, c01, false);
                c11 = rad_wmma_i32_16x16x16_iu8(false, a1_hi, true, b1_hi, c11, false);
#endif

                float xd1 = sm.kloop.xd[cur][kb][n1 + col];
                int32_t xs1 = sm.kloop.xs[cur][kb][n1 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw0 = sm.kloop.dw[cur][kb][m0 + half * 8 + i];
                    float dw1 = sm.kloop.dw[cur][kb][m1 + half * 8 + i];
                    acc01[i] = fmaf(dw0 * xd1, (float)(c01[i] - xs1), acc01[i]);
                    acc11[i] = fmaf(dw1 * xd1, (float)(c11[i] - xs1), acc11[i]);
                }
            }
            if (b0 + 2 < nblk) { commit_lds(nxt); __syncthreads(); }
        }
    }
    __syncthreads();

    int c4 = tid & 31;
    int t_base = tid >> 5;
    int gr = blk_row0 + (c4 << 2);
    bool aligned4 = ((n & 3) == 0) && (gr + 3 < n);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (blk_t0 + p * 32 >= B) break;
        if (wn == p) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sm.out[col][m0 + half * 8 + i] = acc00[i];
                sm.out[col][m1 + half * 8 + i] = acc10[i];
                sm.out[16 + col][m0 + half * 8 + i] = acc01[i];
                sm.out[16 + col][m1 + half * 8 + i] = acc11[i];
            }
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int t_loc = t_base + s * 8;
            int gt = blk_t0 + p * 32 + t_loc;
            if (gt < B) {
                float* yt = Y + (size_t)gt * n + gr;
                if (aligned4) {
                    *reinterpret_cast<float4*>(yt) = *reinterpret_cast<const float4*>(&sm.out[t_loc][c4 << 2]);
                } else {
                    for (int j = 0; j < 4; ++j) {
                        if (gr + j < n) yt[j] = sm.out[t_loc][(c4 << 2) + j];
                    }
                }
            }
        }
        if (p == 0) __syncthreads();
    }
}


template <bool TWO_N>
__global__ __launch_bounds__(128, 4) void gemm_q4_0_wmma_b16_32_k(const uint8_t* __restrict__ W,
                                            const w_q8_1_blk* __restrict__ Xq,
                                            float* __restrict__ Y,
                                            int n, int k, int B) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int blk_row0 = blockIdx.x * 64;
    if (blk_row0 >= n) return;

    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);

    __shared__ uint4 sm_wq[2][2][65];
    __shared__ float sm_dw[2][2][68];
    __shared__ int2 sm_xq[2][2][4][TWO_N ? 33 : 17];
    __shared__ float sm_xd[2][2][TWO_N ? 33 : 17];
    __shared__ int32_t sm_xs[2][2][TWO_N ? 33 : 17];

    int r_loc = tid >> 1;
    int kb_load = tid & 1;
    int r_g = min(blk_row0 + r_loc, n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16);

    int t0 = blockIdx.y * (TWO_N ? 32 : 16);
    if (t0 >= B) return;
    int max_t = TWO_N ? 32 : 16;
    bool load_x = (r_loc < max_t);
    int t_g = min(t0 + (load_x ? r_loc : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;

    int m0 = warp * 16;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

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
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[cur][kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 x0l0 = sm_xq[cur][kb][0][col], x0l1 = sm_xq[cur][kb][1][col];
                int2 x0h0 = sm_xq[cur][kb][2][col], x0h1 = sm_xq[cur][kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b0_lo, cv0);
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b0_hi, cv0);
                float xd0 = sm_xd[cur][kb][col];
                int32_t xs0 = sm_xs[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)(cv0[i] - xs0), acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l0 = sm_xq[cur][kb][0][16 + col], x1l1 = sm_xq[cur][kb][1][16 + col];
                    int2 x1h0 = sm_xq[cur][kb][2][16 + col], x1h1 = sm_xq[cur][kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b1_lo, cv1);
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b1_hi, cv1);
                    float xd1 = sm_xd[cur][kb][16 + col];
                    int32_t xs1 = sm_xs[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)(cv1[i] - xs1), acc1[i]);
                    }
                }
#else
                uint4 q4 = sm_wq[cur][kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 x0l = sm_xq[cur][kb][half][col];
                int2 x0h = sm_xq[cur][kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b0_lo, cv0, false);
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b0_hi, cv0, false);
                float xd0 = sm_xd[cur][kb][col];
                int32_t xs0 = sm_xs[cur][kb][col];
                const float4* dwp = reinterpret_cast<const float4*>(&sm_dw[cur][kb][m0 + half * 8]);
                float4 dw0 = dwp[0], dw1 = dwp[1];
                acc0[0] = fmaf(dw0.x * xd0, (float)(cv0[0] - xs0), acc0[0]);
                acc0[1] = fmaf(dw0.y * xd0, (float)(cv0[1] - xs0), acc0[1]);
                acc0[2] = fmaf(dw0.z * xd0, (float)(cv0[2] - xs0), acc0[2]);
                acc0[3] = fmaf(dw0.w * xd0, (float)(cv0[3] - xs0), acc0[3]);
                acc0[4] = fmaf(dw1.x * xd0, (float)(cv0[4] - xs0), acc0[4]);
                acc0[5] = fmaf(dw1.y * xd0, (float)(cv0[5] - xs0), acc0[5]);
                acc0[6] = fmaf(dw1.z * xd0, (float)(cv0[6] - xs0), acc0[6]);
                acc0[7] = fmaf(dw1.w * xd0, (float)(cv0[7] - xs0), acc0[7]);
                if constexpr (TWO_N) {
                    int2 x1l = sm_xq[cur][kb][half][16 + col];
                    int2 x1h = sm_xq[cur][kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b1_lo, cv1, false);
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b1_hi, cv1, false);
                    float xd1 = sm_xd[cur][kb][16 + col];
                    int32_t xs1 = sm_xs[cur][kb][16 + col];
                    acc1[0] = fmaf(dw0.x * xd1, (float)(cv1[0] - xs1), acc1[0]);
                    acc1[1] = fmaf(dw0.y * xd1, (float)(cv1[1] - xs1), acc1[1]);
                    acc1[2] = fmaf(dw0.z * xd1, (float)(cv1[2] - xs1), acc1[2]);
                    acc1[3] = fmaf(dw0.w * xd1, (float)(cv1[3] - xs1), acc1[3]);
                    acc1[4] = fmaf(dw1.x * xd1, (float)(cv1[4] - xs1), acc1[4]);
                    acc1[5] = fmaf(dw1.y * xd1, (float)(cv1[5] - xs1), acc1[5]);
                    acc1[6] = fmaf(dw1.z * xd1, (float)(cv1[6] - xs1), acc1[6]);
                    acc1[7] = fmaf(dw1.w * xd1, (float)(cv1[7] - xs1), acc1[7]);
                }
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nxt); __syncthreads(); }
        }
    }

    if (t0 + col < B) {
        float* yt = Y + (size_t)(t0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc0[i];
        }
    }
    if constexpr (TWO_N) {
        if (t0 + 16 + col < B) {
            float* yt = Y + (size_t)(t0 + 16 + col) * n;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n) yt[r] = acc1[i];
            }
        }
    }
}

static __device__ __forceinline__ void wg_store_q8_1_warp(w_q8_1_blk* dst, float v, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    float d = amax * (1.0f / 127.0f);
    float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(v * inv_q)));
    int qsum = qi;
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

template <bool TWO_N>
__global__ __launch_bounds__(128, 4) void pair_q4_0_wmma_b16_32_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k, int B)
{
    int tiles_a = (n_a + 63) >> 6;
    bool is_b = (blockIdx.x >= tiles_a);
    const uint8_t* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int n = is_b ? n_b : n_a;
    int blk_row0 = (is_b ? (blockIdx.x - tiles_a) : blockIdx.x) * 64;
    if (blk_row0 >= n) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ uint4 sm_wq[2][2][65];
    __shared__ float sm_dw[2][2][68];
    __shared__ int2 sm_xq[2][2][4][TWO_N ? 33 : 17];
    __shared__ float sm_xd[2][2][TWO_N ? 33 : 17];
    __shared__ int32_t sm_xs[2][2][TWO_N ? 33 : 17];
    int r_loc = tid >> 1;
    int kb_load = tid & 1;
    int r_g = min(blk_row0 + r_loc, n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16);
    int t0 = blockIdx.y * (TWO_N ? 32 : 16);
    if (t0 >= B) return;
    int max_t = TWO_N ? 32 : 16;
    bool load_x = (r_loc < max_t);
    int t_g = min(t0 + (load_x ? r_loc : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = warp * 16;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (b < nblk) {
            pw = qr[b];
            pd = __half2float(dr[b]);
        } else {
            pw = make_uint4(0, 0, 0, 0);
            pd = 0.0f;
        }
    };
    auto commit_lds = [&](int buf, int b0) {
        sm_wq[buf][kb_load][r_loc] = pw;
        sm_dw[buf][kb_load][r_loc] = pd;
        if (load_x) {
            int b = b0 + kb_load;
            if (b < nblk) {
                w_q8_1_blk xb = xr[b];
                sm_xq[buf][kb_load][0][r_loc] = make_int2(xb.q[0], xb.q[1]);
                sm_xq[buf][kb_load][1][r_loc] = make_int2(xb.q[2], xb.q[3]);
                sm_xq[buf][kb_load][2][r_loc] = make_int2(xb.q[4], xb.q[5]);
                sm_xq[buf][kb_load][3][r_loc] = make_int2(xb.q[6], xb.q[7]);
                sm_xd[buf][kb_load][r_loc] = xb.d;
                sm_xs[buf][kb_load][r_loc] = 8 * xb.s;
            } else {
                sm_xd[buf][kb_load][r_loc] = 0.0f;
                sm_xs[buf][kb_load][r_loc] = 0;
            }
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds(0, 0);
        __syncthreads();
        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[cur][kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 x0l0 = sm_xq[cur][kb][0][col], x0l1 = sm_xq[cur][kb][1][col];
                int2 x0h0 = sm_xq[cur][kb][2][col], x0h1 = sm_xq[cur][kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b0_lo, cv0);
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b0_hi, cv0);
                float xd0 = sm_xd[cur][kb][col];
                int32_t xs0 = sm_xs[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)(cv0[i] - xs0), acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l0 = sm_xq[cur][kb][0][16 + col], x1l1 = sm_xq[cur][kb][1][16 + col];
                    int2 x1h0 = sm_xq[cur][kb][2][16 + col], x1h1 = sm_xq[cur][kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b1_lo, cv1);
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b1_hi, cv1);
                    float xd1 = sm_xd[cur][kb][16 + col];
                    int32_t xs1 = sm_xs[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)(cv1[i] - xs1), acc1[i]);
                    }
                }
#else
                uint4 q4 = sm_wq[cur][kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 x0l = sm_xq[cur][kb][half][col];
                int2 x0h = sm_xq[cur][kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b0_lo, cv0, false);
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b0_hi, cv0, false);
                float xd0 = sm_xd[cur][kb][col];
                int32_t xs0 = sm_xs[cur][kb][col];
                const float4* dwp = reinterpret_cast<const float4*>(&sm_dw[cur][kb][m0 + half * 8]);
                float4 dw0 = dwp[0], dw1 = dwp[1];
                acc0[0] = fmaf(dw0.x * xd0, (float)(cv0[0] - xs0), acc0[0]);
                acc0[1] = fmaf(dw0.y * xd0, (float)(cv0[1] - xs0), acc0[1]);
                acc0[2] = fmaf(dw0.z * xd0, (float)(cv0[2] - xs0), acc0[2]);
                acc0[3] = fmaf(dw0.w * xd0, (float)(cv0[3] - xs0), acc0[3]);
                acc0[4] = fmaf(dw1.x * xd0, (float)(cv0[4] - xs0), acc0[4]);
                acc0[5] = fmaf(dw1.y * xd0, (float)(cv0[5] - xs0), acc0[5]);
                acc0[6] = fmaf(dw1.z * xd0, (float)(cv0[6] - xs0), acc0[6]);
                acc0[7] = fmaf(dw1.w * xd0, (float)(cv0[7] - xs0), acc0[7]);
                if constexpr (TWO_N) {
                    int2 x1l = sm_xq[cur][kb][half][16 + col];
                    int2 x1h = sm_xq[cur][kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b1_lo, cv1, false);
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b1_hi, cv1, false);
                    float xd1 = sm_xd[cur][kb][16 + col];
                    int32_t xs1 = sm_xs[cur][kb][16 + col];
                    acc1[0] = fmaf(dw0.x * xd1, (float)(cv1[0] - xs1), acc1[0]);
                    acc1[1] = fmaf(dw0.y * xd1, (float)(cv1[1] - xs1), acc1[1]);
                    acc1[2] = fmaf(dw0.z * xd1, (float)(cv1[2] - xs1), acc1[2]);
                    acc1[3] = fmaf(dw0.w * xd1, (float)(cv1[3] - xs1), acc1[3]);
                    acc1[4] = fmaf(dw1.x * xd1, (float)(cv1[4] - xs1), acc1[4]);
                    acc1[5] = fmaf(dw1.y * xd1, (float)(cv1[5] - xs1), acc1[5]);
                    acc1[6] = fmaf(dw1.z * xd1, (float)(cv1[6] - xs1), acc1[6]);
                    acc1[7] = fmaf(dw1.w * xd1, (float)(cv1[7] - xs1), acc1[7]);
                }
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nxt, b0 + 2); __syncthreads(); }
        }
    }
    if (t0 + col < B) {
        float* yt = Y + (size_t)(t0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc0[i];
        }
    }
    if constexpr (TWO_N) {
        if (t0 + 16 + col < B) {
            float* yt = Y + (size_t)(t0 + 16 + col) * n;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n) yt[r] = acc1[i];
            }
        }
    }
}

#if !RAD_ROCM_IS_GFX11
static __device__ __forceinline__ void q4_0_wmma_b32_regw_body(
    const uint8_t* __restrict__ W, const w_q8_1_blk* __restrict__ Xq,
    float* __restrict__ Y, int n, int k, int B, int blk_row0)
{
    int t0 = blockIdx.y * 32;
    if (blk_row0 >= n || t0 >= B) return;
    int t_cnt = min(32, B - t0);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 1;
    int wk = warp >> 1;
    int m0 = wm * 16;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            int2 xq[8][4][32];
            float xd[8][32];
            int32_t xs[8][32];
            __half dw[8][32];
        } k;
        float red[3][32][33];
    } sm;
    int r_base = tid >> 3;
    int kb_load = tid & 7;
    const uint8_t* wr_d = W + (size_t)(blk_row0 + r_base) * rbytes;
    const __half* dr_d = reinterpret_cast<const __half*>(wr_d + (size_t)nblk * 16u);
    int t_g = min(t0 + r_base, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    const uint8_t* wr_w = W + (size_t)(blk_row0 + m0 + col) * rbytes;
    const uint2* qr2_w = reinterpret_cast<const uint2*>(wr_w);
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    __half pd;
    w_q8_1_blk pxb;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        pd = dr_d[b];
        pxb = xr[b];
    };
    auto commit_lds = [&]() {
        sm.k.dw[kb_load][r_base] = pd;
        sm.k.xq[kb_load][0][r_base] = make_int2(pxb.q[0], pxb.q[1]);
        sm.k.xq[kb_load][1][r_base] = make_int2(pxb.q[2], pxb.q[3]);
        sm.k.xq[kb_load][2][r_base] = make_int2(pxb.q[4], pxb.q[5]);
        sm.k.xq[kb_load][3][r_base] = make_int2(pxb.q[6], pxb.q[7]);
        sm.k.xd[kb_load][r_base] = pxb.d;
        sm.k.xs[kb_load][r_base] = 8 * pxb.s;
    };
    prefetch_g(0);
    commit_lds();
    __syncthreads();
    for (int b0 = 0; b0 < nblk; b0 += 8) {
        if (b0 + 8 < nblk) prefetch_g(b0 + 8);
        uint2 qw_pair[2];
        qw_pair[0] = qr2_w[(b0 + wk * 2) * 2 + half];
        qw_pair[1] = qr2_w[(b0 + wk * 2 + 1) * 2 + half];
#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            int kb = wk * 2 + ki;
            uint2 qw = qw_pair[ki];
            wmma_i2_v a_lo = {(int32_t)(qw.x & 0x0F0F0F0Fu), (int32_t)(qw.y & 0x0F0F0F0Fu)};
            wmma_i2_v a_hi = {(int32_t)((qw.x >> 4) & 0x0F0F0F0Fu), (int32_t)((qw.y >> 4) & 0x0F0F0F0Fu)};
            uint4 dwh = *reinterpret_cast<const uint4*>(&sm.k.dw[kb][m0 + half * 8]);
            const __half2* dh2 = reinterpret_cast<const __half2*>(&dwh);
            float2 df0 = __half22float2(dh2[0]);
            float2 df1 = __half22float2(dh2[1]);
            float2 df2 = __half22float2(dh2[2]);
            float2 df3 = __half22float2(dh2[3]);
            {
                int2 xl = sm.k.xq[kb][half][col];
                int2 xh = sm.k.xq[kb][2 + half][col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd0 = sm.k.xd[kb][col];
                int32_t xs0 = sm.k.xs[kb][col];
                acc0[0] = fmaf(df0.x * xd0, (float)(cv[0] - xs0), acc0[0]);
                acc0[1] = fmaf(df0.y * xd0, (float)(cv[1] - xs0), acc0[1]);
                acc0[2] = fmaf(df1.x * xd0, (float)(cv[2] - xs0), acc0[2]);
                acc0[3] = fmaf(df1.y * xd0, (float)(cv[3] - xs0), acc0[3]);
                acc0[4] = fmaf(df2.x * xd0, (float)(cv[4] - xs0), acc0[4]);
                acc0[5] = fmaf(df2.y * xd0, (float)(cv[5] - xs0), acc0[5]);
                acc0[6] = fmaf(df3.x * xd0, (float)(cv[6] - xs0), acc0[6]);
                acc0[7] = fmaf(df3.y * xd0, (float)(cv[7] - xs0), acc0[7]);
            }
            {
                int2 xl = sm.k.xq[kb][half][16 + col];
                int2 xh = sm.k.xq[kb][2 + half][16 + col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd1 = sm.k.xd[kb][16 + col];
                int32_t xs1 = sm.k.xs[kb][16 + col];
                acc1[0] = fmaf(df0.x * xd1, (float)(cv[0] - xs1), acc1[0]);
                acc1[1] = fmaf(df0.y * xd1, (float)(cv[1] - xs1), acc1[1]);
                acc1[2] = fmaf(df1.x * xd1, (float)(cv[2] - xs1), acc1[2]);
                acc1[3] = fmaf(df1.y * xd1, (float)(cv[3] - xs1), acc1[3]);
                acc1[4] = fmaf(df2.x * xd1, (float)(cv[4] - xs1), acc1[4]);
                acc1[5] = fmaf(df2.y * xd1, (float)(cv[5] - xs1), acc1[5]);
                acc1[6] = fmaf(df3.x * xd1, (float)(cv[6] - xs1), acc1[6]);
                acc1[7] = fmaf(df3.y * xd1, (float)(cv[7] - xs1), acc1[7]);
            }
        }
        if (b0 + 8 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
    }
    __syncthreads();
    if (wk >= 1) {
        int slot = wk - 1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm.red[slot][col][m0 + half * 8 + i] = acc0[i];
            sm.red[slot][16 + col][m0 + half * 8 + i] = acc1[i];
        }
    }
    __syncthreads();
    if (wk == 0) {
        if (col < t_cnt) {
            float* yt0 = Y + (size_t)(t0 + col) * n;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = m0 + half * 8 + i;
                yt0[blk_row0 + r] = acc0[i] + sm.red[0][col][r] + sm.red[1][col][r] + sm.red[2][col][r];
            }
        }
        if (16 + col < t_cnt) {
            float* yt1 = Y + (size_t)(t0 + 16 + col) * n;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = m0 + half * 8 + i;
                yt1[blk_row0 + r] = acc1[i] + sm.red[0][16 + col][r] + sm.red[1][16 + col][r] + sm.red[2][16 + col][r];
            }
        }
    }
}

__global__ __launch_bounds__(256, 6) void gemm_q4_0_wmma_b32_regw_k(
    const uint8_t* __restrict__ W, const w_q8_1_blk* __restrict__ Xq,
    float* __restrict__ Y, int n, int k, int B)
{
    q4_0_wmma_b32_regw_body(W, Xq, Y, n, k, B, blockIdx.x * 32);
}

__global__ __launch_bounds__(256, 6) void pair_q4_0_wmma_b32_regw_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k, int B)
{
    int tiles_a = n_a >> 5;
    bool is_b = (blockIdx.x >= tiles_a);
    q4_0_wmma_b32_regw_body(is_b ? wb : wa, Xq, is_b ? yb : ya, is_b ? n_b : n_a, k, B, (is_b ? (blockIdx.x - tiles_a) : blockIdx.x) * 32);
}

__global__ __launch_bounds__(256, 6) void qkv_q4_0_wmma_b32_regw_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int n_q, int n_kv, int k, int B)
{
    int tq = n_q >> 5;
    int tk = n_kv >> 5;
    if (blockIdx.x < tq) q4_0_wmma_b32_regw_body(wq, Xq, yq, n_q, k, B, blockIdx.x * 32);
    else if (blockIdx.x < tq + tk) q4_0_wmma_b32_regw_body(wk, Xq, yk, n_kv, k, B, (blockIdx.x - tq) * 32);
    else q4_0_wmma_b32_regw_body(wv, Xq, yv, n_kv, k, B, (blockIdx.x - tq - tk) * 32);
}

static __device__ __forceinline__ void q4_0_wmma_b16_regw_body(
    const uint8_t* __restrict__ W, const w_q8_1_blk* __restrict__ Xq,
    float* __restrict__ Y, int n, int k, int B, int blk_row0)
{
    if (blk_row0 >= n) return;
    int t_cnt = min(16, B);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 1;
    int wk = warp >> 1;
    int m0 = wm * 16;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            int2 xq[8][4][16];
            float xd[8][16];
            int32_t xs[8][16];
            __half dw[8][32];
        } k;
        float red[3][16][33];
    } sm;
    int r_base = tid >> 3;
    int kb_load = tid & 7;
    const uint8_t* wr_d = W + (size_t)(blk_row0 + r_base) * rbytes;
    const __half* dr_d = reinterpret_cast<const __half*>(wr_d + (size_t)nblk * 16u);
    bool load_x = (r_base < 16);
    int t_g = min(r_base, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    const uint8_t* wr_w = W + (size_t)(blk_row0 + m0 + col) * rbytes;
    const uint2* qr2_w = reinterpret_cast<const uint2*>(wr_w);
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    __half pd;
    w_q8_1_blk pxb;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        pd = dr_d[b];
        if (load_x) pxb = xr[b];
    };
    auto commit_lds = [&]() {
        sm.k.dw[kb_load][r_base] = pd;
        if (load_x) {
            sm.k.xq[kb_load][0][r_base] = make_int2(pxb.q[0], pxb.q[1]);
            sm.k.xq[kb_load][1][r_base] = make_int2(pxb.q[2], pxb.q[3]);
            sm.k.xq[kb_load][2][r_base] = make_int2(pxb.q[4], pxb.q[5]);
            sm.k.xq[kb_load][3][r_base] = make_int2(pxb.q[6], pxb.q[7]);
            sm.k.xd[kb_load][r_base] = pxb.d;
            sm.k.xs[kb_load][r_base] = 8 * pxb.s;
        }
    };
    prefetch_g(0);
    commit_lds();
    __syncthreads();
    for (int b0 = 0; b0 < nblk; b0 += 8) {
        if (b0 + 8 < nblk) prefetch_g(b0 + 8);
        uint2 qw_pair[2];
        qw_pair[0] = qr2_w[(b0 + wk * 2) * 2 + half];
        qw_pair[1] = qr2_w[(b0 + wk * 2 + 1) * 2 + half];
#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            int kb = wk * 2 + ki;
            uint2 qw = qw_pair[ki];
            wmma_i2_v a_lo = {(int32_t)(qw.x & 0x0F0F0F0Fu), (int32_t)(qw.y & 0x0F0F0F0Fu)};
            wmma_i2_v a_hi = {(int32_t)((qw.x >> 4) & 0x0F0F0F0Fu), (int32_t)((qw.y >> 4) & 0x0F0F0F0Fu)};
            uint4 dwh = *reinterpret_cast<const uint4*>(&sm.k.dw[kb][m0 + half * 8]);
            const __half2* dh2 = reinterpret_cast<const __half2*>(&dwh);
            float2 df0 = __half22float2(dh2[0]);
            float2 df1 = __half22float2(dh2[1]);
            float2 df2 = __half22float2(dh2[2]);
            float2 df3 = __half22float2(dh2[3]);
            int2 xl = sm.k.xq[kb][half][col];
            int2 xh = sm.k.xq[kb][2 + half][col];
            wmma_i2_v b_lo = {xl.x, xl.y};
            wmma_i2_v b_hi = {xh.x, xh.y};
            wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
            cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
            cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
            float xd0 = sm.k.xd[kb][col];
            int32_t xs0 = sm.k.xs[kb][col];
            acc0[0] = fmaf(df0.x * xd0, (float)(cv[0] - xs0), acc0[0]);
            acc0[1] = fmaf(df0.y * xd0, (float)(cv[1] - xs0), acc0[1]);
            acc0[2] = fmaf(df1.x * xd0, (float)(cv[2] - xs0), acc0[2]);
            acc0[3] = fmaf(df1.y * xd0, (float)(cv[3] - xs0), acc0[3]);
            acc0[4] = fmaf(df2.x * xd0, (float)(cv[4] - xs0), acc0[4]);
            acc0[5] = fmaf(df2.y * xd0, (float)(cv[5] - xs0), acc0[5]);
            acc0[6] = fmaf(df3.x * xd0, (float)(cv[6] - xs0), acc0[6]);
            acc0[7] = fmaf(df3.y * xd0, (float)(cv[7] - xs0), acc0[7]);
        }
        if (b0 + 8 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
    }
    __syncthreads();
    if (wk >= 1) {
        int slot = wk - 1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm.red[slot][col][m0 + half * 8 + i] = acc0[i];
        }
    }
    __syncthreads();
    if (wk == 0 && col < t_cnt) {
        float* yt0 = Y + (size_t)col * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = m0 + half * 8 + i;
            yt0[blk_row0 + r] = acc0[i] + sm.red[0][col][r] + sm.red[1][col][r] + sm.red[2][col][r];
        }
    }
}

__global__ __launch_bounds__(256, 6) void gemm_q4_0_wmma_b16_regw_k(
    const uint8_t* __restrict__ W, const w_q8_1_blk* __restrict__ Xq,
    float* __restrict__ Y, int n, int k, int B)
{
    q4_0_wmma_b16_regw_body(W, Xq, Y, n, k, B, blockIdx.x * 32);
}

__global__ __launch_bounds__(256, 6) void pair_q4_0_wmma_b16_regw_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k, int B)
{
    int tiles_a = n_a >> 5;
    bool is_b = (blockIdx.x >= tiles_a);
    q4_0_wmma_b16_regw_body(is_b ? wb : wa, Xq, is_b ? yb : ya, is_b ? n_b : n_a, k, B, (is_b ? (blockIdx.x - tiles_a) : blockIdx.x) * 32);
}

__global__ __launch_bounds__(256, 6) void qkv_q4_0_wmma_b16_regw_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int n_q, int n_kv, int k, int B)
{
    int tq = n_q >> 5;
    int tk = n_kv >> 5;
    if (blockIdx.x < tq) q4_0_wmma_b16_regw_body(wq, Xq, yq, n_q, k, B, blockIdx.x * 32);
    else if (blockIdx.x < tq + tk) q4_0_wmma_b16_regw_body(wk, Xq, yk, n_kv, k, B, (blockIdx.x - tq) * 32);
    else q4_0_wmma_b16_regw_body(wv, Xq, yv, n_kv, k, B, (blockIdx.x - tq - tk) * 32);
}

__global__ __launch_bounds__(256, 6) void qkvg_q4_0_wmma_b16_regw_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv, const uint8_t* __restrict__ wg,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yg,
    int n_q, int n_kv, int n_g, int k, int B)
{
    int tq = n_q >> 5;
    int tk = n_kv >> 5;
    if (blockIdx.x < tq) q4_0_wmma_b16_regw_body(wq, Xq, yq, n_q, k, B, blockIdx.x * 32);
    else if (blockIdx.x < tq + tk) q4_0_wmma_b16_regw_body(wk, Xq, yk, n_kv, k, B, (blockIdx.x - tq) * 32);
    else if (blockIdx.x < tq + 2 * tk) q4_0_wmma_b16_regw_body(wv, Xq, yv, n_kv, k, B, (blockIdx.x - tq - tk) * 32);
    else q4_0_wmma_b16_regw_body(wg, Xq, yg, n_g, k, B, (blockIdx.x - tq - 2 * tk) * 32);
}

__global__ __launch_bounds__(256, 6) void qkvg_q4_0_wmma_b32_regw_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv, const uint8_t* __restrict__ wg,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yg,
    int n_q, int n_kv, int n_g, int k, int B)
{
    int tq = n_q >> 5;
    int tk = n_kv >> 5;
    if (blockIdx.x < tq) q4_0_wmma_b32_regw_body(wq, Xq, yq, n_q, k, B, blockIdx.x * 32);
    else if (blockIdx.x < tq + tk) q4_0_wmma_b32_regw_body(wk, Xq, yk, n_kv, k, B, (blockIdx.x - tq) * 32);
    else if (blockIdx.x < tq + 2 * tk) q4_0_wmma_b32_regw_body(wv, Xq, yv, n_kv, k, B, (blockIdx.x - tq - tk) * 32);
    else q4_0_wmma_b32_regw_body(wg, Xq, yg, n_g, k, B, (blockIdx.x - tq - 2 * tk) * 32);
}
#endif

__global__ __launch_bounds__(256, 4) void gemm_q4_0_wmma_b32_m32_k8_k(
    const uint8_t* __restrict__ W, const w_q8_1_blk* __restrict__ Xq,
    float* __restrict__ Y, int n, int k, int B)
{
    int blk_row0 = blockIdx.x * 32;
    int t0 = blockIdx.y * 32;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 1;
    int wn = (warp >> 1) & 1;
    int wk = warp >> 2;
    int m0 = wm * 16;
    int n0 = wn * 16;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            uint4 wq[8][33];
            float dw[8][36];
            int2 xq[8][4][33];
            float xd[8][33];
            int32_t xs[8][33];
        } k;
        float red[32][33];
    } sm;
    int r_base = tid >> 3;
    int kb_load = tid & 7;
    int r_g = min(blk_row0 + r_base, n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    int t_g = min(t0 + r_base, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw;
    float pd;
    w_q8_1_blk pxb;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        pw = qr[b];
        pd = __half2float(dr[b]);
        pxb = xr[b];
    };
    auto commit_lds = [&]() {
        sm.k.wq[kb_load][r_base] = pw;
        sm.k.dw[kb_load][r_base] = pd;
        sm.k.xq[kb_load][0][r_base] = make_int2(pxb.q[0], pxb.q[1]);
        sm.k.xq[kb_load][1][r_base] = make_int2(pxb.q[2], pxb.q[3]);
        sm.k.xq[kb_load][2][r_base] = make_int2(pxb.q[4], pxb.q[5]);
        sm.k.xq[kb_load][3][r_base] = make_int2(pxb.q[6], pxb.q[7]);
        sm.k.xd[kb_load][r_base] = pxb.d;
        sm.k.xs[kb_load][r_base] = 8 * pxb.s;
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds();
        __syncthreads();
        for (int b0 = 0; b0 < nblk; b0 += 8) {
            if (b0 + 8 < nblk) prefetch_g(b0 + 8);
#pragma unroll 2
            for (int kb_i = 0; kb_i < 4; ++kb_i) {
                int kb = wk * 4 + kb_i;
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm.k.wq[kb][m0 + src_a];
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
                    float dw_i = sm.k.dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#else
                uint4 q4 = sm.k.wq[kb][m0 + col];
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
            if (b0 + 8 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
    }
    __syncthreads();
    if (wk == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm.red[n0 + col][m0 + half * 8 + i] = acc[i];
    }
    __syncthreads();
    if (wk == 0 && t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc[i] + sm.red[n0 + col][m0 + half * 8 + i];
        }
    }
}

__global__ __launch_bounds__(256, 4) void gemm_q4_0_wmma_b32_m16_k(
    const uint8_t* __restrict__ W, const w_q8_1_blk* __restrict__ Xq,
    float* __restrict__ Y, int n, int k, int B)
{
    int blk_row0 = blockIdx.x * 16;
    int t0 = blockIdx.y * 32;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wk = warp >> 1;
    int wn = warp & 1;
    int n0 = wn * 16;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            uint4 wq[4][16];
            float dw[4][16];
            int2 xq[4][4][32];
            float xd[4][32];
            int32_t xs[4][32];
        } k;
        float red[3][32][16];
    } sm;
    bool is_w = (tid < 64);
    bool is_x = (tid >= 128);
    int r_w = tid >> 2;
    int r_x = (tid - 128) >> 2;
    int kb_load = tid & 3;
    int r_g = min(blk_row0 + (is_w ? r_w : 0), n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16);
    int t_g = min(t0 + (is_x ? r_x : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (is_w) {
            if (b < nblk) { pw = qr[b]; pd = __half2float(dr[b]); }
            else { pw = make_uint4(0, 0, 0, 0); pd = 0.0f; }
        } else if (is_x) {
            if (b < nblk) { pxb = xr[b]; }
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
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds();
        __syncthreads();
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            if (b0 + 4 < nblk) prefetch_g(b0 + 4);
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
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float dw_i = sm.k.dw[kb][half * 8 + i];
                acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
            }
#endif
            if (b0 + 4 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
    }
    __syncthreads();
    if (wk > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm.red[wk - 1][n0 + col][half * 8 + i] = acc[i];
    }
    __syncthreads();
    if (wk == 0 && t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + half * 8 + i;
            if (r < n) yt[r] = acc[i] + sm.red[0][n0 + col][half * 8 + i] + sm.red[1][n0 + col][half * 8 + i] + sm.red[2][n0 + col][half * 8 + i];
        }
    }
}

__global__ __launch_bounds__(256, 3) void gemm_q4_0_wmma_b32_m32_k(
    const uint8_t* __restrict__ W, const w_q8_1_blk* __restrict__ Xq,
    float* __restrict__ Y, int n, int k, int B)
{
    int blk_row0 = blockIdx.x * 32;
    int t0 = blockIdx.y * 32;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wk = warp >> 2;
    int wm = warp & 1;
    int wn = (warp >> 1) & 1;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            uint4 wq[4][32];
            float dw[4][32];
            int2 xq[4][4][32];
            float xd[4][32];
            int32_t xs[4][32];
        } k;
        float red[32][32];
    } sm;
    bool is_x = (tid >= 128);
    int r_base = (tid & 127) >> 2;
    int kb_load = tid & 3;
    int r_g = min(blk_row0 + r_base, n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16);
    int t_g = min(t0 + r_base, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = wm * 16;
    int n0 = wn * 16;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (!is_x) {
            if (b < nblk) { pw = qr[b]; pd = __half2float(dr[b]); }
            else { pw = make_uint4(0, 0, 0, 0); pd = 0.0f; }
        } else {
            if (b < nblk) { pxb = xr[b]; }
            else { pxb.d = 0.0f; pxb.s = 0; }
        }
    };
    auto commit_lds = [&]() {
        if (!is_x) {
            sm.k.wq[kb_load][r_base] = pw;
            sm.k.dw[kb_load][r_base] = pd;
        } else {
            sm.k.xq[kb_load][0][r_base] = make_int2(pxb.q[0], pxb.q[1]);
            sm.k.xq[kb_load][1][r_base] = make_int2(pxb.q[2], pxb.q[3]);
            sm.k.xq[kb_load][2][r_base] = make_int2(pxb.q[4], pxb.q[5]);
            sm.k.xq[kb_load][3][r_base] = make_int2(pxb.q[6], pxb.q[7]);
            sm.k.xd[kb_load][r_base] = pxb.d;
            sm.k.xs[kb_load][r_base] = 8 * pxb.s;
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds();
        __syncthreads();
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            if (b0 + 4 < nblk) prefetch_g(b0 + 4);
#pragma unroll
            for (int kbi = 0; kbi < 2; ++kbi) {
                int kb = wk * 2 + kbi;
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm.k.wq[kb][m0 + src_a];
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
                    float dw_i = sm.k.dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#else
                uint4 q4 = sm.k.wq[kb][m0 + col];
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
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm.k.dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#endif
            }
            if (b0 + 4 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
    }
    __syncthreads();
    if (wk == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm.red[n0 + col][m0 + half * 8 + i] = acc[i];
    }
    __syncthreads();
    if (wk == 0 && t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc[i] + sm.red[n0 + col][m0 + half * 8 + i];
        }
    }
}

__global__ __launch_bounds__(256, 4) void pair_q4_0_wmma_b32_m16_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k, int B)
{
    int ta = (n_a + 15) >> 4;
    const uint8_t* W;
    float* Y;
    int n, blk_row0;
    if (blockIdx.x < ta) { W = wa; Y = ya; n = n_a; blk_row0 = blockIdx.x * 16; }
    else { W = wb; Y = yb; n = n_b; blk_row0 = (blockIdx.x - ta) * 16; }
    int t0 = blockIdx.y * 32;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wk = warp >> 1;
    int wn = warp & 1;
    int n0 = wn * 16;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            uint4 wq[4][16];
            float dw[4][16];
            int2 xq[4][4][32];
            float xd[4][32];
            int32_t xs[4][32];
        } k;
        float red[3][32][16];
    } sm;
    bool is_w = (tid < 64);
    bool is_x = (tid >= 128);
    int r_w = tid >> 2;
    int r_x = (tid - 128) >> 2;
    int kb_load = tid & 3;
    int r_g = min(blk_row0 + (is_w ? r_w : 0), n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16);
    int t_g = min(t0 + (is_x ? r_x : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (is_w) {
            if (b < nblk) { pw = qr[b]; pd = __half2float(dr[b]); }
            else { pw = make_uint4(0, 0, 0, 0); pd = 0.0f; }
        } else if (is_x) {
            if (b < nblk) { pxb = xr[b]; }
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
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds();
        __syncthreads();
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            if (b0 + 4 < nblk) prefetch_g(b0 + 4);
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
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float dw_i = sm.k.dw[kb][half * 8 + i];
                acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
            }
#endif
            if (b0 + 4 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
    }
    __syncthreads();
    if (wk > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm.red[wk - 1][n0 + col][half * 8 + i] = acc[i];
    }
    __syncthreads();
    if (wk == 0 && t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + half * 8 + i;
            if (r < n) yt[r] = acc[i] + sm.red[0][n0 + col][half * 8 + i] + sm.red[1][n0 + col][half * 8 + i] + sm.red[2][n0 + col][half * 8 + i];
        }
    }
}

__global__ __launch_bounds__(256, 4) void qkv_q4_0_wmma_b32_m16_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk_w, const uint8_t* __restrict__ wv,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int n_q, int n_kv, int k, int B)
{
    int tq = (n_q + 15) >> 4;
    int tk = (n_kv + 15) >> 4;
    const uint8_t* W;
    float* Y;
    int n, blk_row0;
    if (blockIdx.x < tq) { W = wq; Y = yq; n = n_q; blk_row0 = blockIdx.x * 16; }
    else if (blockIdx.x < tq + tk) { W = wk_w; Y = yk; n = n_kv; blk_row0 = (blockIdx.x - tq) * 16; }
    else { W = wv; Y = yv; n = n_kv; blk_row0 = (blockIdx.x - tq - tk) * 16; }
    int t0 = blockIdx.y * 32;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wk = warp >> 1;
    int wn = warp & 1;
    int n0 = wn * 16;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            uint4 wq[4][16];
            float dw[4][16];
            int2 xq[4][4][32];
            float xd[4][32];
            int32_t xs[4][32];
        } k;
        float red[3][32][16];
    } sm;
    bool is_w = (tid < 64);
    bool is_x = (tid >= 128);
    int r_w = tid >> 2;
    int r_x = (tid - 128) >> 2;
    int kb_load = tid & 3;
    int r_g = min(blk_row0 + (is_w ? r_w : 0), n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16);
    int t_g = min(t0 + (is_x ? r_x : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (is_w) {
            if (b < nblk) { pw = qr[b]; pd = __half2float(dr[b]); }
            else { pw = make_uint4(0, 0, 0, 0); pd = 0.0f; }
        } else if (is_x) {
            if (b < nblk) { pxb = xr[b]; }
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
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds();
        __syncthreads();
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            if (b0 + 4 < nblk) prefetch_g(b0 + 4);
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
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float dw_i = sm.k.dw[kb][half * 8 + i];
                acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
            }
#endif
            if (b0 + 4 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
    }
    __syncthreads();
    if (wk > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm.red[wk - 1][n0 + col][half * 8 + i] = acc[i];
    }
    __syncthreads();
    if (wk == 0 && t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + half * 8 + i;
            if (r < n) yt[r] = acc[i] + sm.red[0][n0 + col][half * 8 + i] + sm.red[1][n0 + col][half * 8 + i] + sm.red[2][n0 + col][half * 8 + i];
        }
    }
}

__global__ __launch_bounds__(256, 3) void pair_q4_0_wmma_b32_k8_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k, int B)
{
    int tiles_a = (n_a + 63) >> 6;
    bool is_b = (blockIdx.x >= tiles_a);
    const uint8_t* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int n = is_b ? n_b : n_a;
    int blk_row0 = (is_b ? (blockIdx.x - tiles_a) : blockIdx.x) * 64;
    int t0 = blockIdx.y * 32;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 3;
    int wn = warp >> 2;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ uint4 sm_wq[8][65];
    __shared__ float sm_dw[8][68];
    __shared__ int2 sm_xq[8][4][33];
    __shared__ float sm_xd[8][33];
    __shared__ int32_t sm_xs[8][33];
    int r_base = tid >> 3;
    int kb_load = tid & 7;
    int r_g0 = min(blk_row0 + r_base, n - 1);
    int r_g1 = min(blk_row0 + r_base + 32, n - 1);
    const uint8_t* wr0 = W + (size_t)r_g0 * rbytes;
    const uint8_t* wr1 = W + (size_t)r_g1 * rbytes;
    const uint4* qr0 = reinterpret_cast<const uint4*>(wr0);
    const uint4* qr1 = reinterpret_cast<const uint4*>(wr1);
    const __half* dr0 = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16u);
    const __half* dr1 = reinterpret_cast<const __half*>(wr1 + (size_t)nblk * 16u);
    int t_g = min(t0 + r_base, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = wm * 16;
    int n0 = wn * 16;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw0, pw1;
    float pd0, pd1;
    w_q8_1_blk pxb;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        pw0 = qr0[b]; pd0 = __half2float(dr0[b]);
        pw1 = qr1[b]; pd1 = __half2float(dr1[b]);
        pxb = xr[b];
    };
    auto commit_lds = [&]() {
        sm_wq[kb_load][r_base] = pw0;
        sm_dw[kb_load][r_base] = pd0;
        sm_wq[kb_load][r_base + 32] = pw1;
        sm_dw[kb_load][r_base + 32] = pd1;
        sm_xq[kb_load][0][r_base] = make_int2(pxb.q[0], pxb.q[1]);
        sm_xq[kb_load][1][r_base] = make_int2(pxb.q[2], pxb.q[3]);
        sm_xq[kb_load][2][r_base] = make_int2(pxb.q[4], pxb.q[5]);
        sm_xq[kb_load][3][r_base] = make_int2(pxb.q[6], pxb.q[7]);
        sm_xd[kb_load][r_base] = pxb.d;
        sm_xs[kb_load][r_base] = 8 * pxb.s;
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds();
        __syncthreads();
        for (int b0 = 0; b0 < nblk; b0 += 8) {
            if (b0 + 8 < nblk) prefetch_g(b0 + 8);
#pragma unroll 2
            for (int kb = 0; kb < 8; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 xl0 = sm_xq[kb][0][n0 + col], xl1 = sm_xq[kb][1][n0 + col];
                int2 xh0 = sm_xq[kb][2][n0 + col], xh1 = sm_xq[kb][3][n0 + col];
                wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                float xd0 = sm_xd[kb][n0 + col];
                int32_t xs0 = sm_xs[kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#else
                uint4 q4 = sm_wq[kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 xl = sm_xq[kb][half][n0 + col];
                int2 xh = sm_xq[kb][2 + half][n0 + col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd0 = sm_xd[kb][n0 + col];
                int32_t xs0 = sm_xs[kb][n0 + col];
                const float4* dwp = reinterpret_cast<const float4*>(&sm_dw[kb][m0 + half * 8]);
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
            if (b0 + 8 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
    }
    if (t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc[i];
        }
    }
}

__global__ __launch_bounds__(256, 3) void qkv_q4_0_wmma_b32_k8_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int n_q, int n_kv, int k, int B)
{
    int tq = (n_q + 63) >> 6;
    int tk = (n_kv + 63) >> 6;
    const uint8_t* W;
    float* Y;
    int n, blk_row0;
    if (blockIdx.x < tq) { W = wq; Y = yq; n = n_q; blk_row0 = blockIdx.x * 64; }
    else if (blockIdx.x < tq + tk) { W = wk; Y = yk; n = n_kv; blk_row0 = (blockIdx.x - tq) * 64; }
    else { W = wv; Y = yv; n = n_kv; blk_row0 = (blockIdx.x - tq - tk) * 64; }
    int t0 = blockIdx.y * 32;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 3;
    int wn = warp >> 2;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ uint4 sm_wq[8][65];
    __shared__ float sm_dw[8][68];
    __shared__ int2 sm_xq[8][4][33];
    __shared__ float sm_xd[8][33];
    __shared__ int32_t sm_xs[8][33];
    int r_base = tid >> 3;
    int kb_load = tid & 7;
    int r_g0 = min(blk_row0 + r_base, n - 1);
    int r_g1 = min(blk_row0 + r_base + 32, n - 1);
    const uint8_t* wr0 = W + (size_t)r_g0 * rbytes;
    const uint8_t* wr1 = W + (size_t)r_g1 * rbytes;
    const uint4* qr0 = reinterpret_cast<const uint4*>(wr0);
    const uint4* qr1 = reinterpret_cast<const uint4*>(wr1);
    const __half* dr0 = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16u);
    const __half* dr1 = reinterpret_cast<const __half*>(wr1 + (size_t)nblk * 16u);
    int t_g = min(t0 + r_base, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = wm * 16;
    int n0 = wn * 16;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw0, pw1;
    float pd0, pd1;
    w_q8_1_blk pxb;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        pw0 = qr0[b]; pd0 = __half2float(dr0[b]);
        pw1 = qr1[b]; pd1 = __half2float(dr1[b]);
        pxb = xr[b];
    };
    auto commit_lds = [&]() {
        sm_wq[kb_load][r_base] = pw0;
        sm_dw[kb_load][r_base] = pd0;
        sm_wq[kb_load][r_base + 32] = pw1;
        sm_dw[kb_load][r_base + 32] = pd1;
        sm_xq[kb_load][0][r_base] = make_int2(pxb.q[0], pxb.q[1]);
        sm_xq[kb_load][1][r_base] = make_int2(pxb.q[2], pxb.q[3]);
        sm_xq[kb_load][2][r_base] = make_int2(pxb.q[4], pxb.q[5]);
        sm_xq[kb_load][3][r_base] = make_int2(pxb.q[6], pxb.q[7]);
        sm_xd[kb_load][r_base] = pxb.d;
        sm_xs[kb_load][r_base] = 8 * pxb.s;
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds();
        __syncthreads();
        for (int b0 = 0; b0 < nblk; b0 += 8) {
            if (b0 + 8 < nblk) prefetch_g(b0 + 8);
#pragma unroll 2
            for (int kb = 0; kb < 8; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 xl0 = sm_xq[kb][0][n0 + col], xl1 = sm_xq[kb][1][n0 + col];
                int2 xh0 = sm_xq[kb][2][n0 + col], xh1 = sm_xq[kb][3][n0 + col];
                wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                float xd0 = sm_xd[kb][n0 + col];
                int32_t xs0 = sm_xs[kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#else
                uint4 q4 = sm_wq[kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 xl = sm_xq[kb][half][n0 + col];
                int2 xh = sm_xq[kb][2 + half][n0 + col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd0 = sm_xd[kb][n0 + col];
                int32_t xs0 = sm_xs[kb][n0 + col];
                const float4* dwp = reinterpret_cast<const float4*>(&sm_dw[kb][m0 + half * 8]);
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
            if (b0 + 8 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
    }
    if (t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc[i];
        }
    }
}

__global__ __launch_bounds__(256, 3) void pair_q4_0_wmma_b32_db_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k, int B)
{
    int tiles_a = (n_a + 63) >> 6;
    bool is_b = (blockIdx.x >= tiles_a);
    const uint8_t* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int n = is_b ? n_b : n_a;
    int blk_row0 = (is_b ? (blockIdx.x - tiles_a) : blockIdx.x) * 64;
    int t0 = blockIdx.y * 32;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 3;
    int wn = warp >> 2;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ uint4 sm_wq[2][2][64];
    __shared__ float sm_dw[2][2][64];
    __shared__ int2 sm_xq[2][2][4][32];
    __shared__ float sm_xd[2][2][32];
    __shared__ int32_t sm_xs[2][2][32];
    bool is_w = (tid < 128);
    bool is_x = (tid >= 128 && tid < 192);
    int r_w = tid >> 1;
    int t_x = (tid - 128) >> 1;
    int kb_load = tid & 1;
    int r_g = min(blk_row0 + (is_w ? r_w : 0), n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    int t_g = min(t0 + (is_x ? t_x : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = wm * 16;
    int n0 = wn * 16;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (is_w) {
            if (b < nblk) { pw = qr[b]; pd = __half2float(dr[b]); }
            else { pw = make_uint4(0, 0, 0, 0); pd = 0.0f; }
        } else if (is_x) {
            if (b < nblk) { pxb = xr[b]; }
            else { pxb.d = 0.0f; pxb.s = 0; }
        }
    };
    auto commit_lds = [&](int buf) {
        if (is_w) {
            sm_wq[buf][kb_load][r_w] = pw;
            sm_dw[buf][kb_load][r_w] = pd;
        } else if (is_x) {
            sm_xq[buf][kb_load][0][t_x] = make_int2(pxb.q[0], pxb.q[1]);
            sm_xq[buf][kb_load][1][t_x] = make_int2(pxb.q[2], pxb.q[3]);
            sm_xq[buf][kb_load][2][t_x] = make_int2(pxb.q[4], pxb.q[5]);
            sm_xq[buf][kb_load][3][t_x] = make_int2(pxb.q[6], pxb.q[7]);
            sm_xd[buf][kb_load][t_x] = pxb.d;
            sm_xs[buf][kb_load][t_x] = 8 * pxb.s;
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
                int2 xl0 = sm_xq[cb][kb][0][n0 + col], xl1 = sm_xq[cb][kb][1][n0 + col];
                int2 xh0 = sm_xq[cb][kb][2][n0 + col], xh1 = sm_xq[cb][kb][3][n0 + col];
                wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                float xd0 = sm_xd[cb][kb][n0 + col];
                int32_t xs0 = sm_xs[cb][kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cb][kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#else
                uint4 q4 = sm_wq[cb][kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 xl = sm_xq[cb][kb][half][n0 + col];
                int2 xh = sm_xq[cb][kb][2 + half][n0 + col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd0 = sm_xd[cb][kb][n0 + col];
                int32_t xs0 = sm_xs[cb][kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cb][kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nb); __syncthreads(); }
        }
    }
    if (t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc[i];
        }
    }
}

__global__ __launch_bounds__(256, 3) void qkv_q4_0_wmma_b32_db_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int n_q, int n_kv, int k, int B)
{
    int tq = (n_q + 63) >> 6;
    int tk = (n_kv + 63) >> 6;
    const uint8_t* W;
    float* Y;
    int n, blk_row0;
    if (blockIdx.x < tq) { W = wq; Y = yq; n = n_q; blk_row0 = blockIdx.x * 64; }
    else if (blockIdx.x < tq + tk) { W = wk; Y = yk; n = n_kv; blk_row0 = (blockIdx.x - tq) * 64; }
    else { W = wv; Y = yv; n = n_kv; blk_row0 = (blockIdx.x - tq - tk) * 64; }
    int t0 = blockIdx.y * 32;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 3;
    int wn = warp >> 2;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ uint4 sm_wq[2][2][64];
    __shared__ float sm_dw[2][2][64];
    __shared__ int2 sm_xq[2][2][4][32];
    __shared__ float sm_xd[2][2][32];
    __shared__ int32_t sm_xs[2][2][32];
    bool is_w = (tid < 128);
    bool is_x = (tid >= 128 && tid < 192);
    int r_w = tid >> 1;
    int t_x = (tid - 128) >> 1;
    int kb_load = tid & 1;
    int r_g = min(blk_row0 + (is_w ? r_w : 0), n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    int t_g = min(t0 + (is_x ? t_x : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = wm * 16;
    int n0 = wn * 16;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (is_w) {
            if (b < nblk) { pw = qr[b]; pd = __half2float(dr[b]); }
            else { pw = make_uint4(0, 0, 0, 0); pd = 0.0f; }
        } else if (is_x) {
            if (b < nblk) { pxb = xr[b]; }
            else { pxb.d = 0.0f; pxb.s = 0; }
        }
    };
    auto commit_lds = [&](int buf) {
        if (is_w) {
            sm_wq[buf][kb_load][r_w] = pw;
            sm_dw[buf][kb_load][r_w] = pd;
        } else if (is_x) {
            sm_xq[buf][kb_load][0][t_x] = make_int2(pxb.q[0], pxb.q[1]);
            sm_xq[buf][kb_load][1][t_x] = make_int2(pxb.q[2], pxb.q[3]);
            sm_xq[buf][kb_load][2][t_x] = make_int2(pxb.q[4], pxb.q[5]);
            sm_xq[buf][kb_load][3][t_x] = make_int2(pxb.q[6], pxb.q[7]);
            sm_xd[buf][kb_load][t_x] = pxb.d;
            sm_xs[buf][kb_load][t_x] = 8 * pxb.s;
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
                int2 xl0 = sm_xq[cb][kb][0][n0 + col], xl1 = sm_xq[cb][kb][1][n0 + col];
                int2 xh0 = sm_xq[cb][kb][2][n0 + col], xh1 = sm_xq[cb][kb][3][n0 + col];
                wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                float xd0 = sm_xd[cb][kb][n0 + col];
                int32_t xs0 = sm_xs[cb][kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cb][kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#else
                uint4 q4 = sm_wq[cb][kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 xl = sm_xq[cb][kb][half][n0 + col];
                int2 xh = sm_xq[cb][kb][2 + half][n0 + col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd0 = sm_xd[cb][kb][n0 + col];
                int32_t xs0 = sm_xs[cb][kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cb][kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nb); __syncthreads(); }
        }
    }
    if (t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc[i];
        }
    }
}

__global__ __launch_bounds__(256, 3) void pair_q4_0_wmma_b32_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k, int B)
{
    int tiles_a = (n_a + 63) >> 6;
    bool is_b = (blockIdx.x >= tiles_a);
    const uint8_t* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int n = is_b ? n_b : n_a;
    int blk_row0 = (is_b ? (blockIdx.x - tiles_a) : blockIdx.x) * 64;
    if (blk_row0 >= n) return;
    int t0 = blockIdx.y * 32;
    if (t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 3;
    int wn = warp >> 2;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ uint4 sm_wq[4][64];
    __shared__ float sm_dw[4][64];
    __shared__ int2 sm_xq[4][4][32];
    __shared__ float sm_xd[4][32];
    __shared__ int32_t sm_xs[4][32];
    bool is_x = (tid >= 128);
    int r_base = (tid & 127) >> 2;
    int kb_load = tid & 3;
    int r_g0 = min(blk_row0 + r_base, n - 1);
    int r_g1 = min(blk_row0 + r_base + 32, n - 1);
    const uint8_t* wr0 = W + (size_t)r_g0 * rbytes;
    const uint8_t* wr1 = W + (size_t)r_g1 * rbytes;
    const uint4* qr0 = reinterpret_cast<const uint4*>(wr0);
    const uint4* qr1 = reinterpret_cast<const uint4*>(wr1);
    const __half* dr0 = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16);
    const __half* dr1 = reinterpret_cast<const __half*>(wr1 + (size_t)nblk * 16);
    int t_g = min(t0 + r_base, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = wm * 16;
    int n0 = wn * 16;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    union {
        struct { uint4 w0, w1; float d0, d1; } w;
        w_q8_1_blk x;
    } pf;
    pf.w.w0 = make_uint4(0, 0, 0, 0);
    pf.w.w1 = make_uint4(0, 0, 0, 0);
    pf.w.d0 = 0.0f;
    pf.w.d1 = 0.0f;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (!is_x) {
            if (b < nblk) {
                pf.w.w0 = qr0[b]; pf.w.d0 = __half2float(dr0[b]);
                pf.w.w1 = qr1[b]; pf.w.d1 = __half2float(dr1[b]);
            } else {
                pf.w.w0 = make_uint4(0, 0, 0, 0); pf.w.d0 = 0.0f;
                pf.w.w1 = make_uint4(0, 0, 0, 0); pf.w.d1 = 0.0f;
            }
        } else {
            if (b < nblk) { pf.x = xr[b]; }
            else { pf.x.d = 0.0f; pf.x.s = 0; }
        }
    };
    auto commit_lds = [&]() {
        if (!is_x) {
            sm_wq[kb_load][r_base] = pf.w.w0;
            sm_dw[kb_load][r_base] = pf.w.d0;
            sm_wq[kb_load][r_base + 32] = pf.w.w1;
            sm_dw[kb_load][r_base + 32] = pf.w.d1;
        } else {
            sm_xq[kb_load][0][r_base] = make_int2(pf.x.q[0], pf.x.q[1]);
            sm_xq[kb_load][1][r_base] = make_int2(pf.x.q[2], pf.x.q[3]);
            sm_xq[kb_load][2][r_base] = make_int2(pf.x.q[4], pf.x.q[5]);
            sm_xq[kb_load][3][r_base] = make_int2(pf.x.q[6], pf.x.q[7]);
            sm_xd[kb_load][r_base] = pf.x.d;
            sm_xs[kb_load][r_base] = 8 * pf.x.s;
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds();
        __syncthreads();
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            if (b0 + 4 < nblk) prefetch_g(b0 + 4);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 xl0 = sm_xq[kb][0][n0 + col], xl1 = sm_xq[kb][1][n0 + col];
                int2 xh0 = sm_xq[kb][2][n0 + col], xh1 = sm_xq[kb][3][n0 + col];
                wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                float xd0 = sm_xd[kb][n0 + col];
                int32_t xs0 = sm_xs[kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#else
                uint4 q4 = sm_wq[kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 xl = sm_xq[kb][half][n0 + col];
                int2 xh = sm_xq[kb][2 + half][n0 + col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd0 = sm_xd[kb][n0 + col];
                int32_t xs0 = sm_xs[kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#endif
            }
            if (b0 + 4 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
    }
    if (t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc[i];
        }
    }
}

__global__ __launch_bounds__(256, 3) void qkv_q4_0_wmma_b32_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int n_q, int n_kv, int k, int B)
{
    int tq = (n_q + 63) >> 6;
    int tk = (n_kv + 63) >> 6;
    const uint8_t* W;
    float* Y;
    int n, blk_row0;
    if (blockIdx.x < tq) { W = wq; Y = yq; n = n_q; blk_row0 = blockIdx.x * 64; }
    else if (blockIdx.x < tq + tk) { W = wk; Y = yk; n = n_kv; blk_row0 = (blockIdx.x - tq) * 64; }
    else { W = wv; Y = yv; n = n_kv; blk_row0 = (blockIdx.x - tq - tk) * 64; }
    if (blk_row0 >= n) return;
    int t0 = blockIdx.y * 32;
    if (t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 3;
    int wn = warp >> 2;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ uint4 sm_wq[4][64];
    __shared__ float sm_dw[4][64];
    __shared__ int2 sm_xq[4][4][32];
    __shared__ float sm_xd[4][32];
    __shared__ int32_t sm_xs[4][32];
    bool is_x = (tid >= 128);
    int r_base = (tid & 127) >> 2;
    int kb_load = tid & 3;
    int r_g0 = min(blk_row0 + r_base, n - 1);
    int r_g1 = min(blk_row0 + r_base + 32, n - 1);
    const uint8_t* wr0 = W + (size_t)r_g0 * rbytes;
    const uint8_t* wr1 = W + (size_t)r_g1 * rbytes;
    const uint4* qr0 = reinterpret_cast<const uint4*>(wr0);
    const uint4* qr1 = reinterpret_cast<const uint4*>(wr1);
    const __half* dr0 = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16);
    const __half* dr1 = reinterpret_cast<const __half*>(wr1 + (size_t)nblk * 16);
    int t_g = min(t0 + r_base, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = wm * 16;
    int n0 = wn * 16;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    union {
        struct { uint4 w0, w1; float d0, d1; } w;
        w_q8_1_blk x;
    } pf;
    pf.w.w0 = make_uint4(0, 0, 0, 0);
    pf.w.w1 = make_uint4(0, 0, 0, 0);
    pf.w.d0 = 0.0f;
    pf.w.d1 = 0.0f;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (!is_x) {
            if (b < nblk) {
                pf.w.w0 = qr0[b]; pf.w.d0 = __half2float(dr0[b]);
                pf.w.w1 = qr1[b]; pf.w.d1 = __half2float(dr1[b]);
            } else {
                pf.w.w0 = make_uint4(0, 0, 0, 0); pf.w.d0 = 0.0f;
                pf.w.w1 = make_uint4(0, 0, 0, 0); pf.w.d1 = 0.0f;
            }
        } else {
            if (b < nblk) { pf.x = xr[b]; }
            else { pf.x.d = 0.0f; pf.x.s = 0; }
        }
    };
    auto commit_lds = [&]() {
        if (!is_x) {
            sm_wq[kb_load][r_base] = pf.w.w0;
            sm_dw[kb_load][r_base] = pf.w.d0;
            sm_wq[kb_load][r_base + 32] = pf.w.w1;
            sm_dw[kb_load][r_base + 32] = pf.w.d1;
        } else {
            sm_xq[kb_load][0][r_base] = make_int2(pf.x.q[0], pf.x.q[1]);
            sm_xq[kb_load][1][r_base] = make_int2(pf.x.q[2], pf.x.q[3]);
            sm_xq[kb_load][2][r_base] = make_int2(pf.x.q[4], pf.x.q[5]);
            sm_xq[kb_load][3][r_base] = make_int2(pf.x.q[6], pf.x.q[7]);
            sm_xd[kb_load][r_base] = pf.x.d;
            sm_xs[kb_load][r_base] = 8 * pf.x.s;
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds();
        __syncthreads();
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            if (b0 + 4 < nblk) prefetch_g(b0 + 4);
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 xl0 = sm_xq[kb][0][n0 + col], xl1 = sm_xq[kb][1][n0 + col];
                int2 xh0 = sm_xq[kb][2][n0 + col], xh1 = sm_xq[kb][3][n0 + col];
                wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                float xd0 = sm_xd[kb][n0 + col];
                int32_t xs0 = sm_xs[kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#else
                uint4 q4 = sm_wq[kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 xl = sm_xq[kb][half][n0 + col];
                int2 xh = sm_xq[kb][2 + half][n0 + col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd0 = sm_xd[kb][n0 + col];
                int32_t xs0 = sm_xs[kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#endif
            }
            if (b0 + 4 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
    }
    if (t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc[i];
        }
    }
}

template <bool TWO_N>
__global__ __launch_bounds__(128, 4) void qkv_q4_0_wmma_b16_32_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int n_q, int n_kv, int k, int B)
{
    int tq = (n_q + 63) >> 6;
    int tk = (n_kv + 63) >> 6;
    const uint8_t* W;
    float* Y;
    int n, blk_row0;
    if (blockIdx.x < tq) { W = wq; Y = yq; n = n_q; blk_row0 = blockIdx.x * 64; }
    else if (blockIdx.x < tq + tk) { W = wk; Y = yk; n = n_kv; blk_row0 = (blockIdx.x - tq) * 64; }
    else { W = wv; Y = yv; n = n_kv; blk_row0 = (blockIdx.x - tq - tk) * 64; }
    if (blk_row0 >= n) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ uint4 sm_wq[2][2][65];
    __shared__ float sm_dw[2][2][68];
    __shared__ int2 sm_xq[2][2][4][TWO_N ? 33 : 17];
    __shared__ float sm_xd[2][2][TWO_N ? 33 : 17];
    __shared__ int32_t sm_xs[2][2][TWO_N ? 33 : 17];
    int r_loc = tid >> 1;
    int kb_load = tid & 1;
    int r_g = min(blk_row0 + r_loc, n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16);
    int t0 = blockIdx.y * (TWO_N ? 32 : 16);
    if (t0 >= B) return;
    int max_t = TWO_N ? 32 : 16;
    bool load_x = (r_loc < max_t);
    int t_g = min(t0 + (load_x ? r_loc : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = warp * 16;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (b < nblk) {
            pw = qr[b];
            pd = __half2float(dr[b]);
        } else {
            pw = make_uint4(0, 0, 0, 0);
            pd = 0.0f;
        }
    };
    auto commit_lds = [&](int buf, int b0) {
        sm_wq[buf][kb_load][r_loc] = pw;
        sm_dw[buf][kb_load][r_loc] = pd;
        if (load_x) {
            int b = b0 + kb_load;
            if (b < nblk) {
                w_q8_1_blk xb = xr[b];
                sm_xq[buf][kb_load][0][r_loc] = make_int2(xb.q[0], xb.q[1]);
                sm_xq[buf][kb_load][1][r_loc] = make_int2(xb.q[2], xb.q[3]);
                sm_xq[buf][kb_load][2][r_loc] = make_int2(xb.q[4], xb.q[5]);
                sm_xq[buf][kb_load][3][r_loc] = make_int2(xb.q[6], xb.q[7]);
                sm_xd[buf][kb_load][r_loc] = xb.d;
                sm_xs[buf][kb_load][r_loc] = 8 * xb.s;
            } else {
                sm_xd[buf][kb_load][r_loc] = 0.0f;
                sm_xs[buf][kb_load][r_loc] = 0;
            }
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds(0, 0);
        __syncthreads();
        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[cur][kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 x0l0 = sm_xq[cur][kb][0][col], x0l1 = sm_xq[cur][kb][1][col];
                int2 x0h0 = sm_xq[cur][kb][2][col], x0h1 = sm_xq[cur][kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b0_lo, cv0);
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b0_hi, cv0);
                float xd0 = sm_xd[cur][kb][col];
                int32_t xs0 = sm_xs[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)(cv0[i] - xs0), acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l0 = sm_xq[cur][kb][0][16 + col], x1l1 = sm_xq[cur][kb][1][16 + col];
                    int2 x1h0 = sm_xq[cur][kb][2][16 + col], x1h1 = sm_xq[cur][kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b1_lo, cv1);
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b1_hi, cv1);
                    float xd1 = sm_xd[cur][kb][16 + col];
                    int32_t xs1 = sm_xs[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)(cv1[i] - xs1), acc1[i]);
                    }
                }
#else
                uint4 q4 = sm_wq[cur][kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 x0l = sm_xq[cur][kb][half][col];
                int2 x0h = sm_xq[cur][kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b0_lo, cv0, false);
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b0_hi, cv0, false);
                float xd0 = sm_xd[cur][kb][col];
                int32_t xs0 = sm_xs[cur][kb][col];
                const float4* dwp = reinterpret_cast<const float4*>(&sm_dw[cur][kb][m0 + half * 8]);
                float4 dw0 = dwp[0], dw1 = dwp[1];
                acc0[0] = fmaf(dw0.x * xd0, (float)(cv0[0] - xs0), acc0[0]);
                acc0[1] = fmaf(dw0.y * xd0, (float)(cv0[1] - xs0), acc0[1]);
                acc0[2] = fmaf(dw0.z * xd0, (float)(cv0[2] - xs0), acc0[2]);
                acc0[3] = fmaf(dw0.w * xd0, (float)(cv0[3] - xs0), acc0[3]);
                acc0[4] = fmaf(dw1.x * xd0, (float)(cv0[4] - xs0), acc0[4]);
                acc0[5] = fmaf(dw1.y * xd0, (float)(cv0[5] - xs0), acc0[5]);
                acc0[6] = fmaf(dw1.z * xd0, (float)(cv0[6] - xs0), acc0[6]);
                acc0[7] = fmaf(dw1.w * xd0, (float)(cv0[7] - xs0), acc0[7]);
                if constexpr (TWO_N) {
                    int2 x1l = sm_xq[cur][kb][half][16 + col];
                    int2 x1h = sm_xq[cur][kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b1_lo, cv1, false);
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b1_hi, cv1, false);
                    float xd1 = sm_xd[cur][kb][16 + col];
                    int32_t xs1 = sm_xs[cur][kb][16 + col];
                    acc1[0] = fmaf(dw0.x * xd1, (float)(cv1[0] - xs1), acc1[0]);
                    acc1[1] = fmaf(dw0.y * xd1, (float)(cv1[1] - xs1), acc1[1]);
                    acc1[2] = fmaf(dw0.z * xd1, (float)(cv1[2] - xs1), acc1[2]);
                    acc1[3] = fmaf(dw0.w * xd1, (float)(cv1[3] - xs1), acc1[3]);
                    acc1[4] = fmaf(dw1.x * xd1, (float)(cv1[4] - xs1), acc1[4]);
                    acc1[5] = fmaf(dw1.y * xd1, (float)(cv1[5] - xs1), acc1[5]);
                    acc1[6] = fmaf(dw1.z * xd1, (float)(cv1[6] - xs1), acc1[6]);
                    acc1[7] = fmaf(dw1.w * xd1, (float)(cv1[7] - xs1), acc1[7]);
                }
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nxt, b0 + 2); __syncthreads(); }
        }
    }
    if (t0 + col < B) {
        float* yt = Y + (size_t)(t0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc0[i];
        }
    }
    if constexpr (TWO_N) {
        if (t0 + 16 + col < B) {
            float* yt = Y + (size_t)(t0 + 16 + col) * n;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n) yt[r] = acc1[i];
            }
        }
    }
}

template <bool TWO_N>
__global__ __launch_bounds__(128, 4) void qkvg_q4_0_wmma_b16_32_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv, const uint8_t* __restrict__ wg,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yg,
    int n_q, int n_kv, int n_g, int k, int B)
{
    int tq = (n_q + 63) >> 6;
    int tk = (n_kv + 63) >> 6;
    const uint8_t* W;
    float* Y;
    int n, blk_row0;
    if (blockIdx.x < tq) { W = wq; Y = yq; n = n_q; blk_row0 = blockIdx.x * 64; }
    else if (blockIdx.x < tq + tk) { W = wk; Y = yk; n = n_kv; blk_row0 = (blockIdx.x - tq) * 64; }
    else if (blockIdx.x < tq + 2 * tk) { W = wv; Y = yv; n = n_kv; blk_row0 = (blockIdx.x - tq - tk) * 64; }
    else { W = wg; Y = yg; n = n_g; blk_row0 = (blockIdx.x - tq - 2 * tk) * 64; }
    if (blk_row0 >= n) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ uint4 sm_wq[2][2][65];
    __shared__ float sm_dw[2][2][68];
    __shared__ int2 sm_xq[2][2][4][TWO_N ? 33 : 17];
    __shared__ float sm_xd[2][2][TWO_N ? 33 : 17];
    __shared__ int32_t sm_xs[2][2][TWO_N ? 33 : 17];
    int r_loc = tid >> 1;
    int kb_load = tid & 1;
    int r_g = min(blk_row0 + r_loc, n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16);
    int t0 = blockIdx.y * (TWO_N ? 32 : 16);
    if (t0 >= B) return;
    int max_t = TWO_N ? 32 : 16;
    bool load_x = (r_loc < max_t);
    int t_g = min(t0 + (load_x ? r_loc : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = warp * 16;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (b < nblk) {
            pw = qr[b];
            pd = __half2float(dr[b]);
        } else {
            pw = make_uint4(0, 0, 0, 0);
            pd = 0.0f;
        }
    };
    auto commit_lds = [&](int buf, int b0) {
        sm_wq[buf][kb_load][r_loc] = pw;
        sm_dw[buf][kb_load][r_loc] = pd;
        if (load_x) {
            int b = b0 + kb_load;
            if (b < nblk) {
                w_q8_1_blk xb = xr[b];
                sm_xq[buf][kb_load][0][r_loc] = make_int2(xb.q[0], xb.q[1]);
                sm_xq[buf][kb_load][1][r_loc] = make_int2(xb.q[2], xb.q[3]);
                sm_xq[buf][kb_load][2][r_loc] = make_int2(xb.q[4], xb.q[5]);
                sm_xq[buf][kb_load][3][r_loc] = make_int2(xb.q[6], xb.q[7]);
                sm_xd[buf][kb_load][r_loc] = xb.d;
                sm_xs[buf][kb_load][r_loc] = 8 * xb.s;
            } else {
                sm_xd[buf][kb_load][r_loc] = 0.0f;
                sm_xs[buf][kb_load][r_loc] = 0;
            }
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds(0, 0);
        __syncthreads();
        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[cur][kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 x0l0 = sm_xq[cur][kb][0][col], x0l1 = sm_xq[cur][kb][1][col];
                int2 x0h0 = sm_xq[cur][kb][2][col], x0h1 = sm_xq[cur][kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b0_lo, cv0);
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b0_hi, cv0);
                float xd0 = sm_xd[cur][kb][col];
                int32_t xs0 = sm_xs[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)(cv0[i] - xs0), acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l0 = sm_xq[cur][kb][0][16 + col], x1l1 = sm_xq[cur][kb][1][16 + col];
                    int2 x1h0 = sm_xq[cur][kb][2][16 + col], x1h1 = sm_xq[cur][kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b1_lo, cv1);
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b1_hi, cv1);
                    float xd1 = sm_xd[cur][kb][16 + col];
                    int32_t xs1 = sm_xs[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)(cv1[i] - xs1), acc1[i]);
                    }
                }
#else
                uint4 q4 = sm_wq[cur][kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 x0l = sm_xq[cur][kb][half][col];
                int2 x0h = sm_xq[cur][kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b0_lo, cv0, false);
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b0_hi, cv0, false);
                float xd0 = sm_xd[cur][kb][col];
                int32_t xs0 = sm_xs[cur][kb][col];
                const float4* dwp = reinterpret_cast<const float4*>(&sm_dw[cur][kb][m0 + half * 8]);
                float4 dw0 = dwp[0], dw1 = dwp[1];
                acc0[0] = fmaf(dw0.x * xd0, (float)(cv0[0] - xs0), acc0[0]);
                acc0[1] = fmaf(dw0.y * xd0, (float)(cv0[1] - xs0), acc0[1]);
                acc0[2] = fmaf(dw0.z * xd0, (float)(cv0[2] - xs0), acc0[2]);
                acc0[3] = fmaf(dw0.w * xd0, (float)(cv0[3] - xs0), acc0[3]);
                acc0[4] = fmaf(dw1.x * xd0, (float)(cv0[4] - xs0), acc0[4]);
                acc0[5] = fmaf(dw1.y * xd0, (float)(cv0[5] - xs0), acc0[5]);
                acc0[6] = fmaf(dw1.z * xd0, (float)(cv0[6] - xs0), acc0[6]);
                acc0[7] = fmaf(dw1.w * xd0, (float)(cv0[7] - xs0), acc0[7]);
                if constexpr (TWO_N) {
                    int2 x1l = sm_xq[cur][kb][half][16 + col];
                    int2 x1h = sm_xq[cur][kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b1_lo, cv1, false);
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b1_hi, cv1, false);
                    float xd1 = sm_xd[cur][kb][16 + col];
                    int32_t xs1 = sm_xs[cur][kb][16 + col];
                    acc1[0] = fmaf(dw0.x * xd1, (float)(cv1[0] - xs1), acc1[0]);
                    acc1[1] = fmaf(dw0.y * xd1, (float)(cv1[1] - xs1), acc1[1]);
                    acc1[2] = fmaf(dw0.z * xd1, (float)(cv1[2] - xs1), acc1[2]);
                    acc1[3] = fmaf(dw0.w * xd1, (float)(cv1[3] - xs1), acc1[3]);
                    acc1[4] = fmaf(dw1.x * xd1, (float)(cv1[4] - xs1), acc1[4]);
                    acc1[5] = fmaf(dw1.y * xd1, (float)(cv1[5] - xs1), acc1[5]);
                    acc1[6] = fmaf(dw1.z * xd1, (float)(cv1[6] - xs1), acc1[6]);
                    acc1[7] = fmaf(dw1.w * xd1, (float)(cv1[7] - xs1), acc1[7]);
                }
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nxt, b0 + 2); __syncthreads(); }
        }
    }
    if (t0 + col < B) {
        float* yt = Y + (size_t)(t0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc0[i];
        }
    }
    if constexpr (TWO_N) {
        if (t0 + 16 + col < B) {
            float* yt = Y + (size_t)(t0 + 16 + col) * n;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n) yt[r] = acc1[i];
            }
        }
    }
}

template <bool TWO_N>
__global__ __launch_bounds__(128, 4) void gu_act_q4_0_wmma_b16_32_k(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const w_q8_1_blk* __restrict__ Xq, w_q8_1_blk* __restrict__ act_q8,
    int n_ff, int k, int B, int act_kind)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    if (row_base >= n_ff) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int nblk = k >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ uint4 sm_wq[2][2][65];
    __shared__ float sm_dw[2][2][68];
    __shared__ int2 sm_xq[2][2][4][TWO_N ? 33 : 17];
    __shared__ float sm_xd[2][2][TWO_N ? 33 : 17];
    __shared__ int32_t sm_xs[2][2][TWO_N ? 33 : 17];
    __shared__ float sm_g[TWO_N ? 32 : 16][32];
    __shared__ float sm_u[TWO_N ? 32 : 16][32];
    int r_loc = tid >> 1;
    int kb_load = tid & 1;
    int r_g = min(row_base + (r_loc & 31), n_ff - 1);
    const uint8_t* wr = ((r_loc >= 32) ? wu : wg) + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16);
    int t0 = blockIdx.y * (TWO_N ? 32 : 16);
    if (t0 >= B) return;
    int t_cnt = min(TWO_N ? 32 : 16, B - t0);
    int max_t = TWO_N ? 32 : 16;
    bool load_x = (r_loc < max_t);
    int t_g = min(t0 + (load_x ? r_loc : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = warp * 16;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (b < nblk) {
            pw = qr[b];
            pd = __half2float(dr[b]);
        } else {
            pw = make_uint4(0, 0, 0, 0);
            pd = 0.0f;
        }
    };
    auto commit_lds = [&](int buf, int b0) {
        sm_wq[buf][kb_load][r_loc] = pw;
        sm_dw[buf][kb_load][r_loc] = pd;
        if (load_x) {
            int b = b0 + kb_load;
            if (b < nblk) {
                w_q8_1_blk xb = xr[b];
                sm_xq[buf][kb_load][0][r_loc] = make_int2(xb.q[0], xb.q[1]);
                sm_xq[buf][kb_load][1][r_loc] = make_int2(xb.q[2], xb.q[3]);
                sm_xq[buf][kb_load][2][r_loc] = make_int2(xb.q[4], xb.q[5]);
                sm_xq[buf][kb_load][3][r_loc] = make_int2(xb.q[6], xb.q[7]);
                sm_xd[buf][kb_load][r_loc] = xb.d;
                sm_xs[buf][kb_load][r_loc] = 8 * xb.s;
            } else {
                sm_xd[buf][kb_load][r_loc] = 0.0f;
                sm_xs[buf][kb_load][r_loc] = 0;
            }
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds(0, 0);
        __syncthreads();
        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[cur][kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 x0l0 = sm_xq[cur][kb][0][col], x0l1 = sm_xq[cur][kb][1][col];
                int2 x0h0 = sm_xq[cur][kb][2][col], x0h1 = sm_xq[cur][kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b0_lo, cv0);
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b0_hi, cv0);
                float xd0 = sm_xd[cur][kb][col];
                int32_t xs0 = sm_xs[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)(cv0[i] - xs0), acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l0 = sm_xq[cur][kb][0][16 + col], x1l1 = sm_xq[cur][kb][1][16 + col];
                    int2 x1h0 = sm_xq[cur][kb][2][16 + col], x1h1 = sm_xq[cur][kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b1_lo, cv1);
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b1_hi, cv1);
                    float xd1 = sm_xd[cur][kb][16 + col];
                    int32_t xs1 = sm_xs[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)(cv1[i] - xs1), acc1[i]);
                    }
                }
#else
                uint4 q4 = sm_wq[cur][kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 x0l = sm_xq[cur][kb][half][col];
                int2 x0h = sm_xq[cur][kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b0_lo, cv0, false);
                cv0 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b0_hi, cv0, false);
                float xd0 = sm_xd[cur][kb][col];
                int32_t xs0 = sm_xs[cur][kb][col];
                const float4* dwp = reinterpret_cast<const float4*>(&sm_dw[cur][kb][m0 + half * 8]);
                float4 dw0 = dwp[0], dw1 = dwp[1];
                acc0[0] = fmaf(dw0.x * xd0, (float)(cv0[0] - xs0), acc0[0]);
                acc0[1] = fmaf(dw0.y * xd0, (float)(cv0[1] - xs0), acc0[1]);
                acc0[2] = fmaf(dw0.z * xd0, (float)(cv0[2] - xs0), acc0[2]);
                acc0[3] = fmaf(dw0.w * xd0, (float)(cv0[3] - xs0), acc0[3]);
                acc0[4] = fmaf(dw1.x * xd0, (float)(cv0[4] - xs0), acc0[4]);
                acc0[5] = fmaf(dw1.y * xd0, (float)(cv0[5] - xs0), acc0[5]);
                acc0[6] = fmaf(dw1.z * xd0, (float)(cv0[6] - xs0), acc0[6]);
                acc0[7] = fmaf(dw1.w * xd0, (float)(cv0[7] - xs0), acc0[7]);
                if constexpr (TWO_N) {
                    int2 x1l = sm_xq[cur][kb][half][16 + col];
                    int2 x1h = sm_xq[cur][kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b1_lo, cv1, false);
                    cv1 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b1_hi, cv1, false);
                    float xd1 = sm_xd[cur][kb][16 + col];
                    int32_t xs1 = sm_xs[cur][kb][16 + col];
                    acc1[0] = fmaf(dw0.x * xd1, (float)(cv1[0] - xs1), acc1[0]);
                    acc1[1] = fmaf(dw0.y * xd1, (float)(cv1[1] - xs1), acc1[1]);
                    acc1[2] = fmaf(dw0.z * xd1, (float)(cv1[2] - xs1), acc1[2]);
                    acc1[3] = fmaf(dw0.w * xd1, (float)(cv1[3] - xs1), acc1[3]);
                    acc1[4] = fmaf(dw1.x * xd1, (float)(cv1[4] - xs1), acc1[4]);
                    acc1[5] = fmaf(dw1.y * xd1, (float)(cv1[5] - xs1), acc1[5]);
                    acc1[6] = fmaf(dw1.z * xd1, (float)(cv1[6] - xs1), acc1[6]);
                    acc1[7] = fmaf(dw1.w * xd1, (float)(cv1[7] - xs1), acc1[7]);
                }
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nxt, b0 + 2); __syncthreads(); }
        }
    }
    int r_w = (warp & 1) * 16 + half * 8;
    if (col < t_cnt) {
        if (warp < 2) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_g[col][r_w + i] = acc0[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_u[col][r_w + i] = acc0[i];
        }
    }
    if constexpr (TWO_N) {
        if (16 + col < t_cnt) {
            if (warp < 2) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_g[16 + col][r_w + i] = acc1[i];
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_u[16 + col][r_w + i] = acc1[i];
            }
        }
    }
    __syncthreads();
    for (int t = warp; t < t_cnt; t += 4) {
        float g = sm_g[t][lane], u = sm_u[t][lane];
        float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
        wg_store_q8_1_warp(act_q8 + (size_t)(t0 + t) * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
    }
}

__global__ __launch_bounds__(256, 3) void gu_act_q4_0_wmma_b32_k(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const w_q8_1_blk* __restrict__ Xq, w_q8_1_blk* __restrict__ act_q8,
    int n_ff, int k, int B, int act_kind)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    int t0 = blockIdx.y * 32;
    if (row_base >= n_ff || t0 >= B) return;
    int t_cnt = min(32, B - t0);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 3;
    int wn = warp >> 2;
    int nblk = k >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            uint4 wq[4][65];
            float dw[4][68];
            int2 xq[4][4][33];
            float xd[4][33];
            int32_t xs[4][33];
        } k;
        struct {
            float g[32][33];
            float u[32][33];
        } out;
    } sm;
    int r_w = tid >> 2;
    int kb_load = tid & 3;
    int r_g = min(row_base + (r_w & 31), n_ff - 1);
    const uint8_t* wr = ((r_w >= 32) ? wu : wg) + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    bool is_x = (tid < 128);
    int t_x = tid >> 2;
    int t_g = min(t0 + (is_x ? t_x : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = wm * 16;
    int n0 = wn * 16;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (b < nblk) {
            pw = qr[b];
            pd = __half2float(dr[b]);
            if (is_x) pxb = xr[b];
        } else {
            pw = make_uint4(0, 0, 0, 0);
            pd = 0.0f;
            if (is_x) { pxb.d = 0.0f; pxb.s = 0; }
        }
    };
    auto commit_lds = [&]() {
        sm.k.wq[kb_load][r_w] = pw;
        sm.k.dw[kb_load][r_w] = pd;
        if (is_x) {
            sm.k.xq[kb_load][0][t_x] = make_int2(pxb.q[0], pxb.q[1]);
            sm.k.xq[kb_load][1][t_x] = make_int2(pxb.q[2], pxb.q[3]);
            sm.k.xq[kb_load][2][t_x] = make_int2(pxb.q[4], pxb.q[5]);
            sm.k.xq[kb_load][3][t_x] = make_int2(pxb.q[6], pxb.q[7]);
            sm.k.xd[kb_load][t_x] = pxb.d;
            sm.k.xs[kb_load][t_x] = 8 * pxb.s;
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds();
        __syncthreads();
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            if (b0 + 4 < nblk) prefetch_g(b0 + 4);
#pragma unroll 1
            for (int kb = 0; kb < 4; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm.k.wq[kb][m0 + src_a];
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
                    float dw_i = sm.k.dw[kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#else
                uint4 q4 = sm.k.wq[kb][m0 + col];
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
            if (b0 + 4 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
    }
    __syncthreads();
    int is_up = wm >> 1;
    int r_out = (wm & 1) * 16 + half * 8;
    if (n0 + col < t_cnt) {
        if (is_up) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.out.u[n0 + col][r_out + i] = acc[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.out.g[n0 + col][r_out + i] = acc[i];
        }
    }
    __syncthreads();
    for (int t = warp; t < t_cnt; t += 8) {
        float g = sm.out.g[t][lane], u = sm.out.u[t][lane];
        float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
        wg_store_q8_1_warp(act_q8 + (size_t)(t0 + t) * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
    }
}

#if !RAD_ROCM_IS_GFX11
template <int N_TILES>
__global__ __launch_bounds__(256, 3) void gu_act_q4_0_wmma_b32_regw_k(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const w_q8_1_blk* __restrict__ Xq, w_q8_1_blk* __restrict__ act_q8,
    int n_ff, int k, int B, int act_kind)
{
    static constexpr int NT = N_TILES * 16;
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    int t0 = blockIdx.y * NT;
    if (row_base >= n_ff || t0 >= B) return;
    int t_cnt = min(NT, B - t0);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 3;
    int wk = warp >> 2;
    int nblk = k >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            int2 xq[4][4][NT];
            float xd[4][NT];
            int32_t xs[4][NT];
            __half dw[4][64];
        } k;
        struct {
            float g[NT][33];
            float u[NT][33];
        } out;
    } sm;
    int r_w = tid >> 2;
    int kb_load = tid & 3;
    int r_g = min(row_base + (r_w & 31), n_ff - 1);
    const uint8_t* wr_d = ((r_w >= 32) ? wu : wg) + (size_t)r_g * rbytes;
    const __half* dr_d = reinterpret_cast<const __half*>(wr_d + (size_t)nblk * 16u);
    bool is_x = (tid < NT * 4);
    int t_x = tid >> 2;
    int t_g = min(t0 + (is_x ? t_x : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int is_up = wm >> 1;
    int m0_loc = (wm & 1) * 16;
    int m0_dw = wm * 16;
    const uint8_t* wr_w = (is_up ? wu : wg) + (size_t)min(row_base + m0_loc + col, n_ff - 1) * rbytes;
    const uint2* qr2_w = reinterpret_cast<const uint2*>(wr_w);
    float acc[N_TILES][8];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[nt][i] = 0.f;
    }
    __half pd;
    w_q8_1_blk pxb;
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        pd = dr_d[b];
        if (is_x) pxb = xr[b];
    };
    auto commit_lds = [&]() {
        sm.k.dw[kb_load][r_w] = pd;
        if (is_x) {
            sm.k.xq[kb_load][0][t_x] = make_int2(pxb.q[0], pxb.q[1]);
            sm.k.xq[kb_load][1][t_x] = make_int2(pxb.q[2], pxb.q[3]);
            sm.k.xq[kb_load][2][t_x] = make_int2(pxb.q[4], pxb.q[5]);
            sm.k.xq[kb_load][3][t_x] = make_int2(pxb.q[6], pxb.q[7]);
            sm.k.xd[kb_load][t_x] = pxb.d;
            sm.k.xs[kb_load][t_x] = 8 * pxb.s;
        }
    };
    prefetch_g(0);
    commit_lds();
    __syncthreads();
    for (int b0 = 0; b0 < nblk; b0 += 4) {
        if (b0 + 4 < nblk) prefetch_g(b0 + 4);
        uint2 qw_p[2];
        qw_p[0] = qr2_w[(b0 + wk * 2) * 2 + half];
        qw_p[1] = qr2_w[(b0 + wk * 2 + 1) * 2 + half];
#pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            int kb = wk * 2 + ki;
            uint2 qw = qw_p[ki];
            wmma_i2_v a_lo = {(int32_t)(qw.x & 0x0F0F0F0Fu), (int32_t)(qw.y & 0x0F0F0F0Fu)};
            wmma_i2_v a_hi = {(int32_t)((qw.x >> 4) & 0x0F0F0F0Fu), (int32_t)((qw.y >> 4) & 0x0F0F0F0Fu)};
            uint4 dwh = *reinterpret_cast<const uint4*>(&sm.k.dw[kb][m0_dw + half * 8]);
            const __half2* dh2 = reinterpret_cast<const __half2*>(&dwh);
            float2 df0 = __half22float2(dh2[0]);
            float2 df1 = __half22float2(dh2[1]);
            float2 df2 = __half22float2(dh2[2]);
            float2 df3 = __half22float2(dh2[3]);
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int tc = nt * 16 + col;
                int2 xl = sm.k.xq[kb][half][tc];
                int2 xh = sm.k.xq[kb][2 + half][tc];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd_v = sm.k.xd[kb][tc];
                int32_t xs_v = sm.k.xs[kb][tc];
                acc[nt][0] = fmaf(df0.x * xd_v, (float)(cv[0] - xs_v), acc[nt][0]);
                acc[nt][1] = fmaf(df0.y * xd_v, (float)(cv[1] - xs_v), acc[nt][1]);
                acc[nt][2] = fmaf(df1.x * xd_v, (float)(cv[2] - xs_v), acc[nt][2]);
                acc[nt][3] = fmaf(df1.y * xd_v, (float)(cv[3] - xs_v), acc[nt][3]);
                acc[nt][4] = fmaf(df2.x * xd_v, (float)(cv[4] - xs_v), acc[nt][4]);
                acc[nt][5] = fmaf(df2.y * xd_v, (float)(cv[5] - xs_v), acc[nt][5]);
                acc[nt][6] = fmaf(df3.x * xd_v, (float)(cv[6] - xs_v), acc[nt][6]);
                acc[nt][7] = fmaf(df3.y * xd_v, (float)(cv[7] - xs_v), acc[nt][7]);
            }
        }
        if (b0 + 4 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
    }
    __syncthreads();
    int r_out = m0_loc + half * 8;
    if (wk == 1) {
        if (is_up) {
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.out.u[nt * 16 + col][r_out + i] = acc[nt][i];
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.out.g[nt * 16 + col][r_out + i] = acc[nt][i];
            }
        }
    }
    __syncthreads();
    if (wk == 0) {
        if (is_up) {
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.out.u[nt * 16 + col][r_out + i] += acc[nt][i];
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.out.g[nt * 16 + col][r_out + i] += acc[nt][i];
            }
        }
    }
    __syncthreads();
    for (int t = warp; t < t_cnt; t += 8) {
        float g = sm.out.g[t][lane], u = sm.out.u[t][lane];
        float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
        wg_store_q8_1_warp(act_q8 + (size_t)(t0 + t) * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
    }
}
#endif

__global__ __launch_bounds__(256, 4) void gu_act_q4_0_wmma_n16_k(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const w_q8_1_blk* __restrict__ Xq, w_q8_1_blk* __restrict__ act_q8,
    int n_ff, int k, int B, int act_kind)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    int t0 = blockIdx.y * 16;
    if (row_base >= n_ff || t0 >= B) return;
    int t_cnt = min(16, B - t0);
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wk = warp >> 2;
    int wm = warp & 3;
    int nblk = k >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ union {
        struct {
            uint4 wq[4][65];
            float dw[4][68];
            int2 xq[4][4][17];
            float xd[4][17];
            int32_t xs[4][17];
        } k;
        struct {
            float g[16][33];
            float u[16][33];
        } out;
    } sm;
    int r_w = tid >> 2;
    int kb_load = tid & 3;
    int r_g = min(row_base + (r_w & 31), n_ff - 1);
    const uint8_t* wr = ((r_w >= 32) ? wu : wg) + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    bool is_x = (tid < 64);
    int t_x = tid >> 2;
    int t_g = min(t0 + (is_x ? t_x : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = wm * 16;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (b < nblk) {
            pw = qr[b];
            pd = __half2float(dr[b]);
            if (is_x) pxb = xr[b];
        } else {
            pw = make_uint4(0, 0, 0, 0);
            pd = 0.0f;
            if (is_x) { pxb.d = 0.0f; pxb.s = 0; }
        }
    };
    auto commit_lds = [&]() {
        sm.k.wq[kb_load][r_w] = pw;
        sm.k.dw[kb_load][r_w] = pd;
        if (is_x) {
            sm.k.xq[kb_load][0][t_x] = make_int2(pxb.q[0], pxb.q[1]);
            sm.k.xq[kb_load][1][t_x] = make_int2(pxb.q[2], pxb.q[3]);
            sm.k.xq[kb_load][2][t_x] = make_int2(pxb.q[4], pxb.q[5]);
            sm.k.xq[kb_load][3][t_x] = make_int2(pxb.q[6], pxb.q[7]);
            sm.k.xd[kb_load][t_x] = pxb.d;
            sm.k.xs[kb_load][t_x] = 8 * pxb.s;
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds();
        __syncthreads();
        for (int b0 = 0; b0 < nblk; b0 += 4) {
            if (b0 + 4 < nblk) prefetch_g(b0 + 4);
#pragma unroll
            for (int kbi = 0; kbi < 2; ++kbi) {
                int kb = wk * 2 + kbi;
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
            if (b0 + 4 < nblk) { __syncthreads(); commit_lds(); __syncthreads(); }
        }
    }
    __syncthreads();
    int is_up = wm >> 1;
    int r_out = (wm & 1) * 16 + half * 8;
    if (wk == 1 && col < t_cnt) {
        if (is_up) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.out.u[col][r_out + i] = acc[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.out.g[col][r_out + i] = acc[i];
        }
    }
    __syncthreads();
    if (wk == 0 && col < t_cnt) {
        if (is_up) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.out.u[col][r_out + i] += acc[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.out.g[col][r_out + i] += acc[i];
        }
    }
    __syncthreads();
    for (int t = warp; t < t_cnt; t += 8) {
        float g = sm.out.g[t][lane], u = sm.out.u[t][lane];
        float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
        wg_store_q8_1_warp(act_q8 + (size_t)(t0 + t) * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
    }
}

static float* g_rocm_gu_part = nullptr;
static size_t g_rocm_gu_part_cap = 0;
static unsigned int* g_rocm_gu_cnt = nullptr;

template <bool TWO_N>
__global__ __launch_bounds__(TWO_N ? 256 : 128, 4) void gu_act_q4_0_wmma_splitk_k(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ part,
    unsigned int* __restrict__ cnt, w_q8_1_blk* __restrict__ act_q8,
    int n_ff, int k, int B, int n_splits, int act_kind)
{
    int n_tile = blockIdx.x;
    int sp = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_ff || sp >= n_splits) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 3;
    int wn = TWO_N ? (warp >> 2) : 0;
    int nblk = k >> 5;
    int chunk = ((nblk / n_splits) & ~1);
    int b_beg = sp * chunk;
    int b_end = (sp + 1 == n_splits) ? nblk : (b_beg + chunk);
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    __shared__ uint4 sm_wq[2][2][65];
    __shared__ float sm_dw[2][2][68];
    __shared__ int2 sm_xq[2][2][4][TWO_N ? 33 : 17];
    __shared__ float sm_xd[2][2][TWO_N ? 33 : 17];
    __shared__ int32_t sm_xs[2][2][TWO_N ? 33 : 17];
    bool is_w = (tid < 128);
    bool is_x = TWO_N ? (tid >= 128 && tid < 192) : (tid < 32);
    int r_loc = is_w ? (tid >> 1) : 0;
    int t_loc = TWO_N ? ((tid - 128) >> 1) : (tid >> 1);
    int kb_load = tid & 1;
    int r_g = min(row_base + (r_loc & 31), n_ff - 1);
    const uint8_t* wr = ((r_loc >= 32) ? wu : wg) + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    int t_g = min(is_x ? t_loc : 0, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = wm * 16;
    int n0 = wn * 16;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 pw = make_uint4(0, 0, 0, 0);
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (is_w) {
            if (b < b_end) { pw = qr[b]; pd = __half2float(dr[b]); }
            else { pw = make_uint4(0, 0, 0, 0); pd = 0.0f; }
        }
        if constexpr (TWO_N) {
            if (is_x) {
                if (b < b_end) { pxb = xr[b]; }
                else { pxb.d = 0.0f; pxb.s = 0; }
            }
        }
    };
    auto commit_lds = [&](int buf, int b0) {
        if (is_w) {
            sm_wq[buf][kb_load][r_loc] = pw;
            sm_dw[buf][kb_load][r_loc] = pd;
        }
        if (is_x) {
            if constexpr (TWO_N) {
                sm_xq[buf][kb_load][0][t_loc] = make_int2(pxb.q[0], pxb.q[1]);
                sm_xq[buf][kb_load][1][t_loc] = make_int2(pxb.q[2], pxb.q[3]);
                sm_xq[buf][kb_load][2][t_loc] = make_int2(pxb.q[4], pxb.q[5]);
                sm_xq[buf][kb_load][3][t_loc] = make_int2(pxb.q[6], pxb.q[7]);
                sm_xd[buf][kb_load][t_loc] = pxb.d;
                sm_xs[buf][kb_load][t_loc] = 8 * pxb.s;
            } else {
                int b = b0 + kb_load;
                if (b < b_end) {
                    w_q8_1_blk xb = xr[b];
                    sm_xq[buf][kb_load][0][t_loc] = make_int2(xb.q[0], xb.q[1]);
                    sm_xq[buf][kb_load][1][t_loc] = make_int2(xb.q[2], xb.q[3]);
                    sm_xq[buf][kb_load][2][t_loc] = make_int2(xb.q[4], xb.q[5]);
                    sm_xq[buf][kb_load][3][t_loc] = make_int2(xb.q[6], xb.q[7]);
                    sm_xd[buf][kb_load][t_loc] = xb.d;
                    sm_xs[buf][kb_load][t_loc] = 8 * xb.s;
                } else {
                    sm_xd[buf][kb_load][t_loc] = 0.0f;
                    sm_xs[buf][kb_load][t_loc] = 0;
                }
            }
        }
    };
    if (b_beg < b_end) {
        prefetch_g(b_beg);
        commit_lds(0, b_beg);
        __syncthreads();
        for (int b0 = b_beg, step = 0; b0 < b_end; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < b_end) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q4 = sm_wq[cur][kb][m0 + src_a];
                wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                int2 xl0 = sm_xq[cur][kb][0][n0 + col], xl1 = sm_xq[cur][kb][1][n0 + col];
                int2 xh0 = sm_xq[cur][kb][2][n0 + col], xh1 = sm_xq[cur][kb][3][n0 + col];
                wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                float xd0 = sm_xd[cur][kb][n0 + col];
                int32_t xs0 = sm_xs[cur][kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                }
#else
                uint4 q4 = sm_wq[cur][kb][m0 + col];
                uint32_t w0 = half ? q4.z : q4.x;
                uint32_t w1 = half ? q4.w : q4.y;
                wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                int2 xl = sm_xq[cur][kb][half][n0 + col];
                int2 xh = sm_xq[cur][kb][2 + half][n0 + col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                float xd0 = sm_xd[cur][kb][n0 + col];
                int32_t xs0 = sm_xs[cur][kb][n0 + col];
                const float4* dwp = reinterpret_cast<const float4*>(&sm_dw[cur][kb][m0 + half * 8]);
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
            if (b0 + 2 < b_end) { commit_lds(nxt, b0 + 2); __syncthreads(); }
        }
    }
    int is_up = wm >> 1;
    int t_out = n0 + col;
    if (t_out < B) {
        float* dst = part + (((size_t)sp * 2u + (size_t)is_up) * (size_t)B + (size_t)t_out) * (size_t)n_ff;
        int r0 = row_base + (wm & 1) * 16 + half * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (r0 + i < n_ff) dst[r0 + i] = acc[i];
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
        if (sm_last) {
            int row = row_base + lane;
            int ff_nblk = n_ff >> 5;
            int nw = TWO_N ? 8 : 4;
            size_t stride_sp = 2u * (size_t)B * (size_t)n_ff;
            for (int t = warp; t < B; t += nw) {
                float g = 0.0f, u = 0.0f;
                if (row < n_ff) {
                    size_t off_g = (size_t)t * (size_t)n_ff + (size_t)row;
                    size_t off_u = ((size_t)B + (size_t)t) * (size_t)n_ff + (size_t)row;
                    for (int s_i = 0; s_i < n_splits; ++s_i) {
                        g += __hip_atomic_load(&part[(size_t)s_i * stride_sp + off_g], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        u += __hip_atomic_load(&part[(size_t)s_i * stride_sp + off_u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
                float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
                wg_store_q8_1_warp(act_q8 + (size_t)t * ff_nblk + n_tile, (row < n_ff) ? yv : 0.0f, lane);
            }
        }
    }
}

__global__ void gu_act_q4_splitk_reduce_q8_k(
    const float* __restrict__ part, w_q8_1_blk* __restrict__ act_q8,
    int n_ff, int B, int n_splits, int act_kind)
{
    int n_tile = blockIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.y * 4 + wid;
    if (t >= B) return;
    int row = n_tile * 32 + lane;
    int ff_nblk = n_ff >> 5;
    float g = 0.0f, u = 0.0f;
    if (row < n_ff) {
        size_t stride_sp = 2u * (size_t)B * (size_t)n_ff;
        size_t off_g = (size_t)t * (size_t)n_ff + (size_t)row;
        size_t off_u = ((size_t)B + (size_t)t) * (size_t)n_ff + (size_t)row;
        for (int sp = 0; sp < n_splits; ++sp) {
            g += part[(size_t)sp * stride_sp + off_g];
            u += part[(size_t)sp * stride_sp + off_u];
        }
    }
    float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
    wg_store_q8_1_warp(act_q8 + (size_t)t * ff_nblk + n_tile, (row < n_ff) ? yv : 0.0f, lane);
}

extern "C" __global__ __launch_bounds__(128, 4) void gemm_q4_0_wmma_k(const uint8_t* __restrict__ W,
                                            const w_q8_1_blk* __restrict__ Xq,
                                            float* __restrict__ Y,
                                            int n, int k, int B) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int blk_row0 = blockIdx.x * 64;
    int blk_t0 = blockIdx.y * 32;
    if (blk_row0 >= n || blk_t0 >= B) return;
    bool has1 = (blk_t0 + 16 < B);

    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);

    __shared__ uint4 sm_wq[4][64];
    __shared__ float sm_dw[4][64];
    __shared__ int2 sm_xq[4][4][34];
    __shared__ float sm_xd[4][32];
    __shared__ int32_t sm_xs[4][32];

    int r_loc = tid >> 2;
    int kb_load = tid & 3;
    int r_g0 = min(blk_row0 + r_loc, n - 1);
    int r_g1 = min(blk_row0 + r_loc + 32, n - 1);
    const uint8_t* wr0 = W + (size_t)r_g0 * rbytes;
    const uint8_t* wr1 = W + (size_t)r_g1 * rbytes;
    const uint4* qr0 = reinterpret_cast<const uint4*>(wr0);
    const uint4* qr1 = reinterpret_cast<const uint4*>(wr1);
    const __half* dr0 = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16);
    const __half* dr1 = reinterpret_cast<const __half*>(wr1 + (size_t)nblk * 16);

    int t_g = min(blk_t0 + r_loc, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;

    int m0 = warp * 16;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int b0 = 0; b0 < nblk; b0 += 4) {
        int b = b0 + kb_load;
        if (b < nblk) {
            sm_wq[kb_load][r_loc] = qr0[b];
            sm_dw[kb_load][r_loc] = __half2float(dr0[b]);
            sm_wq[kb_load][r_loc + 32] = qr1[b];
            sm_dw[kb_load][r_loc + 32] = __half2float(dr1[b]);
            const w_q8_1_blk xb = xr[b];
            sm_xq[kb_load][0][r_loc] = make_int2(xb.q[0], xb.q[1]);
            sm_xq[kb_load][1][r_loc] = make_int2(xb.q[2], xb.q[3]);
            sm_xq[kb_load][2][r_loc] = make_int2(xb.q[4], xb.q[5]);
            sm_xq[kb_load][3][r_loc] = make_int2(xb.q[6], xb.q[7]);
            sm_xd[kb_load][r_loc] = xb.d;
            sm_xs[kb_load][r_loc] = 8 * xb.s;
        } else {
            sm_wq[kb_load][r_loc] = make_uint4(0, 0, 0, 0);
            sm_dw[kb_load][r_loc] = 0.0f;
            sm_wq[kb_load][r_loc + 32] = make_uint4(0, 0, 0, 0);
            sm_dw[kb_load][r_loc + 32] = 0.0f;
            sm_xd[kb_load][r_loc] = 0.0f;
            sm_xs[kb_load][r_loc] = 0;
        }
        __syncthreads();

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
#if RAD_ROCM_IS_GFX11
            int src_a = rad_gfx11_src_a(col);
            uint4 q4 = sm_wq[kb][m0 + src_a];
            wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
            wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};

            int2 x0l0 = sm_xq[kb][0][col];
            int2 x0l1 = sm_xq[kb][1][col];
            int2 x0h0 = sm_xq[kb][2][col];
            int2 x0h1 = sm_xq[kb][3][col];
            wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
            wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
            wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
            cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b0_lo, cv0);
            cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b0_hi, cv0);

            wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
            if (has1) {
                int2 x1l0 = sm_xq[kb][0][16 + col];
                int2 x1l1 = sm_xq[kb][1][16 + col];
                int2 x1h0 = sm_xq[kb][2][16 + col];
                int2 x1h1 = sm_xq[kb][3][16 + col];
                wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b1_lo, cv1);
                cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b1_hi, cv1);
            }
#else
            uint4 q4 = sm_wq[kb][m0 + col];
            uint32_t w0 = half ? q4.z : q4.x;
            uint32_t w1 = half ? q4.w : q4.y;
            wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
            wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};

            int2 x0l = sm_xq[kb][half][col];
            int2 x0h = sm_xq[kb][2 + half][col];
            wmma_i2_v b0_lo = {x0l.x, x0l.y};
            wmma_i2_v b0_hi = {x0h.x, x0h.y};
            wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
            cv0 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b0_lo, cv0, false);
            cv0 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b0_hi, cv0, false);

            wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
            if (has1) {
                int2 x1l = sm_xq[kb][half][16 + col];
                int2 x1h = sm_xq[kb][2 + half][16 + col];
                wmma_i2_v b1_lo = {x1l.x, x1l.y};
                wmma_i2_v b1_hi = {x1h.x, x1h.y};
                cv1 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b1_lo, cv1, false);
                cv1 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b1_hi, cv1, false);
            }
#endif
            float xd0 = sm_xd[kb][col];
            int32_t xs0 = sm_xs[kb][col];
            float xd1 = has1 ? sm_xd[kb][16 + col] : 0.0f;
            int32_t xs1 = has1 ? sm_xs[kb][16 + col] : 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float dw_i = sm_dw[kb][m0 + half * 8 + i];
                acc0[i] = fmaf(dw_i * xd0, (float)(cv0[i] - xs0), acc0[i]);
                if (has1) acc1[i] = fmaf(dw_i * xd1, (float)(cv1[i] - xs1), acc1[i]);
            }
        }
        __syncthreads();
    }

    if (blk_t0 + col < B) {
        float* yt = Y + (size_t)(blk_t0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc0[i];
        }
    }
    if (has1 && blk_t0 + 16 + col < B) {
        float* yt = Y + (size_t)(blk_t0 + 16 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc1[i];
        }
    }
}


extern "C" __global__ void qkvrg_gemm_q4_wmma64_k(const uint8_t* __restrict__ wq,
                                                  const uint8_t* __restrict__ wk,
                                                  const uint8_t* __restrict__ wv,
                                                  const uint8_t* __restrict__ wr,
                                                  const uint8_t* __restrict__ wg,
                                                  const w_q8_1_blk* __restrict__ Xq0,
                                                  const w_q8_1_blk* __restrict__ Xq1,
                                                  const w_q8_1_blk* __restrict__ Xq2,
                                                  float* __restrict__ Q,
                                                  float* __restrict__ K,
                                                  float* __restrict__ V,
                                                  float* __restrict__ R,
                                                  float* __restrict__ G,
                                                  int k, int q_dim, int kv_dim,
                                                  int r_dim, int B) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    if (gridDim.x > 4 && gridDim.y >= 2) {
        int full_strips = gridDim.x >> 2;
        int full_ctas = full_strips * 4 * gridDim.y;
        int lin = blockIdx.y * gridDim.x + blockIdx.x;
        if (lin < full_ctas) {
            int strip = lin / (4 * gridDim.y);
            int rem = lin - strip * (4 * gridDim.y);
            by = rem >> 2;
            bx = (strip << 2) + (rem & 3);
        } else {
            int rem = lin - full_ctas;
            int w_x = gridDim.x - (full_strips << 2);
            by = rem / w_x;
            bx = (full_strips << 2) + (rem - by * w_x);
        }
    }
    int blk_t0 = bx * 64;
    int blk_row0 = by * 128;
    if (blk_t0 >= B) return;

    int o1 = q_dim;
    int o2 = o1 + kv_dim;
    int o3 = o2 + kv_dim;
    int o4 = o3 + r_dim;
    int o5 = o4 + q_dim;
    if (blk_row0 >= o5) return;

    const uint8_t* W;
    const w_q8_1_blk* Xq;
    float* Y;
    int local_row0, n_out;
    if (blk_row0 < o1) { W = wq; Xq = Xq0; Y = Q; local_row0 = blk_row0; n_out = q_dim; }
    else if (blk_row0 < o2) { W = wk; Xq = Xq1; Y = K; local_row0 = blk_row0 - o1; n_out = kv_dim; }
    else if (blk_row0 < o3) { W = wv; Xq = Xq2; Y = V; local_row0 = blk_row0 - o2; n_out = kv_dim; }
    else if (blk_row0 < o4) { W = wr; Xq = Xq0; Y = R; local_row0 = blk_row0 - o3; n_out = r_dim; }
    else { W = wg; Xq = Xq0; Y = G; local_row0 = blk_row0 - o4; n_out = q_dim; }

    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);

    __shared__ union {
        struct {
            uint4 wq[2][2][128];
            float dw[2][2][128];
            int2 xq[2][2][4][66];
            float xd[2][2][64];
            int32_t xs[2][2][64];
        } kloop;
        float out[32][132];
    } sm;

    int r_loc = (tid & 127) >> 1;
    int kb_load = tid & 1;
    int r_g0 = min(local_row0 + r_loc, n_out - 1);
    int r_g1 = min(local_row0 + r_loc + 64, n_out - 1);
    const uint8_t* wr0 = W + (size_t)r_g0 * rbytes;
    const uint8_t* wr1 = W + (size_t)r_g1 * rbytes;
    const uint4* qr0 = reinterpret_cast<const uint4*>(wr0);
    const uint4* qr1 = reinterpret_cast<const uint4*>(wr1);
    const __half* dr0 = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16);
    const __half* dr1 = reinterpret_cast<const __half*>(wr1 + (size_t)nblk * 16);

    int t_g0 = min(blk_t0 + r_loc, B - 1);
    const w_q8_1_blk* xr0 = Xq + (size_t)t_g0 * nblk;

    int m0 = wm * 32;
    int m1 = m0 + 16;
    int n0 = wn * 32;
    int n1 = n0 + 16;

    float acc00[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc01[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc10[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc11[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint4 pw0 = make_uint4(0, 0, 0, 0), pw1 = make_uint4(0, 0, 0, 0);
    float pd0 = 0.0f, pd1 = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (tid < 128) {
            if (b < nblk) { pw0 = qr0[b]; pd0 = __half2float(dr0[b]); pw1 = qr1[b]; pd1 = __half2float(dr1[b]); }
            else { pw0 = make_uint4(0, 0, 0, 0); pd0 = 0.0f; pw1 = make_uint4(0, 0, 0, 0); pd1 = 0.0f; }
        } else {
            if (b < nblk) { pxb = xr0[b]; } else { pxb.d = 0.0f; pxb.s = 0; }
        }
    };
    auto commit_lds = [&](int buf) {
        if (tid < 128) {
            sm.kloop.wq[buf][kb_load][r_loc] = pw0; sm.kloop.dw[buf][kb_load][r_loc] = pd0;
            sm.kloop.wq[buf][kb_load][r_loc + 64] = pw1; sm.kloop.dw[buf][kb_load][r_loc + 64] = pd1;
        } else {
            sm.kloop.xq[buf][kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
            sm.kloop.xq[buf][kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
            sm.kloop.xq[buf][kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
            sm.kloop.xq[buf][kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
            sm.kloop.xd[buf][kb_load][r_loc] = pxb.d; sm.kloop.xs[buf][kb_load][r_loc] = 8 * pxb.s;
        }
    };

    if (nblk > 0) {
        prefetch_g(0); commit_lds(0);
        __syncthreads();
        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);

#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                uint4 q0 = sm.kloop.wq[cur][kb][m0 + src_a];
                wmma_i4_v a0_lo = {(int32_t)(q0.x & 0x0F0F0F0Fu), (int32_t)(q0.y & 0x0F0F0F0Fu), (int32_t)(q0.z & 0x0F0F0F0Fu), (int32_t)(q0.w & 0x0F0F0F0Fu)};
                wmma_i4_v a0_hi = {(int32_t)((q0.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q0.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q0.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q0.w >> 4) & 0x0F0F0F0Fu)};

                uint4 q1 = sm.kloop.wq[cur][kb][m1 + src_a];
                wmma_i4_v a1_lo = {(int32_t)(q1.x & 0x0F0F0F0Fu), (int32_t)(q1.y & 0x0F0F0F0Fu), (int32_t)(q1.z & 0x0F0F0F0Fu), (int32_t)(q1.w & 0x0F0F0F0Fu)};
                wmma_i4_v a1_hi = {(int32_t)((q1.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q1.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q1.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q1.w >> 4) & 0x0F0F0F0Fu)};

                int2 x0l0 = sm.kloop.xq[cur][kb][0][n0 + col];
                int2 x0l1 = sm.kloop.xq[cur][kb][1][n0 + col];
                int2 x0h0 = sm.kloop.xq[cur][kb][2][n0 + col];
                int2 x0h1 = sm.kloop.xq[cur][kb][3][n0 + col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};

                wmma_i8_v c00 = {0, 0, 0, 0, 0, 0, 0, 0};
                wmma_i8_v c10 = {0, 0, 0, 0, 0, 0, 0, 0};
                c00 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a0_lo, b0_lo, c00);
                c10 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a1_lo, b0_lo, c10);
                c00 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a0_hi, b0_hi, c00);
                c10 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a1_hi, b0_hi, c10);

                float xd0 = sm.kloop.xd[cur][kb][n0 + col];
                int32_t xs0 = sm.kloop.xs[cur][kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw0 = sm.kloop.dw[cur][kb][m0 + half * 8 + i];
                    float dw1 = sm.kloop.dw[cur][kb][m1 + half * 8 + i];
                    acc00[i] = fmaf(dw0 * xd0, (float)(c00[i] - xs0), acc00[i]);
                    acc10[i] = fmaf(dw1 * xd0, (float)(c10[i] - xs0), acc10[i]);
                }

                int2 x1l0 = sm.kloop.xq[cur][kb][0][n1 + col];
                int2 x1l1 = sm.kloop.xq[cur][kb][1][n1 + col];
                int2 x1h0 = sm.kloop.xq[cur][kb][2][n1 + col];
                int2 x1h1 = sm.kloop.xq[cur][kb][3][n1 + col];
                wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};

                wmma_i8_v c01 = {0, 0, 0, 0, 0, 0, 0, 0};
                wmma_i8_v c11 = {0, 0, 0, 0, 0, 0, 0, 0};
                c01 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a0_lo, b1_lo, c01);
                c11 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a1_lo, b1_lo, c11);
                c01 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a0_hi, b1_hi, c01);
                c11 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a1_hi, b1_hi, c11);
#else
                uint4 q0 = sm.kloop.wq[cur][kb][m0 + col];
                uint32_t w00 = half ? q0.z : q0.x;
                uint32_t w01 = half ? q0.w : q0.y;
                wmma_i2_v a0_lo = {(int32_t)(w00 & 0x0F0F0F0Fu), (int32_t)(w01 & 0x0F0F0F0Fu)};
                wmma_i2_v a0_hi = {(int32_t)((w00 >> 4) & 0x0F0F0F0Fu), (int32_t)((w01 >> 4) & 0x0F0F0F0Fu)};

                uint4 q1 = sm.kloop.wq[cur][kb][m1 + col];
                uint32_t w10 = half ? q1.z : q1.x;
                uint32_t w11 = half ? q1.w : q1.y;
                wmma_i2_v a1_lo = {(int32_t)(w10 & 0x0F0F0F0Fu), (int32_t)(w11 & 0x0F0F0F0Fu)};
                wmma_i2_v a1_hi = {(int32_t)((w10 >> 4) & 0x0F0F0F0Fu), (int32_t)((w11 >> 4) & 0x0F0F0F0Fu)};

                int2 x0l = sm.kloop.xq[cur][kb][half][n0 + col];
                int2 x0h = sm.kloop.xq[cur][kb][2 + half][n0 + col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};

                wmma_i8_v c00 = {0, 0, 0, 0, 0, 0, 0, 0};
                wmma_i8_v c10 = {0, 0, 0, 0, 0, 0, 0, 0};
                c00 = rad_wmma_i32_16x16x16_iu8(false, a0_lo, true, b0_lo, c00, false);
                c10 = rad_wmma_i32_16x16x16_iu8(false, a1_lo, true, b0_lo, c10, false);
                c00 = rad_wmma_i32_16x16x16_iu8(false, a0_hi, true, b0_hi, c00, false);
                c10 = rad_wmma_i32_16x16x16_iu8(false, a1_hi, true, b0_hi, c10, false);

                float xd0 = sm.kloop.xd[cur][kb][n0 + col];
                int32_t xs0 = sm.kloop.xs[cur][kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw0 = sm.kloop.dw[cur][kb][m0 + half * 8 + i];
                    float dw1 = sm.kloop.dw[cur][kb][m1 + half * 8 + i];
                    acc00[i] = fmaf(dw0 * xd0, (float)(c00[i] - xs0), acc00[i]);
                    acc10[i] = fmaf(dw1 * xd0, (float)(c10[i] - xs0), acc10[i]);
                }

                int2 x1l = sm.kloop.xq[cur][kb][half][n1 + col];
                int2 x1h = sm.kloop.xq[cur][kb][2 + half][n1 + col];
                wmma_i2_v b1_lo = {x1l.x, x1l.y};
                wmma_i2_v b1_hi = {x1h.x, x1h.y};

                wmma_i8_v c01 = {0, 0, 0, 0, 0, 0, 0, 0};
                wmma_i8_v c11 = {0, 0, 0, 0, 0, 0, 0, 0};
                c01 = rad_wmma_i32_16x16x16_iu8(false, a0_lo, true, b1_lo, c01, false);
                c11 = rad_wmma_i32_16x16x16_iu8(false, a1_lo, true, b1_lo, c11, false);
                c01 = rad_wmma_i32_16x16x16_iu8(false, a0_hi, true, b1_hi, c01, false);
                c11 = rad_wmma_i32_16x16x16_iu8(false, a1_hi, true, b1_hi, c11, false);
#endif

                float xd1 = sm.kloop.xd[cur][kb][n1 + col];
                int32_t xs1 = sm.kloop.xs[cur][kb][n1 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw0 = sm.kloop.dw[cur][kb][m0 + half * 8 + i];
                    float dw1 = sm.kloop.dw[cur][kb][m1 + half * 8 + i];
                    acc01[i] = fmaf(dw0 * xd1, (float)(c01[i] - xs1), acc01[i]);
                    acc11[i] = fmaf(dw1 * xd1, (float)(c11[i] - xs1), acc11[i]);
                }
            }
            if (b0 + 2 < nblk) { commit_lds(nxt); __syncthreads(); }
        }
    }
    __syncthreads();

    int c4 = tid & 31;
    int t_base = tid >> 5;
    int gr = local_row0 + (c4 << 2);
    bool aligned4 = ((n_out & 3) == 0) && (gr + 3 < n_out);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (blk_t0 + p * 32 >= B) break;
        if (wn == p) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sm.out[col][m0 + half * 8 + i] = acc00[i];
                sm.out[col][m1 + half * 8 + i] = acc10[i];
                sm.out[16 + col][m0 + half * 8 + i] = acc01[i];
                sm.out[16 + col][m1 + half * 8 + i] = acc11[i];
            }
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int t_loc = t_base + s * 8;
            int gt = blk_t0 + p * 32 + t_loc;
            if (gt < B) {
                float* yt = Y + (size_t)gt * n_out + gr;
                if (aligned4) {
                    *reinterpret_cast<float4*>(yt) = *reinterpret_cast<const float4*>(&sm.out[t_loc][c4 << 2]);
                } else {
                    for (int j = 0; j < 4; ++j) {
                        if (gr + j < n_out) yt[j] = sm.out[t_loc][(c4 << 2) + j];
                    }
                }
            }
        }
        if (p == 0) __syncthreads();
    }
}


extern "C" __global__ __launch_bounds__(128, 4) void qkvrg_gemm_q4_wmma_k(const uint8_t* __restrict__ wq,
                                                const uint8_t* __restrict__ wk,
                                                const uint8_t* __restrict__ wv,
                                                const uint8_t* __restrict__ wr,
                                                const uint8_t* __restrict__ wg,
                                                const w_q8_1_blk* __restrict__ Xq0,
                                                const w_q8_1_blk* __restrict__ Xq1,
                                                const w_q8_1_blk* __restrict__ Xq2,
                                                float* __restrict__ Q,
                                                float* __restrict__ K,
                                                float* __restrict__ V,
                                                float* __restrict__ R,
                                                float* __restrict__ G,
                                                int k, int q_dim, int kv_dim,
                                                int r_dim, int B) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int blk_row0 = blockIdx.x * 64;
    int blk_t0 = blockIdx.y * 32;
    if (blk_t0 >= B) return;
    bool has1 = (blk_t0 + 16 < B);

    int o1 = q_dim;
    int o2 = o1 + kv_dim;
    int o3 = o2 + kv_dim;
    int o4 = o3 + r_dim;
    int o5 = o4 + q_dim;
    if (blk_row0 >= o5) return;

    const uint8_t* W;
    const w_q8_1_blk* Xq;
    float* Y;
    int local_row0, n_out;
    if (blk_row0 < o1) { W = wq; Xq = Xq0; Y = Q; local_row0 = blk_row0; n_out = q_dim; }
    else if (blk_row0 < o2) { W = wk; Xq = Xq1; Y = K; local_row0 = blk_row0 - o1; n_out = kv_dim; }
    else if (blk_row0 < o3) { W = wv; Xq = Xq2; Y = V; local_row0 = blk_row0 - o2; n_out = kv_dim; }
    else if (blk_row0 < o4) { W = wr; Xq = Xq0; Y = R; local_row0 = blk_row0 - o3; n_out = r_dim; }
    else { W = wg; Xq = Xq0; Y = G; local_row0 = blk_row0 - o4; n_out = q_dim; }

    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);

    __shared__ uint4 sm_wq[4][64];
    __shared__ float sm_dw[4][64];
    __shared__ int2 sm_xq[4][4][34];
    __shared__ float sm_xd[4][32];
    __shared__ int32_t sm_xs[4][32];

    int r_loc = tid >> 2;
    int kb_load = tid & 3;
    int r_g0 = min(local_row0 + r_loc, n_out - 1);
    int r_g1 = min(local_row0 + r_loc + 32, n_out - 1);
    const uint8_t* wr0 = W + (size_t)r_g0 * rbytes;
    const uint8_t* wr1 = W + (size_t)r_g1 * rbytes;
    const uint4* qr0 = reinterpret_cast<const uint4*>(wr0);
    const uint4* qr1 = reinterpret_cast<const uint4*>(wr1);
    const __half* dr0 = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16);
    const __half* dr1 = reinterpret_cast<const __half*>(wr1 + (size_t)nblk * 16);

    int t_g = min(blk_t0 + r_loc, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;

    int m0 = warp * 16;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int b0 = 0; b0 < nblk; b0 += 4) {
        int b = b0 + kb_load;
        if (b < nblk) {
            sm_wq[kb_load][r_loc] = qr0[b];
            sm_dw[kb_load][r_loc] = __half2float(dr0[b]);
            sm_wq[kb_load][r_loc + 32] = qr1[b];
            sm_dw[kb_load][r_loc + 32] = __half2float(dr1[b]);
            const w_q8_1_blk xb = xr[b];
            sm_xq[kb_load][0][r_loc] = make_int2(xb.q[0], xb.q[1]);
            sm_xq[kb_load][1][r_loc] = make_int2(xb.q[2], xb.q[3]);
            sm_xq[kb_load][2][r_loc] = make_int2(xb.q[4], xb.q[5]);
            sm_xq[kb_load][3][r_loc] = make_int2(xb.q[6], xb.q[7]);
            sm_xd[kb_load][r_loc] = xb.d;
            sm_xs[kb_load][r_loc] = 8 * xb.s;
        } else {
            sm_wq[kb_load][r_loc] = make_uint4(0, 0, 0, 0);
            sm_dw[kb_load][r_loc] = 0.0f;
            sm_wq[kb_load][r_loc + 32] = make_uint4(0, 0, 0, 0);
            sm_dw[kb_load][r_loc + 32] = 0.0f;
            sm_xd[kb_load][r_loc] = 0.0f;
            sm_xs[kb_load][r_loc] = 0;
        }
        __syncthreads();

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
#if RAD_ROCM_IS_GFX11
            int src_a = rad_gfx11_src_a(col);
            uint4 q4 = sm_wq[kb][m0 + src_a];
            wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
            wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};

            int2 x0l0 = sm_xq[kb][0][col];
            int2 x0l1 = sm_xq[kb][1][col];
            int2 x0h0 = sm_xq[kb][2][col];
            int2 x0h1 = sm_xq[kb][3][col];
            wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
            wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
            wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
            cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b0_lo, cv0);
            cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b0_hi, cv0);

            wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
            if (has1) {
                int2 x1l0 = sm_xq[kb][0][16 + col];
                int2 x1l1 = sm_xq[kb][1][16 + col];
                int2 x1h0 = sm_xq[kb][2][16 + col];
                int2 x1h1 = sm_xq[kb][3][16 + col];
                wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b1_lo, cv1);
                cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b1_hi, cv1);
            }
#else
            uint4 q4 = sm_wq[kb][m0 + col];
            uint32_t w0 = half ? q4.z : q4.x;
            uint32_t w1 = half ? q4.w : q4.y;
            wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
            wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};

            int2 x0l = sm_xq[kb][half][col];
            int2 x0h = sm_xq[kb][2 + half][col];
            wmma_i2_v b0_lo = {x0l.x, x0l.y};
            wmma_i2_v b0_hi = {x0h.x, x0h.y};
            wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
            cv0 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b0_lo, cv0, false);
            cv0 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b0_hi, cv0, false);

            wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
            if (has1) {
                int2 x1l = sm_xq[kb][half][16 + col];
                int2 x1h = sm_xq[kb][2 + half][16 + col];
                wmma_i2_v b1_lo = {x1l.x, x1l.y};
                wmma_i2_v b1_hi = {x1h.x, x1h.y};
                cv1 = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b1_lo, cv1, false);
                cv1 = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b1_hi, cv1, false);
            }
#endif
            float xd0 = sm_xd[kb][col];
            int32_t xs0 = sm_xs[kb][col];
            float xd1 = has1 ? sm_xd[kb][16 + col] : 0.0f;
            int32_t xs1 = has1 ? sm_xs[kb][16 + col] : 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float dw_i = sm_dw[kb][m0 + half * 8 + i];
                acc0[i] = fmaf(dw_i * xd0, (float)(cv0[i] - xs0), acc0[i]);
                if (has1) acc1[i] = fmaf(dw_i * xd1, (float)(cv1[i] - xs1), acc1[i]);
            }
        }
        __syncthreads();
    }

    if (blk_t0 + col < B) {
        float* yt = Y + (size_t)(blk_t0 + col) * n_out;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = local_row0 + m0 + half * 8 + i;
            if (r < n_out) yt[r] = acc0[i];
        }
    }
    if (has1 && blk_t0 + 16 + col < B) {
        float* yt = Y + (size_t)(blk_t0 + 16 + col) * n_out;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = local_row0 + m0 + half * 8 + i;
            if (r < n_out) yt[r] = acc1[i];
        }
    }
}


extern "C" __global__ void sink_dyn_bf16_wmma_k(const uint16_t* __restrict__ wsink,
                                                const uint16_t* __restrict__ wkdyn,
                                                const uint16_t* __restrict__ wvdyn,
                                                const float* __restrict__ X0,
                                                const float* __restrict__ X1,
                                                const float* __restrict__ X2,
                                                float* __restrict__ S,
                                                float* __restrict__ Kdyn,
                                                float* __restrict__ Vdyn,
                                                int k, int n_head, int dyn_dim, int B) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int part = blockIdx.x;
    int t0 = blockIdx.y * 64;
    if (t0 >= B) return;

    const uint16_t* W;
    const float* X;
    float* Y;
    int n_out, row0;
    if (part == 0) { W = wsink; X = X0; Y = S; n_out = n_head; row0 = 0; }
    else if (part == 1) { W = wsink; X = X0; Y = S; n_out = n_head; row0 = 16; }
    else if (part == 2) { W = wkdyn; X = X1; Y = Kdyn; n_out = dyn_dim; row0 = 0; }
    else if (part == 3) { W = wkdyn; X = X1; Y = Kdyn; n_out = dyn_dim; row0 = 16; }
    else if (part == 4) { W = wvdyn; X = X2; Y = Vdyn; n_out = dyn_dim; row0 = 0; }
    else { W = wvdyn; X = X2; Y = Vdyn; n_out = dyn_dim; row0 = 16; }
    if (row0 >= n_out) return;

    __shared__ _Float16 sm_w[16][40];
    __shared__ _Float16 sm_x[64][40];

    int n_r = min(16, n_out - row0);
    int nt = min(64, B - t0);
    int k4 = k >> 2;

    wmma_f8_v cv = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int tn_base = warp * 16;

    for (int kk = 0; kk < k; kk += 32) {
        if (tid < 128) {
            int r_loc = tid >> 3;
            int k4_loc = (tid & 7) * 4;
            int r_g = row0 + min(r_loc, n_r - 1);
            const uint16_t* wp = W + (size_t)r_g * k + kk + k4_loc;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sm_w[r_loc][k4_loc + j] = (_Float16)w_bf16_f32(wp[j]);
            }
        }
        for (int p = 0; p < 4; ++p) {
            int idx = p * 128 + tid;
            int t_loc = idx >> 3;
            int k4_loc = (idx & 7) * 4;
            int t_g = t0 + min(t_loc, nt - 1);
            float4 xv = *reinterpret_cast<const float4*>(X + (size_t)t_g * k + kk + k4_loc);
            sm_x[t_loc][k4_loc + 0] = (_Float16)xv.x;
            sm_x[t_loc][k4_loc + 1] = (_Float16)xv.y;
            sm_x[t_loc][k4_loc + 2] = (_Float16)xv.z;
            sm_x[t_loc][k4_loc + 3] = (_Float16)xv.w;
        }
        __syncthreads();

#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            int kbase = kb * 16 + half * 8;
            wmma_h8_v av, bv;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                av[j] = sm_w[col][kbase + j];
                bv[j] = sm_x[tn_base + col][kbase + j];
            }
            cv = rad_wmma_f32_16x16x16_f16(av, bv, cv);
        }
        __syncthreads();
    }

    if (tn_base + col < nt) {
        float* yt = Y + (size_t)(t0 + tn_base + col) * n_out;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = row0 + half * 8 + i;
            if (r < n_out) yt[r] = cv[i];
        }
    }
}


extern "C" __global__ void sink_dyn_bf16_smallb_k(const uint16_t* __restrict__ wsink,
                                                  const uint16_t* __restrict__ wkdyn,
                                                  const uint16_t* __restrict__ wvdyn,
                                                  const float* __restrict__ X0,
                                                  const float* __restrict__ X1,
                                                  const float* __restrict__ X2,
                                                  float* __restrict__ S,
                                                  float* __restrict__ Kdyn,
                                                  float* __restrict__ Vdyn,
                                                  int k, int n_head, int dyn_dim, int B) {
    int gid = blockIdx.x;
    int t0 = blockIdx.y * 8;
    int n_t = min(8, B - t0);
    if (n_t <= 0 || gid >= n_head + 2 * dyn_dim) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const uint16_t* W;
    const float* X;
    float* Y;
    int row, n_out;
    if (gid < n_head) { W = wsink; X = X0; Y = S; row = gid; n_out = n_head; }
    else if (gid < n_head + dyn_dim) { W = wkdyn; X = X1; Y = Kdyn; row = gid - n_head; n_out = dyn_dim; }
    else { W = wvdyn; X = X2; Y = Vdyn; row = gid - n_head - dyn_dim; n_out = dyn_dim; }
    const uint2* wrow4 = reinterpret_cast<const uint2*>(W + (size_t)row * k);
    int k4 = k >> 2;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (n_t == 8) {
        const float4* xp0 = reinterpret_cast<const float4*>(X + (size_t)(t0 + 0) * k);
        const float4* xp1 = reinterpret_cast<const float4*>(X + (size_t)(t0 + 1) * k);
        const float4* xp2 = reinterpret_cast<const float4*>(X + (size_t)(t0 + 2) * k);
        const float4* xp3 = reinterpret_cast<const float4*>(X + (size_t)(t0 + 3) * k);
        const float4* xp4 = reinterpret_cast<const float4*>(X + (size_t)(t0 + 4) * k);
        const float4* xp5 = reinterpret_cast<const float4*>(X + (size_t)(t0 + 5) * k);
        const float4* xp6 = reinterpret_cast<const float4*>(X + (size_t)(t0 + 6) * k);
        const float4* xp7 = reinterpret_cast<const float4*>(X + (size_t)(t0 + 7) * k);
        for (int j = tid; j < k4; j += 256) {
            uint2 w2 = wrow4[j];
            float w0 = w_bf16_f32((uint16_t)(w2.x & 0xFFFFu));
            float w1 = w_bf16_f32((uint16_t)(w2.x >> 16));
            float w2f = w_bf16_f32((uint16_t)(w2.y & 0xFFFFu));
            float w3 = w_bf16_f32((uint16_t)(w2.y >> 16));
            float4 v0 = xp0[j]; acc[0] = fmaf(w0, v0.x, fmaf(w1, v0.y, fmaf(w2f, v0.z, fmaf(w3, v0.w, acc[0]))));
            float4 v1 = xp1[j]; acc[1] = fmaf(w0, v1.x, fmaf(w1, v1.y, fmaf(w2f, v1.z, fmaf(w3, v1.w, acc[1]))));
            float4 v2 = xp2[j]; acc[2] = fmaf(w0, v2.x, fmaf(w1, v2.y, fmaf(w2f, v2.z, fmaf(w3, v2.w, acc[2]))));
            float4 v3 = xp3[j]; acc[3] = fmaf(w0, v3.x, fmaf(w1, v3.y, fmaf(w2f, v3.z, fmaf(w3, v3.w, acc[3]))));
            float4 v4 = xp4[j]; acc[4] = fmaf(w0, v4.x, fmaf(w1, v4.y, fmaf(w2f, v4.z, fmaf(w3, v4.w, acc[4]))));
            float4 v5 = xp5[j]; acc[5] = fmaf(w0, v5.x, fmaf(w1, v5.y, fmaf(w2f, v5.z, fmaf(w3, v5.w, acc[5]))));
            float4 v6 = xp6[j]; acc[6] = fmaf(w0, v6.x, fmaf(w1, v6.y, fmaf(w2f, v6.z, fmaf(w3, v6.w, acc[6]))));
            float4 v7 = xp7[j]; acc[7] = fmaf(w0, v7.x, fmaf(w1, v7.y, fmaf(w2f, v7.z, fmaf(w3, v7.w, acc[7]))));
        }
    } else {
        for (int j = tid; j < k4; j += 256) {
            uint2 w2 = wrow4[j];
            float w0 = w_bf16_f32((uint16_t)(w2.x & 0xFFFFu));
            float w1 = w_bf16_f32((uint16_t)(w2.x >> 16));
            float w2f = w_bf16_f32((uint16_t)(w2.y & 0xFFFFu));
            float w3 = w_bf16_f32((uint16_t)(w2.y >> 16));
            for (int m = 0; m < n_t; ++m) {
                float4 v = reinterpret_cast<const float4*>(X + (size_t)(t0 + m) * k)[j];
                acc[m] = fmaf(w0, v.x, fmaf(w1, v.y, fmaf(w2f, v.z, fmaf(w3, v.w, acc[m]))));
            }
        }
    }
    __shared__ float sm[8][8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < n_t) {
            float v = w_warp_sum32(acc[m]);
            if (lane == 0) sm[m][wid] = v;
        }
    }
    __syncthreads();
    if (tid < n_t) {
        float tot = sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3] + sm[tid][4] + sm[tid][5] + sm[tid][6] + sm[tid][7];
        Y[(size_t)(t0 + tid) * n_out + row] = tot;
    }
}


extern "C" __global__ void sink_dyn_bf16_k(const uint16_t* __restrict__ wsink,
                                           const uint16_t* __restrict__ wkdyn,
                                           const uint16_t* __restrict__ wvdyn,
                                           const float* __restrict__ X0,
                                           const float* __restrict__ X1,
                                           const float* __restrict__ X2,
                                           float* __restrict__ S,
                                           float* __restrict__ Kdyn,
                                           float* __restrict__ Vdyn,
                                           int k, int n_head, int dyn_dim, int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = blockIdx.x * 4 + warp;
    int t0 = blockIdx.y * 8;
    int n_t = min(8, B - t0);
    if (n_t <= 0 || gid >= n_head + 2 * dyn_dim) return;
    const uint16_t* W;
    const float* X;
    float* Y;
    int row, n_out;
    if (gid < n_head) { W = wsink; X = X0; Y = S; row = gid; n_out = n_head; }
    else if (gid < n_head + dyn_dim) { W = wkdyn; X = X1; Y = Kdyn; row = gid - n_head; n_out = dyn_dim; }
    else { W = wvdyn; X = X2; Y = Vdyn; row = gid - n_head - dyn_dim; n_out = dyn_dim; }
    const uint16_t* wrow = W + (size_t)row * k;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = lane; j < k; j += 32) {
        float wv = w_bf16_f32(wrow[j]);
        for (int m = 0; m < n_t; ++m) {
            acc[m] = fmaf(wv, X[(size_t)(t0 + m) * k + j], acc[m]);
        }
    }
    for (int m = 0; m < n_t; ++m) {
        float v = w_warp_sum32(acc[m]);
        if (lane == 0) Y[(size_t)(t0 + m) * n_out + row] = v;
    }
}


extern "C" __global__ void moe_gu_q4_0_wmma_k(const uint8_t* __restrict__ W,
                                              const float* __restrict__ scales,
                                              const w_q8_1_blk* __restrict__ Xq,
                                              const int* __restrict__ exp_counts,
                                              const int* __restrict__ exp_offsets,
                                              const int* __restrict__ tok_sorted,
                                              const int* __restrict__ slot_sorted,
                                              float* __restrict__ act_out,
                                              int n_ff, int k, int n_used,
                                              float beta, float lb) {
    int exp_id = exp_counts[128 + blockIdx.y];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    if (cnt == 0) return;
    int off0 = exp_offsets[exp_id];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int blk_row0 = blockIdx.x * 64;
    if (blk_row0 >= n_ff) return;

    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    size_t exp_bytes = (size_t)(2 * n_ff) * rbytes;

    __shared__ uint4 sm_wg[4][64];
    __shared__ uint4 sm_wu[4][64];
    __shared__ float sm_dg[4][64];
    __shared__ float sm_du[4][64];
    __shared__ int2 sm_xq[4][4][66];
    __shared__ float sm_xd[4][64];
    __shared__ int32_t sm_xs[4][64];

    int r_loc = tid >> 2;
    int kb_load = tid & 3;
    int r_g = min(blk_row0 + r_loc, n_ff - 1);
    const uint8_t* wg_p = W + (size_t)exp_id * exp_bytes + (size_t)r_g * rbytes;
    const uint8_t* wu_p = W + (size_t)exp_id * exp_bytes + (size_t)(n_ff + r_g) * rbytes;
    const uint4* qg_r = reinterpret_cast<const uint4*>(wg_p);
    const __half* dg_r = reinterpret_cast<const __half*>(wg_p + (size_t)nblk * 16);
    const uint4* qu_r = reinterpret_cast<const uint4*>(wu_p);
    const __half* du_r = reinterpret_cast<const __half*>(wu_p + (size_t)nblk * 16);
    float sc = scales ? scales[exp_id] : 1.0f;

    int m0 = wm * 16;
    int n0 = wn * 32;
    int n1 = n0 + 16;

    int z_id = blockIdx.z;
    int z_n = gridDim.z;
    for (int t0 = z_id * 64; t0 < cnt; t0 += z_n * 64) {
        int nt = min(64, cnt - t0);
        int idx_l = off0 + t0 + min(r_loc, nt - 1);
        const w_q8_1_blk* xr = Xq + (size_t)tok_sorted[idx_l] * nblk;

        float ag0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float au0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float ag1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float au1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int b0 = 0; b0 < nblk; b0 += 4) {
            int b = b0 + kb_load;
            if (b < nblk) {
                sm_wg[kb_load][r_loc] = qg_r[b];
                sm_dg[kb_load][r_loc] = __half2float(dg_r[b]);
                sm_wu[kb_load][r_loc] = qu_r[b];
                sm_du[kb_load][r_loc] = __half2float(du_r[b]);
                const w_q8_1_blk xb = xr[b];
                sm_xq[kb_load][0][r_loc] = make_int2(xb.q[0], xb.q[1]);
                sm_xq[kb_load][1][r_loc] = make_int2(xb.q[2], xb.q[3]);
                sm_xq[kb_load][2][r_loc] = make_int2(xb.q[4], xb.q[5]);
                sm_xq[kb_load][3][r_loc] = make_int2(xb.q[6], xb.q[7]);
                sm_xd[kb_load][r_loc] = xb.d;
                sm_xs[kb_load][r_loc] = 8 * xb.s;
            } else {
                sm_wg[kb_load][r_loc] = make_uint4(0, 0, 0, 0);
                sm_dg[kb_load][r_loc] = 0.0f;
                sm_wu[kb_load][r_loc] = make_uint4(0, 0, 0, 0);
                sm_du[kb_load][r_loc] = 0.0f;
                sm_xd[kb_load][r_loc] = 0.0f;
                sm_xs[kb_load][r_loc] = 0;
            }
            __syncthreads();

#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                uint4 qg = sm_wg[kb][m0 + col];
                uint32_t g0 = half ? qg.z : qg.x;
                uint32_t g1 = half ? qg.w : qg.y;
                wmma_i2_v ag_lo = {(int32_t)(g0 & 0x0F0F0F0Fu), (int32_t)(g1 & 0x0F0F0F0Fu)};
                wmma_i2_v ag_hi = {(int32_t)((g0 >> 4) & 0x0F0F0F0Fu), (int32_t)((g1 >> 4) & 0x0F0F0F0Fu)};

                uint4 qu = sm_wu[kb][m0 + col];
                uint32_t u0 = half ? qu.z : qu.x;
                uint32_t u1 = half ? qu.w : qu.y;
                wmma_i2_v au_lo = {(int32_t)(u0 & 0x0F0F0F0Fu), (int32_t)(u1 & 0x0F0F0F0Fu)};
                wmma_i2_v au_hi = {(int32_t)((u0 >> 4) & 0x0F0F0F0Fu), (int32_t)((u1 >> 4) & 0x0F0F0F0Fu)};

                int2 x0l = sm_xq[kb][half][n0 + col];
                int2 x0h = sm_xq[kb][2 + half][n0 + col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};

                int2 x1l = sm_xq[kb][half][n1 + col];
                int2 x1h = sm_xq[kb][2 + half][n1 + col];
                wmma_i2_v b1_lo = {x1l.x, x1l.y};
                wmma_i2_v b1_hi = {x1h.x, x1h.y};

                wmma_i8_v cg0 = {0, 0, 0, 0, 0, 0, 0, 0};
                wmma_i8_v cu0 = {0, 0, 0, 0, 0, 0, 0, 0};
                wmma_i8_v cg1 = {0, 0, 0, 0, 0, 0, 0, 0};
                wmma_i8_v cu1 = {0, 0, 0, 0, 0, 0, 0, 0};
                cg0 = rad_wmma_i32_16x16x16_iu8(false, ag_lo, true, b0_lo, cg0, false);
                cg0 = rad_wmma_i32_16x16x16_iu8(false, ag_hi, true, b0_hi, cg0, false);
                cu0 = rad_wmma_i32_16x16x16_iu8(false, au_lo, true, b0_lo, cu0, false);
                cu0 = rad_wmma_i32_16x16x16_iu8(false, au_hi, true, b0_hi, cu0, false);
                cg1 = rad_wmma_i32_16x16x16_iu8(false, ag_lo, true, b1_lo, cg1, false);
                cg1 = rad_wmma_i32_16x16x16_iu8(false, ag_hi, true, b1_hi, cg1, false);
                cu1 = rad_wmma_i32_16x16x16_iu8(false, au_lo, true, b1_lo, cu1, false);
                cu1 = rad_wmma_i32_16x16x16_iu8(false, au_hi, true, b1_hi, cu1, false);

                float xd0 = sm_xd[kb][n0 + col];
                int32_t xs0 = sm_xs[kb][n0 + col];
                float xd1 = sm_xd[kb][n1 + col];
                int32_t xs1 = sm_xs[kb][n1 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dgi = sm_dg[kb][m0 + half * 8 + i];
                    float dui = sm_du[kb][m0 + half * 8 + i];
                    ag0[i] = fmaf(dgi * xd0, (float)(cg0[i] - xs0), ag0[i]);
                    au0[i] = fmaf(dui * xd0, (float)(cu0[i] - xs0), au0[i]);
                    ag1[i] = fmaf(dgi * xd1, (float)(cg1[i] - xs1), ag1[i]);
                    au1[i] = fmaf(dui * xd1, (float)(cu1[i] - xs1), au1[i]);
                }
            }
            __syncthreads();
        }
        float inv_beta = 1.0f / beta;
        float inv_lb = (lb > 0.0f) ? (1.0f / lb) : 0.0f;
        if (n0 + col < nt) {
            int idx0 = off0 + t0 + n0 + col;
            float* dst = act_out + ((size_t)tok_sorted[idx0] * n_used + slot_sorted[idx0]) * n_ff;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n_ff) {
                    float g = ag0[i] * sc;
                    float u = au0[i] * sc;
                    float sg = 1.0f / (1.0f + exp2f(-g * LOG2E));
                    float act = beta * tanhf(g * inv_beta) * sg;
                    float up = (lb > 0.0f) ? (lb * tanhf(u * inv_lb)) : u;
                    dst[r] = act * up;
                }
            }
        }
        if (n1 + col < nt) {
            int idx1 = off0 + t0 + n1 + col;
            float* dst = act_out + ((size_t)tok_sorted[idx1] * n_used + slot_sorted[idx1]) * n_ff;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n_ff) {
                    float g = ag1[i] * sc;
                    float u = au1[i] * sc;
                    float sg = 1.0f / (1.0f + exp2f(-g * LOG2E));
                    float act = beta * tanhf(g * inv_beta) * sg;
                    float up = (lb > 0.0f) ? (lb * tanhf(u * inv_lb)) : u;
                    dst[r] = act * up;
                }
            }
        }
    }
}


extern "C" __global__ void moe_gu_q4_0_wmma_q8_k(const uint8_t* __restrict__ W,
                                                 const float* __restrict__ scales,
                                                 const w_q8_1_blk* __restrict__ Xq,
                                                 const int* __restrict__ exp_counts,
                                                 const int* __restrict__ exp_offsets,
                                                 const int* __restrict__ tok_sorted,
                                                 const int* __restrict__ slot_sorted,
                                                 w_q8_1_blk* __restrict__ act_q,
                                                 int n_ff, int k, int n_used,
                                                 float beta, float lb) {
    int exp_id = exp_counts[128 + blockIdx.y];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    if (cnt == 0) return;
    int off0 = exp_offsets[exp_id];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int blk_row0 = blockIdx.x * 64;
    if (blk_row0 >= n_ff) return;

    int nblk = k >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    size_t exp_bytes = (size_t)(2 * n_ff) * rbytes;

    __shared__ union {
        struct {
            uint4 wg[2][2][64];
            uint4 wu[2][2][64];
            float dg[2][2][64];
            float du[2][2][64];
            int2 xq[2][2][4][66];
            float xd[2][2][64];
            int32_t xs[2][2][64];
        } t;
        float act[64][65];
    } sm;

    int r_loc = (tid & 127) >> 1;
    int kb_load = tid & 1;
    int r_g = min(blk_row0 + r_loc, n_ff - 1);
    const uint8_t* wg_p = W + (size_t)exp_id * exp_bytes + (size_t)r_g * rbytes;
    const uint8_t* wu_p = W + (size_t)exp_id * exp_bytes + (size_t)(n_ff + r_g) * rbytes;
    const uint4* qg_r = reinterpret_cast<const uint4*>(wg_p);
    const __half* dg_r = reinterpret_cast<const __half*>(wg_p + (size_t)nblk * 16);
    const uint4* qu_r = reinterpret_cast<const uint4*>(wu_p);
    const __half* du_r = reinterpret_cast<const __half*>(wu_p + (size_t)nblk * 16);
    float sc = scales ? scales[exp_id] : 1.0f;

    int m0 = wm * 16;
    int n0 = wn * 32;
    int n1 = n0 + 16;
    int qblk_per_slot = n_ff >> 5;
    int blk_base = blk_row0 >> 5;

    int z_id = blockIdx.z;
    int z_n = gridDim.z;
    for (int t0 = z_id * 64; t0 < cnt; t0 += z_n * 64) {
        int nt = min(64, cnt - t0);
        int idx_l = off0 + t0 + min(r_loc, nt - 1);
        const w_q8_1_blk* xr = Xq + (size_t)tok_sorted[idx_l] * nblk;

        float ag0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float au0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float ag1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float au1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        uint4 pwg = make_uint4(0, 0, 0, 0), pwu = make_uint4(0, 0, 0, 0);
        float pdg = 0.0f, pdu = 0.0f;
        w_q8_1_blk pxb = {};
        auto prefetch_g = [&](int b0) {
            int b = b0 + kb_load;
            if (tid < 128) {
                if (b < nblk) { pwg = qg_r[b]; pdg = __half2float(dg_r[b]); pwu = qu_r[b]; pdu = __half2float(du_r[b]); }
                else { pwg = make_uint4(0, 0, 0, 0); pdg = 0.0f; pwu = make_uint4(0, 0, 0, 0); pdu = 0.0f; }
            } else {
                if (b < nblk) { pxb = xr[b]; } else { pxb.d = 0.0f; pxb.s = 0; }
            }
        };
        auto commit_lds = [&](int buf) {
            if (tid < 128) {
                sm.t.wg[buf][kb_load][r_loc] = pwg; sm.t.dg[buf][kb_load][r_loc] = pdg;
                sm.t.wu[buf][kb_load][r_loc] = pwu; sm.t.du[buf][kb_load][r_loc] = pdu;
            } else {
                sm.t.xq[buf][kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
                sm.t.xq[buf][kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
                sm.t.xq[buf][kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
                sm.t.xq[buf][kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
                sm.t.xd[buf][kb_load][r_loc] = pxb.d; sm.t.xs[buf][kb_load][r_loc] = 8 * pxb.s;
            }
        };

        if (nblk > 0) {
            prefetch_g(0); commit_lds(0);
            __syncthreads();
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
                int cur = step & 1;
                int nxt = cur ^ 1;
                if (b0 + 2 < nblk) prefetch_g(b0 + 2);

#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    if (n0 < nt) {
                        uint4 qg = sm.t.wg[cur][kb][m0 + col];
                        uint32_t g0 = half ? qg.z : qg.x;
                        uint32_t g1 = half ? qg.w : qg.y;
                        wmma_i2_v ag_lo = {(int32_t)(g0 & 0x0F0F0F0Fu), (int32_t)(g1 & 0x0F0F0F0Fu)};
                        wmma_i2_v ag_hi = {(int32_t)((g0 >> 4) & 0x0F0F0F0Fu), (int32_t)((g1 >> 4) & 0x0F0F0F0Fu)};

                        uint4 qu = sm.t.wu[cur][kb][m0 + col];
                        uint32_t u0 = half ? qu.z : qu.x;
                        uint32_t u1 = half ? qu.w : qu.y;
                        wmma_i2_v au_lo = {(int32_t)(u0 & 0x0F0F0F0Fu), (int32_t)(u1 & 0x0F0F0F0Fu)};
                        wmma_i2_v au_hi = {(int32_t)((u0 >> 4) & 0x0F0F0F0Fu), (int32_t)((u1 >> 4) & 0x0F0F0F0Fu)};

                        int2 x0l = sm.t.xq[cur][kb][half][n0 + col];
                        int2 x0h = sm.t.xq[cur][kb][2 + half][n0 + col];
                        wmma_i2_v b0_lo = {x0l.x, x0l.y};
                        wmma_i2_v b0_hi = {x0h.x, x0h.y};

                        wmma_i8_v cg0 = {0, 0, 0, 0, 0, 0, 0, 0};
                        wmma_i8_v cu0 = {0, 0, 0, 0, 0, 0, 0, 0};
                        if (n1 < nt) {
                            int2 x1l = sm.t.xq[cur][kb][half][n1 + col];
                            int2 x1h = sm.t.xq[cur][kb][2 + half][n1 + col];
                            wmma_i2_v b1_lo = {x1l.x, x1l.y};
                            wmma_i2_v b1_hi = {x1h.x, x1h.y};

                            wmma_i8_v cg1 = {0, 0, 0, 0, 0, 0, 0, 0};
                            wmma_i8_v cu1 = {0, 0, 0, 0, 0, 0, 0, 0};
                            cg0 = rad_wmma_i32_16x16x16_iu8(false, ag_lo, true, b0_lo, cg0, false);
                            cg0 = rad_wmma_i32_16x16x16_iu8(false, ag_hi, true, b0_hi, cg0, false);
                            cu0 = rad_wmma_i32_16x16x16_iu8(false, au_lo, true, b0_lo, cu0, false);
                            cu0 = rad_wmma_i32_16x16x16_iu8(false, au_hi, true, b0_hi, cu0, false);
                            cg1 = rad_wmma_i32_16x16x16_iu8(false, ag_lo, true, b1_lo, cg1, false);
                            cg1 = rad_wmma_i32_16x16x16_iu8(false, ag_hi, true, b1_hi, cg1, false);
                            cu1 = rad_wmma_i32_16x16x16_iu8(false, au_lo, true, b1_lo, cu1, false);
                            cu1 = rad_wmma_i32_16x16x16_iu8(false, au_hi, true, b1_hi, cu1, false);

                            float xd0 = sm.t.xd[cur][kb][n0 + col];
                            int32_t xs0 = sm.t.xs[cur][kb][n0 + col];
                            float xd1 = sm.t.xd[cur][kb][n1 + col];
                            int32_t xs1 = sm.t.xs[cur][kb][n1 + col];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                float dgi = sm.t.dg[cur][kb][m0 + half * 8 + i];
                                float dui = sm.t.du[cur][kb][m0 + half * 8 + i];
                                ag0[i] = fmaf(dgi * xd0, (float)(cg0[i] - xs0), ag0[i]);
                                au0[i] = fmaf(dui * xd0, (float)(cu0[i] - xs0), au0[i]);
                                ag1[i] = fmaf(dgi * xd1, (float)(cg1[i] - xs1), ag1[i]);
                                au1[i] = fmaf(dui * xd1, (float)(cu1[i] - xs1), au1[i]);
                            }
                        } else {
                            cg0 = rad_wmma_i32_16x16x16_iu8(false, ag_lo, true, b0_lo, cg0, false);
                            cg0 = rad_wmma_i32_16x16x16_iu8(false, ag_hi, true, b0_hi, cg0, false);
                            cu0 = rad_wmma_i32_16x16x16_iu8(false, au_lo, true, b0_lo, cu0, false);
                            cu0 = rad_wmma_i32_16x16x16_iu8(false, au_hi, true, b0_hi, cu0, false);

                            float xd0 = sm.t.xd[cur][kb][n0 + col];
                            int32_t xs0 = sm.t.xs[cur][kb][n0 + col];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                float dgi = sm.t.dg[cur][kb][m0 + half * 8 + i];
                                float dui = sm.t.du[cur][kb][m0 + half * 8 + i];
                                ag0[i] = fmaf(dgi * xd0, (float)(cg0[i] - xs0), ag0[i]);
                                au0[i] = fmaf(dui * xd0, (float)(cu0[i] - xs0), au0[i]);
                            }
                        }
                    }
                }
                if (b0 + 2 < nblk) { commit_lds(nxt); __syncthreads(); }
            }
        }
        __syncthreads();
        constexpr float kLog2e = 1.4426950408889634f;
        float inv_beta = 1.0f / beta;
        float inv_lb = (lb > 0.0f) ? (1.0f / lb) : 0.0f;
        if (n0 + col < nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lr = m0 + half * 8 + i;
                int r = blk_row0 + lr;
                float v = 0.0f;
                if (r < n_ff) {
                    float g = ag0[i] * sc;
                    float u = au0[i] * sc;
                    float sg = 1.0f / (1.0f + exp2f(-g * kLog2e));
                    float act = beta * tanhf(g * inv_beta) * sg;
                    float up = (lb > 0.0f) ? (lb * tanhf(u * inv_lb)) : u;
                    v = act * up;
                }
                sm.act[n0 + col][lr] = v;
            }
        }
        if (n1 + col < nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int lr = m0 + half * 8 + i;
                int r = blk_row0 + lr;
                float v = 0.0f;
                if (r < n_ff) {
                    float g = ag1[i] * sc;
                    float u = au1[i] * sc;
                    float sg = 1.0f / (1.0f + exp2f(-g * kLog2e));
                    float act = beta * tanhf(g * inv_beta) * sg;
                    float up = (lb > 0.0f) ? (lb * tanhf(u * inv_lb)) : u;
                    v = act * up;
                }
                sm.act[n1 + col][lr] = v;
            }
        }
        __syncthreads();
        for (int idx = warp; idx < nt * 2; idx += 8) {
            int tk = idx >> 1;
            int blk = idx & 1;
            if (blk_base + blk < qblk_per_slot) {
                float v = sm.act[tk][blk * 32 + lane];
                float amax = __shfl(w_fmax32_top(fabsf(v)), 0, 32);
                float d = amax / 127.0f;
                float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int qi = __float2int_rn(v * inv);
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                int32_t qsum = w_isum32_top(qi);
                int q1 = __shfl_down(qi, 1, 32);
                int q2 = __shfl_down(qi, 2, 32);
                int q3 = __shfl_down(qi, 3, 32);
                int t_idx = off0 + t0 + tk;
                w_q8_1_blk* dst = act_q + ((size_t)tok_sorted[t_idx] * n_used + slot_sorted[t_idx]) * qblk_per_slot + blk_base + blk;
                if (lane == 0) {
                    dst->d = d;
                    dst->s = qsum;
                }
                if ((lane & 3) == 0) {
                    dst->q[lane >> 2] = w_p4i8_top((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
                }
            }
        }
        __syncthreads();
    }
}


extern "C" __global__ void moe_dn_q4_0_wmma_k(const uint8_t* __restrict__ W,
                                              const w_q8_1_blk* __restrict__ act_q,
                                              const int* __restrict__ exp_counts,
                                              const int* __restrict__ exp_offsets,
                                              const int* __restrict__ tok_sorted,
                                              const int* __restrict__ slot_sorted,
                                              const float* __restrict__ wt_sorted,
                                              __half* __restrict__ y_out,
                                              int n_embd, int n_ff, int n_used) {
    int exp_id = exp_counts[128 + blockIdx.y];
    if (exp_id < 0) return;
    int cnt = exp_counts[exp_id];
    if (cnt == 0) return;
    int off0 = exp_offsets[exp_id];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int blk_row0 = blockIdx.x * 128;
    if (blk_row0 >= n_embd) return;

    int nblk = n_ff >> 5;
    size_t rbytes = w_q4_soa_row_bytes(nblk);
    size_t exp_bytes = (size_t)n_embd * rbytes;

    __shared__ union {
        struct {
            uint4 wq[2][2][128];
            float dw[2][2][128];
            int2 aq[2][2][4][66];
            float ad[2][2][64];
            int32_t as[2][2][64];
        } kloop;
        __half out[32][136];
    } sm;

    int r_loc = (tid & 127) >> 1;
    int kb_load = tid & 1;
    int r_g0 = min(blk_row0 + r_loc, n_embd - 1);
    int r_g1 = min(blk_row0 + r_loc + 64, n_embd - 1);
    const uint8_t* wr0 = W + (size_t)exp_id * exp_bytes + (size_t)r_g0 * rbytes;
    const uint8_t* wr1 = W + (size_t)exp_id * exp_bytes + (size_t)r_g1 * rbytes;
    const uint4* qr0 = reinterpret_cast<const uint4*>(wr0);
    const uint4* qr1 = reinterpret_cast<const uint4*>(wr1);
    const __half* dr0 = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16);
    const __half* dr1 = reinterpret_cast<const __half*>(wr1 + (size_t)nblk * 16);

    int m0 = wm * 32;
    int m1 = m0 + 16;
    int n0 = wn * 32;
    int n1 = n0 + 16;

    int c8 = tid & 15;
    int t_base = tid >> 4;
    int gr = blk_row0 + (c8 << 3);
    bool aligned8 = ((n_embd & 7) == 0) && (gr + 7 < n_embd);

    int z_id = blockIdx.z;
    int z_n = gridDim.z;
    for (int t0 = z_id * 64; t0 < cnt; t0 += z_n * 64) {
        int nt = min(64, cnt - t0);
        int idx_l0 = off0 + t0 + min(r_loc, nt - 1);
        const w_q8_1_blk* ar0 = act_q + ((size_t)tok_sorted[idx_l0] * n_used + slot_sorted[idx_l0]) * nblk;

        float acc00[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc01[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc10[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc11[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        uint4 pw0 = make_uint4(0, 0, 0, 0), pw1 = make_uint4(0, 0, 0, 0);
        float pd0 = 0.0f, pd1 = 0.0f;
        w_q8_1_blk pab = {};
        auto prefetch_g = [&](int b0) {
            int b = b0 + kb_load;
            if (tid < 128) {
                if (b < nblk) { pw0 = qr0[b]; pd0 = __half2float(dr0[b]); pw1 = qr1[b]; pd1 = __half2float(dr1[b]); }
                else { pw0 = make_uint4(0, 0, 0, 0); pd0 = 0.0f; pw1 = make_uint4(0, 0, 0, 0); pd1 = 0.0f; }
            } else {
                if (b < nblk) { pab = ar0[b]; } else { pab.d = 0.0f; pab.s = 0; }
            }
        };
        auto commit_lds = [&](int buf) {
            if (tid < 128) {
                sm.kloop.wq[buf][kb_load][r_loc] = pw0; sm.kloop.dw[buf][kb_load][r_loc] = pd0;
                sm.kloop.wq[buf][kb_load][r_loc + 64] = pw1; sm.kloop.dw[buf][kb_load][r_loc + 64] = pd1;
            } else {
                sm.kloop.aq[buf][kb_load][0][r_loc] = make_int2(pab.q[0], pab.q[1]);
                sm.kloop.aq[buf][kb_load][1][r_loc] = make_int2(pab.q[2], pab.q[3]);
                sm.kloop.aq[buf][kb_load][2][r_loc] = make_int2(pab.q[4], pab.q[5]);
                sm.kloop.aq[buf][kb_load][3][r_loc] = make_int2(pab.q[6], pab.q[7]);
                sm.kloop.ad[buf][kb_load][r_loc] = pab.d; sm.kloop.as[buf][kb_load][r_loc] = 8 * pab.s;
            }
        };

        if (nblk > 0) {
            prefetch_g(0); commit_lds(0);
            __syncthreads();
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
                int cur = step & 1;
                int nxt = cur ^ 1;
                if (b0 + 2 < nblk) prefetch_g(b0 + 2);

#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    uint4 q0 = sm.kloop.wq[cur][kb][m0 + col];
                    uint32_t w00 = half ? q0.z : q0.x;
                    uint32_t w01 = half ? q0.w : q0.y;
                    wmma_i2_v a0_lo = {(int32_t)(w00 & 0x0F0F0F0Fu), (int32_t)(w01 & 0x0F0F0F0Fu)};
                    wmma_i2_v a0_hi = {(int32_t)((w00 >> 4) & 0x0F0F0F0Fu), (int32_t)((w01 >> 4) & 0x0F0F0F0Fu)};

                    uint4 q1 = sm.kloop.wq[cur][kb][m1 + col];
                    uint32_t w10 = half ? q1.z : q1.x;
                    uint32_t w11 = half ? q1.w : q1.y;
                    wmma_i2_v a1_lo = {(int32_t)(w10 & 0x0F0F0F0Fu), (int32_t)(w11 & 0x0F0F0F0Fu)};
                    wmma_i2_v a1_hi = {(int32_t)((w10 >> 4) & 0x0F0F0F0Fu), (int32_t)((w11 >> 4) & 0x0F0F0F0Fu)};

                    int2 x0l = sm.kloop.aq[cur][kb][half][n0 + col];
                    int2 x0h = sm.kloop.aq[cur][kb][2 + half][n0 + col];
                    wmma_i2_v b0_lo = {x0l.x, x0l.y};
                    wmma_i2_v b0_hi = {x0h.x, x0h.y};

                    int2 x1l = sm.kloop.aq[cur][kb][half][n1 + col];
                    int2 x1h = sm.kloop.aq[cur][kb][2 + half][n1 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};

                    wmma_i8_v c00 = {0, 0, 0, 0, 0, 0, 0, 0};
                    wmma_i8_v c01 = {0, 0, 0, 0, 0, 0, 0, 0};
                    wmma_i8_v c10 = {0, 0, 0, 0, 0, 0, 0, 0};
                    wmma_i8_v c11 = {0, 0, 0, 0, 0, 0, 0, 0};
                    c00 = rad_wmma_i32_16x16x16_iu8(false, a0_lo, true, b0_lo, c00, false);
                    c00 = rad_wmma_i32_16x16x16_iu8(false, a0_hi, true, b0_hi, c00, false);
                    c01 = rad_wmma_i32_16x16x16_iu8(false, a0_lo, true, b1_lo, c01, false);
                    c01 = rad_wmma_i32_16x16x16_iu8(false, a0_hi, true, b1_hi, c01, false);
                    c10 = rad_wmma_i32_16x16x16_iu8(false, a1_lo, true, b0_lo, c10, false);
                    c10 = rad_wmma_i32_16x16x16_iu8(false, a1_hi, true, b0_hi, c10, false);
                    c11 = rad_wmma_i32_16x16x16_iu8(false, a1_lo, true, b1_lo, c11, false);
                    c11 = rad_wmma_i32_16x16x16_iu8(false, a1_hi, true, b1_hi, c11, false);

                    float ad0 = sm.kloop.ad[cur][kb][n0 + col];
                    int32_t as0 = sm.kloop.as[cur][kb][n0 + col];
                    float ad1 = sm.kloop.ad[cur][kb][n1 + col];
                    int32_t as1 = sm.kloop.as[cur][kb][n1 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw0 = sm.kloop.dw[cur][kb][m0 + half * 8 + i];
                        float dw1 = sm.kloop.dw[cur][kb][m1 + half * 8 + i];
                        acc00[i] = fmaf(dw0 * ad0, (float)(c00[i] - as0), acc00[i]);
                        acc01[i] = fmaf(dw0 * ad1, (float)(c01[i] - as1), acc01[i]);
                        acc10[i] = fmaf(dw1 * ad0, (float)(c10[i] - as0), acc10[i]);
                        acc11[i] = fmaf(dw1 * ad1, (float)(c11[i] - as1), acc11[i]);
                    }
                }
                if (b0 + 2 < nblk) { commit_lds(nxt); __syncthreads(); }
            }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (p * 32 >= nt) break;
            if (wn == p) {
                float wt0 = (n0 + col < nt) ? wt_sorted[off0 + t0 + n0 + col] : 0.f;
                float wt1 = (n1 + col < nt) ? wt_sorted[off0 + t0 + n1 + col] : 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sm.out[col][m0 + half * 8 + i] = __float2half(acc00[i] * wt0);
                    sm.out[col][m1 + half * 8 + i] = __float2half(acc10[i] * wt0);
                    sm.out[16 + col][m0 + half * 8 + i] = __float2half(acc01[i] * wt1);
                    sm.out[16 + col][m1 + half * 8 + i] = __float2half(acc11[i] * wt1);
                }
            }
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                int t_loc = t_base + s * 16;
                int lt = p * 32 + t_loc;
                if (lt < nt) {
                    int idx = off0 + t0 + lt;
                    __half* dst = y_out + ((size_t)tok_sorted[idx] * n_used + slot_sorted[idx]) * n_embd + gr;
                    if (aligned8) {
                        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(&sm.out[t_loc][c8 << 3]);
                    } else {
                        for (int j = 0; j < 8; ++j) {
                            if (gr + j < n_embd) dst[j] = sm.out[t_loc][(c8 << 3) + j];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}


extern "C" __global__ void reduce_moe_slots_k(const __half* __restrict__ slots,
                                              float* __restrict__ y_out,
                                              int n_embd, int n_used) {
    int r4 = blockIdx.x * blockDim.x + threadIdx.x;
    int e4 = n_embd >> 2;
    int t = blockIdx.y;
    if (r4 >= e4) return;
    const uint2* base = reinterpret_cast<const uint2*>(slots + (size_t)t * n_used * n_embd) + r4;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < n_used) {
            uint2 v = base[(size_t)s * e4];
            __half2 h0 = *reinterpret_cast<const __half2*>(&v.x);
            __half2 h1 = *reinterpret_cast<const __half2*>(&v.y);
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            sum.x += f0.x; sum.y += f0.y; sum.z += f1.x; sum.w += f1.y;
        }
    }
    reinterpret_cast<float4*>(y_out + (size_t)t * n_embd)[r4] = sum;
}


template <int BM, int BN>
__launch_bounds__(128, 4)
__global__ void gemm_f32_wmma_tiled_k(const float* __restrict__ W,
                                      const float* __restrict__ X,
                                      float* __restrict__ Y,
                                      int n, int k, int B) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int row0 = blockIdx.x * BM;
    int t0 = blockIdx.y * BN;
    if (row0 >= n || t0 >= B) return;

    __shared__ __align__(16) _Float16 sm_w[BM][40];
    __shared__ __align__(16) _Float16 sm_x[BN][40];

    int k4 = tid & 7;
    int r_step = tid >> 3;
    int k4_total = k >> 2;
    const float4* W4 = reinterpret_cast<const float4*>(W);
    const float4* X4 = reinterpret_cast<const float4*>(X);

    constexpr int WM = BM / 32;
    constexpr int WN = BN / 32;
    int m_base = wm * (BM / 2);
    int n_base = wn * (BN / 2);
    wmma_f8_v acc[WM][WN];
#pragma unroll
    for (int im = 0; im < WM; ++im) {
#pragma unroll
        for (int in = 0; in < WN; ++in) {
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    for (int kk4 = 0; kk4 < k4_total; kk4 += 8) {
#pragma unroll
        for (int s = 0; s < BM / 16; ++s) {
            int r = s * 16 + r_step;
            int rg = min(row0 + r, n - 1);
            float4 v = W4[(size_t)rg * k4_total + kk4 + k4];
            __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
            __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
            *reinterpret_cast<uint2*>(&sm_w[r][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
#pragma unroll
        for (int s = 0; s < BN / 16; ++s) {
            int t = s * 16 + r_step;
            int tg = min(t0 + t, B - 1);
            float4 v = X4[(size_t)tg * k4_total + kk4 + k4];
            __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
            __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
            *reinterpret_cast<uint2*>(&sm_x[t][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16 + half * 8;
            wmma_h8_v av[WM];
            wmma_h8_v bv[WN];
#pragma unroll
            for (int im = 0; im < WM; ++im) {
                av[im] = *reinterpret_cast<const wmma_h8_v*>(&sm_w[m_base + im * 16 + col][koff]);
            }
#pragma unroll
            for (int in = 0; in < WN; ++in) {
                bv[in] = *reinterpret_cast<const wmma_h8_v*>(&sm_x[n_base + in * 16 + col][koff]);
            }
#pragma unroll
            for (int im = 0; im < WM; ++im) {
#pragma unroll
                for (int in = 0; in < WN; ++in) {
                    acc[im][in] = rad_wmma_f32_16x16x16_f16(av[im], bv[in], acc[im][in]);
                }
            }
        }
        __syncthreads();
    }

    bool aligned4 = ((n & 3) == 0);
#pragma unroll
    for (int in = 0; in < WN; ++in) {
        int gt = t0 + n_base + in * 16 + col;
        if (gt < B) {
            float* yt = Y + (size_t)gt * n;
#pragma unroll
            for (int im = 0; im < WM; ++im) {
                int r0 = row0 + m_base + im * 16 + half * 8;
                if (aligned4 && r0 + 8 <= n) {
                    *reinterpret_cast<float4*>(yt + r0) = make_float4(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
                    *reinterpret_cast<float4*>(yt + r0 + 4) = make_float4(acc[im][in][4], acc[im][in][5], acc[im][in][6], acc[im][in][7]);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (r0 + i < n) yt[r0 + i] = acc[im][in][i];
                    }
                }
            }
        }
    }
}

template <int BM, int BN>
__launch_bounds__(128, 3)
__global__ void gemm_f32_wmma_tiled_db_k(const float* __restrict__ W,
                                         const float* __restrict__ X,
                                         float* __restrict__ Y,
                                         int n, int k, int B) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int row0 = blockIdx.x * BM;
    int t0 = blockIdx.y * BN;
    if (row0 >= n || t0 >= B) return;

    __shared__ __align__(16) _Float16 sm_w[2][BM][40];
    __shared__ __align__(16) _Float16 sm_x[2][BN][40];

    int k4 = tid & 7;
    int r_step = tid >> 3;
    int k4_total = k >> 2;
    const float4* W4 = reinterpret_cast<const float4*>(W);
    const float4* X4 = reinterpret_cast<const float4*>(X);

    constexpr int WM = BM / 32;
    constexpr int WN = BN / 32;
    int m_base = wm * (BM / 2);
    int n_base = wn * (BN / 2);
    wmma_f8_v acc[WM][WN];
#pragma unroll
    for (int im = 0; im < WM; ++im) {
#pragma unroll
        for (int in = 0; in < WN; ++in) {
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    float4 pw[BM / 16];
    float4 px[BN / 16];
    auto prefetch_k = [&](int kk4) {
#pragma unroll
        for (int s = 0; s < BM / 16; ++s) {
            int rg = min(row0 + s * 16 + r_step, n - 1);
            pw[s] = W4[(size_t)rg * k4_total + kk4 + k4];
        }
#pragma unroll
        for (int s = 0; s < BN / 16; ++s) {
            int tg = min(t0 + s * 16 + r_step, B - 1);
            px[s] = X4[(size_t)tg * k4_total + kk4 + k4];
        }
    };
    auto commit_k = [&](int buf) {
#pragma unroll
        for (int s = 0; s < BM / 16; ++s) {
            int r = s * 16 + r_step;
            __half2 h0 = __float22half2_rn(make_float2(pw[s].x, pw[s].y));
            __half2 h1 = __float22half2_rn(make_float2(pw[s].z, pw[s].w));
            *reinterpret_cast<uint2*>(&sm_w[buf][r][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
#pragma unroll
        for (int s = 0; s < BN / 16; ++s) {
            int t = s * 16 + r_step;
            __half2 h0 = __float22half2_rn(make_float2(px[s].x, px[s].y));
            __half2 h1 = __float22half2_rn(make_float2(px[s].z, px[s].w));
            *reinterpret_cast<uint2*>(&sm_x[buf][t][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
    };

    prefetch_k(0);
    commit_k(0);
    __syncthreads();
    for (int kk4 = 0, step = 0; kk4 < k4_total; kk4 += 8, ++step) {
        int cb = step & 1, nb = cb ^ 1;
        if (kk4 + 8 < k4_total) prefetch_k(kk4 + 8);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16 + half * 8;
            wmma_h8_v av[WM];
            wmma_h8_v bv[WN];
#pragma unroll
            for (int im = 0; im < WM; ++im) {
                av[im] = *reinterpret_cast<const wmma_h8_v*>(&sm_w[cb][m_base + im * 16 + col][koff]);
            }
#pragma unroll
            for (int in = 0; in < WN; ++in) {
                bv[in] = *reinterpret_cast<const wmma_h8_v*>(&sm_x[cb][n_base + in * 16 + col][koff]);
            }
#pragma unroll
            for (int im = 0; im < WM; ++im) {
#pragma unroll
                for (int in = 0; in < WN; ++in) {
                    acc[im][in] = rad_wmma_f32_16x16x16_f16(av[im], bv[in], acc[im][in]);
                }
            }
        }
        if (kk4 + 8 < k4_total) {
            commit_k(nb);
            __syncthreads();
        }
    }

    bool aligned4 = ((n & 3) == 0);
#pragma unroll
    for (int in = 0; in < WN; ++in) {
        int gt = t0 + n_base + in * 16 + col;
        if (gt < B) {
            float* yt = Y + (size_t)gt * n;
#pragma unroll
            for (int im = 0; im < WM; ++im) {
                int r0 = row0 + m_base + im * 16 + half * 8;
                if (aligned4 && r0 + 8 <= n) {
                    *reinterpret_cast<float4*>(yt + r0) = make_float4(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
                    *reinterpret_cast<float4*>(yt + r0 + 4) = make_float4(acc[im][in][4], acc[im][in][5], acc[im][in][6], acc[im][in][7]);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (r0 + i < n) yt[r0 + i] = acc[im][in][i];
                    }
                }
            }
        }
    }
}

__launch_bounds__(128, 4)
__global__ void gemm_f32_wmma_splitk32_k(const float* __restrict__ W,
                                         const float* __restrict__ X,
                                         float* __restrict__ Y,
                                         int n, int k, int B, int gz) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int row0 = blockIdx.x * 32;
    int t0 = blockIdx.y * 32;
    int sp = blockIdx.z;
    if (row0 >= n || t0 >= B) return;

    int k4_total = k >> 2;
    int k4_chunk = ((k4_total / gz) & ~7);
    int kk4_beg = sp * k4_chunk;
    int kk4_end = (sp + 1 == gz) ? k4_total : (kk4_beg + k4_chunk);
    if (kk4_beg >= kk4_end) return;

    __shared__ __align__(16) _Float16 sm_w[2][32][40];
    __shared__ __align__(16) _Float16 sm_x[2][32][40];

    int k4 = tid & 7;
    int r_step = tid >> 3;
    const float4* W4 = reinterpret_cast<const float4*>(W);
    const float4* X4 = reinterpret_cast<const float4*>(X);

    int m_base = wm * 16;
    int n_base = wn * 16;
    wmma_f8_v acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    float4 pw0, pw1, px0, px1;
    auto prefetch_k = [&](int kk4) {
        pw0 = W4[(size_t)min(row0 + r_step, n - 1) * k4_total + kk4 + k4];
        pw1 = W4[(size_t)min(row0 + 16 + r_step, n - 1) * k4_total + kk4 + k4];
        px0 = X4[(size_t)min(t0 + r_step, B - 1) * k4_total + kk4 + k4];
        px1 = X4[(size_t)min(t0 + 16 + r_step, B - 1) * k4_total + kk4 + k4];
    };
    auto commit_k = [&](int buf) {
        __half2 h0 = __float22half2_rn(make_float2(pw0.x, pw0.y));
        __half2 h1 = __float22half2_rn(make_float2(pw0.z, pw0.w));
        *reinterpret_cast<uint2*>(&sm_w[buf][r_step][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        h0 = __float22half2_rn(make_float2(pw1.x, pw1.y));
        h1 = __float22half2_rn(make_float2(pw1.z, pw1.w));
        *reinterpret_cast<uint2*>(&sm_w[buf][16 + r_step][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        h0 = __float22half2_rn(make_float2(px0.x, px0.y));
        h1 = __float22half2_rn(make_float2(px0.z, px0.w));
        *reinterpret_cast<uint2*>(&sm_x[buf][r_step][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        h0 = __float22half2_rn(make_float2(px1.x, px1.y));
        h1 = __float22half2_rn(make_float2(px1.z, px1.w));
        *reinterpret_cast<uint2*>(&sm_x[buf][16 + r_step][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
    };

    prefetch_k(kk4_beg);
    commit_k(0);
    __syncthreads();
    for (int kk4 = kk4_beg, step = 0; kk4 < kk4_end; kk4 += 8, ++step) {
        int cb = step & 1, nb = cb ^ 1;
        if (kk4 + 8 < kk4_end) prefetch_k(kk4 + 8);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16 + half * 8;
            wmma_h8_v av = *reinterpret_cast<const wmma_h8_v*>(&sm_w[cb][m_base + col][koff]);
            wmma_h8_v bv = *reinterpret_cast<const wmma_h8_v*>(&sm_x[cb][n_base + col][koff]);
            acc = rad_wmma_f32_16x16x16_f16(av, bv, acc);
        }
        if (kk4 + 8 < kk4_end) {
            commit_k(nb);
            __syncthreads();
        }
    }

    int gt = t0 + n_base + col;
    if (gt < B) {
        float* yt = Y + (size_t)gt * n;
        int r0 = row0 + m_base + half * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (r0 + i < n) atomicAdd(yt + r0 + i, acc[i]);
        }
    }
}

extern "C" __global__ void gemm_f32_wmma_k(const float* __restrict__ W,
                                           const float* __restrict__ X,
                                           float* __restrict__ Y,
                                           int n, int k, int B) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int row0 = blockIdx.x * 16;
    int t0 = blockIdx.y * 16;
    if (row0 >= n || t0 >= B) return;

    int r_load = min(row0 + col, n - 1);
    int t_load = min(t0 + col, B - 1);
    const float* wrow = W + (size_t)r_load * k;
    const float* xrow = X + (size_t)t_load * k;

    wmma_f8_v cv = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kk = warp * 16; kk < k; kk += 64) {
        int kb = kk + half * 8;
        wmma_h8_v av, bv;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            av[j] = (_Float16)wrow[kb + j];
            bv[j] = (_Float16)xrow[kb + j];
        }
        cv = rad_wmma_f32_16x16x16_f16(av, bv, cv);
    }
    __shared__ float sm[4][16][16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm[warp][half * 8 + i][col] = cv[i];
    }
    __syncthreads();
    if (warp == 0 && t0 + col < B) {
        float* yt = Y + (size_t)(t0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = row0 + half * 8 + i;
            if (r < n) {
                int rr = half * 8 + i;
                yt[r] = sm[0][rr][col] + sm[1][rr][col] + sm[2][rr][col] + sm[3][rr][col];
            }
        }
    }
}


extern "C" __global__ void loop_ctrl_down_wmma_k(const float* __restrict__ cur0,
                                                 const float* __restrict__ cur1,
                                                 const float* __restrict__ cur2,
                                                 const float* __restrict__ msgs,
                                                 const float* __restrict__ wd0,
                                                 const float* __restrict__ wd1,
                                                 const float* __restrict__ wd2,
                                                 float* __restrict__ h_out,
                                                 int n_embd, int rank, int max_B, int B) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int blk_row0 = blockIdx.x * 32;
    int c = blockIdx.y;
    int t0 = blockIdx.z * 32;
    if (blk_row0 >= rank || t0 >= B) return;

    const float* cur_base = (c == 0) ? cur0 : ((c == 1) ? cur1 : cur2);
    const float* msg_base = msgs + (size_t)c * max_B * n_embd;
    const float* wd = (c == 0) ? wd0 : ((c == 1) ? wd1 : wd2);

    __shared__ float rc_s[32];
    __shared__ float rm_s[32];
    int nt = min(32, B - t0);
    int e4 = n_embd >> 2;
    for (int m = warp; m < nt; m += 4) {
        const float4* cp = reinterpret_cast<const float4*>(cur_base + (size_t)(t0 + m) * n_embd);
        const float4* mp = reinterpret_cast<const float4*>(msg_base + (size_t)(t0 + m) * n_embd);
        float sc = 0.0f, sm = 0.0f;
        for (int j = lane; j < e4; j += 32) {
            float4 vc = cp[j], vm = mp[j];
            sc = fmaf(vc.x, vc.x, fmaf(vc.y, vc.y, fmaf(vc.z, vc.z, fmaf(vc.w, vc.w, sc))));
            sm = fmaf(vm.x, vm.x, fmaf(vm.y, vm.y, fmaf(vm.z, vm.z, fmaf(vm.w, vm.w, sm))));
        }
        sc = w_warp_sum32(sc);
        sm = w_warp_sum32(sm);
        if (lane == 0) {
            rc_s[m] = rsqrtf(sc / (float)n_embd + 1e-6f);
            rm_s[m] = rsqrtf(sm / (float)n_embd + 1e-6f);
        }
    }
    __syncthreads();

    __shared__ _Float16 sm_w0[32][24];
    __shared__ _Float16 sm_w1[32][24];
    __shared__ _Float16 sm_x0[32][24];
    __shared__ _Float16 sm_x1[32][24];

    int r_loc = tid >> 2;
    int k4_loc = tid & 3;
    int r_g = min(blk_row0 + r_loc, rank - 1);
    int m_g = min(r_loc, nt - 1);
    const float4* wr0 = reinterpret_cast<const float4*>(wd + (size_t)r_g * (2 * n_embd));
    const float4* wr1 = reinterpret_cast<const float4*>(wd + (size_t)r_g * (2 * n_embd) + n_embd);
    const float4* cr = reinterpret_cast<const float4*>(cur_base + (size_t)(t0 + m_g) * n_embd);
    const float4* mr = reinterpret_cast<const float4*>(msg_base + (size_t)(t0 + m_g) * n_embd);
    float rc = rc_s[m_g];
    float rm = rm_s[m_g];

    int m0 = wm * 16;
    int n0 = wn * 16;
    wmma_f8_v cv = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kk4 = 0; kk4 < e4; kk4 += 4) {
        int j4 = kk4 + k4_loc;
        int base_k = k4_loc * 4;
        float4 vw0 = wr0[j4];
        float4 vw1 = wr1[j4];
        float4 vc = cr[j4];
        float4 vm = mr[j4];
        sm_w0[r_loc][base_k + 0] = (_Float16)vw0.x; sm_w0[r_loc][base_k + 1] = (_Float16)vw0.y;
        sm_w0[r_loc][base_k + 2] = (_Float16)vw0.z; sm_w0[r_loc][base_k + 3] = (_Float16)vw0.w;
        sm_w1[r_loc][base_k + 0] = (_Float16)vw1.x; sm_w1[r_loc][base_k + 1] = (_Float16)vw1.y;
        sm_w1[r_loc][base_k + 2] = (_Float16)vw1.z; sm_w1[r_loc][base_k + 3] = (_Float16)vw1.w;
        sm_x0[r_loc][base_k + 0] = (_Float16)(vc.x * rc); sm_x0[r_loc][base_k + 1] = (_Float16)(vc.y * rc);
        sm_x0[r_loc][base_k + 2] = (_Float16)(vc.z * rc); sm_x0[r_loc][base_k + 3] = (_Float16)(vc.w * rc);
        sm_x1[r_loc][base_k + 0] = (_Float16)(vm.x * rm); sm_x1[r_loc][base_k + 1] = (_Float16)(vm.y * rm);
        sm_x1[r_loc][base_k + 2] = (_Float16)(vm.z * rm); sm_x1[r_loc][base_k + 3] = (_Float16)(vm.w * rm);
        __syncthreads();

        wmma_h8_v aw0, ax0, aw1, ax1;
        int kb = half * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            aw0[j] = sm_w0[m0 + col][kb + j];
            ax0[j] = sm_x0[n0 + col][kb + j];
            aw1[j] = sm_w1[m0 + col][kb + j];
            ax1[j] = sm_x1[n0 + col][kb + j];
        }
        cv = rad_wmma_f32_16x16x16_f16(aw0, ax0, cv);
        cv = rad_wmma_f32_16x16x16_f16(aw1, ax1, cv);
        __syncthreads();
    }
    if (n0 + col < nt) {
        float* ht = h_out + ((size_t)c * max_B + (t0 + n0 + col)) * rank;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < rank) ht[r] = cv[i];
        }
    }
}


extern "C" __global__ void loop_ctrl_up_wmma_k(const float* __restrict__ cur0,
                                               const float* __restrict__ cur1,
                                               const float* __restrict__ cur2,
                                               const float* __restrict__ msgs,
                                               const float* __restrict__ h_in,
                                               const float* __restrict__ wg0,
                                               const float* __restrict__ wg1,
                                               const float* __restrict__ wg2,
                                               const float* __restrict__ wf0,
                                               const float* __restrict__ wf1,
                                               const float* __restrict__ wf2,
                                               float* __restrict__ out0,
                                               float* __restrict__ out1,
                                               float* __restrict__ out2,
                                               int n_embd, int rank, int max_B, int B) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int blk_row0 = blockIdx.x * 64;
    int c = blockIdx.y;
    int t0 = blockIdx.z * 32;
    if (blk_row0 >= n_embd || t0 >= B) return;
    bool has1 = (t0 + 16 < B);

    const float* cur_base = (c == 0) ? cur0 : ((c == 1) ? cur1 : cur2);
    const float* msg_base = msgs + (size_t)c * max_B * n_embd;
    const float* h_base = h_in + (size_t)c * max_B * rank;
    const float* wg = (c == 0) ? wg0 : ((c == 1) ? wg1 : wg2);
    const float* wf = (c == 0) ? wf0 : ((c == 1) ? wf1 : wf2);
    float* out_base = (c == 0) ? out0 : ((c == 1) ? out1 : out2);

    __shared__ _Float16 sm_wg[64][24];
    __shared__ _Float16 sm_wf[64][24];
    __shared__ _Float16 sm_h[32][24];

    int r_loc = tid >> 2;
    int k4_loc = tid & 3;
    int r_g0 = min(blk_row0 + r_loc, n_embd - 1);
    int r_g1 = min(blk_row0 + r_loc + 32, n_embd - 1);
    int t_g = min(t0 + r_loc, B - 1);
    const float4* wg_r0 = reinterpret_cast<const float4*>(wg + (size_t)r_g0 * rank);
    const float4* wg_r1 = reinterpret_cast<const float4*>(wg + (size_t)r_g1 * rank);
    const float4* wf_r0 = reinterpret_cast<const float4*>(wf + (size_t)r_g0 * rank);
    const float4* wf_r1 = reinterpret_cast<const float4*>(wf + (size_t)r_g1 * rank);
    const float4* h_r = reinterpret_cast<const float4*>(h_base + (size_t)t_g * rank);

    int m0 = warp * 16;
    wmma_f8_v cg0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v cf0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v cg1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v cf1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int r4 = rank >> 2;

    for (int kk4 = 0; kk4 < r4; kk4 += 4) {
        int j4 = kk4 + k4_loc;
        int bk = k4_loc * 4;
        float4 g0v = wg_r0[j4], g1v = wg_r1[j4];
        float4 f0v = wf_r0[j4], f1v = wf_r1[j4];
        float4 hv = h_r[j4];
        sm_wg[r_loc][bk + 0] = (_Float16)g0v.x; sm_wg[r_loc][bk + 1] = (_Float16)g0v.y;
        sm_wg[r_loc][bk + 2] = (_Float16)g0v.z; sm_wg[r_loc][bk + 3] = (_Float16)g0v.w;
        sm_wg[r_loc + 32][bk + 0] = (_Float16)g1v.x; sm_wg[r_loc + 32][bk + 1] = (_Float16)g1v.y;
        sm_wg[r_loc + 32][bk + 2] = (_Float16)g1v.z; sm_wg[r_loc + 32][bk + 3] = (_Float16)g1v.w;
        sm_wf[r_loc][bk + 0] = (_Float16)f0v.x; sm_wf[r_loc][bk + 1] = (_Float16)f0v.y;
        sm_wf[r_loc][bk + 2] = (_Float16)f0v.z; sm_wf[r_loc][bk + 3] = (_Float16)f0v.w;
        sm_wf[r_loc + 32][bk + 0] = (_Float16)f1v.x; sm_wf[r_loc + 32][bk + 1] = (_Float16)f1v.y;
        sm_wf[r_loc + 32][bk + 2] = (_Float16)f1v.z; sm_wf[r_loc + 32][bk + 3] = (_Float16)f1v.w;
        sm_h[r_loc][bk + 0] = (_Float16)hv.x; sm_h[r_loc][bk + 1] = (_Float16)hv.y;
        sm_h[r_loc][bk + 2] = (_Float16)hv.z; sm_h[r_loc][bk + 3] = (_Float16)hv.w;
        __syncthreads();

        wmma_h8_v ag, af, bh0, bh1;
        int kb = half * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            ag[j] = sm_wg[m0 + col][kb + j];
            af[j] = sm_wf[m0 + col][kb + j];
            bh0[j] = sm_h[col][kb + j];
            bh1[j] = has1 ? sm_h[16 + col][kb + j] : (_Float16)0.0f;
        }
        cg0 = rad_wmma_f32_16x16x16_f16(ag, bh0, cg0);
        cf0 = rad_wmma_f32_16x16x16_f16(af, bh0, cf0);
        if (has1) {
            cg1 = rad_wmma_f32_16x16x16_f16(ag, bh1, cg1);
            cf1 = rad_wmma_f32_16x16x16_f16(af, bh1, cf1);
        }
        __syncthreads();
    }
    if (t0 + col < B) {
        size_t base = (size_t)(t0 + col) * n_embd;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n_embd) {
                float cv = cur_base[base + r];
                out_base[base + r] = cv - tanhf(cf0[i]) * cv + tanhf(cg0[i]) * msg_base[base + r];
            }
        }
    }
    if (has1 && t0 + 16 + col < B) {
        size_t base = (size_t)(t0 + 16 + col) * n_embd;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n_embd) {
                float cv = cur_base[base + r];
                out_base[base + r] = cv - tanhf(cf1[i]) * cv + tanhf(cg1[i]) * msg_base[base + r];
            }
        }
    }
}


extern "C" int rad_rocm_w8a8_min_b();
extern "C" int rad_rocm_gemm_q4_w8a8(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B);

extern "C" int rad_gemm_q4_0_sudot4(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B);

static __device__ __forceinline__ void w_load_q8_0(const uint8_t* bp, float& dw, int32_t wq[8]) {
    uint16_t dh_bits;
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
    dw = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
}

#if !RAD_ROCM_IS_GFX11
static float* g_rocm_q8_sk_part = nullptr;
static uint32_t* g_rocm_q8_sk_cnt = nullptr;

static bool rocm_ensure_q8_sk_bufs(hipStream_t s) {
    if (g_rocm_q8_sk_part && g_rocm_q8_sk_cnt) return true;
    hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cst) == hipSuccess && cst != hipStreamCaptureStatusNone) return false;
    if (!g_rocm_q8_sk_part) {
        if (hipMalloc(&g_rocm_q8_sk_part, (size_t)32 * 8 * 512 * sizeof(float)) != hipSuccess) {
            g_rocm_q8_sk_part = nullptr;
            return false;
        }
    }
    if (!g_rocm_q8_sk_cnt) {
        if (hipMalloc(&g_rocm_q8_sk_cnt, (size_t)64 * sizeof(uint32_t)) != hipSuccess) {
            g_rocm_q8_sk_cnt = nullptr;
            return false;
        }
        (void)hipMemsetAsync(g_rocm_q8_sk_cnt, 0, (size_t)64 * sizeof(uint32_t), s);
    }
    return true;
}

__global__ __launch_bounds__(128, 4) void gemm_q8_0_wmma_b32_m16_sk_k(
    const uint8_t* __restrict__ W, const w_q8_1_blk* __restrict__ Xq,
    float* __restrict__ Y, float* __restrict__ part, uint32_t* __restrict__ cnt,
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
    int nblk = k >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    int r_g = min(blk_row0 + col, n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    int t0_g = min(col, B - 1);
    int t1_g = min(16 + col, B - 1);
    bool has_b1 = (B > 16);
    const w_q8_1_blk* xr0 = Xq + (size_t)t0_g * nblk;
    const w_q8_1_blk* xr1 = Xq + (size_t)t1_g * nblk;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int b_start = (nblk * s_id) / ks;
    int b_end = (nblk * (s_id + 1)) / ks;
    int q_off = half * 2;
    for (int b = b_start + wk; b < b_end; b += 4) {
        const uint8_t* bp = wr + (size_t)b * 34u;
        uint16_t dh_bits = *reinterpret_cast<const uint16_t*>(bp);
        float dw = __half2float(*reinterpret_cast<const __half*>(&dh_bits));
        const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(bp + 2);
        auto ld_i32 = [&](int idx) -> int32_t {
            uint32_t lo = qp16[idx * 2];
            uint32_t hi = qp16[idx * 2 + 1];
            return (int32_t)(lo | (hi << 16));
        };
        wmma_i2_v a_lo = {ld_i32(q_off), ld_i32(q_off + 1)};
        wmma_i2_v a_hi = {ld_i32(q_off + 4), ld_i32(q_off + 5)};
        float dws[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) dws[i] = __shfl(dw, half * 8 + i, 32);
        {
            const w_q8_1_blk& xb = xr0[b];
            wmma_i2_v b_lo = {xb.q[q_off], xb.q[q_off + 1]};
            wmma_i2_v b_hi = {xb.q[q_off + 4], xb.q[q_off + 5]};
            wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
            cv = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b_lo, cv, false);
            cv = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b_hi, cv, false);
            float xd0 = xb.d;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc0[i] = fmaf(dws[i] * xd0, (float)cv[i], acc0[i]);
        }
        if (has_b1) {
            const w_q8_1_blk& xb = xr1[b];
            wmma_i2_v b_lo = {xb.q[q_off], xb.q[q_off + 1]};
            wmma_i2_v b_hi = {xb.q[q_off + 4], xb.q[q_off + 5]};
            wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
            cv = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b_lo, cv, false);
            cv = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b_hi, cv, false);
            float xd1 = xb.d;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc1[i] = fmaf(dws[i] * xd1, (float)cv[i], acc1[i]);
        }
    }
    __shared__ float sm_red[3][32][17];
    if (wk > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sm_red[wk - 1][col][half * 8 + i] = acc0[i];
        if (has_b1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_red[wk - 1][16 + col][half * 8 + i] = acc1[i];
        }
    }
    __syncthreads();
    if (wk == 0) {
        float* pd = part + ((size_t)tile * (size_t)ks + (size_t)s_id) * 512u;
        float* pd0 = pd + (size_t)col * 16u + (size_t)(half * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            pd0[i] = acc0[i] + sm_red[0][col][half * 8 + i] + sm_red[1][col][half * 8 + i] + sm_red[2][col][half * 8 + i];
        }
        if (has_b1) {
            float* pd1 = pd + (size_t)(16 + col) * 16u + (size_t)(half * 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                pd1[i] = acc1[i] + sm_red[0][16 + col][half * 8 + i] + sm_red[1][16 + col][half * 8 + i] + sm_red[2][16 + col][half * 8 + i];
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
#endif

__global__ __launch_bounds__(128, 4) void gemm_q8_0_wmma_b32_m32_k(
    const uint8_t* __restrict__ W, const w_q8_1_blk* __restrict__ Xq,
    float* __restrict__ Y, int n, int k, int B)
{
    int blk_row0 = blockIdx.x * 32;
    int t0 = blockIdx.y * 32;
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp & 1;
    int wn = warp >> 1;
    int nblk = k >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    __shared__ int2 sm_wq[2][2][4][33];
    __shared__ float sm_dw[2][2][36];
    __shared__ int2 sm_xq[2][2][4][33];
    __shared__ float sm_xd[2][2][33];
    bool is_x = (tid >= 64);
    int r_loc = (tid & 63) >> 1;
    int kb_load = tid & 1;
    int r_g = min(blk_row0 + r_loc, n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    int t_g = min(t0 + r_loc, B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = wm * 16;
    int n0 = wn * 16;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int32_t pw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (!is_x) {
            if (b < nblk) { w_load_q8_0(wr + (size_t)b * 34u, pd, pw); }
            else { for (int i = 0; i < 8; ++i) pw[i] = 0; pd = 0.0f; }
        } else {
            if (b < nblk) { pxb = xr[b]; }
            else { pxb.d = 0.0f; }
        }
    };
    auto commit_lds = [&](int buf) {
        if (!is_x) {
            sm_wq[buf][kb_load][0][r_loc] = make_int2(pw[0], pw[1]);
            sm_wq[buf][kb_load][1][r_loc] = make_int2(pw[2], pw[3]);
            sm_wq[buf][kb_load][2][r_loc] = make_int2(pw[4], pw[5]);
            sm_wq[buf][kb_load][3][r_loc] = make_int2(pw[6], pw[7]);
            sm_dw[buf][kb_load][r_loc] = pd;
        } else {
            sm_xq[buf][kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
            sm_xq[buf][kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
            sm_xq[buf][kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
            sm_xq[buf][kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
            sm_xd[buf][kb_load][r_loc] = pxb.d;
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds(0);
        __syncthreads();
        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                int2 w0l = sm_wq[cur][kb][0][m0 + src_a], w1l = sm_wq[cur][kb][1][m0 + src_a];
                int2 w0h = sm_wq[cur][kb][2][m0 + src_a], w1h = sm_wq[cur][kb][3][m0 + src_a];
                wmma_i4_v a_lo = {w0l.x, w0l.y, w1l.x, w1l.y};
                wmma_i4_v a_hi = {w0h.x, w0h.y, w1h.x, w1h.y};
                int2 x0l = sm_xq[cur][kb][0][n0 + col], x1l = sm_xq[cur][kb][1][n0 + col];
                int2 x0h = sm_xq[cur][kb][2][n0 + col], x1h = sm_xq[cur][kb][3][n0 + col];
                wmma_i4_v b_lo = {x0l.x, x0l.y, x1l.x, x1l.y};
                wmma_i4_v b_hi = {x0h.x, x0h.y, x1h.x, x1h.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_lo, b_lo, cv);
                cv = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_hi, b_hi, cv);
                float xd0 = sm_xd[cur][kb][n0 + col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc[i] = fmaf(dw_i * xd0, (float)cv[i], acc[i]);
                }
#else
                int2 wl = sm_wq[cur][kb][half][m0 + col];
                int2 wh = sm_wq[cur][kb][2 + half][m0 + col];
                wmma_i2_v a_lo = {wl.x, wl.y};
                wmma_i2_v a_hi = {wh.x, wh.y};
                int2 xl = sm_xq[cur][kb][half][n0 + col];
                int2 xh = sm_xq[cur][kb][2 + half][n0 + col];
                wmma_i2_v b_lo = {xl.x, xl.y};
                wmma_i2_v b_hi = {xh.x, xh.y};
                wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                cv = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b_lo, cv, false);
                cv = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b_hi, cv, false);
                float xd0 = sm_xd[cur][kb][n0 + col];
                const float4* dwp = reinterpret_cast<const float4*>(&sm_dw[cur][kb][m0 + half * 8]);
                float4 dw0 = dwp[0], dw1 = dwp[1];
                acc[0] = fmaf(dw0.x * xd0, (float)cv[0], acc[0]);
                acc[1] = fmaf(dw0.y * xd0, (float)cv[1], acc[1]);
                acc[2] = fmaf(dw0.z * xd0, (float)cv[2], acc[2]);
                acc[3] = fmaf(dw0.w * xd0, (float)cv[3], acc[3]);
                acc[4] = fmaf(dw1.x * xd0, (float)cv[4], acc[4]);
                acc[5] = fmaf(dw1.y * xd0, (float)cv[5], acc[5]);
                acc[6] = fmaf(dw1.z * xd0, (float)cv[6], acc[6]);
                acc[7] = fmaf(dw1.w * xd0, (float)cv[7], acc[7]);
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nxt); __syncthreads(); }
        }
    }
    if (t0 + n0 + col < B) {
        float* yt = Y + (size_t)(t0 + n0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc[i];
        }
    }
}

template <bool TWO_N>
__global__ __launch_bounds__(128, 4) void gemm_q8_0_wmma_b16_32_k(
    const uint8_t* __restrict__ W, const w_q8_1_blk* __restrict__ Xq,
    float* __restrict__ Y, int n, int k, int B)
{
    int blk_row0 = blockIdx.x * 64;
    int t0 = blockIdx.y * (TWO_N ? 32 : 16);
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int nblk = k >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    __shared__ int2 sm_wq[2][2][4][64];
    __shared__ float sm_dw[2][2][64];
    __shared__ int2 sm_xq[2][2][4][TWO_N ? 34 : 18];
    __shared__ float sm_xd[2][2][TWO_N ? 32 : 16];
    int r_loc = tid >> 1;
    int kb_load = tid & 1;
    int r_g = min(blk_row0 + r_loc, n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    int max_t = TWO_N ? 32 : 16;
    bool load_x = (r_loc < max_t);
    int t_g = min(t0 + (load_x ? r_loc : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = warp * 16;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int32_t pw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (b < nblk) {
            w_load_q8_0(wr + (size_t)b * 34u, pd, pw);
            if (load_x) pxb = xr[b];
        } else {
            for (int i = 0; i < 8; ++i) pw[i] = 0;
            pd = 0.0f;
            if (load_x) pxb.d = 0.0f;
        }
    };
    auto commit_lds = [&](int buf) {
        sm_wq[buf][kb_load][0][r_loc] = make_int2(pw[0], pw[1]);
        sm_wq[buf][kb_load][1][r_loc] = make_int2(pw[2], pw[3]);
        sm_wq[buf][kb_load][2][r_loc] = make_int2(pw[4], pw[5]);
        sm_wq[buf][kb_load][3][r_loc] = make_int2(pw[6], pw[7]);
        sm_dw[buf][kb_load][r_loc] = pd;
        if (load_x) {
            sm_xq[buf][kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
            sm_xq[buf][kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
            sm_xq[buf][kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
            sm_xq[buf][kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
            sm_xd[buf][kb_load][r_loc] = pxb.d;
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds(0);
        __syncthreads();
        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                int2 wl0 = sm_wq[cur][kb][0][m0 + src_a], wl1 = sm_wq[cur][kb][1][m0 + src_a];
                int2 wh0 = sm_wq[cur][kb][2][m0 + src_a], wh1 = sm_wq[cur][kb][3][m0 + src_a];
                wmma_i4_v a_lo = {wl0.x, wl0.y, wl1.x, wl1.y};
                wmma_i4_v a_hi = {wh0.x, wh0.y, wh1.x, wh1.y};
                int2 x0l0 = sm_xq[cur][kb][0][col], x0l1 = sm_xq[cur][kb][1][col];
                int2 x0h0 = sm_xq[cur][kb][2][col], x0h1 = sm_xq[cur][kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_lo, b0_lo, cv0);
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_hi, b0_hi, cv0);
                float xd0 = sm_xd[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)cv0[i], acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l0 = sm_xq[cur][kb][0][16 + col], x1l1 = sm_xq[cur][kb][1][16 + col];
                    int2 x1h0 = sm_xq[cur][kb][2][16 + col], x1h1 = sm_xq[cur][kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_lo, b1_lo, cv1);
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_hi, b1_hi, cv1);
                    float xd1 = sm_xd[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)cv1[i], acc1[i]);
                    }
                }
#else
                int2 wl = sm_wq[cur][kb][half][m0 + col];
                int2 wh = sm_wq[cur][kb][2 + half][m0 + col];
                wmma_i2_v a_lo = {wl.x, wl.y};
                wmma_i2_v a_hi = {wh.x, wh.y};
                int2 x0l = sm_xq[cur][kb][half][col];
                int2 x0h = sm_xq[cur][kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b0_lo, cv0, false);
                cv0 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b0_hi, cv0, false);
                float xd0 = sm_xd[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)cv0[i], acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l = sm_xq[cur][kb][half][16 + col];
                    int2 x1h = sm_xq[cur][kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b1_lo, cv1, false);
                    cv1 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b1_hi, cv1, false);
                    float xd1 = sm_xd[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)cv1[i], acc1[i]);
                    }
                }
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nxt); __syncthreads(); }
        }
    }
    if (t0 + col < B) {
        float* yt = Y + (size_t)(t0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc0[i];
        }
    }
    if constexpr (TWO_N) {
        if (t0 + 16 + col < B) {
            float* yt = Y + (size_t)(t0 + 16 + col) * n;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n) yt[r] = acc1[i];
            }
        }
    }
}

template <bool TWO_N>
__global__ __launch_bounds__(128, 4) void pair_q8_0_wmma_b16_32_k(
    const uint8_t* __restrict__ wa, const uint8_t* __restrict__ wb,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ ya, float* __restrict__ yb,
    int n_a, int n_b, int k, int B)
{
    int ta = (n_a + 63) >> 6;
    bool is_b = (blockIdx.x >= ta);
    const uint8_t* W = is_b ? wb : wa;
    float* Y = is_b ? yb : ya;
    int n = is_b ? n_b : n_a;
    int blk_row0 = (is_b ? (blockIdx.x - ta) : blockIdx.x) * 64;
    int t0 = blockIdx.y * (TWO_N ? 32 : 16);
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int nblk = k >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    __shared__ int2 sm_wq[2][2][4][64];
    __shared__ float sm_dw[2][2][64];
    __shared__ int2 sm_xq[2][2][4][TWO_N ? 34 : 18];
    __shared__ float sm_xd[2][2][TWO_N ? 32 : 16];
    int r_loc = tid >> 1;
    int kb_load = tid & 1;
    int r_g = min(blk_row0 + r_loc, n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    int max_t = TWO_N ? 32 : 16;
    bool load_x = (r_loc < max_t);
    int t_g = min(t0 + (load_x ? r_loc : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = warp * 16;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int32_t pw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (b < nblk) {
            w_load_q8_0(wr + (size_t)b * 34u, pd, pw);
            if (load_x) pxb = xr[b];
        } else {
            for (int i = 0; i < 8; ++i) pw[i] = 0;
            pd = 0.0f;
            if (load_x) pxb.d = 0.0f;
        }
    };
    auto commit_lds = [&](int buf) {
        sm_wq[buf][kb_load][0][r_loc] = make_int2(pw[0], pw[1]);
        sm_wq[buf][kb_load][1][r_loc] = make_int2(pw[2], pw[3]);
        sm_wq[buf][kb_load][2][r_loc] = make_int2(pw[4], pw[5]);
        sm_wq[buf][kb_load][3][r_loc] = make_int2(pw[6], pw[7]);
        sm_dw[buf][kb_load][r_loc] = pd;
        if (load_x) {
            sm_xq[buf][kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
            sm_xq[buf][kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
            sm_xq[buf][kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
            sm_xq[buf][kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
            sm_xd[buf][kb_load][r_loc] = pxb.d;
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds(0);
        __syncthreads();
        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                int2 wl0 = sm_wq[cur][kb][0][m0 + src_a], wl1 = sm_wq[cur][kb][1][m0 + src_a];
                int2 wh0 = sm_wq[cur][kb][2][m0 + src_a], wh1 = sm_wq[cur][kb][3][m0 + src_a];
                wmma_i4_v a_lo = {wl0.x, wl0.y, wl1.x, wl1.y};
                wmma_i4_v a_hi = {wh0.x, wh0.y, wh1.x, wh1.y};
                int2 x0l0 = sm_xq[cur][kb][0][col], x0l1 = sm_xq[cur][kb][1][col];
                int2 x0h0 = sm_xq[cur][kb][2][col], x0h1 = sm_xq[cur][kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_lo, b0_lo, cv0);
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_hi, b0_hi, cv0);
                float xd0 = sm_xd[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)cv0[i], acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l0 = sm_xq[cur][kb][0][16 + col], x1l1 = sm_xq[cur][kb][1][16 + col];
                    int2 x1h0 = sm_xq[cur][kb][2][16 + col], x1h1 = sm_xq[cur][kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_lo, b1_lo, cv1);
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_hi, b1_hi, cv1);
                    float xd1 = sm_xd[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)cv1[i], acc1[i]);
                    }
                }
#else
                int2 wl = sm_wq[cur][kb][half][m0 + col];
                int2 wh = sm_wq[cur][kb][2 + half][m0 + col];
                wmma_i2_v a_lo = {wl.x, wl.y};
                wmma_i2_v a_hi = {wh.x, wh.y};
                int2 x0l = sm_xq[cur][kb][half][col];
                int2 x0h = sm_xq[cur][kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b0_lo, cv0, false);
                cv0 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b0_hi, cv0, false);
                float xd0 = sm_xd[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)cv0[i], acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l = sm_xq[cur][kb][half][16 + col];
                    int2 x1h = sm_xq[cur][kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b1_lo, cv1, false);
                    cv1 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b1_hi, cv1, false);
                    float xd1 = sm_xd[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)cv1[i], acc1[i]);
                    }
                }
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nxt); __syncthreads(); }
        }
    }
    if (t0 + col < B) {
        float* yt = Y + (size_t)(t0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc0[i];
        }
    }
    if constexpr (TWO_N) {
        if (t0 + 16 + col < B) {
            float* yt = Y + (size_t)(t0 + 16 + col) * n;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n) yt[r] = acc1[i];
            }
        }
    }
}

template <bool TWO_N>
__global__ __launch_bounds__(128, 4) void qkv_q8_0_wmma_b16_32_k(
    const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wk, const uint8_t* __restrict__ wv,
    const w_q8_1_blk* __restrict__ Xq, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    int n_q, int n_kv, int k, int B)
{
    int tq = (n_q + 63) >> 6;
    int tk = (n_kv + 63) >> 6;
    const uint8_t* W;
    float* Y;
    int n, blk_row0;
    if (blockIdx.x < tq) { W = wq; Y = yq; n = n_q; blk_row0 = blockIdx.x * 64; }
    else if (blockIdx.x < tq + tk) { W = wk; Y = yk; n = n_kv; blk_row0 = (blockIdx.x - tq) * 64; }
    else { W = wv; Y = yv; n = n_kv; blk_row0 = (blockIdx.x - tq - tk) * 64; }
    int t0 = blockIdx.y * (TWO_N ? 32 : 16);
    if (blk_row0 >= n || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int nblk = k >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    __shared__ int2 sm_wq[2][2][4][64];
    __shared__ float sm_dw[2][2][64];
    __shared__ int2 sm_xq[2][2][4][TWO_N ? 34 : 18];
    __shared__ float sm_xd[2][2][TWO_N ? 32 : 16];
    int r_loc = tid >> 1;
    int kb_load = tid & 1;
    int r_g = min(blk_row0 + r_loc, n - 1);
    const uint8_t* wr = W + (size_t)r_g * rbytes;
    int max_t = TWO_N ? 32 : 16;
    bool load_x = (r_loc < max_t);
    int t_g = min(t0 + (load_x ? r_loc : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = warp * 16;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int32_t pw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (b < nblk) {
            w_load_q8_0(wr + (size_t)b * 34u, pd, pw);
            if (load_x) pxb = xr[b];
        } else {
            for (int i = 0; i < 8; ++i) pw[i] = 0;
            pd = 0.0f;
            if (load_x) pxb.d = 0.0f;
        }
    };
    auto commit_lds = [&](int buf) {
        sm_wq[buf][kb_load][0][r_loc] = make_int2(pw[0], pw[1]);
        sm_wq[buf][kb_load][1][r_loc] = make_int2(pw[2], pw[3]);
        sm_wq[buf][kb_load][2][r_loc] = make_int2(pw[4], pw[5]);
        sm_wq[buf][kb_load][3][r_loc] = make_int2(pw[6], pw[7]);
        sm_dw[buf][kb_load][r_loc] = pd;
        if (load_x) {
            sm_xq[buf][kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
            sm_xq[buf][kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
            sm_xq[buf][kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
            sm_xq[buf][kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
            sm_xd[buf][kb_load][r_loc] = pxb.d;
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds(0);
        __syncthreads();
        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                int2 wl0 = sm_wq[cur][kb][0][m0 + src_a], wl1 = sm_wq[cur][kb][1][m0 + src_a];
                int2 wh0 = sm_wq[cur][kb][2][m0 + src_a], wh1 = sm_wq[cur][kb][3][m0 + src_a];
                wmma_i4_v a_lo = {wl0.x, wl0.y, wl1.x, wl1.y};
                wmma_i4_v a_hi = {wh0.x, wh0.y, wh1.x, wh1.y};
                int2 x0l0 = sm_xq[cur][kb][0][col], x0l1 = sm_xq[cur][kb][1][col];
                int2 x0h0 = sm_xq[cur][kb][2][col], x0h1 = sm_xq[cur][kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_lo, b0_lo, cv0);
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_hi, b0_hi, cv0);
                float xd0 = sm_xd[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)cv0[i], acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l0 = sm_xq[cur][kb][0][16 + col], x1l1 = sm_xq[cur][kb][1][16 + col];
                    int2 x1h0 = sm_xq[cur][kb][2][16 + col], x1h1 = sm_xq[cur][kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_lo, b1_lo, cv1);
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_hi, b1_hi, cv1);
                    float xd1 = sm_xd[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)cv1[i], acc1[i]);
                    }
                }
#else
                int2 wl = sm_wq[cur][kb][half][m0 + col];
                int2 wh = sm_wq[cur][kb][2 + half][m0 + col];
                wmma_i2_v a_lo = {wl.x, wl.y};
                wmma_i2_v a_hi = {wh.x, wh.y};
                int2 x0l = sm_xq[cur][kb][half][col];
                int2 x0h = sm_xq[cur][kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b0_lo, cv0, false);
                cv0 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b0_hi, cv0, false);
                float xd0 = sm_xd[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)cv0[i], acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l = sm_xq[cur][kb][half][16 + col];
                    int2 x1h = sm_xq[cur][kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b1_lo, cv1, false);
                    cv1 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b1_hi, cv1, false);
                    float xd1 = sm_xd[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)cv1[i], acc1[i]);
                    }
                }
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nxt); __syncthreads(); }
        }
    }
    if (t0 + col < B) {
        float* yt = Y + (size_t)(t0 + col) * n;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = blk_row0 + m0 + half * 8 + i;
            if (r < n) yt[r] = acc0[i];
        }
    }
    if constexpr (TWO_N) {
        if (t0 + 16 + col < B) {
            float* yt = Y + (size_t)(t0 + 16 + col) * n;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = blk_row0 + m0 + half * 8 + i;
                if (r < n) yt[r] = acc1[i];
            }
        }
    }
}

template <bool TWO_N>
__global__ __launch_bounds__(128, 4) void gu_act_q8_0_wmma_b16_32_k(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const w_q8_1_blk* __restrict__ Xq, w_q8_1_blk* __restrict__ act_q8,
    int n_ff, int k, int B, int act_kind)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    int t0 = blockIdx.y * (TWO_N ? 32 : 16);
    if (row_base >= n_ff || t0 >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int nblk = k >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = (size_t)nblk * 34u;
    __shared__ int2 sm_wq[2][2][4][64];
    __shared__ float sm_dw[2][2][64];
    __shared__ int2 sm_xq[2][2][4][TWO_N ? 34 : 18];
    __shared__ float sm_xd[2][2][TWO_N ? 32 : 16];
    __shared__ float sm_g[TWO_N ? 32 : 16][32];
    __shared__ float sm_u[TWO_N ? 32 : 16][32];
    int r_loc = tid >> 1;
    int kb_load = tid & 1;
    int r_g = min(row_base + (r_loc & 31), n_ff - 1);
    const uint8_t* wr = ((r_loc >= 32) ? wu : wg) + (size_t)r_g * rbytes;
    int t_cnt = min(TWO_N ? 32 : 16, B - t0);
    int max_t = TWO_N ? 32 : 16;
    bool load_x = (r_loc < max_t);
    int t_g = min(t0 + (load_x ? r_loc : 0), B - 1);
    const w_q8_1_blk* xr = Xq + (size_t)t_g * nblk;
    int m0 = warp * 16;
    float acc0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int32_t pw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float pd = 0.0f;
    w_q8_1_blk pxb = {};
    auto prefetch_g = [&](int b0) {
        int b = b0 + kb_load;
        if (b < nblk) {
            w_load_q8_0(wr + (size_t)b * 34u, pd, pw);
            if (load_x) pxb = xr[b];
        } else {
            for (int i = 0; i < 8; ++i) pw[i] = 0;
            pd = 0.0f;
            if (load_x) pxb.d = 0.0f;
        }
    };
    auto commit_lds = [&](int buf) {
        sm_wq[buf][kb_load][0][r_loc] = make_int2(pw[0], pw[1]);
        sm_wq[buf][kb_load][1][r_loc] = make_int2(pw[2], pw[3]);
        sm_wq[buf][kb_load][2][r_loc] = make_int2(pw[4], pw[5]);
        sm_wq[buf][kb_load][3][r_loc] = make_int2(pw[6], pw[7]);
        sm_dw[buf][kb_load][r_loc] = pd;
        if (load_x) {
            sm_xq[buf][kb_load][0][r_loc] = make_int2(pxb.q[0], pxb.q[1]);
            sm_xq[buf][kb_load][1][r_loc] = make_int2(pxb.q[2], pxb.q[3]);
            sm_xq[buf][kb_load][2][r_loc] = make_int2(pxb.q[4], pxb.q[5]);
            sm_xq[buf][kb_load][3][r_loc] = make_int2(pxb.q[6], pxb.q[7]);
            sm_xd[buf][kb_load][r_loc] = pxb.d;
        }
    };
    if (nblk > 0) {
        prefetch_g(0);
        commit_lds(0);
        __syncthreads();
        for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                int src_a = rad_gfx11_src_a(col);
                int2 wl0 = sm_wq[cur][kb][0][m0 + src_a], wl1 = sm_wq[cur][kb][1][m0 + src_a];
                int2 wh0 = sm_wq[cur][kb][2][m0 + src_a], wh1 = sm_wq[cur][kb][3][m0 + src_a];
                wmma_i4_v a_lo = {wl0.x, wl0.y, wl1.x, wl1.y};
                wmma_i4_v a_hi = {wh0.x, wh0.y, wh1.x, wh1.y};
                int2 x0l0 = sm_xq[cur][kb][0][col], x0l1 = sm_xq[cur][kb][1][col];
                int2 x0h0 = sm_xq[cur][kb][2][col], x0h1 = sm_xq[cur][kb][3][col];
                wmma_i4_v b0_lo = {x0l0.x, x0l0.y, x0l1.x, x0l1.y};
                wmma_i4_v b0_hi = {x0h0.x, x0h0.y, x0h1.x, x0h1.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_lo, b0_lo, cv0);
                cv0 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_hi, b0_hi, cv0);
                float xd0 = sm_xd[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)cv0[i], acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l0 = sm_xq[cur][kb][0][16 + col], x1l1 = sm_xq[cur][kb][1][16 + col];
                    int2 x1h0 = sm_xq[cur][kb][2][16 + col], x1h1 = sm_xq[cur][kb][3][16 + col];
                    wmma_i4_v b1_lo = {x1l0.x, x1l0.y, x1l1.x, x1l1.y};
                    wmma_i4_v b1_hi = {x1h0.x, x1h0.y, x1h1.x, x1h1.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_lo, b1_lo, cv1);
                    cv1 = rad_wmma_i32_16x16x16_iu8_gfx11<true, true>(a_hi, b1_hi, cv1);
                    float xd1 = sm_xd[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)cv1[i], acc1[i]);
                    }
                }
#else
                int2 wl = sm_wq[cur][kb][half][m0 + col];
                int2 wh = sm_wq[cur][kb][2 + half][m0 + col];
                wmma_i2_v a_lo = {wl.x, wl.y};
                wmma_i2_v a_hi = {wh.x, wh.y};
                int2 x0l = sm_xq[cur][kb][half][col];
                int2 x0h = sm_xq[cur][kb][2 + half][col];
                wmma_i2_v b0_lo = {x0l.x, x0l.y};
                wmma_i2_v b0_hi = {x0h.x, x0h.y};
                wmma_i8_v cv0 = {0, 0, 0, 0, 0, 0, 0, 0};
                cv0 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b0_lo, cv0, false);
                cv0 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b0_hi, cv0, false);
                float xd0 = sm_xd[cur][kb][col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                    acc0[i] = fmaf(dw_i * xd0, (float)cv0[i], acc0[i]);
                }
                if constexpr (TWO_N) {
                    int2 x1l = sm_xq[cur][kb][half][16 + col];
                    int2 x1h = sm_xq[cur][kb][2 + half][16 + col];
                    wmma_i2_v b1_lo = {x1l.x, x1l.y};
                    wmma_i2_v b1_hi = {x1h.x, x1h.y};
                    wmma_i8_v cv1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv1 = rad_wmma_i32_16x16x16_iu8(true, a_lo, true, b1_lo, cv1, false);
                    cv1 = rad_wmma_i32_16x16x16_iu8(true, a_hi, true, b1_hi, cv1, false);
                    float xd1 = sm_xd[cur][kb][16 + col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm_dw[cur][kb][m0 + half * 8 + i];
                        acc1[i] = fmaf(dw_i * xd1, (float)cv1[i], acc1[i]);
                    }
                }
#endif
            }
            if (b0 + 2 < nblk) { commit_lds(nxt); __syncthreads(); }
        }
    }
    int r_w = (warp & 1) * 16 + half * 8;
    if (col < t_cnt) {
        if (warp < 2) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_g[col][r_w + i] = acc0[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_u[col][r_w + i] = acc0[i];
        }
    }
    if constexpr (TWO_N) {
        if (16 + col < t_cnt) {
            if (warp < 2) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_g[16 + col][r_w + i] = acc1[i];
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_u[16 + col][r_w + i] = acc1[i];
            }
        }
    }
    __syncthreads();
    for (int t = warp; t < t_cnt; t += 4) {
        float g = sm_g[t][lane], u = sm_u[t][lane];
        float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
        wg_store_q8_1_warp(act_q8 + (size_t)(t0 + t) * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
    }
}

extern "C" int rad_gemm_q4_0_wmma(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B) {
    static int wmma_min_b = -1;
    if (wmma_min_b < 0) {
        const char* ev = getenv("RAD_WMMA_MIN_B");
        wmma_min_b = (ev && ev[0]) ? atoi(ev) : 9;
    }
    if (B < wmma_min_b && (k & 31) == 0 && k >= 128) {
        return rad_gemm_q4_0_sudot4(s, W, Xq, Y, n, k, B);
    }
    int w8a8_min_b = rad_rocm_w8a8_min_b();
    if (B >= w8a8_min_b && (k & 31) == 0 && (n & 31) == 0 && rad_rocm_gemm_q4_w8a8(s, W, Xq, Y, n, k, B)) {
        return 0;
    }
    static int q4_twon_b32 = -1;
    if (q4_twon_b32 < 0) {
        const char* ev = getenv("RAD_Q4_WMMA_TWON_B32");
        q4_twon_b32 = (ev && ev[0] == '1') ? 1 : 0;
    }
    static int q4_m16_b32 = -1;
    if (q4_m16_b32 < 0) {
        const char* ev = getenv("RAD_WMMA_M16");
        q4_m16_b32 = (ev && ev[0] == '0') ? 0 : 1;
    }
    static int q4_m32_k8 = -1;
    if (q4_m32_k8 < 0) {
        const char* ev = getenv("RAD_M32_K8");
        q4_m32_k8 = (ev && ev[0] == '0') ? 0 : 1;
    }
    static int q4_regw = -1;
    if (q4_regw < 0) {
        const char* ev = getenv("RAD_WMMA_REGW");
        q4_regw = (ev && ev[0]) ? atoi(ev) : 1;
    }
    if (B <= 16) {
#if !RAD_ROCM_IS_GFX11
        if (q4_regw > 0 && (k & 255) == 0 && (n & 31) == 0 && k >= 512) {
            gemm_q4_0_wmma_b16_regw_k<<<dim3(n >> 5, 1), dim3(256), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
            return 0;
        }
#endif
        gemm_q4_0_wmma_b16_32_k<false><<<dim3((n + 63) / 64, 1), dim3(128), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
    } else if (B <= 64) {
        int gx = (n + 63) / 64;
#if !RAD_ROCM_IS_GFX11
        if (q4_regw > 0 && B <= 64 && (k & 255) == 0 && (n & 31) == 0 && n <= 2048 && k >= 512) {
            gemm_q4_0_wmma_b32_regw_k<<<dim3(n >> 5, (B + 31) / 32), dim3(256), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
            return 0;
        }
#endif
        if (!q4_twon_b32 && q4_m32_k8 && (k & 255) == 0 && n <= 2048 && k >= 512) {
            gemm_q4_0_wmma_b32_m32_k8_k<<<dim3((n + 31) / 32, (B + 31) / 32), dim3(256), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
        } else if (!q4_twon_b32 && q4_m16_b32 && n <= 2048 && k >= 512) {
            gemm_q4_0_wmma_b32_m16_k<<<dim3((n + 15) / 16, (B + 31) / 32), dim3(256), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
        } else if (!q4_twon_b32 && gx < 64) {
            gemm_q4_0_wmma_b32_m32_k<<<dim3((n + 31) / 32, (B + 31) / 32), dim3(256), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
        } else {
            gemm_q4_0_wmma_b16_32_k<true><<<dim3(gx, (B + 31) / 32), dim3(128), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
        }
    } else if (B <= 128 && n < 2048) {
        int gx = (n + 63) / 64;
        gemm_q4_0_wmma_b16_32_k<true><<<dim3(gx, (B + 31) / 32), dim3(128), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
    } else {
        gemm_q4_0_wmma64_k<<<dim3((B + 63) / 64, (n + 127) / 128), dim3(256), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
    }
    return 0;
}

extern "C" int rad_rocm_pair_q4_wmma_b16_32(hipStream_t s, const uint8_t* wa, const uint8_t* wb, const void* Xq, float* ya, float* yb, int n_a, int n_b, int k, int B) {
    if (B < 6 || B > 128 || (k & 31) != 0) return 1;
    static int pair_regw = -1;
    if (pair_regw < 0) {
        const char* ev = getenv("RAD_WMMA_REGW");
        pair_regw = (ev && ev[0]) ? atoi(ev) : 1;
    }
#if !RAD_ROCM_IS_GFX11
    if (pair_regw > 0 && B <= 16 && (k & 255) == 0 && (n_a & 31) == 0 && (n_b & 31) == 0) {
        pair_q4_0_wmma_b16_regw_k<<<dim3((n_a >> 5) + (n_b >> 5), 1), dim3(256), 0, s>>>(wa, wb, (const w_q8_1_blk*)Xq, ya, yb, n_a, n_b, k, B);
        return 0;
    }
    if (pair_regw > 0 && B > 16 && B <= 64 && (k & 255) == 0 && (n_a & 31) == 0 && (n_b & 31) == 0) {
        pair_q4_0_wmma_b32_regw_k<<<dim3((n_a >> 5) + (n_b >> 5), (B + 31) / 32), dim3(256), 0, s>>>(wa, wb, (const w_q8_1_blk*)Xq, ya, yb, n_a, n_b, k, B);
        return 0;
    }
#endif
    if (B > 32 && B <= 64 && n_a >= 2048 && n_b >= 2048) {
        gemm_q4_0_wmma64_k<<<dim3(1, (n_a + 127) / 128), dim3(256), 0, s>>>(wa, (const w_q8_1_blk*)Xq, ya, n_a, k, B);
        gemm_q4_0_wmma64_k<<<dim3(1, (n_b + 127) / 128), dim3(256), 0, s>>>(wb, (const w_q8_1_blk*)Xq, yb, n_b, k, B);
        return 0;
    }
    static int pair_m16 = -1;
    if (pair_m16 < 0) {
        const char* ev = getenv("RAD_PAIR_M16");
        pair_m16 = (ev && ev[0] == '1') ? 1 : 0;
    }
    static int pair_db = -1;
    if (pair_db < 0) {
        const char* ev = getenv("RAD_PAIR_DB");
        pair_db = (ev && ev[0] == '0') ? 0 : 1;
    }
    static int pair_k8 = -1;
    if (pair_k8 < 0) {
        const char* ev = getenv("RAD_PAIR_K8");
        pair_k8 = (ev && ev[0] == '0') ? 0 : 1;
    }
    int gx = (n_a + 63) / 64 + (n_b + 63) / 64;
    if (B <= 16) {
        pair_q4_0_wmma_b16_32_k<false><<<dim3(gx, 1), dim3(128), 0, s>>>(wa, wb, (const w_q8_1_blk*)Xq, ya, yb, n_a, n_b, k, B);
    } else if (B <= 64 && (k & 255) == 0 && pair_k8 && !pair_m16) {
        pair_q4_0_wmma_b32_k8_k<<<dim3(gx, (B + 31) / 32), dim3(256), 0, s>>>(wa, wb, (const w_q8_1_blk*)Xq, ya, yb, n_a, n_b, k, B);
    } else if (B <= 64 && (k & 127) == 0) {
        if (pair_m16) {
            int gx16 = (n_a + 15) / 16 + (n_b + 15) / 16;
            pair_q4_0_wmma_b32_m16_k<<<dim3(gx16, (B + 31) / 32), dim3(256), 0, s>>>(wa, wb, (const w_q8_1_blk*)Xq, ya, yb, n_a, n_b, k, B);
        } else if (pair_db) {
            pair_q4_0_wmma_b32_db_k<<<dim3(gx, (B + 31) / 32), dim3(256), 0, s>>>(wa, wb, (const w_q8_1_blk*)Xq, ya, yb, n_a, n_b, k, B);
        } else {
            pair_q4_0_wmma_b32_k<<<dim3(gx, (B + 31) / 32), dim3(256), 0, s>>>(wa, wb, (const w_q8_1_blk*)Xq, ya, yb, n_a, n_b, k, B);
        }
    } else {
        pair_q4_0_wmma_b16_32_k<true><<<dim3(gx, (B + 31) / 32), dim3(128), 0, s>>>(wa, wb, (const w_q8_1_blk*)Xq, ya, yb, n_a, n_b, k, B);
    }
    return 0;
}

extern "C" int rad_rocm_qkv_q4_wmma_b16_32(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* Xq, float* yq, float* yk, float* yv, int n_q, int n_kv, int k, int B) {
    if (B < 6 || B > 128 || (k & 31) != 0) return 1;
    static int qkv_regw = -1;
    if (qkv_regw < 0) {
        const char* ev = getenv("RAD_WMMA_REGW");
        qkv_regw = (ev && ev[0]) ? atoi(ev) : 1;
    }
#if !RAD_ROCM_IS_GFX11
    if (qkv_regw > 0 && B <= 16 && (k & 255) == 0 && (n_q & 31) == 0 && (n_kv & 31) == 0) {
        qkv_q4_0_wmma_b16_regw_k<<<dim3((n_q >> 5) + 2 * (n_kv >> 5), 1), dim3(256), 0, s>>>(wq, wk, wv, (const w_q8_1_blk*)Xq, yq, yk, yv, n_q, n_kv, k, B);
        return 0;
    }
    if (qkv_regw > 0 && B > 16 && B <= 64 && (k & 255) == 0 && (n_q & 31) == 0 && (n_kv & 31) == 0) {
        qkv_q4_0_wmma_b32_regw_k<<<dim3((n_q >> 5) + 2 * (n_kv >> 5), (B + 31) / 32), dim3(256), 0, s>>>(wq, wk, wv, (const w_q8_1_blk*)Xq, yq, yk, yv, n_q, n_kv, k, B);
        return 0;
    }
#endif
    if (B > 32 && B <= 64 && n_q >= 2048) {
        gemm_q4_0_wmma64_k<<<dim3(1, (n_q + 127) / 128), dim3(256), 0, s>>>(wq, (const w_q8_1_blk*)Xq, yq, n_q, k, B);
        int gkv = 2 * ((n_kv + 63) / 64);
        pair_q4_0_wmma_b16_32_k<true><<<dim3(gkv, (B + 31) / 32), dim3(128), 0, s>>>(wk, wv, (const w_q8_1_blk*)Xq, yk, yv, n_kv, n_kv, k, B);
        return 0;
    }
    static int qkv_m16 = -1;
    if (qkv_m16 < 0) {
        const char* ev = getenv("RAD_PAIR_M16");
        qkv_m16 = (ev && ev[0] == '1') ? 1 : 0;
    }
    static int qkv_db = -1;
    if (qkv_db < 0) {
        const char* ev = getenv("RAD_PAIR_DB");
        qkv_db = (ev && ev[0] == '0') ? 0 : 1;
    }
    static int qkv_k8 = -1;
    if (qkv_k8 < 0) {
        const char* ev = getenv("RAD_PAIR_K8");
        qkv_k8 = (ev && ev[0] == '0') ? 0 : 1;
    }
    int gx = (n_q + 63) / 64 + 2 * ((n_kv + 63) / 64);
    if (B <= 16) {
        qkv_q4_0_wmma_b16_32_k<false><<<dim3(gx, 1), dim3(128), 0, s>>>(wq, wk, wv, (const w_q8_1_blk*)Xq, yq, yk, yv, n_q, n_kv, k, B);
    } else if (B <= 64 && (k & 255) == 0 && qkv_k8 && !qkv_m16) {
        qkv_q4_0_wmma_b32_k8_k<<<dim3(gx, (B + 31) / 32), dim3(256), 0, s>>>(wq, wk, wv, (const w_q8_1_blk*)Xq, yq, yk, yv, n_q, n_kv, k, B);
    } else if (B <= 64 && (k & 127) == 0) {
        if (qkv_m16) {
            int gx16 = (n_q + 15) / 16 + 2 * ((n_kv + 15) / 16);
            qkv_q4_0_wmma_b32_m16_k<<<dim3(gx16, (B + 31) / 32), dim3(256), 0, s>>>(wq, wk, wv, (const w_q8_1_blk*)Xq, yq, yk, yv, n_q, n_kv, k, B);
        } else if (qkv_db) {
            qkv_q4_0_wmma_b32_db_k<<<dim3(gx, (B + 31) / 32), dim3(256), 0, s>>>(wq, wk, wv, (const w_q8_1_blk*)Xq, yq, yk, yv, n_q, n_kv, k, B);
        } else {
            qkv_q4_0_wmma_b32_k<<<dim3(gx, (B + 31) / 32), dim3(256), 0, s>>>(wq, wk, wv, (const w_q8_1_blk*)Xq, yq, yk, yv, n_q, n_kv, k, B);
        }
    } else {
        qkv_q4_0_wmma_b16_32_k<true><<<dim3(gx, (B + 31) / 32), dim3(128), 0, s>>>(wq, wk, wv, (const w_q8_1_blk*)Xq, yq, yk, yv, n_q, n_kv, k, B);
    }
    return 0;
}

extern "C" int rad_rocm_qkvg_q4_wmma_b16_32(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wg, const void* Xq, float* yq, float* yk, float* yv, float* yg, int n_q, int n_kv, int n_g, int k, int B) {
    if (B < 6 || B > 64 || (k & 31) != 0) return 1;
#if !RAD_ROCM_IS_GFX11
    static int qkv_regw = -1;
    if (qkv_regw < 0) {
        const char* ev = getenv("RAD_WMMA_REGW");
        qkv_regw = (ev && ev[0]) ? atoi(ev) : 1;
    }
    if (qkv_regw > 0 && B <= 16 && (k & 255) == 0 && (n_q & 31) == 0 && (n_kv & 31) == 0 && (n_g & 31) == 0) {
        qkvg_q4_0_wmma_b16_regw_k<<<dim3((n_q >> 5) + 2 * (n_kv >> 5) + (n_g >> 5), 1), dim3(256), 0, s>>>(wq, wk, wv, wg, (const w_q8_1_blk*)Xq, yq, yk, yv, yg, n_q, n_kv, n_g, k, B);
        return 0;
    }
    if (qkv_regw > 0 && B > 16 && B <= 64 && (k & 255) == 0 && (n_q & 31) == 0 && (n_kv & 31) == 0 && (n_g & 31) == 0) {
        qkvg_q4_0_wmma_b32_regw_k<<<dim3((n_q >> 5) + 2 * (n_kv >> 5) + (n_g >> 5), (B + 31) / 32), dim3(256), 0, s>>>(wq, wk, wv, wg, (const w_q8_1_blk*)Xq, yq, yk, yv, yg, n_q, n_kv, n_g, k, B);
        return 0;
    }
#endif
    int gx = (n_q + 63) / 64 + 2 * ((n_kv + 63) / 64) + (n_g + 63) / 64;
    if (B <= 16) {
        qkvg_q4_0_wmma_b16_32_k<false><<<dim3(gx, 1), dim3(128), 0, s>>>(wq, wk, wv, wg, (const w_q8_1_blk*)Xq, yq, yk, yv, yg, n_q, n_kv, n_g, k, B);
    } else {
        qkvg_q4_0_wmma_b16_32_k<true><<<dim3(gx, (B + 31) / 32), dim3(128), 0, s>>>(wq, wk, wv, wg, (const w_q8_1_blk*)Xq, yq, yk, yv, yg, n_q, n_kv, n_g, k, B);
    }
    return 0;
}

extern "C" int rad_rocm_gu_act_q4_wmma_b16_32(hipStream_t s, const uint8_t* wg, const uint8_t* wu, const void* Xq, void* act_q8, int n_ff, int k, int B, int act_kind) {
    if (B < 6 || B > 128 || (n_ff & 31) != 0 || (k & 31) != 0) return 1;
    int gx = (n_ff + 31) / 32;
    static int gu_nosplit = -1;
    if (gu_nosplit < 0) {
        const char* ev = getenv("RAD_GU_NOSPLIT");
        gu_nosplit = (ev && ev[0] == '1') ? 1 : 0;
    }
    if (!gu_nosplit && B <= 32 && n_ff <= 1024 && k >= 1024 && (k & 255) == 0) {
        int n_splits = (gx <= 16) ? 4 : 2;
        static int gu_n16 = -1;
        if (gu_n16 < 0) {
            const char* ev = getenv("RAD_GU_N16");
            gu_n16 = (ev && ev[0] == '0') ? 0 : 1;
        }
        if (gu_n16 && B > 16 && B <= 32 && (k & 127) == 0 && gx >= 16) {
            gu_act_q4_0_wmma_n16_k<<<dim3(gx, (B + 15) / 16), dim3(256), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, (w_q8_1_blk*)act_q8, n_ff, k, B, act_kind);
            return 0;
        }
        size_t need = (size_t)n_splits * 2u * (size_t)B * (size_t)n_ff * sizeof(float);
        hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
        bool capturing = (hipStreamIsCapturing(s, &cst) == hipSuccess && cst != hipStreamCaptureStatusNone);
        if (!capturing) {
            if (need > g_rocm_gu_part_cap) {
                size_t alloc = need > (2ULL << 20) ? need : (2ULL << 20);
                if (g_rocm_gu_part) (void)hipFree(g_rocm_gu_part);
                if (hipMalloc(&g_rocm_gu_part, alloc) == hipSuccess) g_rocm_gu_part_cap = alloc;
                else { g_rocm_gu_part = nullptr; g_rocm_gu_part_cap = 0; }
            }
            if (!g_rocm_gu_cnt) {
                if (hipMalloc(&g_rocm_gu_cnt, 256u * sizeof(unsigned int)) == hipSuccess) {
                    (void)hipMemset(g_rocm_gu_cnt, 0, 256u * sizeof(unsigned int));
                } else {
                    g_rocm_gu_cnt = nullptr;
                }
            }
        }
        static int gu_sp = -1;
        if (gu_sp < 0) {
            const char* ev = getenv("RAD_GU_SINGLE_PASS");
            gu_sp = (ev && ev[0] == '1') ? 1 : 0;
        }
        if (g_rocm_gu_part && need <= g_rocm_gu_part_cap) {
            unsigned int* cnt_ptr = (gu_sp && g_rocm_gu_cnt && gx <= 256) ? g_rocm_gu_cnt : nullptr;
            if (B <= 16) {
                gu_act_q4_0_wmma_splitk_k<false><<<dim3(gx, n_splits), dim3(128), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, g_rocm_gu_part, cnt_ptr, (w_q8_1_blk*)act_q8, n_ff, k, B, n_splits, act_kind);
            } else {
                gu_act_q4_0_wmma_splitk_k<true><<<dim3(gx, n_splits), dim3(256), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, g_rocm_gu_part, cnt_ptr, (w_q8_1_blk*)act_q8, n_ff, k, B, n_splits, act_kind);
            }
            if (!cnt_ptr) {
                gu_act_q4_splitk_reduce_q8_k<<<dim3(gx, (B + 3) / 4), dim3(128), 0, s>>>(g_rocm_gu_part, (w_q8_1_blk*)act_q8, n_ff, B, n_splits, act_kind);
            }
            return 0;
        }
    }
#if !RAD_ROCM_IS_GFX11
    if ((k & 127) == 0 && B <= 64 && (n_ff & 31) == 0) {
        static int gu_regw = -1;
        if (gu_regw < 0) {
            const char* ev = getenv("RAD_GU_REGW");
            gu_regw = (ev && ev[0] == '0') ? 0 : 1;
        }
        if (gu_regw) {
            if (B <= 16) {
                gu_act_q4_0_wmma_b32_regw_k<1><<<dim3(gx, 1), dim3(256), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, (w_q8_1_blk*)act_q8, n_ff, k, B, act_kind);
            } else if (B <= 32) {
                gu_act_q4_0_wmma_b32_regw_k<2><<<dim3(gx, 1), dim3(256), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, (w_q8_1_blk*)act_q8, n_ff, k, B, act_kind);
            } else if (B <= 48) {
                gu_act_q4_0_wmma_b32_regw_k<3><<<dim3(gx, 1), dim3(256), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, (w_q8_1_blk*)act_q8, n_ff, k, B, act_kind);
            } else {
                gu_act_q4_0_wmma_b32_regw_k<4><<<dim3(gx, 1), dim3(256), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, (w_q8_1_blk*)act_q8, n_ff, k, B, act_kind);
            }
            return 0;
        }
    }
#endif
    if (B <= 16) {
        gu_act_q4_0_wmma_b16_32_k<false><<<dim3(gx, (B + 15) / 16), dim3(128), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, (w_q8_1_blk*)act_q8, n_ff, k, B, act_kind);
    } else if ((k & 127) == 0) {
        gu_act_q4_0_wmma_b32_k<<<dim3(gx, (B + 31) / 32), dim3(256), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, (w_q8_1_blk*)act_q8, n_ff, k, B, act_kind);
    } else {
        gu_act_q4_0_wmma_b16_32_k<true><<<dim3(gx, (B + 31) / 32), dim3(128), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, (w_q8_1_blk*)act_q8, n_ff, k, B, act_kind);
    }
    return 0;
}

extern "C" int rad_rocm_gemm_q8_wmma_b16_32(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B) {
    if (B < 6 || B > 128 || (k & 31) != 0) return 1;
#if !RAD_ROCM_IS_GFX11
    static int q8_sk = -1;
    if (q8_sk < 0) {
        const char* ev = getenv("RAD_Q8_SK");
        q8_sk = (ev && ev[0] == '0') ? 0 : 1;
    }
    int n_tiles16 = (n + 15) / 16;
    if (q8_sk && B >= 12 && B <= 32 && n_tiles16 <= 32 && (k >> 5) >= 16 && rocm_ensure_q8_sk_bufs(s)) {
        int ks = (n_tiles16 <= 8) ? 8 : ((n_tiles16 <= 16) ? 4 : 2);
        if (ks * 4 > (k >> 5)) ks = (k >> 5) / 4;
        if (ks >= 2) {
            gemm_q8_0_wmma_b32_m16_sk_k<<<dim3(n_tiles16, ks), dim3(128), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, g_rocm_q8_sk_part, g_rocm_q8_sk_cnt, n, k, B, ks);
            return 0;
        }
    }
#endif
    int gx = (n + 63) / 64;
    if (B <= 16) {
        gemm_q8_0_wmma_b16_32_k<false><<<dim3(gx, 1), dim3(128), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
    } else if (gx < 64 && B <= 32) {
        gemm_q8_0_wmma_b32_m32_k<<<dim3((n + 31) / 32, (B + 31) / 32), dim3(128), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
    } else {
        gemm_q8_0_wmma_b16_32_k<true><<<dim3(gx, (B + 31) / 32), dim3(128), 0, s>>>(W, (const w_q8_1_blk*)Xq, Y, n, k, B);
    }
    return 0;
}

extern "C" int rad_rocm_pair_q8_wmma_b16_32(hipStream_t s, const uint8_t* wa, const uint8_t* wb, const void* Xq, float* ya, float* yb, int n_a, int n_b, int k, int B) {
    if (B < 6 || B > 128 || (k & 31) != 0) return 1;
    int gx = (n_a + 63) / 64 + (n_b + 63) / 64;
    if (B <= 16 || (gx < 64 && B <= 32)) {
        pair_q8_0_wmma_b16_32_k<false><<<dim3(gx, (B + 15) / 16), dim3(128), 0, s>>>(wa, wb, (const w_q8_1_blk*)Xq, ya, yb, n_a, n_b, k, B);
    } else {
        pair_q8_0_wmma_b16_32_k<true><<<dim3(gx, (B + 31) / 32), dim3(128), 0, s>>>(wa, wb, (const w_q8_1_blk*)Xq, ya, yb, n_a, n_b, k, B);
    }
    return 0;
}

extern "C" int rad_rocm_qkv_q8_wmma_b16_32(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const void* Xq, float* yq, float* yk, float* yv, int n_q, int n_kv, int k, int B) {
    if (B < 6 || B > 128 || (k & 31) != 0) return 1;
    int gx = (n_q + 63) / 64 + 2 * ((n_kv + 63) / 64);
    if (B <= 16 || (gx < 64 && B <= 32)) {
        qkv_q8_0_wmma_b16_32_k<false><<<dim3(gx, (B + 15) / 16), dim3(128), 0, s>>>(wq, wk, wv, (const w_q8_1_blk*)Xq, yq, yk, yv, n_q, n_kv, k, B);
    } else {
        qkv_q8_0_wmma_b16_32_k<true><<<dim3(gx, (B + 31) / 32), dim3(128), 0, s>>>(wq, wk, wv, (const w_q8_1_blk*)Xq, yq, yk, yv, n_q, n_kv, k, B);
    }
    return 0;
}

extern "C" int rad_rocm_gu_act_q8_wmma_b16_32(hipStream_t s, const uint8_t* wg, const uint8_t* wu, const void* Xq, void* act_q8, int n_ff, int k, int B, int act_kind) {
    if (B < 6 || B > 128 || (n_ff & 31) != 0 || (k & 31) != 0) return 1;
    int gx = (n_ff + 31) / 32;
    if (B <= 32) {
        gu_act_q8_0_wmma_b16_32_k<false><<<dim3(gx, (B + 15) / 16), dim3(128), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, (w_q8_1_blk*)act_q8, n_ff, k, B, act_kind);
    } else {
        gu_act_q8_0_wmma_b16_32_k<true><<<dim3(gx, (B + 31) / 32), dim3(128), 0, s>>>(wg, wu, (const w_q8_1_blk*)Xq, (w_q8_1_blk*)act_q8, n_ff, k, B, act_kind);
    }
    return 0;
}


extern "C" int rad_qkvrg_gemm_q4_wmma(hipStream_t s, const uint8_t* wq, const uint8_t* wk, const uint8_t* wv, const uint8_t* wr, const uint8_t* wg, const uint16_t* wsink, const uint16_t* wkdyn, const uint16_t* wvdyn, const void* Xq0, const void* Xq1, const void* Xq2, const float* X0, const float* X1, const float* X2, float* Q, float* K, float* V, float* R, float* G, float* S, float* Kdyn, float* Vdyn, int k, int q_dim, int kv_dim, int r_dim, int n_head, int dyn_dim, int B) {
    int qkv_rows = q_dim + kv_dim + kv_dim + r_dim + q_dim;
    if (B >= 48 && (q_dim & 127) == 0 && (kv_dim & 127) == 0 && (r_dim & 127) == 0) {
        qkvrg_gemm_q4_wmma64_k<<<dim3((B + 63) / 64, (qkv_rows + 127) / 128), dim3(256), 0, s>>>(wq, wk, wv, wr, wg, (const w_q8_1_blk*)Xq0, (const w_q8_1_blk*)Xq1, (const w_q8_1_blk*)Xq2, Q, K, V, R, G, k, q_dim, kv_dim, r_dim, B);
    } else {
        qkvrg_gemm_q4_wmma_k<<<dim3((qkv_rows + 63) / 64, (B + 31) / 32), dim3(128), 0, s>>>(wq, wk, wv, wr, wg, (const w_q8_1_blk*)Xq0, (const w_q8_1_blk*)Xq1, (const w_q8_1_blk*)Xq2, Q, K, V, R, G, k, q_dim, kv_dim, r_dim, B);
    }
    int sd_rows = n_head + 2 * dyn_dim;
    if (B > 64 && (k & 31) == 0 && n_head <= 32 && dyn_dim <= 32) {
        int n_parts = (dyn_dim > 0) ? 6 : ((n_head > 16) ? 2 : 1);
        sink_dyn_bf16_wmma_k<<<dim3(n_parts, (B + 63) / 64), dim3(128), 0, s>>>(wsink, wkdyn, wvdyn, X0, X1, X2, S, Kdyn, Vdyn, k, n_head, dyn_dim, B);
    } else if ((k & 3) == 0) {
        sink_dyn_bf16_smallb_k<<<dim3(sd_rows, (B + 7) / 8), dim3(256), 0, s>>>(wsink, wkdyn, wvdyn, X0, X1, X2, S, Kdyn, Vdyn, k, n_head, dyn_dim, B);
    } else {
        sink_dyn_bf16_k<<<dim3((sd_rows + 3) / 4, (B + 7) / 8), dim3(128), 0, s>>>(wsink, wkdyn, wvdyn, X0, X1, X2, S, Kdyn, Vdyn, k, n_head, dyn_dim, B);
    }
    return 0;
}


extern "C" int rad_moe_gu_q4_0_wmma(hipStream_t s, const uint8_t* W, const float* scales, const void* Xq, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, float* act_out, int n_ff, int k, int n_used, float beta, float lb, int B) {
    int gy = (B * n_used < 128) ? (B * n_used) : 128;
    int gz = (B >= 512) ? 6 : ((B >= 128) ? 2 : 1);
    moe_gu_q4_0_wmma_k<<<dim3((n_ff + 63) / 64, gy, gz), dim3(256), 0, s>>>(W, scales, (const w_q8_1_blk*)Xq, exp_counts, exp_offsets, tok_sorted, slot_sorted, act_out, n_ff, k, n_used, beta, lb);
    return 0;
}


extern "C" int rad_moe_gu_q4_0_wmma_to_q8(hipStream_t s, const uint8_t* W, const float* scales, const void* Xq, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, void* act_q, int n_ff, int k, int n_used, float beta, float lb, int B) {
    int gy = (B * n_used < 128) ? (B * n_used) : 128;
    int gz = (B >= 512) ? 6 : ((B >= 128) ? 2 : 1);
    moe_gu_q4_0_wmma_q8_k<<<dim3((n_ff + 63) / 64, gy, gz), dim3(256), 0, s>>>(W, scales, (const w_q8_1_blk*)Xq, exp_counts, exp_offsets, tok_sorted, slot_sorted, (w_q8_1_blk*)act_q, n_ff, k, n_used, beta, lb);
    return 0;
}


extern "C" int rad_moe_dn_q4_0_wmma(hipStream_t s, const uint8_t* W, const void* act_q, const int* exp_counts, const int* exp_offsets, const int* tok_sorted, const int* slot_sorted, const float* wt_sorted, float* moe_slots, float* y_out, int n_embd, int n_ff, int n_used, int B) {
    int gy = (B * n_used < 128) ? (B * n_used) : 128;
    int gz = (B >= 512) ? 6 : ((B >= 128) ? 2 : 1);
    __half* hslots = reinterpret_cast<__half*>(moe_slots);
    moe_dn_q4_0_wmma_k<<<dim3((n_embd + 127) / 128, gy, gz), dim3(256), 0, s>>>(W, (const w_q8_1_blk*)act_q, exp_counts, exp_offsets, tok_sorted, slot_sorted, wt_sorted, hslots, n_embd, n_ff, n_used);
    reduce_moe_slots_k<<<dim3(((n_embd >> 2) + 255) / 256, B), dim3(256), 0, s>>>(hslots, y_out, n_embd, n_used);
    return 0;
}


extern "C" const __half* rad_rocm_get_cached_w16_ptr(hipStream_t s, const float* W, int n, int k);

template <int BM, int BN>
__launch_bounds__(128, 3)
__global__ void gemm_f16w_wmma_tiled_db_k(const __half* __restrict__ W16,
                                          const float* __restrict__ X,
                                          float* __restrict__ Y,
                                          int n, int k, int B) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int row0 = blockIdx.x * BM;
    int t0 = blockIdx.y * BN;
    if (row0 >= n || t0 >= B) return;

    __shared__ __align__(16) _Float16 sm_w[2][BM][40];
    __shared__ __align__(16) _Float16 sm_x[2][BN][40];

    int k4 = tid & 7;
    int r_step = tid >> 3;
    int k4_total = k >> 2;
    const uint2* W2 = reinterpret_cast<const uint2*>(W16);
    const float4* X4 = reinterpret_cast<const float4*>(X);

    constexpr int WM = BM / 32;
    constexpr int WN = BN / 32;
    int m_base = wm * (BM / 2);
    int n_base = wn * (BN / 2);
    wmma_f8_v acc[WM][WN];
#pragma unroll
    for (int im = 0; im < WM; ++im) {
#pragma unroll
        for (int in = 0; in < WN; ++in) {
            acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    uint2 pw[BM / 16];
    float4 px[BN / 16];
    auto prefetch_k = [&](int kk4) {
#pragma unroll
        for (int s = 0; s < BM / 16; ++s) {
            int rg = min(row0 + s * 16 + r_step, n - 1);
            pw[s] = W2[(size_t)rg * k4_total + kk4 + k4];
        }
#pragma unroll
        for (int s = 0; s < BN / 16; ++s) {
            int tg = min(t0 + s * 16 + r_step, B - 1);
            px[s] = X4[(size_t)tg * k4_total + kk4 + k4];
        }
    };
    auto commit_k = [&](int buf) {
#pragma unroll
        for (int s = 0; s < BM / 16; ++s) {
            int r = s * 16 + r_step;
            *reinterpret_cast<uint2*>(&sm_w[buf][r][k4 * 4]) = pw[s];
        }
#pragma unroll
        for (int s = 0; s < BN / 16; ++s) {
            int t = s * 16 + r_step;
            __half2 h0 = __float22half2_rn(make_float2(px[s].x, px[s].y));
            __half2 h1 = __float22half2_rn(make_float2(px[s].z, px[s].w));
            *reinterpret_cast<uint2*>(&sm_x[buf][t][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
    };

    prefetch_k(0);
    commit_k(0);
    __syncthreads();
    for (int kk4 = 0, step = 0; kk4 < k4_total; kk4 += 8, ++step) {
        int cb = step & 1, nb = cb ^ 1;
        if (kk4 + 8 < k4_total) prefetch_k(kk4 + 8);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16 + half * 8;
            wmma_h8_v av[WM];
            wmma_h8_v bv[WN];
#pragma unroll
            for (int im = 0; im < WM; ++im) av[im] = *reinterpret_cast<const wmma_h8_v*>(&sm_w[cb][m_base + im * 16 + col][koff]);
#pragma unroll
            for (int in = 0; in < WN; ++in) bv[in] = *reinterpret_cast<const wmma_h8_v*>(&sm_x[cb][n_base + in * 16 + col][koff]);
#pragma unroll
            for (int im = 0; im < WM; ++im) {
#pragma unroll
                for (int in = 0; in < WN; ++in) acc[im][in] = rad_wmma_f32_16x16x16_f16(av[im], bv[in], acc[im][in]);
            }
        }
        if (kk4 + 8 < k4_total) { commit_k(nb); __syncthreads(); }
    }

    bool aligned4 = ((n & 3) == 0);
#pragma unroll
    for (int in = 0; in < WN; ++in) {
        int gt = t0 + n_base + in * 16 + col;
        if (gt < B) {
            float* yt = Y + (size_t)gt * n;
#pragma unroll
            for (int im = 0; im < WM; ++im) {
                int r0 = row0 + m_base + im * 16 + half * 8;
                if (aligned4 && r0 + 8 <= n) {
                    *reinterpret_cast<float4*>(yt + r0) = make_float4(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
                    *reinterpret_cast<float4*>(yt + r0 + 4) = make_float4(acc[im][in][4], acc[im][in][5], acc[im][in][6], acc[im][in][7]);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (r0 + i < n) yt[r0 + i] = acc[im][in][i];
                    }
                }
            }
        }
    }
}

__launch_bounds__(128, 4)
__global__ void gemm_f16w_wmma_splitk32_k(const __half* __restrict__ W16,
                                          const float* __restrict__ X,
                                          float* __restrict__ Y,
                                          int n, int k, int B, int gz) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int row0 = blockIdx.x * 32;
    int t0 = blockIdx.y * 32;
    int sp = blockIdx.z;
    if (row0 >= n || t0 >= B) return;
    int k4_total = k >> 2;
    int k4_chunk = ((k4_total / gz) & ~7);
    int kk4_beg = sp * k4_chunk;
    int kk4_end = (sp + 1 == gz) ? k4_total : (kk4_beg + k4_chunk);
    if (kk4_beg >= kk4_end) return;
    __shared__ __align__(16) _Float16 sm_w[2][32][40];
    __shared__ __align__(16) _Float16 sm_x[2][32][40];
    int k4 = tid & 7;
    int r_step = tid >> 3;
    const uint2* W2 = reinterpret_cast<const uint2*>(W16);
    const float4* X4 = reinterpret_cast<const float4*>(X);
    int m_base = wm * 16;
    int n_base = wn * 16;
    wmma_f8_v acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint2 pw0, pw1;
    float4 px0, px1;
    auto prefetch_k = [&](int kk4) {
        pw0 = W2[(size_t)min(row0 + r_step, n - 1) * k4_total + kk4 + k4];
        pw1 = W2[(size_t)min(row0 + 16 + r_step, n - 1) * k4_total + kk4 + k4];
        px0 = X4[(size_t)min(t0 + r_step, B - 1) * k4_total + kk4 + k4];
        px1 = X4[(size_t)min(t0 + 16 + r_step, B - 1) * k4_total + kk4 + k4];
    };
    auto commit_k = [&](int buf) {
        *reinterpret_cast<uint2*>(&sm_w[buf][r_step][k4 * 4]) = pw0;
        *reinterpret_cast<uint2*>(&sm_w[buf][16 + r_step][k4 * 4]) = pw1;
        __half2 h0 = __float22half2_rn(make_float2(px0.x, px0.y));
        __half2 h1 = __float22half2_rn(make_float2(px0.z, px0.w));
        *reinterpret_cast<uint2*>(&sm_x[buf][r_step][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        h0 = __float22half2_rn(make_float2(px1.x, px1.y));
        h1 = __float22half2_rn(make_float2(px1.z, px1.w));
        *reinterpret_cast<uint2*>(&sm_x[buf][16 + r_step][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
    };
    prefetch_k(kk4_beg);
    commit_k(0);
    __syncthreads();
    for (int kk4 = kk4_beg, step = 0; kk4 < kk4_end; kk4 += 8, ++step) {
        int cb = step & 1, nb = cb ^ 1;
        if (kk4 + 8 < kk4_end) prefetch_k(kk4 + 8);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16 + half * 8;
            wmma_h8_v av = *reinterpret_cast<const wmma_h8_v*>(&sm_w[cb][m_base + col][koff]);
            wmma_h8_v bv = *reinterpret_cast<const wmma_h8_v*>(&sm_x[cb][n_base + col][koff]);
            acc = rad_wmma_f32_16x16x16_f16(av, bv, acc);
        }
        if (kk4 + 8 < kk4_end) {
            commit_k(nb);
            __syncthreads();
        }
    }
    int gt = t0 + n_base + col;
    if (gt < B) {
        float* yt = Y + (size_t)gt * n;
        int r0 = row0 + m_base + half * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (r0 + i < n) atomicAdd(yt + r0 + i, acc[i]);
        }
    }
}

__launch_bounds__(128, 3)
__global__ void gemm_f16w_wmma_pair64_db_k(
    const __half* __restrict__ Wa16, const __half* __restrict__ Wb16,
    const float* __restrict__ X, float* __restrict__ Ya, float* __restrict__ Yb,
    int n_a, int n_b, int k, int B)
{
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int t0 = blockIdx.x * 64;
    if (t0 >= B) return;
    __shared__ __align__(16) _Float16 sm_w[2][64][40];
    __shared__ __align__(16) _Float16 sm_x[2][64][40];
    int k4 = tid & 7;
    int r_step = tid >> 3;
    int k4_total = k >> 2;
    const uint2* Wa2 = reinterpret_cast<const uint2*>(Wa16);
    const uint2* Wb2 = reinterpret_cast<const uint2*>(Wb16);
    const float4* X4 = reinterpret_cast<const float4*>(X);
    int m_base = wm * 32;
    int n_base = wn * 32;
    wmma_f8_v acc[2][2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int in = 0; in < 2; ++in) acc[im][in] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    uint2 pw[4];
    float4 px[4];
    auto prefetch_k = [&](int kk4) {
        pw[0] = Wa2[(size_t)min(r_step, n_a - 1) * k4_total + kk4 + k4];
        pw[1] = Wa2[(size_t)min(16 + r_step, n_a - 1) * k4_total + kk4 + k4];
        pw[2] = Wb2[(size_t)min(r_step, n_b - 1) * k4_total + kk4 + k4];
        pw[3] = Wb2[(size_t)min(16 + r_step, n_b - 1) * k4_total + kk4 + k4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int tg = min(t0 + s * 16 + r_step, B - 1);
            px[s] = X4[(size_t)tg * k4_total + kk4 + k4];
        }
    };
    auto commit_k = [&](int buf) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            *reinterpret_cast<uint2*>(&sm_w[buf][s * 16 + r_step][k4 * 4]) = pw[s];
            __half2 h0 = __float22half2_rn(make_float2(px[s].x, px[s].y));
            __half2 h1 = __float22half2_rn(make_float2(px[s].z, px[s].w));
            *reinterpret_cast<uint2*>(&sm_x[buf][s * 16 + r_step][k4 * 4]) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
        }
    };
    prefetch_k(0);
    commit_k(0);
    __syncthreads();
    for (int kk4 = 0, step = 0; kk4 < k4_total; kk4 += 8, ++step) {
        int cb = step & 1, nb = cb ^ 1;
        if (kk4 + 8 < k4_total) prefetch_k(kk4 + 8);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16 + half * 8;
            wmma_h8_v av[2], bv[2];
#pragma unroll
            for (int im = 0; im < 2; ++im) av[im] = *reinterpret_cast<const wmma_h8_v*>(&sm_w[cb][m_base + im * 16 + col][koff]);
#pragma unroll
            for (int in = 0; in < 2; ++in) bv[in] = *reinterpret_cast<const wmma_h8_v*>(&sm_x[cb][n_base + in * 16 + col][koff]);
#pragma unroll
            for (int im = 0; im < 2; ++im) {
#pragma unroll
                for (int in = 0; in < 2; ++in) acc[im][in] = rad_wmma_f32_16x16x16_f16(av[im], bv[in], acc[im][in]);
            }
        }
        if (kk4 + 8 < k4_total) { commit_k(nb); __syncthreads(); }
    }
    float* Ydst = (wm == 0) ? Ya : Yb;
    int n_out = (wm == 0) ? n_a : n_b;
    bool aligned4 = ((n_out & 3) == 0);
#pragma unroll
    for (int in = 0; in < 2; ++in) {
        int gt = t0 + n_base + in * 16 + col;
        if (gt < B) {
            float* yt = Ydst + (size_t)gt * n_out;
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = im * 16 + half * 8;
                if (aligned4 && r0 + 8 <= n_out) {
                    *reinterpret_cast<float4*>(yt + r0) = make_float4(acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
                    *reinterpret_cast<float4*>(yt + r0 + 4) = make_float4(acc[im][in][4], acc[im][in][5], acc[im][in][6], acc[im][in][7]);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (r0 + i < n_out) yt[r0 + i] = acc[im][in][i];
                    }
                }
            }
        }
    }
}

extern "C" int rad_rocm_try_gemm_f32_w16_pair_wmma(
    hipStream_t s, const float* wa, const float* wb, const float* X,
    float* ya, float* yb, int n_a, int n_b, int k, int B)
{
    if (B < 128 || n_a < 1 || n_a > 32 || n_b < 1 || n_b > 32 || (k & 31) != 0 || k < 512) return 0;
    if ((((uintptr_t)X) & 15u) != 0u) return 0;
    const __half* w16a = rad_rocm_get_cached_w16_ptr(s, wa, n_a, k);
    const __half* w16b = w16a ? rad_rocm_get_cached_w16_ptr(s, wb, n_b, k) : nullptr;
    if (!w16a || !w16b) return 0;
    gemm_f16w_wmma_pair64_db_k<<<dim3((B + 63) / 64), dim3(128), 0, s>>>(w16a, w16b, X, ya, yb, n_a, n_b, k, B);
    return 1;
}

extern "C" int rad_gemm_f32_wmma(hipStream_t s, const float* W, const float* X, float* Y, int n, int k, int B) {
    if (B >= 8 && (k & 31) == 0 && ((((uintptr_t)W | (uintptr_t)X) & 15u) == 0u)) {
        if (B < 128 && n <= 256 && k >= 1024 && (k & 255) == 0) {
            int gz = (n <= 64) ? 16 : 8;
            (void)hipMemsetAsync(Y, 0, (size_t)B * (size_t)n * sizeof(float), s);
            const __half* w16 = rad_rocm_get_cached_w16_ptr(s, W, n, k);
            if (w16 != nullptr) {
                gemm_f16w_wmma_splitk32_k<<<dim3((n + 31) / 32, (B + 31) / 32, gz), dim3(128), 0, s>>>(w16, X, Y, n, k, B, gz);
                return 0;
            }
            gemm_f32_wmma_splitk32_k<<<dim3((n + 31) / 32, (B + 31) / 32, gz), dim3(128), 0, s>>>(W, X, Y, n, k, B, gz);
            return 0;
        }
        if (B >= 128) {
            const __half* w16 = (n <= 1024 && k >= 512) ? rad_rocm_get_cached_w16_ptr(s, W, n, k) : nullptr;
            if (w16 != nullptr) {
                if (n > 32) {
                    gemm_f16w_wmma_tiled_db_k<64, 64><<<dim3((n + 63) / 64, (B + 63) / 64), dim3(128), 0, s>>>(w16, X, Y, n, k, B);
                } else {
                    gemm_f16w_wmma_tiled_db_k<32, 64><<<dim3((n + 31) / 32, (B + 63) / 64), dim3(128), 0, s>>>(w16, X, Y, n, k, B);
                }
                return 0;
            }
            if (n > 32) {
                gemm_f32_wmma_tiled_db_k<64, 64><<<dim3((n + 63) / 64, (B + 63) / 64), dim3(128), 0, s>>>(W, X, Y, n, k, B);
            } else {
                gemm_f32_wmma_tiled_db_k<32, 64><<<dim3((n + 31) / 32, (B + 63) / 64), dim3(128), 0, s>>>(W, X, Y, n, k, B);
            }
            return 0;
        }
        if (B >= 9) {
            gemm_f32_wmma_tiled_k<32, 32><<<dim3((n + 31) / 32, (B + 31) / 32), dim3(128), 0, s>>>(W, X, Y, n, k, B);
            return 0;
        }
    }
    gemm_f32_wmma_k<<<dim3((n + 15) / 16, (B + 15) / 16), dim3(128), 0, s>>>(W, X, Y, n, k, B);
    return 0;
}


extern "C" int rad_loop_ctrl_down_wmma(hipStream_t s, const float* cur0, const float* cur1, const float* cur2, const float* msgs, const float* wd0, const float* wd1, const float* wd2, float* h_buf, int n_embd, int rank, int max_B, int B, int n_ctrl) {
    loop_ctrl_down_wmma_k<<<dim3((rank + 31) / 32, n_ctrl, (B + 31) / 32), dim3(128), 0, s>>>(cur0, cur1, cur2, msgs, wd0, wd1, wd2, h_buf, n_embd, rank, max_B, B);
    return 0;
}


extern "C" int rad_loop_ctrl_up_wmma(hipStream_t s, const float* cur0, const float* cur1, const float* cur2, const float* msgs, const float* h_buf, const float* wg0, const float* wg1, const float* wg2, const float* wf0, const float* wf1, const float* wf2, float* out0, float* out1, float* out2, int n_embd, int rank, int max_B, int B, int n_ctrl) {
    loop_ctrl_up_wmma_k<<<dim3((n_embd + 63) / 64, n_ctrl, (B + 31) / 32), dim3(128), 0, s>>>(cur0, cur1, cur2, msgs, h_buf, wg0, wg1, wg2, wf0, wf1, wf2, out0, out1, out2, n_embd, rank, max_B, B);
    return 0;
}
