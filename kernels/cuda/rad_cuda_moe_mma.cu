#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <mma.h>
#include <cstdint>
#include <cmath>

extern "C" cublasHandle_t rad_cuda_cublas_handle(cudaStream_t s);

using namespace nvcuda;

struct q8_1_blk_mm {
    float d;
    int s;
    int32_t q[8];
};

static __device__ __forceinline__ size_t mm_q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
}

static __device__ __forceinline__ float mm_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ float mm_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ int mm_warp_isum(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ void mm_store_q8_1_warp(q8_1_blk_mm* dst, float v, int lane) {
    float amax = mm_warp_max(fabsf(v));
    float d = amax / 127.0f;
    float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv_q);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    int qsum = mm_warp_isum(qi);
    reinterpret_cast<int8_t*>(dst->q)[lane] = (int8_t)qi;
    if (lane == 0) {
        dst->d = d;
        dst->s = qsum;
    }
}

static __device__ __forceinline__ uint32_t mm_q4_lo_to_s8x4(uint32_t u) {
    uint32_t n = u & 0x0f0f0f0fu;
    uint32_t neg = (~n) & 0x08080808u;
    return (n ^ 0x08080808u) | (neg * 0x1eu);
}

static __device__ __forceinline__ uint32_t mm_q4_hi_to_s8x4(uint32_t u) {
    uint32_t n = (u >> 4) & 0x0f0f0f0fu;
    uint32_t neg = (~n) & 0x08080808u;
    return (n ^ 0x08080808u) | (neg * 0x1eu);
}

static __device__ __forceinline__ float mm_act(float g, int act_kind) {
    return (act_kind == 1)
        ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))))
        : (g / (1.0f + __expf(-g)));
}

static bool mm_has_sm80() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            cached = (maj >= 8) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached != 0;
}

__global__ void cu_moe_gu_act_wmma_q4_0_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const q8_1_blk_mm* __restrict__ xq,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    q8_1_blk_mm* __restrict__ act_q8,
    int n_ff, int k_dim, int topk, int act_kind)
{
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 64;
    if (row_base >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nblk = k_dim >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = mm_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg_e = w_gate_exps + (size_t)eid * ebytes;
    const uint8_t* wu_e = w_up_exps + (size_t)eid * ebytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;
    const uint8_t* wg_r = wg_e + (size_t)(row_base + r_l) * rbytes;
    const uint8_t* wu_r = wu_e + (size_t)(row_base + r_l) * rbytes;
    const uint16_t* gd_r = reinterpret_cast<const uint16_t*>(wg_r + (size_t)nblk * 16u);
    const uint16_t* ud_r = reinterpret_cast<const uint16_t*>(wu_r + (size_t)nblk * 16u);

    __shared__ int sm_pairs[64];
    __shared__ union {
        struct {
            uint32_t wg[64][17];
            uint32_t wu[64][17];
            uint16_t gd[64][5];
            uint16_t ud[64][5];
            uint32_t xq[64][33];
            float xd[64][5];
        } inp;
        float act[64][65];
    } sm;

    for (int cur = p0; cur < p1; cur += 64) {
        int cnt = min(64, p1 - cur);
        if (tid < 64) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float ag0[4], ag1[4], ag2[4], ag3[4], au0[4], au1[4], au2[4], au3[4];
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            ag0[ti] = 0.0f; ag1[ti] = 0.0f; ag2[ti] = 0.0f; ag3[ti] = 0.0f;
            au0[ti] = 0.0f; au1[ti] = 0.0f; au2[ti] = 0.0f; au3[ti] = 0.0f;
        }
        int tok_l = (r_l < cnt) ? (sm_pairs[r_l] / topk) : 0;
        bool active_w = (wn == 0 || cnt > 32);

        for (int b0 = 0; b0 < nblk; b0 += 4) {
            int nb = min(4, nblk - b0);
            if (c_l < nb) {
                int bi = b0 + c_l;
                uint4 qg = reinterpret_cast<const uint4*>(wg_r)[bi];
                uint4 qu = reinterpret_cast<const uint4*>(wu_r)[bi];
                uint32_t* dgp = &sm.inp.wg[r_l][c_l * 4];
                uint32_t* dup = &sm.inp.wu[r_l][c_l * 4];
                dgp[0] = qg.x; dgp[1] = qg.y; dgp[2] = qg.z; dgp[3] = qg.w;
                dup[0] = qu.x; dup[1] = qu.y; dup[2] = qu.z; dup[3] = qu.w;
                sm.inp.gd[r_l][c_l] = gd_r[bi];
                sm.inp.ud[r_l][c_l] = ud_r[bi];
                uint32_t* xp = &sm.inp.xq[r_l][c_l * 8];
                if (r_l < cnt) {
                    const q8_1_blk_mm& xb = xq[(size_t)tok_l * nblk + bi];
                    const uint2* q2 = reinterpret_cast<const uint2*>(xb.q);
                    uint2 v0 = q2[0], v1 = q2[1], v2 = q2[2], v3 = q2[3];
                    xp[0] = v0.x; xp[1] = v0.y; xp[2] = v1.x; xp[3] = v1.y;
                    xp[4] = v2.x; xp[5] = v2.y; xp[6] = v3.x; xp[7] = v3.y;
                    sm.inp.xd[r_l][c_l] = xb.d;
                } else {
                    xp[0] = 0; xp[1] = 0; xp[2] = 0; xp[3] = 0;
                    xp[4] = 0; xp[5] = 0; xp[6] = 0; xp[7] = 0;
                    sm.inp.xd[r_l][c_l] = 0.0f;
                }
            }
            __syncthreads();
            if (active_w) {
                for (int bk = 0; bk < nb; ++bk) {
                    uint32_t ug0 = sm.inp.wg[wr0][bk * 4 + tid4];
                    uint32_t ug1 = sm.inp.wg[wr1][bk * 4 + tid4];
                    uint32_t ga0 = mm_q4_lo_to_s8x4(ug0), ga1 = mm_q4_lo_to_s8x4(ug1);
                    uint32_t ga2 = mm_q4_hi_to_s8x4(ug0), ga3 = mm_q4_hi_to_s8x4(ug1);
                    float dg0 = __half2float(__ushort_as_half(sm.inp.gd[wr0][bk]));
                    float dg1 = __half2float(__ushort_as_half(sm.inp.gd[wr1][bk]));
                    uint32_t uu0 = sm.inp.wu[wr0][bk * 4 + tid4];
                    uint32_t uu1 = sm.inp.wu[wr1][bk * 4 + tid4];
                    uint32_t ua0 = mm_q4_lo_to_s8x4(uu0), ua1 = mm_q4_lo_to_s8x4(uu1);
                    uint32_t ua2 = mm_q4_hi_to_s8x4(uu0), ua3 = mm_q4_hi_to_s8x4(uu1);
                    float du0 = __half2float(__ushort_as_half(sm.inp.ud[wr0][bk]));
                    float du1 = __half2float(__ushort_as_half(sm.inp.ud[wr1][bk]));
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti) {
                        int tb = wn * 32 + ti * 8;
                        uint32_t b0_r = sm.inp.xq[tb + gid][bk * 8 + tid4];
                        uint32_t b1_r = sm.inp.xq[tb + gid][bk * 8 + tid4 + 4];
                        float xd0 = sm.inp.xd[tb + tid4 * 2][bk];
                        float xd1 = sm.inp.xd[tb + tid4 * 2 + 1][bk];
                        int32_t c0, c1, c2, c3;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                            : "r"(ga0), "r"(ga1), "r"(ga2), "r"(ga3), "r"(b0_r), "r"(b1_r),
                              "r"(0), "r"(0), "r"(0), "r"(0));
                        ag0[ti] = fmaf((float)c0, dg0 * xd0, ag0[ti]);
                        ag1[ti] = fmaf((float)c1, dg0 * xd1, ag1[ti]);
                        ag2[ti] = fmaf((float)c2, dg1 * xd0, ag2[ti]);
                        ag3[ti] = fmaf((float)c3, dg1 * xd1, ag3[ti]);
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                            : "r"(ua0), "r"(ua1), "r"(ua2), "r"(ua3), "r"(b0_r), "r"(b1_r),
                              "r"(0), "r"(0), "r"(0), "r"(0));
                        au0[ti] = fmaf((float)c0, du0 * xd0, au0[ti]);
                        au1[ti] = fmaf((float)c1, du0 * xd1, au1[ti]);
                        au2[ti] = fmaf((float)c2, du1 * xd0, au2[ti]);
                        au3[ti] = fmaf((float)c3, du1 * xd1, au3[ti]);
                    }
                }
            }
            __syncthreads();
        }
        if (active_w) {
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int t0 = wn * 32 + ti * 8 + tid4 * 2;
                int t1 = t0 + 1;
                if (t0 < cnt) {
                    sm.act[t0][wr0] = mm_act(ag0[ti], act_kind) * au0[ti];
                    sm.act[t0][wr1] = mm_act(ag2[ti], act_kind) * au2[ti];
                }
                if (t1 < cnt) {
                    sm.act[t1][wr0] = mm_act(ag1[ti], act_kind) * au1[ti];
                    sm.act[t1][wr1] = mm_act(ag3[ti], act_kind) * au3[ti];
                }
            }
        }
        __syncthreads();
        for (int m = wid; m < cnt; m += 8) {
            int pr = sm_pairs[m];
            mm_store_q8_1_warp(act_q8 + (size_t)pr * ff_nblk + (size_t)n_tile * 2u, sm.act[m][lane], lane);
            mm_store_q8_1_warp(act_q8 + (size_t)pr * ff_nblk + (size_t)n_tile * 2u + 1u, sm.act[m][32 + lane], lane);
        }
        __syncthreads();
    }
#else
    int r_ld = tid >> 2, c_ld = tid & 3;
    const uint8_t* wg_r = wg_e + (size_t)(row_base + r_ld) * rbytes;
    const uint8_t* wu_r = wu_e + (size_t)(row_base + r_ld) * rbytes;
    const __half* gd_r = reinterpret_cast<const __half*>(wg_r + (size_t)nblk * 16u);
    const __half* ud_r = reinterpret_cast<const __half*>(wu_r + (size_t)nblk * 16u);
    __shared__ __half sm_x[16][40], sm_wg[64][40], sm_wu[64][40];
    __shared__ float sm_g[16][64], sm_u[16][64];
    __shared__ int sm_pairs[16];
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_g, acc_u;
        wmma::fill_fragment(acc_g, 0.0f); wmma::fill_fragment(acc_u, 0.0f);
        int tok_ld = (r_ld < cnt) ? (sm_pairs[r_ld] / topk) : 0;
        for (int bi = 0; bi < nblk; ++bi) {
            uint32_t pg = reinterpret_cast<const uint32_t*>(wg_r + (size_t)bi * 16u)[c_ld];
            uint32_t pu = reinterpret_cast<const uint32_t*>(wu_r + (size_t)bi * 16u)[c_ld];
            float dg = __half2float(gd_r[bi]), du = __half2float(ud_r[bi]);
            for (int j = 0; j < 4; ++j) {
                uint8_t bg = (uint8_t)((pg >> (j * 8)) & 0xFFu), bu = (uint8_t)((pu >> (j * 8)) & 0xFFu);
                sm_wg[r_ld][c_ld * 4 + j] = __float2half((float)((int)(bg & 0xFu) - 8) * dg);
                sm_wg[r_ld][16 + c_ld * 4 + j] = __float2half((float)((int)(bg >> 4) - 8) * dg);
                sm_wu[r_ld][c_ld * 4 + j] = __float2half((float)((int)(bu & 0xFu) - 8) * du);
                sm_wu[r_ld][16 + c_ld * 4 + j] = __float2half((float)((int)(bu >> 4) - 8) * du);
            }
            if (r_ld < 16) {
                for (int j = 0; j < 4; ++j) {
                    if (r_ld < cnt) {
                        const q8_1_blk_mm& xb = xq[(size_t)tok_ld * nblk + bi];
                        sm_x[r_ld][c_ld * 4 + j] = __float2half(xb.d * (float)(int8_t)((xb.q[c_ld] >> (j * 8)) & 0xFF));
                        sm_x[r_ld][16 + c_ld * 4 + j] = __float2half(xb.d * (float)(int8_t)((xb.q[4 + c_ld] >> (j * 8)) & 0xFF));
                    } else { sm_x[r_ld][c_ld * 4 + j] = __float2half(0.0f); sm_x[r_ld][16 + c_ld * 4 + j] = __float2half(0.0f); }
                }
            }
            __syncthreads();
            if (wid < 4) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fbg, fbu;
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma::load_matrix_sync(fa, &sm_x[0][kk], 40);
                    wmma::load_matrix_sync(fbg, &sm_wg[wid * 16][kk], 40);
                    wmma::load_matrix_sync(fbu, &sm_wu[wid * 16][kk], 40);
                    wmma::mma_sync(acc_g, fa, fbg, acc_g); wmma::mma_sync(acc_u, fa, fbu, acc_u);
                }
            }
            __syncthreads();
        }
        if (wid < 4) {
            wmma::store_matrix_sync(&sm_g[0][wid * 16], acc_g, 64, wmma::mem_row_major);
            wmma::store_matrix_sync(&sm_u[0][wid * 16], acc_u, 64, wmma::mem_row_major);
        }
        __syncthreads();
        for (int m = wid; m < cnt; m += 8) {
            int pr = sm_pairs[m];
            for (int h = 0; h < 2; ++h) {
                int col = h * 32 + lane;
                mm_store_q8_1_warp(act_q8 + (size_t)pr * ff_nblk + (size_t)n_tile * 2u + h, mm_act(sm_g[m][col], act_kind) * sm_u[m][col], lane);
            }
        }
        __syncthreads();
    }
#endif
}

__global__ void cu_moe_dn_wmma_q4_0_k(
    const uint8_t* __restrict__ w_down_exps,
    const q8_1_blk_mm* __restrict__ act_q8,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk)
{
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 64;
    if (row_base >= n_embd || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nblk = n_ff >> 5;
    size_t rbytes = mm_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_embd * rbytes;
    const uint8_t* wd_e = w_down_exps + (size_t)eid * ebytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;
    const uint8_t* wd_r = wd_e + (size_t)(row_base + r_l) * rbytes;
    const uint16_t* dd_r = reinterpret_cast<const uint16_t*>(wd_r + (size_t)nblk * 16u);

    __shared__ int sm_pairs[64];
    __shared__ union {
        struct {
            uint32_t wq[64][17];
            uint16_t wd[64][5];
            uint32_t xq[64][33];
            float xd[64][5];
        } inp;
        float out[64][65];
    } sm;

    for (int cur = p0; cur < p1; cur += 64) {
        int cnt = min(64, p1 - cur);
        if (tid < 64) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        float acc0[4], acc1[4], acc2[4], acc3[4];
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) { acc0[ti] = 0.0f; acc1[ti] = 0.0f; acc2[ti] = 0.0f; acc3[ti] = 0.0f; }
        int pr_l = (r_l < cnt) ? sm_pairs[r_l] : 0;
        bool active_w = (wn == 0 || cnt > 32);

        for (int b0 = 0; b0 < nblk; b0 += 4) {
            int nb = min(4, nblk - b0);
            if (c_l < nb) {
                int bi = b0 + c_l;
                uint4 qw = reinterpret_cast<const uint4*>(wd_r)[bi];
                uint32_t* dwp = &sm.inp.wq[r_l][c_l * 4];
                dwp[0] = qw.x; dwp[1] = qw.y; dwp[2] = qw.z; dwp[3] = qw.w;
                sm.inp.wd[r_l][c_l] = dd_r[bi];
                uint32_t* xp = &sm.inp.xq[r_l][c_l * 8];
                if (r_l < cnt) {
                    const q8_1_blk_mm& xb = act_q8[(size_t)pr_l * nblk + bi];
                    const uint2* q2 = reinterpret_cast<const uint2*>(xb.q);
                    uint2 v0 = q2[0], v1 = q2[1], v2 = q2[2], v3 = q2[3];
                    xp[0] = v0.x; xp[1] = v0.y; xp[2] = v1.x; xp[3] = v1.y;
                    xp[4] = v2.x; xp[5] = v2.y; xp[6] = v3.x; xp[7] = v3.y;
                    sm.inp.xd[r_l][c_l] = xb.d;
                } else {
                    xp[0] = 0; xp[1] = 0; xp[2] = 0; xp[3] = 0;
                    xp[4] = 0; xp[5] = 0; xp[6] = 0; xp[7] = 0;
                    sm.inp.xd[r_l][c_l] = 0.0f;
                }
            }
            __syncthreads();
            if (active_w) {
                for (int bk = 0; bk < nb; ++bk) {
                    uint32_t uw0 = sm.inp.wq[wr0][bk * 4 + tid4];
                    uint32_t uw1 = sm.inp.wq[wr1][bk * 4 + tid4];
                    uint32_t wa0 = mm_q4_lo_to_s8x4(uw0), wa1 = mm_q4_lo_to_s8x4(uw1);
                    uint32_t wa2 = mm_q4_hi_to_s8x4(uw0), wa3 = mm_q4_hi_to_s8x4(uw1);
                    float dw0 = __half2float(__ushort_as_half(sm.inp.wd[wr0][bk]));
                    float dw1 = __half2float(__ushort_as_half(sm.inp.wd[wr1][bk]));
#pragma unroll
                    for (int ti = 0; ti < 4; ++ti) {
                        int tb = wn * 32 + ti * 8;
                        uint32_t b0_r = sm.inp.xq[tb + gid][bk * 8 + tid4];
                        uint32_t b1_r = sm.inp.xq[tb + gid][bk * 8 + tid4 + 4];
                        float xd0 = sm.inp.xd[tb + tid4 * 2][bk];
                        float xd1 = sm.inp.xd[tb + tid4 * 2 + 1][bk];
                        int32_t c0, c1, c2, c3;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                            : "r"(wa0), "r"(wa1), "r"(wa2), "r"(wa3), "r"(b0_r), "r"(b1_r),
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
        if (active_w) {
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int t0 = wn * 32 + ti * 8 + tid4 * 2;
                int t1 = t0 + 1;
                if (t0 < cnt) { sm.out[t0][wr0] = acc0[ti]; sm.out[t0][wr1] = acc2[ti]; }
                if (t1 < cnt) { sm.out[t1][wr0] = acc1[ti]; sm.out[t1][wr1] = acc3[ti]; }
            }
        }
        __syncthreads();
        for (int m = wid; m < cnt; m += 8) {
            int pr = sm_pairs[m];
            float wt = d_wtop[pr];
            if (slots_f16 != nullptr) {
                __half* dst = slots_f16 + (size_t)pr * n_embd + row_base;
                dst[lane] = __float2half(wt * sm.out[m][lane]);
                dst[lane + 32] = __float2half(wt * sm.out[m][lane + 32]);
            } else {
                float* dst = out_f32 + (size_t)(pr / topk) * n_embd + row_base;
                atomicAdd(&dst[lane], wt * sm.out[m][lane]);
                atomicAdd(&dst[lane + 32], wt * sm.out[m][lane + 32]);
            }
        }
        __syncthreads();
    }
#else
    int r_ld = tid >> 2, c_ld = tid & 3;
    const uint8_t* wd_r = wd_e + (size_t)(row_base + r_ld) * rbytes;
    const __half* dd_r = reinterpret_cast<const __half*>(wd_r + (size_t)nblk * 16u);
    __shared__ __half sm_x[16][40], sm_w[64][40];
    __shared__ float sm_out[16][64];
    __shared__ int sm_pairs[16];
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < 16) sm_pairs[tid] = (tid < cnt) ? d_exp_pairs[cur + tid] : 0;
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        int pr_ld = (r_ld < cnt) ? sm_pairs[r_ld] : 0;
        for (int bi = 0; bi < nblk; ++bi) {
            uint32_t pw = reinterpret_cast<const uint32_t*>(wd_r + (size_t)bi * 16u)[c_ld];
            float dw = __half2float(dd_r[bi]);
            for (int j = 0; j < 4; ++j) {
                uint8_t bw = (uint8_t)((pw >> (j * 8)) & 0xFFu);
                sm_w[r_ld][c_ld * 4 + j] = __float2half((float)((int)(bw & 0xFu) - 8) * dw);
                sm_w[r_ld][16 + c_ld * 4 + j] = __float2half((float)((int)(bw >> 4) - 8) * dw);
            }
            if (r_ld < 16) {
                for (int j = 0; j < 4; ++j) {
                    if (r_ld < cnt) {
                        const q8_1_blk_mm& xb = act_q8[(size_t)pr_ld * nblk + bi];
                        sm_x[r_ld][c_ld * 4 + j] = __float2half(xb.d * (float)(int8_t)((xb.q[c_ld] >> (j * 8)) & 0xFF));
                        sm_x[r_ld][16 + c_ld * 4 + j] = __float2half(xb.d * (float)(int8_t)((xb.q[4 + c_ld] >> (j * 8)) & 0xFF));
                    } else { sm_x[r_ld][c_ld * 4 + j] = __float2half(0.0f); sm_x[r_ld][16 + c_ld * 4 + j] = __float2half(0.0f); }
                }
            }
            __syncthreads();
            if (wid < 4) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma::load_matrix_sync(fa, &sm_x[0][kk], 40);
                    wmma::load_matrix_sync(fb, &sm_w[wid * 16][kk], 40);
                    wmma::mma_sync(acc, fa, fb, acc);
                }
            }
            __syncthreads();
        }
        if (wid < 4) wmma::store_matrix_sync(&sm_out[0][wid * 16], acc, 64, wmma::mem_row_major);
        __syncthreads();
        for (int m = wid; m < cnt; m += 8) {
            int pr = sm_pairs[m];
            float wt = d_wtop[pr];
            if (slots_f16 != nullptr) {
                __half* dst = slots_f16 + (size_t)pr * n_embd + row_base;
                dst[lane] = __float2half(wt * sm_out[m][lane]);
                dst[lane + 32] = __float2half(wt * sm_out[m][lane + 32]);
            } else {
                float* dst = out_f32 + (size_t)(pr / topk) * n_embd + row_base;
                atomicAdd(&dst[lane], wt * sm_out[m][lane]);
                atomicAdd(&dst[lane + 32], wt * sm_out[m][lane + 32]);
            }
        }
        __syncthreads();
    }
#endif
}

__global__ void cu_scale_i32_to_f32_k(
    int32_t* __restrict__ Y_i32,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    int n, int b)
{
    int n4 = n >> 2;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t tot = (size_t)b * (size_t)n4;
    if (idx >= tot) return;
    int t = (int)(idx / (size_t)n4);
    int c4 = (int)(idx - (size_t)t * (size_t)n4);
    int4 iv = reinterpret_cast<const int4*>(Y_i32)[idx];
    float4 wv = reinterpret_cast<const float4*>(sw)[c4];
    float s = sx[t];
    reinterpret_cast<float4*>(Y_i32)[idx] = make_float4(
        (float)iv.x * wv.x * s,
        (float)iv.y * wv.y * s,
        (float)iv.z * wv.z * s,
        (float)iv.w * wv.w * s);
}

template <int BN_T>
__global__ void cu_gemm_i8_scaled_k(
    const int8_t* __restrict__ W,
    const float* __restrict__ sw,
    const int8_t* __restrict__ X,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int b)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BN = BN_T * 16;
    int linear = (int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x;
    constexpr int GW = 8;
    int gx = linear / ((int)gridDim.y * GW);
    int rem = linear - gx * ((int)gridDim.y * GW);
    int gw_cur = min(GW, (int)gridDim.x - gx * GW);
    int bx = gx * GW + (rem % gw_cur);
    int by = rem / gw_cur;
    int row_base = bx * 128;
    int tok_base = by * BN;
    if (row_base >= n || tok_base >= b) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;

    __shared__ union {
        struct {
            uint32_t w[2][128][16];
            uint32_t x[2][BN][16];
        } inp;
        float out[32][129];
    } sm;

    int32_t c0[2][BN_T], c1[2][BN_T], c2[2][BN_T], c3[2][BN_T];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ti = 0; ti < BN_T; ++ti) {
            c0[mi][ti] = 0; c1[mi][ti] = 0; c2[mi][ti] = 0; c3[mi][ti] = 0;
        }
    }

    bool w_ok0 = (row_base + r_l < n);
    bool w_ok1 = (row_base + r_l + 64 < n);
    bool x_ok0 = (tok_base + r_l < b);
    bool x_ok1 = (BN == 128) && (tok_base + r_l + 64 < b);
    const int8_t* wp0 = W + (size_t)(row_base + r_l) * (size_t)k;
    const int8_t* wp1 = W + (size_t)(row_base + r_l + 64) * (size_t)k;
    const int8_t* xp0 = X + (size_t)(tok_base + r_l) * (size_t)k;
    const int8_t* xp1 = X + (size_t)(tok_base + r_l + 64) * (size_t)k;
    int n_steps = k >> 6;
    int swz_c = c_l ^ (r_l & 3);
    int swz_c1 = c_l ^ ((r_l + 64) & 3);

    auto load_stage = [&](int st, int step) {
        size_t off = ((size_t)step * 64u) + (size_t)c_l * 16u;
        uint32_t dw0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l][swz_c * 4]));
        uint32_t dw1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[st][r_l + 64][swz_c1 * 4]));
        uint32_t dx0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l][swz_c * 4]));
        if (w_ok0) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw0), "l"(wp0 + off));
        } else {
            *reinterpret_cast<uint4*>(&sm.inp.w[st][r_l][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (w_ok1) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw1), "l"(wp1 + off));
        } else {
            *reinterpret_cast<uint4*>(&sm.inp.w[st][r_l + 64][swz_c1 * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (x_ok0) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx0), "l"(xp0 + off));
        } else {
            *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l][swz_c * 4]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (BN == 128) {
            uint32_t dx1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[st][r_l + 64][swz_c1 * 4]));
            if (x_ok1) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx1), "l"(xp1 + off));
            } else {
                *reinterpret_cast<uint4*>(&sm.inp.x[st][r_l + 64][swz_c1 * 4]) = make_uint4(0u, 0u, 0u, 0u);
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
            uint32_t b0[BN_T], b1[BN_T];
#pragma unroll
            for (int ti = 0; ti < BN_T; ti += 2) {
                int br = wn * (BN / 2) + (ti + (lane >> 4)) * 8 + (lane & 7);
                int bc = ks * 2 + ((lane >> 3) & 1);
                uint32_t ba = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.x[cur][br][(bc ^ (br & 3)) * 4]));
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b0[ti]), "=r"(b1[ti]), "=r"(b0[ti + 1]), "=r"(b1[ti + 1])
                    : "r"(ba));
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = wm * 32 + mi * 16 + (lane & 15);
                int ac = ks * 2 + (lane >> 4);
                uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.inp.w[cur][ar][(ac ^ (ar & 3)) * 4]));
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
                        : "=r"(c0[mi][ti]), "=r"(c1[mi][ti]), "=r"(c2[mi][ti]), "=r"(c3[mi][ti])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[ti]), "r"(b1[ti]),
                          "r"(c0[mi][ti]), "r"(c1[mi][ti]), "r"(c2[mi][ti]), "r"(c3[mi][ti]));
                }
            }
        }
        __syncthreads();
    }

    int col4 = tid & 31;
    int m0 = tid >> 5;
    constexpr int n_chunks = BN / 32;
#pragma unroll
    for (int ch = 0; ch < n_chunks; ++ch) {
        int tgt_wn = (BN == 128) ? (ch >> 1) : ch;
        int ti_base = (BN == 128) ? ((ch & 1) * 4) : 0;
        if (wn == tgt_wn) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int wr0 = wm * 32 + mi * 16 + gid;
                int wr1 = wr0 + 8;
                float sw0 = (row_base + wr0 < n) ? sw[row_base + wr0] : 0.0f;
                float sw1 = (row_base + wr1 < n) ? sw[row_base + wr1] : 0.0f;
#pragma unroll
                for (int ti = 0; ti < 4; ++ti) {
                    int t_local = ti * 8 + tid4 * 2;
                    int t0_g = tok_base + ch * 32 + t_local;
                    float sx0 = (t0_g < b) ? sx[t0_g] : 0.0f;
                    float sx1 = (t0_g + 1 < b) ? sx[t0_g + 1] : 0.0f;
                    sm.out[t_local][wr0] = (float)c0[mi][ti_base + ti] * sw0 * sx0;
                    sm.out[t_local][wr1] = (float)c2[mi][ti_base + ti] * sw1 * sx0;
                    sm.out[t_local + 1][wr0] = (float)c1[mi][ti_base + ti] * sw0 * sx1;
                    sm.out[t_local + 1][wr1] = (float)c3[mi][ti_base + ti] * sw1 * sx1;
                }
            }
        }
        __syncthreads();
        if (row_base + col4 * 4 < n) {
#pragma unroll
            for (int m = m0; m < 32; m += 8) {
                int tg = tok_base + ch * 32 + m;
                if (tg < b) {
                    const float* sp = &sm.out[m][col4 * 4];
                    *reinterpret_cast<float4*>(Y + (size_t)tg * (size_t)n + row_base + col4 * 4) =
                        make_float4(sp[0], sp[1], sp[2], sp[3]);
                }
            }
        }
        __syncthreads();
    }
#endif
}

template <int QG>
__global__ void cu_qsa_gqa8_mma_dh256_k(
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
    constexpr int NTH = (QG == 16) ? 512 : 256;
    constexpr int NW = NTH >> 5;
    constexpr int WM_MASK = (QG == 16) ? 7 : 3;
    constexpr int WD_SH = (QG == 16) ? 3 : 2;
    constexpr int Q_SH = (QG == 16) ? 4 : 3;
    constexpr int Q_MASK = QG - 1;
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
    constexpr size_t off_p = (QG == 16) ? (off_kv + sz_kv) : (off_kv + 32u * 128u * sizeof(__half));
    constexpr size_t off_m = (QG == 16) ? (off_p + (size_t)QR * 32u * sizeof(__half)) : (off_kv + sz_kv);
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
    if (tid < QR) {
        smM[tid] = -1e30f;
        smL[tid] = 0.0f;
        smAlpha[tid] = 1.0f;
    }
    __syncthreads();

    float o[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }

    int ucnt = (grp_union_cnt != nullptr) ? grp_union_cnt[grp] : -1;
    bool use_sparse = (ucnt >= 0);
    int n_iter_end = use_sparse ? ucnt : max_end_tok;
    int step = use_sparse ? (32 / kpool) : 32;
    int tail_beg = is_tree ? ((pos0 / kpool) * kpool) : (((pos0 + t_blk + 1) / kpool) * kpool);
    bool has_tail = (use_sparse && tail_beg < max_end_tok);
    const uint32_t* usrc = (grp_union != nullptr) ? (grp_union + (size_t)grp * (QG == 16 ? 8192u : 4096u)) : nullptr;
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
                        uint32_t b_id = (QG == 16) ? (e >> 16) : (e >> 8);
                        sm_tpos[tid] = (int)(b_id * (uint32_t)kpool + (uint32_t)sb);
                        sm_tmask[tid] = (QG == 16) ? (uint16_t)(e & 0xFFFFu) : (uint16_t)(e & 0xFFu);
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
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
                int kr = wd * 16 + ((lane >> 4) * 8) + (lane & 7);
#pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    int qc8 = ((d_off + kk) >> 3) + (lane >> 4);
                    uint32_t qa_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smQ[qr][(qc8 ^ (qr & 7)) * 8])), a0, a1, a2, a3;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa_addr));
                    int kc8 = (kk >> 3) + ((lane >> 3) & 1);
                    uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_k[kr][(kc8 ^ (kr & 7)) * 8])), b0_0, b1_0, b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(b0_0), "=r"(b1_0), "=r"(b0_1), "=r"(b1_1) : "r"(kb_addr));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" : "=f"(s0[0]), "=f"(s0[1]), "=f"(s0[2]), "=f"(s0[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_0), "r"(b1_0), "f"(s0[0]), "f"(s0[1]), "f"(s0[2]), "f"(s0[3]));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" : "=f"(s1[0]), "=f"(s1[1]), "=f"(s1[2]), "=f"(s1[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_1), "r"(b1_1), "f"(s1[0]), "f"(s1[1]), "f"(s1[2]), "f"(s1[3]));
                }
            }
            __syncthreads();

            sm_s0[r0][wd * 16 + tid4 * 2] = s0[0];
            sm_s0[r0][wd * 16 + tid4 * 2 + 1] = s0[1];
            sm_s0[r1][wd * 16 + tid4 * 2] = s0[2];
            sm_s0[r1][wd * 16 + tid4 * 2 + 1] = s0[3];
            sm_s0[r0][wd * 16 + 8 + tid4 * 2] = s1[0];
            sm_s0[r0][wd * 16 + 8 + tid4 * 2 + 1] = s1[1];
            sm_s0[r1][wd * 16 + 8 + tid4 * 2] = s1[2];
            sm_s0[r1][wd * 16 + 8 + tid4 * 2 + 1] = s1[3];
            __syncthreads();

            int ks = (lane < n_kv) ? sm_tpos[lane] : -1;
            uint16_t tmsk = (lane < n_kv) ? sm_tmask[lane] : 0u;
            for (int r = wid; r < QR; r += NW) {
                int m = r & Q_MASK;
                if (m >= ng) {
                    smP[r][lane] = __float2half(0.0f);
                    if (lane == 0) smAlpha[r] = 1.0f;
                    continue;
                }
                int q_idx = t_blk + m;
                int q_pos = pos0 + q_idx;
                bool ok = (ks >= 0);
                if (ok && check_mask && ((tmsk & (uint16_t)(1u << m)) == 0u)) ok = false;
                if (ok) {
                    if (is_tree) {
                        uint64_t anc = (d_tree_anc != nullptr) ? d_tree_anc[q_idx] : ~0ULL;
                        if (ks >= pos0 && (((anc >> (ks - pos0)) & 1ULL) == 0ULL)) ok = false;
                    } else {
                        if (ks > q_pos) ok = false;
                    }
                }
                float sc = ok ? (sm_s0[r][lane] * scale) : -1e30f;
                if (ok && softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
                float sc_l2 = ok ? (sc * log2e) : -1e30f;
                float row_m = mm_warp_max(sc_l2);
                float old_m = smM[r];
                float new_m = fmaxf(old_m, row_m);
                bool need = (row_m > -1e29f) && (row_m >= new_m - 24.0f);
                if (need) {
                    float alpha = (old_m > -1e29f) ? ((new_m > old_m) ? exp2f(old_m - new_m) : 1.0f) : 0.0f;
                    bool keep_k = (ok && sc_l2 >= new_m - 24.0f);
                    uint32_t kmask = __ballot_sync(0xffffffffu, keep_k);
                    if (lane == 0 && kmask) atomicOr(sm_vneed, kmask);
                    float pv = keep_k ? exp2f(sc_l2 - new_m) : 0.0f;
                    float row_l = mm_warp_sum(pv);
                    smP[r][lane] = __float2half(pv);
                    if (lane == 0) {
                        smM[r] = new_m;
                        smL[r] = smL[r] * alpha + row_l;
                        smAlpha[r] = alpha;
                    }
                } else {
                    smP[r][lane] = __float2half(0.0f);
                    if (lane == 0) smAlpha[r] = 1.0f;
                }
            }
            __syncthreads();

            uint32_t vneed = *sm_vneed;
            if (vneed == 0u) continue;

            float al0 = smAlpha[r0];
            float al1 = smAlpha[r1];
            if (al0 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o[j][0] *= al0; o[j][1] *= al0; }
            }
            if (al1 != 1.0f) {
#pragma unroll
                for (int j = 0; j < 16; ++j) { o[j][2] *= al1; o[j][3] *= al1; }
            }

            if (vneed != 0u) {
                uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][tid4 * 2]);
                uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][tid4 * 2]);
                uint32_t pa2_0 = *reinterpret_cast<const uint32_t*>(&smP[r0][8 + tid4 * 2]);
                uint32_t pa3_0 = *reinterpret_cast<const uint32_t*>(&smP[r1][8 + tid4 * 2]);
                uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][16 + tid4 * 2]);
                uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][16 + tid4 * 2]);
                uint32_t pa2_1 = *reinterpret_cast<const uint32_t*>(&smP[r0][24 + tid4 * 2]);
                uint32_t pa3_1 = *reinterpret_cast<const uint32_t*>(&smP[r1][24 + tid4 * 2]);
                if constexpr (QG == 8) __syncthreads();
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
                    int vr0 = lane & 15;
                    int vr1 = 16 + (lane & 15);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int vc8 = wd * 8 + j;
                        uint32_t sm_a0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr0][(vc8 ^ (vr0 & 7)) * 8])), vb0, vb1;
                        asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(sm_a0));
                        int oi = hd * 8 + j;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" : "=f"(o[oi][0]), "=f"(o[oi][1]), "=f"(o[oi][2]), "=f"(o[oi][3]) : "r"(pa0_0), "r"(pa1_0), "r"(pa2_0), "r"(pa3_0), "r"(vb0), "r"(vb1), "f"(o[oi][0]), "f"(o[oi][1]), "f"(o[oi][2]), "f"(o[oi][3]));
                        uint32_t sm_a1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_v[vr1][(vc8 ^ (vr1 & 7)) * 8])), vb2, vb3;
                        asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb2), "=r"(vb3) : "r"(sm_a1));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n" : "=f"(o[oi][0]), "=f"(o[oi][1]), "=f"(o[oi][2]), "=f"(o[oi][3]) : "r"(pa0_1), "r"(pa1_1), "r"(pa2_1), "r"(pa3_1), "r"(vb2), "r"(vb3), "f"(o[oi][0]), "f"(o[oi][1]), "f"(o[oi][2]), "f"(o[oi][3]));
                    }
                }
                __syncthreads();
            }
        }
    }

    int hl0 = r0 >> Q_SH, m0 = r0 & Q_MASK;
    if (m0 < ng) {
        float inv0 = (smL[r0] > 0.0f) ? (1.0f / smL[r0]) : 0.0f;
        float* dst0 = out + (size_t)(t_blk + m0) * stride_q + (size_t)(kh * 8 + hl0) * 256u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d0 = wd * 64 + j * 8 + tid4 * 2;
            dst0[d0] = o[j][0] * inv0;
            dst0[d0 + 1] = o[j][1] * inv0;
            int d1 = 128 + d0;
            dst0[d1] = o[8 + j][0] * inv0;
            dst0[d1 + 1] = o[8 + j][1] * inv0;
        }
    }
    int hl1 = r1 >> Q_SH, m1 = r1 & Q_MASK;
    if (m1 < ng) {
        float inv1 = (smL[r1] > 0.0f) ? (1.0f / smL[r1]) : 0.0f;
        float* dst1 = out + (size_t)(t_blk + m1) * stride_q + (size_t)(kh * 8 + hl1) * 256u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d0 = wd * 64 + j * 8 + tid4 * 2;
            dst1[d0] = o[j][2] * inv1;
            dst1[d0 + 1] = o[j][3] * inv1;
            int d1 = 128 + d0;
            dst1[d1] = o[8 + j][2] * inv1;
            dst1[d1 + 1] = o[8 + j][3] * inv1;
        }
    }
#endif
}

__global__ void cu_moe_slot_reduce_f16_k(
    const __half* __restrict__ slots_f16,
    const float* __restrict__ d_wtop,
    float* __restrict__ out_f32,
    int n_embd, int topk, int b_cnt)
{
    int idx4 = blockIdx.x * 256 + threadIdx.x;
    int tok = blockIdx.y;
    int n4 = n_embd >> 2;
    if (idx4 >= n4 || tok >= b_cnt) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t base_p = (size_t)tok * (size_t)topk;
    for (int k = 0; k < topk; ++k) {
        if (d_wtop != nullptr && d_wtop[base_p + (size_t)k] == 0.0f) continue;
        uint2 v = reinterpret_cast<const uint2*>(slots_f16 + (base_p + (size_t)k) * (size_t)n_embd)[idx4];
        const __half2* h = reinterpret_cast<const __half2*>(&v);
        float2 f0 = __half22float2(h[0]);
        float2 f1 = __half22float2(h[1]);
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
    }
    reinterpret_cast<float4*>(out_f32 + (size_t)tok * (size_t)n_embd)[idx4] = make_float4(s0, s1, s2, s3);
}

__global__ void cu_ple_conv_add_par_f4_k(
    const float* __restrict__ gv,
    const float* __restrict__ gv_normed,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    float* __restrict__ streams,
    int hc_dim, int b_cnt)
{
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = hc_dim >> 2;
    int t0 = blockIdx.y * 16;
    if (c4 >= n4 || t0 >= b_cnt) return;
    int c = c4 << 2;
    const float4* cw4 = reinterpret_cast<const float4*>(conv_w + (size_t)c * 4u);
    float4 w0 = cw4[0], w1 = cw4[1], w2 = cw4[2], w3 = cw4[3];
    const float4* gn4 = reinterpret_cast<const float4*>(gv_normed);
    const float4* gv4 = reinterpret_cast<const float4*>(gv);
    const float4* cs4 = reinterpret_cast<const float4*>(conv_state);
    float4* st4 = reinterpret_cast<float4*>(streams);
    float4 v0 = (t0 >= 3) ? gn4[(size_t)(t0 - 3) * n4 + c4] : cs4[(size_t)t0 * n4 + c4];
    float4 v1 = (t0 >= 2) ? gn4[(size_t)(t0 - 2) * n4 + c4] : cs4[(size_t)(t0 + 1) * n4 + c4];
    float4 v2 = (t0 >= 1) ? gn4[(size_t)(t0 - 1) * n4 + c4] : cs4[(size_t)(t0 + 2) * n4 + c4];
    int tend = min(t0 + 16, b_cnt);
    for (int t = t0; t < tend; ++t) {
        size_t idx = (size_t)t * n4 + c4;
        float4 v3 = gn4[idx];
        float a0 = fmaf(v3.x, w0.w, fmaf(v2.x, w0.z, fmaf(v1.x, w0.y, v0.x * w0.x)));
        float a1 = fmaf(v3.y, w1.w, fmaf(v2.y, w1.z, fmaf(v1.y, w1.y, v0.y * w1.x)));
        float a2 = fmaf(v3.z, w2.w, fmaf(v2.z, w2.z, fmaf(v1.z, w2.y, v0.z * w2.x)));
        float a3 = fmaf(v3.w, w3.w, fmaf(v2.w, w3.z, fmaf(v1.w, w3.y, v0.w * w3.x)));
        float4 g = gv4[idx];
        float4 s = st4[idx];
        st4[idx] = make_float4(
            s.x + g.x + a0 / (1.0f + __expf(-a0)),
            s.y + g.y + a1 / (1.0f + __expf(-a1)),
            s.z + g.z + a2 / (1.0f + __expf(-a2)),
            s.w + g.w + a3 / (1.0f + __expf(-a3)));
        v0 = v1; v1 = v2; v2 = v3;
    }
}

__global__ void cu_ple_conv_add_par_k(
    const float* __restrict__ gv,
    const float* __restrict__ gv_normed,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    float* __restrict__ streams,
    int hc_dim, int kern, int dil, int b_cnt)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * 16;
    if (c >= hc_dim || t0 >= b_cnt) return;
    int hist = (kern - 1) * dil;
    float w[8];
    const float* cw = conv_w + (size_t)c * (size_t)kern;
    for (int k = 0; k < kern; ++k) w[k] = cw[k];
    int tend = min(t0 + 16, b_cnt);
    if (kern == 4 && dil == 1) {
        float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        float v0 = (t0 >= 3) ? gv_normed[(size_t)(t0 - 3) * hc_dim + c] : conv_state[(size_t)(t0) * hc_dim + c];
        float v1 = (t0 >= 2) ? gv_normed[(size_t)(t0 - 2) * hc_dim + c] : conv_state[(size_t)(t0 + 1) * hc_dim + c];
        float v2 = (t0 >= 1) ? gv_normed[(size_t)(t0 - 1) * hc_dim + c] : conv_state[(size_t)(t0 + 2) * hc_dim + c];
        for (int t = t0; t < tend; ++t) {
            size_t idx = (size_t)t * hc_dim + c;
            float v3 = gv_normed[idx];
            float acc = fmaf(v3, w3, fmaf(v2, w2, fmaf(v1, w1, v0 * w0)));
            float co = acc / (1.0f + __expf(-acc));
            streams[idx] += gv[idx] + co;
            v0 = v1; v1 = v2; v2 = v3;
        }
        return;
    }
    for (int t = t0; t < tend; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            int lag = (kern - 1 - k) * dil;
            int st = t - lag;
            float v = (st >= 0) ? gv_normed[(size_t)st * hc_dim + c]
                                : conv_state[(size_t)(hist + st) * hc_dim + c];
            acc = fmaf(v, w[k], acc);
        }
        float co = acc / (1.0f + __expf(-acc));
        size_t idx = (size_t)t * hc_dim + c;
        streams[idx] += gv[idx] + co;
    }
}

__global__ void cu_ple_conv_state_k(
    const float* __restrict__ gv_normed,
    float* __restrict__ conv_state,
    int hc_dim, int hist, int b_cnt)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float ns[16];
    for (int h = 0; h < hist; ++h) {
        int pos = b_cnt + h - hist;
        ns[h] = (pos >= 0) ? gv_normed[(size_t)pos * hc_dim + c]
                           : conv_state[(size_t)(hist + pos) * hc_dim + c];
    }
    for (int h = 0; h < hist; ++h) conv_state[(size_t)h * hc_dim + c] = ns[h];
}

template <int B_TOK>
__global__ void cu_gemm_i8_dp4a_smallb_k(
    const int8_t* __restrict__ W, const float* __restrict__ sw,
    const q8_1_blk_mm* __restrict__ Xq, float* __restrict__ Y,
    int n, int k)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= n) return;
    int nblk = k >> 5;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)row * (size_t)k);
    float sum[B_TOK];
#pragma unroll
    for (int ti = 0; ti < B_TOK; ++ti) sum[ti] = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        uint4 q0 = w4[b * 2];
        uint4 q1 = w4[b * 2 + 1];
#pragma unroll
        for (int ti = 0; ti < B_TOK; ++ti) {
            const q8_1_blk_mm& xb = Xq[(size_t)ti * nblk + b];
            const uint2* x2 = reinterpret_cast<const uint2*>(xb.q);
            uint2 v0 = x2[0], v1 = x2[1], v2 = x2[2], v3 = x2[3];
            int acc = 0;
            acc = __dp4a((int32_t)q0.x, (int32_t)v0.x, acc);
            acc = __dp4a((int32_t)q0.y, (int32_t)v0.y, acc);
            acc = __dp4a((int32_t)q0.z, (int32_t)v1.x, acc);
            acc = __dp4a((int32_t)q0.w, (int32_t)v1.y, acc);
            acc = __dp4a((int32_t)q1.x, (int32_t)v2.x, acc);
            acc = __dp4a((int32_t)q1.y, (int32_t)v2.y, acc);
            acc = __dp4a((int32_t)q1.z, (int32_t)v3.x, acc);
            acc = __dp4a((int32_t)q1.w, (int32_t)v3.y, acc);
            sum[ti] = fmaf(xb.d, (float)acc, sum[ti]);
        }
    }
    float sr = sw[row];
#pragma unroll
    for (int ti = 0; ti < B_TOK; ++ti) {
        float v = mm_warp_sum(sum[ti]) * sr;
        if (lane == 0) Y[(size_t)ti * n + row] = v;
    }
}

__global__ void cu_gemm_i8_dp4a_b9_16_k(
    const int8_t* __restrict__ W, const float* __restrict__ sw,
    const q8_1_blk_mm* __restrict__ Xq, float* __restrict__ Y,
    int n, int k, int b_cnt)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wid;
    if (row >= n) return;
    int nblk = k >> 5;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)row * (size_t)k);
    float sum[16];
#pragma unroll
    for (int ti = 0; ti < 16; ++ti) sum[ti] = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        uint4 q0 = w4[b * 2];
        uint4 q1 = w4[b * 2 + 1];
        for (int ti = 0; ti < b_cnt; ++ti) {
            const q8_1_blk_mm& xb = Xq[(size_t)ti * nblk + b];
            const uint2* x2 = reinterpret_cast<const uint2*>(xb.q);
            uint2 v0 = x2[0], v1 = x2[1], v2 = x2[2], v3 = x2[3];
            int acc = 0;
            acc = __dp4a((int32_t)q0.x, (int32_t)v0.x, acc);
            acc = __dp4a((int32_t)q0.y, (int32_t)v0.y, acc);
            acc = __dp4a((int32_t)q0.z, (int32_t)v1.x, acc);
            acc = __dp4a((int32_t)q0.w, (int32_t)v1.y, acc);
            acc = __dp4a((int32_t)q1.x, (int32_t)v2.x, acc);
            acc = __dp4a((int32_t)q1.y, (int32_t)v2.y, acc);
            acc = __dp4a((int32_t)q1.z, (int32_t)v3.x, acc);
            acc = __dp4a((int32_t)q1.w, (int32_t)v3.y, acc);
            sum[ti] = fmaf(xb.d, (float)acc, sum[ti]);
        }
    }
    float sr = sw[row];
    for (int ti = 0; ti < b_cnt; ++ti) {
        float v = mm_warp_sum(sum[ti]) * sr;
        if (lane == 0) Y[(size_t)ti * n + row] = v;
    }
}

static __device__ __forceinline__ void mm_store_mxfp8_warp(
    uint8_t* x8, uint8_t* sx8, int tg, int bi, int n_embd, int k_sf_pad, float v, int lane)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    float am = fabsf(v);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
    float e_raw = am * (1.0f / 448.0f);
    uint8_t sf = 127u; float inv_sf = 0.0f;
    if (e_raw > 1e-30f) {
        uint32_t bits = __float_as_uint(e_raw);
        int exp_u = (int)((bits >> 23) & 0xffu) - 127 + (((bits & 0x7fffffu) != 0u) ? 1 : 0);
        int ue8 = min(254, max(1, exp_u + 127));
        sf = (uint8_t)ue8; inv_sf = __uint_as_float((uint32_t)(254 - ue8) << 23);
    }
    float vs = v * inv_sf;
    uint16_t p;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(p) : "f"(vs));
    x8[(size_t)tg * (size_t)n_embd + (size_t)bi * 32u + (size_t)lane] = (uint8_t)(p & 0xffu);
    if (lane == 0) {
        int rt = tg >> 7, ri = tg & 127, ct = bi >> 2, ci = bi & 3;
        sx8[(size_t)(rt * (k_sf_pad >> 2) + ct) * 512u + (size_t)(ri & 31) * 16u + (size_t)(ri >> 5) * 4u + (size_t)ci] = sf;
    }
#endif
}

__global__ __launch_bounds__(256, 2) void cu_hc_up_collapse_i8_k(
    const int8_t* __restrict__ W, const float* __restrict__ sw,
    const int8_t* __restrict__ X, const float* __restrict__ sx,
    const float* __restrict__ norm_buf, const float* __restrict__ norm_sx, float* __restrict__ dst,
    q8_1_blk_mm* __restrict__ q8_out, uint8_t* __restrict__ mx_x8, uint8_t* __restrict__ mx_sx8, int k_sf_pad,
    int n_embd, int k_dim, int b_cnt, int write_q8, int norm_is_f16)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int j_base = blockIdx.x * 64;
    int tok_base = blockIdx.y * 64;
    if (j_base >= n_embd || tok_base >= b_cnt) return;
    int cnt_b = min(64, b_cnt - tok_base);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = wid & 3;
    int wn = wid >> 2;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int r_l = tid >> 2;
    int c_l = tid & 3;
    int wr0 = wm * 16 + gid;
    int wr1 = wr0 + 8;

    __shared__ __align__(16) union {
        struct {
            uint32_t x[64][64];
            union { uint32_t w[2][64][16]; __half n16[64][64]; } wn;
            uint32_t ni8[64][16];
        } st;
        float acc[64][65];
    } sm;

    bool x_ok = (tok_base + r_l < b_cnt);
    const uint4* xp_base = reinterpret_cast<const uint4*>(X + (size_t)(tok_base + r_l) * (size_t)k_dim);
    int k16 = k_dim >> 4;
    bool preload_x = (k16 == 16);
    if (preload_x) {
#pragma unroll
        for (int k0 = 0; k0 < 16; k0 += 4) {
            int c4 = k0 + c_l;
            uint32_t dx_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.x[r_l][(c4 ^ (r_l & 7)) * 4]));
            if (x_ok) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dx_a), "l"(xp_base + c4));
            } else {
                *reinterpret_cast<uint4*>(&sm.st.x[r_l][(c4 ^ (r_l & 7)) * 4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    }
    bool active_w = (wn == 0 || cnt_b > 32);
    const __half* nh_base = reinterpret_cast<const __half*>(norm_buf);
    const int8_t* ni8_base = reinterpret_cast<const int8_t*>(norm_buf);
    int lt = tid >> 3, lc8 = (tid & 7) << 3;
    float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0}, a2[4] = {0, 0, 0, 0}, a3[4] = {0, 0, 0, 0};
    float sx_r0[4], sx_r1[4], ns_r0[4], ns_r1[4];
    if (active_w) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            int t0 = wn * 32 + ti * 8 + tid4 * 2, t1 = t0 + 1;
            sx_r0[ti] = (t0 < cnt_b) ? sx[tok_base + t0] : 0.0f;
            sx_r1[ti] = (t1 < cnt_b) ? sx[tok_base + t1] : 0.0f;
            ns_r0[ti] = (norm_is_f16 == 2 && t0 < cnt_b) ? norm_sx[tok_base + t0] : 0.0f;
            ns_r1[ti] = (norm_is_f16 == 2 && t1 < cnt_b) ? norm_sx[tok_base + t1] : 0.0f;
        }
    }

    int swz_w = (c_l ^ (r_l & 3)) * 4;
    for (int m = 0; m < 4; ++m) {
        int row_base = m * n_embd + j_base;
        const uint4* wp_base = reinterpret_cast<const uint4*>(W + (size_t)(row_base + r_l) * (size_t)k_dim);
        int32_t c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0}, c2[4] = {0, 0, 0, 0}, c3[4] = {0, 0, 0, 0};
        if (preload_x) {
            if (norm_is_f16 == 2 && r_l < cnt_b) {
                size_t nb = ((size_t)(tok_base + r_l) * 4u + (size_t)m) * (size_t)n_embd + j_base + c_l * 16;
                uint32_t dn_a = static_cast<uint32_t>(__cvta_generic_to_shared(reinterpret_cast<int8_t*>(&sm.st.ni8[r_l][0]) + c_l * 16));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dn_a), "l"(ni8_base + nb));
            }
            {
                uint32_t dw_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.wn.w[0][r_l][swz_w]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw_a), "l"(wp_base + c_l));
                asm volatile("cp.async.commit_group;\n");
            }
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                int cur = st & 1;
                if (st < 3) {
                    uint32_t dw_n = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.st.wn.w[cur ^ 1][r_l][swz_w]));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dw_n), "l"(wp_base + (st + 1) * 4 + c_l));
                    asm volatile("cp.async.commit_group;\n");
                    asm volatile("cp.async.wait_group 1;\n");
                } else {
                    asm volatile("cp.async.wait_group 0;\n");
                }
                __syncthreads();
                if (active_w) {
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        int c4_0 = st * 4 + ks * 2;
                        int c4_1 = c4_0 + 1;
                        int wc0 = ((ks * 2) ^ (wr0 & 3)) * 4 + tid4;
                        int wc1 = ((ks * 2) ^ (wr1 & 3)) * 4 + tid4;
                        int wc2 = ((ks * 2 + 1) ^ (wr0 & 3)) * 4 + tid4;
                        int wc3 = ((ks * 2 + 1) ^ (wr1 & 3)) * 4 + tid4;
                        uint32_t ma0 = sm.st.wn.w[cur][wr0][wc0], ma1 = sm.st.wn.w[cur][wr1][wc1];
                        uint32_t ma2 = sm.st.wn.w[cur][wr0][wc2], ma3 = sm.st.wn.w[cur][wr1][wc3];
#pragma unroll
                        for (int ti = 0; ti < 4; ++ti) {
                            int xr = wn * 32 + ti * 8 + gid;
                            uint32_t b0 = sm.st.x[xr][(c4_0 ^ (xr & 7)) * 4 + tid4];
                            uint32_t b1 = sm.st.x[xr][(c4_1 ^ (xr & 7)) * 4 + tid4];
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                                : "=r"(c0[ti]), "=r"(c1[ti]), "=r"(c2[ti]), "=r"(c3[ti])
                                : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b0), "r"(b1),
                                  "r"(c0[ti]), "r"(c1[ti]), "r"(c2[ti]), "r"(c3[ti]));
                        }
                    }
                }
                if (st < 3) __syncthreads();
            }
        } else {
            for (int k0 = 0; k0 < k16; k0 += 4) {
                uint4 wv = wp_base[k0 + c_l];
                uint32_t* dwp = &sm.st.wn.w[0][r_l][c_l * 4];
                dwp[0] = wv.x; dwp[1] = wv.y; dwp[2] = wv.z; dwp[3] = wv.w;
                uint4 xv = x_ok ? xp_base[k0 + c_l] : make_uint4(0u, 0u, 0u, 0u);
                uint32_t* dxp = &sm.st.x[r_l][c_l * 4];
                dxp[0] = xv.x; dxp[1] = xv.y; dxp[2] = xv.z; dxp[3] = xv.w;
                __syncthreads();
                if (active_w) {
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        int uo = ks * 8;
                        uint32_t ma0 = sm.st.wn.w[0][wr0][uo + tid4], ma1 = sm.st.wn.w[0][wr1][uo + tid4];
                        uint32_t ma2 = sm.st.wn.w[0][wr0][uo + 4 + tid4], ma3 = sm.st.wn.w[0][wr1][uo + 4 + tid4];
#pragma unroll
                        for (int ti = 0; ti < 4; ++ti) {
                            int tb = wn * 32 + ti * 8;
                            uint32_t b0 = sm.st.x[tb + gid][uo + tid4], b1 = sm.st.x[tb + gid][uo + 4 + tid4];
                            asm volatile(
                                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                                : "=r"(c0[ti]), "=r"(c1[ti]), "=r"(c2[ti]), "=r"(c3[ti])
                                : "r"(ma0), "r"(ma1), "r"(ma2), "r"(ma3), "r"(b0), "r"(b1),
                                  "r"(c0[ti]), "r"(c1[ti]), "r"(c2[ti]), "r"(c3[ti]));
                        }
                    }
                }
                __syncthreads();
            }
            if (norm_is_f16 == 2 && r_l < cnt_b) {
                size_t nb = ((size_t)(tok_base + r_l) * 4u + (size_t)m) * (size_t)n_embd + j_base + c_l * 16;
                *reinterpret_cast<uint4*>(reinterpret_cast<int8_t*>(&sm.st.ni8[r_l][0]) + c_l * 16) = *reinterpret_cast<const uint4*>(ni8_base + nb);
            }
            if (norm_is_f16 == 2) __syncthreads();
        }
        if (norm_is_f16 == 1) {
            if (preload_x) __syncthreads();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                int t_loc = p * 32 + lt;
                if (t_loc < cnt_b) {
                    size_t nb = ((size_t)(tok_base + t_loc) * 4u + (size_t)m) * (size_t)n_embd + j_base + lc8;
                    *reinterpret_cast<uint4*>(&sm.st.wn.n16[t_loc][lc8]) = *reinterpret_cast<const uint4*>(nh_base + nb);
                }
            }
            __syncthreads();
        }
        if (active_w) {
            float sw0 = sw[row_base + wr0], sw1 = sw[row_base + wr1];
#pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int t0 = wn * 32 + ti * 8 + tid4 * 2, t1 = t0 + 1;
                if (t0 < cnt_b) {
                    float nv0, nv1;
                    if (norm_is_f16 == 2) {
                        const int8_t* nr0 = reinterpret_cast<const int8_t*>(&sm.st.ni8[t0][0]);
                        nv0 = (float)nr0[wr0] * ns_r0[ti]; nv1 = (float)nr0[wr1] * ns_r0[ti];
                    } else if (norm_is_f16 == 1) {
                        nv0 = __half2float(sm.st.wn.n16[t0][wr0]); nv1 = __half2float(sm.st.wn.n16[t0][wr1]);
                    } else {
                        size_t nb0 = ((size_t)(tok_base + t0) * 4u + (size_t)m) * (size_t)n_embd + j_base;
                        nv0 = norm_buf[nb0 + wr0]; nv1 = norm_buf[nb0 + wr1];
                    }
                    a0[ti] += nv0 / (1.0f + __expf(-((float)c0[ti] * sw0 * sx_r0[ti])));
                    a2[ti] += nv1 / (1.0f + __expf(-((float)c2[ti] * sw1 * sx_r0[ti])));
                }
                if (t1 < cnt_b) {
                    float nv0, nv1;
                    if (norm_is_f16 == 2) {
                        const int8_t* nr1 = reinterpret_cast<const int8_t*>(&sm.st.ni8[t1][0]);
                        nv0 = (float)nr1[wr0] * ns_r1[ti]; nv1 = (float)nr1[wr1] * ns_r1[ti];
                    } else if (norm_is_f16 == 1) {
                        nv0 = __half2float(sm.st.wn.n16[t1][wr0]); nv1 = __half2float(sm.st.wn.n16[t1][wr1]);
                    } else {
                        size_t nb1 = ((size_t)(tok_base + t1) * 4u + (size_t)m) * (size_t)n_embd + j_base;
                        nv0 = norm_buf[nb1 + wr0]; nv1 = norm_buf[nb1 + wr1];
                    }
                    a1[ti] += nv0 / (1.0f + __expf(-((float)c1[ti] * sw0 * sx_r1[ti])));
                    a3[ti] += nv1 / (1.0f + __expf(-((float)c3[ti] * sw1 * sx_r1[ti])));
                }
            }
        }
        __syncthreads();
    }
    if (active_w) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            int t0 = wn * 32 + ti * 8 + tid4 * 2, t1 = t0 + 1;
            if (t0 < cnt_b) { sm.acc[t0][wr0] = a0[ti]; sm.acc[t0][wr1] = a2[ti]; }
            if (t1 < cnt_b) { sm.acc[t1][wr0] = a1[ti]; sm.acc[t1][wr1] = a3[ti]; }
        }
    }
    __syncthreads();

    int nblk_o = n_embd >> 5;
    int bi0 = j_base >> 5;
    for (int t_loc = wid; t_loc < cnt_b; t_loc += 8) {
        int tg = tok_base + t_loc;
        float v0 = 0.25f * sm.acc[t_loc][lane];
        float v1 = 0.25f * sm.acc[t_loc][32 + lane];
        if (dst != nullptr) {
            float* dp = dst + (size_t)tg * n_embd + j_base;
            dp[lane] = v0;
            dp[32 + lane] = v1;
        }
        if (mx_x8 != nullptr) {
            mm_store_mxfp8_warp(mx_x8, mx_sx8, tg, bi0, n_embd, k_sf_pad, v0, lane);
            mm_store_mxfp8_warp(mx_x8, mx_sx8, tg, bi0 + 1, n_embd, k_sf_pad, v1, lane);
        } else if (write_q8 && q8_out != nullptr) {
            q8_1_blk_mm* qb = q8_out + (size_t)tg * nblk_o + (size_t)bi0;
            mm_store_q8_1_warp(qb, v0, lane);
            mm_store_q8_1_warp(qb + 1, v1, lane);
        }
    }
#endif
}

static __half* g_cu_moe_slots_f16 = nullptr;
static size_t g_cu_moe_slots_cap = 0;
static __half* g_cu_moe_graph_slots_f16 = nullptr;
static size_t g_cu_moe_graph_slots_cap = 0;

extern "C" {

__half* rad_cuda_moe_get_slots_f16(void* s_v, int total_pairs, int n_embd, int topk) {
    if ((n_embd & 3) != 0 || topk <= 0 || (total_pairs % topk) != 0) return nullptr;
    cudaStream_t s = (cudaStream_t)s_v;
    size_t need = (size_t)total_pairs * (size_t)n_embd;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    bool capturing = (cudaStreamIsCapturing(s, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
    const size_t kGraphCap = 512ULL * 4096ULL;
    if (need <= kGraphCap) {
        if (!capturing && g_cu_moe_graph_slots_f16 == nullptr) {
            if (cudaMalloc(&g_cu_moe_graph_slots_f16, kGraphCap * sizeof(__half)) == cudaSuccess) g_cu_moe_graph_slots_cap = kGraphCap;
        }
        if (g_cu_moe_graph_slots_cap >= need) return g_cu_moe_graph_slots_f16;
    }
    if (capturing) return nullptr;
    if (need > g_cu_moe_slots_cap) {
        if (g_cu_moe_slots_f16) (void)cudaFree(g_cu_moe_slots_f16);
        size_t alloc_n = need < (16384ULL * 2048ULL) ? (16384ULL * 2048ULL) : need;
        if (cudaMalloc(&g_cu_moe_slots_f16, alloc_n * sizeof(__half)) == cudaSuccess) g_cu_moe_slots_cap = alloc_n;
        else { g_cu_moe_slots_f16 = nullptr; g_cu_moe_slots_cap = 0; }
    }
    return (g_cu_moe_slots_cap >= need) ? g_cu_moe_slots_f16 : nullptr;
}

void rad_cuda_moe_slot_reduce_f16_w(void* s_v, const __half* slots_f16, const float* d_wtop, float* out_f32, int n_embd, int topk, int b_cnt) {
    int n4 = n_embd >> 2;
    cu_moe_slot_reduce_f16_k<<<dim3((n4 + 255) / 256, b_cnt), dim3(256), 0, (cudaStream_t)s_v>>>(
        slots_f16, d_wtop, out_f32, n_embd, topk, b_cnt);
}

void rad_cuda_moe_slot_reduce_f16(void* s_v, const __half* slots_f16, float* out_f32, int n_embd, int topk, int b_cnt) {
    rad_cuda_moe_slot_reduce_f16_w(s_v, slots_f16, nullptr, out_f32, n_embd, topk, b_cnt);
}

int rad_cuda_moe_gu_act_wmma_q4_0(
    void* s_v, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    void* act_q8, int n_ff, int k_dim, int topk, int gy, int act_kind)
{
    cu_moe_gu_act_wmma_q4_0_k<<<dim3((n_ff + 63) / 64, gy), dim3(256), 0, (cudaStream_t)s_v>>>(
        w_gate_exps, w_up_exps, reinterpret_cast<const q8_1_blk_mm*>(xq),
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        reinterpret_cast<q8_1_blk_mm*>(act_q8), n_ff, k_dim, topk, act_kind);
    return 0;
}

int rad_cuda_moe_dn_wmma_q4_0(
    void* s_v, const uint8_t* w_down_exps, const void* act_q8, const float* d_wtop,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    float* out_f32, int n_embd, int n_ff, int topk, int gy, int total_pairs)
{
    cudaStream_t s = (cudaStream_t)s_v;
    __half* slots_ptr = rad_cuda_moe_get_slots_f16(s_v, total_pairs, n_embd, topk);
    if (slots_ptr == nullptr) {
        int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
        cudaMemsetAsync(out_f32, 0, (size_t)b_tok * (size_t)n_embd * sizeof(float), s);
    }
    cu_moe_dn_wmma_q4_0_k<<<dim3((n_embd + 63) / 64, gy), dim3(256), 0, s>>>(
        w_down_exps, reinterpret_cast<const q8_1_blk_mm*>(act_q8), d_wtop,
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk);
    if (slots_ptr != nullptr) {
        rad_cuda_moe_slot_reduce_f16(s_v, slots_ptr, out_f32, n_embd, topk, total_pairs / topk);
    }
    return 0;
}

}

static __device__ __forceinline__ int mm_dp4a_i8_blk(uint4 q0, uint4 q1, const q8_1_blk_mm& xb) {
    const uint2* x2 = reinterpret_cast<const uint2*>(xb.q);
    uint2 v0 = x2[0], v1 = x2[1], v2 = x2[2], v3 = x2[3];
    int acc = 0;
    acc = __dp4a((int32_t)q0.x, (int32_t)v0.x, acc);
    acc = __dp4a((int32_t)q0.y, (int32_t)v0.y, acc);
    acc = __dp4a((int32_t)q0.z, (int32_t)v1.x, acc);
    acc = __dp4a((int32_t)q0.w, (int32_t)v1.y, acc);
    acc = __dp4a((int32_t)q1.x, (int32_t)v2.x, acc);
    acc = __dp4a((int32_t)q1.y, (int32_t)v2.y, acc);
    acc = __dp4a((int32_t)q1.z, (int32_t)v3.x, acc);
    acc = __dp4a((int32_t)q1.w, (int32_t)v3.y, acc);
    return acc;
}

template <int B_TOK>
__global__ void cu_pair_i8_smallb_k(
    const int8_t* __restrict__ Wa, const float* __restrict__ swa,
    const int8_t* __restrict__ Wb, const float* __restrict__ swb,
    const q8_1_blk_mm* __restrict__ Xq, float* __restrict__ Ya, float* __restrict__ Yb,
    int n_a, int n_b, int k, int b_cnt)
{
    int ga = (n_a + 3) >> 2;
    int bx = blockIdx.x;
    bool is_a = (bx < ga);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (is_a ? bx : (bx - ga)) * 4 + wid;
    int n_cur = is_a ? n_a : n_b;
    if (row >= n_cur) return;
    const int8_t* W = is_a ? Wa : Wb;
    const float* sw = is_a ? swa : swb;
    float* Y = is_a ? Ya : Yb;
    int nblk = k >> 5;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)row * (size_t)k);
    constexpr int MAX_T = (B_TOK > 0) ? B_TOK : 16;
    int bt = (B_TOK > 0) ? B_TOK : b_cnt;
    float sum[MAX_T];
#pragma unroll
    for (int ti = 0; ti < MAX_T; ++ti) sum[ti] = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        uint4 q0 = w4[b * 2], q1 = w4[b * 2 + 1];
        for (int ti = 0; ti < bt; ++ti) {
            const q8_1_blk_mm& xb = Xq[(size_t)ti * nblk + b];
            sum[ti] = fmaf(xb.d, (float)mm_dp4a_i8_blk(q0, q1, xb), sum[ti]);
        }
    }
    float sr = sw[row];
    for (int ti = 0; ti < bt; ++ti) {
        float v = mm_warp_sum(sum[ti]) * sr;
        if (lane == 0) Y[(size_t)ti * n_cur + row] = v;
    }
}

template <int B_TOK>
__global__ void cu_qkv_i8_smallb_k(
    const int8_t* __restrict__ Wq, const float* __restrict__ swq,
    const int8_t* __restrict__ Wk, const float* __restrict__ swk,
    const int8_t* __restrict__ Wv, const float* __restrict__ swv,
    const q8_1_blk_mm* __restrict__ Xq, float* __restrict__ Q, float* __restrict__ K, float* __restrict__ V,
    int n_q, int n_kv, int k, int b_cnt)
{
    int gq = (n_q + 3) >> 2, gkv = (n_kv + 3) >> 2;
    int bx = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int8_t* W; const float* sw; float* Y; int n_cur; int row;
    if (bx < gq) { W = Wq; sw = swq; Y = Q; n_cur = n_q; row = bx * 4 + wid; }
    else if (bx < gq + gkv) { W = Wk; sw = swk; Y = K; n_cur = n_kv; row = (bx - gq) * 4 + wid; }
    else { W = Wv; sw = swv; Y = V; n_cur = n_kv; row = (bx - gq - gkv) * 4 + wid; }
    if (row >= n_cur) return;
    int nblk = k >> 5;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)row * (size_t)k);
    constexpr int MAX_T = (B_TOK > 0) ? B_TOK : 16;
    int bt = (B_TOK > 0) ? B_TOK : b_cnt;
    float sum[MAX_T];
#pragma unroll
    for (int ti = 0; ti < MAX_T; ++ti) sum[ti] = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        uint4 q0 = w4[b * 2], q1 = w4[b * 2 + 1];
        for (int ti = 0; ti < bt; ++ti) {
            const q8_1_blk_mm& xb = Xq[(size_t)ti * nblk + b];
            sum[ti] = fmaf(xb.d, (float)mm_dp4a_i8_blk(q0, q1, xb), sum[ti]);
        }
    }
    float sr = sw[row];
    for (int ti = 0; ti < bt; ++ti) {
        float v = mm_warp_sum(sum[ti]) * sr;
        if (lane == 0) Y[(size_t)ti * n_cur + row] = v;
    }
}

template <int B_TOK>
__global__ void cu_gu_act_i8_smallb_k(
    const int8_t* __restrict__ Wg, const float* __restrict__ swg,
    const int8_t* __restrict__ Wu, const float* __restrict__ swu,
    const q8_1_blk_mm* __restrict__ Xq, q8_1_blk_mm* __restrict__ act_q8,
    int n_ff, int k, int b_cnt, int act_kind)
{
    int n_tile = blockIdx.x;
    int row_base = n_tile * 32;
    if (row_base >= n_ff) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k >> 5;
    int r0 = row_base + wid * 2, r1 = r0 + 1;
    const uint4* wg0 = reinterpret_cast<const uint4*>(Wg + (size_t)r0 * (size_t)k);
    const uint4* wg1 = reinterpret_cast<const uint4*>(Wg + (size_t)r1 * (size_t)k);
    const uint4* wu0 = reinterpret_cast<const uint4*>(Wu + (size_t)r0 * (size_t)k);
    const uint4* wu1 = reinterpret_cast<const uint4*>(Wu + (size_t)r1 * (size_t)k);
    constexpr int MAX_T = (B_TOK > 0) ? B_TOK : 16;
    int bt = (B_TOK > 0) ? B_TOK : b_cnt;
    float g0[MAX_T], g1[MAX_T], u0[MAX_T], u1[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) { g0[t] = 0.0f; g1[t] = 0.0f; u0[t] = 0.0f; u1[t] = 0.0f; }
    for (int bi = lane; bi < nblk; bi += 32) {
        uint4 qg0a = wg0[bi * 2], qg0b = wg0[bi * 2 + 1];
        uint4 qg1a = wg1[bi * 2], qg1b = wg1[bi * 2 + 1];
        uint4 qu0a = wu0[bi * 2], qu0b = wu0[bi * 2 + 1];
        uint4 qu1a = wu1[bi * 2], qu1b = wu1[bi * 2 + 1];
        for (int t = 0; t < bt; ++t) {
            const q8_1_blk_mm& xb = Xq[(size_t)t * nblk + bi];
            float xd = xb.d;
            g0[t] = fmaf(xd, (float)mm_dp4a_i8_blk(qg0a, qg0b, xb), g0[t]);
            g1[t] = fmaf(xd, (float)mm_dp4a_i8_blk(qg1a, qg1b, xb), g1[t]);
            u0[t] = fmaf(xd, (float)mm_dp4a_i8_blk(qu0a, qu0b, xb), u0[t]);
            u1[t] = fmaf(xd, (float)mm_dp4a_i8_blk(qu1a, qu1b, xb), u1[t]);
        }
    }
    __shared__ float sm[16][32];
    float sg0 = swg[r0], sg1 = swg[r1], su0 = swu[r0], su1 = swu[r1];
    for (int t = 0; t < bt; ++t) {
        float vg0 = mm_warp_sum(g0[t]) * sg0, vu0 = mm_warp_sum(u0[t]) * su0;
        float vg1 = mm_warp_sum(g1[t]) * sg1, vu1 = mm_warp_sum(u1[t]) * su1;
        if (lane == 0) {
            sm[t][wid * 2] = mm_act(vg0, act_kind) * vu0;
            sm[t][wid * 2 + 1] = mm_act(vg1, act_kind) * vu1;
        }
    }
    __syncthreads();
    if (wid < bt) {
        mm_store_q8_1_warp(act_q8 + (size_t)wid * (size_t)(n_ff >> 5) + n_tile, sm[wid][lane], lane);
    }
}

template <int B_TOK>
__global__ void cu_hc_down_silu_inject_i8_k(
    const int8_t* __restrict__ W, const float* __restrict__ sw,
    const q8_1_blk_mm* __restrict__ Xq, q8_1_blk_mm* __restrict__ q8_out, float* __restrict__ inject_g,
    int n_out, int low_rank, int k, int hc_mult, int b_cnt, int fused_inject)
{
    int n_tile = blockIdx.x, row_base = n_tile * 32;
    if (row_base >= n_out) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, nblk = k >> 5;
    int r0 = min(row_base + wid * 2, n_out - 1), r1 = min(row_base + wid * 2 + 1, n_out - 1);
    const uint4* w0 = reinterpret_cast<const uint4*>(W + (size_t)r0 * (size_t)k);
    const uint4* w1 = reinterpret_cast<const uint4*>(W + (size_t)r1 * (size_t)k);
    constexpr int MAX_T = (B_TOK > 0) ? B_TOK : 16;
    int bt = (B_TOK > 0) ? B_TOK : b_cnt;
    float a0[MAX_T], a1[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    for (int bi = lane; bi < nblk; bi += 32) {
        uint4 q0a = w0[bi * 2], q0b = w0[bi * 2 + 1], q1a = w1[bi * 2], q1b = w1[bi * 2 + 1];
        for (int t = 0; t < bt; ++t) {
            const q8_1_blk_mm& xb = Xq[(size_t)t * nblk + bi];
            a0[t] = fmaf(xb.d, (float)mm_dp4a_i8_blk(q0a, q0b, xb), a0[t]);
            a1[t] = fmaf(xb.d, (float)mm_dp4a_i8_blk(q1a, q1b, xb), a1[t]);
        }
    }
    __shared__ float sm[16][32];
    float s0 = sw[r0] / (float)hc_mult, s1 = sw[r1] / (float)hc_mult;
    for (int t = 0; t < bt; ++t) {
        float v0 = mm_warp_sum(a0[t]) * s0, v1 = mm_warp_sum(a1[t]) * s1;
        if (lane == 0) { sm[t][wid * 2] = v0; sm[t][wid * 2 + 1] = v1; }
    }
    __syncthreads();
    if (wid < bt) {
        int row = row_base + lane;
        float val = sm[wid][lane];
        if (row_base < low_rank) {
            float v = (row < low_rank) ? (val / (1.0f + __expf(-val))) : 0.0f;
            mm_store_q8_1_warp(q8_out + (size_t)wid * (size_t)(low_rank >> 5) + n_tile, v, lane);
        }
        if (fused_inject && inject_g && row >= low_rank && row < low_rank + hc_mult) {
            inject_g[(size_t)wid * hc_mult + (row - low_rank)] = 2.0f / (1.0f + __expf(-val));
        }
    }
}

template <int B_TOK>
__global__ void cu_hc_up_collapse_i8_smallb_k(
    const int8_t* __restrict__ W, const float* __restrict__ sw,
    const q8_1_blk_mm* __restrict__ Xq, const float* __restrict__ norm_buf,
    float* __restrict__ dst, q8_1_blk_mm* __restrict__ q8_out,
    int n_embd, int low_rank, int b_cnt, int write_q8)
{
    int n_tile = blockIdx.x, row_base = n_tile * 32;
    if (row_base >= n_embd) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, nblk = low_rank >> 5;
    int bt = (B_TOK > 0) ? B_TOK : b_cnt;
    __shared__ q8_1_blk_mm smx[16][8];
    bool use_smx = (nblk == 8);
    if (use_smx) {
        for (int i = tid; i < bt * 8; i += 256) smx[i >> 3][i & 7] = Xq[i];
    }
    __syncthreads();
    int m = lane >> 3, bi0 = lane & 7;
    __shared__ float sm_out[16][32];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row_base + wid * 4 + r;
        if (row >= n_embd) continue;
        size_t wrow = (size_t)m * (size_t)n_embd + (size_t)row;
        const uint4* w4 = reinterpret_cast<const uint4*>(W + wrow * (size_t)low_rank);
        float sr = sw[wrow];
        if (use_smx) {
            uint4 q0 = w4[bi0 * 2], q1 = w4[bi0 * 2 + 1];
            for (int t = 0; t < bt; ++t) {
                const q8_1_blk_mm& xb = smx[t][bi0];
                float dot = xb.d * (float)mm_dp4a_i8_blk(q0, q1, xb);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                float contrib = 0.0f;
                if (bi0 == 0) {
                    float g = 1.0f / (1.0f + __expf(-(dot * sr)));
                    contrib = norm_buf[((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row] * g;
                }
                contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
                contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
                if (lane == 0) sm_out[t][wid * 4 + r] = contrib * 0.25f;
            }
        } else {
            for (int t = 0; t < bt; ++t) {
                float dot = 0.0f;
                for (int bi = bi0; bi < nblk; bi += 8) {
                    const q8_1_blk_mm& xb = Xq[(size_t)t * nblk + bi];
                    dot = fmaf(xb.d, (float)mm_dp4a_i8_blk(w4[bi * 2], w4[bi * 2 + 1], xb), dot);
                }
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                float contrib = 0.0f;
                if (bi0 == 0) {
                    float g = 1.0f / (1.0f + __expf(-(dot * sr)));
                    contrib = norm_buf[((size_t)t * 4u + (size_t)m) * (size_t)n_embd + (size_t)row] * g;
                }
                contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
                contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
                if (lane == 0) sm_out[t][wid * 4 + r] = contrib * 0.25f;
            }
        }
    }
    __syncthreads();
    for (int t = wid; t < bt; t += 8) {
        int row_o = row_base + lane;
        float v = (row_o < n_embd) ? sm_out[t][lane] : 0.0f;
        if (row_o < n_embd) dst[(size_t)t * (size_t)n_embd + (size_t)row_o] = v;
        if (write_q8 && q8_out) mm_store_q8_1_warp(q8_out + (size_t)t * (size_t)(n_embd >> 5) + n_tile, v, lane);
    }
}

extern "C" {

int rad_cuda_gemm_i8_scaled_smalln(void*, const int8_t*, const float*, const int8_t*, const float*, float*, int, int, int);
int rad_cuda_gemm_i8_multi_q8in(void*, const int8_t*, const float*, int, float*, const int8_t*, const float*, int, float*, const int8_t*, const float*, int, float*, const void*, int, int);

int rad_cuda_gemm_i8_scaled(
    void* s_v, const int8_t* W, const float* sw, const int8_t* X, const float* sx, float* Y,
    int n, int k, int b)
{
    if (!mm_has_sm80() || (k & 63) != 0 || (n & 3) != 0 || b < 16) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    if (b <= 64 && rad_cuda_gemm_i8_scaled_smalln(s_v, W, sw, X, sx, Y, n, k, b) == 0) return 0;
    static int cublas_max_n = -1;
    if (cublas_max_n < 0) {
        const char* ev = getenv("RAD_I8_CUBLAS_MAX_N");
        cublas_max_n = (ev && ev[0]) ? atoi(ev) : 512;
    }
    if (b >= 128 && (b & 3) == 0 && n <= cublas_max_n && k >= 2048) {
        cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
        bool cap = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
        if (!cap) {
            cublasHandle_t h = rad_cuda_cublas_handle(s);
            int32_t alpha = 1, beta = 0;
            if (cublasGemmEx(
                    h, CUBLAS_OP_T, CUBLAS_OP_N, n, b, k,
                    &alpha, W, CUDA_R_8I, k, X, CUDA_R_8I, k,
                    &beta, Y, CUDA_R_32I, n, CUBLAS_COMPUTE_32I,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS) {
                size_t tot4 = (size_t)b * (size_t)(n >> 2);
                cu_scale_i32_to_f32_k<<<(unsigned int)((tot4 + 255u) / 256u), 256, 0, s>>>(
                    reinterpret_cast<int32_t*>(Y), sw, sx, n, b);
                return 0;
            }
        }
    }
    if (b >= 128) {
        cu_gemm_i8_scaled_k<8><<<dim3((n + 127) / 128, (b + 127) / 128), dim3(256), 0, s>>>(
            W, sw, X, sx, Y, n, k, b);
    } else {
        cu_gemm_i8_scaled_k<4><<<dim3((n + 127) / 128, (b + 63) / 64), dim3(256), 0, s>>>(
            W, sw, X, sx, Y, n, k, b);
    }
    return 0;
}

int rad_cuda_pair_i8_smallb(
    void* s_v, const int8_t* wa, const float* swa, const int8_t* wb, const float* swb,
    const void* xq, float* ya, float* yb, int n_a, int n_b, int k, int b)
{
    if (b >= 16 && b <= 64 && mm_has_sm80()) {
        return rad_cuda_gemm_i8_multi_q8in(s_v, wa, swa, n_a, ya, wb, swb, n_b, yb, nullptr, nullptr, 0, nullptr, xq, k, b);
    }
    if ((k & 31) != 0 || b < 1 || b > 16) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    const q8_1_blk_mm* xqp = reinterpret_cast<const q8_1_blk_mm*>(xq);
    dim3 g((n_a + 3) / 4 + (n_b + 3) / 4);
    switch (b) {
        case 1: cu_pair_i8_smallb_k<1><<<g, dim3(128), 0, s>>>(wa, swa, wb, swb, xqp, ya, yb, n_a, n_b, k, b); return 0;
        case 2: cu_pair_i8_smallb_k<2><<<g, dim3(128), 0, s>>>(wa, swa, wb, swb, xqp, ya, yb, n_a, n_b, k, b); return 0;
        case 3: cu_pair_i8_smallb_k<3><<<g, dim3(128), 0, s>>>(wa, swa, wb, swb, xqp, ya, yb, n_a, n_b, k, b); return 0;
        case 4: cu_pair_i8_smallb_k<4><<<g, dim3(128), 0, s>>>(wa, swa, wb, swb, xqp, ya, yb, n_a, n_b, k, b); return 0;
        case 6: cu_pair_i8_smallb_k<6><<<g, dim3(128), 0, s>>>(wa, swa, wb, swb, xqp, ya, yb, n_a, n_b, k, b); return 0;
        case 8: cu_pair_i8_smallb_k<8><<<g, dim3(128), 0, s>>>(wa, swa, wb, swb, xqp, ya, yb, n_a, n_b, k, b); return 0;
        case 12: cu_pair_i8_smallb_k<12><<<g, dim3(128), 0, s>>>(wa, swa, wb, swb, xqp, ya, yb, n_a, n_b, k, b); return 0;
        case 16: cu_pair_i8_smallb_k<16><<<g, dim3(128), 0, s>>>(wa, swa, wb, swb, xqp, ya, yb, n_a, n_b, k, b); return 0;
        default: cu_pair_i8_smallb_k<0><<<g, dim3(128), 0, s>>>(wa, swa, wb, swb, xqp, ya, yb, n_a, n_b, k, b); return 0;
    }
}

int rad_cuda_qkv_i8_smallb(
    void* s_v, const int8_t* wq, const float* swq, const int8_t* wk, const float* swk,
    const int8_t* wv, const float* swv, const void* xq, float* q, float* k_out, float* v,
    int n_q, int n_kv, int k_dim, int b)
{
    if (b >= 16 && b <= 64 && mm_has_sm80()) {
        return rad_cuda_gemm_i8_multi_q8in(s_v, wq, swq, n_q, q, wk, swk, n_kv, k_out, wv, swv, n_kv, v, xq, k_dim, b);
    }
    if ((k_dim & 31) != 0 || b < 1 || b > 16) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    const q8_1_blk_mm* xqp = reinterpret_cast<const q8_1_blk_mm*>(xq);
    dim3 g((n_q + 3) / 4 + 2 * ((n_kv + 3) / 4));
    switch (b) {
        case 1: cu_qkv_i8_smallb_k<1><<<g, dim3(128), 0, s>>>(wq, swq, wk, swk, wv, swv, xqp, q, k_out, v, n_q, n_kv, k_dim, b); return 0;
        case 2: cu_qkv_i8_smallb_k<2><<<g, dim3(128), 0, s>>>(wq, swq, wk, swk, wv, swv, xqp, q, k_out, v, n_q, n_kv, k_dim, b); return 0;
        case 3: cu_qkv_i8_smallb_k<3><<<g, dim3(128), 0, s>>>(wq, swq, wk, swk, wv, swv, xqp, q, k_out, v, n_q, n_kv, k_dim, b); return 0;
        case 4: cu_qkv_i8_smallb_k<4><<<g, dim3(128), 0, s>>>(wq, swq, wk, swk, wv, swv, xqp, q, k_out, v, n_q, n_kv, k_dim, b); return 0;
        case 6: cu_qkv_i8_smallb_k<6><<<g, dim3(128), 0, s>>>(wq, swq, wk, swk, wv, swv, xqp, q, k_out, v, n_q, n_kv, k_dim, b); return 0;
        case 8: cu_qkv_i8_smallb_k<8><<<g, dim3(128), 0, s>>>(wq, swq, wk, swk, wv, swv, xqp, q, k_out, v, n_q, n_kv, k_dim, b); return 0;
        case 12: cu_qkv_i8_smallb_k<12><<<g, dim3(128), 0, s>>>(wq, swq, wk, swk, wv, swv, xqp, q, k_out, v, n_q, n_kv, k_dim, b); return 0;
        case 16: cu_qkv_i8_smallb_k<16><<<g, dim3(128), 0, s>>>(wq, swq, wk, swk, wv, swv, xqp, q, k_out, v, n_q, n_kv, k_dim, b); return 0;
        default: cu_qkv_i8_smallb_k<0><<<g, dim3(128), 0, s>>>(wq, swq, wk, swk, wv, swv, xqp, q, k_out, v, n_q, n_kv, k_dim, b); return 0;
    }
}

int rad_cuda_gu_act_i8_smallb(
    void* s_v, const int8_t* wg, const float* swg, const int8_t* wu, const float* swu,
    const void* xq, void* act_q8, int n_ff, int k_dim, int b, int act_kind)
{
    if ((n_ff & 31) != 0 || (k_dim & 31) != 0 || b < 1 || b > 16) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    const q8_1_blk_mm* xqp = reinterpret_cast<const q8_1_blk_mm*>(xq);
    q8_1_blk_mm* oqp = reinterpret_cast<q8_1_blk_mm*>(act_q8);
    dim3 g((n_ff + 31) / 32);
    switch (b) {
        case 1: cu_gu_act_i8_smallb_k<1><<<g, dim3(512), 0, s>>>(wg, swg, wu, swu, xqp, oqp, n_ff, k_dim, b, act_kind); return 0;
        case 2: cu_gu_act_i8_smallb_k<2><<<g, dim3(512), 0, s>>>(wg, swg, wu, swu, xqp, oqp, n_ff, k_dim, b, act_kind); return 0;
        case 3: cu_gu_act_i8_smallb_k<3><<<g, dim3(512), 0, s>>>(wg, swg, wu, swu, xqp, oqp, n_ff, k_dim, b, act_kind); return 0;
        case 4: cu_gu_act_i8_smallb_k<4><<<g, dim3(512), 0, s>>>(wg, swg, wu, swu, xqp, oqp, n_ff, k_dim, b, act_kind); return 0;
        case 6: cu_gu_act_i8_smallb_k<6><<<g, dim3(512), 0, s>>>(wg, swg, wu, swu, xqp, oqp, n_ff, k_dim, b, act_kind); return 0;
        case 8: cu_gu_act_i8_smallb_k<8><<<g, dim3(512), 0, s>>>(wg, swg, wu, swu, xqp, oqp, n_ff, k_dim, b, act_kind); return 0;
        case 12: cu_gu_act_i8_smallb_k<12><<<g, dim3(512), 0, s>>>(wg, swg, wu, swu, xqp, oqp, n_ff, k_dim, b, act_kind); return 0;
        case 16: cu_gu_act_i8_smallb_k<16><<<g, dim3(512), 0, s>>>(wg, swg, wu, swu, xqp, oqp, n_ff, k_dim, b, act_kind); return 0;
        default: cu_gu_act_i8_smallb_k<0><<<g, dim3(512), 0, s>>>(wg, swg, wu, swu, xqp, oqp, n_ff, k_dim, b, act_kind); return 0;
    }
}

int rad_cuda_hc_down_silu_inject_i8(
    void* s_v, const int8_t* w, const float* sw, const void* xq, void* q8_out, float* inject_g,
    int n_out, int low_rank, int k_dim, int hc_mult, int b, int fused_inject)
{
    if (b < 1 || b > 16 || hc_mult < 1 || hc_mult > 4 || (low_rank & 31) != 0 || (k_dim & 31) != 0 || !q8_out) return 1;
    int n_act = fused_inject ? (low_rank + hc_mult) : low_rank;
    if (n_act > n_out) n_act = n_out;
    cudaStream_t s = (cudaStream_t)s_v;
    const q8_1_blk_mm* xqp = reinterpret_cast<const q8_1_blk_mm*>(xq);
    q8_1_blk_mm* oqp = reinterpret_cast<q8_1_blk_mm*>(q8_out);
    dim3 g((n_act + 31) / 32);
    switch (b) {
        case 1: cu_hc_down_silu_inject_i8_k<1><<<g, dim3(512), 0, s>>>(w, sw, xqp, oqp, inject_g, n_out, low_rank, k_dim, hc_mult, b, fused_inject); return 0;
        case 2: cu_hc_down_silu_inject_i8_k<2><<<g, dim3(512), 0, s>>>(w, sw, xqp, oqp, inject_g, n_out, low_rank, k_dim, hc_mult, b, fused_inject); return 0;
        case 3: cu_hc_down_silu_inject_i8_k<3><<<g, dim3(512), 0, s>>>(w, sw, xqp, oqp, inject_g, n_out, low_rank, k_dim, hc_mult, b, fused_inject); return 0;
        case 4: cu_hc_down_silu_inject_i8_k<4><<<g, dim3(512), 0, s>>>(w, sw, xqp, oqp, inject_g, n_out, low_rank, k_dim, hc_mult, b, fused_inject); return 0;
        case 6: cu_hc_down_silu_inject_i8_k<6><<<g, dim3(512), 0, s>>>(w, sw, xqp, oqp, inject_g, n_out, low_rank, k_dim, hc_mult, b, fused_inject); return 0;
        case 8: cu_hc_down_silu_inject_i8_k<8><<<g, dim3(512), 0, s>>>(w, sw, xqp, oqp, inject_g, n_out, low_rank, k_dim, hc_mult, b, fused_inject); return 0;
        case 12: cu_hc_down_silu_inject_i8_k<12><<<g, dim3(512), 0, s>>>(w, sw, xqp, oqp, inject_g, n_out, low_rank, k_dim, hc_mult, b, fused_inject); return 0;
        case 16: cu_hc_down_silu_inject_i8_k<16><<<g, dim3(512), 0, s>>>(w, sw, xqp, oqp, inject_g, n_out, low_rank, k_dim, hc_mult, b, fused_inject); return 0;
        default: cu_hc_down_silu_inject_i8_k<0><<<g, dim3(512), 0, s>>>(w, sw, xqp, oqp, inject_g, n_out, low_rank, k_dim, hc_mult, b, fused_inject); return 0;
    }
}

int rad_cuda_hc_up_collapse_i8_smallb(
    void* s_v, const int8_t* w, const float* sw, const void* xq, const float* norm_buf,
    float* dst, void* q8_out, int n_embd, int low_rank, int hc_mult, int b, int write_q8)
{
    if (hc_mult != 4 || b < 1 || b > 16 || (n_embd & 31) != 0 || (low_rank & 31) != 0) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    const q8_1_blk_mm* xqp = reinterpret_cast<const q8_1_blk_mm*>(xq);
    q8_1_blk_mm* oqp = reinterpret_cast<q8_1_blk_mm*>(q8_out);
    dim3 g((n_embd + 31) / 32);
    switch (b) {
        case 1: cu_hc_up_collapse_i8_smallb_k<1><<<g, dim3(256), 0, s>>>(w, sw, xqp, norm_buf, dst, oqp, n_embd, low_rank, b, write_q8); return 0;
        case 2: cu_hc_up_collapse_i8_smallb_k<2><<<g, dim3(256), 0, s>>>(w, sw, xqp, norm_buf, dst, oqp, n_embd, low_rank, b, write_q8); return 0;
        case 3: cu_hc_up_collapse_i8_smallb_k<3><<<g, dim3(256), 0, s>>>(w, sw, xqp, norm_buf, dst, oqp, n_embd, low_rank, b, write_q8); return 0;
        case 4: cu_hc_up_collapse_i8_smallb_k<4><<<g, dim3(256), 0, s>>>(w, sw, xqp, norm_buf, dst, oqp, n_embd, low_rank, b, write_q8); return 0;
        case 6: cu_hc_up_collapse_i8_smallb_k<6><<<g, dim3(256), 0, s>>>(w, sw, xqp, norm_buf, dst, oqp, n_embd, low_rank, b, write_q8); return 0;
        case 8: cu_hc_up_collapse_i8_smallb_k<8><<<g, dim3(256), 0, s>>>(w, sw, xqp, norm_buf, dst, oqp, n_embd, low_rank, b, write_q8); return 0;
        case 12: cu_hc_up_collapse_i8_smallb_k<12><<<g, dim3(256), 0, s>>>(w, sw, xqp, norm_buf, dst, oqp, n_embd, low_rank, b, write_q8); return 0;
        case 16: cu_hc_up_collapse_i8_smallb_k<16><<<g, dim3(256), 0, s>>>(w, sw, xqp, norm_buf, dst, oqp, n_embd, low_rank, b, write_q8); return 0;
        default: cu_hc_up_collapse_i8_smallb_k<0><<<g, dim3(256), 0, s>>>(w, sw, xqp, norm_buf, dst, oqp, n_embd, low_rank, b, write_q8); return 0;
    }
}

int rad_cuda_gemm_i8_smallb(
    void* s_v, const int8_t* W, const float* sw, const void* xq, float* Y,
    int n, int k, int b)
{
    if ((k & 31) != 0 || b < 1 || b > 16) return 1;
    cudaStream_t s = (cudaStream_t)s_v;
    const q8_1_blk_mm* xqp = reinterpret_cast<const q8_1_blk_mm*>(xq);
    dim3 gr((n + 3) / 4);
    switch (b) {
        case 1: cu_gemm_i8_dp4a_smallb_k<1><<<gr, dim3(128), 0, s>>>(W, sw, xqp, Y, n, k); return 0;
        case 2: cu_gemm_i8_dp4a_smallb_k<2><<<gr, dim3(128), 0, s>>>(W, sw, xqp, Y, n, k); return 0;
        case 3: cu_gemm_i8_dp4a_smallb_k<3><<<gr, dim3(128), 0, s>>>(W, sw, xqp, Y, n, k); return 0;
        case 4: cu_gemm_i8_dp4a_smallb_k<4><<<gr, dim3(128), 0, s>>>(W, sw, xqp, Y, n, k); return 0;
        case 5: cu_gemm_i8_dp4a_smallb_k<5><<<gr, dim3(128), 0, s>>>(W, sw, xqp, Y, n, k); return 0;
        case 6: cu_gemm_i8_dp4a_smallb_k<6><<<gr, dim3(128), 0, s>>>(W, sw, xqp, Y, n, k); return 0;
        case 7: cu_gemm_i8_dp4a_smallb_k<7><<<gr, dim3(128), 0, s>>>(W, sw, xqp, Y, n, k); return 0;
        case 8: cu_gemm_i8_dp4a_smallb_k<8><<<gr, dim3(128), 0, s>>>(W, sw, xqp, Y, n, k); return 0;
        case 12: cu_gemm_i8_dp4a_smallb_k<12><<<gr, dim3(128), 0, s>>>(W, sw, xqp, Y, n, k); return 0;
        case 16: cu_gemm_i8_dp4a_smallb_k<16><<<gr, dim3(128), 0, s>>>(W, sw, xqp, Y, n, k); return 0;
        default: cu_gemm_i8_dp4a_b9_16_k<<<gr, dim3(128), 0, s>>>(W, sw, xqp, Y, n, k, b); return 0;
    }
}

int rad_cuda_hc_up_collapse_i8(
    void* s_v, const int8_t* W, const float* sw, const int8_t* X, const float* sx,
    const float* norm_buf, const float* norm_sx, float* dst, void* q8_out,
    uint8_t* mx_x8, uint8_t* mx_sx8, int k_sf_pad, int n_embd, int low_rank, int b, int write_q8, int norm_is_f16)
{
    if (!mm_has_sm80() || (n_embd & 63) != 0 || (low_rank & 63) != 0 || b < 17) return 1;
    cu_hc_up_collapse_i8_k<<<dim3((n_embd + 63) / 64, (b + 63) / 64), dim3(256), 0, (cudaStream_t)s_v>>>(
        W, sw, X, sx, norm_buf, norm_sx, dst, reinterpret_cast<q8_1_blk_mm*>(q8_out), mx_x8, mx_sx8, k_sf_pad, n_embd, low_rank, b, write_q8, norm_is_f16);
    return 0;
}

int rad_cuda_qsa_gqa8_mma_dh256(
    void* s_v, const float* q, const __half* kc, const __half* vc,
    const uint64_t* d_tree_anc, const uint32_t* grp_union, const int* grp_union_cnt,
    float* out, const int* d_pos0, int pos0_imm, int b, int n_head, int n_head_kv,
    int max_ctx, int kpool, float softcap, int is_tree)
{
    int use16 = (kpool < 0 || grp_union == nullptr) ? 1 : 0;
    int kp = (kpool < 0) ? -kpool : kpool;
    if (!mm_has_sm80() || n_head_kv <= 0 || n_head != n_head_kv * 8 || b < 32 || (32 % kp) != 0) return 1;
    if (use16) {
        static int sm16_ok = -1;
        if (sm16_ok < 0) {
            int dev = 0, mx = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&mx, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                mx >= 92160 &&
                cudaFuncSetAttribute(cu_qsa_gqa8_mma_dh256_k<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 92160) == cudaSuccess) {
                sm16_ok = 1;
            } else {
                sm16_ok = 0;
            }
        }
        if (sm16_ok) {
            int n_grps = (b + 15) / 16;
            cu_qsa_gqa8_mma_dh256_k<16><<<dim3(n_head_kv, n_grps), dim3(512), 92160, (cudaStream_t)s_v>>>(
                q, kc, vc, d_tree_anc, grp_union, grp_union_cnt, out,
                d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kp, softcap, is_tree);
            return 0;
        }
        if (grp_union != nullptr) return 1;
    }
    static int sm8_ok = -1;
    if (sm8_ok < 0) {
        sm8_ok = (cudaFuncSetAttribute(cu_qsa_gqa8_mma_dh256_k<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176) == cudaSuccess) ? 1 : 0;
    }
    if (!sm8_ok) return 1;
    int n_grps = (b + 7) / 8;
    cu_qsa_gqa8_mma_dh256_k<8><<<dim3(n_head_kv, n_grps), dim3(256), 50176, (cudaStream_t)s_v>>>(
        q, kc, vc, d_tree_anc, grp_union, grp_union_cnt, out,
        d_pos0, pos0_imm, b, n_head, n_head_kv, max_ctx, kp, softcap, is_tree);
    return 0;
}

int rad_cuda_ple_conv_add_par(
    void* s_v, const float* gv, const float* gv_normed, const float* conv_w,
    float* conv_state, float* streams, int hc_dim, int kern, int dil, int b)
{
    cudaStream_t s = (cudaStream_t)s_v;
    int hist = (kern - 1) * dil;
    if (kern == 4 && dil == 1 && (hc_dim & 3) == 0) {
        cu_ple_conv_add_par_f4_k<<<dim3(((hc_dim >> 2) + 255) / 256, (b + 15) / 16), dim3(256), 0, s>>>(
            gv, gv_normed, conv_w, conv_state, streams, hc_dim, b);
    } else {
        cu_ple_conv_add_par_k<<<dim3((hc_dim + 255) / 256, (b + 15) / 16), dim3(256), 0, s>>>(
            gv, gv_normed, conv_w, conv_state, streams, hc_dim, kern, dil, b);
    }
    cu_ple_conv_state_k<<<dim3((hc_dim + 255) / 256), dim3(256), 0, s>>>(
        gv_normed, conv_state, hc_dim, hist, b);
    return 0;
}

}
