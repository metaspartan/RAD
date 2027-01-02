#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <mutex>

__device__ __forceinline__ void dsa_mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void dsa_mma_m16n8k16_f16_acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void dsa_mma_m16n8k16_f16_zero(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    uint32_t z = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z)
    );
}

__device__ __forceinline__ uint32_t dsa_scale_h2_u32(uint32_t h2_u32, float scale) {
    float2 f = __half22float2(*reinterpret_cast<const half2*>(&h2_u32));
    half2 h = __float22half2_rn(make_float2(f.x * scale, f.y * scale));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void dsa_mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint16_t dsa_h2_to_e4m3x2(half2 h) {
    return static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint16_t dsa_f32x2_to_e4m3x2(float a, float b) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t dsa_float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void dsa_cp_async16(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#else
    *reinterpret_cast<uint4*>(smem_dst) = valid ? __ldg(reinterpret_cast<const uint4*>(gmem_src)) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void dsa_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}

__device__ __forceinline__ void dsa_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n");
#endif
}

static __device__ __constant__ double c_dsa_rope_raw_10k[32] = {
    1.00000000000000000e+00, 7.49894209332455874e-01, 5.62341325190349073e-01, 4.21696503428582226e-01,
    3.16227766016837941e-01, 2.37137370566165517e-01, 1.77827941003892293e-01, 1.33352143216332403e-01,
    1.00000000000000006e-01, 7.49894209332455791e-02, 5.62341325190349114e-02, 4.21696503428582239e-02,
    3.16227766016837913e-02, 2.37137370566165538e-02, 1.77827941003892293e-02, 1.33352143216332406e-02,
    1.00000000000000002e-02, 7.49894209332455791e-03, 5.62341325190349097e-03, 4.21696503428582292e-03,
    3.16227766016837939e-03, 2.37137370566165538e-03, 1.77827941003892275e-03, 1.33352143216332406e-03,
    1.00000000000000002e-03, 7.49894209332455856e-04, 5.62341325190349097e-04, 4.21696503428582237e-04,
    3.16227766016837939e-04, 2.37137370566165538e-04, 1.77827941003892270e-04, 1.33352143216332395e-04
};

static __device__ __constant__ double c_dsa_rope_raw_160k[32] = {
    1.00000000000000000e+00, 6.87656021933632067e-01, 4.72870804501587916e-01, 3.25172456312118163e-01,
    2.23606797749978964e-01, 1.53764561018068763e-01, 1.05737126344056409e-01, 7.27107716724476882e-02,
    5.00000000000000028e-02, 3.43828010966816047e-02, 2.36435402250793937e-02, 1.62586228156059096e-02,
    1.11803398874989485e-02, 7.68822805090343866e-03, 5.28685631720282080e-03, 3.63553858362238415e-03,
    2.50000000000000005e-03, 1.71914005483408028e-03, 1.18217701125396973e-03, 8.12931140780295434e-04,
    5.59016994374947470e-04, 3.84411402545171922e-04, 2.64342815860141040e-04, 1.81776929181119202e-04,
    1.25000000000000003e-04, 8.59570027417040167e-05, 5.91088505626984905e-05, 4.06465570390147717e-05,
    2.79508497187473722e-05, 1.92205701272585975e-05, 1.32171407930070517e-05, 9.08884645905596112e-06
};

static __device__ __constant__ double c_dsa_rope_yarn_10k[32] = {
    1.00000000000000000e+00, 7.49894209332455874e-01, 5.62341325190349073e-01, 4.21696503428582226e-01,
    3.16227766016837941e-01, 2.37137370566165517e-01, 1.77827941003892293e-01, 1.33352143216332403e-01,
    1.00000000000000006e-01, 7.49894209332455791e-02, 5.62341325190349114e-02, 4.21696503428582239e-02,
    3.16227766016837913e-02, 2.37137370566165538e-02, 1.77827941003892293e-02, 1.33352143216332406e-02,
    1.00000000000000002e-02, 7.49894209332455791e-03, 5.62341325190349097e-03, 4.21696503428582292e-03,
    3.16227766016837939e-03, 2.20036117881105501e-03, 1.52179680282177039e-03, 1.04501919924337408e-03,
    7.11538461538461478e-04, 4.79499662698156914e-04, 3.19020559482986515e-04, 2.08820864678576783e-04,
    1.33788670237892964e-04, 8.32260964006254167e-05, 4.95866373953161025e-05, 2.75679911456841033e-05
};

static __device__ __constant__ double c_dsa_rope_yarn_160k[32] = {
    1.00000000000000000e+00, 6.87656021933632067e-01, 4.72870804501587916e-01, 3.25172456312118163e-01,
    2.23606797749978964e-01, 1.53764561018068763e-01, 1.05737126344056409e-01, 7.27107716724476882e-02,
    5.00000000000000028e-02, 3.43828010966816047e-02, 2.36435402250793937e-02, 1.62586228156059096e-02,
    1.11803398874989485e-02, 7.68822805090343866e-03, 5.28685631720282080e-03, 3.63553858362238415e-03,
    2.26562500000000028e-03, 1.39680129455269021e-03, 8.49689726838790695e-04, 5.08081962987684673e-04,
    2.96977778261690850e-04, 1.68179988613512740e-04, 9.08678429519234961e-05, 4.54442322952797938e-05,
    1.95312499999999970e-05, 5.37231267135650104e-06, 3.69430316016865566e-06, 2.54040981493842323e-06,
    1.74692810742171076e-06, 1.20128563295366234e-06, 8.26071299562940729e-07, 5.68052903690997570e-07
};

__device__ __forceinline__ float dsa_yarn_angle(int pos, int ri, int rope_dim, float theta, int orig_len) {
    double freq;
    if (rope_dim == 64 && (unsigned)ri < 32u && (orig_len == 65536 || orig_len <= 0) && (theta == 160000.0f || theta == 10000.0f)) {
        if (orig_len == 65536) {
            freq = (theta == 160000.0f) ? c_dsa_rope_yarn_160k[ri] : c_dsa_rope_yarn_10k[ri];
        } else {
            freq = (theta == 160000.0f) ? c_dsa_rope_raw_160k[ri] : c_dsa_rope_raw_10k[ri];
        }
    } else {
        double d_theta = (double)theta;
        double d_rdim = (double)rope_dim;
        freq = pow(d_theta, -(double)(2 * ri) / d_rdim);
        if (orig_len > 0) {
            constexpr double two_pi = 6.28318530717958647692;
            double orig_ctx = (double)orig_len;
            double inv_2logt = 0.5 / log(d_theta);
            double low = fmax(floor(d_rdim * log(orig_ctx / (32.0 * two_pi)) * inv_2logt), 0.0);
            double high = fmin(ceil(d_rdim * log(orig_ctx / two_pi) * inv_2logt), (double)(rope_dim - 1));
            double ramp = fmin(fmax(((double)ri - low) / fmax(high - low, 0.001), 0.0), 1.0);
            freq = (freq / 16.0) * ramp + freq * (1.0 - ramp);
        }
    }
    double ang = (double)pos * freq;
    ang -= rint(ang * 0.15915494309189533577) * 6.28318530717958647692;
    return (float)ang;
}

__global__ void idx_weights_proj_f16_k(
    const half* __restrict__ x,
    const half* __restrict__ w,
    float* __restrict__ out,
    int M,
    int H,
    int D
) {
    int h = blockIdx.x;
    int m0 = blockIdx.y * 4;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int d4 = D >> 2;
    const uint2* w2 = reinterpret_cast<const uint2*>(w + (size_t)h * D);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    bool v0 = (m0 + 0 < M), v1 = (m0 + 1 < M), v2 = (m0 + 2 < M), v3 = (m0 + 3 < M);
    const uint2* x0 = v0 ? reinterpret_cast<const uint2*>(x + (size_t)(m0 + 0) * D) : nullptr;
    const uint2* x1 = v1 ? reinterpret_cast<const uint2*>(x + (size_t)(m0 + 1) * D) : nullptr;
    const uint2* x2 = v2 ? reinterpret_cast<const uint2*>(x + (size_t)(m0 + 2) * D) : nullptr;
    const uint2* x3 = v3 ? reinterpret_cast<const uint2*>(x + (size_t)(m0 + 3) * D) : nullptr;
    for (int i = t; i < d4; i += blockDim.x) {
        uint2 wq = __ldg(w2 + i);
        float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wq.x));
        float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wq.y));
        if (v0) {
            uint2 xq = __ldg(x0 + i);
            float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            acc0 = fmaf(wa.x, xa.x, fmaf(wa.y, xa.y, fmaf(wb.x, xb.x, fmaf(wb.y, xb.y, acc0))));
        }
        if (v1) {
            uint2 xq = __ldg(x1 + i);
            float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            acc1 = fmaf(wa.x, xa.x, fmaf(wa.y, xa.y, fmaf(wb.x, xb.x, fmaf(wb.y, xb.y, acc1))));
        }
        if (v2) {
            uint2 xq = __ldg(x2 + i);
            float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            acc2 = fmaf(wa.x, xa.x, fmaf(wa.y, xa.y, fmaf(wb.x, xb.x, fmaf(wb.y, xb.y, acc2))));
        }
        if (v3) {
            uint2 xq = __ldg(x3 + i);
            float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            acc3 = fmaf(wa.x, xa.x, fmaf(wa.y, xa.y, fmaf(wb.x, xb.x, fmaf(wb.y, xb.y, acc3))));
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, m);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, m);
        acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, m);
        acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, m);
    }
    __shared__ float sm[4][8];
    if (lane == 0) {
        sm[0][warp] = acc0;
        sm[1][warp] = acc1;
        sm[2][warp] = acc2;
        sm[3][warp] = acc3;
    }
    __syncthreads();
    if (warp < 4) {
        float val = (lane < 8) ? sm[warp][lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, m);
        if (lane == 0 && m0 + warp < M) {
            out[(size_t)(m0 + warp) * H + h] = val;
        }
    }
}

template <int BM>
__global__ __launch_bounds__(128, 4)
void idx_weights_proj_mma_f16_k(
    const half* __restrict__ x,
    const half* __restrict__ w,
    float* __restrict__ out,
    int M,
    int D
) {
    constexpr int WM = BM / 16;
    constexpr int WN = 4 / WM;
    constexpr int N_TILES = 4 / WN;
    int m0 = blockIdx.x * BM;
    if (m0 >= M) return;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int warp_m = warp / WN;
    int warp_n = warp % WN;
    int m_warp = m0 + warp_m * 16;
    int n_warp = warp_n * (N_TILES * 8);

    __shared__ alignas(16) half s_x[2][BM][40];
    __shared__ alignas(16) half s_w[2][32][40];

    float d0[N_TILES], d1[N_TILES], d2[N_TILES], d3[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        d0[nt] = 0.0f;
        d1[nt] = 0.0f;
        d2[nt] = 0.0f;
        d3[nt] = 0.0f;
    }

    auto load_tile = [&](int dst_buf, int k_base) {
        #pragma unroll
        for (int i = t; i < BM * 4; i += 128) {
            int r = i >> 2;
            int c8 = i & 3;
            int gm = m0 + r;
            int gk = k_base + c8 * 8;
            bool ok = (gm < M) && (gk < D);
            dsa_cp_async16(&s_x[dst_buf][r][c8 * 8], ok ? (x + (size_t)gm * D + gk) : x, ok);
        }
        {
            int wr = t >> 2;
            int wc8 = t & 3;
            int gk = k_base + wc8 * 8;
            bool ok = (gk < D);
            dsa_cp_async16(&s_w[dst_buf][wr][wc8 * 8], ok ? (w + (size_t)wr * D + gk) : w, ok);
        }
        dsa_cp_async_commit();
    };

    if (D > 0) {
        int buf = 0;
        load_tile(0, 0);
        dsa_cp_async_wait0();
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int ar = lane & 15;
        int ac = (lane >> 4) << 3;
        int kr2 = lane & 7;
        int kr4 = (lane & 7) + ((lane >> 4) << 3);
        int kc = ((lane >> 3) & 1) << 3;
#endif
        for (int k = 0; k < D; k += 32) {
            bool has_next = (k + 32 < D);
            if (has_next) load_tile(buf ^ 1, k + 32);
            #pragma unroll
            for (int ks = 0; ks < 32; ks += 16) {
                uint32_t a0, a1, a2, a3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x[buf][warp_m * 16 + ar][ks + ac]));
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(a_addr)
                );
#else
                int ko0 = ks + tid * 2;
                int ko1 = ko0 + 8;
                a0 = *reinterpret_cast<const uint32_t*>(&s_x[buf][warp_m * 16 + group_id][ko0]);
                a1 = *reinterpret_cast<const uint32_t*>(&s_x[buf][warp_m * 16 + group_id + 8][ko0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_x[buf][warp_m * 16 + group_id][ko1]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_x[buf][warp_m * 16 + group_id + 8][ko1]);
#endif
                if constexpr (N_TILES == 1) {
                    uint32_t b0, b1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                    uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[buf][n_warp + kr2][ks + kc]));
                    asm volatile(
                        "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                        : "=r"(b0), "=r"(b1)
                        : "r"(b_addr)
                    );
#else
                    int ko0 = ks + tid * 2;
                    int ko1 = ko0 + 8;
                    b0 = *reinterpret_cast<const uint32_t*>(&s_w[buf][n_warp + group_id][ko0]);
                    b1 = *reinterpret_cast<const uint32_t*>(&s_w[buf][n_warp + group_id][ko1]);
#endif
                    dsa_mma_m16n8k16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; nt += 2) {
                        uint32_t b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                        uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[buf][n_warp + nt * 8 + kr4][ks + kc]));
                        asm volatile(
                            "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                            : "r"(b_addr)
                        );
#else
                        int ko0 = ks + tid * 2;
                        int ko1 = ko0 + 8;
                        b00 = *reinterpret_cast<const uint32_t*>(&s_w[buf][n_warp + nt * 8 + group_id][ko0]);
                        b01 = *reinterpret_cast<const uint32_t*>(&s_w[buf][n_warp + nt * 8 + group_id][ko1]);
                        b10 = *reinterpret_cast<const uint32_t*>(&s_w[buf][n_warp + nt * 8 + 8 + group_id][ko0]);
                        b11 = *reinterpret_cast<const uint32_t*>(&s_w[buf][n_warp + nt * 8 + 8 + group_id][ko1]);
#endif
                        dsa_mma_m16n8k16_f32(d0[nt], d1[nt], d2[nt], d3[nt], a0, a1, a2, a3, b00, b01);
                        dsa_mma_m16n8k16_f32(d0[nt + 1], d1[nt + 1], d2[nt + 1], d3[nt + 1], a0, a1, a2, a3, b10, b11);
                    }
                }
            }
            if (has_next) {
                dsa_cp_async_wait0();
                __syncthreads();
                buf ^= 1;
            }
        }
    }

    int r0 = m_warp + group_id;
    int r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int c0 = n_warp + nt * 8 + tid * 2;
        if (r0 < M) {
            out[(size_t)r0 * 32 + c0] = d0[nt];
            out[(size_t)r0 * 32 + c0 + 1] = d1[nt];
        }
        if (r1 < M) {
            out[(size_t)r1 * 32 + c0] = d2[nt];
            out[(size_t)r1 * 32 + c0 + 1] = d3[nt];
        }
    }
}

__global__ void idx_k_norm_rope_scatter_f16_k(
    const half* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ k_cache,
    int c_start,
    int n_new,
    const int* __restrict__ d_start_pos,
    int m_tokens,
    int comp_ratio,
    int comp_cap,
    int rope_dim,
    float theta,
    int orig_len,
    float eps
) {
    int c_beg = c_start;
    int count = n_new;
    if (d_start_pos) {
        int sp = *d_start_pos;
        c_beg = sp / comp_ratio;
        int c_end = (sp + m_tokens) / comp_ratio;
        count = c_end - c_beg;
    }
    int idx = blockIdx.x;
    if (idx >= count) return;
    int c = c_beg + idx;
    int t = threadIdx.x;
    const half* src = k_in + (size_t)idx * 128;
    __shared__ float s_v[128];
    __shared__ float sm[4];
    float v = __half2float(src[t]);
    s_v[t] = v;
    float ss = v * v;
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? sm[lane] : 0.0f;
        for (int m = 2; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
        if (lane == 0) sm[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_v[t] = v * sm[0] * __bfloat162float(norm_w[t]);
    __syncthreads();
    int half_r = rope_dim >> 1;
    int rope_off = 128 - rope_dim;
    if (t < half_r) {
        float ang = dsa_yarn_angle(c * comp_ratio, t, rope_dim, theta, orig_len);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float x0 = s_v[rope_off + 2 * t];
        float x1 = s_v[rope_off + 2 * t + 1];
        s_v[rope_off + 2 * t] = x0 * cs - x1 * sn;
        s_v[rope_off + 2 * t + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    float fv = s_v[t];
    float am = fabsf(fv);
    for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, m));
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? sm[lane] : 0.0f;
        for (int m = 2; m > 0; m >>= 1) tot = fmaxf(tot, __shfl_xor_sync(0xFFFFFFFFu, tot, m));
        if (lane == 0) sm[0] = (tot > 1e-12f) ? (tot * (1.0f / 448.0f)) : 0.0f;
    }
    __syncthreads();
    float sc = sm[0];
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint8_t* dst = reinterpret_cast<uint8_t*>(k_cache) + (size_t)(c % comp_cap) * 144ULL;
    __nv_fp8_e4m3 q8(fminf(fmaxf(fv * inv, -448.0f), 448.0f));
    dst[t] = q8.__x;
    if (t == 0) *reinterpret_cast<float*>(dst + 128) = sc;
}

__global__ void idx_k_quant_scatter_f16_k(
    const half* __restrict__ k_in,
    half* __restrict__ k_cache,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int n_new,
    int comp_cap
) {
    int idx = blockIdx.x;
    if (idx >= n_new) return;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int start_pos = d_start_pos ? d_start_pos[0] : start_pos_val;
    int c = start_pos + idx;
    float fv = __half2float(k_in[(size_t)idx * 128 + t]);
    float am = fabsf(fv);
    for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, m));
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? sm[lane] : 0.0f;
        for (int m = 2; m > 0; m >>= 1) tot = fmaxf(tot, __shfl_xor_sync(0xFFFFFFFFu, tot, m));
        if (lane == 0) sm[0] = (tot > 1e-12f) ? (tot * (1.0f / 448.0f)) : 0.0f;
    }
    __syncthreads();
    float sc = sm[0];
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint8_t* dst = reinterpret_cast<uint8_t*>(k_cache) + (size_t)(c % comp_cap) * 144ULL;
    __nv_fp8_e4m3 q8(fminf(fmaxf(fv * inv, -448.0f), 448.0f));
    dst[t] = q8.__x;
    if (t == 0) *reinterpret_cast<float*>(dst + 128) = sc;
}

__global__ void idx_gather_comp_new_f16_k(
    const half* __restrict__ comp_kv,
    half* __restrict__ out_tmp,
    int c_start,
    int n_new,
    const int* __restrict__ d_start_pos,
    int m_tokens,
    int comp_ratio,
    int comp_cap
) {
    int c_beg = c_start;
    int count = n_new;
    if (d_start_pos) {
        int sp = *d_start_pos;
        c_beg = sp / comp_ratio;
        int c_end = (sp + m_tokens) / comp_ratio;
        count = c_end - c_beg;
    }
    int idx = blockIdx.y;
    if (idx >= count) return;
    int i8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i8 < 64) {
        int c_abs = c_beg + idx;
        int c = c_abs % comp_cap;
        uint4 v = __ldg(reinterpret_cast<const uint4*>(comp_kv + (size_t)c * 512) + i8);
        if (i8 >= 56) {
            int pos = c_abs * comp_ratio;
            int ri0 = (i8 - 56) * 4;
            half2* h2 = reinterpret_cast<half2*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float ang = dsa_yarn_angle(pos, ri0 + j, 64, 160000.0f, 65536);
                float sn, cs;
                sincosf(ang, &sn, &cs);
                float2 xv = __half22float2(h2[j]);
                float rx = xv.x * cs + xv.y * sn;
                float ry = -xv.x * sn + xv.y * cs;
                h2[j] = __float22half2_rn(make_float2(rx, ry));
            }
        }
        reinterpret_cast<uint4*>(out_tmp + (size_t)idx * 512)[i8] = v;
    }
}

__device__ __forceinline__ uint16_t dsa_float_to_ord16(float x) {
    __nv_bfloat16 bf = __float2bfloat16_rn(x);
    uint16_t u = __bfloat16_as_ushort(bf);
    return (u & 0x8000u) ? (uint16_t)(~u) : (uint16_t)(u | 0x8000u);
}

__global__ __launch_bounds__(256)
void idx_score_mma_f16_k(
    const half* __restrict__ q_idx,
    const half* __restrict__ k_cache,
    const float* __restrict__ w_idx,
    uint16_t* __restrict__ scores_out,
    int row_off,
    int n_rows,
    int rows_per_cta,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int score_stride
) {
    int c0 = blockIdx.x * 64;
    int mr0 = blockIdx.y * rows_per_cta;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int mr_max = mr0 + rows_per_cta - 1;
    if (mr_max >= n_rows) mr_max = n_rows - 1;
    int sl_max = start_pos + row_off + mr_max + 1;
    if (sl_max > max_ctx) sl_max = max_ctx;
    int vis_max = sl_max / comp_ratio;
    if (c0 >= vis_max) return;

    __shared__ half s_k[64][136];
    __shared__ half s_q[32][136];
    __shared__ float s_w[32];
    __shared__ float s_part[4][2][16];

    for (int i = t; i < 1024; i += 256) {
        int r = i >> 4;
        int c8 = i & 15;
        int cp = c0 + r;
        uint4 v = (cp < vis_max)
            ? __ldg(reinterpret_cast<const uint4*>(k_cache + (size_t)cp * 128) + c8)
            : make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(s_k[r])[c8] = v;
    }
    __syncthreads();

    int h_base = hg * 16;
    int k_base = wg * 16;

    for (int sub = 0; sub < rows_per_cta; ++sub) {
        int local_r = mr0 + sub;
        if (local_r >= n_rows) break;
        int global_r = row_off + local_r;
        int sl = start_pos + global_r + 1;
        if (sl > max_ctx) sl = max_ctx;
        int vis = sl / comp_ratio;
        if (c0 >= vis) continue;

        const half* q_ptr = q_idx + (size_t)global_r * 32 * 128;
        for (int i = t; i < 512; i += 256) {
            int r = i >> 4;
            int c8 = i & 15;
            reinterpret_cast<uint4*>(s_q[r])[c8] =
                __ldg(reinterpret_cast<const uint4*>(q_ptr + (size_t)r * 128) + c8);
        }
        if (t < 32) {
            s_w[t] = w_idx[(size_t)global_r * 32 + t];
        }
        __syncthreads();

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            int ko0 = ks + tid * 2;
            int ko1 = ko0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko1]);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko1]);
            dsa_mma_m16n8k16_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
            dsa_mma_m16n8k16_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
        }

        float w0 = s_w[h_base + group_id];
        float w1 = s_w[h_base + group_id + 8];
        float p0 = w0 * fmaxf(d00, 0.0f) + w1 * fmaxf(d02, 0.0f);
        float p1 = w0 * fmaxf(d01, 0.0f) + w1 * fmaxf(d03, 0.0f);
        float p2 = w0 * fmaxf(d10, 0.0f) + w1 * fmaxf(d12, 0.0f);
        float p3 = w0 * fmaxf(d11, 0.0f) + w1 * fmaxf(d13, 0.0f);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 16);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 16);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 8);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 8);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 4);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 4);

        if (group_id == 0) {
            s_part[wg][hg][tid * 2] = p0;
            s_part[wg][hg][tid * 2 + 1] = p1;
            s_part[wg][hg][8 + tid * 2] = p2;
            s_part[wg][hg][8 + tid * 2 + 1] = p3;
        }
        __syncthreads();
        if (t < 64) {
            int cp = c0 + t;
            if (cp < vis) {
                int swg = t >> 4;
                int sk = t & 15;
                scores_out[(size_t)local_r * score_stride + cp] = dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]);
            }
        }
        __syncthreads();
    }
}

constexpr size_t kDsaBlk8InitCap = 2097152ULL;

struct DsaWs {
    uint8_t* q_fp8 = nullptr;
    float* q_ws = nullptr;
    uint16_t* p_sc = nullptr;
    int32_t* p_idx = nullptr;
    int32_t* grp_meta = nullptr;
    uint16_t* blk8_max = nullptr;
    size_t blk8_max_cap = 0;
    uint8_t* sb_k = nullptr;
    size_t sb_k_cap = 0;
    uint16_t* sb_scores = nullptr;
    int32_t* sb_topk_ids = nullptr;
    uint16_t* sb_blk8_max = nullptr;
    int sm_count = 48;
    bool ready = false;
    void ensure(int dev) {
        if (ready) return;
        cudaMalloc(&q_fp8, 128ULL * 32ULL * 128ULL);
        cudaMalloc(&q_ws, 128ULL * 32ULL * sizeof(float));
        cudaMalloc(&p_sc, 16ULL * 48ULL * 512ULL * sizeof(uint16_t));
        cudaMalloc(&p_idx, 16ULL * 48ULL * 512ULL * sizeof(int32_t));
        cudaMalloc(&grp_meta, 512ULL * sizeof(int32_t));
        if (cudaMalloc(&blk8_max, kDsaBlk8InitCap * sizeof(uint16_t)) == cudaSuccess) {
            blk8_max_cap = kDsaBlk8InitCap;
        } else {
            blk8_max = nullptr;
            blk8_max_cap = 0;
        }
        cudaMalloc(&sb_scores, 128ULL * 16384ULL * sizeof(uint16_t));
        cudaMalloc(&sb_topk_ids, 128ULL * 512ULL * sizeof(int32_t));
        cudaMalloc(&sb_blk8_max, 128ULL * 4096ULL * sizeof(uint16_t));
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            sm_count = sms;
        }
        ready = true;
    }
    uint8_t* get_sb_k(size_t n_sb, cudaStream_t stream) {
        if (n_sb <= sb_k_cap && sb_k != nullptr) return sb_k;
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        size_t alloc = (n_sb < 4096ULL) ? 4096ULL : ((n_sb + 1023ULL) & ~1023ULL);
        uint8_t* np = nullptr;
        if (cudaMalloc(&np, alloc * 288ULL) != cudaSuccess) return nullptr;
        if (sb_k) cudaFree(sb_k);
        sb_k = np;
        sb_k_cap = alloc;
        return sb_k;
    }
    uint16_t* get_blk8(size_t need, cudaStream_t stream) {
        if (need <= blk8_max_cap && blk8_max != nullptr) return blk8_max;
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        size_t alloc = (need > kDsaBlk8InitCap) ? need : kDsaBlk8InitCap;
        uint16_t* np = nullptr;
        if (cudaMalloc(&np, alloc * sizeof(uint16_t)) != cudaSuccess) return nullptr;
        if (blk8_max) cudaFree(blk8_max);
        blk8_max = np;
        blk8_max_cap = alloc;
        return blk8_max;
    }
};

static DsaWs g_dsa_ws[8];

static DsaWs& get_dsa_ws() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    g_dsa_ws[dev].ensure(dev);
    return g_dsa_ws[dev];
}

__global__ __launch_bounds__(256)
void idx_quant_q_fp8_k(
    const half* __restrict__ q_idx,
    const float* __restrict__ w_idx,
    uint8_t* __restrict__ q_fp8,
    float* __restrict__ q_ws,
    int row_off,
    int n_rows
) {
    int local_r = blockIdx.x;
    if (local_r >= n_rows) return;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    const half* q_ptr = q_idx + (size_t)global_r * 32 * 128;
    uint8_t* dst_q = q_fp8 + (size_t)local_r * 32 * 128;
    float* dst_ws = q_ws + (size_t)local_r * 32;
    for (int r = warp; r < 32; r += 8) {
        uint2 v = __ldg(reinterpret_cast<const uint2*>(q_ptr + (size_t)r * 128) + lane);
        half2 h0 = *reinterpret_cast<const half2*>(&v.x);
        half2 h1 = *reinterpret_cast<const half2*>(&v.y);
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
        }
        float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0) dst_ws[r] = w_idx[(size_t)global_r * 32 + r] * sc;
        uint16_t lo = dsa_f32x2_to_e4m3x2(f0.x * inv, f0.y * inv);
        uint16_t hi = dsa_f32x2_to_e4m3x2(f1.x * inv, f1.y * inv);
        *reinterpret_cast<uint32_t*>(dst_q + (size_t)r * 128 + lane * 4) = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

__global__ __launch_bounds__(256)
void idx_score_mma_fp8_k(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_ws,
    const uint8_t* __restrict__ k_cache_fp8,
    uint16_t* __restrict__ scores_out,
    int row_off,
    int n_rows,
    int rows_per_cta,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int score_stride
) {
    int c0 = blockIdx.x * 64;
    int mr0 = blockIdx.y * rows_per_cta;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int mr_max = mr0 + rows_per_cta - 1;
    if (mr_max >= n_rows) mr_max = n_rows - 1;
    int sl_max = start_pos + row_off + mr_max + 1;
    if (sl_max > max_ctx) sl_max = max_ctx;
    int vis_max = sl_max / comp_ratio;
    if (c0 >= vis_max) return;

    int sub0 = (c0 + 1) * comp_ratio - (start_pos + row_off + mr0 + 1);
    if (sub0 < 0) sub0 = 0;
    int sub_end = n_rows - mr0;
    if (sub_end > rows_per_cta) sub_end = rows_per_cta;
    if (sub0 >= sub_end) return;

    __shared__ alignas(16) uint8_t s_k[64][144];
    __shared__ float s_ks[64];
    __shared__ alignas(16) uint8_t s_q[2][32][144];
    __shared__ alignas(16) float s_ws[2][32];
    __shared__ float s_part[4][2][16];

    for (int i = t; i < 512; i += 256) {
        int r = i >> 3;
        int c16 = i & 7;
        int cp = c0 + r;
        bool ok = (cp < vis_max);
        dsa_cp_async16(&s_k[r][c16 * 16], k_cache_fp8 + (size_t)(ok ? cp : 0) * 144ULL + c16 * 16, ok);
    }
    if (t < 64) {
        int cp = c0 + t;
        s_ks[t] = (cp < vis_max) ? __ldg(reinterpret_cast<const float*>(k_cache_fp8 + (size_t)cp * 144ULL + 128ULL)) : 0.0f;
    }
    int lr0 = mr0 + sub0;
    dsa_cp_async16(&s_q[0][t >> 3][(t & 7) * 16], q_fp8 + (size_t)lr0 * 32 * 128 + t * 16, true);
    if (t < 8) {
        dsa_cp_async16(&s_ws[0][t * 4], q_ws + (size_t)lr0 * 32 + t * 4, true);
    }
    dsa_cp_async_commit();
    dsa_cp_async_wait0();
    __syncthreads();

    int h_base = hg * 16;
    int k_base = wg * 16;
    int qbuf = 0;

    for (int sub = sub0; sub < sub_end; ++sub) {
        int local_r = mr0 + sub;
        int global_r = row_off + local_r;
        int sl = start_pos + global_r + 1;
        if (sl > max_ctx) sl = max_ctx;
        int vis = sl / comp_ratio;
        bool has_next = (sub + 1 < sub_end);
        if (has_next) {
            int nlr = local_r + 1;
            dsa_cp_async16(&s_q[qbuf ^ 1][t >> 3][(t & 7) * 16], q_fp8 + (size_t)nlr * 32 * 128 + t * 16, true);
            if (t < 8) {
                dsa_cp_async16(&s_ws[qbuf ^ 1][t * 4], q_ws + (size_t)nlr * 32 + t * 4, true);
            }
            dsa_cp_async_commit();
        }

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 32) {
            int ko0 = ks + tid * 4;
            int ko1 = ko0 + 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id][ko0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id + 8][ko0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id][ko1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id + 8][ko1]);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko1]);
            dsa_mma_m16n8k32_e4m3_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
            dsa_mma_m16n8k32_e4m3_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
        }

        float w0 = s_ws[qbuf][h_base + group_id];
        float w1 = s_ws[qbuf][h_base + group_id + 8];
        float p0 = w0 * fmaxf(d00, 0.0f) + w1 * fmaxf(d02, 0.0f);
        float p1 = w0 * fmaxf(d01, 0.0f) + w1 * fmaxf(d03, 0.0f);
        float p2 = w0 * fmaxf(d10, 0.0f) + w1 * fmaxf(d12, 0.0f);
        float p3 = w0 * fmaxf(d11, 0.0f) + w1 * fmaxf(d13, 0.0f);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 16);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 16);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 8);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 8);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 4);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 4);

        if (group_id == 0) {
            s_part[wg][hg][tid * 2] = p0 * s_ks[k_base + tid * 2];
            s_part[wg][hg][tid * 2 + 1] = p1 * s_ks[k_base + tid * 2 + 1];
            s_part[wg][hg][8 + tid * 2] = p2 * s_ks[k_base + 8 + tid * 2];
            s_part[wg][hg][8 + tid * 2 + 1] = p3 * s_ks[k_base + 8 + tid * 2 + 1];
        }
        __syncthreads();
        if (t < 64) {
            int cp = c0 + t;
            if (cp < vis) {
                int swg = t >> 4;
                int sk = t & 15;
                scores_out[(size_t)local_r * score_stride + cp] = dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]);
            }
        }
        if (has_next) {
            dsa_cp_async_wait0();
            __syncthreads();
            qbuf ^= 1;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void idx_score_mma_fp8_256_k(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_ws,
    const uint8_t* __restrict__ k_cache_fp8,
    uint16_t* __restrict__ scores_out,
    int row_off,
    int n_rows,
    int rows_per_cta,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int score_stride
) {
    int c0 = blockIdx.x * 256;
    int mr0 = blockIdx.y * rows_per_cta;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int mr_max = mr0 + rows_per_cta - 1;
    if (mr_max >= n_rows) mr_max = n_rows - 1;
    int sl_max = start_pos + row_off + mr_max + 1;
    if (sl_max > max_ctx) sl_max = max_ctx;
    int vis_max = sl_max / comp_ratio;
    if (c0 >= vis_max) return;

    int sub0 = (c0 + 1) * comp_ratio - (start_pos + row_off + mr0 + 1);
    if (sub0 < 0) sub0 = 0;
    int sub_end = n_rows - mr0;
    if (sub_end > rows_per_cta) sub_end = rows_per_cta;
    if (sub0 >= sub_end) return;

    __shared__ alignas(16) uint8_t s_k[256][128];
    __shared__ float s_ks[256];
    __shared__ alignas(16) uint8_t s_q[2][32][128];
    __shared__ alignas(16) float s_ws[2][32];
    __shared__ float s_part[4][2][64];

    for (int i = t; i < 2048; i += 256) {
        int r = i >> 3;
        int c16 = i & 7;
        int sc16 = c16 ^ (r & 7);
        int cp = c0 + r;
        bool ok = (cp < vis_max);
        dsa_cp_async16(&s_k[r][sc16 * 16], k_cache_fp8 + (size_t)(ok ? cp : 0) * 144ULL + c16 * 16, ok);
    }
    {
        int cp_s = c0 + t;
        s_ks[t] = (cp_s < vis_max) ? __ldg(reinterpret_cast<const float*>(k_cache_fp8 + (size_t)cp_s * 144ULL + 128ULL)) : 0.0f;
    }
    int qr = t >> 3;
    int qc16 = t & 7;
    int qsc16 = qc16 ^ (qr & 7);
    int lr0 = mr0 + sub0;
    dsa_cp_async16(&s_q[0][qr][qsc16 * 16], q_fp8 + (size_t)lr0 * 32 * 128 + t * 16, true);
    if (t < 8) {
        dsa_cp_async16(&s_ws[0][t * 4], q_ws + (size_t)lr0 * 32 + t * 4, true);
    }
    dsa_cp_async_commit();
    dsa_cp_async_wait0();
    __syncthreads();

    int h_base = hg * 16;
    int k_base = wg * 64;
    int qbuf = 0;

    for (int sub = sub0; sub < sub_end; ++sub) {
        int local_r = mr0 + sub;
        int global_r = row_off + local_r;
        int sl = start_pos + global_r + 1;
        if (sl > max_ctx) sl = max_ctx;
        int vis = sl / comp_ratio;
        bool has_next = (sub + 1 < sub_end);
        if (has_next) {
            int nlr = local_r + 1;
            dsa_cp_async16(&s_q[qbuf ^ 1][qr][qsc16 * 16], q_fp8 + (size_t)nlr * 32 * 128 + t * 16, true);
            if (t < 8) {
                dsa_cp_async16(&s_ws[qbuf ^ 1][t * 4], q_ws + (size_t)nlr * 32 + t * 4, true);
            }
            dsa_cp_async_commit();
        }

        float w0 = s_ws[qbuf][h_base + group_id];
        float w1 = s_ws[qbuf][h_base + group_id + 8];
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            int kb = k_base + kp * 32;
            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
            float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
            float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
            float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 128; ks += 32) {
                int c0_16 = (ks >> 4) ^ group_id;
                int c1_16 = ((ks >> 4) + 1) ^ group_id;
                int off0 = c0_16 * 16 + tid * 4;
                int off1 = c1_16 * 16 + tid * 4;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id][off0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id + 8][off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id][off1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id + 8][off1]);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[kb + group_id][off0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[kb + group_id][off1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[kb + 8 + group_id][off0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[kb + 8 + group_id][off1]);
                dsa_mma_m16n8k32_e4m3_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
                dsa_mma_m16n8k32_e4m3_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
                uint32_t b20 = *reinterpret_cast<const uint32_t*>(&s_k[kb + 16 + group_id][off0]);
                uint32_t b21 = *reinterpret_cast<const uint32_t*>(&s_k[kb + 16 + group_id][off1]);
                uint32_t b30 = *reinterpret_cast<const uint32_t*>(&s_k[kb + 24 + group_id][off0]);
                uint32_t b31 = *reinterpret_cast<const uint32_t*>(&s_k[kb + 24 + group_id][off1]);
                dsa_mma_m16n8k32_e4m3_f32(d20, d21, d22, d23, a0, a1, a2, a3, b20, b21);
                dsa_mma_m16n8k32_e4m3_f32(d30, d31, d32, d33, a0, a1, a2, a3, b30, b31);
            }
            float p0 = w0 * fmaxf(d00, 0.0f) + w1 * fmaxf(d02, 0.0f);
            float p1 = w0 * fmaxf(d01, 0.0f) + w1 * fmaxf(d03, 0.0f);
            float p2 = w0 * fmaxf(d10, 0.0f) + w1 * fmaxf(d12, 0.0f);
            float p3 = w0 * fmaxf(d11, 0.0f) + w1 * fmaxf(d13, 0.0f);
            float p4 = w0 * fmaxf(d20, 0.0f) + w1 * fmaxf(d22, 0.0f);
            float p5 = w0 * fmaxf(d21, 0.0f) + w1 * fmaxf(d23, 0.0f);
            float p6 = w0 * fmaxf(d30, 0.0f) + w1 * fmaxf(d32, 0.0f);
            float p7 = w0 * fmaxf(d31, 0.0f) + w1 * fmaxf(d33, 0.0f);
            #pragma unroll
            for (int m = 16; m >= 4; m >>= 1) {
                p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, m);
                p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, m);
                p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, m);
                p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, m);
                p4 += __shfl_xor_sync(0xFFFFFFFFu, p4, m);
                p5 += __shfl_xor_sync(0xFFFFFFFFu, p5, m);
                p6 += __shfl_xor_sync(0xFFFFFFFFu, p6, m);
                p7 += __shfl_xor_sync(0xFFFFFFFFu, p7, m);
            }
            if (group_id == 0) {
                int po = kp * 32;
                s_part[wg][hg][po + tid * 2] = p0 * s_ks[kb + tid * 2];
                s_part[wg][hg][po + tid * 2 + 1] = p1 * s_ks[kb + tid * 2 + 1];
                s_part[wg][hg][po + 8 + tid * 2] = p2 * s_ks[kb + 8 + tid * 2];
                s_part[wg][hg][po + 8 + tid * 2 + 1] = p3 * s_ks[kb + 8 + tid * 2 + 1];
                s_part[wg][hg][po + 16 + tid * 2] = p4 * s_ks[kb + 16 + tid * 2];
                s_part[wg][hg][po + 16 + tid * 2 + 1] = p5 * s_ks[kb + 16 + tid * 2 + 1];
                s_part[wg][hg][po + 24 + tid * 2] = p6 * s_ks[kb + 24 + tid * 2];
                s_part[wg][hg][po + 24 + tid * 2 + 1] = p7 * s_ks[kb + 24 + tid * 2 + 1];
            }
        }
        __syncthreads();
        {
            int cp = c0 + t;
            if (cp < vis) {
                int swg = t >> 6;
                int sk = t & 63;
                scores_out[(size_t)local_r * score_stride + cp] = dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]);
            }
        }
        if (has_next) {
            dsa_cp_async_wait0();
            __syncthreads();
            qbuf ^= 1;
        }
    }
}

__global__ __launch_bounds__(256)
void idx_score_mma_fp8_persist_k(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_ws,
    const uint8_t* __restrict__ k_cache_fp8,
    uint16_t* __restrict__ scores_out,
    int row_off,
    int n_rows,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int score_stride
) {
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int sl_max = start_pos + row_off + n_rows;
    if (sl_max > max_ctx) sl_max = max_ctx;
    int vis_max = sl_max / comp_ratio;

    __shared__ alignas(16) uint8_t s_k[64][144];
    __shared__ float s_ks[64];
    __shared__ alignas(16) uint8_t s_q[2][32][144];
    __shared__ alignas(16) float s_ws[2][32];
    __shared__ float s_part[4][2][16];

    int h_base = hg * 16;
    int k_base = wg * 16;
    int step_c = gridDim.x * 64;

    if (n_rows == 1) {
        dsa_cp_async16(&s_q[0][t >> 3][(t & 7) * 16], q_fp8 + t * 16, true);
        if (t < 8) dsa_cp_async16(&s_ws[0][t * 4], q_ws + t * 4, true);
        dsa_cp_async_commit();
        dsa_cp_async_wait0();
        __syncthreads();
    }

    for (int c0 = blockIdx.x * 64; c0 < vis_max; c0 += step_c) {
        int r0 = (c0 + 1) * comp_ratio - (start_pos + row_off + 1);
        if (r0 < 0) r0 = 0;
        if (r0 >= n_rows) continue;
        for (int i = t; i < 512; i += 256) {
            int r = i >> 3;
            int c16 = i & 7;
            int cp = c0 + r;
            bool ok = (cp < vis_max);
            dsa_cp_async16(&s_k[r][c16 * 16], k_cache_fp8 + (size_t)(ok ? cp : 0) * 144ULL + c16 * 16, ok);
        }
        if (t < 64) {
            int cp = c0 + t;
            s_ks[t] = (cp < vis_max) ? __ldg(reinterpret_cast<const float*>(k_cache_fp8 + (size_t)cp * 144ULL + 128ULL)) : 0.0f;
        }
        if (n_rows > 1) {
            dsa_cp_async16(&s_q[0][t >> 3][(t & 7) * 16], q_fp8 + (size_t)r0 * 32 * 128 + t * 16, true);
            if (t < 8) dsa_cp_async16(&s_ws[0][t * 4], q_ws + (size_t)r0 * 32 + t * 4, true);
        }
        dsa_cp_async_commit();
        dsa_cp_async_wait0();
        __syncthreads();

        int qbuf = 0;
        for (int local_r = r0; local_r < n_rows; ++local_r) {
            int global_r = row_off + local_r;
            int sl = start_pos + global_r + 1;
            if (sl > max_ctx) sl = max_ctx;
            int vis = sl / comp_ratio;
            bool has_next = (n_rows > 1 && local_r + 1 < n_rows);
            if (has_next) {
                int nlr = local_r + 1;
                dsa_cp_async16(&s_q[qbuf ^ 1][t >> 3][(t & 7) * 16], q_fp8 + (size_t)nlr * 32 * 128 + t * 16, true);
                if (t < 8) dsa_cp_async16(&s_ws[qbuf ^ 1][t * 4], q_ws + (size_t)nlr * 32 + t * 4, true);
                dsa_cp_async_commit();
            }

            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
            float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 128; ks += 32) {
                int ko0 = ks + tid * 4;
                int ko1 = ko0 + 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id][ko0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id + 8][ko0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id][ko1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id + 8][ko1]);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko1]);
                dsa_mma_m16n8k32_e4m3_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
                dsa_mma_m16n8k32_e4m3_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
            }

            float w0 = s_ws[qbuf][h_base + group_id];
            float w1 = s_ws[qbuf][h_base + group_id + 8];
            float p0 = w0 * fmaxf(d00, 0.0f) + w1 * fmaxf(d02, 0.0f);
            float p1 = w0 * fmaxf(d01, 0.0f) + w1 * fmaxf(d03, 0.0f);
            float p2 = w0 * fmaxf(d10, 0.0f) + w1 * fmaxf(d12, 0.0f);
            float p3 = w0 * fmaxf(d11, 0.0f) + w1 * fmaxf(d13, 0.0f);
            p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16);
            p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16);
            p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 16);
            p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 16);
            p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8);
            p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8);
            p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 8);
            p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 8);
            p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
            p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
            p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 4);
            p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 4);

            if (group_id == 0) {
                s_part[wg][hg][tid * 2] = p0 * s_ks[k_base + tid * 2];
                s_part[wg][hg][tid * 2 + 1] = p1 * s_ks[k_base + tid * 2 + 1];
                s_part[wg][hg][8 + tid * 2] = p2 * s_ks[k_base + 8 + tid * 2];
                s_part[wg][hg][8 + tid * 2 + 1] = p3 * s_ks[k_base + 8 + tid * 2 + 1];
            }
            __syncthreads();
            if (t < 64) {
                int cp = c0 + t;
                if (cp < vis) {
                    int swg = t >> 4;
                    int sk = t & 15;
                    scores_out[(size_t)local_r * score_stride + cp] = dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]);
                }
            }
            if (has_next) {
                dsa_cp_async_wait0();
                __syncthreads();
                qbuf ^= 1;
            } else {
                __syncthreads();
            }
        }
    }
}

__device__ __forceinline__ void dsa_hist_add(uint32_t* s_hist, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned act = __activemask();
    unsigned mask = __match_any_sync(act, b);
    int leader = __ffs((int)mask) - 1;
    if ((threadIdx.x & 31) == leader) {
        atomicAdd(&s_hist[b], (uint32_t)__popc(mask));
    }
#else
    atomicAdd(&s_hist[b], 1u);
#endif
}

__device__ __forceinline__ void dsa_cand_push(
    uint32_t* s_cand, uint32_t* s_cand_cnt, uint32_t packed
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    unsigned act = __activemask();
    int lane = threadIdx.x & 31;
    int leader = __ffs((int)act) - 1;
    unsigned base = 0u;
    if (lane == leader) {
        base = atomicAdd(s_cand_cnt, (uint32_t)__popc(act));
    }
    base = __shfl_sync(act, base, leader);
    uint32_t rank = (uint32_t)__popc(act & ((1u << lane) - 1u));
    uint32_t pos = base + rank;
    if (pos < 2048u) s_cand[pos] = packed;
#else
    uint32_t pos = atomicAdd(s_cand_cnt, 1u);
    if (pos < 2048u) s_cand[pos] = packed;
#endif
}

__device__ __forceinline__ void dsa_hist256_find_bin(
    const uint32_t* s_hist,
    uint32_t* s_wsum,
    uint32_t need,
    uint32_t& s_bin_out,
    uint32_t& s_rem_out,
    int t
) {
    int lane = t & 31;
    int warp = t >> 5;
    uint32_t v = s_hist[255 - t];
    uint32_t inc = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t x = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += x;
    }
    if (lane == 31) s_wsum[warp] = inc;
    if (t == 0) {
        s_bin_out = 0u;
        s_rem_out = need;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t wv = (lane < 8) ? s_wsum[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t x = __shfl_up_sync(0xFFFFFFFFu, wv, off);
            if (lane >= off) wv += x;
        }
        if (lane < 8) s_wsum[lane] = wv;
    }
    __syncthreads();
    uint32_t base = (warp > 0) ? s_wsum[warp - 1] : 0u;
    uint32_t tot = base + inc;
    uint32_t exc = tot - v;
    if (exc < need && tot >= need) {
        s_bin_out = (uint32_t)(255 - t);
        s_rem_out = need - exc;
    }
    __syncthreads();
}

__device__ __forceinline__ void dsa_bitonic_sort_u32_512(int* s_out, int t) {
    #pragma unroll
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int lo = t & (j - 1);
            int i = ((t - lo) << 1) | lo;
            int ixj = i | j;
            bool asc = ((i & k) == 0);
            int a = s_out[i];
            int b = s_out[ixj];
            bool do_swap = asc ? ((uint32_t)a > (uint32_t)b) : ((uint32_t)a < (uint32_t)b);
            if (do_swap) {
                s_out[i] = b;
                s_out[ixj] = a;
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void dsa_bitonic_sort_u32_pow2(int* s_out, int n, int t) {
    int half_n = n >> 1;
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = t; p < half_n; p += 256) {
                int lo = p & (j - 1);
                int i = ((p - lo) << 1) | lo;
                int ixj = i | j;
                bool asc = ((i & k) == 0);
                int a = s_out[i];
                int b = s_out[ixj];
                bool do_swap = asc ? ((uint32_t)a > (uint32_t)b) : ((uint32_t)a < (uint32_t)b);
                if (do_swap) {
                    s_out[i] = b;
                    s_out[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint16_t dsa_blk8_max(const uint16_t* row, int b, int vis) {
    int base = b << 3;
    if (base + 8 <= vis) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(row) + b);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        uint32_t mx = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t a = w[j] & 0xffffu;
            uint32_t c = w[j] >> 16;
            if (a > mx) mx = a;
            if (c > mx) mx = c;
        }
        return (uint16_t)mx;
    }
    uint16_t mx = 0u;
    for (int i = base; i < vis; ++i) {
        uint16_t u = row[i];
        if (u > mx) mx = u;
    }
    return mx;
}

__global__ __launch_bounds__(256)
void idx_cand_pool_topk2048_k(
    const uint16_t* __restrict__ scores,
    int* __restrict__ cand_blks_out,
    int row_off,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int score_stride,
    int cand_topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int sl = start_pos + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    int n_blk = (vis + 7) >> 3;
    int* out = cand_blks_out + (size_t)global_r * cand_topk;

    if (n_blk <= cand_topk) {
        for (int i = t; i < cand_topk; i += 256) {
            out[i] = (i < n_blk) ? i : -1;
        }
        return;
    }

    const uint16_t* row = scores + (size_t)local_r * score_stride;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();
    for (int b = t; b < n_blk; b += 256) {
        uint32_t u = dsa_blk8_max(row, b, vis);
        dsa_hist_add(s_hist, u >> 8);
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)cand_topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit_blk = [&](int blk_idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        unsigned act = __activemask();
        int lane = threadIdx.x & 31;
        int leader = __ffs((int)act) - 1;
        unsigned base = 0u;
        if (lane == leader) {
            base = atomicAdd(&s_gt_cnt, (uint32_t)__popc(act));
        }
        base = __shfl_sync(act, base, leader);
        uint32_t pos = base + (uint32_t)__popc(act & ((1u << lane) - 1u));
#else
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
#endif
        if (pos < (uint32_t)cand_topk) out[pos] = blk_idx;
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u) && (n_blk <= 16777216);

    for (int b = t; b < n_blk; b += 256) {
        uint32_t u = dsa_blk8_max(row, b, vis);
        uint32_t hi = u >> 8;
        if (hi > b1) {
            emit_blk(b);
        } else if (hi == b1) {
            uint32_t lo = u & 255u;
            dsa_hist_add(s_hist, lo);
            if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)b << 8) | lo);
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)cand_topk) {
        if (use_cand) {
            uint32_t n_c = s_cand_cnt;
            for (uint32_t i = (uint32_t)t; i < n_c; i += 256u) {
                uint32_t pk = s_cand[i];
                if ((pk & 255u) > b2) {
                    emit_blk((int)(pk >> 8));
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)cand_topk) {
                for (uint32_t i = (uint32_t)t; i < n_c; i += 256u) {
                    if (s_gt_cnt >= (uint32_t)cand_topk) break;
                    uint32_t pk = s_cand[i];
                    if ((pk & 255u) == b2) {
                        emit_blk((int)(pk >> 8));
                    }
                }
            }
        } else {
            for (int b = t; b < n_blk; b += 256) {
                uint32_t u = dsa_blk8_max(row, b, vis);
                if ((u >> 8) == b1 && u > p16) {
                    emit_blk(b);
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)cand_topk) {
                for (int b = t; b < n_blk; b += 256) {
                    if (s_gt_cnt >= (uint32_t)cand_topk) break;
                    if (dsa_blk8_max(row, b, vis) == p16) {
                        emit_blk(b);
                    }
                }
            }
        }
    }
    if (cand_topk >= 2 && cand_topk <= 2048 && (cand_topk & (cand_topk - 1)) == 0) {
        __syncthreads();
        int* s_sort = reinterpret_cast<int*>(s_cand);
        for (int i = t; i < cand_topk; i += 256) {
            s_sort[i] = out[i];
        }
        __syncthreads();
        dsa_bitonic_sort_u32_pow2(s_sort, cand_topk, t);
        for (int i = t; i < cand_topk; i += 256) {
            out[i] = s_sort[i];
        }
    }
}

__global__ __launch_bounds__(256)
void idx_score_cand_fp8_k(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_ws,
    const uint8_t* __restrict__ k_cache_fp8,
    const int* __restrict__ cand_blks,
    uint16_t* __restrict__ scores_out,
    int row_off,
    int n_rows,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int cand_topk,
    int tiles_per_cta
) {
    int local_r = blockIdx.y;
    if (local_r >= n_rows) return;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int sl = start_pos + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    int n_cand_keys = cand_topk * 8;
    int total_tiles = n_cand_keys >> 6;
    int tile0 = blockIdx.x * tiles_per_cta;
    if (tile0 >= total_tiles) return;

    __shared__ alignas(16) uint8_t s_q[32][144];
    __shared__ float s_ws[32];
    __shared__ alignas(16) uint8_t s_k[64][144];
    __shared__ float s_ks[64];
    __shared__ int s_cb[8];
    __shared__ float s_part[4][2][16];

    const uint4* qp = reinterpret_cast<const uint4*>(q_fp8 + (size_t)local_r * 32 * 128);
    reinterpret_cast<uint4*>(s_q[t >> 3])[t & 7] = __ldg(qp + t);
    if (t < 32) {
        s_ws[t] = __ldg(q_ws + (size_t)local_r * 32 + t);
    }
    __syncthreads();

    int h_base = hg * 16;
    int k_base = wg * 16;
    const int* row_cb = cand_blks + (size_t)global_r * cand_topk;
    uint16_t* row_sc = scores_out + (size_t)local_r * n_cand_keys;

    for (int tt = 0; tt < tiles_per_cta; ++tt) {
        int tile = tile0 + tt;
        if (tile >= total_tiles) break;
        if (t < 8) {
            s_cb[t] = row_cb[tile * 8 + t];
        }
        __syncthreads();

        for (int i = t; i < 512; i += 256) {
            int r = i >> 3;
            int c16 = i & 7;
            int b = s_cb[r >> 3];
            int cp = (b >= 0) ? ((b << 3) + (r & 7)) : vis;
            uint4 v = (cp < vis)
                ? __ldg(reinterpret_cast<const uint4*>(k_cache_fp8 + (size_t)cp * 144ULL) + c16)
                : make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(s_k[r])[c16] = v;
        }
        if (t < 64) {
            int b = s_cb[t >> 3];
            int cp = (b >= 0) ? ((b << 3) + (t & 7)) : vis;
            s_ks[t] = (cp < vis) ? __ldg(reinterpret_cast<const float*>(k_cache_fp8 + (size_t)cp * 144ULL + 128ULL)) : 0.0f;
        }
        __syncthreads();

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 32) {
            int ko0 = ks + tid * 4;
            int ko1 = ko0 + 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko1]);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko1]);
            dsa_mma_m16n8k32_e4m3_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
            dsa_mma_m16n8k32_e4m3_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
        }

        float w0 = s_ws[h_base + group_id];
        float w1 = s_ws[h_base + group_id + 8];
        float p0 = w0 * fmaxf(d00, 0.0f) + w1 * fmaxf(d02, 0.0f);
        float p1 = w0 * fmaxf(d01, 0.0f) + w1 * fmaxf(d03, 0.0f);
        float p2 = w0 * fmaxf(d10, 0.0f) + w1 * fmaxf(d12, 0.0f);
        float p3 = w0 * fmaxf(d11, 0.0f) + w1 * fmaxf(d13, 0.0f);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 16);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 16);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 8);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 8);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 4);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 4);

        if (group_id == 0) {
            s_part[wg][hg][tid * 2] = p0 * s_ks[k_base + tid * 2];
            s_part[wg][hg][tid * 2 + 1] = p1 * s_ks[k_base + tid * 2 + 1];
            s_part[wg][hg][8 + tid * 2] = p2 * s_ks[k_base + 8 + tid * 2];
            s_part[wg][hg][8 + tid * 2 + 1] = p3 * s_ks[k_base + 8 + tid * 2 + 1];
        }
        __syncthreads();
        if (t < 64) {
            int b = s_cb[t >> 3];
            int cp = (b >= 0) ? ((b << 3) + (t & 7)) : vis;
            int swg = t >> 4;
            int sk = t & 15;
            row_sc[tile * 64 + t] = (cp < vis) ? dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]) : 0u;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void idx_topk512_cand_k(
    const uint16_t* __restrict__ scores,
    const int* __restrict__ cand_blks,
    int* __restrict__ topk_out,
    int row_off,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int cand_topk,
    int topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int sl = start_pos + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    int* out = topk_out + (size_t)global_r * topk;
    int n_cand = cand_topk * 8;
    const int* row_cb = cand_blks + (size_t)global_r * cand_topk;

    auto map_key = [&](int j) -> int {
        int b = __ldg(row_cb + (j >> 3));
        if (b < 0) return -1;
        int cp = (b << 3) + (j & 7);
        return (cp < vis) ? cp : -1;
    };

    if (n_cand <= topk) {
        for (int i = t; i < topk; i += 256) {
            out[i] = (i < n_cand) ? map_key(i) : -1;
        }
        return;
    }

    const uint16_t* row = scores + (size_t)local_r * n_cand;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ int s_out[512];
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    bool use_smem = (topk <= 512);
    if (use_smem) {
        s_out[t] = -1;
        s_out[t + 256] = -1;
    }
    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();
    int n8 = n_cand >> 3;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (int i8 = t; i8 < n8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dsa_hist_add(s_hist, (w[j] >> 8) & 255u);
            dsa_hist_add(s_hist, (w[j] >> 24) & 255u);
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit_out = [&](int local_idx) {
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
        if (pos < (uint32_t)topk) {
            int key = map_key(local_idx);
            if (use_smem) s_out[pos] = key;
            else out[pos] = key;
        }
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u) && (n_cand <= 16777216);

    for (int i8 = t; i8 < n8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            uint32_t hi0 = u0 >> 8;
            if (hi0 > b1) {
                emit_out(base + j * 2);
            } else if (hi0 == b1) {
                uint32_t lo0 = u0 & 255u;
                dsa_hist_add(s_hist, lo0);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2) << 8) | lo0);
            }
            uint32_t u1 = w[j] >> 16;
            uint32_t hi1 = u1 >> 8;
            if (hi1 > b1) {
                emit_out(base + j * 2 + 1);
            } else if (hi1 == b1) {
                uint32_t lo1 = u1 & 255u;
                dsa_hist_add(s_hist, lo1);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2 + 1) << 8) | lo1);
            }
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)topk) {
        if (use_cand) {
            uint32_t n_c = s_cand_cnt;
            for (uint32_t i = (uint32_t)t; i < n_c; i += 256u) {
                uint32_t pk = s_cand[i];
                if ((pk & 255u) > b2) {
                    emit_out((int)(pk >> 8));
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (uint32_t i = (uint32_t)t; i < n_c; i += 256u) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    uint32_t pk = s_cand[i];
                    if ((pk & 255u) == b2) {
                        emit_out((int)(pk >> 8));
                    }
                }
            }
        } else {
            for (int i8 = t; i8 < n8; i8 += 256) {
                uint4 v = __ldg(row8 + i8);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                int base = i8 << 3;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t u0 = w[j] & 0xffffu;
                    if ((u0 >> 8) == b1 && u0 > p16) {
                        emit_out(base + j * 2);
                    }
                    uint32_t u1 = w[j] >> 16;
                    if ((u1 >> 8) == b1 && u1 > p16) {
                        emit_out(base + j * 2 + 1);
                    }
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (int i = t; i < n_cand; i += 256) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    if (row[i] == p16) {
                        emit_out(i);
                    }
                }
            }
        }
    }
    if (use_smem) {
        __syncthreads();
        dsa_bitonic_sort_u32_512(s_out, t);
        if (t < topk) out[t] = s_out[t];
        if (t + 256 < topk) out[t + 256] = s_out[t + 256];
    }
}

__global__ __launch_bounds__(256)
void idx_topk512_k(
    const uint16_t* __restrict__ scores,
    int* __restrict__ topk_out,
    int row_off,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int score_stride,
    int topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int sl = start_pos + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    int* out = topk_out + (size_t)global_r * topk;

    if (vis <= topk) {
        for (int i = t; i < topk; i += 256) {
            out[i] = (i < vis) ? i : -1;
        }
        return;
    }

    const uint16_t* row = scores + (size_t)local_r * score_stride;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ int s_out[512];
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    bool use_smem = (topk <= 512);
    if (use_smem) {
        s_out[t] = -1;
        s_out[t + 256] = -1;
    }
    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();
    int vis8 = vis >> 3;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (int i8 = t; i8 < vis8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dsa_hist_add(s_hist, (w[j] >> 8) & 255u);
            dsa_hist_add(s_hist, (w[j] >> 24) & 255u);
        }
    }
    for (int i = (vis8 << 3) + t; i < vis; i += 256) {
        uint32_t u = row[i];
        dsa_hist_add(s_hist, u >> 8);
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit_out = [&](int key) {
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
        if (pos < (uint32_t)topk) {
            if (use_smem) s_out[pos] = key;
            else out[pos] = key;
        }
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u) && (vis <= 16777216);

    for (int i8 = t; i8 < vis8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            uint32_t hi0 = u0 >> 8;
            if (hi0 > b1) {
                emit_out(base + j * 2);
            } else if (hi0 == b1) {
                uint32_t lo0 = u0 & 255u;
                dsa_hist_add(s_hist, lo0);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2) << 8) | lo0);
            }
            uint32_t u1 = w[j] >> 16;
            uint32_t hi1 = u1 >> 8;
            if (hi1 > b1) {
                emit_out(base + j * 2 + 1);
            } else if (hi1 == b1) {
                uint32_t lo1 = u1 & 255u;
                dsa_hist_add(s_hist, lo1);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2 + 1) << 8) | lo1);
            }
        }
    }
    for (int i = (vis8 << 3) + t; i < vis; i += 256) {
        uint32_t u = row[i];
        uint32_t hi = u >> 8;
        if (hi > b1) {
            emit_out(i);
        } else if (hi == b1) {
            uint32_t lo = u & 255u;
            dsa_hist_add(s_hist, lo);
            if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)i << 8) | lo);
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)topk) {
        if (use_cand) {
            uint32_t n_cand = s_cand_cnt;
            for (uint32_t i = (uint32_t)t; i < n_cand; i += 256u) {
                uint32_t pk = s_cand[i];
                if ((pk & 255u) > b2) {
                    emit_out((int)(pk >> 8));
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (uint32_t i = (uint32_t)t; i < n_cand; i += 256u) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    uint32_t pk = s_cand[i];
                    if ((pk & 255u) == b2) {
                        emit_out((int)(pk >> 8));
                    }
                }
            }
        } else {
            for (int i8 = t; i8 < vis8; i8 += 256) {
                uint4 v = __ldg(row8 + i8);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                int base = i8 << 3;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t u0 = w[j] & 0xffffu;
                    if ((u0 >> 8) == b1 && u0 > p16) {
                        emit_out(base + j * 2);
                    }
                    uint32_t u1 = w[j] >> 16;
                    if ((u1 >> 8) == b1 && u1 > p16) {
                        emit_out(base + j * 2 + 1);
                    }
                }
            }
            for (int i = (vis8 << 3) + t; i < vis; i += 256) {
                uint32_t u = row[i];
                if ((u >> 8) == b1 && u > p16) {
                    emit_out(i);
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (int i = t; i < vis; i += 256) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    if (row[i] == p16) {
                        emit_out(i);
                    }
                }
            }
        }
    }
    if (use_smem) {
        __syncthreads();
        dsa_bitonic_sort_u32_512(s_out, t);
        if (t < topk) out[t] = s_out[t];
        if (t + 256 < topk) out[t + 256] = s_out[t + 256];
    }
}

__global__ __launch_bounds__(256)
void idx_topk512_stage1_k(
    const uint16_t* __restrict__ scores,
    uint16_t* __restrict__ part_sc,
    int32_t* __restrict__ part_idx,
    int* __restrict__ topk_out,
    int row_off,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int score_stride,
    int topk
) {
    int p = blockIdx.x;
    int P = gridDim.x;
    int local_r = blockIdx.y;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int sl = start_pos + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;

    const uint16_t* row = scores + (size_t)local_r * score_stride;
    if (vis <= topk) {
        if (p == 0) {
            int* out = topk_out + (size_t)global_r * topk;
            for (int i = t; i < topk; i += 256) out[i] = (i < vis) ? i : -1;
        }
        return;
    }

    bool direct = (vis <= 4096);
    if (direct && p > 0) return;

    int c_beg = direct ? 0 : (int)(((int64_t)vis * p) / P);
    int c_end = direct ? vis : (int)(((int64_t)vis * (p + 1)) / P);
    int len = c_end - c_beg;
    size_t p_off = ((size_t)local_r * P + p) * topk;
    uint16_t* o_sc = part_sc + p_off;
    int32_t* o_idx = part_idx + p_off;
    int* o_dir = topk_out + (size_t)global_r * topk;

    if (!direct && len <= topk) {
        for (int i = t; i < topk; i += 256) {
            if (i < len) {
                o_sc[i] = row[c_beg + i];
                o_idx[i] = c_beg + i;
            } else {
                o_sc[i] = 0u;
                o_idx[i] = -1;
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();

    int a_beg = (c_beg + 7) & ~7;
    int a_end = c_end & ~7;
    if (a_beg > a_end) a_beg = a_end = c_beg;
    for (int i = c_beg + t; i < a_beg; i += 256) dsa_hist_add(s_hist, row[i] >> 8);
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    int b8_0 = a_beg >> 3;
    int b8_1 = a_end >> 3;
    for (int i8 = b8_0 + t; i8 < b8_1; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dsa_hist_add(s_hist, (w[j] >> 8) & 255u);
            dsa_hist_add(s_hist, (w[j] >> 24) & 255u);
        }
    }
    for (int i = a_end + t; i < c_end; i += 256) dsa_hist_add(s_hist, row[i] >> 8);
    __syncthreads();

    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit = [&](int key, uint16_t val) {
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
        if (pos < (uint32_t)topk) {
            if (direct) {
                o_dir[pos] = key;
            } else {
                o_sc[pos] = val;
                o_idx[pos] = key;
            }
        }
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u) && (c_end <= 16777216);

    for (int i = c_beg + t; i < a_beg; i += 256) {
        uint32_t u = row[i];
        uint32_t hi = u >> 8;
        if (hi > b1) emit(i, (uint16_t)u);
        else if (hi == b1) {
            uint32_t lo = u & 255u;
            dsa_hist_add(s_hist, lo);
            if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)i << 8) | lo);
        }
    }
    for (int i8 = b8_0 + t; i8 < b8_1; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            uint32_t hi0 = u0 >> 8;
            if (hi0 > b1) emit(base + j * 2, (uint16_t)u0);
            else if (hi0 == b1) {
                uint32_t lo0 = u0 & 255u;
                dsa_hist_add(s_hist, lo0);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2) << 8) | lo0);
            }
            uint32_t u1 = w[j] >> 16;
            uint32_t hi1 = u1 >> 8;
            if (hi1 > b1) emit(base + j * 2 + 1, (uint16_t)u1);
            else if (hi1 == b1) {
                uint32_t lo1 = u1 & 255u;
                dsa_hist_add(s_hist, lo1);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2 + 1) << 8) | lo1);
            }
        }
    }
    for (int i = a_end + t; i < c_end; i += 256) {
        uint32_t u = row[i];
        uint32_t hi = u >> 8;
        if (hi > b1) emit(i, (uint16_t)u);
        else if (hi == b1) {
            uint32_t lo = u & 255u;
            dsa_hist_add(s_hist, lo);
            if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)i << 8) | lo);
        }
    }
    __syncthreads();

    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt >= (uint32_t)topk) return;

    if (use_cand) {
        uint32_t n_cand = s_cand_cnt;
        for (uint32_t i = (uint32_t)t; i < n_cand; i += 256u) {
            uint32_t pk = s_cand[i];
            uint32_t lo = pk & 255u;
            if (lo > b2) emit((int)(pk >> 8), (uint16_t)((b1 << 8) | lo));
        }
        __syncthreads();
        if (s_gt_cnt >= (uint32_t)topk) return;

        for (uint32_t i = (uint32_t)t; i < n_cand; i += 256u) {
            if (s_gt_cnt >= (uint32_t)topk) break;
            uint32_t pk = s_cand[i];
            if ((pk & 255u) == b2) emit((int)(pk >> 8), (uint16_t)p16);
        }
        return;
    }

    for (int i = c_beg + t; i < a_beg; i += 256) {
        uint32_t u = row[i];
        if ((u >> 8) == b1 && u > p16) emit(i, (uint16_t)u);
    }
    for (int i8 = b8_0 + t; i8 < b8_1; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            if ((u0 >> 8) == b1 && u0 > p16) emit(base + j * 2, (uint16_t)u0);
            uint32_t u1 = w[j] >> 16;
            if ((u1 >> 8) == b1 && u1 > p16) emit(base + j * 2 + 1, (uint16_t)u1);
        }
    }
    for (int i = a_end + t; i < c_end; i += 256) {
        uint32_t u = row[i];
        if ((u >> 8) == b1 && u > p16) emit(i, (uint16_t)u);
    }
    __syncthreads();
    if (s_gt_cnt >= (uint32_t)topk) return;

    for (int i = c_beg + t; i < c_end; i += 256) {
        if (s_gt_cnt >= (uint32_t)topk) break;
        if (row[i] == p16) emit(i, (uint16_t)p16);
    }
}

__global__ __launch_bounds__(256)
void idx_topk512_stage2_k(
    const uint16_t* __restrict__ part_sc,
    const int32_t* __restrict__ part_idx,
    int* __restrict__ topk_out,
    int row_off,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int P,
    int topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int sl = start_pos + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    if (vis <= 4096) return;

    int n_cand = P * topk;
    const uint16_t* sc = part_sc + (size_t)local_r * n_cand;
    const int32_t* ki = part_idx + (size_t)local_r * n_cand;
    int* out = topk_out + (size_t)global_r * topk;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ int s_out[512];
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    bool use_smem = (topk <= 512);
    if (use_smem) {
        s_out[t] = -1;
        s_out[t + 256] = -1;
    }
    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();
    for (int i = t; i < n_cand; i += 256) {
        if (__ldg(ki + i) >= 0) dsa_hist_add(s_hist, (uint32_t)__ldg(sc + i) >> 8);
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit_out = [&](int key) {
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
        if (pos < (uint32_t)topk) {
            if (use_smem) s_out[pos] = key;
            else out[pos] = key;
        }
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u) && (vis <= 16777216);

    for (int i = t; i < n_cand; i += 256) {
        int key = __ldg(ki + i);
        if (key < 0) continue;
        uint32_t u = __ldg(sc + i);
        uint32_t hi = u >> 8;
        if (hi > b1) {
            emit_out(key);
        } else if (hi == b1) {
            uint32_t lo = u & 255u;
            dsa_hist_add(s_hist, lo);
            if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)key << 8) | lo);
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)topk) {
        if (use_cand) {
            uint32_t n_b1 = s_cand_cnt;
            for (uint32_t i = (uint32_t)t; i < n_b1; i += 256u) {
                uint32_t pk = s_cand[i];
                if ((pk & 255u) > b2) emit_out((int)(pk >> 8));
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (uint32_t i = (uint32_t)t; i < n_b1; i += 256u) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    uint32_t pk = s_cand[i];
                    if ((pk & 255u) == b2) emit_out((int)(pk >> 8));
                }
            }
        } else {
            for (int i = t; i < n_cand; i += 256) {
                int key = __ldg(ki + i);
                if (key < 0) continue;
                uint32_t u = __ldg(sc + i);
                if ((u >> 8) == b1 && u > p16) emit_out(key);
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (int i = t; i < n_cand; i += 256) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    int key = __ldg(ki + i);
                    if (key >= 0 && (uint32_t)__ldg(sc + i) == p16) emit_out(key);
                }
            }
        }
    }
    if (use_smem) {
        __syncthreads();
        dsa_bitonic_sort_u32_512(s_out, t);
        if (t < topk) out[t] = s_out[t];
        if (t + 256 < topk) out[t + 256] = s_out[t + 256];
    }
}

__device__ __forceinline__ uint8_t dsa_ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 0u;
    uint32_t bits = __float_as_uint(val);
    int exp = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    int biased = exp + (mant != 0u ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return (uint8_t)biased;
}

__device__ __forceinline__ size_t dsa_swz128x4_off(int r, int kb, int k_blk_pad) {
    size_t bm = (size_t)(r >> 7);
    size_t bk = (size_t)(kb >> 2);
    size_t kb4 = (size_t)(k_blk_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           (size_t)(r & 31) * 16ULL +
           (size_t)((r >> 5) & 3) * 4ULL +
           (size_t)(kb & 3);
}

__global__ void dsa_pad_mxfp8_scales_127_k(
    uint8_t* __restrict__ sc_swz,
    int G,
    int M,
    int M_pad,
    int K_blk_pad
) {
    int pad_rows = M_pad - M;
    size_t tot = (size_t)G * pad_rows * K_blk_pad;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int g = (int)(idx / ((size_t)pad_rows * K_blk_pad));
    size_t rem = idx - (size_t)g * pad_rows * K_blk_pad;
    int r = M + (int)(rem / K_blk_pad);
    int kb = (int)(rem % K_blk_pad);
    sc_swz[(size_t)g * M_pad * K_blk_pad + dsa_swz128x4_off(r, kb, K_blk_pad)] = 0u;
}

template <int TAG, typename KernelFn>
static inline bool dsa_ensure_smem_attr(KernelFn fn, int smem_bytes) {
    static std::once_flag once[16];
    static bool ok[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    int dslot = (dev >= 0 && dev < 16) ? dev : 0;
    std::call_once(once[dslot], [&]() {
        cudaError_t err = cudaFuncSetAttribute(
            fn,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes
        );
        if (err != cudaSuccess) (void)cudaGetLastError();
        ok[dslot] = (err == cudaSuccess);
    });
    return ok[dslot];
}

template <int NH_BLK, bool OUT_FP8_WOA = false>
__global__ __launch_bounds__((NH_BLK == 4) ? 512 : 256, (NH_BLK == 4) ? 1 : 2)
void mqa_flash_mma_sparse_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ comp_kv,
    const int* __restrict__ topk_idx,
    const float* __restrict__ attn_sink,
    half* __restrict__ out,
    int n_heads,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int topk,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_orig
) {
    constexpr int N_WARPS = (NH_BLK == 4) ? 16 : 8;
    constexpr int N_THREADS = N_WARPS * 32;
    constexpr int WPG = N_WARPS / NH_BLK;
    constexpr int D_PER_WARP = 512 / WPG;
    constexpr int K_STEPS = D_PER_WARP / 16;
    constexpr int N_CHUNKS = K_STEPS / 4;
    constexpr int N_BLKS = D_PER_WARP / 8;
    constexpr int DT_ITERS = N_BLKS / 2;
    constexpr int N_FP8_BLKS = D_PER_WARP / 32;
    constexpr int ROW_STEP = N_THREADS >> 6;
    constexpr int KV_ITERS = 16 / ROW_STEP;

    int h0 = blockIdx.x * (16 * NH_BLK);
    int mr = blockIdx.y;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int hg = (NH_BLK > 1) ? (warp >> 2) : 0;
    int kw = (NH_BLK > 1) ? (warp & 3) : warp;
    int k_base = kw * D_PER_WARP;
    int sp_off = hg * WPG;

    int seq_len;
    int p_start;
    {
        int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
        seq_len = start_pos + mr + 1;
        if (seq_len > max_ctx) seq_len = max_ctx;
        p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
    }

    __shared__ alignas(16) half s_kv[2][16][520];
    __shared__ alignas(16) float s_sp_static[(NH_BLK <= 2) ? (N_WARPS * 256) : 1];
    __shared__ float s_rc[64];
    __shared__ float s_rs[64];
    extern __shared__ float s_sp_dyn[];
    float* const s_sp_base = (NH_BLK <= 2) ? s_sp_static : s_sp_dyn;
    auto s_sp = reinterpret_cast<float (*)[16][16]>(s_sp_base);

    {
        const int rdim = (rope_dim < 0) ? -rope_dim : rope_dim;
        const int half_r = rdim >> 1;
        if (half_r > 0 && half_r <= 64) {
            int pos = (d_start_pos ? *d_start_pos : start_pos_val) + mr;
            for (int ri = t; ri < half_r; ri += N_THREADS) {
                float ang = dsa_yarn_angle(pos, ri, rdim, rope_theta, rope_orig);
                float sn, cs;
                sincosf(ang, &sn, &cs);
                s_rc[ri] = cs;
                s_rs[ri] = sn;
            }
        }
    }
    __syncthreads();

    uint32_t qa0[K_STEPS], qa1[K_STEPS], qa2[K_STEPS], qa3[K_STEPS];
    {
        const bool do_q_rope = (rope_dim < 0);
        const int rdim = do_q_rope ? -rope_dim : rope_dim;
        const int rope_off = 512 - rdim;
        bool q_in_rope = (do_q_rope && rdim > 0 && k_base + D_PER_WARP > rope_off);
        auto load_q_h2 = [&](const half* ptr, int c_local) -> uint32_t {
            uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(ptr + c_local));
            if (q_in_rope) {
                int col_abs = k_base + c_local;
                if (col_abs >= rope_off) {
                    int ri = (col_abs - rope_off) >> 1;
                    float cs = s_rc[ri];
                    float sn = s_rs[ri];
                    float2 xv = __half22float2(*reinterpret_cast<const half2*>(&raw));
                    half2 rh = __float22half2_rn(make_float2(xv.x * cs - xv.y * sn, xv.x * sn + xv.y * cs));
                    raw = *reinterpret_cast<const uint32_t*>(&rh);
                }
            }
            return dsa_scale_h2_u32(raw, scale);
        };
        const half* qr0 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + k_base;
        const half* qr1 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + k_base;
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int c0 = ks * 16 + tid * 2;
            qa0[ks] = load_q_h2(qr0, c0);
            qa1[ks] = load_q_h2(qr1, c0);
            qa2[ks] = load_q_h2(qr0, c0 + 8);
            qa3[ks] = load_q_h2(qr1, c0 + 8);
        }
    }
    float m_pack = attn_sink ? __ldg(attn_sink + h0 + hg * 16 + group_id + ((tid & 1) << 3)) : -1e30f;
    float l_pack = attn_sink ? 1.0f : 0.0f;

    float o0[N_BLKS], o1[N_BLKS], o2[N_BLKS], o3[N_BLKS];
    #pragma unroll
    for (int nb = 0; nb < N_BLKS; ++nb) {
        o0[nb] = 0.0f; o1[nb] = 0.0f; o2[nb] = 0.0f; o3[nb] = 0.0f;
    }

    auto process_tile = [&](int buf, uint32_t valid_mask, bool has_next) {
        float2 s0_01 = make_float2(0.0f, 0.0f);
        float2 s0_23 = make_float2(0.0f, 0.0f);
        float2 s1_01 = make_float2(0.0f, 0.0f);
        float2 s1_23 = make_float2(0.0f, 0.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int kr = (lane & 7) + ((lane >> 4) << 3);
        int kc = ((lane >> 3) & 1) << 3;
        uint32_t kb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][kr][k_base + kc]));
#endif
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            uint32_t c00, c01, c10, c11;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ks = ch * 4 + j;
                uint32_t b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                uint32_t kb_addr = kb_base + (uint32_t)(ks * 32);
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                    : "r"(kb_addr)
                );
#else
                int ko0 = k_base + ks * 16 + tid * 2;
                int ko1 = ko0 + 8;
                b00 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko0]);
                b01 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko1]);
                b10 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko0]);
                b11 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko1]);
#endif
                if (j == 0) {
                    dsa_mma_m16n8k16_f16_zero(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    dsa_mma_m16n8k16_f16_zero(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                } else {
                    dsa_mma_m16n8k16_f16_acc(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    dsa_mma_m16n8k16_f16_acc(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                }
            }
            float2 t0_01 = __half22float2(*reinterpret_cast<const half2*>(&c00));
            float2 t0_23 = __half22float2(*reinterpret_cast<const half2*>(&c01));
            float2 t1_01 = __half22float2(*reinterpret_cast<const half2*>(&c10));
            float2 t1_23 = __half22float2(*reinterpret_cast<const half2*>(&c11));
            if (ch == 0) {
                s0_01 = t0_01; s0_23 = t0_23; s1_01 = t1_01; s1_23 = t1_23;
            } else {
                s0_01.x += t0_01.x; s0_01.y += t0_01.y;
                s0_23.x += t0_23.x; s0_23.y += t0_23.y;
                s1_01.x += t1_01.x; s1_01.y += t1_01.y;
                s1_23.x += t1_23.x; s1_23.y += t1_23.y;
            }
        }
        int c2_lo = tid ^ ((group_id & 2) << 1);
        int c2_hi = c2_lo ^ 4;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_lo] = s0_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_lo] = s0_23;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_hi] = s1_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_hi] = s1_23;
        __syncthreads();

        int col0 = tid * 2;
        uint32_t m_lo = (valid_mask >> col0) & 3u;
        uint32_t m_hi = (valid_mask >> (col0 + 8)) & 3u;

        float2 r0_lo = make_float2(0.0f, 0.0f);
        float2 r0_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WPG; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_hi];
            r0_lo.x += a.x; r0_lo.y += a.y;
            r0_hi.x += b.x; r0_hi.y += b.y;
        }
        float sc00 = (m_lo & 1u) ? r0_lo.x : -1e30f;
        float sc01 = (m_lo & 2u) ? r0_lo.y : -1e30f;
        float sc02 = (m_hi & 1u) ? r0_hi.x : -1e30f;
        float sc03 = (m_hi & 2u) ? r0_hi.y : -1e30f;
        float rmax0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        float m0_cur = __shfl_sync(0xFFFFFFFFu, m_pack, group_id << 2);
        float new_m0 = fmaxf(m0_cur, rmax0);
        float a0_sc = (new_m0 > m0_cur) ? exp2f((m0_cur - new_m0) * 1.44269504f) : 1.0f;
        float p00 = (m_lo & 1u) ? exp2f((sc00 - new_m0) * 1.44269504f) : 0.0f;
        float p01 = (m_lo & 2u) ? exp2f((sc01 - new_m0) * 1.44269504f) : 0.0f;
        float p02 = (m_hi & 1u) ? exp2f((sc02 - new_m0) * 1.44269504f) : 0.0f;
        float p03 = (m_hi & 2u) ? exp2f((sc03 - new_m0) * 1.44269504f) : 0.0f;
        float rsum0 = (p00 + p01) + (p02 + p03);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        if ((tid & 1) == 0) {
            l_pack = fmaf(l_pack, a0_sc, rsum0);
            m_pack = new_m0;
        }
        half2 hp0 = __float22half2_rn(make_float2(p00, p01));
        half2 hp2 = __float22half2_rn(make_float2(p02, p03));
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);

        float2 r1_lo = make_float2(0.0f, 0.0f);
        float2 r1_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < WPG; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_hi];
            r1_lo.x += a.x; r1_lo.y += a.y;
            r1_hi.x += b.x; r1_hi.y += b.y;
        }
        float sc10 = (m_lo & 1u) ? r1_lo.x : -1e30f;
        float sc11 = (m_lo & 2u) ? r1_lo.y : -1e30f;
        float sc12 = (m_hi & 1u) ? r1_hi.x : -1e30f;
        float sc13 = (m_hi & 2u) ? r1_hi.y : -1e30f;
        float rmax1 = fmaxf(fmaxf(sc10, sc11), fmaxf(sc12, sc13));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
        float m1_cur = __shfl_sync(0xFFFFFFFFu, m_pack, (group_id << 2) | 1);
        float new_m1 = fmaxf(m1_cur, rmax1);
        float a1_sc = (new_m1 > m1_cur) ? exp2f((m1_cur - new_m1) * 1.44269504f) : 1.0f;
        float p10 = (m_lo & 1u) ? exp2f((sc10 - new_m1) * 1.44269504f) : 0.0f;
        float p11 = (m_lo & 2u) ? exp2f((sc11 - new_m1) * 1.44269504f) : 0.0f;
        float p12 = (m_hi & 1u) ? exp2f((sc12 - new_m1) * 1.44269504f) : 0.0f;
        float p13 = (m_hi & 2u) ? exp2f((sc13 - new_m1) * 1.44269504f) : 0.0f;
        float rsum1 = (p10 + p11) + (p12 + p13);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        if ((tid & 1) == 1) {
            l_pack = fmaf(l_pack, a1_sc, rsum1);
            m_pack = new_m1;
        }
        half2 hp1 = __float22half2_rn(make_float2(p10, p11));
        half2 hp3 = __float22half2_rn(make_float2(p12, p13));
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int vr = lane & 15;
        int v_sub = lane >> 4;
        uint32_t va_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][vr][k_base + v_sub * 8]));
        #pragma unroll
        for (int dt = 0; dt < DT_ITERS; ++dt) {
            uint32_t v00, v10, v01, v11;
            asm volatile(
                "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(v00), "=r"(v10), "=r"(v01), "=r"(v11)
                : "r"(va_base + (uint32_t)(dt * 32))
            );
            int j0 = dt * 2;
            uint32_t d0, d1;
            dsa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v00, v10);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0] = fmaf(o0[j0], a0_sc, f01.x);
            o1[j0] = fmaf(o1[j0], a0_sc, f01.y);
            o2[j0] = fmaf(o2[j0], a1_sc, f23.x);
            o3[j0] = fmaf(o3[j0], a1_sc, f23.y);
            dsa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v01, v11);
            f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0 + 1] = fmaf(o0[j0 + 1], a0_sc, f01.x);
            o1[j0 + 1] = fmaf(o1[j0 + 1], a0_sc, f01.y);
            o2[j0 + 1] = fmaf(o2[j0 + 1], a1_sc, f23.x);
            o3[j0 + 1] = fmaf(o3[j0 + 1], a1_sc, f23.y);
        }
#else
        #pragma unroll
        for (int nb = 0; nb < N_BLKS; ++nb) {
            int col = k_base + nb * 8 + group_id;
            half2 vb0 = __halves2half2(s_kv[buf][tid * 2][col], s_kv[buf][tid * 2 + 1][col]);
            half2 vb1 = __halves2half2(s_kv[buf][tid * 2 + 8][col], s_kv[buf][tid * 2 + 9][col]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
            uint32_t d0, d1;
            dsa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, b0, b1);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[nb] = fmaf(o0[nb], a0_sc, f01.x);
            o1[nb] = fmaf(o1[nb], a0_sc, f01.y);
            o2[nb] = fmaf(o2[nb], a1_sc, f23.x);
            o3[nb] = fmaf(o3[nb], a1_sc, f23.y);
        }
#endif
        if (has_next) dsa_cp_async_wait0();
        __syncthreads();
    };

    if (p_start < seq_len) {
        int rmask = raw_ring - 1;
        bool pow2 = (raw_ring & rmask) == 0;
        auto issue_raw = [&](int dst_buf, int p_base) {
            int tlen = seq_len - p_base;
            if (tlen > 16) tlen = 16;
            int tt = threadIdx.x;
            asm volatile("" : "+r"(tt));
            int r0 = tt >> 6;
            int c8 = tt & 63;
            #pragma unroll 1
            for (int k = 0; k < KV_ITERS; ++k) {
                int r = r0 + k * ROW_STEP;
                bool ok = (r < tlen);
                int rp = ok ? (pow2 ? ((p_base + r) & rmask) : ((p_base + r) % raw_ring)) : 0;
                dsa_cp_async16(&s_kv[dst_buf][r][c8 * 8], k_cache + (size_t)rp * 512 + c8 * 8, ok);
            }
            dsa_cp_async_commit();
        };
        int buf = 0;
        issue_raw(0, p_start);
        dsa_cp_async_wait0();
        __syncthreads();
        for (int p0 = p_start; p0 < seq_len; p0 += 16) {
            int tile_len = seq_len - p0;
            if (tile_len > 16) tile_len = 16;
            bool has_next = (p0 + 16 < seq_len);
            if (has_next) issue_raw(buf ^ 1, p0 + 16);
            uint32_t vm = (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u);
            process_tile(buf, vm, has_next);
            if (has_next) buf ^= 1;
        }
    }

    if (comp_kv && topk_idx && topk > 0) {
        auto issue_sparse = [&](int dst_buf, int j_base) -> uint32_t {
            int tt = threadIdx.x;
            asm volatile("" : "+r"(tt));
            int tl = tt & 31;
            bool ok_l = (tl < 16) && (j_base + tl < topk);
            int ci_v = ok_l ? __ldg(topk_idx + (size_t)blockIdx.y * topk + j_base + tl) : -1;
            if (ci_v < 0) ci_v = -1;
            uint32_t vm = __ballot_sync(0xFFFFFFFFu, ci_v >= 0);
            if (vm != 0u) {
                int r0 = tt >> 6;
                int c8 = tt & 63;
                #pragma unroll 1
                for (int k = 0; k < KV_ITERS; ++k) {
                    int r = r0 + k * ROW_STEP;
                    int ci = __shfl_sync(0xFFFFFFFFu, ci_v, r);
                    dsa_cp_async16(&s_kv[dst_buf][r][c8 * 8], comp_kv + (size_t)(ci >= 0 ? ci : 0) * 512 + c8 * 8, ci >= 0);
                }
            }
            dsa_cp_async_commit();
            return vm;
        };
        int buf = 0;
        uint32_t cur_vm = issue_sparse(0, 0);
        dsa_cp_async_wait0();
        __syncthreads();
        for (int j0 = 0; j0 < topk; j0 += 16) {
            bool has_next = (j0 + 16 < topk);
            uint32_t next_vm = has_next ? issue_sparse(buf ^ 1, j0 + 16) : 0u;
            if (cur_vm != 0u) {
                process_tile(buf, cur_vm, has_next);
            } else if (has_next) {
                dsa_cp_async_wait0();
                __syncthreads();
            }
            if (has_next) buf ^= 1;
            cur_vm = next_vm;
        }
    }

    int rdim = (rope_dim < 0) ? -rope_dim : rope_dim;
    asm volatile("" : "+r"(rdim));
    int rope_off = 512 - rdim;
    int ep_t = threadIdx.x;
    asm volatile("" : "+r"(ep_t));
    int ep_warp = ep_t >> 5;
    int ep_lane = ep_t & 31;
    int ep_gid = ep_lane >> 2;
    int ep_tid = ep_lane & 3;
    int ep_hg = (NH_BLK > 1) ? (ep_warp >> 2) : 0;
    int ep_kw = (NH_BLK > 1) ? (ep_warp & 3) : ep_warp;
    int ep_k_base = ep_kw * D_PER_WARP;
    int ep_h0 = blockIdx.x * (16 * NH_BLK);
    int ep_mr = blockIdx.y;
    asm volatile("" : "+r"(ep_h0), "+r"(ep_mr));
    bool in_rope = (rdim > 0 && ep_k_base + D_PER_WARP > rope_off);
    int M_tot = (int)gridDim.y;
    int m_pad128 = (M_tot + 127) & ~127;
    uint8_t* out_fp8_base = reinterpret_cast<uint8_t*>(out);
    uint8_t* out_sc_base = out_fp8_base + (size_t)M_tot * n_heads * 512ULL;
    float inv0 = 1.0f / fmaxf(__shfl_sync(0xFFFFFFFFu, l_pack, ep_gid << 2), 1e-20f);
    float inv1 = 1.0f / fmaxf(__shfl_sync(0xFFFFFFFFu, l_pack, (ep_gid << 2) | 1), 1e-20f);
    if constexpr (OUT_FP8_WOA) {
        int h_abs0 = ep_h0 + ep_hg * 16 + ep_gid;
        int h_abs1 = h_abs0 + 8;
        int g0 = h_abs0 >> 3;
        int hig0 = h_abs0 & 7;
        int g1 = h_abs1 >> 3;
        int hig1 = h_abs1 & 7;
        uint8_t* dst_fp8_0 = out_fp8_base + ((size_t)g0 * M_tot + ep_mr) * 4096ULL + hig0 * 512 + ep_k_base;
        uint8_t* dst_sc_0 = out_sc_base + (size_t)g0 * m_pad128 * 128ULL;
        uint8_t* dst_fp8_1 = out_fp8_base + ((size_t)g1 * M_tot + ep_mr) * 4096ULL + hig1 * 512 + ep_k_base;
        uint8_t* dst_sc_1 = out_sc_base + (size_t)g1 * m_pad128 * 128ULL;
        #pragma unroll
        for (int blk = 0; blk < N_FP8_BLKS; ++blk) {
            float a0[4], a1[4], b0[4], b1[4];
            float amax0 = 0.0f, amax1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int nb = blk * 4 + j;
                int c0 = nb * 8 + ep_tid * 2;
                float v0 = o0[nb] * inv0;
                float v1 = o1[nb] * inv0;
                float v2 = o2[nb] * inv1;
                float v3 = o3[nb] * inv1;
                if (in_rope) {
                    int col_abs = ep_k_base + c0;
                    if (col_abs >= rope_off) {
                        int ri = (col_abs - rope_off) >> 1;
                        float cs = s_rc[ri];
                        float sn = -s_rs[ri];
                        float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
                        float r2 = v2 * cs - v3 * sn, r3 = v2 * sn + v3 * cs;
                        v0 = r0; v1 = r1; v2 = r2; v3 = r3;
                    }
                }
                a0[j] = v0; a1[j] = v1;
                b0[j] = v2; b1[j] = v3;
                amax0 = fmaxf(amax0, fmaxf(fabsf(v0), fabsf(v1)));
                amax1 = fmaxf(amax1, fmaxf(fabsf(v2), fabsf(v3)));
            }
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
            uint8_t sc0 = dsa_ceil_pow2_ue8m0(amax0 * (1.0f / 448.0f));
            float inv_sc0 = (sc0 == 0u) ? 0.0f : __uint_as_float((uint32_t)(254u - sc0) << 23);
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
            uint8_t sc1 = dsa_ceil_pow2_ue8m0(amax1 * (1.0f / 448.0f));
            float inv_sc1 = (sc1 == 0u) ? 0.0f : __uint_as_float((uint32_t)(254u - sc1) << 23);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c0 = (blk * 4 + j) * 8 + ep_tid * 2;
                __nv_fp8x2_e4m3 q0(make_float2(
                    fminf(fmaxf(a0[j] * inv_sc0, -448.0f), 448.0f),
                    fminf(fmaxf(a1[j] * inv_sc0, -448.0f), 448.0f)
                ));
                *reinterpret_cast<uint16_t*>(dst_fp8_0 + c0) = q0.__x;
                __nv_fp8x2_e4m3 q1(make_float2(
                    fminf(fmaxf(b0[j] * inv_sc1, -448.0f), 448.0f),
                    fminf(fmaxf(b1[j] * inv_sc1, -448.0f), 448.0f)
                ));
                *reinterpret_cast<uint16_t*>(dst_fp8_1 + c0) = q1.__x;
            }
            if (ep_tid == 0) {
                dst_sc_0[dsa_swz128x4_off(ep_mr, hig0 * 16 + ep_kw * N_FP8_BLKS + blk, 128)] = sc0;
                dst_sc_1[dsa_swz128x4_off(ep_mr, hig1 * 16 + ep_kw * N_FP8_BLKS + blk, 128)] = sc1;
            }
        }
    } else {
        half* oh0 = out + ((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid) * 512 + ep_k_base;
        half* oh1 = out + ((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid + 8) * 512 + ep_k_base;
        #pragma unroll
        for (int nb = 0; nb < N_BLKS; ++nb) {
            int c0 = nb * 8 + ep_tid * 2;
            float v0 = o0[nb] * inv0;
            float v1 = o1[nb] * inv0;
            float v2 = o2[nb] * inv1;
            float v3 = o3[nb] * inv1;
            if (in_rope) {
                int col_abs = ep_k_base + c0;
                if (col_abs >= rope_off) {
                    int ri = (col_abs - rope_off) >> 1;
                    float cs = s_rc[ri];
                    float sn = -s_rs[ri];
                    float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
                    float r2 = v2 * cs - v3 * sn, r3 = v2 * sn + v3 * cs;
                    v0 = r0; v1 = r1; v2 = r2; v3 = r3;
                }
            }
            *reinterpret_cast<half2*>(oh0 + c0) = __float22half2_rn(make_float2(v0, v1));
            *reinterpret_cast<half2*>(oh1 + c0) = __float22half2_rn(make_float2(v2, v3));
        }
    }
}

__global__ __launch_bounds__(256, 2)
void mqa_flash_mma16_sparse_splitkv_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ comp_kv,
    const int* __restrict__ topk_idx,
    const float* __restrict__ attn_sink,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int n_heads,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int topk,
    float scale,
    int n_splits
) {
    int h0 = blockIdx.x * 16;
    int mr = blockIdx.y;
    int sp = blockIdx.z;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int swz = (group_id & 2) << 1;
    int c2_lo = tid ^ swz;
    int c2_hi = c2_lo ^ 4;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int seq_len = start_pos + mr + 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
    int raw_len = seq_len - p_start;
    int comp_len = (comp_kv && topk_idx && topk > 0) ? topk : 0;
    int eff_kv = raw_len + comp_len;

    int raw_tiles = (raw_len + 15) >> 4;
    int comp_tiles = (comp_len + 15) >> 4;
    int tot_tiles = raw_tiles + comp_tiles;
    int eff_splits = (eff_kv < 512) ? 1 : n_splits;
    if (eff_splits > tot_tiles) eff_splits = (tot_tiles > 0) ? tot_tiles : 1;
    if (sp >= eff_splits) {
        if (t < 16) {
            size_t ml_idx = (((size_t)mr * n_heads + h0 + t) * n_splits + sp) * 2;
            partial_ml[ml_idx] = -1e30f;
            partial_ml[ml_idx + 1] = 0.0f;
        }
        return;
    }
    int t_beg = (tot_tiles * sp) / eff_splits;
    int t_end = (tot_tiles * (sp + 1)) / eff_splits;

    __shared__ alignas(16) half s_kv[2][16][520];
    __shared__ alignas(16) float s_sp[8][16][16];

    uint32_t qa0[4], qa1[4], qa2[4], qa3[4];
    int k_base = warp * 64;
    const half* qr0 = q + ((size_t)mr * n_heads + h0 + group_id) * 512 + k_base;
    const half* qr1 = q + ((size_t)mr * n_heads + h0 + group_id + 8) * 512 + k_base;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + tid * 2;
        qa0[ks] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + c0));
        qa1[ks] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + c0));
        qa2[ks] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + c0 + 8));
        qa3[ks] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + c0 + 8));
    }
    float m0 = (sp == 0 && attn_sink) ? __ldg(attn_sink + h0 + group_id) : -1e30f;
    float m1 = (sp == 0 && attn_sink) ? __ldg(attn_sink + h0 + group_id + 8) : -1e30f;
    float l0 = (sp == 0 && attn_sink) ? 1.0f : 0.0f;
    float l1 = (sp == 0 && attn_sink) ? 1.0f : 0.0f;

    float o0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int* row_idx = topk_idx ? (topk_idx + (size_t)mr * topk) : nullptr;
    int rmask = raw_ring - 1;
    bool pow2 = (raw_ring & rmask) == 0;
    auto issue_tile = [&](int dst_buf, int ti) -> uint32_t {
        uint32_t vm = 0u;
        if (ti < raw_tiles) {
            int p0 = p_start + ti * 16;
            int tile_len = seq_len - p0;
            if (tile_len > 16) tile_len = 16;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = t + k * 256;
                int r = i >> 6;
                int c8 = i & 63;
                bool ok = (r < tile_len);
                int rp = ok ? (pow2 ? ((p0 + r) & rmask) : ((p0 + r) % raw_ring)) : 0;
                dsa_cp_async16(&s_kv[dst_buf][r][c8 * 8], k_cache + (size_t)rp * 512 + c8 * 8, ok);
            }
            vm = (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u);
            dsa_cp_async_commit();
        } else {
            int j0 = (ti - raw_tiles) * 16;
            bool ok_l = (lane < 16) && (j0 + lane < topk);
            int ci_v = ok_l ? __ldg(row_idx + j0 + lane) : -1;
            if (ci_v < 0) ci_v = -1;
            vm = __ballot_sync(0xFFFFFFFFu, ci_v >= 0);
            if (vm != 0u) {
                int r0 = t >> 6;
                int c8 = t & 63;
                #pragma unroll 1
                for (int k = 0; k < 4; ++k) {
                    int r = r0 + k * 4;
                    int ci = __shfl_sync(0xFFFFFFFFu, ci_v, r);
                    dsa_cp_async16(&s_kv[dst_buf][r][c8 * 8], comp_kv + (size_t)(ci >= 0 ? ci : 0) * 512 + c8 * 8, ci >= 0);
                }
            }
            dsa_cp_async_commit();
        }
        return vm;
    };

    if (t_beg < t_end) {
        int buf = 0;
        uint32_t cur_vm = issue_tile(0, t_beg);
        dsa_cp_async_wait0();
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int kr = (lane & 7) + ((lane >> 4) << 3);
        int kc = ((lane >> 3) & 1) << 3;
        int vr = lane & 15;
        int v_sub = lane >> 4;
#endif
        for (int ti = t_beg; ti < t_end; ++ti) {
            bool has_next = (ti + 1 < t_end);
            uint32_t next_vm = has_next ? issue_tile(buf ^ 1, ti + 1) : 0u;
            if (cur_vm != 0u) {
                float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
                float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                    uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][kr][k_base + ks * 16 + kc]));
                    asm volatile(
                        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                        : "r"(kb_addr)
                    );
#else
                    int ko0 = k_base + ks * 16 + tid * 2;
                    int ko1 = ko0 + 8;
                    b00 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko0]);
                    b01 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko1]);
                    b10 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko0]);
                    b11 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko1]);
#endif
                    dsa_mma_m16n8k16_f32(s00, s01, s02, s03, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    dsa_mma_m16n8k16_f32(s10, s11, s12, s13, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                }
                reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_lo] = make_float2(s00, s01);
                reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_lo] = make_float2(s02, s03);
                reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_hi] = make_float2(s10, s11);
                reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_hi] = make_float2(s12, s13);
                __syncthreads();

                int col0 = tid * 2;
                bool ok0 = ((cur_vm >> col0) & 1u) != 0u;
                bool ok1 = ((cur_vm >> (col0 + 1)) & 1u) != 0u;
                bool ok2 = ((cur_vm >> (col0 + 8)) & 1u) != 0u;
                bool ok3 = ((cur_vm >> (col0 + 9)) & 1u) != 0u;

                float2 r0_lo = make_float2(0.0f, 0.0f);
                float2 r0_hi = make_float2(0.0f, 0.0f);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    float2 a = reinterpret_cast<const float2*>(&s_sp[w][group_id][0])[c2_lo];
                    float2 b = reinterpret_cast<const float2*>(&s_sp[w][group_id][0])[c2_hi];
                    r0_lo.x += a.x; r0_lo.y += a.y;
                    r0_hi.x += b.x; r0_hi.y += b.y;
                }
                float sc00 = ok0 ? (r0_lo.x * scale) : -1e30f;
                float sc01 = ok1 ? (r0_lo.y * scale) : -1e30f;
                float sc02 = ok2 ? (r0_hi.x * scale) : -1e30f;
                float sc03 = ok3 ? (r0_hi.y * scale) : -1e30f;
                float rmax0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
                float new_m0 = fmaxf(m0, rmax0);
                float a0_sc = (new_m0 > m0) ? exp2f((m0 - new_m0) * 1.44269504f) : 1.0f;
                float p00 = ok0 ? exp2f((sc00 - new_m0) * 1.44269504f) : 0.0f;
                float p01 = ok1 ? exp2f((sc01 - new_m0) * 1.44269504f) : 0.0f;
                float p02 = ok2 ? exp2f((sc02 - new_m0) * 1.44269504f) : 0.0f;
                float p03 = ok3 ? exp2f((sc03 - new_m0) * 1.44269504f) : 0.0f;
                float rsum0 = (p00 + p01) + (p02 + p03);
                rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
                rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
                l0 = l0 * a0_sc + rsum0;
                m0 = new_m0;
                half2 hp0 = __float22half2_rn(make_float2(p00, p01));
                half2 hp2 = __float22half2_rn(make_float2(p02, p03));
                uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
                uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);

                float2 r1_lo = make_float2(0.0f, 0.0f);
                float2 r1_hi = make_float2(0.0f, 0.0f);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    float2 a = reinterpret_cast<const float2*>(&s_sp[w][group_id + 8][0])[c2_lo];
                    float2 b = reinterpret_cast<const float2*>(&s_sp[w][group_id + 8][0])[c2_hi];
                    r1_lo.x += a.x; r1_lo.y += a.y;
                    r1_hi.x += b.x; r1_hi.y += b.y;
                }
                float sc10 = ok0 ? (r1_lo.x * scale) : -1e30f;
                float sc11 = ok1 ? (r1_lo.y * scale) : -1e30f;
                float sc12 = ok2 ? (r1_hi.x * scale) : -1e30f;
                float sc13 = ok3 ? (r1_hi.y * scale) : -1e30f;
                float rmax1 = fmaxf(fmaxf(sc10, sc11), fmaxf(sc12, sc13));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
                float new_m1 = fmaxf(m1, rmax1);
                float a1_sc = (new_m1 > m1) ? exp2f((m1 - new_m1) * 1.44269504f) : 1.0f;
                float p10 = ok0 ? exp2f((sc10 - new_m1) * 1.44269504f) : 0.0f;
                float p11 = ok1 ? exp2f((sc11 - new_m1) * 1.44269504f) : 0.0f;
                float p12 = ok2 ? exp2f((sc12 - new_m1) * 1.44269504f) : 0.0f;
                float p13 = ok3 ? exp2f((sc13 - new_m1) * 1.44269504f) : 0.0f;
                float rsum1 = (p10 + p11) + (p12 + p13);
                rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
                rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
                l1 = l1 * a1_sc + rsum1;
                m1 = new_m1;
                half2 hp1 = __float22half2_rn(make_float2(p10, p11));
                half2 hp3 = __float22half2_rn(make_float2(p12, p13));
                uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
                uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    uint32_t va_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][vr][k_base + dt * 16 + v_sub * 8]));
                    uint32_t v00, v10, v01, v11;
                    asm volatile(
                        "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(v00), "=r"(v10), "=r"(v01), "=r"(v11)
                        : "r"(va_addr)
                    );
                    int j0 = dt * 2;
                    int j1 = j0 + 1;
                    uint32_t d0, d1, d2, d3;
                    dsa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v00, v10);
                    dsa_mma_m16n8k16_f16_zero(d2, d3, pa0, pa1, pa2, pa3, v01, v11);
                    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
                    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
                    o0[j0] = fmaf(o0[j0], a0_sc, f01.x);
                    o1[j0] = fmaf(o1[j0], a0_sc, f01.y);
                    o2[j0] = fmaf(o2[j0], a1_sc, f23.x);
                    o3[j0] = fmaf(o3[j0], a1_sc, f23.y);
                    float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&d2));
                    float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&d3));
                    o0[j1] = fmaf(o0[j1], a0_sc, g01.x);
                    o1[j1] = fmaf(o1[j1], a0_sc, g01.y);
                    o2[j1] = fmaf(o2[j1], a1_sc, g23.x);
                    o3[j1] = fmaf(o3[j1], a1_sc, g23.y);
                }
#else
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int col = k_base + nb * 8 + group_id;
                    half2 vb0 = __halves2half2(s_kv[buf][tid * 2][col], s_kv[buf][tid * 2 + 1][col]);
                    half2 vb1 = __halves2half2(s_kv[buf][tid * 2 + 8][col], s_kv[buf][tid * 2 + 9][col]);
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vb0);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vb1);
                    uint32_t d0, d1;
                    dsa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, b0, b1);
                    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
                    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
                    o0[nb] = fmaf(o0[nb], a0_sc, f01.x);
                    o1[nb] = fmaf(o1[nb], a0_sc, f01.y);
                    o2[nb] = fmaf(o2[nb], a1_sc, f23.x);
                    o3[nb] = fmaf(o3[nb], a1_sc, f23.y);
                }
#endif
                if (has_next) dsa_cp_async_wait0();
                __syncthreads();
            } else if (has_next) {
                dsa_cp_async_wait0();
                __syncthreads();
            }
            if (has_next) buf ^= 1;
            cur_vm = next_vm;
        }
    }

    int col_w = warp * 64;
    size_t base0 = (((size_t)mr * n_heads + h0 + group_id) * n_splits + sp) * 512 + col_w;
    size_t base1 = (((size_t)mr * n_heads + h0 + group_id + 8) * n_splits + sp) * 512 + col_w;
    float* po0 = partial_o + base0;
    float* po1 = partial_o + base1;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int c0 = nb * 8 + tid * 2;
        po0[c0] = o0[nb];
        po0[c0 + 1] = o1[nb];
        po1[c0] = o2[nb];
        po1[c0 + 1] = o3[nb];
    }
    if (warp == 0 && tid == 0) {
        size_t ml_idx0 = (((size_t)mr * n_heads + h0 + group_id) * n_splits + sp) * 2;
        size_t ml_idx1 = (((size_t)mr * n_heads + h0 + group_id + 8) * n_splits + sp) * 2;
        partial_ml[ml_idx0] = m0;
        partial_ml[ml_idx0 + 1] = l0;
        partial_ml[ml_idx1] = m1;
        partial_ml[ml_idx1 + 1] = l1;
    }
}

__global__ void dsa_splitkv_reduce_f16_k(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    half* __restrict__ out,
    int n_heads,
    int n_splits,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int rope_dim,
    float rope_theta,
    int rope_orig
) {
    int h = blockIdx.x;
    int mr = blockIdx.y;
    int t = threadIdx.x;
    size_t ml_base = ((size_t)mr * n_heads + h) * n_splits * 2;
    float g_m = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = partial_ml[ml_base + sp * 2 + 1];
        if (l > 0.0f) {
            float m = partial_ml[ml_base + sp * 2];
            if (m > g_m) g_m = m;
        }
    }
    float g_l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    size_t o_base = ((size_t)mr * n_heads + h) * n_splits * 512;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = partial_ml[ml_base + sp * 2 + 1];
        if (l <= 0.0f) continue;
        float m = partial_ml[ml_base + sp * 2];
        float w = exp2f((m - g_m) * 1.44269504f);
        g_l += l * w;
        const float* po = partial_o + o_base + (size_t)sp * 512;
        a0 += po[t * 2] * w;
        a1 += po[t * 2 + 1] * w;
    }
    float inv = 1.0f / fmaxf(g_l, 1e-20f);
    float ox = a0 * inv, oy = a1 * inv;
    int rope_off2 = (512 - rope_dim) >> 1;
    if (rope_dim > 0 && t >= rope_off2) {
        int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
        float ang = dsa_yarn_angle(start_pos + mr, t - rope_off2, rope_dim, rope_theta, rope_orig);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        sn = -sn;
        float rx = ox * cs - oy * sn, ry = ox * sn + oy * cs;
        ox = rx; oy = ry;
    }
    half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h) * 512);
    oh2[t] = __float22half2_rn(make_float2(ox, oy));
}

extern "C" {

void rad_cuda_idx_weights_proj_f16(
    const half* x,
    const half* w,
    float* out,
    int M,
    int H,
    int D,
    cudaStream_t stream
) {
    if (M <= 0 || H <= 0 || D <= 0) return;
    if (M >= 64 && H == 32 && (D & 15) == 0 && (((uintptr_t)x & 15u) == 0u) && (((uintptr_t)w & 15u) == 0u)) {
        if (M >= 1536) {
            idx_weights_proj_mma_f16_k<64><<<(M + 63) / 64, 128, 0, stream>>>(x, w, out, M, D);
        } else if (M >= 512) {
            idx_weights_proj_mma_f16_k<32><<<(M + 31) / 32, 128, 0, stream>>>(x, w, out, M, D);
        } else {
            idx_weights_proj_mma_f16_k<16><<<(M + 15) / 16, 128, 0, stream>>>(x, w, out, M, D);
        }
        return;
    }
    dim3 grid(H, (M + 3) / 4);
    idx_weights_proj_f16_k<<<grid, 256, 0, stream>>>(x, w, out, M, H, D);
}

void rad_cuda_idx_gather_comp_new_f16(
    const half* comp_kv,
    half* out_tmp,
    int c_start,
    int n_new,
    const int* d_start_pos,
    int m_tokens,
    int comp_ratio,
    int comp_cap,
    cudaStream_t stream
) {
    if (n_new <= 0) return;
    dim3 grid(1, n_new);
    idx_gather_comp_new_f16_k<<<grid, 64, 0, stream>>>(
        comp_kv, out_tmp, c_start, n_new, d_start_pos, m_tokens, comp_ratio, comp_cap
    );
}

void rad_cuda_idx_k_norm_rope_scatter_f16(
    const half* k_in,
    const __nv_bfloat16* norm_w,
    half* k_cache,
    int c_start,
    int n_new,
    const int* d_start_pos,
    int m_tokens,
    int comp_ratio,
    int comp_cap,
    int rope_dim,
    float theta,
    int orig_len,
    float eps,
    cudaStream_t stream
) {
    if (n_new <= 0) return;
    idx_k_norm_rope_scatter_f16_k<<<n_new, 128, 0, stream>>>(
        k_in, norm_w, k_cache, c_start, n_new, d_start_pos, m_tokens, comp_ratio, comp_cap, rope_dim, theta, orig_len, eps
    );
}

void rad_cuda_idx_k_quant_scatter_f16(
    const half* k_in,
    half* k_cache,
    int start_pos,
    const int* d_start_pos,
    int n_new,
    int comp_cap,
    cudaStream_t stream
) {
    if (n_new <= 0) return;
    idx_k_quant_scatter_f16_k<<<n_new, 128, 0, stream>>>(
        k_in, k_cache, start_pos, d_start_pos, n_new, comp_cap
    );
}

__device__ __forceinline__ float dsa_e4m3_u8_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return float(v);
}

__global__ __launch_bounds__(128, 4)
void idx_build_sb64_all_k(
    const uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ sb_k,
    int n_keys
) {
    int sb = blockIdx.x;
    int d = threadIdx.x;
    int k_beg = sb << 6;
    int k_end = k_beg + 64;
    if (k_end > n_keys) k_end = n_keys;
    int cnt = k_end - k_beg;
    if (cnt <= 0) return;

    __shared__ float s_ks[64];
    if (d < cnt) {
        s_ks[d] = __ldg(reinterpret_cast<const float*>(k_cache_fp8 + (size_t)(k_beg + d) * 144ULL + 128ULL));
    }
    __syncthreads();

    float vmin = 1e30f;
    float vmax = -1e30f;
    for (int i = 0; i < cnt; ++i) {
        uint8_t b = __ldg(k_cache_fp8 + (size_t)(k_beg + i) * 144ULL + d);
        float val = dsa_e4m3_u8_to_f32(b) * s_ks[i];
        if (val < vmin) vmin = val;
        if (val > vmax) vmax = val;
    }
    float mid = 0.5f * (vmax + vmin);
    float rad = 0.5f * (vmax - vmin);
    float am_m = fabsf(mid);
    float am_r = rad;
    int lane = d & 31;
    int warp = d >> 5;
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
        am_m = fmaxf(am_m, __shfl_xor_sync(0xFFFFFFFFu, am_m, st));
        am_r = fmaxf(am_r, __shfl_xor_sync(0xFFFFFFFFu, am_r, st));
    }
    __shared__ float s_wm[4];
    __shared__ float s_wr[4];
    if (lane == 0) {
        s_wm[warp] = am_m;
        s_wr[warp] = am_r;
    }
    __syncthreads();
    float gm = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
    float gr = fmaxf(fmaxf(s_wr[0], s_wr[1]), fmaxf(s_wr[2], s_wr[3]));
    float sc_m = (gm > 1e-8f) ? (gm * (1.0f / 448.0f)) : 1.0f;
    float sc_r = (gr > 1e-8f) ? (gr * (1.0f / 448.0f)) : 1.0f;
    float inv_m = (gm > 1e-8f) ? (448.0f / gm) : 0.0f;
    float inv_r = (gr > 1e-8f) ? (448.0f / gr) : 0.0f;

    uint8_t* dst = sb_k + (size_t)sb * 288ULL;
    dst[d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(mid * inv_m, __NV_SATFINITE, __NV_E4M3));
    dst[144 + d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(rad * inv_r, __NV_SATFINITE, __NV_E4M3));
    if (d == 0) {
        *reinterpret_cast<float*>(dst + 128) = sc_m;
        *reinterpret_cast<float*>(dst + 272) = sc_r;
    }
}

__global__ __launch_bounds__(256)
void idx_score_sb64_coarse_k(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_ws,
    const uint8_t* __restrict__ sb_k,
    uint16_t* __restrict__ sb_scores,
    int row_off,
    int n_rows,
    int rows_per_cta,
    int start_pos_val,
    int max_ctx,
    int comp_ratio,
    int n_sb_total,
    int sb_stride
) {
    int sb_tile = blockIdx.x;
    int r_beg = blockIdx.y * rows_per_cta;
    int r_end = r_beg + rows_per_cta;
    if (r_end > n_rows) r_end = n_rows;
    int sb0 = sb_tile * 64;
    if (sb0 >= n_sb_total) return;

    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;
    int h_base = hg * 16;
    int k_base = wg * 16;

    __shared__ alignas(16) uint8_t s_km[64][144];
    __shared__ alignas(16) uint8_t s_kr[64][144];
    __shared__ float s_sm[64];
    __shared__ float s_sr[64];
    __shared__ alignas(16) uint8_t s_q[32][144];
    __shared__ float s_ws[32];
    __shared__ float s_part[4][2][16];

    for (int i = t; i < 512; i += 256) {
        int r = i >> 3;
        int c16 = i & 7;
        int sb = sb0 + r;
        if (sb < n_sb_total) {
            const uint8_t* base = sb_k + (size_t)sb * 288ULL;
            reinterpret_cast<uint4*>(s_km[r])[c16] = __ldg(reinterpret_cast<const uint4*>(base) + c16);
            reinterpret_cast<uint4*>(s_kr[r])[c16] = __ldg(reinterpret_cast<const uint4*>(base + 144ULL) + c16);
        } else {
            reinterpret_cast<uint4*>(s_km[r])[c16] = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(s_kr[r])[c16] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (t < 64) {
        int sb = sb0 + t;
        if (sb < n_sb_total) {
            const uint8_t* base = sb_k + (size_t)sb * 288ULL;
            s_sm[t] = __ldg(reinterpret_cast<const float*>(base + 128ULL));
            s_sr[t] = __ldg(reinterpret_cast<const float*>(base + 272ULL));
        } else {
            s_sm[t] = 0.0f;
            s_sr[t] = 0.0f;
        }
    }
    __syncthreads();

    for (int local_r = r_beg; local_r < r_end; ++local_r) {
        int global_r = row_off + local_r;
        int sl = start_pos_val + global_r + 1;
        if (sl > max_ctx) sl = max_ctx;
        int vis = sl / comp_ratio;
        int vis_sb = (vis + 63) >> 6;
        if (sb0 >= vis_sb) {
            if (t < 64 && sb0 + t < sb_stride) {
                sb_scores[(size_t)local_r * sb_stride + sb0 + t] = 0u;
            }
            continue;
        }

        const uint4* qp = reinterpret_cast<const uint4*>(q_fp8 + (size_t)local_r * 32 * 128);
        reinterpret_cast<uint4*>(s_q[t >> 3])[t & 7] = __ldg(qp + t);
        if (t < 32) s_ws[t] = __ldg(q_ws + (size_t)local_r * 32 + t);
        __syncthreads();

        float dm00 = 0.0f, dm01 = 0.0f, dm02 = 0.0f, dm03 = 0.0f;
        float dm10 = 0.0f, dm11 = 0.0f, dm12 = 0.0f, dm13 = 0.0f;
        float dr00 = 0.0f, dr01 = 0.0f, dr02 = 0.0f, dr03 = 0.0f;
        float dr10 = 0.0f, dr11 = 0.0f, dr12 = 0.0f, dr13 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 32) {
            int ko0 = ks + tid * 4;
            int ko1 = ko0 + 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko1]);
            uint32_t bm00 = *reinterpret_cast<const uint32_t*>(&s_km[k_base + group_id][ko0]);
            uint32_t bm01 = *reinterpret_cast<const uint32_t*>(&s_km[k_base + group_id][ko1]);
            uint32_t bm10 = *reinterpret_cast<const uint32_t*>(&s_km[k_base + 8 + group_id][ko0]);
            uint32_t bm11 = *reinterpret_cast<const uint32_t*>(&s_km[k_base + 8 + group_id][ko1]);
            dsa_mma_m16n8k32_e4m3_f32(dm00, dm01, dm02, dm03, a0, a1, a2, a3, bm00, bm01);
            dsa_mma_m16n8k32_e4m3_f32(dm10, dm11, dm12, dm13, a0, a1, a2, a3, bm10, bm11);
            uint32_t aa0 = a0 & 0x7F7F7F7Fu;
            uint32_t aa1 = a1 & 0x7F7F7F7Fu;
            uint32_t aa2 = a2 & 0x7F7F7F7Fu;
            uint32_t aa3 = a3 & 0x7F7F7F7Fu;
            uint32_t br00 = *reinterpret_cast<const uint32_t*>(&s_kr[k_base + group_id][ko0]);
            uint32_t br01 = *reinterpret_cast<const uint32_t*>(&s_kr[k_base + group_id][ko1]);
            uint32_t br10 = *reinterpret_cast<const uint32_t*>(&s_kr[k_base + 8 + group_id][ko0]);
            uint32_t br11 = *reinterpret_cast<const uint32_t*>(&s_kr[k_base + 8 + group_id][ko1]);
            dsa_mma_m16n8k32_e4m3_f32(dr00, dr01, dr02, dr03, aa0, aa1, aa2, aa3, br00, br01);
            dsa_mma_m16n8k32_e4m3_f32(dr10, dr11, dr12, dr13, aa0, aa1, aa2, aa3, br10, br11);
        }

        float sm0 = s_sm[k_base + tid * 2];
        float sr0 = s_sr[k_base + tid * 2];
        float sm1 = s_sm[k_base + tid * 2 + 1];
        float sr1 = s_sr[k_base + tid * 2 + 1];
        float sm2 = s_sm[k_base + 8 + tid * 2];
        float sr2 = s_sr[k_base + 8 + tid * 2];
        float sm3 = s_sm[k_base + 8 + tid * 2 + 1];
        float sr3 = s_sr[k_base + 8 + tid * 2 + 1];

        float w0 = s_ws[h_base + group_id];
        float w1 = s_ws[h_base + group_id + 8];
        float p0 = w0 * fmaxf(dm00 * sm0 + dr00 * sr0, 0.0f) + w1 * fmaxf(dm02 * sm0 + dr02 * sr0, 0.0f);
        float p1 = w0 * fmaxf(dm01 * sm1 + dr01 * sr1, 0.0f) + w1 * fmaxf(dm03 * sm1 + dr03 * sr1, 0.0f);
        float p2 = w0 * fmaxf(dm10 * sm2 + dr10 * sr2, 0.0f) + w1 * fmaxf(dm12 * sm2 + dr12 * sr2, 0.0f);
        float p3 = w0 * fmaxf(dm11 * sm3 + dr11 * sr3, 0.0f) + w1 * fmaxf(dm13 * sm3 + dr13 * sr3, 0.0f);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 16);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 16);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 8);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 8);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 4);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 4);

        if (group_id == 0) {
            s_part[wg][hg][tid * 2] = p0;
            s_part[wg][hg][tid * 2 + 1] = p1;
            s_part[wg][hg][8 + tid * 2] = p2;
            s_part[wg][hg][8 + tid * 2 + 1] = p3;
        }
        __syncthreads();
        if (t < 64) {
            int sb = sb0 + t;
            if (sb < sb_stride) {
                uint16_t val = 0u;
                if (sb < vis_sb) {
                    if (sb >= vis_sb - 4) {
                        val = 0xFFFFu;
                    } else {
                        int swg = t >> 4;
                        int sk = t & 15;
                        val = dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]);
                    }
                }
                sb_scores[(size_t)local_r * sb_stride + sb] = val;
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void idx_topk_sb64_k(
    const uint16_t* __restrict__ sb_scores,
    int32_t* __restrict__ sb_topk_ids,
    int row_off,
    int start_pos_val,
    int max_ctx,
    int comp_ratio,
    int sb_stride,
    int sb_topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int sl = start_pos_val + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    int vis_sb = (vis + 63) >> 6;
    int32_t* out = sb_topk_ids + (size_t)local_r * sb_topk;

    if (vis_sb <= sb_topk) {
        for (int i = t; i < sb_topk; i += 256) {
            out[i] = (i < vis_sb) ? i : -1;
        }
        return;
    }

    const uint16_t* row = sb_scores + (size_t)local_r * sb_stride;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ int s_out[512];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    s_out[t] = -1;
    s_out[t + 256] = -1;
    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();

    for (int i = t; i < vis_sb; i += 256) {
        dsa_hist_add(s_hist, (uint32_t)__ldg(row + i) >> 8);
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)sb_topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit_out = [&](int sb) {
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
        if (pos < (uint32_t)sb_topk) s_out[pos] = sb;
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u);

    for (int i = t; i < vis_sb; i += 256) {
        uint32_t u = __ldg(row + i);
        uint32_t hi = u >> 8;
        if (hi > b1) {
            emit_out(i);
        } else if (hi == b1) {
            uint32_t lo = u & 255u;
            dsa_hist_add(s_hist, lo);
            if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)i << 8) | lo);
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)sb_topk) {
        if (use_cand) {
            uint32_t nc = s_cand_cnt;
            for (uint32_t i = (uint32_t)t; i < nc; i += 256u) {
                uint32_t pk = s_cand[i];
                if ((pk & 255u) > b2) emit_out((int)(pk >> 8));
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)sb_topk) {
                for (uint32_t i = (uint32_t)t; i < nc; i += 256u) {
                    if (s_gt_cnt >= (uint32_t)sb_topk) break;
                    uint32_t pk = s_cand[i];
                    if ((pk & 255u) == b2) emit_out((int)(pk >> 8));
                }
            }
        } else {
            for (int i = t; i < vis_sb; i += 256) {
                uint32_t u = __ldg(row + i);
                if ((u >> 8) == b1 && u > p16) emit_out(i);
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)sb_topk) {
                for (int i = t; i < vis_sb; i += 256) {
                    if (s_gt_cnt >= (uint32_t)sb_topk) break;
                    if (__ldg(row + i) == p16) emit_out(i);
                }
            }
        }
    }
    __syncthreads();
    dsa_bitonic_sort_u32_512(s_out, t);
    if (t < sb_topk) out[t] = s_out[t];
    if (t + 256 < sb_topk) out[t + 256] = s_out[t + 256];
}

__global__ __launch_bounds__(256)
void idx_score_sb64_fine_k(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_ws,
    const uint8_t* __restrict__ k_cache_fp8,
    const int32_t* __restrict__ sb_topk_ids,
    uint16_t* __restrict__ scores_out,
    uint16_t* __restrict__ blk8_max_out,
    int row_off,
    int n_rows,
    int start_pos_val,
    int max_ctx,
    int comp_ratio,
    int sb_topk,
    int tiles_per_cta
) {
    int local_r = blockIdx.y;
    if (local_r >= n_rows) return;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;

    int sl = start_pos_val + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    int tile0 = blockIdx.x * tiles_per_cta;
    if (tile0 >= sb_topk) return;

    __shared__ alignas(16) uint8_t s_q[32][144];
    __shared__ float s_ws[32];
    __shared__ alignas(16) uint8_t s_k[64][144];
    __shared__ float s_ks[64];
    __shared__ float s_part[4][2][16];

    const uint4* qp = reinterpret_cast<const uint4*>(q_fp8 + (size_t)local_r * 32 * 128);
    reinterpret_cast<uint4*>(s_q[t >> 3])[t & 7] = __ldg(qp + t);
    if (t < 32) s_ws[t] = __ldg(q_ws + (size_t)local_r * 32 + t);
    __syncthreads();

    int h_base = hg * 16;
    int k_base = wg * 16;
    const int32_t* row_sb = sb_topk_ids + (size_t)local_r * sb_topk;
    int n_fine_keys = sb_topk * 64;
    uint16_t* row_sc = scores_out + (size_t)local_r * n_fine_keys;
    uint16_t* row_b8 = blk8_max_out ? (blk8_max_out + (size_t)local_r * (sb_topk * 8)) : nullptr;

    for (int tt = 0; tt < tiles_per_cta; ++tt) {
        int tile = tile0 + tt;
        if (tile >= sb_topk) break;
        int sb = __ldg(row_sb + tile);
        if (sb < 0) {
            if (t < 64) row_sc[tile * 64 + t] = 0u;
            if (row_b8 && t < 8) row_b8[tile * 8 + t] = 0u;
            continue;
        }
        int cp0 = sb << 6;
        for (int i = t; i < 512; i += 256) {
            int r = i >> 3;
            int c16 = i & 7;
            int cp = cp0 + r;
            reinterpret_cast<uint4*>(s_k[r])[c16] = (cp < vis)
                ? __ldg(reinterpret_cast<const uint4*>(k_cache_fp8 + (size_t)cp * 144ULL) + c16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (t < 64) {
            int cp = cp0 + t;
            s_ks[t] = (cp < vis) ? __ldg(reinterpret_cast<const float*>(k_cache_fp8 + (size_t)cp * 144ULL + 128ULL)) : 0.0f;
        }
        __syncthreads();

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 32) {
            int ko0 = ks + tid * 4;
            int ko1 = ko0 + 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko1]);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko1]);
            dsa_mma_m16n8k32_e4m3_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
            dsa_mma_m16n8k32_e4m3_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
        }

        float w0 = s_ws[h_base + group_id];
        float w1 = s_ws[h_base + group_id + 8];
        float p0 = w0 * fmaxf(d00, 0.0f) + w1 * fmaxf(d02, 0.0f);
        float p1 = w0 * fmaxf(d01, 0.0f) + w1 * fmaxf(d03, 0.0f);
        float p2 = w0 * fmaxf(d10, 0.0f) + w1 * fmaxf(d12, 0.0f);
        float p3 = w0 * fmaxf(d11, 0.0f) + w1 * fmaxf(d13, 0.0f);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 16);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 16);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 8);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 8);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 4);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 4);

        if (group_id == 0) {
            s_part[wg][hg][tid * 2] = p0 * s_ks[k_base + tid * 2];
            s_part[wg][hg][tid * 2 + 1] = p1 * s_ks[k_base + tid * 2 + 1];
            s_part[wg][hg][8 + tid * 2] = p2 * s_ks[k_base + 8 + tid * 2];
            s_part[wg][hg][8 + tid * 2 + 1] = p3 * s_ks[k_base + 8 + tid * 2 + 1];
        }
        __syncthreads();
        if (t < 64) {
            int cp = cp0 + t;
            uint32_t sc16 = 0u;
            if (cp < vis) {
                int swg = t >> 4;
                int sk = t & 15;
                sc16 = dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]);
            }
            row_sc[tile * 64 + t] = (uint16_t)sc16;
            if (row_b8) {
                uint32_t mx = sc16;
                uint32_t o1 = __shfl_xor_sync(0xFFFFFFFFu, mx, 1);
                if (o1 > mx) mx = o1;
                uint32_t o2 = __shfl_xor_sync(0xFFFFFFFFu, mx, 2);
                if (o2 > mx) mx = o2;
                uint32_t o4 = __shfl_xor_sync(0xFFFFFFFFu, mx, 4);
                if (o4 > mx) mx = o4;
                if ((t & 7) == 0) row_b8[tile * 8 + (t >> 3)] = (uint16_t)mx;
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void idx_topk512_sb64_fine_k(
    const uint16_t* __restrict__ scores,
    const int32_t* __restrict__ sb_topk_ids,
    int* __restrict__ topk_out,
    int row_off,
    int start_pos_val,
    int max_ctx,
    int comp_ratio,
    int sb_topk,
    int topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int sl = start_pos_val + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    int* out = topk_out + (size_t)global_r * topk;
    int n_items = sb_topk * 64;
    const int32_t* row_sb = sb_topk_ids + (size_t)local_r * sb_topk;

    auto map_key = [&](int j) -> int {
        int sb = __ldg(row_sb + (j >> 6));
        if (sb < 0) return -1;
        int cp = (sb << 6) + (j & 63);
        return (cp < vis) ? cp : -1;
    };

    const uint16_t* row = scores + (size_t)local_r * n_items;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ int s_out[512];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    s_out[t] = -1;
    s_out[t + 256] = -1;
    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();

    int n8 = n_items >> 3;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (int i8 = t; i8 < n8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dsa_hist_add(s_hist, (w[j] >> 8) & 255u);
            dsa_hist_add(s_hist, (w[j] >> 24) & 255u);
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit_out = [&](int j) {
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
        if (pos < (uint32_t)topk) s_out[pos] = map_key(j);
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u);

    for (int i8 = t; i8 < n8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            uint32_t hi0 = u0 >> 8;
            if (hi0 > b1) emit_out(base + j * 2);
            else if (hi0 == b1) {
                uint32_t lo0 = u0 & 255u;
                dsa_hist_add(s_hist, lo0);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2) << 8) | lo0);
            }
            uint32_t u1 = w[j] >> 16;
            uint32_t hi1 = u1 >> 8;
            if (hi1 > b1) emit_out(base + j * 2 + 1);
            else if (hi1 == b1) {
                uint32_t lo1 = u1 & 255u;
                dsa_hist_add(s_hist, lo1);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2 + 1) << 8) | lo1);
            }
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)topk) {
        if (use_cand) {
            uint32_t nc = s_cand_cnt;
            for (uint32_t i = (uint32_t)t; i < nc; i += 256u) {
                uint32_t pk = s_cand[i];
                if ((pk & 255u) > b2) emit_out((int)(pk >> 8));
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (uint32_t i = (uint32_t)t; i < nc; i += 256u) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    uint32_t pk = s_cand[i];
                    if ((pk & 255u) == b2) emit_out((int)(pk >> 8));
                }
            }
        } else {
            for (int i8 = t; i8 < n8; i8 += 256) {
                uint4 v = __ldg(row8 + i8);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                int base = i8 << 3;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t u0 = w[j] & 0xffffu;
                    if ((u0 >> 8) == b1 && u0 > p16) emit_out(base + j * 2);
                    uint32_t u1 = w[j] >> 16;
                    if ((u1 >> 8) == b1 && u1 > p16) emit_out(base + j * 2 + 1);
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (int i = t; i < n_items; i += 256) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    if (__ldg(row + i) == p16) emit_out(i);
                }
            }
        }
    }
    __syncthreads();
    dsa_bitonic_sort_u32_512(s_out, t);
    if (t < topk) out[t] = s_out[t];
    if (t + 256 < topk) out[t + 256] = s_out[t + 256];
}

__global__ __launch_bounds__(256)
void idx_cand_pool_sb64_k(
    const uint16_t* __restrict__ blk8_max,
    const int32_t* __restrict__ sb_topk_ids,
    int* __restrict__ cand_blks_out,
    int row_off,
    int sb_topk,
    int cand_topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int n_b8 = sb_topk * 8;
    const uint16_t* row = blk8_max + (size_t)local_r * n_b8;
    const int32_t* row_sb = sb_topk_ids + (size_t)local_r * sb_topk;
    int* out = cand_blks_out + (size_t)global_r * cand_topk;

    auto map_b8 = [&](int j) -> int {
        int sb = __ldg(row_sb + (j >> 3));
        return (sb >= 0) ? ((sb << 3) | (j & 7)) : -1;
    };

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();
    for (int i = t; i < n_b8; i += 256) {
        dsa_hist_add(s_hist, (uint32_t)__ldg(row + i) >> 8);
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)cand_topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit_out = [&](int j) {
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
        if (pos < (uint32_t)cand_topk) out[pos] = map_b8(j);
    };

    s_hist[t] = 0u;
    __syncthreads();
    for (int i = t; i < n_b8; i += 256) {
        uint32_t u = __ldg(row + i);
        uint32_t hi = u >> 8;
        if (hi > b1) emit_out(i);
        else if (hi == b1) dsa_hist_add(s_hist, u & 255u);
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)cand_topk) {
        for (int i = t; i < n_b8; i += 256) {
            uint32_t u = __ldg(row + i);
            if ((u >> 8) == b1 && u > p16) emit_out(i);
        }
        __syncthreads();
        if (s_gt_cnt < (uint32_t)cand_topk) {
            for (int i = t; i < n_b8; i += 256) {
                if (s_gt_cnt >= (uint32_t)cand_topk) break;
                if (__ldg(row + i) == p16) emit_out(i);
            }
        }
    }
    __syncthreads();
    for (int i = (int)s_gt_cnt + t; i < cand_topk; i += 256) {
        out[i] = -1;
    }
}

void rad_cuda_idx_score_topk512_range_f16(
    const half* q_idx,
    const half* k_cache,
    const float* w_idx,
    float* scores_scratch,
    int* topk_out,
    int* cand_blks,
    int cand_mode,
    int cand_topk,
    int row_begin,
    int row_count,
    int start_pos,
    const int* d_start_pos,
    int max_ctx,
    int comp_ratio,
    int n_comp_grid,
    int score_stride,
    int topk,
    cudaStream_t stream
) {
    if (row_count <= 0) return;
    int row_blk = 128;
    uint16_t* scores_u16 = reinterpret_cast<uint16_t*>(scores_scratch);
    const uint8_t* k_cache_fp8 = reinterpret_cast<const uint8_t*>(k_cache);
    DsaWs& ws = get_dsa_ws();
    if (cand_mode == 2 && cand_blks != nullptr && cand_topk > 0) {
        int total_tiles = (cand_topk * 8) >> 6;
        int tpc = 8;
        int n_ctas_x = (total_tiles + tpc - 1) / tpc;
        for (int off = 0; off < row_count; off += row_blk) {
            int nr = row_count - off;
            if (nr > row_blk) nr = row_blk;
            int r0 = row_begin + off;
            idx_quant_q_fp8_k<<<nr, 256, 0, stream>>>(q_idx, w_idx, ws.q_fp8, ws.q_ws, r0, nr);
            dim3 sgrid(n_ctas_x, nr);
            idx_score_cand_fp8_k<<<sgrid, 256, 0, stream>>>(
                ws.q_fp8, ws.q_ws, k_cache_fp8, cand_blks, scores_u16, r0, nr, start_pos, d_start_pos, max_ctx, comp_ratio, cand_topk, tpc
            );
            idx_topk512_cand_k<<<nr, 256, 0, stream>>>(
                scores_u16, cand_blks, topk_out, r0, start_pos, d_start_pos, max_ctx, comp_ratio, cand_topk, topk
            );
        }
        return;
    }
    static int sb64_min_vis = -1;
    if (sb64_min_vis < 0) {
        const char* en = getenv("RAD_DSA_SB64");
        if (en && en[0] == '0' && en[1] == '\0') {
            sb64_min_vis = 1 << 30;
        } else {
            const char* mv = getenv("RAD_DSA_SB64_MIN_VIS");
            sb64_min_vis = (mv && mv[0]) ? atoi(mv) : 98304;
            if (sb64_min_vis < 32768) sb64_min_vis = 32768;
        }
    }
    int n_sb_total = (n_comp_grid + 63) >> 6;
    if (d_start_pos == nullptr
        && row_count >= 64
        && n_comp_grid >= sb64_min_vis
        && n_sb_total > 512
        && n_sb_total <= 16384
        && topk <= 512
        && ws.sb_scores != nullptr
        && ws.sb_topk_ids != nullptr
        && (cand_mode == 0 || (cand_mode == 1 && cand_blks != nullptr && cand_topk > 0 && cand_topk <= 4096 && ws.sb_blk8_max != nullptr))) {
        uint8_t* sb_k = ws.get_sb_k((size_t)n_sb_total, stream);
        if (sb_k != nullptr) {
            int sb_topk = 512;
            int sb_stride = (n_sb_total + 63) & ~63;
            idx_build_sb64_all_k<<<n_sb_total, 128, 0, stream>>>(k_cache_fp8, sb_k, n_comp_grid);
            int sb_tiles = sb_stride >> 6;
            int rpc_sb = (sb_tiles >= 64) ? 128 : 32;
            int tpc_fine = 8;
            int n_fine_x = (sb_topk + tpc_fine - 1) / tpc_fine;
            for (int off = 0; off < row_count; off += row_blk) {
                int nr = row_count - off;
                if (nr > row_blk) nr = row_blk;
                int r0 = row_begin + off;
                idx_quant_q_fp8_k<<<nr, 256, 0, stream>>>(q_idx, w_idx, ws.q_fp8, ws.q_ws, r0, nr);
                int rpc = (nr < rpc_sb) ? nr : rpc_sb;
                dim3 cgrid(sb_tiles, (nr + rpc - 1) / rpc);
                idx_score_sb64_coarse_k<<<cgrid, 256, 0, stream>>>(
                    ws.q_fp8, ws.q_ws, sb_k, ws.sb_scores, r0, nr, rpc, start_pos, max_ctx, comp_ratio, n_sb_total, sb_stride
                );
                idx_topk_sb64_k<<<nr, 256, 0, stream>>>(
                    ws.sb_scores, ws.sb_topk_ids, r0, start_pos, max_ctx, comp_ratio, sb_stride, sb_topk
                );
                dim3 fgrid(n_fine_x, nr);
                idx_score_sb64_fine_k<<<fgrid, 256, 0, stream>>>(
                    ws.q_fp8, ws.q_ws, k_cache_fp8, ws.sb_topk_ids, scores_u16,
                    (cand_mode == 1) ? ws.sb_blk8_max : nullptr,
                    r0, nr, start_pos, max_ctx, comp_ratio, sb_topk, tpc_fine
                );
                idx_topk512_sb64_fine_k<<<nr, 256, 0, stream>>>(
                    scores_u16, ws.sb_topk_ids, topk_out, r0, start_pos, max_ctx, comp_ratio, sb_topk, topk
                );
                if (cand_mode == 1) {
                    idx_cand_pool_sb64_k<<<nr, 256, 0, stream>>>(
                        ws.sb_blk8_max, ws.sb_topk_ids, cand_blks, r0, sb_topk, cand_topk
                    );
                }
            }
            return;
        }
    }
    bool use_256 = (d_start_pos == nullptr) && (n_comp_grid >= 12288 || (n_comp_grid >= 4096 && row_count > 32));
    bool use_persist = !use_256 && ((d_start_pos != nullptr) || (row_count <= 32));
    int c_blks = (n_comp_grid + 63) / 64;
    if (c_blks < 1) c_blks = 1;
    int rows_per_cta = (c_blks >= 96) ? 128 : ((c_blks >= 24) ? 32 : 8);
    int c_blks_256 = (n_comp_grid + 255) / 256;
    if (c_blks_256 < 1) c_blks_256 = 1;
    int rpc_256 = (c_blks_256 >= 96) ? 128 : ((c_blks_256 >= 24) ? 32 : 8);
    for (int off = 0; off < row_count; off += row_blk) {
        int nr = row_count - off;
        if (nr > row_blk) nr = row_blk;
        int r0 = row_begin + off;
        idx_quant_q_fp8_k<<<nr, 256, 0, stream>>>(q_idx, w_idx, ws.q_fp8, ws.q_ws, r0, nr);
        if (use_256) {
            int rpc = (nr < rpc_256) ? nr : rpc_256;
            dim3 sgrid(c_blks_256, (nr + rpc - 1) / rpc);
            idx_score_mma_fp8_256_k<<<sgrid, 256, 0, stream>>>(
                ws.q_fp8, ws.q_ws, k_cache_fp8, scores_u16, r0, nr, rpc, start_pos, d_start_pos, max_ctx, comp_ratio, score_stride
            );
        } else if (use_persist) {
            idx_score_mma_fp8_persist_k<<<96, 256, 0, stream>>>(
                ws.q_fp8, ws.q_ws, k_cache_fp8, scores_u16, r0, nr, start_pos, d_start_pos, max_ctx, comp_ratio, score_stride
            );
        } else {
            int rpc = (nr < rows_per_cta) ? nr : rows_per_cta;
            dim3 sgrid(c_blks, (nr + rpc - 1) / rpc);
            idx_score_mma_fp8_k<<<sgrid, 256, 0, stream>>>(
                ws.q_fp8, ws.q_ws, k_cache_fp8, scores_u16, r0, nr, rpc, start_pos, d_start_pos, max_ctx, comp_ratio, score_stride
            );
        }
        if (nr <= 16 && topk <= 512) {
            int P = 48 / nr;
            if (P < 1) P = 1;
            if (P > 48) P = 48;
            idx_topk512_stage1_k<<<dim3(P, nr), 256, 0, stream>>>(
                scores_u16, ws.p_sc, ws.p_idx, topk_out, r0, start_pos, d_start_pos, max_ctx, comp_ratio, score_stride, topk
            );
            idx_topk512_stage2_k<<<nr, 256, 0, stream>>>(
                ws.p_sc, ws.p_idx, topk_out, r0, start_pos, d_start_pos, max_ctx, comp_ratio, P, topk
            );
        } else {
            idx_topk512_k<<<nr, 256, 0, stream>>>(
                scores_u16, topk_out, r0, start_pos, d_start_pos, max_ctx, comp_ratio, score_stride, topk
            );
        }
        if (cand_mode == 1 && cand_blks != nullptr && cand_topk > 0) {
            idx_cand_pool_topk2048_k<<<nr, 256, 0, stream>>>(
                scores_u16, cand_blks, r0, start_pos, d_start_pos, max_ctx, comp_ratio, score_stride, cand_topk
            );
        }
    }
}

void rad_cuda_idx_score_topk512_f16(
    const half* q_idx,
    const half* k_cache,
    const float* w_idx,
    float* scores_scratch,
    int* topk_out,
    int M,
    int start_pos,
    const int* d_start_pos,
    int max_ctx,
    int comp_ratio,
    int n_comp_grid,
    int score_stride,
    int topk,
    cudaStream_t stream
) {
    rad_cuda_idx_score_topk512_range_f16(
        q_idx, k_cache, w_idx, scores_scratch, topk_out, nullptr, 0, 0, 0, M,
        start_pos, d_start_pos, max_ctx, comp_ratio, n_comp_grid, score_stride, topk, stream
    );
}

void rad_cuda_mqa_attn_sink_sparse_f16(
    const half* q,
    const half* k_cache,
    const half* comp_kv,
    const int* topk_idx,
    const float* attn_sink,
    half* out,
    float* split_scratch,
    int M,
    int n_heads,
    int start_pos,
    const int* d_start_pos,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int topk,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_orig,
    cudaStream_t stream
) {
    int base_ctas = (n_heads / 16) * M;
    if (rope_dim >= 0 && split_scratch && M <= 16 && base_ctas < 48) {
        int n_splits = (48 + base_ctas - 1) / base_ctas;
        if (n_splits > 24) n_splits = 24;
        if (n_splits > 1) {
            size_t o_elems = (size_t)M * n_heads * n_splits * 512;
            float* partial_ml = split_scratch + o_elems;
            mqa_flash_mma16_sparse_splitkv_f16_k<<<dim3(n_heads / 16, M, n_splits), 256, 0, stream>>>(
                q, k_cache, comp_kv, topk_idx, attn_sink, split_scratch, partial_ml,
                n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, topk, scale, n_splits
            );
            dsa_splitkv_reduce_f16_k<<<dim3(n_heads, M), 256, 0, stream>>>(
                split_scratch, partial_ml, out, n_heads, n_splits, start_pos, d_start_pos, rope_dim, rope_theta, rope_orig
            );
            return;
        }
    }
    if ((n_heads % 64) == 0 && (n_heads / 64) * M >= 24 && dsa_ensure_smem_attr<0>(mqa_flash_mma_sparse_f16_k<4, false>, 16384)) {
        mqa_flash_mma_sparse_f16_k<4, false><<<dim3(n_heads / 64, M), 512, 16384, stream>>>(
            q, k_cache, comp_kv, topk_idx, attn_sink, out, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, topk, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    if ((n_heads % 32) == 0) {
        mqa_flash_mma_sparse_f16_k<2, false><<<dim3(n_heads / 32, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, topk_idx, attn_sink, out, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, topk, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    mqa_flash_mma_sparse_f16_k<1, false><<<dim3(n_heads / 16, M), 256, 0, stream>>>(
        q, k_cache, comp_kv, topk_idx, attn_sink, out, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, topk, scale, rope_dim, rope_theta, rope_orig
    );
}

void rad_cuda_mqa_attn_sink_sparse_fp8_woa_f16(
    const half* q,
    const half* k_cache,
    const half* comp_kv,
    const int* topk_idx,
    const float* attn_sink,
    void* out_fp8_and_sc,
    int M,
    int n_heads,
    int start_pos,
    const int* d_start_pos,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int topk,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_orig,
    cudaStream_t stream
) {
    if ((n_heads % 64) == 0 && (n_heads / 64) * M >= 24 && dsa_ensure_smem_attr<1>(mqa_flash_mma_sparse_f16_k<4, true>, 16384)) {
        mqa_flash_mma_sparse_f16_k<4, true><<<dim3(n_heads / 64, M), 512, 16384, stream>>>(
            q, k_cache, comp_kv, topk_idx, attn_sink, reinterpret_cast<half*>(out_fp8_and_sc),
            n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, topk, scale, rope_dim, rope_theta, rope_orig
        );
    } else if ((n_heads % 32) == 0) {
        mqa_flash_mma_sparse_f16_k<2, true><<<dim3(n_heads / 32, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, topk_idx, attn_sink, reinterpret_cast<half*>(out_fp8_and_sc),
            n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, topk, scale, rope_dim, rope_theta, rope_orig
        );
    } else {
        mqa_flash_mma_sparse_f16_k<1, true><<<dim3(n_heads / 16, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, topk_idx, attn_sink, reinterpret_cast<half*>(out_fp8_and_sc),
            n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, topk, scale, rope_dim, rope_theta, rope_orig
        );
    }
    int m_pad = (M + 127) & ~127;
    if (m_pad > M) {
        int G = n_heads >> 3;
        uint8_t* sc_base = reinterpret_cast<uint8_t*>(out_fp8_and_sc) + (size_t)M * n_heads * 512ULL;
        size_t tot = (size_t)G * (m_pad - M) * 128ULL;
        dsa_pad_mxfp8_scales_127_k<<<(int)((tot + 255) / 256), 256, 0, stream>>>(sc_base, G, M, m_pad, 128);
    }
}

}

__global__ void kv_norm_rope_scatter_f16_k(
    const half* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ k_cache,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int head_dim,
    int rope_dim,
    float theta,
    int orig_len,
    float eps
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    const half* xr = kv_in + (size_t)mr * head_dim;
    int d2 = head_dim >> 1;
    const half2* x2 = reinterpret_cast<const half2*>(xr);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(norm_w);
    float ss = 0.0f;
    for (int i = t; i < d2; i += blockDim.x) {
        float2 v = __half22float2(x2[i]);
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    __shared__ float sm[32];
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) sm[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = sm[0];
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int pos = start_pos + mr;
    int slot = pos % max_ctx;
    half2* dst2 = reinterpret_cast<half2*>(k_cache + (size_t)slot * head_dim);
    int rope_off2 = (head_dim - rope_dim) >> 1;
    for (int i = t; i < d2; i += blockDim.x) {
        float2 xv = __half22float2(x2[i]);
        float2 wv = __bfloat1622float2(__ldg(w2 + i));
        float a = xv.x * inv * wv.x;
        float b = xv.y * inv * wv.y;
        if (i >= rope_off2) {
            int ri = i - rope_off2;
            float ang = dsa_yarn_angle(pos, ri, rope_dim, theta, orig_len);
            float sn, cs;
            sincosf(ang, &sn, &cs);
            float ra = a * cs - b * sn;
            float rb = a * sn + b * cs;
            a = ra;
            b = rb;
        }
        dst2[i] = __float22half2_rn(make_float2(a, b));
    }
}

extern "C" void rad_cuda_kv_norm_rope_scatter_f16(
    const half* kv_in,
    const __nv_bfloat16* norm_w,
    half* k_cache,
    int M,
    int start_pos,
    const int* d_start_pos,
    int max_ctx,
    int head_dim,
    int rope_dim,
    float theta,
    int orig_len,
    float eps,
    cudaStream_t stream
) {
    kv_norm_rope_scatter_f16_k<<<M, 256, 0, stream>>>(
        kv_in, norm_w, k_cache, start_pos, d_start_pos, max_ctx, head_dim, rope_dim, theta, orig_len, eps
    );
}

__global__ void rope_yarn_multi_f16_k(
    half* __restrict__ q,
    half* __restrict__ k,
    int M,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    const int* __restrict__ d_pos,
    float theta,
    int orig_len,
    float sign
) {
    int warp = threadIdx.x >> 5;
    int i = threadIdx.x & 31;
    int mr = blockIdx.x;
    int half_r = rope_dim >> 1;
    if (mr >= M || i >= half_r) return;
    int pos = d_pos[mr];
    float ang = dsa_yarn_angle(pos, i, rope_dim, theta, orig_len);
    float sn, cs;
    sincosf(ang, &sn, &cs);
    sn *= sign;
    int rope_off = head_dim - rope_dim;
    for (int h = warp; h < n_q_heads; h += 8) {
        half2* p2 = reinterpret_cast<half2*>(q + ((size_t)mr * n_q_heads + h) * head_dim + rope_off);
        float2 xv = __half22float2(p2[i]);
        p2[i] = __float22half2_rn(make_float2(xv.x * cs - xv.y * sn, xv.x * sn + xv.y * cs));
    }
    if (warp < n_kv_heads) {
        half2* p2 = reinterpret_cast<half2*>(k + ((size_t)mr * n_kv_heads + warp) * head_dim + rope_off);
        float2 xv = __half22float2(p2[i]);
        p2[i] = __float22half2_rn(make_float2(xv.x * cs - xv.y * sn, xv.x * sn + xv.y * cs));
    }
}

__global__ void kv_scatter_multi_f16_k(
    const half* __restrict__ k_in,
    half* __restrict__ k_cache,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos,
    int slot_ctx,
    int raw_ring,
    int head_dim
) {
    int mr = blockIdx.y;
    int d8 = head_dim >> 3;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d8) return;
    int base = d_slot_base[mr];
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    int slot = raw_base + (d_pos[mr] % raw_ring);
    const uint4* src = reinterpret_cast<const uint4*>(k_in + (size_t)mr * head_dim);
    uint4* dst = reinterpret_cast<uint4*>(k_cache + (size_t)slot * head_dim);
    dst[i] = src[i];
}

__global__ void kv_norm_rope_scatter_multi_f16_k(
    const half* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ k_cache,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos,
    int slot_ctx,
    int raw_ring,
    int head_dim,
    int rope_dim,
    float theta,
    int orig_len,
    float eps
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    int d2 = head_dim >> 1;
    const half2* x2 = reinterpret_cast<const half2*>(kv_in + (size_t)mr * head_dim);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(norm_w);
    float ss = 0.0f;
    for (int i = t; i < d2; i += blockDim.x) {
        float2 v = __half22float2(x2[i]);
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
    }
    __shared__ float sm[32];
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) sm[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = sm[0];
    int pos = d_pos[mr];
    int base = d_slot_base[mr];
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    int slot = raw_base + (pos % raw_ring);
    half2* dst2 = reinterpret_cast<half2*>(k_cache + (size_t)slot * head_dim);
    int rope_off2 = (head_dim - rope_dim) >> 1;
    for (int i = t; i < d2; i += blockDim.x) {
        float2 xv = __half22float2(x2[i]);
        float2 wv = __bfloat1622float2(__ldg(w2 + i));
        float a = xv.x * inv * wv.x;
        float b = xv.y * inv * wv.y;
        if (i >= rope_off2) {
            int ri = i - rope_off2;
            float ang = dsa_yarn_angle(pos, ri, rope_dim, theta, orig_len);
            float sn, cs;
            sincosf(ang, &sn, &cs);
            float ra = a * cs - b * sn;
            float rb = a * sn + b * cs;
            a = ra;
            b = rb;
        }
        dst2[i] = __float22half2_rn(make_float2(a, b));
    }
}

__global__ void csa2_compress_pair_multi_f16_k(
    const half* __restrict__ raw_kv,
    const half* __restrict__ raw_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ comp_out,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos,
    int slot_ctx,
    int raw_ring,
    int head_dim,
    int rope_dim,
    float theta,
    int orig_len,
    float eps
) {
    int mr = blockIdx.x;
    int pos = d_pos[mr];
    if ((pos & 1) == 0) return;
    int c_local = pos >> 1;
    int base = d_slot_base[mr];
    int c_global = (base >> 1) + c_local;
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    int r0 = raw_base + ((2 * c_local) % raw_ring);
    int r1 = raw_base + ((2 * c_local + 1) % raw_ring);
    int t = threadIdx.x;
    const half* k0 = raw_kv + (size_t)r0 * head_dim;
    const half* k1 = raw_kv + (size_t)r1 * head_dim;
    const half* g0 = raw_gate + (size_t)r0 * head_dim;
    const half* g1 = raw_gate + (size_t)r1 * head_dim;
    __shared__ float s_v[512];
    __shared__ float sm[32];
    float ss = 0.0f;
    for (int i = t; i < head_dim; i += blockDim.x) {
        float sc0 = __half2float(g0[i]);
        float sc1 = __half2float(g1[i]);
        float mx = fmaxf(sc0, sc1);
        float e0 = exp2f((sc0 - mx) * 1.44269504f);
        float e1 = exp2f((sc1 - mx) * 1.44269504f);
        float w0 = e0 / (e0 + e1);
        float v = w0 * __half2float(k0[i]) + (1.0f - w0) * __half2float(k1[i]);
        s_v[i] = v;
        ss += v * v;
    }
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) sm[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = t; i < head_dim; i += blockDim.x) {
        s_v[i] = s_v[i] * inv * __bfloat162float(norm_w[i]);
    }
    __syncthreads();
    int rope_off = head_dim - rope_dim;
    int half_r = rope_dim >> 1;
    if (t < half_r) {
        float ang = dsa_yarn_angle(2 * c_local, t, rope_dim, theta, orig_len);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float x0 = s_v[rope_off + 2 * t];
        float x1 = s_v[rope_off + 2 * t + 1];
        s_v[rope_off + 2 * t] = x0 * cs - x1 * sn;
        s_v[rope_off + 2 * t + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    half* dst = comp_out + (size_t)c_global * head_dim;
    for (int i = t; i < head_dim; i += blockDim.x) {
        dst[i] = __float2half(s_v[i]);
    }
}

extern "C" void rad_cuda_rope_yarn_multi_f16(
    half* q, half* k, int M, int n_q_heads, int n_kv_heads, int head_dim, int rope_dim,
    const int* d_pos, float theta, int orig_len, float sign, cudaStream_t stream
) {
    rope_yarn_multi_f16_k<<<M, 256, 0, stream>>>(
        q, k, M, n_q_heads, n_kv_heads, head_dim, rope_dim, d_pos, theta, orig_len, sign
    );
}

extern "C" void rad_cuda_kv_scatter_multi_f16(
    const half* k_in, half* k_cache, int M, const int* d_slot_base, const int* d_pos,
    int slot_ctx, int raw_ring, int head_dim, cudaStream_t stream
) {
    int d8 = head_dim >> 3;
    int threads = (d8 < 64) ? 32 : ((d8 < 128) ? 64 : 128);
    dim3 grid((d8 + threads - 1) / threads, M);
    kv_scatter_multi_f16_k<<<grid, threads, 0, stream>>>(k_in, k_cache, d_slot_base, d_pos, slot_ctx, raw_ring, head_dim);
}

extern "C" void rad_cuda_kv_norm_rope_scatter_multi_f16(
    const half* kv_in, const __nv_bfloat16* norm_w, half* k_cache,
    int M, const int* d_slot_base, const int* d_pos, int slot_ctx, int raw_ring, int head_dim, int rope_dim,
    float theta, int orig_len, float eps, cudaStream_t stream
) {
    kv_norm_rope_scatter_multi_f16_k<<<M, 256, 0, stream>>>(
        kv_in, norm_w, k_cache, d_slot_base, d_pos, slot_ctx, raw_ring, head_dim, rope_dim, theta, orig_len, eps
    );
}

extern "C" void rad_cuda_csa2_compress_pair_multi_f16(
    const half* raw_kv, const half* raw_gate, const __nv_bfloat16* norm_w, half* comp_out,
    int M, const int* d_slot_base, const int* d_pos, int slot_ctx, int raw_ring, int head_dim, int rope_dim,
    float theta, int orig_len, float eps, cudaStream_t stream
) {
    csa2_compress_pair_multi_f16_k<<<M, 256, 0, stream>>>(
        raw_kv, raw_gate, norm_w, comp_out, d_slot_base, d_pos, slot_ctx, raw_ring, head_dim, rope_dim, theta, orig_len, eps
    );
}

__global__ void gather_rows_f16_k(
    const half* __restrict__ src,
    half* __restrict__ dst,
    const int* __restrict__ d_idx,
    int dim
) {
    int r = blockIdx.y;
    int d8 = dim >> 3;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d8) return;
    int src_row = d_idx[r];
    const uint4* sp = reinterpret_cast<const uint4*>(src + (size_t)src_row * dim);
    uint4* dp = reinterpret_cast<uint4*>(dst + (size_t)r * dim);
    dp[i] = sp[i];
}

extern "C" void rad_cuda_gather_rows_f16(
    const half* src, half* dst, const int* d_idx, int n_rows, int dim, cudaStream_t stream
) {
    int d8 = dim >> 3;
    dim3 grid((d8 + 255) / 256, n_rows);
    gather_rows_f16_k<<<grid, 256, 0, stream>>>(src, dst, d_idx, dim);
}

__global__ __launch_bounds__(256)
void markov_argmax_multi_stage1_f16_k(
    const half* __restrict__ logits,
    const half* __restrict__ markov_head,
    const __nv_bfloat16* __restrict__ markov_embed,
    const int* __restrict__ d_prev_toks,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    int n_users,
    int blk,
    int step_j,
    int vocab_local,
    int rank,
    int n_blks
) {
    int u0 = blockIdx.y * 8;
    int nu = n_users - u0;
    if (nu > 8) nu = 8;
    int tid = threadIdx.x;
    __shared__ alignas(16) float s_emb[8][256];
    for (int k = 0; k < nu; ++k) {
        int prev_tok = d_prev_toks[u0 + k];
        for (int i = tid; i < rank; i += 256) {
            s_emb[k][i] = __bfloat162float(markov_embed[(size_t)prev_tok * rank + i]);
        }
    }
    __syncthreads();
    float best_v[8];
    int best_i[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { best_v[k] = -1e30f; best_i[k] = 0; }
    if ((rank & 7) == 0) {
        int sub_id = tid >> 3;
        int lane8 = tid & 7;
        int r8 = rank >> 3;
        for (int v = blockIdx.x * 32 + sub_id; v < vocab_local; v += gridDim.x * 32) {
            const uint4* mh8 = reinterpret_cast<const uint4*>(markov_head + (size_t)v * rank);
            float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int i8 = lane8; i8 < r8; i8 += 8) {
                uint4 wq = __ldg(mh8 + i8);
                float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wq.x));
                float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wq.y));
                float2 w45 = __half22float2(*reinterpret_cast<const half2*>(&wq.z));
                float2 w67 = __half22float2(*reinterpret_cast<const half2*>(&wq.w));
                for (int k = 0; k < nu; ++k) {
                    const float4* e4 = reinterpret_cast<const float4*>(s_emb[k]);
                    float4 e0 = e4[i8 * 2];
                    float4 e1 = e4[i8 * 2 + 1];
                    dot[k] = fmaf(w01.x, e0.x, fmaf(w01.y, e0.y, fmaf(w23.x, e0.z, fmaf(w23.y, e0.w, dot[k]))));
                    dot[k] = fmaf(w45.x, e1.x, fmaf(w45.y, e1.y, fmaf(w67.x, e1.z, fmaf(w67.y, e1.w, dot[k]))));
                }
            }
            for (int k = 0; k < nu; ++k) {
                float d = dot[k];
                d += __shfl_xor_sync(0xFFFFFFFFu, d, 4);
                d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
                d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
                if (lane8 == 0) {
                    const half* lr = logits + ((size_t)(u0 + k) * blk + step_j) * vocab_local;
                    float val = __half2float(__ldg(lr + v)) + d;
                    if (val > best_v[k] || (val == best_v[k] && v < best_i[k])) { best_v[k] = val; best_i[k] = v; }
                }
            }
        }
    } else {
        int r2 = rank >> 1;
        for (int v = blockIdx.x * 256 + tid; v < vocab_local; v += gridDim.x * 256) {
            const half2* mh2 = reinterpret_cast<const half2*>(markov_head + (size_t)v * rank);
            float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < r2; ++i) {
                float2 wv = __half22float2(__ldg(mh2 + i));
                for (int k = 0; k < nu; ++k) {
                    dot[k] = fmaf(wv.x, s_emb[k][2 * i], fmaf(wv.y, s_emb[k][2 * i + 1], dot[k]));
                }
            }
            for (int k = 0; k < nu; ++k) {
                const half* lr = logits + ((size_t)(u0 + k) * blk + step_j) * vocab_local;
                float val = __half2float(__ldg(lr + v)) + dot[k];
                if (val > best_v[k] || (val == best_v[k] && v < best_i[k])) { best_v[k] = val; best_i[k] = v; }
            }
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int k = 0; k < nu; ++k) {
        float bv = best_v[k];
        int bi = best_i[k];
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float gm = (lane < 8) ? sv[lane] : -1e30f;
            int gi = (lane < 8) ? si[lane] : 0;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
                if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
            }
            if (lane == 0) {
                blk_vals[(size_t)(u0 + k) * n_blks + blockIdx.x] = gm;
                blk_ids[(size_t)(u0 + k) * n_blks + blockIdx.x] = gi;
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void markov_argmax_multi_stage2_k(
    const float* __restrict__ blk_vals,
    const int* __restrict__ blk_ids,
    float* __restrict__ out_vals,
    int* __restrict__ out_ids,
    int n_blks
) {
    int u = blockIdx.x;
    int tid = threadIdx.x;
    float bv = (tid < n_blks) ? blk_vals[(size_t)u * n_blks + tid] : -1e30f;
    int bi = (tid < n_blks) ? blk_ids[(size_t)u * n_blks + tid] : 0;
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m); int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float gm = (lane < 8) ? sv[lane] : -1e30f; int gi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, m); int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
            if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
        }
        if (lane == 0) { out_vals[u] = gm; out_ids[u] = gi; }
    }
}

__global__ __launch_bounds__(256)
void markov_argmax_multi_i8_stage1_f16_k(
    const half* __restrict__ logits,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const __nv_bfloat16* __restrict__ markov_embed,
    const int* __restrict__ d_prev_toks,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    int n_users,
    int blk,
    int step_j,
    int vocab_local,
    int rank,
    int n_blks
) {
    int u0 = blockIdx.y * 8;
    int nu = n_users - u0;
    if (nu > 8) nu = 8;
    int tid = threadIdx.x;
    __shared__ alignas(16) float s_emb[8][256];
    for (int k = 0; k < nu; ++k) {
        int prev_tok = d_prev_toks[u0 + k];
        for (int i = tid; i < rank; i += 256) {
            s_emb[k][i] = __bfloat162float(markov_embed[(size_t)prev_tok * rank + i]);
        }
    }
    __syncthreads();
    float best_v[8];
    int best_i[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { best_v[k] = -1e30f; best_i[k] = 0; }
    int sub_id = tid >> 3;
    int lane8 = tid & 7;
    int r8 = rank >> 3;
    for (int v = blockIdx.x * 32 + sub_id; v < vocab_local; v += gridDim.x * 32) {
        const uint2* mh8 = reinterpret_cast<const uint2*>(markov_head_i8 + (size_t)v * rank);
        float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i8 = lane8; i8 < r8; i8 += 8) {
            uint2 wq = __ldg(mh8 + i8);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wq);
            for (int k = 0; k < nu; ++k) {
                const float4* e4 = reinterpret_cast<const float4*>(s_emb[k]);
                float4 e0 = e4[i8 * 2];
                float4 e1 = e4[i8 * 2 + 1];
                dot[k] = fmaf((float)wb[0], e0.x, fmaf((float)wb[1], e0.y, fmaf((float)wb[2], e0.z, fmaf((float)wb[3], e0.w, dot[k]))));
                dot[k] = fmaf((float)wb[4], e1.x, fmaf((float)wb[5], e1.y, fmaf((float)wb[6], e1.z, fmaf((float)wb[7], e1.w, dot[k]))));
            }
        }
        float sc = __half2float(__ldg(markov_scale + v));
        for (int k = 0; k < nu; ++k) {
            float d = dot[k];
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 4);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            if (lane8 == 0) {
                const half* lr = logits + ((size_t)(u0 + k) * blk + step_j) * vocab_local;
                float val = __half2float(__ldg(lr + v)) + d * sc;
                if (val > best_v[k] || (val == best_v[k] && v < best_i[k])) { best_v[k] = val; best_i[k] = v; }
            }
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int k = 0; k < nu; ++k) {
        float bv = best_v[k];
        int bi = best_i[k];
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float gm = (lane < 8) ? sv[lane] : -1e30f;
            int gi = (lane < 8) ? si[lane] : 0;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
                if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
            }
            if (lane == 0) {
                blk_vals[(size_t)(u0 + k) * n_blks + blockIdx.x] = gm;
                blk_ids[(size_t)(u0 + k) * n_blks + blockIdx.x] = gi;
            }
        }
        __syncthreads();
    }
}

extern "C" void rad_cuda_markov_argmax_multi_f16(
    const half* logits, const half* markov_head, const __nv_bfloat16* markov_embed,
    const int* d_prev_toks, float* blk_vals, int* blk_ids, float* out_vals, int* out_ids,
    int n_users, int blk, int step_j, int vocab_local, int rank, cudaStream_t stream
) {
    int n_blks = (vocab_local + 255) / 256;
    if (n_blks > 256) n_blks = 256;
    if (n_blks < 1) n_blks = 1;
    int u_blks = (n_users + 7) / 8;
    markov_argmax_multi_stage1_f16_k<<<dim3(n_blks, u_blks), 256, 0, stream>>>(logits, markov_head, markov_embed, d_prev_toks, blk_vals, blk_ids, n_users, blk, step_j, vocab_local, rank, n_blks);
    markov_argmax_multi_stage2_k<<<n_users, 256, 0, stream>>>(blk_vals, blk_ids, out_vals, out_ids, n_blks);
}

__device__ __forceinline__ float dsa_hfd_rad_sign(uint64_t salt, uint32_t idx) {
    uint64_t z = salt ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float dsa_hfd_key16_lane(const __nv_bfloat16* __restrict__ me_row, int lane16) {
    float a = 0.0f;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        uint32_t d = (uint32_t)(lane16 + (t << 4));
        a = fmaf(dsa_hfd_rad_sign(0x9E3779B97F4A7C15ULL, d), __bfloat162float(__ldg(me_row + d)), a);
    }
    #pragma unroll
    for (int st = 1; st < 16; st <<= 1) {
        float p = __shfl_xor_sync(0x0000FFFFu, a, st);
        a = (lane16 & st) ? (p - a) : (a + p);
    }
    float sq = a * a;
    #pragma unroll
    for (int st = 1; st < 16; st <<= 1) sq += __shfl_xor_sync(0x0000FFFFu, sq, st);
    return (sq > 1e-12f) ? (a * rsqrtf(sq)) : 0.25f;
}

__global__ __launch_bounds__(256)
void markov_argmax_multi_hfd_sp_i8_stage1_f16_k(
    const half* __restrict__ logits,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const __nv_bfloat16* __restrict__ markov_embed,
    const int* __restrict__ d_prev_toks,
    const __nv_bfloat16* __restrict__ hfd_f_all,
    const __nv_bfloat16* __restrict__ hfd_b_all,
    const uint8_t* __restrict__ hfd_act_all,
    const int* __restrict__ d_hfd_slots,
    const int* __restrict__ d_sp_toks,
    const float* __restrict__ d_sp_boosts,
    int vocab_off,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    int n_users,
    int blk,
    int step_j,
    int vocab_local,
    int rank,
    int n_blks
) {
    int u0 = blockIdx.y * 8;
    int nu = n_users - u0;
    if (nu > 8) nu = 8;
    int tid = threadIdx.x;
    __shared__ alignas(16) float s_emb[8][256];
    __shared__ float s_hk[8][16];
    __shared__ int s_hslot[8];
    __shared__ int s_spl[8];
    __shared__ float s_spb[8];
    for (int k = 0; k < nu; ++k) {
        int prev_tok = d_prev_toks[u0 + k];
        for (int i = tid; i < rank; i += 256) {
            s_emb[k][i] = __bfloat162float(markov_embed[(size_t)prev_tok * rank + i]);
        }
        if (hfd_act_all && tid < 16) {
            s_hk[k][tid] = dsa_hfd_key16_lane(markov_embed + (size_t)prev_tok * rank, tid);
        }
        if (tid == 0) {
            s_hslot[k] = d_hfd_slots ? d_hfd_slots[u0 + k] : -1;
            int st = d_sp_toks ? d_sp_toks[u0 + k] : -1;
            s_spl[k] = (st >= vocab_off && st < vocab_off + vocab_local) ? (st - vocab_off) : -1;
            s_spb[k] = d_sp_boosts ? d_sp_boosts[u0 + k] : 0.0f;
        }
    }
    __syncthreads();
    float best_v[8];
    int best_i[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { best_v[k] = -1e30f; best_i[k] = 0; }
    int sub_id = tid >> 3;
    int lane8 = tid & 7;
    int r8 = rank >> 3;
    for (int v = blockIdx.x * 32 + sub_id; v < vocab_local; v += gridDim.x * 32) {
        const uint2* mh8 = reinterpret_cast<const uint2*>(markov_head_i8 + (size_t)v * rank);
        float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i8 = lane8; i8 < r8; i8 += 8) {
            uint2 wq = __ldg(mh8 + i8);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wq);
            for (int k = 0; k < nu; ++k) {
                const float4* e4 = reinterpret_cast<const float4*>(s_emb[k]);
                float4 e0 = e4[i8 * 2];
                float4 e1 = e4[i8 * 2 + 1];
                dot[k] = fmaf((float)wb[0], e0.x, fmaf((float)wb[1], e0.y, fmaf((float)wb[2], e0.z, fmaf((float)wb[3], e0.w, dot[k]))));
                dot[k] = fmaf((float)wb[4], e1.x, fmaf((float)wb[5], e1.y, fmaf((float)wb[6], e1.z, fmaf((float)wb[7], e1.w, dot[k]))));
            }
        }
        float sc = __half2float(__ldg(markov_scale + v));
        for (int k = 0; k < nu; ++k) {
            float d = dot[k];
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 4);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            if (lane8 == 0) {
                const half* lr = logits + ((size_t)(u0 + k) * blk + step_j) * vocab_local;
                float val = __half2float(__ldg(lr + v)) + d * sc;
                int hs = s_hslot[k];
                if (hfd_act_all && hs >= 0) {
                    size_t sb = (size_t)hs * vocab_local;
                    if (__ldg(hfd_act_all + sb + v) != 0u) {
                        float hd = __bfloat162float(__ldg(hfd_b_all + sb + v));
                        const __nv_bfloat16* fr = hfd_f_all + (sb + v) * 16;
                        #pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            hd = fmaf(__bfloat162float(__ldg(fr + r)), s_hk[k][r], hd);
                        }
                        val += hd;
                    }
                }
                if (v == s_spl[k]) {
                    val += s_spb[k];
                }
                if (val > best_v[k] || (val == best_v[k] && v < best_i[k])) { best_v[k] = val; best_i[k] = v; }
            }
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int k = 0; k < nu; ++k) {
        float bv = best_v[k];
        int bi = best_i[k];
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float gm = (lane < 8) ? sv[lane] : -1e30f;
            int gi = (lane < 8) ? si[lane] : 0;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
                if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
            }
            if (lane == 0) {
                blk_vals[(size_t)(u0 + k) * n_blks + blockIdx.x] = gm;
                blk_ids[(size_t)(u0 + k) * n_blks + blockIdx.x] = gi;
            }
        }
        __syncthreads();
    }
}

extern "C" void rad_cuda_markov_argmax_multi_i8_f16(
    const half* logits, const int8_t* markov_head_i8, const half* markov_scale, const __nv_bfloat16* markov_embed,
    const int* d_prev_toks, float* blk_vals, int* blk_ids, float* out_vals, int* out_ids,
    int n_users, int blk, int step_j, int vocab_local, int rank, cudaStream_t stream
) {
    int n_blks = (vocab_local + 255) / 256;
    if (n_blks > 256) n_blks = 256;
    if (n_blks < 1) n_blks = 1;
    int u_blks = (n_users + 7) / 8;
    markov_argmax_multi_i8_stage1_f16_k<<<dim3(n_blks, u_blks), 256, 0, stream>>>(logits, markov_head_i8, markov_scale, markov_embed, d_prev_toks, blk_vals, blk_ids, n_users, blk, step_j, vocab_local, rank, n_blks);
    markov_argmax_multi_stage2_k<<<n_users, 256, 0, stream>>>(blk_vals, blk_ids, out_vals, out_ids, n_blks);
}

struct DsaBaseTop2Row {
    float v1;
    float v2;
    int i1;
    int i2;
};

__global__ __launch_bounds__(256, 4)
void markov_argmax_multi_cs_hfd_sp_i8_stage1_f16_k(
    const half* __restrict__ logits,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const float* __restrict__ markov_head_l2,
    const DsaBaseTop2Row* __restrict__ base_top2,
    const __nv_bfloat16* __restrict__ markov_embed,
    const int* __restrict__ d_prev_toks,
    const __nv_bfloat16* __restrict__ hfd_f_all,
    const __nv_bfloat16* __restrict__ hfd_b_all,
    const uint8_t* __restrict__ hfd_act_all,
    const int* __restrict__ d_hfd_slots,
    const int* __restrict__ d_sp_toks,
    const float* __restrict__ d_sp_boosts,
    int vocab_off,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    int n_users,
    int blk,
    int step_j,
    int vocab_local,
    int n_blks
) {
    int u = blockIdx.y;
    if (u >= n_users) return;
    __shared__ int32_t s_me_i8[64];
    __shared__ float s_am[8];
    __shared__ float s_sq[8];
    __shared__ float s_me_sc;
    __shared__ float s_me_l2;
    __shared__ float s_hk[16];
    __shared__ float s_exact_lb;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int hw = tid >> 4;
    int lane16 = tid & 15;
    uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    int prev_tok = d_prev_toks[u];
    int hslot = d_hfd_slots ? d_hfd_slots[u] : -1;
    const __nv_bfloat16* hfd_f = (hfd_act_all && hslot >= 0) ? (hfd_f_all + (size_t)hslot * vocab_local * 16) : nullptr;
    const __nv_bfloat16* hfd_b = (hfd_act_all && hslot >= 0) ? (hfd_b_all + (size_t)hslot * vocab_local) : nullptr;
    const uint8_t* hfd_act = (hfd_act_all && hslot >= 0) ? (hfd_act_all + (size_t)hslot * vocab_local) : nullptr;
    int sp_tok = d_sp_toks ? d_sp_toks[u] : -1;
    float sp_boost = d_sp_boosts ? d_sp_boosts[u] : 0.0f;
    int sp_local = (sp_tok >= vocab_off && sp_tok < vocab_off + vocab_local) ? (sp_tok - vocab_off) : -1;
    size_t row_idx = (size_t)u * blk + step_j;
    const half* logits_row = logits + row_idx * vocab_local;
    const __nv_bfloat16* me_row = markov_embed + (size_t)prev_tok * 256;
    float mf = __bfloat162float(__ldg(me_row + tid));
    float am = fabsf(mf);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    if (lane == 0) s_am[warp] = am;
    if (hfd_act && tid < 16) {
        s_hk[tid] = dsa_hfd_key16_lane(me_row, tid);
    }
    __syncthreads();
    if (warp == 0) {
        float g = (lane < 8) ? s_am[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) g = fmaxf(g, __shfl_xor_sync(0xFFFFFFFFu, g, off));
        if (lane == 0) s_me_sc = (g > 1e-8f) ? (g * (1.0f / 127.0f)) : 1.0f;
    }
    __syncthreads();
    float me_sc = s_me_sc;
    float inv_me = (me_sc > 1e-12f) ? (1.0f / me_sc) : 0.0f;
    int qv = max(-127, min(127, __float2int_rn(mf * inv_me)));
    reinterpret_cast<int8_t*>(s_me_i8)[tid] = (int8_t)qv;
    float wsq = (float)(qv * qv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsq += __shfl_xor_sync(0xFFFFFFFFu, wsq, off);
    if (lane == 0) s_sq[warp] = wsq;
    __syncthreads();
    if (warp == 0) {
        float tsq = (lane < 8) ? s_sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tsq += __shfl_xor_sync(0xFFFFFFFFu, tsq, off);
        if (lane == 0) s_me_l2 = sqrtf(tsq) * me_sc;
    }
    __syncthreads();
    int32_t me0 = s_me_i8[lane16 * 4 + 0];
    int32_t me1 = s_me_i8[lane16 * 4 + 1];
    int32_t me2 = s_me_i8[lane16 * 4 + 2];
    int32_t me3 = s_me_i8[lane16 * 4 + 3];
    float hk_r = hfd_act ? s_hk[lane16] : 0.0f;

    auto eval_exact_v = [&](int v, float bl) -> float {
        uint4 raw;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
                     : "l"(markov_head_i8 + (size_t)v * 256 + lane16 * 16));
#else
        raw = __ldg(reinterpret_cast<const uint4*>(markov_head_i8 + (size_t)v * 256 + lane16 * 16));
#endif
        int acc_i = 0;
        acc_i = __dp4a((int)raw.x, me0, acc_i);
        acc_i = __dp4a((int)raw.y, me1, acc_i);
        acc_i = __dp4a((int)raw.z, me2, acc_i);
        acc_i = __dp4a((int)raw.w, me3, acc_i);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 8);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 4);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 2);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 1);
        bool hfd_on = (hfd_act != nullptr && __ldg(hfd_act + v) != 0u);
        float hfd_d = 0.0f;
        if (hfd_on) {
            hfd_d = __bfloat162float(__ldg(hfd_f + (size_t)v * 16 + lane16)) * hk_r;
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 8);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 4);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 2);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 1);
        }
        float val = 0.0f;
        if (lane16 == 0) {
            float sc = __half2float(__ldg(markov_scale + v));
            val = bl + (float)acc_i * sc * me_sc;
            if (hfd_on) val += __bfloat162float(__ldg(hfd_b + v)) + hfd_d;
            if (v == sp_local) val += sp_boost;
        }
        return val;
    };

    bool use_cs = (markov_head_l2 != nullptr && base_top2 != nullptr);
    if (use_cs) {
        if (tid == 0) s_exact_lb = -1e30f;
        __syncthreads();
        DsaBaseTop2Row bt = base_top2[row_idx];
        if (hw == 0 && bt.i1 >= 0 && bt.i1 < vocab_local) {
            float sc1 = eval_exact_v(bt.i1, bt.v1);
            if (lane16 == 0) s_exact_lb = sc1;
        }
        __syncthreads();
    }
    float me_l2_pad = 1.002f * s_me_l2;
    float cs_lb_f = (use_cs && s_exact_lb > -1e29f) ? (s_exact_lb - 1e-3f) : -1e30f;

    float b1_v = -1e30f;
    int b1_i = 0;
    int ghw = blockIdx.x * 16 + hw;
    int stride = gridDim.x * 16;
    int n_chunks16 = (vocab_local + 15) >> 4;
    for (int c16 = ghw; c16 < n_chunks16; c16 += stride) {
        int v_lane = (c16 << 4) + lane16;
        float bl_lane = -1e30f;
        bool alive = false;
        if (v_lane < vocab_local) {
            bl_lane = __half2float(__ldg(logits_row + v_lane));
            if (!use_cs) {
                alive = true;
            } else {
                bool hfd_v = (hfd_act != nullptr && __ldg(hfd_act + v_lane) != 0u);
                alive = (v_lane == sp_local) || hfd_v || (bl_lane + me_l2_pad * __ldg(markov_head_l2 + v_lane) >= cs_lb_f);
            }
        }
        uint32_t m16 = (__ballot_sync(hw_mask, alive) >> ((hw & 1) << 4)) & 0xFFFFu;
        while (m16 != 0u) {
            int bit = __ffs(m16) - 1;
            m16 &= (m16 - 1u);
            int v = (c16 << 4) + bit;
            float bl = __shfl_sync(hw_mask, bl_lane, ((hw & 1) << 4) + bit);
            float val = eval_exact_v(v, bl);
            if (lane16 == 0) {
                if (val > b1_v || (val == b1_v && v < b1_i)) {
                    b1_v = val; b1_i = v;
                }
            }
        }
    }
    __shared__ float sv1[16];
    __shared__ int si1[16];
    if (lane16 == 0) {
        sv1[hw] = b1_v; si1[hw] = b1_i;
    }
    __syncthreads();
    if (tid == 0) {
        float g1v = -1e30f;
        int g1i = 0;
        for (int w = 0; w < 16; ++w) {
            if (sv1[w] > g1v || (sv1[w] == g1v && si1[w] < g1i)) {
                g1v = sv1[w]; g1i = si1[w];
            }
        }
        blk_vals[(size_t)u * n_blks + blockIdx.x] = g1v;
        blk_ids[(size_t)u * n_blks + blockIdx.x] = g1i;
    }
}

extern "C" void rad_cuda_markov_argmax_multi_hfd_sp_i8_f16(
    const half* logits, const int8_t* markov_head_i8, const half* markov_scale, const __nv_bfloat16* markov_embed,
    const int* d_prev_toks, const void* hfd_f_all, const void* hfd_b_all, const void* hfd_act_all,
    const int* d_hfd_slots, const int* d_sp_toks, const float* d_sp_boosts, int vocab_off,
    float* blk_vals, int* blk_ids, float* out_vals, int* out_ids,
    int n_users, int blk, int step_j, int vocab_local, int rank, cudaStream_t stream
) {
    int n_blks = (vocab_local + 255) / 256;
    if (n_blks > 256) n_blks = 256;
    if (n_blks < 1) n_blks = 1;
    int u_blks = (n_users + 7) / 8;
    markov_argmax_multi_hfd_sp_i8_stage1_f16_k<<<dim3(n_blks, u_blks), 256, 0, stream>>>(
        logits, markov_head_i8, markov_scale, markov_embed, d_prev_toks,
        reinterpret_cast<const __nv_bfloat16*>(hfd_f_all),
        reinterpret_cast<const __nv_bfloat16*>(hfd_b_all),
        reinterpret_cast<const uint8_t*>(hfd_act_all),
        d_hfd_slots, d_sp_toks, d_sp_boosts, vocab_off,
        blk_vals, blk_ids, n_users, blk, step_j, vocab_local, rank, n_blks
    );
    markov_argmax_multi_stage2_k<<<n_users, 256, 0, stream>>>(blk_vals, blk_ids, out_vals, out_ids, n_blks);
}

extern "C" void rad_cuda_markov_argmax_multi_cs_hfd_sp_i8_f16(
    const half* logits, const int8_t* markov_head_i8, const half* markov_scale,
    const float* markov_head_l2, const void* base_top2, const __nv_bfloat16* markov_embed,
    const int* d_prev_toks, const void* hfd_f_all, const void* hfd_b_all, const void* hfd_act_all,
    const int* d_hfd_slots, const int* d_sp_toks, const float* d_sp_boosts, int vocab_off,
    float* blk_vals, int* blk_ids, float* out_vals, int* out_ids,
    int n_users, int blk, int step_j, int vocab_local, int rank, cudaStream_t stream
) {
    if (rank != 256 || !markov_head_l2 || !base_top2) {
        rad_cuda_markov_argmax_multi_hfd_sp_i8_f16(
            logits, markov_head_i8, markov_scale, markov_embed, d_prev_toks,
            hfd_f_all, hfd_b_all, hfd_act_all, d_hfd_slots, d_sp_toks, d_sp_boosts, vocab_off,
            blk_vals, blk_ids, out_vals, out_ids, n_users, blk, step_j, vocab_local, rank, stream
        );
        return;
    }
    int n_blks = 96;
    markov_argmax_multi_cs_hfd_sp_i8_stage1_f16_k<<<dim3(n_blks, n_users), 256, 0, stream>>>(
        logits, markov_head_i8, markov_scale, markov_head_l2,
        reinterpret_cast<const DsaBaseTop2Row*>(base_top2), markov_embed, d_prev_toks,
        reinterpret_cast<const __nv_bfloat16*>(hfd_f_all),
        reinterpret_cast<const __nv_bfloat16*>(hfd_b_all),
        reinterpret_cast<const uint8_t*>(hfd_act_all),
        d_hfd_slots, d_sp_toks, d_sp_boosts, vocab_off,
        blk_vals, blk_ids, n_users, blk, step_j, vocab_local, n_blks
    );
    markov_argmax_multi_stage2_k<<<n_users, 256, 0, stream>>>(blk_vals, blk_ids, out_vals, out_ids, n_blks);
}

struct RadDsaSamSpTable {
    uint64_t keys[4096];
    int32_t toks[4096];
    float boosts[4096];
    float scale;
    int32_t pad;
};

struct RadMarkovMultiState {
    int32_t cur_tok[8];
    int32_t cur_sp_tok[8];
    float cur_sp_boost[8];
    int32_t sp_ctx_len[8];
    int32_t sp_ctx[8][4];
    int32_t out_tok[8][8];
};

struct RadMarkovCand1 {
    float val;
    int32_t id;
};

__device__ __forceinline__ uint64_t rad_dsa_sp_hash(int order, int32_t t0, int32_t t1, int32_t t2, int32_t t3) {
    uint64_t h = 14695981039346656037ULL ^ ((uint64_t)order * 0x9E3779B97F4A7C15ULL);
    if (order >= 4) { h ^= (uint64_t)(uint32_t)t0; h *= 1099511628211ULL; }
    if (order >= 3) { h ^= (uint64_t)(uint32_t)t1; h *= 1099511628211ULL; }
    h ^= (uint64_t)(uint32_t)t2; h *= 1099511628211ULL;
    h ^= (uint64_t)(uint32_t)t3; h *= 1099511628211ULL;
    return (h == 0ULL) ? 1ULL : h;
}

__global__ __launch_bounds__(32, 1)
void markov_multi_prep_sp_k(
    RadMarkovMultiState* state,
    const RadDsaSamSpTable* sp_tables,
    int n_users
) {
    int u = threadIdx.x;
    if (u >= n_users) return;
    int32_t st = -1;
    float sb = 0.0f;
    if (sp_tables) {
        const RadDsaSamSpTable* tbl = sp_tables + u;
        int ctx_len = state->sp_ctx_len[u];
        if (tbl->scale > 0.0f && ctx_len >= 2) {
            int32_t t3 = state->sp_ctx[u][ctx_len - 1];
            int32_t t2 = state->sp_ctx[u][ctx_len - 2];
            int32_t t1 = (ctx_len >= 3) ? state->sp_ctx[u][ctx_len - 3] : 0;
            int32_t t0 = (ctx_len >= 4) ? state->sp_ctx[u][ctx_len - 4] : 0;
            for (int ord = 4; ord >= 2; --ord) {
                if (ctx_len < ord) continue;
                uint64_t k = rad_dsa_sp_hash(ord, t0, t1, t2, t3);
                int base = (int)(k & 4095ULL);
                for (int p = 0; p < 4; ++p) {
                    int idx = (base + p) & 4095;
                    uint64_t tk = tbl->keys[idx];
                    if (tk == 0ULL) break;
                    if (tk == k) {
                        float b = tbl->boosts[idx];
                        if (b > 0.0f) {
                            st = tbl->toks[idx];
                            sb = b * tbl->scale;
                        }
                        break;
                    }
                }
                if (st >= 0) break;
            }
        }
    }
    state->cur_sp_tok[u] = st;
    state->cur_sp_boost[u] = sb;
}

__global__ __launch_bounds__(256)
void markov_argmax_multi_pack_cand_k(
    const float* __restrict__ blk_vals,
    const int* __restrict__ blk_ids,
    RadMarkovCand1* __restrict__ out_cands,
    int vocab_off,
    int n_blks
) {
    int u = blockIdx.x;
    int tid = threadIdx.x;
    float bv = (tid < n_blks) ? blk_vals[(size_t)u * n_blks + tid] : -1e30f;
    int bi = (tid < n_blks) ? blk_ids[(size_t)u * n_blks + tid] : 0;
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float gm = (lane < 8) ? sv[lane] : -1e30f;
        int gi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
            if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
        }
        if (lane == 0) {
            out_cands[u].val = gm;
            out_cands[u].id = gi + vocab_off;
        }
    }
}

__global__ __launch_bounds__(32, 1)
void markov_commit_multi_k(
    const RadMarkovCand1* __restrict__ loc,
    const RadMarkovCand1* __restrict__ peer,
    RadMarkovMultiState* __restrict__ state,
    int n_users,
    int step_j,
    int is_dist
) {
    int u = threadIdx.x;
    if (u >= n_users) return;
    float bv = loc[u].val;
    int bi = loc[u].id;
    if (is_dist && peer) {
        float pv = peer[u].val;
        int pi = peer[u].id;
        if (pv > bv || (pv == bv && pi < bi)) {
            bv = pv;
            bi = pi;
        }
    }
    state->out_tok[u][step_j] = bi;
    state->cur_tok[u] = bi;
    int clen = state->sp_ctx_len[u];
    if (clen < 4) {
        state->sp_ctx[u][clen] = bi;
        state->sp_ctx_len[u] = clen + 1;
    } else {
        state->sp_ctx[u][0] = state->sp_ctx[u][1];
        state->sp_ctx[u][1] = state->sp_ctx[u][2];
        state->sp_ctx[u][2] = state->sp_ctx[u][3];
        state->sp_ctx[u][3] = bi;
    }
}

__global__ __launch_bounds__(256)
void markov_shortlist512_multi_graph_k(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_scores,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const __nv_bfloat16* __restrict__ markov_embed,
    const __nv_bfloat16* __restrict__ hfd_f_all,
    const __nv_bfloat16* __restrict__ hfd_b_all,
    const uint8_t* __restrict__ hfd_act_all,
    const int* __restrict__ d_hfd_slots,
    const RadMarkovMultiState* __restrict__ state,
    int vocab_off,
    RadMarkovCand1* __restrict__ out_cands,
    int n_users,
    int blk,
    int step_j,
    int vocab_local
) {
    int u = blockIdx.x;
    if (u >= n_users) return;
    int prev_tok = state->cur_tok[u];
    int sp_tok = state->cur_sp_tok[u];
    float sp_boost = state->cur_sp_boost[u];
    int hslot = d_hfd_slots ? d_hfd_slots[u] : -1;
    const __nv_bfloat16* hfd_f = (hfd_act_all && hslot >= 0) ? (hfd_f_all + (size_t)hslot * vocab_local * 16) : nullptr;
    const __nv_bfloat16* hfd_b = (hfd_act_all && hslot >= 0) ? (hfd_b_all + (size_t)hslot * vocab_local) : nullptr;
    const uint8_t* hfd_act = (hfd_act_all && hslot >= 0) ? (hfd_act_all + (size_t)hslot * vocab_local) : nullptr;
    size_t row_off = (size_t)(u * blk + step_j) * 512;
    const int32_t* cids = cand_ids + row_off;
    const float* cscs = cand_scores + row_off;

    __shared__ int32_t s_me_i8[64];
    __shared__ float s_am[8];
    __shared__ float s_me_sc;
    __shared__ float s_hk[16];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int hw = tid >> 4;
    int lane16 = tid & 15;
    uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    float mf = __bfloat162float(__ldg(markov_embed + (size_t)prev_tok * 256 + tid));
    float am = fabsf(mf);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    if (lane == 0) s_am[warp] = am;
    if (hfd_act && tid < 16) {
        const __nv_bfloat16* me_row = markov_embed + (size_t)prev_tok * 256;
        s_hk[tid] = dsa_hfd_key16_lane(me_row, tid);
    }
    __syncthreads();
    if (warp == 0) {
        float g = (lane < 8) ? s_am[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) g = fmaxf(g, __shfl_xor_sync(0xFFFFFFFFu, g, off));
        if (lane == 0) s_me_sc = (g > 1e-8f) ? (g * (1.0f / 127.0f)) : 1.0f;
    }
    __syncthreads();
    float me_sc = s_me_sc;
    float inv_me = (me_sc > 1e-12f) ? (1.0f / me_sc) : 0.0f;
    int qv = max(-127, min(127, __float2int_rn(mf * inv_me)));
    reinterpret_cast<int8_t*>(s_me_i8)[tid] = (int8_t)qv;
    __syncthreads();
    int32_t me0 = s_me_i8[lane16 * 4 + 0];
    int32_t me1 = s_me_i8[lane16 * 4 + 1];
    int32_t me2 = s_me_i8[lane16 * 4 + 2];
    int32_t me3 = s_me_i8[lane16 * 4 + 3];
    float hk_r = hfd_act ? s_hk[lane16] : 0.0f;
    int sp_local = (sp_tok >= vocab_off && sp_tok < vocab_off + vocab_local) ? (sp_tok - vocab_off) : -1;
    float b1_v = -1e30f;
    int b1_i = 0;
    for (int ci = hw; ci < 512; ci += 16) {
        int v = __ldg(cids + ci);
        if (v < 0 || v >= vocab_local) continue;
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(markov_head_i8 + (size_t)v * 256 + lane16 * 16));
        int acc_i = 0;
        acc_i = __dp4a((int)raw.x, me0, acc_i);
        acc_i = __dp4a((int)raw.y, me1, acc_i);
        acc_i = __dp4a((int)raw.z, me2, acc_i);
        acc_i = __dp4a((int)raw.w, me3, acc_i);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 8);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 4);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 2);
        acc_i += __shfl_xor_sync(hw_mask, acc_i, 1);
        float hfd_d = 0.0f;
        bool hfd_on = (hfd_act != nullptr && __ldg(hfd_act + v) != 0u);
        if (hfd_on) {
            hfd_d = __bfloat162float(__ldg(hfd_f + (size_t)v * 16 + lane16)) * hk_r;
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 8);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 4);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 2);
            hfd_d += __shfl_xor_sync(hw_mask, hfd_d, 1);
        }
        if (lane16 == 0) {
            float sc = __half2float(__ldg(markov_scale + v));
            float val = __ldg(cscs + ci) + (float)acc_i * sc * me_sc;
            if (hfd_on) val += __bfloat162float(__ldg(hfd_b + v)) + hfd_d;
            if (v == sp_local) val += sp_boost;
            if (val > b1_v || (val == b1_v && v < b1_i)) {
                b1_v = val; b1_i = v;
            }
        }
    }
    __shared__ float sv1[16];
    __shared__ int si1[16];
    if (lane16 == 0) {
        sv1[hw] = b1_v; si1[hw] = b1_i;
    }
    __syncthreads();
    if (tid == 0) {
        float g1v = -1e30f;
        int g1i = 0;
        for (int w = 0; w < 16; ++w) {
            if (sv1[w] > g1v || (sv1[w] == g1v && si1[w] < g1i)) {
                g1v = sv1[w]; g1i = si1[w];
            }
        }
        out_cands[u].val = g1v;
        out_cands[u].id = g1i + vocab_off;
    }
}

extern "C" void rad_cuda_markov_shortlist512_multi_graph_step(
    const int32_t* cand_ids,
    const float* cand_scores,
    const int8_t* markov_head_i8,
    const half* markov_scale,
    const __nv_bfloat16* markov_embed,
    const void* hfd_f_all,
    const void* hfd_b_all,
    const void* hfd_act_all,
    const int* d_hfd_slots,
    void* mk_state,
    const void* sp_tables,
    int vocab_off,
    void* out_cands,
    int n_users,
    int blk,
    int step_j,
    int vocab_local,
    cudaStream_t stream
) {
    if (n_users <= 0) return;
    RadMarkovMultiState* st = reinterpret_cast<RadMarkovMultiState*>(mk_state);
    markov_multi_prep_sp_k<<<1, 32, 0, stream>>>(
        st, reinterpret_cast<const RadDsaSamSpTable*>(sp_tables), n_users
    );
    markov_shortlist512_multi_graph_k<<<n_users, 256, 0, stream>>>(
        cand_ids, cand_scores, markov_head_i8, markov_scale, markov_embed,
        reinterpret_cast<const __nv_bfloat16*>(hfd_f_all),
        reinterpret_cast<const __nv_bfloat16*>(hfd_b_all),
        reinterpret_cast<const uint8_t*>(hfd_act_all),
        d_hfd_slots, st, vocab_off, reinterpret_cast<RadMarkovCand1*>(out_cands),
        n_users, blk, step_j, vocab_local
    );
}

extern "C" void rad_cuda_markov_multi_graph_step(
    const half* logits,
    const int8_t* markov_head_i8,
    const half* markov_scale,
    const float* markov_head_l2,
    const void* base_top2,
    const __nv_bfloat16* markov_embed,
    const void* hfd_f_all,
    const void* hfd_b_all,
    const void* hfd_act_all,
    const int* d_hfd_slots,
    void* mk_state,
    const void* sp_tables,
    int vocab_off,
    float* blk_vals,
    int* blk_ids,
    void* out_cands,
    int n_users,
    int blk,
    int step_j,
    int vocab_local,
    cudaStream_t stream
) {
    RadMarkovMultiState* st = reinterpret_cast<RadMarkovMultiState*>(mk_state);
    markov_multi_prep_sp_k<<<1, 32, 0, stream>>>(
        st, reinterpret_cast<const RadDsaSamSpTable*>(sp_tables), n_users
    );
    int n_blks = 96;
    markov_argmax_multi_cs_hfd_sp_i8_stage1_f16_k<<<dim3(n_blks, n_users), 256, 0, stream>>>(
        logits, markov_head_i8, markov_scale, markov_head_l2,
        reinterpret_cast<const DsaBaseTop2Row*>(base_top2), markov_embed, st->cur_tok,
        reinterpret_cast<const __nv_bfloat16*>(hfd_f_all),
        reinterpret_cast<const __nv_bfloat16*>(hfd_b_all),
        reinterpret_cast<const uint8_t*>(hfd_act_all),
        d_hfd_slots, st->cur_sp_tok, st->cur_sp_boost, vocab_off,
        blk_vals, blk_ids, n_users, blk, step_j, vocab_local, n_blks
    );
    markov_argmax_multi_pack_cand_k<<<n_users, 256, 0, stream>>>(
        blk_vals, blk_ids, reinterpret_cast<RadMarkovCand1*>(out_cands), vocab_off, n_blks
    );
}

extern "C" void rad_cuda_markov_commit_multi_graph(
    const void* loc_cands,
    const void* peer_cands,
    void* mk_state,
    int n_users,
    int step_j,
    int is_dist,
    cudaStream_t stream
) {
    markov_commit_multi_k<<<1, 32, 0, stream>>>(
        reinterpret_cast<const RadMarkovCand1*>(loc_cands),
        reinterpret_cast<const RadMarkovCand1*>(peer_cands),
        reinterpret_cast<RadMarkovMultiState*>(mk_state),
        n_users,
        step_j,
        is_dist
    );
}

__global__ __launch_bounds__(64)
void idx_gather_comp_multi_f16_k(
    const half* __restrict__ comp_kv,
    half* __restrict__ out_tmp,
    const int* __restrict__ d_bases,
    const int* __restrict__ d_pos,
    int M,
    int comp_ratio,
    int slot_ctx
) {
    int mr = blockIdx.x;
    if (mr >= M) return;
    int t = threadIdx.x;
    int pos = d_pos[mr];
    int base = d_bases[mr];
    uint4* dst = reinterpret_cast<uint4*>(out_tmp + (size_t)mr * 512ULL);
    if (comp_ratio > 1 && (pos % comp_ratio) != (comp_ratio - 1)) {
        dst[t] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    int c_cap = slot_ctx / comp_ratio;
    int c_idx = pos / comp_ratio;
    int c_local = c_idx % c_cap;
    int c_global = (base / comp_ratio) + c_local;
    const uint4* src = reinterpret_cast<const uint4*>(comp_kv + (size_t)c_global * 512ULL);
    uint4 v = __ldg(src + t);
    if (t >= 56) {
        int rope_pos = c_idx * comp_ratio;
        int ri0 = (t - 56) * 4;
        half2* h2 = reinterpret_cast<half2*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float ang = dsa_yarn_angle(rope_pos, ri0 + j, 64, 160000.0f, 65536);
            float sn, cs;
            sincosf(ang, &sn, &cs);
            float2 xv = __half22float2(h2[j]);
            float rx = xv.x * cs + xv.y * sn;
            float ry = -xv.x * sn + xv.y * cs;
            h2[j] = __float22half2_rn(make_float2(rx, ry));
        }
    }
    dst[t] = v;
}

__global__ __launch_bounds__(128)
void idx_k_norm_rope_scatter_multi_f16_k(
    const half* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ k_cache,
    const int* __restrict__ d_bases,
    const int* __restrict__ d_pos,
    int M,
    int comp_ratio,
    int slot_ctx,
    int rope_dim,
    float theta,
    int orig_len,
    float eps
) {
    int mr = blockIdx.x;
    if (mr >= M) return;
    int pos = d_pos[mr];
    if (comp_ratio > 1 && (pos % comp_ratio) != (comp_ratio - 1)) return;
    int base = d_bases[mr];
    int c_cap = slot_ctx / comp_ratio;
    int c_local = pos / comp_ratio;
    int c_global = (base / comp_ratio) + (c_local % c_cap);
    int t = threadIdx.x;
    const half* src = k_in + (size_t)mr * 128ULL;
    __shared__ float s_v[128];
    __shared__ float sm[4];
    float v = __half2float(src[t]);
    s_v[t] = v;
    float ss = v * v;
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? sm[lane] : 0.0f;
        for (int m = 2; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
        if (lane == 0) sm[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_v[t] = v * sm[0] * __bfloat162float(norm_w[t]);
    __syncthreads();
    int half_r = rope_dim >> 1;
    int rope_off = 128 - rope_dim;
    if (t < half_r) {
        float ang = dsa_yarn_angle(c_local * comp_ratio, t, rope_dim, theta, orig_len);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float x0 = s_v[rope_off + 2 * t];
        float x1 = s_v[rope_off + 2 * t + 1];
        s_v[rope_off + 2 * t] = x0 * cs - x1 * sn;
        s_v[rope_off + 2 * t + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    float fv = s_v[t];
    float am = fabsf(fv);
    for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, m));
    if (lane == 0) sm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? sm[lane] : 0.0f;
        for (int m = 2; m > 0; m >>= 1) tot = fmaxf(tot, __shfl_xor_sync(0xFFFFFFFFu, tot, m));
        if (lane == 0) sm[0] = (tot > 1e-12f) ? (tot * (1.0f / 448.0f)) : 0.0f;
    }
    __syncthreads();
    float sc = sm[0];
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    uint8_t* dst = reinterpret_cast<uint8_t*>(k_cache) + (size_t)c_global * 144ULL;
    __nv_fp8_e4m3 q8(fminf(fmaxf(fv * inv, -448.0f), 448.0f));
    dst[t] = q8.__x;
    if (t == 0) *reinterpret_cast<float*>(dst + 128) = sc;
}

__global__ __launch_bounds__(32)
void idx_build_user_groups_k(
    const int* __restrict__ d_bases,
    const int* __restrict__ d_pos,
    int32_t* __restrict__ grp_meta,
    int row_off,
    int n_rows,
    int slot_ctx,
    int comp_ratio,
    int topk
) {
    int lane = threadIdx.x;
    __shared__ int s_base[64];
    __shared__ int s_vis[64];
    for (int r = lane; r < n_rows; r += 32) {
        int gr = row_off + r;
        int sl = d_pos[gr] + 1;
        if (sl > slot_ctx) sl = slot_ctx;
        s_vis[r] = sl / comp_ratio;
        s_base[r] = d_bases[gr];
    }
    __syncwarp();
    if (lane == 0) {
        int ng = 0;
        int total_tiles = 0;
        grp_meta[260] = 0;
        int r = 0;
        while (r < n_rows) {
            if (s_vis[r] <= topk) {
                ++r;
                continue;
            }
            int b = s_base[r];
            int start = r;
            int vmax = s_vis[r];
            int cnt = 1;
            ++r;
            while (r < n_rows && cnt < 32 && s_vis[r] > topk && s_base[r] == b) {
                if (s_vis[r] > vmax) vmax = s_vis[r];
                ++cnt;
                ++r;
            }
            reinterpret_cast<int4*>(grp_meta + 4)[ng] = make_int4(start, cnt, vmax, b);
            total_tiles += (vmax + 63) >> 6;
            ++ng;
            grp_meta[260 + ng] = total_tiles;
        }
        grp_meta[0] = ng;
        grp_meta[1] = total_tiles;
    }
}

__global__ __launch_bounds__(256)
void idx_score_mma_fp8_multi_k(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_ws,
    const uint8_t* __restrict__ k_cache_fp8,
    uint16_t* __restrict__ scores_out,
    const int32_t* __restrict__ grp_meta,
    const int* __restrict__ d_pos,
    int row_off,
    int slot_ctx,
    int comp_ratio,
    int score_stride,
    uint16_t* __restrict__ blk8_max_out = nullptr,
    int blk8_stride = 0
) {
    int ng = __ldg(grp_meta);
    int total_tiles = __ldg(grp_meta + 1);
    if (ng <= 0 || total_tiles <= 0) return;

    int t_beg = (int)(((int64_t)total_tiles * blockIdx.x) / gridDim.x);
    int t_end = (int)(((int64_t)total_tiles * (blockIdx.x + 1)) / gridDim.x);
    if (t_beg >= t_end) return;

    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;
    int h_base = hg * 16;
    int k_base = wg * 16;
    int r0 = t >> 3;
    int c16 = t & 7;

    __shared__ alignas(16) uint8_t s_k[64][144];
    __shared__ float s_ks[64];
    __shared__ alignas(16) uint8_t s_q[2][32][144];
    __shared__ alignas(16) float s_ws[2][32];
    __shared__ float s_part[4][2][16];
    __shared__ int s_vis[32];

    const int32_t* grp_tile_off = grp_meta + 260;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (__ldg(grp_tile_off + mid) <= t_beg) lo = mid;
        else hi = mid - 1;
    }
    int g = lo;
    int ti = t_beg;

    while (ti < t_end) {
        int g_tile0 = __ldg(grp_tile_off + g);
        int g_tile1 = __ldg(grp_tile_off + g + 1);
        int loc_end = (t_end < g_tile1) ? t_end : g_tile1;
        int4 gm = __ldg(reinterpret_cast<const int4*>(grp_meta + 4) + g);
        int start = gm.x;
        int cnt = gm.y;
        int vis_max = gm.z;
        const uint8_t* kc = k_cache_fp8 + (size_t)(gm.w / comp_ratio) * 144ULL;

        if (t < cnt) {
            int sl = d_pos[row_off + start + t] + 1;
            if (sl > slot_ctx) sl = slot_ctx;
            s_vis[t] = sl / comp_ratio;
        }
        if (cnt == 1) {
            const uint4* qp = reinterpret_cast<const uint4*>(q_fp8 + (size_t)start * 32 * 128);
            reinterpret_cast<uint4*>(s_q[0][r0])[c16] = __ldg(qp + t);
            if (t < 32) s_ws[0][t] = __ldg(q_ws + (size_t)start * 32 + t);
        }

        int c0 = (ti - g_tile0) * 64;
        int cp0 = c0 + r0;
        int cp1 = cp0 + 32;
        reinterpret_cast<uint4*>(s_k[r0])[c16] = (cp0 < vis_max)
            ? __ldg(reinterpret_cast<const uint4*>(kc + (size_t)cp0 * 144ULL) + c16)
            : make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(s_k[r0 + 32])[c16] = (cp1 < vis_max)
            ? __ldg(reinterpret_cast<const uint4*>(kc + (size_t)cp1 * 144ULL) + c16)
            : make_uint4(0u, 0u, 0u, 0u);
        if (t < 64) {
            int cp = c0 + t;
            s_ks[t] = (cp < vis_max) ? __ldg(reinterpret_cast<const float*>(kc + (size_t)cp * 144ULL + 128ULL)) : 0.0f;
        }
        __syncthreads();

        for (int cur = ti; cur < loc_end; ++cur) {
            c0 = (cur - g_tile0) * 64;
            bool has_next = (cur + 1 < loc_end);
            uint4 nk0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 nk1 = make_uint4(0u, 0u, 0u, 0u);
            float nks = 0.0f;
            if (has_next) {
                int nc0 = c0 + 64;
                int ncp0 = nc0 + r0;
                int ncp1 = ncp0 + 32;
                nk0 = (ncp0 < vis_max)
                    ? __ldg(reinterpret_cast<const uint4*>(kc + (size_t)ncp0 * 144ULL) + c16)
                    : make_uint4(0u, 0u, 0u, 0u);
                nk1 = (ncp1 < vis_max)
                    ? __ldg(reinterpret_cast<const uint4*>(kc + (size_t)ncp1 * 144ULL) + c16)
                    : make_uint4(0u, 0u, 0u, 0u);
                if (t < 64) {
                    int cp = nc0 + t;
                    nks = (cp < vis_max) ? __ldg(reinterpret_cast<const float*>(kc + (size_t)cp * 144ULL + 128ULL)) : 0.0f;
                }
            }

            int u_cur = 0;
            while (u_cur < cnt && c0 >= s_vis[u_cur]) ++u_cur;
            if (u_cur < cnt) {
                int qbuf = 0;
                if (cnt > 1) {
                    int lr0 = start + u_cur;
                    dsa_cp_async16(&s_q[0][r0][c16 * 16], q_fp8 + (size_t)lr0 * 32 * 128 + t * 16, true);
                    if (t < 8) dsa_cp_async16(&s_ws[0][t * 4], q_ws + (size_t)lr0 * 32 + t * 4, true);
                    dsa_cp_async_commit();
                    dsa_cp_async_wait0();
                    __syncthreads();
                }

                while (u_cur < cnt) {
                    int u_nxt = u_cur + 1;
                    while (u_nxt < cnt && c0 >= s_vis[u_nxt]) ++u_nxt;
                    if (u_nxt < cnt) {
                        int nlr = start + u_nxt;
                        dsa_cp_async16(&s_q[qbuf ^ 1][r0][c16 * 16], q_fp8 + (size_t)nlr * 32 * 128 + t * 16, true);
                        if (t < 8) dsa_cp_async16(&s_ws[qbuf ^ 1][t * 4], q_ws + (size_t)nlr * 32 + t * 4, true);
                        dsa_cp_async_commit();
                    }
                    int local_r = start + u_cur;
                    int vis_u = s_vis[u_cur];

                    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
                    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
                    #pragma unroll
                    for (int ks = 0; ks < 128; ks += 32) {
                        int ko0 = ks + tid * 4;
                        int ko1 = ko0 + 16;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id][ko0]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id + 8][ko0]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id][ko1]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id + 8][ko1]);
                        uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko0]);
                        uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko1]);
                        uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko0]);
                        uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko1]);
                        dsa_mma_m16n8k32_e4m3_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
                        dsa_mma_m16n8k32_e4m3_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
                    }

                    float w0 = s_ws[qbuf][h_base + group_id];
                    float w1 = s_ws[qbuf][h_base + group_id + 8];
                    float p0 = w0 * fmaxf(d00, 0.0f) + w1 * fmaxf(d02, 0.0f);
                    float p1 = w0 * fmaxf(d01, 0.0f) + w1 * fmaxf(d03, 0.0f);
                    float p2 = w0 * fmaxf(d10, 0.0f) + w1 * fmaxf(d12, 0.0f);
                    float p3 = w0 * fmaxf(d11, 0.0f) + w1 * fmaxf(d13, 0.0f);
                    p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16);
                    p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16);
                    p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 16);
                    p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 16);
                    p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8);
                    p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8);
                    p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 8);
                    p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 8);
                    p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
                    p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
                    p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 4);
                    p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 4);

                    if (group_id == 0) {
                        s_part[wg][hg][tid * 2] = p0 * s_ks[k_base + tid * 2];
                        s_part[wg][hg][tid * 2 + 1] = p1 * s_ks[k_base + tid * 2 + 1];
                        s_part[wg][hg][8 + tid * 2] = p2 * s_ks[k_base + 8 + tid * 2];
                        s_part[wg][hg][8 + tid * 2 + 1] = p3 * s_ks[k_base + 8 + tid * 2 + 1];
                    }
                    __syncthreads();
                    if (t < 64) {
                        int cp = c0 + t;
                        uint32_t sc16 = 0u;
                        if (cp < vis_u) {
                            int swg = t >> 4;
                            int sk = t & 15;
                            sc16 = dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]);
                            scores_out[(size_t)local_r * score_stride + cp] = (uint16_t)sc16;
                        }
                        if (blk8_max_out != nullptr) {
                            uint32_t mx = sc16;
                            uint32_t o1 = __shfl_xor_sync(0xFFFFFFFFu, mx, 1);
                            if (o1 > mx) mx = o1;
                            uint32_t o2 = __shfl_xor_sync(0xFFFFFFFFu, mx, 2);
                            if (o2 > mx) mx = o2;
                            uint32_t o4 = __shfl_xor_sync(0xFFFFFFFFu, mx, 4);
                            if (o4 > mx) mx = o4;
                            if ((t & 7) == 0 && cp < vis_u) {
                                blk8_max_out[(size_t)local_r * blk8_stride + (cp >> 3)] = (uint16_t)mx;
                            }
                        }
                    }
                    if (u_nxt < cnt) {
                        dsa_cp_async_wait0();
                        __syncthreads();
                        qbuf ^= 1;
                    }
                    u_cur = u_nxt;
                }
            }

            if (has_next) {
                reinterpret_cast<uint4*>(s_k[r0])[c16] = nk0;
                reinterpret_cast<uint4*>(s_k[r0 + 32])[c16] = nk1;
                if (t < 64) s_ks[t] = nks;
                __syncthreads();
            }
        }
        ti = loc_end;
        ++g;
        if (ti < t_end) __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void idx_topk512_multi_k(
    const uint16_t* __restrict__ scores,
    int* __restrict__ topk_out,
    const int* __restrict__ d_pos,
    int row_off,
    int slot_ctx,
    int comp_ratio,
    int score_stride,
    int topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int sl = d_pos[global_r] + 1;
    if (sl > slot_ctx) sl = slot_ctx;
    int vis = sl / comp_ratio;
    int* out = topk_out + (size_t)global_r * topk;

    if (vis <= topk) {
        if (t == 0) out[0] = -2;
        return;
    }

    const uint16_t* row = scores + (size_t)local_r * score_stride;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ int s_out[512];
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    bool use_smem = (topk <= 512);
    if (use_smem) {
        s_out[t] = -1;
        s_out[t + 256] = -1;
    }
    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();
    int vis8 = vis >> 3;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (int i8 = t; i8 < vis8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dsa_hist_add(s_hist, (w[j] >> 8) & 255u);
            dsa_hist_add(s_hist, (w[j] >> 24) & 255u);
        }
    }
    for (int i = (vis8 << 3) + t; i < vis; i += 256) {
        uint32_t u = row[i];
        dsa_hist_add(s_hist, u >> 8);
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit_out = [&](int key) {
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
        if (pos < (uint32_t)topk) {
            if (use_smem) s_out[pos] = key;
            else out[pos] = key;
        }
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u) && (vis <= 16777216);

    for (int i8 = t; i8 < vis8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            uint32_t hi0 = u0 >> 8;
            if (hi0 > b1) {
                emit_out(base + j * 2);
            } else if (hi0 == b1) {
                uint32_t lo0 = u0 & 255u;
                dsa_hist_add(s_hist, lo0);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2) << 8) | lo0);
            }
            uint32_t u1 = w[j] >> 16;
            uint32_t hi1 = u1 >> 8;
            if (hi1 > b1) {
                emit_out(base + j * 2 + 1);
            } else if (hi1 == b1) {
                uint32_t lo1 = u1 & 255u;
                dsa_hist_add(s_hist, lo1);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2 + 1) << 8) | lo1);
            }
        }
    }
    for (int i = (vis8 << 3) + t; i < vis; i += 256) {
        uint32_t u = row[i];
        uint32_t hi = u >> 8;
        if (hi > b1) {
            emit_out(i);
        } else if (hi == b1) {
            uint32_t lo = u & 255u;
            dsa_hist_add(s_hist, lo);
            if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)i << 8) | lo);
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)topk) {
        if (use_cand) {
            uint32_t n_cand = s_cand_cnt;
            for (uint32_t i = (uint32_t)t; i < n_cand; i += 256u) {
                uint32_t pk = s_cand[i];
                if ((pk & 255u) > b2) {
                    emit_out((int)(pk >> 8));
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (uint32_t i = (uint32_t)t; i < n_cand; i += 256u) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    uint32_t pk = s_cand[i];
                    if ((pk & 255u) == b2) {
                        emit_out((int)(pk >> 8));
                    }
                }
            }
        } else {
            for (int i8 = t; i8 < vis8; i8 += 256) {
                uint4 v = __ldg(row8 + i8);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                int base = i8 << 3;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t u0 = w[j] & 0xffffu;
                    if ((u0 >> 8) == b1 && u0 > p16) {
                        emit_out(base + j * 2);
                    }
                    uint32_t u1 = w[j] >> 16;
                    if ((u1 >> 8) == b1 && u1 > p16) {
                        emit_out(base + j * 2 + 1);
                    }
                }
            }
            for (int i = (vis8 << 3) + t; i < vis; i += 256) {
                uint32_t u = row[i];
                if ((u >> 8) == b1 && u > p16) {
                    emit_out(i);
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (int i = t; i < vis; i += 256) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    if (row[i] == p16) {
                        emit_out(i);
                    }
                }
            }
        }
    }
    if (use_smem) {
        __syncthreads();
        dsa_bitonic_sort_u32_512(s_out, t);
        if (t < topk) out[t] = s_out[t];
        if (t + 256 < topk) out[t + 256] = s_out[t + 256];
    }
}

__global__ __launch_bounds__(256)
void idx_topk512_multi_stage1_k(
    const uint16_t* __restrict__ scores,
    uint16_t* __restrict__ part_sc,
    int32_t* __restrict__ part_idx,
    int* __restrict__ topk_out,
    const int* __restrict__ d_pos,
    int row_off,
    int slot_ctx,
    int comp_ratio,
    int score_stride,
    int topk
) {
    int p = blockIdx.x;
    int P = gridDim.x;
    int local_r = blockIdx.y;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int sl = d_pos[global_r] + 1;
    if (sl > slot_ctx) sl = slot_ctx;
    int vis = sl / comp_ratio;

    if (vis <= topk) {
        if (p == 0 && t == 0) topk_out[(size_t)global_r * topk] = -2;
        return;
    }

    bool direct = (vis <= 4096);
    if (direct && p > 0) return;

    int P_eff = (vis + 4095) >> 12;
    if (P_eff < 1) P_eff = 1;
    if (P_eff > P) P_eff = P;
    if (!direct && p >= P_eff) return;

    const uint16_t* row = scores + (size_t)local_r * score_stride;
    int c_beg = direct ? 0 : (int)(((int64_t)vis * p) / P_eff);
    int c_end = direct ? vis : (int)(((int64_t)vis * (p + 1)) / P_eff);
    int len = c_end - c_beg;
    size_t p_off = ((size_t)local_r * P + p) * topk;
    uint16_t* o_sc = part_sc + p_off;
    int32_t* o_idx = part_idx + p_off;
    int* o_dir = topk_out + (size_t)global_r * topk;

    if (!direct && len <= topk) {
        for (int i = t; i < topk; i += 256) {
            if (i < len) {
                o_sc[i] = row[c_beg + i];
                o_idx[i] = c_beg + i;
            } else {
                o_sc[i] = 0u;
                o_idx[i] = -1;
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ int s_out[512];
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    bool use_smem_dir = direct && (topk <= 512);
    if (use_smem_dir) {
        s_out[t] = -1;
        s_out[t + 256] = -1;
    }
    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();

    int a_beg = (c_beg + 7) & ~7;
    int a_end = c_end & ~7;
    if (a_beg > a_end) a_beg = a_end = c_beg;
    for (int i = c_beg + t; i < a_beg; i += 256) dsa_hist_add(s_hist, row[i] >> 8);
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    int b8_0 = a_beg >> 3;
    int b8_1 = a_end >> 3;
    for (int i8 = b8_0 + t; i8 < b8_1; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dsa_hist_add(s_hist, (w[j] >> 8) & 255u);
            dsa_hist_add(s_hist, (w[j] >> 24) & 255u);
        }
    }
    for (int i = a_end + t; i < c_end; i += 256) dsa_hist_add(s_hist, row[i] >> 8);
    __syncthreads();

    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit = [&](int key, uint16_t val) {
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
        if (pos < (uint32_t)topk) {
            if (direct) {
                if (use_smem_dir) s_out[pos] = key;
                else o_dir[pos] = key;
            } else {
                o_sc[pos] = val;
                o_idx[pos] = key;
            }
        }
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u) && (c_end <= 16777216);

    for (int i = c_beg + t; i < a_beg; i += 256) {
        uint32_t u = row[i];
        uint32_t hi = u >> 8;
        if (hi > b1) emit(i, (uint16_t)u);
        else if (hi == b1) {
            uint32_t lo = u & 255u;
            dsa_hist_add(s_hist, lo);
            if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)i << 8) | lo);
        }
    }
    for (int i8 = b8_0 + t; i8 < b8_1; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            uint32_t hi0 = u0 >> 8;
            if (hi0 > b1) emit(base + j * 2, (uint16_t)u0);
            else if (hi0 == b1) {
                uint32_t lo0 = u0 & 255u;
                dsa_hist_add(s_hist, lo0);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2) << 8) | lo0);
            }
            uint32_t u1 = w[j] >> 16;
            uint32_t hi1 = u1 >> 8;
            if (hi1 > b1) emit(base + j * 2 + 1, (uint16_t)u1);
            else if (hi1 == b1) {
                uint32_t lo1 = u1 & 255u;
                dsa_hist_add(s_hist, lo1);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2 + 1) << 8) | lo1);
            }
        }
    }
    for (int i = a_end + t; i < c_end; i += 256) {
        uint32_t u = row[i];
        uint32_t hi = u >> 8;
        if (hi > b1) emit(i, (uint16_t)u);
        else if (hi == b1) {
            uint32_t lo = u & 255u;
            dsa_hist_add(s_hist, lo);
            if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)i << 8) | lo);
        }
    }
    __syncthreads();

    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)topk) {
        if (use_cand) {
            uint32_t n_cand = s_cand_cnt;
            for (uint32_t i = (uint32_t)t; i < n_cand; i += 256u) {
                uint32_t pk = s_cand[i];
                uint32_t lo = pk & 255u;
                if (lo > b2) emit((int)(pk >> 8), (uint16_t)((b1 << 8) | lo));
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (uint32_t i = (uint32_t)t; i < n_cand; i += 256u) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    uint32_t pk = s_cand[i];
                    if ((pk & 255u) == b2) emit((int)(pk >> 8), (uint16_t)p16);
                }
            }
        } else {
            for (int i = c_beg + t; i < a_beg; i += 256) {
                uint32_t u = row[i];
                if ((u >> 8) == b1 && u > p16) emit(i, (uint16_t)u);
            }
            for (int i8 = b8_0 + t; i8 < b8_1; i8 += 256) {
                uint4 v = __ldg(row8 + i8);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                int base = i8 << 3;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t u0 = w[j] & 0xffffu;
                    if ((u0 >> 8) == b1 && u0 > p16) emit(base + j * 2, (uint16_t)u0);
                    uint32_t u1 = w[j] >> 16;
                    if ((u1 >> 8) == b1 && u1 > p16) emit(base + j * 2 + 1, (uint16_t)u1);
                }
            }
            for (int i = a_end + t; i < c_end; i += 256) {
                uint32_t u = row[i];
                if ((u >> 8) == b1 && u > p16) emit(i, (uint16_t)u);
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (int i = c_beg + t; i < c_end; i += 256) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    if (row[i] == p16) emit(i, (uint16_t)p16);
                }
            }
        }
    }
    if (use_smem_dir) {
        __syncthreads();
        dsa_bitonic_sort_u32_512(s_out, t);
        if (t < topk) o_dir[t] = s_out[t];
        if (t + 256 < topk) o_dir[t + 256] = s_out[t + 256];
    }
}

__global__ __launch_bounds__(256)
void idx_topk512_multi_stage2_k(
    const uint16_t* __restrict__ part_sc,
    const int32_t* __restrict__ part_idx,
    int* __restrict__ topk_out,
    const int* __restrict__ d_pos,
    int row_off,
    int slot_ctx,
    int comp_ratio,
    int P,
    int topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int sl = d_pos[global_r] + 1;
    if (sl > slot_ctx) sl = slot_ctx;
    int vis = sl / comp_ratio;
    if (vis <= 4096 || vis <= topk) return;

    int P_eff = (vis + 4095) >> 12;
    if (P_eff < 1) P_eff = 1;
    if (P_eff > P) P_eff = P;
    int n_cand = P_eff * topk;
    size_t row_p_off = (size_t)local_r * P * topk;
    const uint16_t* sc = part_sc + row_p_off;
    const int32_t* ki = part_idx + row_p_off;
    int* out = topk_out + (size_t)global_r * topk;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ uint16_t s_sc[2048];
    __shared__ int32_t s_ki[2048];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ int s_out[512];
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    bool use_smem = (topk <= 512);
    bool cache_all = (n_cand <= 2048);
    if (use_smem) {
        s_out[t] = -1;
        s_out[t + 256] = -1;
    }
    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();
    if (cache_all) {
        for (int i = t; i < n_cand; i += 256) {
            int key = __ldg(ki + i);
            uint16_t u = __ldg(sc + i);
            s_ki[i] = key;
            s_sc[i] = u;
            if (key >= 0) dsa_hist_add(s_hist, (uint32_t)u >> 8);
        }
    } else {
        for (int i = t; i < n_cand; i += 256) {
            if (__ldg(ki + i) >= 0) dsa_hist_add(s_hist, (uint32_t)__ldg(sc + i) >> 8);
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit_out = [&](int key) {
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
        if (pos < (uint32_t)topk) {
            if (use_smem) s_out[pos] = key;
            else out[pos] = key;
        }
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u) && (vis <= 16777216);

    if (cache_all) {
        for (int i = t; i < n_cand; i += 256) {
            int key = s_ki[i];
            if (key < 0) continue;
            uint32_t u = s_sc[i];
            uint32_t hi = u >> 8;
            if (hi > b1) {
                emit_out(key);
            } else if (hi == b1) {
                uint32_t lo = u & 255u;
                dsa_hist_add(s_hist, lo);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)key << 8) | lo);
            }
        }
    } else {
        for (int i = t; i < n_cand; i += 256) {
            int key = __ldg(ki + i);
            if (key < 0) continue;
            uint32_t u = __ldg(sc + i);
            uint32_t hi = u >> 8;
            if (hi > b1) {
                emit_out(key);
            } else if (hi == b1) {
                uint32_t lo = u & 255u;
                dsa_hist_add(s_hist, lo);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)key << 8) | lo);
            }
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)topk) {
        if (use_cand) {
            uint32_t n_b1 = s_cand_cnt;
            for (uint32_t i = (uint32_t)t; i < n_b1; i += 256u) {
                uint32_t pk = s_cand[i];
                if ((pk & 255u) > b2) {
                    emit_out((int)(pk >> 8));
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (uint32_t i = (uint32_t)t; i < n_b1; i += 256u) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    uint32_t pk = s_cand[i];
                    if ((pk & 255u) == b2) {
                        emit_out((int)(pk >> 8));
                    }
                }
            }
        } else if (cache_all) {
            for (int i = t; i < n_cand; i += 256) {
                int key = s_ki[i];
                if (key < 0) continue;
                uint32_t u = s_sc[i];
                if ((u >> 8) == b1 && u > p16) {
                    emit_out(key);
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (int i = t; i < n_cand; i += 256) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    int key = s_ki[i];
                    if (key >= 0 && (uint32_t)s_sc[i] == p16) {
                        emit_out(key);
                    }
                }
            }
        } else {
            for (int i = t; i < n_cand; i += 256) {
                int key = __ldg(ki + i);
                if (key < 0) continue;
                uint32_t u = __ldg(sc + i);
                if ((u >> 8) == b1 && u > p16) {
                    emit_out(key);
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (int i = t; i < n_cand; i += 256) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    int key = __ldg(ki + i);
                    if (key >= 0 && (uint32_t)__ldg(sc + i) == p16) {
                        emit_out(key);
                    }
                }
            }
        }
    }
    if (use_smem) {
        __syncthreads();
        dsa_bitonic_sort_u32_512(s_out, t);
        if (t < topk) out[t] = s_out[t];
        if (t + 256 < topk) out[t + 256] = s_out[t + 256];
    }
}

extern "C" void rad_cuda_idx_gather_comp_multi_f16(
    const half* comp_kv,
    half* out_tmp,
    const int* d_bases,
    const int* d_pos,
    int M,
    int comp_ratio,
    int slot_ctx,
    cudaStream_t stream
) {
    if (M <= 0) return;
    idx_gather_comp_multi_f16_k<<<M, 64, 0, stream>>>(
        comp_kv, out_tmp, d_bases, d_pos, M, comp_ratio, slot_ctx
    );
}

extern "C" void rad_cuda_idx_k_norm_rope_scatter_multi_f16(
    const half* k_in,
    const __nv_bfloat16* norm_w,
    half* k_cache,
    const int* d_bases,
    const int* d_pos,
    int M,
    int comp_ratio,
    int slot_ctx,
    int rope_dim,
    float theta,
    int orig_len,
    float eps,
    cudaStream_t stream
) {
    if (M <= 0) return;
    idx_k_norm_rope_scatter_multi_f16_k<<<M, 128, 0, stream>>>(
        k_in, norm_w, k_cache, d_bases, d_pos, M, comp_ratio, slot_ctx, rope_dim, theta, orig_len, eps
    );
}

extern "C" void rad_cuda_idx_score_topk512_multi_f16(
    const half* q_idx,
    const half* k_cache,
    const float* w_idx,
    float* scores_scratch,
    int* topk_out,
    const int* d_bases,
    const int* d_pos,
    int M,
    int slot_ctx,
    int comp_ratio,
    int topk,
    cudaStream_t stream
) {
    if (M <= 0) return;
    int score_stride = ((slot_ctx / comp_ratio) + 63) & ~63;
    int row_blk = 64;
    uint16_t* scores_u16 = reinterpret_cast<uint16_t*>(scores_scratch);
    const uint8_t* k_cache_fp8 = reinterpret_cast<const uint8_t*>(k_cache);
    DsaWs& ws = get_dsa_ws();
    int n_score_ctas = ws.sm_count * 4;
    int max_k_tiles = ((slot_ctx / comp_ratio) + 63) >> 6;
    if (max_k_tiles < 1) max_k_tiles = 1;
    bool can_split_topk = (topk <= 512) && ((slot_ctx / comp_ratio) > 4096);
    for (int off = 0; off < M; off += row_blk) {
        int nr = M - off;
        if (nr > row_blk) nr = row_blk;
        int cta_n = n_score_ctas;
        if (nr <= 8) {
            int est_tiles = nr * max_k_tiles;
            int cap = (est_tiles + 7) >> 3;
            int floor_ctas = (est_tiles >= 48) ? 48 : est_tiles;
            if (cap < floor_ctas) cap = floor_ctas;
            if (cap < 1) cap = 1;
            if (cap < cta_n) cta_n = cap;
        }
        idx_quant_q_fp8_k<<<nr, 256, 0, stream>>>(q_idx, w_idx, ws.q_fp8, ws.q_ws, off, nr);
        idx_build_user_groups_k<<<1, 32, 0, stream>>>(
            d_bases, d_pos, ws.grp_meta, off, nr, slot_ctx, comp_ratio, topk
        );
        idx_score_mma_fp8_multi_k<<<cta_n, 256, 0, stream>>>(
            ws.q_fp8, ws.q_ws, k_cache_fp8, scores_u16, ws.grp_meta, d_pos, off, slot_ctx, comp_ratio, score_stride
        );
        int P = (ws.sm_count * 4) / nr;
        if (P < 2) P = 2;
        if (P > 16) P = 16;
        int max_vis = slot_ctx / comp_ratio;
        int p_max_ctx = (max_vis + 4095) >> 12;
        if (p_max_ctx < 2) p_max_ctx = 2;
        if (P > p_max_ctx) P = p_max_ctx;
        while (nr * P > 768 && P > 2) P--;
        if (can_split_topk && P >= 2) {
            idx_topk512_multi_stage1_k<<<dim3(P, nr), 256, 0, stream>>>(
                scores_u16, ws.p_sc, ws.p_idx, topk_out, d_pos, off, slot_ctx, comp_ratio, score_stride, topk
            );
            idx_topk512_multi_stage2_k<<<nr, 256, 0, stream>>>(
                ws.p_sc, ws.p_idx, topk_out, d_pos, off, slot_ctx, comp_ratio, P, topk
            );
        } else {
            idx_topk512_multi_k<<<nr, 256, 0, stream>>>(
                scores_u16, topk_out, d_pos, off, slot_ctx, comp_ratio, score_stride, topk
            );
        }
    }
}

__global__ __launch_bounds__(256)
void idx_cand_pool_topk_multi_k(
    const uint16_t* __restrict__ scores,
    int* __restrict__ cand_blks_out,
    const int* __restrict__ d_pos,
    int row_off,
    int slot_ctx,
    int comp_ratio,
    int score_stride,
    int topk,
    int cand_topk,
    const uint16_t* __restrict__ blk8_max = nullptr,
    int blk8_stride = 0
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int sl = d_pos[global_r] + 1;
    if (sl > slot_ctx) sl = slot_ctx;
    int vis = sl / comp_ratio;
    int* out = cand_blks_out + (size_t)global_r * cand_topk;

    if (vis <= topk || vis <= cand_topk * 8) {
        if (t == 0) out[0] = -2;
        return;
    }

    int n_blk = (vis + 7) >> 3;
    const uint16_t* row = scores + (size_t)local_r * score_stride;
    const uint16_t* brow = blk8_max ? (blk8_max + (size_t)local_r * blk8_stride) : nullptr;
    auto read_blk = [&](int b) -> uint32_t {
        return brow ? (uint32_t)__ldg(brow + b) : (uint32_t)dsa_blk8_max(row, b, vis);
    };
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();
    for (int b = t; b < n_blk; b += 256) {
        uint32_t u = read_blk(b);
        dsa_hist_add(s_hist, u >> 8);
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)cand_topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit_blk = [&](int blk_idx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        unsigned act = __activemask();
        int lane = threadIdx.x & 31;
        int leader = __ffs((int)act) - 1;
        unsigned base = 0u;
        if (lane == leader) {
            base = atomicAdd(&s_gt_cnt, (uint32_t)__popc(act));
        }
        base = __shfl_sync(act, base, leader);
        uint32_t pos = base + (uint32_t)__popc(act & ((1u << lane) - 1u));
#else
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
#endif
        if (pos < (uint32_t)cand_topk) out[pos] = blk_idx;
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u) && (n_blk <= 16777216);

    for (int b = t; b < n_blk; b += 256) {
        uint32_t u = read_blk(b);
        uint32_t hi = u >> 8;
        if (hi > b1) {
            emit_blk(b);
        } else if (hi == b1) {
            uint32_t lo = u & 255u;
            dsa_hist_add(s_hist, lo);
            if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)b << 8) | lo);
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)cand_topk) {
        if (use_cand) {
            uint32_t n_c = s_cand_cnt;
            for (uint32_t i = (uint32_t)t; i < n_c; i += 256u) {
                uint32_t pk = s_cand[i];
                if ((pk & 255u) > b2) {
                    emit_blk((int)(pk >> 8));
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)cand_topk) {
                for (uint32_t i = (uint32_t)t; i < n_c; i += 256u) {
                    if (s_gt_cnt >= (uint32_t)cand_topk) break;
                    uint32_t pk = s_cand[i];
                    if ((pk & 255u) == b2) {
                        emit_blk((int)(pk >> 8));
                    }
                }
            }
        } else {
            for (int b = t; b < n_blk; b += 256) {
                uint32_t u = read_blk(b);
                if ((u >> 8) == b1 && u > p16) {
                    emit_blk(b);
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)cand_topk) {
                for (int b = t; b < n_blk; b += 256) {
                    if (s_gt_cnt >= (uint32_t)cand_topk) break;
                    if (read_blk(b) == p16) {
                        emit_blk(b);
                    }
                }
            }
        }
    }
    if (cand_topk >= 2 && cand_topk <= 2048 && (cand_topk & (cand_topk - 1)) == 0) {
        __syncthreads();
        int* s_sort = reinterpret_cast<int*>(s_cand);
        for (int i = t; i < cand_topk; i += 256) {
            s_sort[i] = out[i];
        }
        __syncthreads();
        dsa_bitonic_sort_u32_pow2(s_sort, cand_topk, t);
        for (int i = t; i < cand_topk; i += 256) {
            out[i] = s_sort[i];
        }
    }
}

__global__ __launch_bounds__(32)
void idx_build_cand_groups_k(
    const int* __restrict__ d_bases,
    const int* __restrict__ d_pos,
    const int* __restrict__ cand_blks,
    int32_t* __restrict__ grp_meta,
    int row_off,
    int n_rows,
    int slot_ctx,
    int comp_ratio,
    int score_stride,
    int topk,
    int cand_topk
) {
    int lane = threadIdx.x;
    int n_cand_keys = cand_topk * 8;
    __shared__ int s_base[64];
    __shared__ int s_vis[64];
    __shared__ uint8_t s_pooled[64];
    for (int r = lane; r < n_rows; r += 32) {
        int gr = row_off + r;
        int sl = d_pos[gr] + 1;
        if (sl > slot_ctx) sl = slot_ctx;
        int vis = sl / comp_ratio;
        s_vis[r] = vis;
        s_base[r] = d_bases[gr];
        s_pooled[r] = (vis > topk && vis > n_cand_keys && __ldg(cand_blks + (size_t)gr * cand_topk) != -2) ? 1u : 0u;
    }
    __syncwarp();
    if (lane == 0) {
        int ng = 0;
        int total_tiles = 0;
        grp_meta[260] = 0;
        int r = 0;
        while (r < n_rows) {
            if (s_vis[r] <= topk) {
                ++r;
                continue;
            }
            if (s_pooled[r]) {
                reinterpret_cast<int4*>(grp_meta + 4)[ng] = make_int4(r, -1, s_vis[r], s_base[r]);
                total_tiles += (n_cand_keys + 63) >> 6;
                ++ng;
                grp_meta[260 + ng] = total_tiles;
                ++r;
            } else {
                int b = s_base[r];
                int start = r;
                int rk0 = (s_vis[r] < score_stride) ? s_vis[r] : score_stride;
                int vmax = rk0;
                int cnt = 1;
                ++r;
                while (r < n_rows && cnt < 32 && s_vis[r] > topk && !s_pooled[r] && s_base[r] == b) {
                    int rkr = (s_vis[r] < score_stride) ? s_vis[r] : score_stride;
                    if (rkr > vmax) vmax = rkr;
                    ++cnt;
                    ++r;
                }
                reinterpret_cast<int4*>(grp_meta + 4)[ng] = make_int4(start, cnt, vmax, b);
                total_tiles += (vmax + 63) >> 6;
                ++ng;
                grp_meta[260 + ng] = total_tiles;
            }
        }
        grp_meta[0] = ng;
        grp_meta[1] = total_tiles;
    }
}

__global__ __launch_bounds__(256)
void idx_score_cand_fp8_multi_k(
    const uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_ws,
    const uint8_t* __restrict__ k_cache_fp8,
    const int* __restrict__ cand_blks,
    uint16_t* __restrict__ scores_out,
    const int32_t* __restrict__ grp_meta,
    const int* __restrict__ d_pos,
    int row_off,
    int slot_ctx,
    int comp_ratio,
    int score_stride,
    int cand_topk
) {
    int ng = __ldg(grp_meta);
    int total_tiles = __ldg(grp_meta + 1);
    if (ng <= 0 || total_tiles <= 0) return;

    int t_beg = (int)(((int64_t)total_tiles * blockIdx.x) / gridDim.x);
    int t_end = (int)(((int64_t)total_tiles * (blockIdx.x + 1)) / gridDim.x);
    if (t_beg >= t_end) return;

    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;
    int h_base = hg * 16;
    int k_base = wg * 16;
    int r0 = t >> 3;
    int r1 = r0 + 32;
    int c16 = t & 7;
    int n_cand_keys = cand_topk * 8;

    __shared__ alignas(16) uint8_t s_k[64][144];
    __shared__ float s_ks[64];
    __shared__ uint8_t s_ok[64];
    __shared__ alignas(16) uint8_t s_q[2][32][144];
    __shared__ alignas(16) float s_ws[2][32];
    __shared__ float s_part[4][2][16];
    __shared__ int s_vis[32];

    const int32_t* grp_tile_off = grp_meta + 260;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (__ldg(grp_tile_off + mid) <= t_beg) lo = mid;
        else hi = mid - 1;
    }
    int g = lo;
    int ti = t_beg;

    while (ti < t_end) {
        int g_tile0 = __ldg(grp_tile_off + g);
        int g_tile1 = __ldg(grp_tile_off + g + 1);
        int loc_end = (t_end < g_tile1) ? t_end : g_tile1;
        int4 gm = __ldg(reinterpret_cast<const int4*>(grp_meta + 4) + g);
        int start = gm.x;
        bool is_pooled = (gm.y < 0);
        int cnt = is_pooled ? 1 : gm.y;
        int vis_g = gm.z;
        const uint8_t* kc = k_cache_fp8 + (size_t)(gm.w / comp_ratio) * 144ULL;
        const int* row_cb = is_pooled ? (cand_blks + (size_t)(row_off + start) * cand_topk) : nullptr;

        if (!is_pooled) {
            if (t < cnt) {
                int sl = d_pos[row_off + start + t] + 1;
                if (sl > slot_ctx) sl = slot_ctx;
                int vv = sl / comp_ratio;
                s_vis[t] = (vv < score_stride) ? vv : score_stride;
            }
        } else {
            if (t == 0) s_vis[0] = n_cand_keys;
        }
        if (cnt == 1) {
            const uint4* qp = reinterpret_cast<const uint4*>(q_fp8 + (size_t)start * 32 * 128);
            reinterpret_cast<uint4*>(s_q[0][r0])[c16] = __ldg(qp + t);
            if (t < 32) s_ws[0][t] = __ldg(q_ws + (size_t)start * 32 + t);
        }

        auto load_k = [&](int tile_idx, uint4& k0, uint4& k1, float& ks_v, uint8_t& ok_v) {
            if (is_pooled) {
                int blk0 = tile_idx * 8 + (r0 >> 3);
                int b0 = (blk0 < cand_topk) ? __ldg(row_cb + blk0) : -1;
                int cp0 = (b0 >= 0) ? ((b0 << 3) + (r0 & 7)) : vis_g;
                bool ok0 = (cp0 < vis_g);
                int blk1 = tile_idx * 8 + (r1 >> 3);
                int b1 = (blk1 < cand_topk) ? __ldg(row_cb + blk1) : -1;
                int cp1 = (b1 >= 0) ? ((b1 << 3) + (r1 & 7)) : vis_g;
                bool ok1 = (cp1 < vis_g);
                k0 = ok0 ? __ldg(reinterpret_cast<const uint4*>(kc + (size_t)cp0 * 144ULL) + c16) : make_uint4(0u, 0u, 0u, 0u);
                k1 = ok1 ? __ldg(reinterpret_cast<const uint4*>(kc + (size_t)cp1 * 144ULL) + c16) : make_uint4(0u, 0u, 0u, 0u);
                if (t < 64) {
                    int blks = tile_idx * 8 + (t >> 3);
                    int bs = (blks < cand_topk) ? __ldg(row_cb + blks) : -1;
                    int cps = (bs >= 0) ? ((bs << 3) + (t & 7)) : vis_g;
                    bool oks = (cps < vis_g);
                    ks_v = oks ? __ldg(reinterpret_cast<const float*>(kc + (size_t)cps * 144ULL + 128ULL)) : 0.0f;
                    ok_v = oks ? 1u : 0u;
                }
            } else {
                int c0 = tile_idx * 64;
                int cp0 = c0 + r0;
                int cp1 = cp0 + 32;
                k0 = (cp0 < vis_g) ? __ldg(reinterpret_cast<const uint4*>(kc + (size_t)cp0 * 144ULL) + c16) : make_uint4(0u, 0u, 0u, 0u);
                k1 = (cp1 < vis_g) ? __ldg(reinterpret_cast<const uint4*>(kc + (size_t)cp1 * 144ULL) + c16) : make_uint4(0u, 0u, 0u, 0u);
                if (t < 64) {
                    int cp = c0 + t;
                    ks_v = (cp < vis_g) ? __ldg(reinterpret_cast<const float*>(kc + (size_t)cp * 144ULL + 128ULL)) : 0.0f;
                    ok_v = 1u;
                }
            }
        };

        {
            uint4 ik0, ik1;
            float iks = 0.0f;
            uint8_t iok = 0u;
            load_k(ti - g_tile0, ik0, ik1, iks, iok);
            reinterpret_cast<uint4*>(s_k[r0])[c16] = ik0;
            reinterpret_cast<uint4*>(s_k[r1])[c16] = ik1;
            if (t < 64) {
                s_ks[t] = iks;
                s_ok[t] = iok;
            }
        }
        __syncthreads();

        for (int cur = ti; cur < loc_end; ++cur) {
            int tile_idx = cur - g_tile0;
            int c0 = tile_idx * 64;
            bool has_next = (cur + 1 < loc_end);
            uint4 nk0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 nk1 = make_uint4(0u, 0u, 0u, 0u);
            float nks = 0.0f;
            uint8_t nok = 0u;
            if (has_next) {
                load_k(tile_idx + 1, nk0, nk1, nks, nok);
            }

            int u_cur = 0;
            while (u_cur < cnt && c0 >= s_vis[u_cur]) ++u_cur;
            if (u_cur < cnt) {
                int qbuf = 0;
                if (cnt > 1) {
                    int lr0 = start + u_cur;
                    dsa_cp_async16(&s_q[0][r0][c16 * 16], q_fp8 + (size_t)lr0 * 32 * 128 + t * 16, true);
                    if (t < 8) dsa_cp_async16(&s_ws[0][t * 4], q_ws + (size_t)lr0 * 32 + t * 4, true);
                    dsa_cp_async_commit();
                    dsa_cp_async_wait0();
                    __syncthreads();
                }

                while (u_cur < cnt) {
                    int u_nxt = u_cur + 1;
                    while (u_nxt < cnt && c0 >= s_vis[u_nxt]) ++u_nxt;
                    if (u_nxt < cnt) {
                        int nlr = start + u_nxt;
                        dsa_cp_async16(&s_q[qbuf ^ 1][r0][c16 * 16], q_fp8 + (size_t)nlr * 32 * 128 + t * 16, true);
                        if (t < 8) dsa_cp_async16(&s_ws[qbuf ^ 1][t * 4], q_ws + (size_t)nlr * 32 + t * 4, true);
                        dsa_cp_async_commit();
                    }
                    int local_r = start + u_cur;
                    int vis_u = s_vis[u_cur];

                    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
                    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
                    #pragma unroll
                    for (int ks = 0; ks < 128; ks += 32) {
                        int ko0 = ks + tid * 4;
                        int ko1 = ko0 + 16;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id][ko0]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id + 8][ko0]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id][ko1]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[qbuf][h_base + group_id + 8][ko1]);
                        uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko0]);
                        uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko1]);
                        uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko0]);
                        uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko1]);
                        dsa_mma_m16n8k32_e4m3_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
                        dsa_mma_m16n8k32_e4m3_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
                    }

                    float w0 = s_ws[qbuf][h_base + group_id];
                    float w1 = s_ws[qbuf][h_base + group_id + 8];
                    float p0 = w0 * fmaxf(d00, 0.0f) + w1 * fmaxf(d02, 0.0f);
                    float p1 = w0 * fmaxf(d01, 0.0f) + w1 * fmaxf(d03, 0.0f);
                    float p2 = w0 * fmaxf(d10, 0.0f) + w1 * fmaxf(d12, 0.0f);
                    float p3 = w0 * fmaxf(d11, 0.0f) + w1 * fmaxf(d13, 0.0f);
                    p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16);
                    p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16);
                    p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 16);
                    p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 16);
                    p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8);
                    p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8);
                    p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 8);
                    p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 8);
                    p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
                    p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
                    p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 4);
                    p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 4);

                    if (group_id == 0) {
                        s_part[wg][hg][tid * 2] = p0 * s_ks[k_base + tid * 2];
                        s_part[wg][hg][tid * 2 + 1] = p1 * s_ks[k_base + tid * 2 + 1];
                        s_part[wg][hg][8 + tid * 2] = p2 * s_ks[k_base + 8 + tid * 2];
                        s_part[wg][hg][8 + tid * 2 + 1] = p3 * s_ks[k_base + 8 + tid * 2 + 1];
                    }
                    __syncthreads();
                    if (t < 64) {
                        int cp = c0 + t;
                        if (cp < vis_u) {
                            int swg = t >> 4;
                            int sk = t & 15;
                            scores_out[(size_t)local_r * score_stride + cp] = s_ok[t] ? dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]) : 0u;
                        }
                    }
                    if (u_nxt < cnt) {
                        dsa_cp_async_wait0();
                        __syncthreads();
                        qbuf ^= 1;
                    }
                    u_cur = u_nxt;
                }
            }

            if (has_next) {
                reinterpret_cast<uint4*>(s_k[r0])[c16] = nk0;
                reinterpret_cast<uint4*>(s_k[r1])[c16] = nk1;
                if (t < 64) {
                    s_ks[t] = nks;
                    s_ok[t] = nok;
                }
                __syncthreads();
            }
        }
        ti = loc_end;
        ++g;
        if (ti < t_end) __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void idx_topk512_cand_multi_k(
    const uint16_t* __restrict__ scores,
    const int* __restrict__ cand_blks,
    int* __restrict__ topk_out,
    const int* __restrict__ d_pos,
    int row_off,
    int slot_ctx,
    int comp_ratio,
    int score_stride,
    int cand_topk,
    int topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int sl = d_pos[global_r] + 1;
    if (sl > slot_ctx) sl = slot_ctx;
    int vis = sl / comp_ratio;
    int* out = topk_out + (size_t)global_r * topk;

    if (vis <= topk) {
        if (t == 0) out[0] = -2;
        return;
    }

    const int* row_cb = cand_blks + (size_t)global_r * cand_topk;
    int n_cand_keys = cand_topk * 8;
    bool pooled = (vis > n_cand_keys) && (__ldg(row_cb) != -2);
    int n_items = pooled ? n_cand_keys : ((vis < score_stride) ? vis : score_stride);

    auto map_key = [&](int c) -> int {
        if (!pooled) return c;
        int blk_i = c >> 3;
        if (blk_i >= cand_topk) return -1;
        int b = __ldg(row_cb + blk_i);
        if (b < 0) return -1;
        int cp = (b << 3) + (c & 7);
        return (cp < vis) ? cp : -1;
    };

    if (n_items <= topk) {
        for (int i = t; i < topk; i += 256) {
            out[i] = (i < n_items) ? map_key(i) : -1;
        }
        return;
    }

    const uint16_t* row = scores + (size_t)local_r * score_stride;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_cand[2048];
    __shared__ uint32_t s_cand_cnt;
    __shared__ uint32_t s_b1_cnt;
    __shared__ int s_out[512];
    __shared__ uint32_t s_b1;
    __shared__ uint32_t s_b2;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_rem2;
    __shared__ uint32_t s_gt_cnt;

    bool use_smem = (topk <= 512);
    if (use_smem) {
        s_out[t] = -1;
        s_out[t + 256] = -1;
    }
    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();

    int n8 = n_items >> 3;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (int i8 = t; i8 < n8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dsa_hist_add(s_hist, (w[j] >> 8) & 255u);
            dsa_hist_add(s_hist, (w[j] >> 24) & 255u);
        }
    }
    for (int i = (n8 << 3) + t; i < n_items; i += 256) {
        dsa_hist_add(s_hist, (uint32_t)row[i] >> 8);
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, (uint32_t)topk, s_b1, s_rem, t);
    uint32_t b1 = s_b1;
    uint32_t need2 = s_rem;

    auto emit_out = [&](int local_idx) {
        uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
        if (pos < (uint32_t)topk) {
            int key = map_key(local_idx);
            if (use_smem) s_out[pos] = key;
            else out[pos] = key;
        }
    };

    if (t == (int)b1) s_b1_cnt = s_hist[b1];
    s_hist[t] = 0u;
    if (t == 0) s_cand_cnt = 0u;
    __syncthreads();
    bool use_cand = (s_b1_cnt <= 2048u) && (n_items <= 16777216);

    for (int i8 = t; i8 < n8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            uint32_t hi0 = u0 >> 8;
            if (hi0 > b1) {
                emit_out(base + j * 2);
            } else if (hi0 == b1) {
                uint32_t lo0 = u0 & 255u;
                dsa_hist_add(s_hist, lo0);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2) << 8) | lo0);
            }
            uint32_t u1 = w[j] >> 16;
            uint32_t hi1 = u1 >> 8;
            if (hi1 > b1) {
                emit_out(base + j * 2 + 1);
            } else if (hi1 == b1) {
                uint32_t lo1 = u1 & 255u;
                dsa_hist_add(s_hist, lo1);
                if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)(base + j * 2 + 1) << 8) | lo1);
            }
        }
    }
    for (int i = (n8 << 3) + t; i < n_items; i += 256) {
        uint32_t u = row[i];
        uint32_t hi = u >> 8;
        if (hi > b1) {
            emit_out(i);
        } else if (hi == b1) {
            uint32_t lo = u & 255u;
            dsa_hist_add(s_hist, lo);
            if (use_cand) dsa_cand_push(s_cand, &s_cand_cnt, ((uint32_t)i << 8) | lo);
        }
    }
    __syncthreads();
    dsa_hist256_find_bin(s_hist, s_wsum, need2, s_b2, s_rem2, t);
    uint32_t b2 = s_b2;
    uint32_t p16 = (b1 << 8) | b2;
    if (s_gt_cnt < (uint32_t)topk) {
        if (use_cand) {
            uint32_t n_c = s_cand_cnt;
            for (uint32_t i = (uint32_t)t; i < n_c; i += 256u) {
                uint32_t pk = s_cand[i];
                if ((pk & 255u) > b2) {
                    emit_out((int)(pk >> 8));
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (uint32_t i = (uint32_t)t; i < n_c; i += 256u) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    uint32_t pk = s_cand[i];
                    if ((pk & 255u) == b2) {
                        emit_out((int)(pk >> 8));
                    }
                }
            }
        } else {
            for (int i8 = t; i8 < n8; i8 += 256) {
                uint4 v = __ldg(row8 + i8);
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                int base = i8 << 3;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t u0 = w[j] & 0xffffu;
                    if ((u0 >> 8) == b1 && u0 > p16) {
                        emit_out(base + j * 2);
                    }
                    uint32_t u1 = w[j] >> 16;
                    if ((u1 >> 8) == b1 && u1 > p16) {
                        emit_out(base + j * 2 + 1);
                    }
                }
            }
            for (int i = (n8 << 3) + t; i < n_items; i += 256) {
                uint32_t u = row[i];
                if ((u >> 8) == b1 && u > p16) {
                    emit_out(i);
                }
            }
            __syncthreads();
            if (s_gt_cnt < (uint32_t)topk) {
                for (int i = t; i < n_items; i += 256) {
                    if (s_gt_cnt >= (uint32_t)topk) break;
                    if (row[i] == p16) {
                        emit_out(i);
                    }
                }
            }
        }
    }
    if (use_smem) {
        __syncthreads();
        dsa_bitonic_sort_u32_512(s_out, t);
        if (t < topk) out[t] = s_out[t];
        if (t + 256 < topk) out[t + 256] = s_out[t + 256];
    }
}

extern "C" void rad_cuda_idx_score_topk512_cand_multi_f16(
    const half* q_idx,
    const half* k_cache,
    const float* w_idx,
    float* scores_scratch,
    int* topk_out,
    int* cand_blks,
    const int* d_bases,
    const int* d_pos,
    int M,
    int slot_ctx,
    int comp_ratio,
    int topk,
    int cand_mode,
    int cand_topk,
    cudaStream_t stream
) {
    if (M <= 0) return;
    if (comp_ratio < 1) comp_ratio = 1;
    if (cand_mode == 0 || cand_blks == nullptr || cand_topk <= 0 || cand_topk * 8 <= topk || (cand_mode != 1 && cand_mode != 2)) {
        rad_cuda_idx_score_topk512_multi_f16(
            q_idx, k_cache, w_idx, scores_scratch, topk_out,
            d_bases, d_pos, M, slot_ctx, comp_ratio, topk, stream
        );
        return;
    }
    int full_score_stride = ((slot_ctx / comp_ratio) + 63) & ~63;
    int row_blk = 64;
    uint16_t* scores_u16 = reinterpret_cast<uint16_t*>(scores_scratch);
    const uint8_t* k_cache_fp8 = reinterpret_cast<const uint8_t*>(k_cache);
    DsaWs& ws = get_dsa_ws();

    if (cand_mode == 2) {
        int cand_keys = cand_topk * 8;
        int cand_stride = (cand_keys + 63) & ~63;
        if (cand_stride > full_score_stride) cand_stride = full_score_stride;
        int total_tiles = cand_stride >> 6;
        if (total_tiles < 1) total_tiles = 1;
        int target_ctas = ws.sm_count * 4;
        for (int off = 0; off < M; off += row_blk) {
            int nr = M - off;
            if (nr > row_blk) nr = row_blk;
            int cta_n = target_ctas;
            if (nr <= 8) {
                int est_tiles = nr * total_tiles;
                int cap = (est_tiles + 7) >> 3;
                int floor_ctas = (est_tiles >= 48) ? 48 : est_tiles;
                if (cap < floor_ctas) cap = floor_ctas;
                if (cap < 1) cap = 1;
                if (cap < cta_n) cta_n = cap;
            }
            idx_quant_q_fp8_k<<<nr, 256, 0, stream>>>(q_idx, w_idx, ws.q_fp8, ws.q_ws, off, nr);
            idx_build_cand_groups_k<<<1, 32, 0, stream>>>(
                d_bases, d_pos, cand_blks, ws.grp_meta, off, nr, slot_ctx, comp_ratio, cand_stride, topk, cand_topk
            );
            idx_score_cand_fp8_multi_k<<<cta_n, 256, 0, stream>>>(
                ws.q_fp8, ws.q_ws, k_cache_fp8, cand_blks, scores_u16,
                ws.grp_meta, d_pos, off, slot_ctx, comp_ratio, cand_stride, cand_topk
            );
            idx_topk512_cand_multi_k<<<nr, 256, 0, stream>>>(
                scores_u16, cand_blks, topk_out, d_pos, off, slot_ctx, comp_ratio, cand_stride, cand_topk, topk
            );
        }
        return;
    }

    int score_stride = full_score_stride;
    int blk8_stride = score_stride >> 3;
    int n_score_ctas = ws.sm_count * 4;
    int max_k_tiles = ((slot_ctx / comp_ratio) + 63) >> 6;
    if (max_k_tiles < 1) max_k_tiles = 1;
    bool can_split_topk = (topk <= 512) && ((slot_ctx / comp_ratio) > 4096);
    for (int off = 0; off < M; off += row_blk) {
        int nr = M - off;
        if (nr > row_blk) nr = row_blk;
        int cta_n = n_score_ctas;
        if (nr <= 8) {
            int est_tiles = nr * max_k_tiles;
            int cap = (est_tiles + 7) >> 3;
            int floor_ctas = (est_tiles >= 48) ? 48 : est_tiles;
            if (cap < floor_ctas) cap = floor_ctas;
            if (cap < 1) cap = 1;
            if (cap < cta_n) cta_n = cap;
        }
        uint16_t* blk8_ptr = ws.get_blk8((size_t)nr * (size_t)blk8_stride, stream);
        idx_quant_q_fp8_k<<<nr, 256, 0, stream>>>(q_idx, w_idx, ws.q_fp8, ws.q_ws, off, nr);
        idx_build_user_groups_k<<<1, 32, 0, stream>>>(
            d_bases, d_pos, ws.grp_meta, off, nr, slot_ctx, comp_ratio, topk
        );
        idx_score_mma_fp8_multi_k<<<cta_n, 256, 0, stream>>>(
            ws.q_fp8, ws.q_ws, k_cache_fp8, scores_u16, ws.grp_meta, d_pos, off, slot_ctx, comp_ratio, score_stride,
            blk8_ptr, blk8_stride
        );
        idx_cand_pool_topk_multi_k<<<nr, 256, 0, stream>>>(
            scores_u16, cand_blks, d_pos, off, slot_ctx, comp_ratio, score_stride, topk, cand_topk,
            blk8_ptr, blk8_stride
        );
        int P = (ws.sm_count * 4) / nr;
        if (P < 2) P = 2;
        if (P > 16) P = 16;
        int max_vis = slot_ctx / comp_ratio;
        int p_max_ctx = (max_vis + 4095) >> 12;
        if (p_max_ctx < 2) p_max_ctx = 2;
        if (P > p_max_ctx) P = p_max_ctx;
        while (nr * P > 768 && P > 2) P--;
        if (can_split_topk && P >= 2) {
            idx_topk512_multi_stage1_k<<<dim3(P, nr), 256, 0, stream>>>(
                scores_u16, ws.p_sc, ws.p_idx, topk_out, d_pos, off, slot_ctx, comp_ratio, score_stride, topk
            );
            idx_topk512_multi_stage2_k<<<nr, 256, 0, stream>>>(
                ws.p_sc, ws.p_idx, topk_out, d_pos, off, slot_ctx, comp_ratio, P, topk
            );
        } else {
            idx_topk512_multi_k<<<nr, 256, 0, stream>>>(
                scores_u16, topk_out, d_pos, off, slot_ctx, comp_ratio, score_stride, topk
            );
        }
    }
}

extern "C" void rad_cuda_dsa_warmup() {
    (void)get_dsa_ws();
}
