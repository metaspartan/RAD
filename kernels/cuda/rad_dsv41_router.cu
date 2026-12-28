#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

extern "C" void rad_cuda_mhc_cublas_proj_f32(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* hc_fn,
    float* h_coeff,
    int M,
    int D4,
    cudaStream_t stream
);

extern "C" void rad_cuda_janght_get_i8_ptrs(
    cudaStream_t target_stream,
    int8_t** x_i8,
    float** x_sc,
    int32_t** x_sum8
);

__device__ __forceinline__ float4 rtr_bf16x4_to_f4(uint2 u) {
    float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ uint2 rtr_f4_to_bf16x4(float4 v) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&a);
    out.y = *reinterpret_cast<const uint32_t*>(&b);
    return out;
}

__device__ __forceinline__ void router_mma_m16n8k16_f32(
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

__global__ __launch_bounds__(256)
void moe_gate_logits_mma_f16_k(
    const half* __restrict__ x,
    const half* __restrict__ gate_w,
    const float* __restrict__ gate_bias,
    float* __restrict__ raw_scores,
    float* __restrict__ sel_scores,
    int M,
    int n_experts,
    int D
) {
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int e0 = blockIdx.x * 64 + warp * 8;
    int m_base = blockIdx.y * 16;
    if (m_base >= M) return;

    int group_id = lane >> 2;
    int tid = lane & 3;
    int m0 = m_base + group_id;
    int m1 = m0 + 8;
    int k_off0 = tid * 2;
    int k_off1 = k_off0 + 8;
    int e_row = e0 + group_id;
    const half* wr = (e_row < n_experts) ? (gate_w + (size_t)e_row * D) : nullptr;

    __shared__ alignas(16) half s_x[16][16];
    int ld_row = t >> 2;
    int ld_col = (t & 3) * 4;
    int ld_m = m_base + ld_row;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (D > 0) {
        if (ld_row < 16) {
            *reinterpret_cast<uint2*>(&s_x[ld_row][ld_col]) = (ld_m < M)
                ? *reinterpret_cast<const uint2*>(x + (size_t)ld_m * D + ld_col)
                : make_uint2(0u, 0u);
        }
        uint32_t b0 = 0u, b1 = 0u;
        if (e0 < n_experts && wr) {
            b0 = __ldg(reinterpret_cast<const uint32_t*>(wr + k_off0));
            b1 = __ldg(reinterpret_cast<const uint32_t*>(wr + k_off1));
        }
        __syncthreads();
        for (int k = 0; k < D; k += 16) {
            uint2 next_x = make_uint2(0u, 0u);
            uint32_t nb0 = 0u, nb1 = 0u;
            if (k + 16 < D) {
                if (ld_row < 16 && ld_m < M) {
                    next_x = *reinterpret_cast<const uint2*>(x + (size_t)ld_m * D + k + 16 + ld_col);
                }
                if (e0 < n_experts && wr) {
                    nb0 = __ldg(reinterpret_cast<const uint32_t*>(wr + k + 16 + k_off0));
                    nb1 = __ldg(reinterpret_cast<const uint32_t*>(wr + k + 16 + k_off1));
                }
            }
            if (e0 < n_experts) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[group_id][k_off0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[group_id][k_off1]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[group_id + 8][k_off0]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[group_id + 8][k_off1]);
                router_mma_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            if (k + 16 < D) {
                __syncthreads();
                if (ld_row < 16) *reinterpret_cast<uint2*>(&s_x[ld_row][ld_col]) = next_x;
                b0 = nb0;
                b1 = nb1;
                __syncthreads();
            }
        }
    }
    if (e0 >= n_experts) return;

    auto write_sc = [&](int mr, int ec, float v) {
        if (mr < M && ec < n_experts) {
            float sp = (v > 20.0f) ? v : log1pf(expf(v));
            float sc = sqrtf(fmaxf(sp, 0.0f));
            size_t off = (size_t)mr * n_experts + ec;
            raw_scores[off] = sc;
            sel_scores[off] = sc + (gate_bias ? gate_bias[ec] : 0.0f);
        }
    };
    int c0 = e0 + tid * 2;
    write_sc(m0, c0, d0);
    write_sc(m0, c0 + 1, d1);
    write_sc(m1, c0, d2);
    write_sc(m1, c0 + 1, d3);
}

template <int M_TILES>
__global__ __launch_bounds__(256)
void moe_gate_logits_mma_smallm_f16_k(
    const half* __restrict__ x,
    const half* __restrict__ gate_w,
    const float* __restrict__ gate_bias,
    float* __restrict__ raw_scores,
    float* __restrict__ sel_scores,
    int M,
    int n_experts,
    int D
) {
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int e0 = blockIdx.x * 8;
    if (e0 >= n_experts) return;

    int group_id = lane >> 2;
    int tid = lane & 3;
    int k_off0 = tid * 2;
    int k_off1 = k_off0 + 8;
    int e_row = e0 + group_id;
    const half* wr = (e_row < n_experts) ? (gate_w + (size_t)e_row * D) : nullptr;

    int K_tiles = D >> 4;
    int kt_s = (K_tiles * warp) >> 3;
    int kt_e = (K_tiles * (warp + 1)) >> 3;

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    const half* xr0[M_TILES];
    const half* xr1[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + group_id;
        int m1 = m0 + 8;
        xr0[mt] = (m0 < M) ? (x + (size_t)m0 * D) : nullptr;
        xr1[mt] = (m1 < M) ? (x + (size_t)m1 * D) : nullptr;
    }

    for (int kt = kt_s; kt < kt_e; ++kt) {
        int k = kt * 16;
        uint32_t b0 = wr ? __ldg(reinterpret_cast<const uint32_t*>(wr + k + k_off0)) : 0u;
        uint32_t b1 = wr ? __ldg(reinterpret_cast<const uint32_t*>(wr + k + k_off1)) : 0u;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t a0 = xr0[mt] ? __ldg(reinterpret_cast<const uint32_t*>(xr0[mt] + k + k_off0)) : 0u;
            uint32_t a2 = xr0[mt] ? __ldg(reinterpret_cast<const uint32_t*>(xr0[mt] + k + k_off1)) : 0u;
            uint32_t a1 = xr1[mt] ? __ldg(reinterpret_cast<const uint32_t*>(xr1[mt] + k + k_off0)) : 0u;
            uint32_t a3 = xr1[mt] ? __ldg(reinterpret_cast<const uint32_t*>(xr1[mt] + k + k_off1)) : 0u;
            router_mma_m16n8k16_f32(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
        }
    }

    __shared__ float s_acc[8][M_TILES * 16][8];
    int c0 = tid * 2;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m0 = mt * 16 + group_id;
        int m1 = m0 + 8;
        s_acc[warp][m0][c0] = d0[mt];
        s_acc[warp][m0][c0 + 1] = d1[mt];
        s_acc[warp][m1][c0] = d2[mt];
        s_acc[warp][m1][c0 + 1] = d3[mt];
    }
    __syncthreads();

    int total = M_TILES * 128;
    for (int idx = t; idx < total; idx += 256) {
        int mr = idx >> 3;
        int ec = idx & 7;
        int ge = e0 + ec;
        if (mr < M && ge < n_experts) {
            float v = s_acc[0][mr][ec] + s_acc[1][mr][ec] + s_acc[2][mr][ec] + s_acc[3][mr][ec]
                    + s_acc[4][mr][ec] + s_acc[5][mr][ec] + s_acc[6][mr][ec] + s_acc[7][mr][ec];
            float sp = (v > 20.0f) ? v : log1pf(expf(v));
            float sc = sqrtf(fmaxf(sp, 0.0f));
            size_t off = (size_t)mr * n_experts + ge;
            raw_scores[off] = sc;
            sel_scores[off] = sc + (gate_bias ? gate_bias[ge] : 0.0f);
        }
    }
}

__global__ __launch_bounds__(256)
void mhc_coeff_proj_24_8tok_k(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ hc_fn,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    float* __restrict__ h_coeff,
    float* __restrict__ next_pre,
    int M,
    int D4,
    float rms_eps,
    float hc_eps
) {
    int m0 = blockIdx.x * 8;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int c0 = warp * 3;
    int d4_vec = D4 >> 2;
    const uint2* fn4 = reinterpret_cast<const uint2*>(hc_fn);
    const uint2* sr[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        sr[r] = (m0 + r < M) ? reinterpret_cast<const uint2*>(streams + (size_t)(m0 + r) * D4) : nullptr;
    }

    float dot[8][3];
    float ss[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        dot[r][0] = 0.0f; dot[r][1] = 0.0f; dot[r][2] = 0.0f;
        ss[r] = 0.0f;
    }

    for (int i = lane; i < d4_vec; i += 32) {
        float4 w0 = rtr_bf16x4_to_f4(__ldg(fn4 + (size_t)(c0 + 0) * d4_vec + i));
        float4 w1 = rtr_bf16x4_to_f4(__ldg(fn4 + (size_t)(c0 + 1) * d4_vec + i));
        float4 w2 = rtr_bf16x4_to_f4(__ldg(fn4 + (size_t)(c0 + 2) * d4_vec + i));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (sr[r]) {
                float4 x = rtr_bf16x4_to_f4(sr[r][i]);
                if (warp == 0) ss[r] = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss[r]))));
                dot[r][0] = fmaf(x.x, w0.x, fmaf(x.y, w0.y, fmaf(x.z, w0.z, fmaf(x.w, w0.w, dot[r][0]))));
                dot[r][1] = fmaf(x.x, w1.x, fmaf(x.y, w1.y, fmaf(x.z, w1.z, fmaf(x.w, w1.w, dot[r][1]))));
                dot[r][2] = fmaf(x.x, w2.x, fmaf(x.y, w2.y, fmaf(x.z, w2.z, fmaf(x.w, w2.w, dot[r][2]))));
            }
        }
    }

    __shared__ float s_rsqrt[8];
    if (warp == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float sv = ss[r];
            for (int m = 16; m > 0; m >>= 1) sv += __shfl_xor_sync(0xFFFFFFFFu, sv, m);
            if (lane == 0) s_rsqrt[r] = rsqrtf(sv / (float)D4 + rms_eps);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (m0 + r >= M) break;
        float rsq = s_rsqrt[r];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            float d = dot[r][j];
            for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
            if (lane == 0) {
                int c = c0 + j;
                int sc_idx = (c < 4) ? 0 : ((c < 8) ? 1 : 2);
                float val = (d * rsq) * hc_scale[sc_idx] + hc_base[c];
                h_coeff[(size_t)(m0 + r) * 24 + c] = val;
                if (c < 4 && next_pre) {
                    next_pre[(size_t)(m0 + r) * 4 + c] = 1.0f / (1.0f + expf(-val)) + hc_eps;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void mhc_coeff_proj_24_k(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ hc_fn,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    float* __restrict__ h_coeff,
    float* __restrict__ next_pre,
    int D4,
    float rms_eps,
    float hc_eps
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int d4_vec = D4 >> 2;
    const uint2* sr4 = reinterpret_cast<const uint2*>(streams + (size_t)mr * D4);
    const uint2* fn4 = reinterpret_cast<const uint2*>(hc_fn);

    float ss = 0.0f;
    float dot[24];
    #pragma unroll
    for (int c = 0; c < 24; ++c) dot[c] = 0.0f;

    for (int i = t; i < d4_vec; i += blockDim.x) {
        float4 x = rtr_bf16x4_to_f4(sr4[i]);
        ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss))));
        #pragma unroll
        for (int c = 0; c < 24; ++c) {
            float4 w = rtr_bf16x4_to_f4(__ldg(fn4 + (size_t)c * d4_vec + i));
            dot[c] = fmaf(x.x, w.x, fmaf(x.y, w.y, fmaf(x.z, w.z, fmaf(x.w, w.w, dot[c]))));
        }
    }

    __shared__ float sm[25][8];
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[24][warp] = ss;
    #pragma unroll
    for (int c = 0; c < 24; ++c) {
        float d = dot[c];
        for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
        if (lane == 0) sm[c][warp] = d;
    }
    __syncthreads();

    if (t < 24) {
        float vs = sm[24][0] + sm[24][1] + sm[24][2] + sm[24][3]
                 + sm[24][4] + sm[24][5] + sm[24][6] + sm[24][7];
        float vd = sm[t][0] + sm[t][1] + sm[t][2] + sm[t][3]
                 + sm[t][4] + sm[t][5] + sm[t][6] + sm[t][7];
        float rsqrt_v = rsqrtf(vs / (float)D4 + rms_eps);
        int sc_idx = (t < 4) ? 0 : ((t < 8) ? 1 : 2);
        float val = (vd * rsqrt_v) * hc_scale[sc_idx] + hc_base[t];
        h_coeff[(size_t)mr * 24 + t] = val;
        if (t < 4 && next_pre) {
            next_pre[(size_t)mr * 4 + t] = 1.0f / (1.0f + expf(-val)) + hc_eps;
        }
    }
}

__global__ __launch_bounds__(128)
void moe_gate_logits_coal1_f16_k(
    const half* __restrict__ x,
    const half* __restrict__ gate_w,
    const float* __restrict__ gate_bias,
    float* __restrict__ raw_scores,
    float* __restrict__ sel_scores,
    int n_experts,
    int D
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e = blockIdx.x * 4 + warp;
    if (e >= n_experts) return;
    const uint4* w_row = reinterpret_cast<const uint4*>(gate_w + (size_t)e * D);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    int d_u4 = D >> 3;
    float acc = 0.0f;
    for (int k_u4 = lane; k_u4 < d_u4; k_u4 += 32) {
        uint4 wv = __ldg(w_row + k_u4);
        uint4 xv = __ldg(x_u4 + k_u4);
        const half2* wp = reinterpret_cast<const half2*>(&wv);
        const half2* xp = reinterpret_cast<const half2*>(&xv);
        float2 w0 = __half22float2(wp[0]), x0 = __half22float2(xp[0]);
        float2 w1 = __half22float2(wp[1]), x1 = __half22float2(xp[1]);
        float2 w2 = __half22float2(wp[2]), x2 = __half22float2(xp[2]);
        float2 w3 = __half22float2(wp[3]), x3 = __half22float2(xp[3]);
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc));
        acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc));
        acc = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc));
        acc = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        float sp = (acc > 20.0f) ? acc : log1pf(expf(acc));
        float sc = sqrtf(fmaxf(sp, 0.0f));
        raw_scores[e] = sc;
        sel_scores[e] = sc + (gate_bias ? gate_bias[e] : 0.0f);
    }
}

template <int M_MAX>
__global__ __launch_bounds__(256)
void moe_gate_logits_coal_f16_k(
    const half* __restrict__ x,
    const half* __restrict__ gate_w,
    const float* __restrict__ gate_bias,
    float* __restrict__ raw_scores,
    float* __restrict__ sel_scores,
    int M,
    int n_experts,
    int D
) {
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int e = blockIdx.x * 8 + warp;
    const uint4* w_row = (e < n_experts) ? reinterpret_cast<const uint4*>(gate_w + (size_t)e * D) : nullptr;
    __shared__ alignas(16) uint4 s_x[M_MAX][32];
    float acc[M_MAX];
    #pragma unroll
    for (int mr = 0; mr < M_MAX; ++mr) acc[mr] = 0.0f;
    int d_u4 = D >> 3;
    int total_x = M * 32;
    for (int k_u4 = 0; k_u4 < d_u4; k_u4 += 32) {
        for (int idx = t; idx < total_x; idx += 256) {
            int mr = idx >> 5;
            int lc = idx & 31;
            s_x[mr][lc] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)mr * D) + k_u4 + lc);
        }
        __syncthreads();
        if (w_row) {
            uint4 wv = __ldg(w_row + k_u4 + lane);
            const half2* wp = reinterpret_cast<const half2*>(&wv);
            float2 w0 = __half22float2(wp[0]);
            float2 w1 = __half22float2(wp[1]);
            float2 w2 = __half22float2(wp[2]);
            float2 w3 = __half22float2(wp[3]);
            #pragma unroll
            for (int mr = 0; mr < M_MAX; ++mr) {
                if (mr < M) {
                    uint4 xv = s_x[mr][lane];
                    const half2* xp = reinterpret_cast<const half2*>(&xv);
                    float2 x0 = __half22float2(xp[0]);
                    float2 x1 = __half22float2(xp[1]);
                    float2 x2 = __half22float2(xp[2]);
                    float2 x3 = __half22float2(xp[3]);
                    float a = acc[mr];
                    a = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a));
                    a = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a));
                    a = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a));
                    a = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a));
                    acc[mr] = a;
                }
            }
        }
        __syncthreads();
    }
    if (w_row) {
        float gb = gate_bias ? gate_bias[e] : 0.0f;
        #pragma unroll
        for (int mr = 0; mr < M_MAX; ++mr) {
            if (mr < M) {
                float v = acc[mr];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
                if (lane == 0) {
                    float sp = (v > 20.0f) ? v : log1pf(expf(v));
                    float sc = sqrtf(fmaxf(sp, 0.0f));
                    size_t off = (size_t)mr * n_experts + e;
                    raw_scores[off] = sc;
                    sel_scores[off] = sc + gb;
                }
            }
        }
    }
}

__global__ void moe_gate_logits_f16_k(
    const half* __restrict__ x,
    const half* __restrict__ gate_w,
    const float* __restrict__ gate_bias,
    float* __restrict__ raw_scores,
    float* __restrict__ sel_scores,
    int n_experts,
    int D
) {
    int e = blockIdx.x;
    int mr = blockIdx.y;
    if (e >= n_experts) return;
    int t = threadIdx.x;
    const half2* xr2 = reinterpret_cast<const half2*>(x + (size_t)mr * D);
    const half2* we2 = reinterpret_cast<const half2*>(gate_w + (size_t)e * D);
    int d2 = D >> 1;
    float dot = 0.0f;
    for (int i = t; i < d2; i += blockDim.x) {
        float2 xv = __half22float2(xr2[i]);
        float2 wv = __half22float2(we2[i]);
        dot = fmaf(xv.x, wv.x, dot);
        dot = fmaf(xv.y, wv.y, dot);
    }
    int lane = t & 31;
    int warp = t >> 5;
    __shared__ float sm[32];
    for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
    if (lane == 0) sm[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) {
            float sp = (v > 20.0f) ? v : log1pf(expf(v));
            float sc = sqrtf(fmaxf(sp, 0.0f));
            size_t off = (size_t)mr * n_experts + e;
            raw_scores[off] = sc;
            sel_scores[off] = sc + (gate_bias ? gate_bias[e] : 0.0f);
        }
    }
}

__global__ __launch_bounds__(256)
void moe_topk_select_k(
    const float* __restrict__ raw_scores,
    const float* __restrict__ sel_scores,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M,
    int n_experts,
    int top_k,
    float scaling_factor,
    float expert_top_p,
    int keep_first_full,
    int min_k
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int mr = blockIdx.x * 8 + warp;
    if (mr >= M) return;
    const float* rs = raw_scores + (size_t)mr * n_experts;
    const float* ss = sel_scores + (size_t)mr * n_experts;
    int* ids_out = topk_ids + (size_t)mr * top_k;
    float* w_out = topk_weights + (size_t)mr * top_k;

    __shared__ int s_ch[8][8];
    __shared__ float s_wt[8][8];
    if (n_experts <= 384 && top_k <= 8) {
        float v[12];
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            int e = j * 32 + lane;
            v[j] = (e < n_experts) ? ss[e] : -1e30f;
        }
        for (int k = 0; k < top_k; ++k) {
            float bv = -1e30f;
            int bi = 0;
#pragma unroll
            for (int j = 0; j < 12; ++j) {
                int e = j * 32 + lane;
                if (v[j] > bv) {
                    bv = v[j];
                    bi = e;
                }
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            int win_e = __shfl_sync(0xFFFFFFFFu, bi, 0);
#pragma unroll
            for (int j = 0; j < 12; ++j) {
                if (j * 32 + lane == win_e) v[j] = -1e30f;
            }
            if (lane == 0) {
                s_ch[warp][k] = win_e;
                s_wt[warp][k] = rs[win_e];
            }
        }
    } else {
        for (int k = 0; k < top_k; ++k) {
            float bv = -1e30f;
            int bi = 0;
            for (int e = lane; e < n_experts; e += 32) {
                bool used = false;
                for (int p = 0; p < k; ++p) {
                    if (s_ch[warp][p] == e) { used = true; break; }
                }
                if (!used) {
                    float val = ss[e];
                    if (val > bv) {
                        bv = val;
                        bi = e;
                    }
                }
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            int win_e = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (lane == 0) {
                s_ch[warp][k] = win_e;
                s_wt[warp][k] = rs[win_e];
            }
            __syncwarp();
        }
    }
    if (lane == 0) {
        int* chosen = s_ch[warp];
        float* weights = s_wt[warp];
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += weights[k];
        if (expert_top_p > 0.0f && expert_top_p < 0.999f && !(keep_first_full && mr == 0)) {
            for (int i = 1; i < top_k; ++i) {
                float kw = weights[i];
                int ki = chosen[i];
                int j = i - 1;
                while (j >= 0 && weights[j] < kw) {
                    weights[j + 1] = weights[j];
                    chosen[j + 1] = chosen[j];
                    j -= 1;
                }
                weights[j + 1] = kw;
                chosen[j + 1] = ki;
            }
            int mk = (min_k < 1) ? 1 : ((min_k > top_k) ? top_k : min_k);
            float thresh = wsum * expert_top_p;
            float cum = 0.0f;
            float kept_sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                if (k < mk || cum < thresh) {
                    cum += weights[k];
                    kept_sum += weights[k];
                } else {
                    chosen[k] = -1;
                    weights[k] = 0.0f;
                }
            }
            float inv = scaling_factor / fmaxf(kept_sum, 1e-20f);
            for (int k = 0; k < top_k; ++k) {
                ids_out[k] = chosen[k];
                w_out[k] = weights[k] * inv;
            }
        } else {
            float inv = scaling_factor / fmaxf(wsum, 1e-20f);
            for (int k = 0; k < top_k; ++k) {
                ids_out[k] = chosen[k];
                w_out[k] = weights[k] * inv;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void moe_topk_coal_k(
    const float* __restrict__ raw_scores,
    const float* __restrict__ sel_scores,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M,
    int n_experts,
    int top_k,
    float scaling_factor,
    float expert_top_p,
    int coal_k
) {
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    __shared__ int s_ids[32][8];
    __shared__ float s_w[32][8];
    __shared__ float s_imp[512];
    __shared__ unsigned char s_hot[512];
    __shared__ float sw_v[8];
    __shared__ int sw_i[8];
    for (int e = t; e < n_experts; e += 256) {
        s_imp[e] = 0.0f;
        s_hot[e] = 0;
    }
    __syncthreads();

    for (int mr = warp; mr < M; mr += 8) {
        const float* rs = raw_scores + (size_t)mr * n_experts;
        const float* ss = sel_scores + (size_t)mr * n_experts;
        float vals[16];
        int idxs[16];
        int cnt = 0;
        for (int e = lane; e < n_experts; e += 32) {
            vals[cnt] = ss[e];
            idxs[cnt] = e;
            cnt += 1;
        }
        int chosen[8];
        float weights[8];
        for (int k = 0; k < top_k; ++k) {
            float bv = -1e30f;
            int bi = 0;
            for (int j = 0; j < cnt; ++j) {
                if (vals[j] > bv) {
                    bv = vals[j];
                    bi = idxs[j];
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            int win_e = __shfl_sync(0xFFFFFFFFu, bi, 0);
            for (int j = 0; j < cnt; ++j) {
                if (idxs[j] == win_e) vals[j] = -1e30f;
            }
            if (lane == 0) {
                chosen[k] = win_e;
                weights[k] = rs[win_e];
            }
        }
        if (lane == 0) {
            for (int i = 1; i < top_k; ++i) {
                float kw = weights[i];
                int ki = chosen[i];
                int j = i - 1;
                while (j >= 0 && weights[j] < kw) {
                    weights[j + 1] = weights[j];
                    chosen[j + 1] = chosen[j];
                    j -= 1;
                }
                weights[j + 1] = kw;
                chosen[j + 1] = ki;
            }
            for (int k = 0; k < top_k; ++k) {
                s_ids[mr][k] = chosen[k];
                s_w[mr][k] = weights[k];
                float add = weights[k];
                if (mr == 0) add += 100.0f;
                else if (k < 2) add += 40.0f;
                atomicAdd(&s_imp[chosen[k]], add);
            }
        }
    }
    __syncthreads();

    int u_budget = top_k + coal_k * ((M <= 6) ? 1 : ((M <= 11) ? 2 : ((M <= 16) ? 3 : 5)));
    if (u_budget > n_experts) u_budget = n_experts;
    float my_v0 = (t < n_experts && s_imp[t] > 0.0f) ? s_imp[t] : -1e30f;
    float my_v1 = (t + 256 < n_experts && s_imp[t + 256] > 0.0f) ? s_imp[t + 256] : -1e30f;
    for (int u = 0; u < u_budget; ++u) {
        float bv = my_v0;
        int bi = t;
        if (my_v1 > bv) {
            bv = my_v1;
            bi = t + 256;
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sw_v[warp] = bv;
            sw_i[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sw_v[lane] : -1e30f;
            int idx = (lane < 8) ? sw_i[lane] : 0;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, m);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (lane == 0) {
                sw_v[0] = v;
                sw_i[0] = idx;
                if (v > 0.0f) s_hot[idx] = 1;
            }
        }
        __syncthreads();
        if (sw_v[0] <= 0.0f) break;
        if (t == sw_i[0]) my_v0 = -1e30f;
        if (t + 256 == sw_i[0]) my_v1 = -1e30f;
    }
    __syncthreads();

    for (int mr = warp; mr < M; mr += 8) {
        if (lane == 0) {
            int* ids_out = topk_ids + (size_t)mr * top_k;
            float* w_out = topk_weights + (size_t)mr * top_k;
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) wsum += s_w[mr][k];
            if (mr == 0) {
                float inv = scaling_factor / fmaxf(wsum, 1e-20f);
                for (int k = 0; k < top_k; ++k) {
                    ids_out[k] = s_ids[mr][k];
                    w_out[k] = s_w[mr][k] * inv;
                }
            } else {
                float kept_sum = 0.0f;
                int kept_ids[8];
                float kept_w[8];
                for (int k = 0; k < top_k; ++k) {
                    int e = s_ids[mr][k];
                    float w = s_w[mr][k];
                    bool keep = (k < 2) || (s_hot[e] != 0);
                    if (keep) {
                        kept_ids[k] = e;
                        kept_w[k] = w;
                        kept_sum += w;
                    } else {
                        kept_ids[k] = -1;
                        kept_w[k] = 0.0f;
                    }
                }
                float inv = scaling_factor / fmaxf(kept_sum, 1e-20f);
                for (int k = 0; k < top_k; ++k) {
                    ids_out[k] = kept_ids[k];
                    w_out[k] = kept_w[k] * inv;
                }
            }
        }
    }
}

__global__ void mhc_coeff_proj_k(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ hc_fn,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    float* __restrict__ h_coeff,
    float* __restrict__ next_pre,
    int D4,
    float rms_eps,
    float hc_eps
) {
    int c = blockIdx.x;
    int mr = blockIdx.y;
    if (c >= 24) return;
    int t = threadIdx.x;
    const uint2* sr4 = reinterpret_cast<const uint2*>(streams + (size_t)mr * D4);
    const uint2* row4 = reinterpret_cast<const uint2*>(hc_fn + (size_t)c * D4);
    int d4_vec = D4 >> 2;
    float dot = 0.0f;
    float ss = 0.0f;
    for (int i = t; i < d4_vec; i += blockDim.x) {
        float4 x = rtr_bf16x4_to_f4(sr4[i]);
        float4 w = rtr_bf16x4_to_f4(row4[i]);
        ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss))));
        dot = fmaf(x.x, w.x, fmaf(x.y, w.y, fmaf(x.z, w.z, fmaf(x.w, w.w, dot))));
    }
    int lane = t & 31;
    int warp = t >> 5;
    __shared__ float sm_dot[32];
    __shared__ float sm_ss[32];
    for (int m = 16; m > 0; m >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    }
    if (lane == 0) {
        sm_dot[warp] = dot;
        sm_ss[warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        float vd = (lane < (blockDim.x >> 5)) ? sm_dot[lane] : 0.0f;
        float vs = (lane < (blockDim.x >> 5)) ? sm_ss[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) {
            vd += __shfl_xor_sync(0xFFFFFFFFu, vd, m);
            vs += __shfl_xor_sync(0xFFFFFFFFu, vs, m);
        }
        if (lane == 0) {
            float rsqrt_v = rsqrtf(vs / (float)D4 + rms_eps);
            int sc_idx = (c < 4) ? 0 : ((c < 8) ? 1 : 2);
            float val = (vd * rsqrt_v) * hc_scale[sc_idx] + hc_base[c];
            h_coeff[(size_t)mr * 24 + c] = val;
            if (c < 4 && next_pre) {
                next_pre[(size_t)mr * 4 + c] = 1.0f / (1.0f + expf(-val)) + hc_eps;
            }
        }
    }
}

__global__ void mhc_pre_mix_rmsnorm_f16_k(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ prev_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ y_out,
    float* __restrict__ out_rsqrt4,
    int D,
    float eps
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    __shared__ float s_pre[4];
    __shared__ float sm[8];
    __shared__ float sm4[8];
    if (t < 4) {
        if (prev_pre) {
            s_pre[t] = prev_pre[(size_t)mr * 4 + t];
        } else {
            s_pre[t] = (t == 0) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();
    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    int d4 = D >> 2;
    const uint2* sr4 = reinterpret_cast<const uint2*>(streams + (size_t)mr * 4 * D);
    float4 vals[6];
    float ss = 0.0f;
    float ss4 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i4 = t + k * 256;
        if (i4 < d4) {
            float4 a = rtr_bf16x4_to_f4(sr4[0 * d4 + i4]);
            float4 b = rtr_bf16x4_to_f4(sr4[1 * d4 + i4]);
            float4 c = rtr_bf16x4_to_f4(sr4[2 * d4 + i4]);
            float4 d = rtr_bf16x4_to_f4(sr4[3 * d4 + i4]);
            if (out_rsqrt4) {
                ss4 = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss4))));
                ss4 = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ss4))));
                ss4 = fmaf(c.x, c.x, fmaf(c.y, c.y, fmaf(c.z, c.z, fmaf(c.w, c.w, ss4))));
                ss4 = fmaf(d.x, d.x, fmaf(d.y, d.y, fmaf(d.z, d.z, fmaf(d.w, d.w, ss4))));
            }
            float4 v;
            v.x = p0 * a.x + p1 * b.x + p2 * c.x + p3 * d.x;
            v.y = p0 * a.y + p1 * b.y + p2 * c.y + p3 * d.y;
            v.z = p0 * a.z + p1 * b.z + p2 * c.z + p3 * d.z;
            v.w = p0 * a.w + p1 * b.w + p2 * c.w + p3 * d.w;
            vals[k] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }
    for (int i4 = t + 6 * 256; i4 < d4; i4 += 256) {
        float4 a = rtr_bf16x4_to_f4(sr4[0 * d4 + i4]);
        float4 b = rtr_bf16x4_to_f4(sr4[1 * d4 + i4]);
        float4 c = rtr_bf16x4_to_f4(sr4[2 * d4 + i4]);
        float4 d = rtr_bf16x4_to_f4(sr4[3 * d4 + i4]);
        if (out_rsqrt4) {
            ss4 = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ss4))));
            ss4 = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ss4))));
            ss4 = fmaf(c.x, c.x, fmaf(c.y, c.y, fmaf(c.z, c.z, fmaf(c.w, c.w, ss4))));
            ss4 = fmaf(d.x, d.x, fmaf(d.y, d.y, fmaf(d.z, d.z, fmaf(d.w, d.w, ss4))));
        }
        float vx = p0 * a.x + p1 * b.x + p2 * c.x + p3 * d.x;
        float vy = p0 * a.y + p1 * b.y + p2 * c.y + p3 * d.y;
        float vz = p0 * a.z + p1 * b.z + p2 * c.z + p3 * d.z;
        float vw = p0 * a.w + p1 * b.w + p2 * c.w + p3 * d.w;
        ss = fmaf(vx, vx, fmaf(vy, vy, fmaf(vz, vz, fmaf(vw, vw, ss))));
    }
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[warp] = ss;
    if (out_rsqrt4) {
        for (int m = 16; m > 0; m >>= 1) ss4 += __shfl_xor_sync(0xFFFFFFFFu, ss4, m);
        if (lane == 0) sm4[warp] = ss4;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) sm[0] = rsqrtf(v / (float)D + eps);
        if (out_rsqrt4) {
            float v4 = (lane < 8) ? sm4[lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v4 += __shfl_xor_sync(0xFFFFFFFFu, v4, m);
            if (lane == 0) out_rsqrt4[(size_t)mr * 4] = rsqrtf(v4 / (float)(4 * D) + eps);
        }
    }
    __syncthreads();
    float inv = sm[0];
    const uint2* nw2 = reinterpret_cast<const uint2*>(norm_w);
    uint2* y2 = reinterpret_cast<uint2*>(y_out + (size_t)mr * D);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i4 = t + k * 256;
        if (i4 < d4) {
            uint2 wq = __ldg(nw2 + i4);
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
            float4 v = vals[k];
            half2 h01 = __float22half2_rn(make_float2(v.x * inv * w01.x, v.y * inv * w01.y));
            half2 h23 = __float22half2_rn(make_float2(v.z * inv * w23.x, v.w * inv * w23.y));
            uint2 oq;
            oq.x = *reinterpret_cast<const uint32_t*>(&h01);
            oq.y = *reinterpret_cast<const uint32_t*>(&h23);
            y2[i4] = oq;
        }
    }
    for (int i4 = t + 6 * 256; i4 < d4; i4 += 256) {
        float4 a = rtr_bf16x4_to_f4(sr4[0 * d4 + i4]);
        float4 b = rtr_bf16x4_to_f4(sr4[1 * d4 + i4]);
        float4 c = rtr_bf16x4_to_f4(sr4[2 * d4 + i4]);
        float4 d = rtr_bf16x4_to_f4(sr4[3 * d4 + i4]);
        float vx = p0 * a.x + p1 * b.x + p2 * c.x + p3 * d.x;
        float vy = p0 * a.y + p1 * b.y + p2 * c.y + p3 * d.y;
        float vz = p0 * a.z + p1 * b.z + p2 * c.z + p3 * d.z;
        float vw = p0 * a.w + p1 * b.w + p2 * c.w + p3 * d.w;
        uint2 wq = __ldg(nw2 + i4);
        float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
        float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
        half2 h01 = __float22half2_rn(make_float2(vx * inv * w01.x, vy * inv * w01.y));
        half2 h23 = __float22half2_rn(make_float2(vz * inv * w23.x, vw * inv * w23.y));
        uint2 oq;
        oq.x = *reinterpret_cast<const uint32_t*>(&h01);
        oq.y = *reinterpret_cast<const uint32_t*>(&h23);
        y2[i4] = oq;
    }
}

__global__ void mhc_pre_mix_f16_k(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ prev_pre,
    float* __restrict__ branch_in,
    int D
) {
    int mr = blockIdx.y;
    __shared__ float s_pre[4];
    if (threadIdx.x < 4) {
        if (prev_pre) {
            s_pre[threadIdx.x] = prev_pre[(size_t)mr * 4 + threadIdx.x];
        } else {
            s_pre[threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int d4 = D >> 2;
    if (i4 < d4) {
        const uint2* sr4 = reinterpret_cast<const uint2*>(streams + (size_t)mr * 4 * D);
        float4 a = rtr_bf16x4_to_f4(sr4[0 * d4 + i4]);
        float4 b = rtr_bf16x4_to_f4(sr4[1 * d4 + i4]);
        float4 c = rtr_bf16x4_to_f4(sr4[2 * d4 + i4]);
        float4 d = rtr_bf16x4_to_f4(sr4[3 * d4 + i4]);
        float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
        float4 outv;
        outv.x = p0 * a.x + p1 * b.x + p2 * c.x + p3 * d.x;
        outv.y = p0 * a.y + p1 * b.y + p2 * c.y + p3 * d.y;
        outv.z = p0 * a.z + p1 * b.z + p2 * c.z + p3 * d.z;
        outv.w = p0 * a.w + p1 * b.w + p2 * c.w + p3 * d.w;
        reinterpret_cast<float4*>(branch_in + (size_t)mr * D)[i4] = outv;
    }
}

__global__ void argmax_f16_stage1_k(
    const half* __restrict__ logits,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    int N,
    int n_blks
) {
    int mr = blockIdx.y;
    int t = threadIdx.x;
    int base = blockIdx.x * blockDim.x * 4;
    const half* lr = logits + (size_t)mr * N;
    float bv = -1e30f;
    int bi = 0;
    for (int j = 0; j < 4; ++j) {
        int idx = base + j * blockDim.x + t;
        if (idx < N) {
            float v = __half2float(lr[idx]);
            if (v > bv) {
                bv = v;
                bi = idx;
            }
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[t] = bv;
    si[t] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s && sv[t + s] > sv[t]) {
            sv[t] = sv[t + s];
            si[t] = si[t + s];
        }
        __syncthreads();
    }
    if (t == 0) {
        blk_vals[(size_t)mr * n_blks + blockIdx.x] = sv[0];
        blk_ids[(size_t)mr * n_blks + blockIdx.x] = si[0];
    }
}

__global__ void argmax_f16_stage2_k(
    const float* __restrict__ blk_vals,
    const int* __restrict__ blk_ids,
    float* __restrict__ out_val,
    int* __restrict__ out_id,
    int n_blks
) {
    int mr = blockIdx.x;
    int lane = threadIdx.x;
    const float* bv_row = blk_vals + (size_t)mr * n_blks;
    const int* bi_row = blk_ids + (size_t)mr * n_blks;
    float bv = -1e30f;
    int bi = 0;
    for (int i = lane; i < n_blks; i += 32) {
        float v = bv_row[i];
        int id = bi_row[i];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        out_val[mr] = bv;
        out_id[mr] = bi;
    }
}

__global__ void topk32_f16_k(
    const half* __restrict__ logits,
    float* __restrict__ out_vals,
    int* __restrict__ out_ids,
    int N
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    const half* lr = logits + (size_t)mr * N;
    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int ti[4] = {0, 0, 0, 0};
    for (int i = t; i < N; i += 256) {
        float v = __half2float(lr[i]);
        if (v > tv[3]) {
            tv[3] = v;
            ti[3] = i;
            if (tv[3] > tv[2]) { float fv = tv[2]; int fi = ti[2]; tv[2] = tv[3]; ti[2] = ti[3]; tv[3] = fv; ti[3] = fi; }
            if (tv[2] > tv[1]) { float fv = tv[1]; int fi = ti[1]; tv[1] = tv[2]; ti[1] = ti[2]; tv[2] = fv; ti[2] = fi; }
            if (tv[1] > tv[0]) { float fv = tv[0]; int fi = ti[0]; tv[0] = tv[1]; ti[0] = ti[1]; tv[1] = fv; ti[1] = fi; }
        }
    }
    __shared__ float sv[1024];
    __shared__ int si[1024];
    __shared__ float wv[8];
    __shared__ int ws[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[t * 4 + j] = tv[j];
        si[t * 4 + j] = ti[j];
    }
    __syncthreads();
    int lane = t & 31;
    int warp = t >> 5;
    for (int k = 0; k < 32; ++k) {
        float bv = -1e30f;
        int bs = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int idx = t + j * 256;
            float v = sv[idx];
            if (v > bv) {
                bv = v;
                bs = idx;
            }
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, s);
            int os = __shfl_xor_sync(0xFFFFFFFFu, bs, s);
            if (ov > bv || (ov == bv && si[os] < si[bs])) {
                bv = ov;
                bs = os;
            }
        }
        if (lane == 0) {
            wv[warp] = bv;
            ws[warp] = bs;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? wv[lane] : -1e30f;
            int s_idx = (lane < 8) ? ws[lane] : 0;
            #pragma unroll
            for (int s = 4; s > 0; s >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, s);
                int os = __shfl_xor_sync(0xFFFFFFFFu, s_idx, s);
                if (ov > v || (ov == v && si[os] < si[s_idx])) {
                    v = ov;
                    s_idx = os;
                }
            }
            if (lane == 0) {
                out_vals[(size_t)mr * 32 + k] = sv[s_idx];
                out_ids[(size_t)mr * 32 + k] = si[s_idx];
                sv[s_idx] = -1e30f;
            }
        }
        __syncthreads();
    }
}

__global__ void add_f16_k(half* __restrict__ dst, const half* __restrict__ src, int N) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int n2 = N >> 1;
    if (i2 < n2) {
        half2* d2 = reinterpret_cast<half2*>(dst);
        const half2* s2 = reinterpret_cast<const half2*>(src);
        d2[i2] = __hadd2(d2[i2], s2[i2]);
    } else if (i2 == n2 && (N & 1)) {
        dst[N - 1] = __hadd(dst[N - 1], src[N - 1]);
    }
}

extern "C" void rad_cuda_dense_gemm_f16_to_f32(
    const half* x_in,
    const half* w_nk,
    float* y_out_f32,
    int M,
    int K,
    int N,
    cudaStream_t stream
);

__global__ __launch_bounds__(256)
void moe_sqrtsoftplus_bias_k(
    float* __restrict__ raw_scores,
    float* __restrict__ sel_scores,
    const float* __restrict__ gate_bias,
    int M,
    int n_experts
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * n_experts;
    if (idx >= total) return;
    int e = idx % n_experts;
    float v = raw_scores[idx];
    float sp = (v > 20.0f) ? v : log1pf(expf(v));
    float sc = sqrtf(fmaxf(sp, 0.0f));
    raw_scores[idx] = sc;
    sel_scores[idx] = sc + (gate_bias ? gate_bias[e] : 0.0f);
}

template <int MAX_M>
__global__ void __launch_bounds__(160, 4) mhc_coeff_proj_bf16_sk4_k(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ hc_fn,
    float* __restrict__ out_part,
    int M,
    int D4
) {
    int r = blockIdx.x;
    int ks = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int chunk = D4 >> 2;
    int k_base = ks * chunk;
    const __nv_bfloat16* fnr = hc_fn + (size_t)r * D4 + k_base;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int i = tid * 8; i < chunk; i += 160 * 8) {
        uint4 wv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w) : "l"(fnr + i));
#else
        wv = __ldg(reinterpret_cast<const uint4*>(fnr + i));
#endif
        float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        float2 wf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        float2 wf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 hv = __ldg(reinterpret_cast<const uint4*>(streams + (size_t)m * D4 + k_base + i));
                float2 hf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
                float2 hf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
                float2 hf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.z));
                float2 hf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.w));
                float a = acc[m];
                a = fmaf(hf0.x, wf0.x, a);
                a = fmaf(hf0.y, wf0.y, a);
                a = fmaf(hf1.x, wf1.x, a);
                a = fmaf(hf1.y, wf1.y, a);
                a = fmaf(hf2.x, wf2.x, a);
                a = fmaf(hf2.y, wf2.y, a);
                a = fmaf(hf3.x, wf3.x, a);
                a = fmaf(hf3.y, wf3.y, a);
                acc[m] = a;
            }
        }
    }

    __shared__ float s_w[MAX_M][5];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) s_w[m][warp] = v;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        int m = lane;
        float tot = s_w[m][0] + s_w[m][1] + s_w[m][2] + s_w[m][3] + s_w[m][4];
        out_part[((size_t)m * 24 + r) * 4 + ks] = tot;
    }
}

__device__ __forceinline__ uint4 rtr_ld_s_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ void rtr_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__global__ void __launch_bounds__(256, 4) k_build_hc_i8_from_bf16(
    const __nv_bfloat16* __restrict__ hc_fn,
    int8_t* __restrict__ hc_fn_i8,
    float* __restrict__ hc_fn_sc,
    int D4
) {
    int r = blockIdx.x;
    if (r >= 24) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const __nv_bfloat16* wr = hc_fn + (size_t)r * D4;

    float am = 0.0f;
    for (int i = tid * 8; i < D4; i += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(wr + i);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    __shared__ float s_wm[8];
    if (lane == 0) s_wm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_wm[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, off));
        if (lane == 0) {
            s_wm[0] = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
            hc_fn_sc[r] = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    float inv_sc = s_wm[0];
    int8_t* dst = hc_fn_i8 + (size_t)r * D4;
    for (int i = tid * 8; i < D4; i += 256 * 8) {
        uint4 v = *reinterpret_cast<const uint4*>(wr + i);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        int8_t q[8];
        q[0] = (int8_t)max(-127, min(127, __float2int_rn(f0.x * inv_sc)));
        q[1] = (int8_t)max(-127, min(127, __float2int_rn(f0.y * inv_sc)));
        q[2] = (int8_t)max(-127, min(127, __float2int_rn(f1.x * inv_sc)));
        q[3] = (int8_t)max(-127, min(127, __float2int_rn(f1.y * inv_sc)));
        q[4] = (int8_t)max(-127, min(127, __float2int_rn(f2.x * inv_sc)));
        q[5] = (int8_t)max(-127, min(127, __float2int_rn(f2.y * inv_sc)));
        q[6] = (int8_t)max(-127, min(127, __float2int_rn(f3.x * inv_sc)));
        q[7] = (int8_t)max(-127, min(127, __float2int_rn(f3.y * inv_sc)));
        *reinterpret_cast<uint2*>(dst + i) = *reinterpret_cast<const uint2*>(q);
    }
}

template <int M_TILES, bool HALF_M, int NT_PER_CTA>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 6 : ((M_TILES == 2) ? 4 : 3))
k_mhc_fn_gemm_i8_tc_finalize(
    const __nv_bfloat16* __restrict__ h4,
    const int8_t* __restrict__ hc_fn_i8,
    const float* __restrict__ hc_fn_sc,
    float* __restrict__ out_part,
    uint32_t* __restrict__ d_done_cnt,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    float* __restrict__ h_coeff,
    float* __restrict__ next_pre,
    int M,
    float hc_eps
) {
    constexpr int H4 = 20480;
    constexpr int H4_U32 = H4 >> 1;
    constexpr int KS = 48;
    constexpr int TOTAL_W64 = H4 >> 6;
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    uint32_t total_ctas = (3u / (uint32_t)NT_PER_CTA) * (uint32_t)KS;

    int nt = blockIdx.x;
    int ks = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r_base0 = nt * NT_PER_CTA * 8;

    int k_beg = ((ks * TOTAL_W64) / KS) << 6;
    int k_end = (((ks + 1) * TOTAL_W64) / KS) << 6;

    const int8_t* fn_row[NT_PER_CTA];
    #pragma unroll
    for (int ni = 0; ni < NT_PER_CTA; ++ni) {
        fn_row[ni] = hc_fn_i8 + (size_t)(r_base0 + ni * 8 + g) * H4;
    }
    const uint32_t* h4_u32 = reinterpret_cast<const uint32_t*>(h4);

    float acc[NT_PER_CTA][M_TILES][ACC_LEN];
    #pragma unroll
    for (int ni = 0; ni < NT_PER_CTA; ++ni) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            acc[ni][mt][0] = 0.0f; acc[ni][mt][1] = 0.0f;
            if constexpr (!HALF_M) { acc[ni][mt][2] = 0.0f; acc[ni][mt][3] = 0.0f; }
        }
    }

    int k_cur = k_beg + warp * 64;
    uint4 wv_cur[NT_PER_CTA];
    if (k_cur < k_end) {
        #pragma unroll
        for (int ni = 0; ni < NT_PER_CTA; ++ni) {
            wv_cur[ni] = rtr_ld_s_u4(reinterpret_cast<const uint4*>(fn_row[ni] + k_cur) + t);
        }
    }
    for (int k_off = k_cur; k_off < k_end; k_off += 256) {
        int k_nxt = k_off + 256;
        uint4 wv_nxt[NT_PER_CTA];
        if (k_nxt < k_end) {
            #pragma unroll
            for (int ni = 0; ni < NT_PER_CTA; ++ni) {
                wv_nxt[ni] = rtr_ld_s_u4(reinterpret_cast<const uint4*>(fn_row[ni] + k_nxt) + t);
            }
        }
        uint4 wv[NT_PER_CTA];
        #pragma unroll
        for (int ni = 0; ni < NT_PER_CTA; ++ni) {
            wv[ni] = wv_cur[ni];
            wv_cur[ni] = wv_nxt[ni];
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int src = (g << 2) | s;
            uint32_t b0[NT_PER_CTA], b1[NT_PER_CTA];
            #pragma unroll
            for (int ni = 0; ni < NT_PER_CTA; ++ni) {
                uint32_t vx = __shfl_sync(0xffffffffu, wv[ni].x, src);
                uint32_t vy = __shfl_sync(0xffffffffu, wv[ni].y, src);
                uint32_t vz = __shfl_sync(0xffffffffu, wv[ni].z, src);
                uint32_t vw = __shfl_sync(0xffffffffu, wv[ni].w, src);
                uint32_t w_lo = (t < 2) ? vx : vy;
                uint32_t w_hi = (t < 2) ? vz : vw;
                uint32_t p0 = (t & 1) ? (w_lo >> 16) : (w_lo & 0xffffu);
                uint32_t p1 = (t & 1) ? (w_hi >> 16) : (w_hi & 0xffffu);
                __nv_bfloat162 bf0 = __floats2bfloat162_rn(
                    (float)(int8_t)(p0 & 0xffu),
                    (float)(int8_t)((p0 >> 8) & 0xffu)
                );
                __nv_bfloat162 bf1 = __floats2bfloat162_rn(
                    (float)(int8_t)(p1 & 0xffu),
                    (float)(int8_t)((p1 >> 8) & 0xffu)
                );
                b0[ni] = *reinterpret_cast<const uint32_t*>(&bf0);
                b1[ni] = *reinterpret_cast<const uint32_t*>(&bf1);
            }
            int k_u32 = (k_off + s * 16) >> 1;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 16 + g;
                int m1 = m0 + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if (m0 < M) {
                    const uint32_t* xp0 = h4_u32 + (size_t)m0 * H4_U32 + k_u32;
                    a0 = __ldg(xp0 + t);
                    a2 = __ldg(xp0 + 4 + t);
                }
                if constexpr (!HALF_M) {
                    if (m1 < M) {
                        const uint32_t* xp1 = h4_u32 + (size_t)m1 * H4_U32 + k_u32;
                        a1 = __ldg(xp1 + t);
                        a3 = __ldg(xp1 + 4 + t);
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < NT_PER_CTA; ++ni) {
                    float d2_t = 0.0f;
                    float d3_t = 0.0f;
                    if constexpr (!HALF_M) { d2_t = acc[ni][mt][2]; d3_t = acc[ni][mt][3]; }
                    rtr_mma_m16n8k16_bf16(acc[ni][mt][0], acc[ni][mt][1], d2_t, d3_t, a0, a1, a2, a3, b0[ni], b1[ni]);
                    if constexpr (!HALF_M) { acc[ni][mt][2] = d2_t; acc[ni][mt][3] = d3_t; }
                }
            }
        }
    }

    __shared__ float s_red[4][HALF_M ? 8 : 16][NT_PER_CTA * 8];
    __shared__ int s_last;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int ni = 0; ni < NT_PER_CTA; ++ni) {
            s_red[warp][g][ni * 8 + 2 * t + 0] = acc[ni][mt][0];
            s_red[warp][g][ni * 8 + 2 * t + 1] = acc[ni][mt][1];
            if constexpr (!HALF_M) {
                s_red[warp][g + 8][ni * 8 + 2 * t + 0] = acc[ni][mt][2];
                s_red[warp][g + 8][ni * 8 + 2 * t + 1] = acc[ni][mt][3];
            }
        }
        __syncthreads();
        if (warp < NT_PER_CTA) {
            int ni = warp;
            int r0 = r_base0 + ni * 8 + 2 * t;
            int r1 = r0 + 1;
            float sc0 = __ldg(hc_fn_sc + r0);
            float sc1 = __ldg(hc_fn_sc + r1);
            int c0 = ni * 8 + 2 * t;
            int c1 = c0 + 1;
            int m0 = mt * 16 + g;
            int m1 = m0 + 8;
            if (m0 < M) {
                float v0 = ((s_red[0][g][c0] + s_red[1][g][c0]) + (s_red[2][g][c0] + s_red[3][g][c0])) * sc0;
                float v1 = ((s_red[0][g][c1] + s_red[1][g][c1]) + (s_red[2][g][c1] + s_red[3][g][c1])) * sc1;
                out_part[((size_t)m0 * 24 + r0) * KS + ks] = v0;
                out_part[((size_t)m0 * 24 + r1) * KS + ks] = v1;
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    float v2 = ((s_red[0][g + 8][c0] + s_red[1][g + 8][c0]) + (s_red[2][g + 8][c0] + s_red[3][g + 8][c0])) * sc0;
                    float v3 = ((s_red[0][g + 8][c1] + s_red[1][g + 8][c1]) + (s_red[2][g + 8][c1] + s_red[3][g + 8][c1])) * sc1;
                    out_part[((size_t)m1 * 24 + r0) * KS + ks] = v2;
                    out_part[((size_t)m1 * 24 + r1) * KS + ks] = v3;
                }
            }
        }
        if (mt + 1 < M_TILES) __syncthreads();
    }
    if (warp < NT_PER_CTA) __threadfence();
    __syncthreads();
    if (tid == 0) {
        uint32_t done;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(done) : "l"(d_done_cnt) : "memory");
        done += 1u;
        int last = (done == total_ctas) ? 1 : 0;
        if (last) *d_done_cnt = 0u;
        s_last = last;
    }
    __syncthreads();
    if (s_last) {
        for (int m = warp; m < M; m += 4) {
            float rsq = next_pre[(size_t)m * 4];
            float val = 0.0f;
            if (lane < 24) {
                const float4* pp4 = reinterpret_cast<const float4*>(out_part + ((size_t)m * 24 + lane) * KS);
                float sum = 0.0f;
                #pragma unroll
                for (int k = 0; k < KS / 4; ++k) {
                    float4 v4;
                    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v4.x), "=f"(v4.y), "=f"(v4.z), "=f"(v4.w) : "l"(pp4 + k));
                    sum += (v4.x + v4.y) + (v4.z + v4.w);
                }
                int sc_idx = (lane < 4) ? 0 : ((lane < 8) ? 1 : 2);
                val = (sum * rsq) * hc_scale[sc_idx] + hc_base[lane];
                h_coeff[(size_t)m * 24 + lane] = val;
            }
            __syncwarp();
            if (lane < 4) {
                next_pre[(size_t)m * 4 + lane] = 1.0f / (1.0f + expf(-val)) + hc_eps;
            }
        }
    }
}

extern "C" {

void rad_cuda_moe_topk_from_scores(
    const float* raw_scores,
    const float* sel_scores,
    int* topk_ids,
    float* topk_weights,
    int M,
    int n_experts,
    int top_k,
    float scaling_factor,
    float expert_top_p,
    int keep_first_full,
    cudaStream_t stream
) {
    static const int expert_topp_min_k = []() {
        const char* e = std::getenv("RAD_EXPERT_TOPP_MIN_K");
        int v = (e && *e) ? std::atoi(e) : 3;
        return (v < 1) ? 1 : v;
    }();
    if (keep_first_full >= 2 && M >= 2 && M <= 32 && n_experts <= 512 && top_k <= 8) {
        int coal_k = keep_first_full - 1;
        if (coal_k > top_k) coal_k = top_k;
        moe_topk_coal_k<<<1, 256, 0, stream>>>(raw_scores, sel_scores, topk_ids, topk_weights, M, n_experts, top_k, scaling_factor, expert_top_p, coal_k);
    } else {
        moe_topk_select_k<<<(M + 7) / 8, 256, 0, stream>>>(raw_scores, sel_scores, topk_ids, topk_weights, M, n_experts, top_k, scaling_factor, expert_top_p, keep_first_full, expert_topp_min_k);
    }
}

__device__ __forceinline__ void rtr_cp_async16(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#else
    if (valid) {
        *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void rtr_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0u;
    (void)smem_ptr;
#endif
}

__device__ __forceinline__ void rtr_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ __launch_bounds__(128, 2)
void k_moe_router_tc_f16(
    const half* __restrict__ x,
    const half* __restrict__ gate_w,
    float* __restrict__ out_logits,
    int M,
    int E,
    int D
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    int n0 = (int)blockIdx.x * BN;
    int m0 = (int)blockIdx.y * BM;
    if (n0 >= E || m0 >= M) return;

    __shared__ alignas(16) half s_x[2][BM][BK];
    __shared__ alignas(16) half s_w[2][BN][BK];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int la_row = lane & 15;
    int la_half = lane >> 4;
    int lb_row = lane & 7;
    int lb_half = (lane >> 3) & 1;
    int lb_pair = lane >> 4;

    auto swz8 = [](int r, int c8) -> int { return c8 ^ (r & 7); };

    auto load_stage = [&](int st, int k0) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 128;
            int r = idx >> 3;
            int c8 = idx & 7;
            int sc = swz8(r, c8) * 8;
            bool vx = (m0 + r < M);
            bool vw = (n0 + r < E);
            rtr_cp_async16(&s_x[st][r][sc], x + (size_t)(vx ? (m0 + r) : 0) * D + k0 + c8 * 8, vx);
            rtr_cp_async16(&s_w[st][r][sc], gate_w + (size_t)(vw ? (n0 + r) : 0) * D + k0 + c8 * 8, vw);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n");
#endif
    };

    float acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    load_stage(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n");
#endif
    __syncthreads();

    int st = 0;
    for (int k0 = 0; k0 < D; k0 += BK) {
        bool has_next = (k0 + BK < D);
        if (has_next) load_stage(st ^ 1, k0 + BK);

        int ar = warp * 16 + la_row;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3;
            rtr_ldmatrix_x4(a0, a1, a2, a3, &s_x[st][ar][swz8(ar, ks * 2 + la_half) * 8]);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int br = nb * 16 + lb_pair * 8 + lb_row;
                uint32_t b0, b1, b2, b3;
                rtr_ldmatrix_x4(b0, b1, b2, b3, &s_w[st][br][swz8(br, ks * 2 + lb_half) * 8]);
                rtr_mma_m16n8k16_f16(acc[nb * 2 + 0][0], acc[nb * 2 + 0][1], acc[nb * 2 + 0][2], acc[nb * 2 + 0][3], a0, a1, a2, a3, b0, b1);
                rtr_mma_m16n8k16_f16(acc[nb * 2 + 1][0], acc[nb * 2 + 1][1], acc[nb * 2 + 1][2], acc[nb * 2 + 1][3], a0, a1, a2, a3, b2, b3);
            }
        }
        if (has_next) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;\n");
#endif
            __syncthreads();
            st ^= 1;
        }
    }

    int r0 = m0 + warp * 16 + g;
    int r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        int c0 = n0 + ni * 8 + t * 2;
        if (r0 < M) {
            if (c0 + 0 < E) out_logits[(size_t)r0 * E + c0 + 0] = acc[ni][0];
            if (c0 + 1 < E) out_logits[(size_t)r0 * E + c0 + 1] = acc[ni][1];
        }
        if (r1 < M) {
            if (c0 + 0 < E) out_logits[(size_t)r1 * E + c0 + 0] = acc[ni][2];
            if (c0 + 1 < E) out_logits[(size_t)r1 * E + c0 + 1] = acc[ni][3];
        }
    }
}

__global__ __launch_bounds__(256)
void moe_topk_fused_from_logits_k(
    const float* __restrict__ raw_logits,
    const float* __restrict__ gate_bias,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int M,
    int n_experts,
    int top_k,
    float scaling_factor
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int mr = blockIdx.x * 8 + warp;
    if (mr >= M) return;
    const float* rl = raw_logits + (size_t)mr * n_experts;
    int* ids_out = topk_ids + (size_t)mr * top_k;
    float* w_out = topk_weights + (size_t)mr * top_k;

    float s_raw[16];
    float s_sel[16];
    int idxs[16];
    int cnt = 0;
    for (int e = lane; e < n_experts; e += 32) {
        float x = __ldg(rl + e);
        float sp = (x > 20.0f) ? x : log1pf(__expf(x));
        float sc = sqrtf(fmaxf(sp, 0.0f));
        s_raw[cnt] = sc;
        s_sel[cnt] = sc + (gate_bias ? __ldg(gate_bias + e) : 0.0f);
        idxs[cnt] = e;
        cnt += 1;
    }

    int chosen[8];
    float weights[8];
    for (int k = 0; k < top_k; ++k) {
        float bv = -1e30f;
        float br = 0.0f;
        int bi = 0;
        for (int j = 0; j < cnt; ++j) {
            if (s_sel[j] > bv) {
                bv = s_sel[j];
                br = s_raw[j];
                bi = idxs[j];
            }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            float oraw = __shfl_xor_sync(0xFFFFFFFFu, br, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                br = oraw;
                bi = oi;
            }
        }
        int win_e = __shfl_sync(0xFFFFFFFFu, bi, 0);
        for (int j = 0; j < cnt; ++j) {
            if (idxs[j] == win_e) s_sel[j] = -1e30f;
        }
        if (lane == 0) {
            chosen[k] = win_e;
            weights[k] = br;
        }
    }
    if (lane == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += weights[k];
        float inv = scaling_factor / fmaxf(wsum, 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            ids_out[k] = chosen[k];
            w_out[k] = weights[k] * inv;
        }
    }
}

void rad_cuda_moe_route_sqrtsoftplus_topp(
    const half* x,
    const half* gate_w,
    const float* gate_bias,
    float* raw_scores,
    float* sel_scores,
    int* topk_ids,
    float* topk_weights,
    int M,
    int n_experts,
    int D,
    int top_k,
    float scaling_factor,
    float expert_top_p,
    int keep_first_full,
    cudaStream_t stream
) {
    if (M >= 128 && (D % 16) == 0 && expert_top_p >= 0.999f && keep_first_full == 0) {
        rad_cuda_dense_gemm_f16_to_f32(x, gate_w, raw_scores, M, D, n_experts, stream);
        moe_topk_fused_from_logits_k<<<(M + 7) / 8, 256, 0, stream>>>(
            raw_scores, gate_bias, topk_ids, topk_weights, M, n_experts, top_k, scaling_factor
        );
        return;
    }
    if (M >= 128 && (D % 16) == 0) {
        rad_cuda_dense_gemm_f16_to_f32(x, gate_w, raw_scores, M, D, n_experts, stream);
        int tot = M * n_experts;
        moe_sqrtsoftplus_bias_k<<<(tot + 255) / 256, 256, 0, stream>>>(raw_scores, sel_scores, gate_bias, M, n_experts);
    } else if (M > 48 && (D % 16) == 0) {
        dim3 g1((n_experts + 63) / 64, (M + 15) / 16);
        moe_gate_logits_mma_f16_k<<<g1, 256, 0, stream>>>(x, gate_w, gate_bias, raw_scores, sel_scores, M, n_experts, D);
    } else if (M >= 33 && (D % 16) == 0) {
        moe_gate_logits_mma_smallm_f16_k<3><<<(n_experts + 7) / 8, 256, 0, stream>>>(x, gate_w, gate_bias, raw_scores, sel_scores, M, n_experts, D);
    } else if (M >= 17 && (D % 16) == 0) {
        moe_gate_logits_mma_smallm_f16_k<2><<<(n_experts + 7) / 8, 256, 0, stream>>>(x, gate_w, gate_bias, raw_scores, sel_scores, M, n_experts, D);
    } else if (M == 1 && (D & 255) == 0) {
        moe_gate_logits_coal1_f16_k<<<(n_experts + 3) / 4, 128, 0, stream>>>(x, gate_w, gate_bias, raw_scores, sel_scores, n_experts, D);
    } else if (M >= 2 && M <= 16 && (D & 255) == 0) {
        int nb = (n_experts + 7) / 8;
        if (M <= 8) {
            moe_gate_logits_coal_f16_k<8><<<nb, 256, 0, stream>>>(x, gate_w, gate_bias, raw_scores, sel_scores, M, n_experts, D);
        } else {
            moe_gate_logits_coal_f16_k<16><<<nb, 256, 0, stream>>>(x, gate_w, gate_bias, raw_scores, sel_scores, M, n_experts, D);
        }
    } else if (M >= 2 && (D % 16) == 0) {
        moe_gate_logits_mma_smallm_f16_k<1><<<(n_experts + 7) / 8, 256, 0, stream>>>(x, gate_w, gate_bias, raw_scores, sel_scores, M, n_experts, D);
    } else {
        dim3 g1(n_experts, M);
        moe_gate_logits_f16_k<<<g1, 256, 0, stream>>>(x, gate_w, gate_bias, raw_scores, sel_scores, n_experts, D);
    }
    static const int expert_topp_min_k = []() {
        const char* e = std::getenv("RAD_EXPERT_TOPP_MIN_K");
        int v = (e && *e) ? std::atoi(e) : 3;
        return (v < 1) ? 1 : v;
    }();
    if (keep_first_full >= 2 && M >= 2 && M <= 32 && n_experts <= 512 && top_k <= 8) {
        int coal_k = keep_first_full - 1;
        if (coal_k > top_k) coal_k = top_k;
        moe_topk_coal_k<<<1, 256, 0, stream>>>(raw_scores, sel_scores, topk_ids, topk_weights, M, n_experts, top_k, scaling_factor, expert_top_p, coal_k);
    } else {
        moe_topk_select_k<<<(M + 7) / 8, 256, 0, stream>>>(raw_scores, sel_scores, topk_ids, topk_weights, M, n_experts, top_k, scaling_factor, expert_top_p, keep_first_full, expert_topp_min_k);
    }
}

void rad_cuda_moe_route_sqrtsoftplus(
    const half* x,
    const half* gate_w,
    const float* gate_bias,
    float* raw_scores,
    float* sel_scores,
    int* topk_ids,
    float* topk_weights,
    int M,
    int n_experts,
    int D,
    int top_k,
    float scaling_factor,
    cudaStream_t stream
) {
    rad_cuda_moe_route_sqrtsoftplus_topp(
        x, gate_w, gate_bias, raw_scores, sel_scores, topk_ids, topk_weights,
        M, n_experts, D, top_k, scaling_factor, 1.0f, 0, stream
    );
}

__global__ void mhc_sinkhorn_mix_pre_rmsnorm_f16_k(
    __nv_bfloat16* __restrict__ streams,
    const half* __restrict__ branch_out,
    const half* __restrict__ peer_branch_out,
    const float* __restrict__ h_coeff,
    const float* __restrict__ prev_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ y_out,
    float* __restrict__ out_rsqrt4,
    int D,
    int sinkhorn_iters,
    float rms_eps,
    float hc_eps
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    __shared__ float s_post[4];
    __shared__ float s_res[16];
    __shared__ float s_pre[4];
    __shared__ float sm[8];
    __shared__ float sm4[8];
    if (t < 16) {
        const float* hc = h_coeff + (size_t)mr * 24;
        if (t < 4) {
            s_post[t] = 2.0f / (1.0f + expf(-hc[4 + t]));
        }
        float v = hc[8 + t];
        float rmax = v;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFu, rmax, 2));
        v = expf(v - rmax);
        float rs = v;
        rs += __shfl_xor_sync(0xFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFu, rs, 2);
        v = v / rs + hc_eps;
        float cs = v;
        cs += __shfl_xor_sync(0xFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFu, cs, 8);
        v = v / (cs + hc_eps);
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rsum = v;
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 2);
            v = v / (rsum + hc_eps);
            float csum = v;
            csum += __shfl_xor_sync(0xFFFFu, csum, 4);
            csum += __shfl_xor_sync(0xFFFFu, csum, 8);
            v = v / (csum + hc_eps);
        }
        s_res[t] = v;
    }
    if (t < 4) {
        s_pre[t] = prev_pre ? prev_pre[(size_t)mr * 4 + t] : ((t == 0) ? 1.0f : 0.0f);
    }
    __syncthreads();
    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    int d4 = D >> 2;
    uint2* sr4 = reinterpret_cast<uint2*>(streams + (size_t)mr * 4 * D);
    const uint2* bo2 = reinterpret_cast<const uint2*>(branch_out + (size_t)mr * D);
    const uint2* po2 = peer_branch_out ? reinterpret_cast<const uint2*>(peer_branch_out + (size_t)mr * D) : nullptr;
    float4 vals[6];
    float ss = 0.0f;
    float ss4 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i4 = t + k * 256;
        if (i4 < d4) {
            float4 x0 = rtr_bf16x4_to_f4(sr4[0 * d4 + i4]);
            float4 x1 = rtr_bf16x4_to_f4(sr4[1 * d4 + i4]);
            float4 x2 = rtr_bf16x4_to_f4(sr4[2 * d4 + i4]);
            float4 x3 = rtr_bf16x4_to_f4(sr4[3 * d4 + i4]);
            uint2 bq = bo2[i4];
            float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&bq.x));
            float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&bq.y));
            if (po2) {
                uint2 pq = __ldcv(po2 + i4);
                float2 q0 = __half22float2(*reinterpret_cast<const half2*>(&pq.x));
                float2 q1 = __half22float2(*reinterpret_cast<const half2*>(&pq.y));
                b0.x += q0.x; b0.y += q0.y;
                b1.x += q1.x; b1.y += q1.y;
            }
            float4 o0, o1, o2, o3;
            {
                float m0 = s_res[0], m1 = s_res[4], m2 = s_res[8], m3 = s_res[12], sp = s_post[0];
                o0.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
                o0.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
                o0.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
                o0.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
                sr4[0 * d4 + i4] = rtr_f4_to_bf16x4(o0);
            }
            {
                float m0 = s_res[1], m1 = s_res[5], m2 = s_res[9], m3 = s_res[13], sp = s_post[1];
                o1.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
                o1.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
                o1.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
                o1.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
                sr4[1 * d4 + i4] = rtr_f4_to_bf16x4(o1);
            }
            {
                float m0 = s_res[2], m1 = s_res[6], m2 = s_res[10], m3 = s_res[14], sp = s_post[2];
                o2.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
                o2.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
                o2.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
                o2.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
                sr4[2 * d4 + i4] = rtr_f4_to_bf16x4(o2);
            }
            {
                float m0 = s_res[3], m1 = s_res[7], m2 = s_res[11], m3 = s_res[15], sp = s_post[3];
                o3.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
                o3.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
                o3.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
                o3.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
                sr4[3 * d4 + i4] = rtr_f4_to_bf16x4(o3);
            }
            if (out_rsqrt4) {
                ss4 = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, fmaf(o0.w, o0.w, ss4))));
                ss4 = fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, fmaf(o1.w, o1.w, ss4))));
                ss4 = fmaf(o2.x, o2.x, fmaf(o2.y, o2.y, fmaf(o2.z, o2.z, fmaf(o2.w, o2.w, ss4))));
                ss4 = fmaf(o3.x, o3.x, fmaf(o3.y, o3.y, fmaf(o3.z, o3.z, fmaf(o3.w, o3.w, ss4))));
            }
            float4 v;
            v.x = p0 * o0.x + p1 * o1.x + p2 * o2.x + p3 * o3.x;
            v.y = p0 * o0.y + p1 * o1.y + p2 * o2.y + p3 * o3.y;
            v.z = p0 * o0.z + p1 * o1.z + p2 * o2.z + p3 * o3.z;
            v.w = p0 * o0.w + p1 * o1.w + p2 * o2.w + p3 * o3.w;
            vals[k] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[warp] = ss;
    if (out_rsqrt4) {
        for (int m = 16; m > 0; m >>= 1) ss4 += __shfl_xor_sync(0xFFFFFFFFu, ss4, m);
        if (lane == 0) sm4[warp] = ss4;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) sm[0] = rsqrtf(v / (float)D + rms_eps);
        if (out_rsqrt4) {
            float v4 = (lane < 8) ? sm4[lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v4 += __shfl_xor_sync(0xFFFFFFFFu, v4, m);
            if (lane == 0) out_rsqrt4[(size_t)mr * 4] = rsqrtf(v4 / (float)(4 * D) + rms_eps);
        }
    }
    __syncthreads();
    float inv = sm[0];
    const uint2* nw2 = reinterpret_cast<const uint2*>(norm_w);
    uint2* y2 = reinterpret_cast<uint2*>(y_out + (size_t)mr * D);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i4 = t + k * 256;
        if (i4 < d4) {
            uint2 wq = __ldg(nw2 + i4);
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
            float4 v = vals[k];
            half2 h01 = __float22half2_rn(make_float2(v.x * inv * w01.x, v.y * inv * w01.y));
            half2 h23 = __float22half2_rn(make_float2(v.z * inv * w23.x, v.w * inv * w23.y));
            uint2 oq;
            oq.x = *reinterpret_cast<const uint32_t*>(&h01);
            oq.y = *reinterpret_cast<const uint32_t*>(&h23);
            y2[i4] = oq;
        }
    }
}

__global__ void __launch_bounds__(256, 2) mhc_sinkhorn_mix_pre_rmsnorm_proj_f16_k(
    __nv_bfloat16* __restrict__ streams,
    const half* __restrict__ branch_out,
    const half* __restrict__ peer_branch_out,
    const int8_t* __restrict__ hc_fn_i8,
    const float* __restrict__ hc_fn_sc,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    const float* prev_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    float* h_coeff,
    float* next_pre,
    half* __restrict__ y_out,
    int M,
    int sinkhorn_iters,
    float rms_eps,
    float hc_eps
) {
    constexpr int D = 5120;
    constexpr int d4 = 1280;
    int mr0 = blockIdx.x * 2;
    if (mr0 >= M) return;
    int mr1 = mr0 + 1;
    bool has1 = (mr1 < M);
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;

    __shared__ float4 s_vals[2][1280];
    __shared__ float s_dot[2][8][24];
    __shared__ float s_post[2][4];
    __shared__ float s_res[2][16];
    __shared__ float s_pre[2][4];
    __shared__ float sm[2][8];
    __shared__ float sm4[2][8];

    auto init_row_sinkhorn = [&](int r_idx, int mr) {
        const float* hc = h_coeff + (size_t)mr * 24;
        if (lane < 4) {
            s_post[r_idx][lane] = 2.0f / (1.0f + expf(-hc[4 + lane]));
            s_pre[r_idx][lane] = prev_pre ? prev_pre[(size_t)mr * 4 + lane] : ((lane == 0) ? 1.0f : 0.0f);
        }
        float v = hc[8 + lane];
        float rmax = v;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFu, rmax, 2));
        v = expf(v - rmax);
        float rs = v;
        rs += __shfl_xor_sync(0xFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFu, rs, 2);
        v = v / rs + hc_eps;
        float cs = v;
        cs += __shfl_xor_sync(0xFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFu, cs, 8);
        v = v / (cs + hc_eps);
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rsum = v;
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 2);
            v = v / (rsum + hc_eps);
            float csum = v;
            csum += __shfl_xor_sync(0xFFFFu, csum, 4);
            csum += __shfl_xor_sync(0xFFFFu, csum, 8);
            v = v / (csum + hc_eps);
        }
        s_res[r_idx][lane] = v;
    };

    if (warp == 0 && lane < 16) {
        init_row_sinkhorn(0, mr0);
    } else if (has1 && warp == 1 && lane < 16) {
        init_row_sinkhorn(1, mr1);
    }
    __syncthreads();

    float dot0[24];
    float dot1[24];
    #pragma unroll
    for (int c = 0; c < 24; ++c) {
        dot0[c] = 0.0f;
        dot1[c] = 0.0f;
    }
    float ss0 = 0.0f, ss4_0 = 0.0f;
    float ss1 = 0.0f, ss4_1 = 0.0f;
    const uint32_t* hc_fn_i8_u32 = reinterpret_cast<const uint32_t*>(hc_fn_i8);

    auto mix_row = [&](int r_idx, int mr, int i4, float& ss, float& ss4,
                       uint2& ob0, uint2& ob1, uint2& ob2, uint2& ob3) {
        uint2* sr4 = reinterpret_cast<uint2*>(streams + (size_t)mr * 4 * D);
        const uint2* bo2 = reinterpret_cast<const uint2*>(branch_out + (size_t)mr * D);
        const uint2* po2 = peer_branch_out ? reinterpret_cast<const uint2*>(peer_branch_out + (size_t)mr * D) : nullptr;
        float4 x0 = rtr_bf16x4_to_f4(sr4[0 * d4 + i4]);
        float4 x1 = rtr_bf16x4_to_f4(sr4[1 * d4 + i4]);
        float4 x2 = rtr_bf16x4_to_f4(sr4[2 * d4 + i4]);
        float4 x3 = rtr_bf16x4_to_f4(sr4[3 * d4 + i4]);
        uint2 bq = bo2[i4];
        float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&bq.x));
        float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&bq.y));
        if (po2) {
            uint2 pq = __ldcv(po2 + i4);
            float2 q0 = __half22float2(*reinterpret_cast<const half2*>(&pq.x));
            float2 q1 = __half22float2(*reinterpret_cast<const half2*>(&pq.y));
            b0.x += q0.x; b0.y += q0.y;
            b1.x += q1.x; b1.y += q1.y;
        }
        float4 v;
        {
            float m0 = s_res[r_idx][0], m1 = s_res[r_idx][4], m2 = s_res[r_idx][8], m3 = s_res[r_idx][12], sp = s_post[r_idx][0];
            float4 o;
            o.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
            o.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
            o.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
            o.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
            ob0 = rtr_f4_to_bf16x4(o);
            sr4[0 * d4 + i4] = ob0;
            ss4 = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, ss4))));
            float p0 = s_pre[r_idx][0];
            v.x = p0 * o.x; v.y = p0 * o.y; v.z = p0 * o.z; v.w = p0 * o.w;
        }
        {
            float m0 = s_res[r_idx][1], m1 = s_res[r_idx][5], m2 = s_res[r_idx][9], m3 = s_res[r_idx][13], sp = s_post[r_idx][1];
            float4 o;
            o.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
            o.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
            o.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
            o.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
            ob1 = rtr_f4_to_bf16x4(o);
            sr4[1 * d4 + i4] = ob1;
            ss4 = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, ss4))));
            float p1 = s_pre[r_idx][1];
            v.x = fmaf(p1, o.x, v.x); v.y = fmaf(p1, o.y, v.y);
            v.z = fmaf(p1, o.z, v.z); v.w = fmaf(p1, o.w, v.w);
        }
        {
            float m0 = s_res[r_idx][2], m1 = s_res[r_idx][6], m2 = s_res[r_idx][10], m3 = s_res[r_idx][14], sp = s_post[r_idx][2];
            float4 o;
            o.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
            o.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
            o.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
            o.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
            ob2 = rtr_f4_to_bf16x4(o);
            sr4[2 * d4 + i4] = ob2;
            ss4 = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, ss4))));
            float p2 = s_pre[r_idx][2];
            v.x = fmaf(p2, o.x, v.x); v.y = fmaf(p2, o.y, v.y);
            v.z = fmaf(p2, o.z, v.z); v.w = fmaf(p2, o.w, v.w);
        }
        {
            float m0 = s_res[r_idx][3], m1 = s_res[r_idx][7], m2 = s_res[r_idx][11], m3 = s_res[r_idx][15], sp = s_post[r_idx][3];
            float4 o;
            o.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
            o.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
            o.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
            o.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
            ob3 = rtr_f4_to_bf16x4(o);
            sr4[3 * d4 + i4] = ob3;
            ss4 = fmaf(o.x, o.x, fmaf(o.y, o.y, fmaf(o.z, o.z, fmaf(o.w, o.w, ss4))));
            float p3 = s_pre[r_idx][3];
            v.x = fmaf(p3, o.x, v.x); v.y = fmaf(p3, o.y, v.y);
            v.z = fmaf(p3, o.z, v.z); v.w = fmaf(p3, o.w, v.w);
        }
        s_vals[r_idx][i4] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    };

    #pragma unroll 1
    for (int k = 0; k < 5; ++k) {
        int i4 = t + k * 256;
        uint2 b0_0, b0_1, b0_2, b0_3;
        uint2 b1_0 = make_uint2(0u, 0u), b1_1 = make_uint2(0u, 0u);
        uint2 b1_2 = make_uint2(0u, 0u), b1_3 = make_uint2(0u, 0u);
        mix_row(0, mr0, i4, ss0, ss4_0, b0_0, b0_1, b0_2, b0_3);
        if (has1) {
            mix_row(1, mr1, i4, ss1, ss4_1, b1_0, b1_1, b1_2, b1_3);
        }
        auto accum_stream = [&](int s, uint2 u0, uint2 u1) {
            float4 f0 = rtr_bf16x4_to_f4(u0);
            float4 f1 = has1 ? rtr_bf16x4_to_f4(u1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint32_t* w_base = hc_fn_i8_u32 + (size_t)s * d4 + i4;
            #pragma unroll
            for (int c = 0; c < 24; ++c) {
                uint32_t w4 = __ldg(w_base + (size_t)c * D);
                float w0 = (float)(int8_t)(w4 & 0xFFu);
                float w1 = (float)(int8_t)((w4 >> 8) & 0xFFu);
                float w2 = (float)(int8_t)((w4 >> 16) & 0xFFu);
                float w3 = (float)(int8_t)((w4 >> 24) & 0xFFu);
                dot0[c] = fmaf(f0.x, w0, fmaf(f0.y, w1, fmaf(f0.z, w2, fmaf(f0.w, w3, dot0[c]))));
                if (has1) {
                    dot1[c] = fmaf(f1.x, w0, fmaf(f1.y, w1, fmaf(f1.z, w2, fmaf(f1.w, w3, dot1[c]))));
                }
            }
        };
        accum_stream(0, b0_0, b1_0);
        accum_stream(1, b0_1, b1_1);
        accum_stream(2, b0_2, b1_2);
        accum_stream(3, b0_3, b1_3);
    }

    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        ss0 += __shfl_xor_sync(0xFFFFFFFFu, ss0, m);
        ss4_0 += __shfl_xor_sync(0xFFFFFFFFu, ss4_0, m);
    }
    if (lane == 0) {
        sm[0][warp] = ss0;
        sm4[0][warp] = ss4_0;
    }
    if (has1) {
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            ss1 += __shfl_xor_sync(0xFFFFFFFFu, ss1, m);
            ss4_1 += __shfl_xor_sync(0xFFFFFFFFu, ss4_1, m);
        }
        if (lane == 0) {
            sm[1][warp] = ss1;
            sm4[1][warp] = ss4_1;
        }
    }
    #pragma unroll
    for (int c = 0; c < 24; ++c) {
        float d0 = dot0[c];
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, m);
        if (lane == 0) s_dot[0][warp][c] = d0;
        if (has1) {
            float d1 = dot1[c];
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, m);
            if (lane == 0) s_dot[1][warp][c] = d1;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float v0 = (lane < 8) ? sm[0][lane] : 0.0f;
        float v4_0 = (lane < 8) ? sm4[0][lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, m);
            v4_0 += __shfl_xor_sync(0xFFFFFFFFu, v4_0, m);
        }
        if (lane == 0) {
            sm[0][0] = rsqrtf(v0 / (float)D + rms_eps);
            sm4[0][0] = rsqrtf(v4_0 / (float)(4 * D) + rms_eps);
        }
        if (has1) {
            float v1 = (lane < 8) ? sm[1][lane] : 0.0f;
            float v4_1 = (lane < 8) ? sm4[1][lane] : 0.0f;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, m);
                v4_1 += __shfl_xor_sync(0xFFFFFFFFu, v4_1, m);
            }
            if (lane == 0) {
                sm[1][0] = rsqrtf(v1 / (float)D + rms_eps);
                sm4[1][0] = rsqrtf(v4_1 / (float)(4 * D) + rms_eps);
            }
        }
    }
    __syncthreads();

    if (t < 24) {
        float sum0 = ((s_dot[0][0][t] + s_dot[0][1][t]) + (s_dot[0][2][t] + s_dot[0][3][t]))
                   + ((s_dot[0][4][t] + s_dot[0][5][t]) + (s_dot[0][6][t] + s_dot[0][7][t]));
        float rsq0 = sm4[0][0];
        int sc_idx = (t < 4) ? 0 : ((t < 8) ? 1 : 2);
        float val0 = (sum0 * __ldg(hc_fn_sc + t) * rsq0) * __ldg(hc_scale + sc_idx) + __ldg(hc_base + t);
        h_coeff[(size_t)mr0 * 24 + t] = val0;
        if (t < 4 && next_pre) {
            next_pre[(size_t)mr0 * 4 + t] = 1.0f / (1.0f + expf(-val0)) + hc_eps;
        }
    } else if (has1 && t >= 32 && t < 56) {
        int c = t - 32;
        float sum1 = ((s_dot[1][0][c] + s_dot[1][1][c]) + (s_dot[1][2][c] + s_dot[1][3][c]))
                   + ((s_dot[1][4][c] + s_dot[1][5][c]) + (s_dot[1][6][c] + s_dot[1][7][c]));
        float rsq1 = sm4[1][0];
        int sc_idx = (c < 4) ? 0 : ((c < 8) ? 1 : 2);
        float val1 = (sum1 * __ldg(hc_fn_sc + c) * rsq1) * __ldg(hc_scale + sc_idx) + __ldg(hc_base + c);
        h_coeff[(size_t)mr1 * 24 + c] = val1;
        if (c < 4 && next_pre) {
            next_pre[(size_t)mr1 * 4 + c] = 1.0f / (1.0f + expf(-val1)) + hc_eps;
        }
    }

    float inv0 = sm[0][0];
    float inv1 = has1 ? sm[1][0] : 0.0f;
    const uint2* nw2 = reinterpret_cast<const uint2*>(norm_w);
    uint2* y2_0 = reinterpret_cast<uint2*>(y_out + (size_t)mr0 * D);
    uint2* y2_1 = has1 ? reinterpret_cast<uint2*>(y_out + (size_t)mr1 * D) : nullptr;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        int i4 = t + k * 256;
        uint2 wq = __ldg(nw2 + i4);
        float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
        float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
        {
            float4 v = s_vals[0][i4];
            half2 h01 = __float22half2_rn(make_float2(v.x * inv0 * w01.x, v.y * inv0 * w01.y));
            half2 h23 = __float22half2_rn(make_float2(v.z * inv0 * w23.x, v.w * inv0 * w23.y));
            uint2 oq;
            oq.x = *reinterpret_cast<const uint32_t*>(&h01);
            oq.y = *reinterpret_cast<const uint32_t*>(&h23);
            y2_0[i4] = oq;
        }
        if (has1) {
            float4 v = s_vals[1][i4];
            half2 h01 = __float22half2_rn(make_float2(v.x * inv1 * w01.x, v.y * inv1 * w01.y));
            half2 h23 = __float22half2_rn(make_float2(v.z * inv1 * w23.x, v.w * inv1 * w23.y));
            uint2 oq;
            oq.x = *reinterpret_cast<const uint32_t*>(&h01);
            oq.y = *reinterpret_cast<const uint32_t*>(&h23);
            y2_1[i4] = oq;
        }
    }
}

__global__ void mhc_sinkhorn_mix_pre_rmsnorm_i8_f16_k(
    __nv_bfloat16* __restrict__ streams,
    const half* __restrict__ branch_out,
    const half* __restrict__ peer_branch_out,
    const float* __restrict__ h_coeff,
    const float* __restrict__ prev_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ y_out,
    float* __restrict__ out_rsqrt4,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int32_t* __restrict__ out_sum8,
    int8_t* __restrict__ out_row_i8,
    float* __restrict__ out_row_sc,
    int D,
    int sinkhorn_iters,
    float rms_eps,
    float hc_eps
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    __shared__ float s_post[4];
    __shared__ float s_res[16];
    __shared__ float s_pre[4];
    __shared__ float sm[8];
    __shared__ float sm4[8];
    if (t < 16) {
        const float* hc = h_coeff + (size_t)mr * 24;
        if (t < 4) {
            s_post[t] = 2.0f / (1.0f + expf(-hc[4 + t]));
        }
        float v = hc[8 + t];
        float rmax = v;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFu, rmax, 2));
        v = expf(v - rmax);
        float rs = v;
        rs += __shfl_xor_sync(0xFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFu, rs, 2);
        v = v / rs + hc_eps;
        float cs = v;
        cs += __shfl_xor_sync(0xFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFu, cs, 8);
        v = v / (cs + hc_eps);
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rsum = v;
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 2);
            v = v / (rsum + hc_eps);
            float csum = v;
            csum += __shfl_xor_sync(0xFFFFu, csum, 4);
            csum += __shfl_xor_sync(0xFFFFu, csum, 8);
            v = v / (csum + hc_eps);
        }
        s_res[t] = v;
    }
    if (t < 4) {
        s_pre[t] = prev_pre ? prev_pre[(size_t)mr * 4 + t] : ((t == 0) ? 1.0f : 0.0f);
    }
    __syncthreads();
    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    int d4 = D >> 2;
    uint2* sr4 = reinterpret_cast<uint2*>(streams + (size_t)mr * 4 * D);
    const uint2* bo2 = reinterpret_cast<const uint2*>(branch_out + (size_t)mr * D);
    const uint2* po2 = peer_branch_out ? reinterpret_cast<const uint2*>(peer_branch_out + (size_t)mr * D) : nullptr;
    float4 vals[6];
    float ss = 0.0f;
    float ss4 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i4 = t + k * 256;
        if (i4 < d4) {
            float4 x0 = rtr_bf16x4_to_f4(sr4[0 * d4 + i4]);
            float4 x1 = rtr_bf16x4_to_f4(sr4[1 * d4 + i4]);
            float4 x2 = rtr_bf16x4_to_f4(sr4[2 * d4 + i4]);
            float4 x3 = rtr_bf16x4_to_f4(sr4[3 * d4 + i4]);
            uint2 bq = bo2[i4];
            float2 b0 = __half22float2(*reinterpret_cast<const half2*>(&bq.x));
            float2 b1 = __half22float2(*reinterpret_cast<const half2*>(&bq.y));
            if (po2) {
                uint2 pq = __ldcv(po2 + i4);
                float2 q0 = __half22float2(*reinterpret_cast<const half2*>(&pq.x));
                float2 q1 = __half22float2(*reinterpret_cast<const half2*>(&pq.y));
                b0.x += q0.x; b0.y += q0.y;
                b1.x += q1.x; b1.y += q1.y;
            }
            float4 o0, o1, o2, o3;
            {
                float m0 = s_res[0], m1 = s_res[4], m2 = s_res[8], m3 = s_res[12], sp = s_post[0];
                o0.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
                o0.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
                o0.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
                o0.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
                sr4[0 * d4 + i4] = rtr_f4_to_bf16x4(o0);
            }
            {
                float m0 = s_res[1], m1 = s_res[5], m2 = s_res[9], m3 = s_res[13], sp = s_post[1];
                o1.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
                o1.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
                o1.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
                o1.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
                sr4[1 * d4 + i4] = rtr_f4_to_bf16x4(o1);
            }
            {
                float m0 = s_res[2], m1 = s_res[6], m2 = s_res[10], m3 = s_res[14], sp = s_post[2];
                o2.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
                o2.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
                o2.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
                o2.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
                sr4[2 * d4 + i4] = rtr_f4_to_bf16x4(o2);
            }
            {
                float m0 = s_res[3], m1 = s_res[7], m2 = s_res[11], m3 = s_res[15], sp = s_post[3];
                o3.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
                o3.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
                o3.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
                o3.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
                sr4[3 * d4 + i4] = rtr_f4_to_bf16x4(o3);
            }
            if (out_rsqrt4) {
                ss4 = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, fmaf(o0.w, o0.w, ss4))));
                ss4 = fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, fmaf(o1.w, o1.w, ss4))));
                ss4 = fmaf(o2.x, o2.x, fmaf(o2.y, o2.y, fmaf(o2.z, o2.z, fmaf(o2.w, o2.w, ss4))));
                ss4 = fmaf(o3.x, o3.x, fmaf(o3.y, o3.y, fmaf(o3.z, o3.z, fmaf(o3.w, o3.w, ss4))));
            }
            float4 v;
            v.x = p0 * o0.x + p1 * o1.x + p2 * o2.x + p3 * o3.x;
            v.y = p0 * o0.y + p1 * o1.y + p2 * o2.y + p3 * o3.y;
            v.z = p0 * o0.z + p1 * o1.z + p2 * o2.z + p3 * o3.z;
            v.w = p0 * o0.w + p1 * o1.w + p2 * o2.w + p3 * o3.w;
            vals[k] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[warp] = ss;
    if (out_rsqrt4) {
        for (int m = 16; m > 0; m >>= 1) ss4 += __shfl_xor_sync(0xFFFFFFFFu, ss4, m);
        if (lane == 0) sm4[warp] = ss4;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) sm[0] = rsqrtf(v / (float)D + rms_eps);
        if (out_rsqrt4) {
            float v4 = (lane < 8) ? sm4[lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v4 += __shfl_xor_sync(0xFFFFFFFFu, v4, m);
            if (lane == 0) out_rsqrt4[(size_t)mr * 4] = rsqrtf(v4 / (float)(4 * D) + rms_eps);
        }
    }
    __syncthreads();
    float inv = sm[0];
    const uint2* nw2 = reinterpret_cast<const uint2*>(norm_w);
    uint2* y2 = reinterpret_cast<uint2*>(y_out + (size_t)mr * D);
    int lane8 = t & 7;
    int D_blk = D >> 5;
    uint2 rh[6];
    float row_am = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i4 = t + k * 256;
        if (i4 < d4) {
            uint2 wq = __ldg(nw2 + i4);
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
            float4 v = vals[k];
            half2 h01 = __float22half2_rn(make_float2(v.x * inv * w01.x, v.y * inv * w01.y));
            half2 h23 = __float22half2_rn(make_float2(v.z * inv * w23.x, v.w * inv * w23.y));
            uint2 oq;
            oq.x = *reinterpret_cast<const uint32_t*>(&h01);
            oq.y = *reinterpret_cast<const uint32_t*>(&h23);
            y2[i4] = oq;
            rh[k] = oq;
            float f0 = __half2float(__low2half(h01));
            float f1 = __half2float(__high2half(h01));
            float f2 = __half2float(__low2half(h23));
            float f3 = __half2float(__high2half(h23));
            float am4 = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
            row_am = fmaxf(row_am, am4);
            float amax = am4;
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            float inv_q = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            int q0 = (int)rintf(fminf(fmaxf(f0 * inv_q, -127.0f), 127.0f));
            int q1 = (int)rintf(fminf(fmaxf(f1 * inv_q, -127.0f), 127.0f));
            int q2 = (int)rintf(fminf(fmaxf(f2 * inv_q, -127.0f), 127.0f));
            int q3 = (int)rintf(fminf(fmaxf(f3 * inv_q, -127.0f), 127.0f));
            int kb = i4 >> 3;
            int8_t* dst = out_i8 + (size_t)mr * D + (size_t)kb * 32;
            uint16_t eo_e = (uint16_t)(((uint32_t)(uint8_t)(int8_t)q0) | (((uint32_t)(uint8_t)(int8_t)q2) << 8));
            uint16_t eo_o = (uint16_t)(((uint32_t)(uint8_t)(int8_t)q1) | (((uint32_t)(uint8_t)(int8_t)q3) << 8));
            reinterpret_cast<uint16_t*>(dst)[lane8] = eo_e;
            reinterpret_cast<uint16_t*>(dst + 16)[lane8] = eo_o;
            int qsum = q0 + q1 + q2 + q3;
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
            if (lane8 == 0) {
                out_sc[(size_t)mr * D_blk + kb] = sc;
                out_sum8[(size_t)mr * D_blk + kb] = qsum * 8;
            }
        }
    }
    if (out_row_i8 != nullptr && out_row_sc != nullptr) {
        for (int m = 16; m > 0; m >>= 1) row_am = fmaxf(row_am, __shfl_xor_sync(0xFFFFFFFFu, row_am, m));
        if (lane == 0) sm[warp] = row_am;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? sm[lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) tot = fmaxf(tot, __shfl_xor_sync(0xFFFFFFFFu, tot, m));
            if (lane == 0) {
                sm[0] = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
                out_row_sc[mr] = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 0.0f;
            }
        }
        __syncthreads();
        float inv_r = sm[0];
        uint32_t* rdst = reinterpret_cast<uint32_t*>(out_row_i8 + (size_t)mr * D);
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int i4 = t + k * 256;
            if (i4 < d4) {
                uint2 oq = rh[k];
                float2 fa = __half22float2(*reinterpret_cast<const half2*>(&oq.x));
                float2 fb = __half22float2(*reinterpret_cast<const half2*>(&oq.y));
                int8_t q0 = (int8_t)max(-127, min(127, __float2int_rn(fa.x * inv_r)));
                int8_t q1 = (int8_t)max(-127, min(127, __float2int_rn(fa.y * inv_r)));
                int8_t q2 = (int8_t)max(-127, min(127, __float2int_rn(fb.x * inv_r)));
                int8_t q3 = (int8_t)max(-127, min(127, __float2int_rn(fb.y * inv_r)));
                uint32_t pk = (uint32_t)(uint8_t)q0
                            | ((uint32_t)(uint8_t)q1 << 8)
                            | ((uint32_t)(uint8_t)q2 << 16)
                            | ((uint32_t)(uint8_t)q3 << 24);
                rdst[i4] = pk;
            }
        }
    }
}

__global__ __launch_bounds__(192)
void mhc_coeff_finalize_k(
    float* __restrict__ h_coeff,
    float* __restrict__ next_pre,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    int M,
    float hc_eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int mr = idx / 24;
    int c = idx - mr * 24;
    float val = 0.0f;
    if (mr < M) {
        float rsq = next_pre[(size_t)mr * 4];
        int sc_idx = (c < 4) ? 0 : ((c < 8) ? 1 : 2);
        val = (h_coeff[idx] * rsq) * hc_scale[sc_idx] + hc_base[c];
        h_coeff[idx] = val;
    }
    __syncthreads();
    if (mr < M && c < 4) {
        next_pre[(size_t)mr * 4 + c] = 1.0f / (1.0f + expf(-val)) + hc_eps;
    }
}

__global__ __launch_bounds__(256)
void mhc_streams_rsqrt_only_k(
    const __nv_bfloat16* __restrict__ streams,
    float* __restrict__ out_rsqrt4,
    int D4,
    float rms_eps
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    int d4_vec = D4 >> 2;
    const uint2* sr4 = reinterpret_cast<const uint2*>(streams + (size_t)mr * D4);
    float ss = 0.0f;
    for (int i = t; i < d4_vec; i += 256) {
        float4 x = rtr_bf16x4_to_f4(sr4[i]);
        ss = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss))));
    }
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) out_rsqrt4[(size_t)mr * 4] = rsqrtf(v / (float)D4 + rms_eps);
    }
}

}

template <int R_CTA>
__global__ void __launch_bounds__(512, 1) mhc_sinkhorn_mix_pre_rmsnorm_proj_r_f16_k(
    __nv_bfloat16* __restrict__ streams,
    const half* __restrict__ branch_out,
    const half* __restrict__ peer_branch_out,
    const int8_t* __restrict__ hc_fn_i8,
    const float* __restrict__ hc_fn_sc,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    const float* prev_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    float* h_coeff,
    float* next_pre,
    half* __restrict__ y_out,
    int M,
    int sinkhorn_iters,
    float rms_eps,
    float hc_eps
) {
    constexpr int D = 5120;
    constexpr int d2 = 2560;
    int mr0 = blockIdx.x * R_CTA;
    if (mr0 >= M) return;
    int n_rows = M - mr0;
    if (n_rows > R_CTA) n_rows = R_CTA;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int cg = warp & 7;
    int kh = warp >> 3;

    __shared__ float s_post[R_CTA][4];
    __shared__ float s_res[R_CTA][16];
    __shared__ float s_pre[R_CTA][4];
    __shared__ float sm[R_CTA][16];
    __shared__ float sm4[R_CTA][16];
    __shared__ float s_inv[R_CTA];
    __shared__ float s_inv4[R_CTA];
    __shared__ float s_dot[8][R_CTA][3];
    __shared__ alignas(16) uint32_t s_x[4][R_CTA][512];

    if (warp < n_rows && lane < 16) {
        int mr = mr0 + warp;
        const float* hc = h_coeff + (size_t)mr * 24;
        if (lane < 4) {
            s_post[warp][lane] = 2.0f / (1.0f + expf(-hc[4 + lane]));
            s_pre[warp][lane] = prev_pre ? prev_pre[(size_t)mr * 4 + lane] : ((lane == 0) ? 1.0f : 0.0f);
        }
        float v = hc[8 + lane];
        float rmax = v;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFu, rmax, 2));
        v = expf(v - rmax);
        float rs = v;
        rs += __shfl_xor_sync(0xFFFFu, rs, 1);
        rs += __shfl_xor_sync(0xFFFFu, rs, 2);
        v = v / rs + hc_eps;
        float cs = v;
        cs += __shfl_xor_sync(0xFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFu, cs, 8);
        v = v / (cs + hc_eps);
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rsum = v;
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 2);
            v = v / (rsum + hc_eps);
            float csum = v;
            csum += __shfl_xor_sync(0xFFFFu, csum, 4);
            csum += __shfl_xor_sync(0xFFFFu, csum, 8);
            v = v / (csum + hc_eps);
        }
        s_res[warp][lane] = v;
    }
    __syncthreads();

    float2 vals[R_CTA][5];
    float ss[R_CTA];
    float ss4[R_CTA];
    float dot[R_CTA][3];
    #pragma unroll
    for (int r = 0; r < R_CTA; ++r) {
        ss[r] = 0.0f;
        ss4[r] = 0.0f;
        dot[r][0] = 0.0f;
        dot[r][1] = 0.0f;
        dot[r][2] = 0.0f;
    }

    const uint2* w_u2_0 = reinterpret_cast<const uint2*>(hc_fn_i8 + (size_t)(cg * 3 + 0) * 20480ULL);
    const uint2* w_u2_1 = reinterpret_cast<const uint2*>(hc_fn_i8 + (size_t)(cg * 3 + 1) * 20480ULL);
    const uint2* w_u2_2 = reinterpret_cast<const uint2*>(hc_fn_i8 + (size_t)(cg * 3 + 2) * 20480ULL);

    #pragma unroll 1
    for (int k = 0; k < 5; ++k) {
        int i2 = k * 512 + t;
        #pragma unroll
        for (int r = 0; r < R_CTA; ++r) {
            if (r < n_rows) {
                int mr = mr0 + r;
                uint32_t* sr2 = reinterpret_cast<uint32_t*>(streams + (size_t)mr * 4 * D);
                const uint32_t* bo2 = reinterpret_cast<const uint32_t*>(branch_out + (size_t)mr * D);
                const uint32_t* po2 = peer_branch_out ? reinterpret_cast<const uint32_t*>(peer_branch_out + (size_t)mr * D) : nullptr;
                uint32_t u0 = sr2[0 * d2 + i2];
                uint32_t u1 = sr2[1 * d2 + i2];
                uint32_t u2 = sr2[2 * d2 + i2];
                uint32_t u3 = sr2[3 * d2 + i2];
                float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
                float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
                float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
                float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));
                uint32_t bq = bo2[i2];
                float2 b = __half22float2(*reinterpret_cast<const half2*>(&bq));
                if (po2) {
                    uint32_t pq = __ldcv(po2 + i2);
                    float2 q = __half22float2(*reinterpret_cast<const half2*>(&pq));
                    b.x += q.x;
                    b.y += q.y;
                }
                float2 v;
                {
                    float m0 = s_res[r][0], m1 = s_res[r][4], m2 = s_res[r][8], m3 = s_res[r][12], sp = s_post[r][0];
                    float ox = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b.x;
                    float oy = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b.y;
                    __nv_bfloat162 ob = __floats2bfloat162_rn(ox, oy);
                    uint32_t ou = *reinterpret_cast<const uint32_t*>(&ob);
                    sr2[0 * d2 + i2] = ou;
                    s_x[0][r][t] = ou;
                    ss4[r] = fmaf(ox, ox, fmaf(oy, oy, ss4[r]));
                    float p0 = s_pre[r][0];
                    v.x = p0 * ox;
                    v.y = p0 * oy;
                }
                {
                    float m0 = s_res[r][1], m1 = s_res[r][5], m2 = s_res[r][9], m3 = s_res[r][13], sp = s_post[r][1];
                    float ox = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b.x;
                    float oy = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b.y;
                    __nv_bfloat162 ob = __floats2bfloat162_rn(ox, oy);
                    uint32_t ou = *reinterpret_cast<const uint32_t*>(&ob);
                    sr2[1 * d2 + i2] = ou;
                    s_x[1][r][t] = ou;
                    ss4[r] = fmaf(ox, ox, fmaf(oy, oy, ss4[r]));
                    float p1 = s_pre[r][1];
                    v.x = fmaf(p1, ox, v.x);
                    v.y = fmaf(p1, oy, v.y);
                }
                {
                    float m0 = s_res[r][2], m1 = s_res[r][6], m2 = s_res[r][10], m3 = s_res[r][14], sp = s_post[r][2];
                    float ox = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b.x;
                    float oy = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b.y;
                    __nv_bfloat162 ob = __floats2bfloat162_rn(ox, oy);
                    uint32_t ou = *reinterpret_cast<const uint32_t*>(&ob);
                    sr2[2 * d2 + i2] = ou;
                    s_x[2][r][t] = ou;
                    ss4[r] = fmaf(ox, ox, fmaf(oy, oy, ss4[r]));
                    float p2 = s_pre[r][2];
                    v.x = fmaf(p2, ox, v.x);
                    v.y = fmaf(p2, oy, v.y);
                }
                {
                    float m0 = s_res[r][3], m1 = s_res[r][7], m2 = s_res[r][11], m3 = s_res[r][15], sp = s_post[r][3];
                    float ox = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b.x;
                    float oy = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b.y;
                    __nv_bfloat162 ob = __floats2bfloat162_rn(ox, oy);
                    uint32_t ou = *reinterpret_cast<const uint32_t*>(&ob);
                    sr2[3 * d2 + i2] = ou;
                    s_x[3][r][t] = ou;
                    ss4[r] = fmaf(ox, ox, fmaf(oy, oy, ss4[r]));
                    float p3 = s_pre[r][3];
                    v.x = fmaf(p3, ox, v.x);
                    v.y = fmaf(p3, oy, v.y);
                }
                if (k == 0) vals[r][0] = v;
                else if (k == 1) vals[r][1] = v;
                else if (k == 2) vals[r][2] = v;
                else if (k == 3) vals[r][3] = v;
                else vals[r][4] = v;
                ss[r] = fmaf(v.x, v.x, fmaf(v.y, v.y, ss[r]));
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            int base_off = s * 640 + k * 128 + kh * 64 + lane;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int idx8 = kh * 64 + sub * 32 + lane;
                int off = base_off + sub * 32;
                uint2 wq0 = __ldg(w_u2_0 + off);
                uint2 wq1 = __ldg(w_u2_1 + off);
                uint2 wq2 = __ldg(w_u2_2 + off);
                #pragma unroll
                for (int r = 0; r < R_CTA; ++r) {
                    if (r < n_rows) {
                        uint4 xv = reinterpret_cast<const uint4*>(s_x[s][r])[idx8];
                        float4 f0 = rtr_bf16x4_to_f4(make_uint2(xv.x, xv.y));
                        float4 f1 = rtr_bf16x4_to_f4(make_uint2(xv.z, xv.w));
                        dot[r][0] = fmaf(f0.x, (float)(int8_t)(wq0.x & 0xFFu),
                                    fmaf(f0.y, (float)(int8_t)((wq0.x >> 8) & 0xFFu),
                                    fmaf(f0.z, (float)(int8_t)((wq0.x >> 16) & 0xFFu),
                                    fmaf(f0.w, (float)(int8_t)((wq0.x >> 24) & 0xFFu),
                                    fmaf(f1.x, (float)(int8_t)(wq0.y & 0xFFu),
                                    fmaf(f1.y, (float)(int8_t)((wq0.y >> 8) & 0xFFu),
                                    fmaf(f1.z, (float)(int8_t)((wq0.y >> 16) & 0xFFu),
                                    fmaf(f1.w, (float)(int8_t)((wq0.y >> 24) & 0xFFu), dot[r][0]))))))));
                        dot[r][1] = fmaf(f0.x, (float)(int8_t)(wq1.x & 0xFFu),
                                    fmaf(f0.y, (float)(int8_t)((wq1.x >> 8) & 0xFFu),
                                    fmaf(f0.z, (float)(int8_t)((wq1.x >> 16) & 0xFFu),
                                    fmaf(f0.w, (float)(int8_t)((wq1.x >> 24) & 0xFFu),
                                    fmaf(f1.x, (float)(int8_t)(wq1.y & 0xFFu),
                                    fmaf(f1.y, (float)(int8_t)((wq1.y >> 8) & 0xFFu),
                                    fmaf(f1.z, (float)(int8_t)((wq1.y >> 16) & 0xFFu),
                                    fmaf(f1.w, (float)(int8_t)((wq1.y >> 24) & 0xFFu), dot[r][1]))))))));
                        dot[r][2] = fmaf(f0.x, (float)(int8_t)(wq2.x & 0xFFu),
                                    fmaf(f0.y, (float)(int8_t)((wq2.x >> 8) & 0xFFu),
                                    fmaf(f0.z, (float)(int8_t)((wq2.x >> 16) & 0xFFu),
                                    fmaf(f0.w, (float)(int8_t)((wq2.x >> 24) & 0xFFu),
                                    fmaf(f1.x, (float)(int8_t)(wq2.y & 0xFFu),
                                    fmaf(f1.y, (float)(int8_t)((wq2.y >> 8) & 0xFFu),
                                    fmaf(f1.z, (float)(int8_t)((wq2.y >> 16) & 0xFFu),
                                    fmaf(f1.w, (float)(int8_t)((wq2.y >> 24) & 0xFFu), dot[r][2]))))))));
                    }
                }
            }
        }
        if (k + 1 < 5) __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < R_CTA; ++r) {
        float v_ss = ss[r];
        float v_ss4 = ss4[r];
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            v_ss += __shfl_xor_sync(0xFFFFFFFFu, v_ss, m);
            v_ss4 += __shfl_xor_sync(0xFFFFFFFFu, v_ss4, m);
        }
        if (lane == 0) {
            sm[r][warp] = v_ss;
            sm4[r][warp] = v_ss4;
        }
    }
    __syncthreads();
    if (warp < n_rows) {
        float v0 = (lane < 16) ? sm[warp][lane] : 0.0f;
        float v4 = (lane < 16) ? sm4[warp][lane] : 0.0f;
        #pragma unroll
        for (int m = 8; m > 0; m >>= 1) {
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, m);
            v4 += __shfl_xor_sync(0xFFFFFFFFu, v4, m);
        }
        if (lane == 0) {
            s_inv[warp] = rsqrtf(v0 / (float)D + rms_eps);
            s_inv4[warp] = rsqrtf(v4 / (float)(4 * D) + rms_eps);
        }
    }

    #pragma unroll
    for (int r = 0; r < R_CTA; ++r) {
        float d0 = dot[r][0];
        float d1 = dot[r][1];
        float d2 = dot[r][2];
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, m);
            d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, m);
            d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, m);
        }
        if (kh == 1 && lane == 0) {
            s_dot[cg][r][0] = d0;
            s_dot[cg][r][1] = d1;
            s_dot[cg][r][2] = d2;
        }
        dot[r][0] = d0;
        dot[r][1] = d1;
        dot[r][2] = d2;
    }
    __syncthreads();

    if (kh == 0 && lane == 0) {
        int c0 = cg * 3 + 0;
        int c1 = cg * 3 + 1;
        int c2 = cg * 3 + 2;
        float sc0 = __ldg(hc_fn_sc + c0);
        float sc1 = __ldg(hc_fn_sc + c1);
        float sc2 = __ldg(hc_fn_sc + c2);
        float hs0 = __ldg(hc_scale + ((c0 < 4) ? 0 : ((c0 < 8) ? 1 : 2)));
        float hs1 = __ldg(hc_scale + ((c1 < 4) ? 0 : ((c1 < 8) ? 1 : 2)));
        float hs2 = __ldg(hc_scale + ((c2 < 4) ? 0 : ((c2 < 8) ? 1 : 2)));
        float hb0 = __ldg(hc_base + c0);
        float hb1 = __ldg(hc_base + c1);
        float hb2 = __ldg(hc_base + c2);
        #pragma unroll
        for (int r = 0; r < R_CTA; ++r) {
            if (r < n_rows) {
                int mr = mr0 + r;
                float rsq = s_inv4[r];
                float v0 = ((dot[r][0] + s_dot[cg][r][0]) * sc0 * rsq) * hs0 + hb0;
                float v1 = ((dot[r][1] + s_dot[cg][r][1]) * sc1 * rsq) * hs1 + hb1;
                float v2 = ((dot[r][2] + s_dot[cg][r][2]) * sc2 * rsq) * hs2 + hb2;
                h_coeff[(size_t)mr * 24 + c0] = v0;
                h_coeff[(size_t)mr * 24 + c1] = v1;
                h_coeff[(size_t)mr * 24 + c2] = v2;
                if (next_pre) {
                    if (c0 < 4) next_pre[(size_t)mr * 4 + c0] = 1.0f / (1.0f + expf(-v0)) + hc_eps;
                    if (c1 < 4) next_pre[(size_t)mr * 4 + c1] = 1.0f / (1.0f + expf(-v1)) + hc_eps;
                    if (c2 < 4) next_pre[(size_t)mr * 4 + c2] = 1.0f / (1.0f + expf(-v2)) + hc_eps;
                }
            }
        }
    }

    if (y_out) {
        const uint32_t* nw2 = reinterpret_cast<const uint32_t*>(norm_w);
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            int i2 = k * 512 + t;
            uint32_t wq = __ldg(nw2 + i2);
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq));
            #pragma unroll
            for (int r = 0; r < R_CTA; ++r) {
                if (r < n_rows) {
                    float inv = s_inv[r];
                    float2 v = vals[r][k];
                    half2 h01 = __float22half2_rn(make_float2(v.x * inv * w01.x, v.y * inv * w01.y));
                    reinterpret_cast<uint32_t*>(y_out + (size_t)(mr0 + r) * D)[i2] = *reinterpret_cast<const uint32_t*>(&h01);
                }
            }
        }
    }
}

extern "C" {

static float* g_mhc_part[8][2] = {};
static uint32_t* g_mhc_done_cnt[8][2] = {};
static cudaStream_t g_mhc_aux_stream[8] = {};

void rad_cuda_mhc_set_aux_stream(cudaStream_t aux_stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 7;
    g_mhc_aux_stream[dev] = aux_stream;
}

void rad_cuda_mhc_init_ws() {
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 7;
    if (!g_mhc_part[dev][0]) {
        cudaMalloc(&g_mhc_part[dev][0], 64ULL * 24ULL * 80ULL * sizeof(float));
        cudaMalloc(&g_mhc_part[dev][1], 64ULL * 24ULL * 80ULL * sizeof(float));
        cudaMalloc(&g_mhc_done_cnt[dev][0], sizeof(uint32_t));
        cudaMalloc(&g_mhc_done_cnt[dev][1], sizeof(uint32_t));
        cudaMemset(g_mhc_done_cnt[dev][0], 0, sizeof(uint32_t));
        cudaMemset(g_mhc_done_cnt[dev][1], 0, sizeof(uint32_t));
    }
}

void rad_cuda_mhc_build_i8_from_bf16(
    const __nv_bfloat16* hc_fn,
    int8_t* hc_fn_i8,
    float* hc_fn_sc,
    int D4,
    cudaStream_t stream
) {
    k_build_hc_i8_from_bf16<<<24, 256, 0, stream>>>(hc_fn, hc_fn_i8, hc_fn_sc, D4);
}

__global__ __launch_bounds__(192)
void mhc_coeff_finalize_sk4_k(
    const float* __restrict__ in_part,
    float* __restrict__ h_coeff,
    float* __restrict__ next_pre,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    int M,
    float hc_eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int mr = idx / 24;
    int c = idx - mr * 24;
    float val = 0.0f;
    if (mr < M) {
        const float* pp = in_part + (size_t)idx * 4;
        float dot = (pp[0] + pp[1]) + (pp[2] + pp[3]);
        float rsq = next_pre[(size_t)mr * 4];
        int sc_idx = (c < 4) ? 0 : ((c < 8) ? 1 : 2);
        val = (dot * rsq) * hc_scale[sc_idx] + hc_base[c];
        h_coeff[idx] = val;
    }
    __syncthreads();
    if (mr < M && c < 4) {
        next_pre[(size_t)mr * 4 + c] = 1.0f / (1.0f + expf(-val)) + hc_eps;
    }
}

static inline void launch_mhc_coeff_proj(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* hc_fn,
    const int8_t* hc_fn_i8,
    const float* hc_fn_sc,
    const float* hc_base,
    const float* hc_scale,
    float* h_coeff,
    float* next_pre,
    int M,
    int D4,
    float rms_eps,
    float hc_eps,
    int rsqrt_ready,
    cudaStream_t stream
) {
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 7;
    int slot = (g_mhc_aux_stream[dev] != nullptr && stream == g_mhc_aux_stream[dev]) ? 1 : 0;
    float* part_buf = g_mhc_part[dev][slot];
    uint32_t* done_cnt = g_mhc_done_cnt[dev][slot];
    if (M <= 48 && D4 == 20480 && next_pre != nullptr && hc_fn_i8 != nullptr && hc_fn_sc != nullptr && part_buf != nullptr && done_cnt != nullptr) {
        if (!rsqrt_ready) {
            mhc_streams_rsqrt_only_k<<<M, 256, 0, stream>>>(streams, next_pre, D4, rms_eps);
        }
        if (M <= 8) {
            k_mhc_fn_gemm_i8_tc_finalize<1, true, 3><<<dim3(1, 48, 1), 128, 0, stream>>>(
                streams, hc_fn_i8, hc_fn_sc, part_buf, done_cnt, hc_base, hc_scale, h_coeff, next_pre, M, hc_eps
            );
        } else if (M <= 16) {
            k_mhc_fn_gemm_i8_tc_finalize<1, false, 3><<<dim3(1, 48, 1), 128, 0, stream>>>(
                streams, hc_fn_i8, hc_fn_sc, part_buf, done_cnt, hc_base, hc_scale, h_coeff, next_pre, M, hc_eps
            );
        } else if (M <= 32) {
            k_mhc_fn_gemm_i8_tc_finalize<2, false, 3><<<dim3(1, 48, 1), 128, 0, stream>>>(
                streams, hc_fn_i8, hc_fn_sc, part_buf, done_cnt, hc_base, hc_scale, h_coeff, next_pre, M, hc_eps
            );
        } else {
            k_mhc_fn_gemm_i8_tc_finalize<3, false, 3><<<dim3(1, 48, 1), 128, 0, stream>>>(
                streams, hc_fn_i8, hc_fn_sc, part_buf, done_cnt, hc_base, hc_scale, h_coeff, next_pre, M, hc_eps
            );
        }
        return;
    }
    if (M > 32 && M <= 48 && next_pre != nullptr && part_buf != nullptr && ((D4 & 31) == 0)) {
        for (int m0 = 0; m0 < M; m0 += 32) {
            int sub = (M - m0 < 32) ? (M - m0) : 32;
            launch_mhc_coeff_proj(
                streams + (size_t)m0 * D4, hc_fn, hc_fn_i8, hc_fn_sc, hc_base, hc_scale,
                h_coeff + (size_t)m0 * 24, next_pre + (size_t)m0 * 4,
                sub, D4, rms_eps, hc_eps, rsqrt_ready, stream
            );
        }
        return;
    }
    if (M >= 64 && next_pre != nullptr) {
        if (!rsqrt_ready) {
            mhc_streams_rsqrt_only_k<<<M, 256, 0, stream>>>(streams, next_pre, D4, rms_eps);
        }
        rad_cuda_mhc_cublas_proj_f32(streams, hc_fn, h_coeff, M, D4, stream);
        int tot = M * 24;
        mhc_coeff_finalize_k<<<(tot + 191) / 192, 192, 0, stream>>>(h_coeff, next_pre, hc_base, hc_scale, M, hc_eps);
    } else if (M <= 32 && next_pre != nullptr && part_buf != nullptr && (D4 & 31) == 0) {
        if (!rsqrt_ready) {
            mhc_streams_rsqrt_only_k<<<M, 256, 0, stream>>>(streams, next_pre, D4, rms_eps);
        }
        dim3 gsk(24, 4);
        if (M <= 1) {
            mhc_coeff_proj_bf16_sk4_k<1><<<gsk, 160, 0, stream>>>(streams, hc_fn, part_buf, M, D4);
        } else if (M <= 8) {
            mhc_coeff_proj_bf16_sk4_k<8><<<gsk, 160, 0, stream>>>(streams, hc_fn, part_buf, M, D4);
        } else if (M <= 16) {
            mhc_coeff_proj_bf16_sk4_k<16><<<gsk, 160, 0, stream>>>(streams, hc_fn, part_buf, M, D4);
        } else {
            mhc_coeff_proj_bf16_sk4_k<32><<<gsk, 160, 0, stream>>>(streams, hc_fn, part_buf, M, D4);
        }
        int tot = M * 24;
        mhc_coeff_finalize_sk4_k<<<(tot + 191) / 192, 192, 0, stream>>>(part_buf, h_coeff, next_pre, hc_base, hc_scale, M, hc_eps);
    } else if (M >= 64) {
        mhc_coeff_proj_24_8tok_k<<<(M + 7) / 8, 256, 0, stream>>>(streams, hc_fn, hc_base, hc_scale, h_coeff, next_pre, M, D4, rms_eps, hc_eps);
    } else if (M >= 32) {
        mhc_coeff_proj_24_k<<<M, 256, 0, stream>>>(streams, hc_fn, hc_base, hc_scale, h_coeff, next_pre, D4, rms_eps, hc_eps);
    } else {
        dim3 g1(24, M);
        mhc_coeff_proj_k<<<g1, 256, 0, stream>>>(streams, hc_fn, hc_base, hc_scale, h_coeff, next_pre, D4, rms_eps, hc_eps);
    }
}

void rad_cuda_mhc_sinkhorn_pre_coeff_rmsnorm(
    __nv_bfloat16* streams,
    const half* branch_out,
    const half* peer_branch_out,
    const __nv_bfloat16* hc_fn,
    const int8_t* hc_fn_i8,
    const float* hc_fn_sc,
    const float* hc_base,
    const float* hc_scale,
    const float* prev_pre,
    const __nv_bfloat16* norm_w,
    float* h_coeff,
    float* next_pre,
    half* normed_out,
    int M,
    int D,
    int sinkhorn_iters,
    float rms_eps,
    float hc_eps,
    cudaStream_t stream
) {
    if (M >= 256 && D == 5120 && hc_fn_i8 != nullptr && hc_fn_sc != nullptr) {
        mhc_sinkhorn_mix_pre_rmsnorm_proj_r_f16_k<4><<<(M + 3) >> 2, 512, 0, stream>>>(
            streams, branch_out, peer_branch_out, hc_fn_i8, hc_fn_sc, hc_base, hc_scale,
            prev_pre, norm_w, h_coeff, next_pre, normed_out, M, sinkhorn_iters, rms_eps, hc_eps
        );
        return;
    }
    int use_fast = ((M >= 64 || M <= 48) && next_pre != nullptr && next_pre != prev_pre);
    mhc_sinkhorn_mix_pre_rmsnorm_f16_k<<<M, 256, 0, stream>>>(
        streams, branch_out, peer_branch_out, h_coeff, prev_pre, norm_w, normed_out,
        use_fast ? next_pre : nullptr, D, sinkhorn_iters, rms_eps, hc_eps
    );
    launch_mhc_coeff_proj(streams, hc_fn, hc_fn_i8, hc_fn_sc, hc_base, hc_scale, h_coeff, next_pre, M, D * 4, rms_eps, hc_eps, use_fast, stream);
}

void rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_only(
    __nv_bfloat16* streams,
    const half* branch_out,
    const half* peer_branch_out,
    const float* h_coeff,
    const float* prev_pre,
    const __nv_bfloat16* norm_w,
    half* normed_out,
    int M,
    int D,
    int sinkhorn_iters,
    float rms_eps,
    float hc_eps,
    cudaStream_t stream
) {
    mhc_sinkhorn_mix_pre_rmsnorm_f16_k<<<M, 256, 0, stream>>>(
        streams, branch_out, peer_branch_out, h_coeff, prev_pre, norm_w, normed_out,
        nullptr, D, sinkhorn_iters, rms_eps, hc_eps
    );
}

void rad_cuda_mhc_sinkhorn_mix_pre_rmsnorm_i8(
    __nv_bfloat16* streams,
    const half* branch_out,
    const half* peer_branch_out,
    const float* h_coeff,
    const float* prev_pre,
    const __nv_bfloat16* norm_w,
    half* normed_out,
    float* next_pre_rsqrt,
    int M,
    int D,
    int sinkhorn_iters,
    float rms_eps,
    float hc_eps,
    cudaStream_t i8_target_stream,
    cudaStream_t stream
) {
    int8_t* x_i8 = nullptr;
    float* x_sc = nullptr;
    int32_t* x_sum8 = nullptr;
    rad_cuda_janght_get_i8_ptrs(i8_target_stream, &x_i8, &x_sc, &x_sum8);
    int8_t* row_i8 = nullptr;
    float* row_sc = nullptr;
    if (i8_target_stream != stream) {
        int32_t* dummy_sum8 = nullptr;
        rad_cuda_janght_get_i8_ptrs(stream, &row_i8, &row_sc, &dummy_sum8);
    }
    mhc_sinkhorn_mix_pre_rmsnorm_i8_f16_k<<<M, 256, 0, stream>>>(
        streams, branch_out, peer_branch_out, h_coeff, prev_pre, norm_w, normed_out,
        next_pre_rsqrt, x_i8, x_sc, x_sum8, row_i8, row_sc, D, sinkhorn_iters, rms_eps, hc_eps
    );
}

void rad_cuda_mhc_coeff_proj_only(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* hc_fn,
    const int8_t* hc_fn_i8,
    const float* hc_fn_sc,
    const float* hc_base,
    const float* hc_scale,
    float* h_coeff,
    float* next_pre,
    int M,
    int D,
    float rms_eps,
    float hc_eps,
    cudaStream_t stream
) {
    launch_mhc_coeff_proj(streams, hc_fn, hc_fn_i8, hc_fn_sc, hc_base, hc_scale, h_coeff, next_pre, M, D * 4, rms_eps, hc_eps, 0, stream);
}

void rad_cuda_mhc_coeff_proj_rsqrt_ready(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* hc_fn,
    const int8_t* hc_fn_i8,
    const float* hc_fn_sc,
    const float* hc_base,
    const float* hc_scale,
    float* h_coeff,
    float* next_pre,
    int M,
    int D,
    float rms_eps,
    float hc_eps,
    cudaStream_t stream
) {
    launch_mhc_coeff_proj(streams, hc_fn, hc_fn_i8, hc_fn_sc, hc_base, hc_scale, h_coeff, next_pre, M, D * 4, rms_eps, hc_eps, 1, stream);
}

void rad_cuda_mhc_pre_coeff_rmsnorm(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* hc_fn,
    const int8_t* hc_fn_i8,
    const float* hc_fn_sc,
    const float* hc_base,
    const float* hc_scale,
    const float* prev_pre,
    const __nv_bfloat16* norm_w,
    float* h_coeff,
    float* next_pre,
    half* normed_out,
    int M,
    int D,
    float rms_eps,
    float hc_eps,
    cudaStream_t stream
) {
    int use_fast = ((M >= 64 || M <= 48) && next_pre != nullptr && next_pre != prev_pre);
    mhc_pre_mix_rmsnorm_f16_k<<<M, 256, 0, stream>>>(
        streams, prev_pre, norm_w, normed_out, use_fast ? next_pre : nullptr, D, rms_eps
    );
    launch_mhc_coeff_proj(streams, hc_fn, hc_fn_i8, hc_fn_sc, hc_base, hc_scale, h_coeff, next_pre, M, D * 4, rms_eps, hc_eps, use_fast, stream);
}

void rad_cuda_mhc_pre_mix_rmsnorm_only(
    const __nv_bfloat16* streams,
    const float* prev_pre,
    const __nv_bfloat16* norm_w,
    half* normed_out,
    int M,
    int D,
    float rms_eps,
    cudaStream_t stream
) {
    mhc_pre_mix_rmsnorm_f16_k<<<M, 256, 0, stream>>>(streams, prev_pre, norm_w, normed_out, nullptr, D, rms_eps);
}

void rad_cuda_mhc_pre_and_coeff(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* hc_fn,
    const int8_t* hc_fn_i8,
    const float* hc_fn_sc,
    const float* hc_base,
    const float* hc_scale,
    const float* prev_pre,
    float* h_coeff,
    float* next_pre,
    float* branch_in,
    int M,
    int D,
    float rms_eps,
    float hc_eps,
    cudaStream_t stream
) {
    launch_mhc_coeff_proj(streams, hc_fn, hc_fn_i8, hc_fn_sc, hc_base, hc_scale, h_coeff, next_pre, M, D * 4, rms_eps, hc_eps, 0, stream);
    dim3 g2(((D >> 2) + 255) / 256, M);
    mhc_pre_mix_f16_k<<<g2, 256, 0, stream>>>(streams, prev_pre, branch_in, D);
}

void rad_cuda_mhc_pre_mix_only(
    const __nv_bfloat16* streams,
    const float* prev_pre,
    float* branch_in,
    int M,
    int D,
    cudaStream_t stream
) {
    dim3 g2(((D >> 2) + 255) / 256, M);
    mhc_pre_mix_f16_k<<<g2, 256, 0, stream>>>(streams, prev_pre, branch_in, D);
}

void rad_cuda_argmax_f16(
    const half* logits,
    float* blk_vals,
    int* blk_ids,
    float* out_val,
    int* out_id,
    int M,
    int N,
    cudaStream_t stream
) {
    int n_blks = (N + 1023) / 1024;
    dim3 g1(n_blks, M);
    argmax_f16_stage1_k<<<g1, 256, 0, stream>>>(logits, blk_vals, blk_ids, N, n_blks);
    argmax_f16_stage2_k<<<M, 32, 0, stream>>>(blk_vals, blk_ids, out_val, out_id, n_blks);
}

void rad_cuda_topk32_f16(
    const half* logits,
    float* out_vals,
    int* out_ids,
    int M,
    int N,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return;
    topk32_f16_k<<<M, 256, 0, stream>>>(logits, out_vals, out_ids, N);
}

__device__ __forceinline__ void dspark_mma_m16n8k16_f32(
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

static __device__ __constant__ double c_rtr_rope_raw_10k[32] = {
    1.00000000000000000e+00, 7.49894209332455874e-01, 5.62341325190349073e-01, 4.21696503428582226e-01,
    3.16227766016837941e-01, 2.37137370566165517e-01, 1.77827941003892293e-01, 1.33352143216332403e-01,
    1.00000000000000006e-01, 7.49894209332455791e-02, 5.62341325190349114e-02, 4.21696503428582239e-02,
    3.16227766016837913e-02, 2.37137370566165538e-02, 1.77827941003892293e-02, 1.33352143216332406e-02,
    1.00000000000000002e-02, 7.49894209332455791e-03, 5.62341325190349097e-03, 4.21696503428582292e-03,
    3.16227766016837939e-03, 2.37137370566165538e-03, 1.77827941003892275e-03, 1.33352143216332406e-03,
    1.00000000000000002e-03, 7.49894209332455856e-04, 5.62341325190349097e-04, 4.21696503428582237e-04,
    3.16227766016837939e-04, 2.37137370566165538e-04, 1.77827941003892270e-04, 1.33352143216332395e-04
};

static __device__ __constant__ double c_rtr_rope_raw_160k[32] = {
    1.00000000000000000e+00, 6.87656021933632067e-01, 4.72870804501587916e-01, 3.25172456312118163e-01,
    2.23606797749978964e-01, 1.53764561018068763e-01, 1.05737126344056409e-01, 7.27107716724476882e-02,
    5.00000000000000028e-02, 3.43828010966816047e-02, 2.36435402250793937e-02, 1.62586228156059096e-02,
    1.11803398874989485e-02, 7.68822805090343866e-03, 5.28685631720282080e-03, 3.63553858362238415e-03,
    2.50000000000000005e-03, 1.71914005483408028e-03, 1.18217701125396973e-03, 8.12931140780295434e-04,
    5.59016994374947470e-04, 3.84411402545171922e-04, 2.64342815860141040e-04, 1.81776929181119202e-04,
    1.25000000000000003e-04, 8.59570027417040167e-05, 5.91088505626984905e-05, 4.06465570390147717e-05,
    2.79508497187473722e-05, 1.92205701272585975e-05, 1.32171407930070517e-05, 9.08884645905596112e-06
};

__device__ __forceinline__ float router_rope_angle(int pos, int ri, int rope_dim, float theta) {
    double freq;
    if (rope_dim == 64 && (unsigned)ri < 32u && (theta == 10000.0f || theta == 160000.0f)) {
        freq = (theta == 10000.0f) ? c_rtr_rope_raw_10k[ri] : c_rtr_rope_raw_160k[ri];
    } else {
        freq = pow((double)theta, -(double)(2 * ri) / (double)rope_dim);
    }
    double ang = (double)pos * freq;
    ang -= rint(ang * 0.15915494309189533577) * 6.28318530717958647692;
    return (float)ang;
}

__global__ __launch_bounds__(256)
void mqa_flash_mma16_dspark_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_ring,
    const half* __restrict__ kv_blk,
    const float* __restrict__ attn_sink,
    half* __restrict__ out,
    int n_heads,
    int q0_val,
    const int* __restrict__ d_q0,
    int max_ctx,
    int sliding_window,
    int blk_len,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_shift,
    int causal_prefix_len,
    int q_off
) {
    int h0 = blockIdx.x * 16;
    int mr = blockIdx.y;
    int m_row = q_off + mr;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    int q0 = d_q0 ? *d_q0 : q0_val;
    int p_start = (sliding_window > 0 && q0 > sliding_window) ? (q0 - sliding_window) : 0;

    __shared__ half s_q[16][512];
    __shared__ half s_kv[16][520];
    __shared__ float s_sp[8][16][16];
    __shared__ half s_p[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    const uint4* q_u4 = reinterpret_cast<const uint4*>(q + ((size_t)mr * n_heads + h0) * 512);
    uint4* sq_u4 = reinterpret_cast<uint4*>(&s_q[0][0]);
    for (int i = t; i < 1024; i += 256) {
        sq_u4[i] = __ldg(q_u4 + i);
    }
    if (t < 16) {
        s_m[t] = attn_sink ? attn_sink[h0 + t] : -1e30f;
        s_l[t] = attn_sink ? 1.0f : 0.0f;
    }
    __syncthreads();

    float o0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    auto process_tile = [&](int tile_len) {
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        int k_base = warp * 64;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            int ko0 = k_base + ks + tid * 2;
            int ko1 = ko0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[group_id][ko0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[group_id + 8][ko0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[group_id][ko1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[group_id + 8][ko1]);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][ko0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][ko1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][ko0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][ko1]);
            dspark_mma_m16n8k16_f32(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01);
            dspark_mma_m16n8k16_f32(s10, s11, s12, s13, a0, a1, a2, a3, b10, b11);
        }
        s_sp[warp][group_id][tid * 2] = s00;
        s_sp[warp][group_id][tid * 2 + 1] = s01;
        s_sp[warp][group_id + 8][tid * 2] = s02;
        s_sp[warp][group_id + 8][tid * 2 + 1] = s03;
        s_sp[warp][group_id][8 + tid * 2] = s10;
        s_sp[warp][group_id][8 + tid * 2 + 1] = s11;
        s_sp[warp][group_id + 8][8 + tid * 2] = s12;
        s_sp[warp][group_id + 8][8 + tid * 2 + 1] = s13;
        __syncthreads();

        int r = t >> 4;
        int c = t & 15;
        float sc = -1e30f;
        if (c < tile_len) {
            float sum = s_sp[0][r][c] + s_sp[1][r][c] + s_sp[2][r][c] + s_sp[3][r][c]
                      + s_sp[4][r][c] + s_sp[5][r][c] + s_sp[6][r][c] + s_sp[7][r][c];
            sc = sum * scale;
        }
        float rmax = sc;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        float old_m = s_m[r];
        float new_m = fmaxf(old_m, rmax);
        float alpha = exp2f((old_m - new_m) * 1.44269504f);
        float p = (c < tile_len) ? exp2f((sc - new_m) * 1.44269504f) : 0.0f;
        s_p[r][c] = __float2half(p);
        float rsum = p;
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
        if (c == 0) {
            s_l[r] = s_l[r] * alpha + rsum;
            s_m[r] = new_m;
            s_alpha[r] = alpha;
        }
        __syncthreads();

        float a0_sc = s_alpha[group_id];
        float a1_sc = s_alpha[group_id + 8];
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][tid * 2]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[group_id + 8][tid * 2]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][tid * 2 + 8]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[group_id + 8][tid * 2 + 8]);
        if (a0_sc != 1.0f) {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) { o0[nb] *= a0_sc; o1[nb] *= a0_sc; }
        }
        if (a1_sc != 1.0f) {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) { o2[nb] *= a1_sc; o3[nb] *= a1_sc; }
        }
        int col_w = warp * 64;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int col = col_w + nb * 8 + group_id;
            half2 vb0 = __halves2half2(s_kv[tid * 2][col], s_kv[tid * 2 + 1][col]);
            half2 vb1 = __halves2half2(s_kv[tid * 2 + 8][col], s_kv[tid * 2 + 9][col]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
            dspark_mma_m16n8k16_f32(o0[nb], o1[nb], o2[nb], o3[nb], pa0, pa1, pa2, pa3, b0, b1);
        }
        __syncthreads();
    };

    int rmask = max_ctx - 1;
    bool pow2 = (max_ctx & rmask) == 0;
    for (int p0 = p_start; p0 < q0; p0 += 16) {
        int tile_len = q0 - p0;
        if (tile_len > 16) tile_len = 16;
        for (int i = t; i < 1024; i += 256) {
            int r = i >> 6;
            int c4 = i & 63;
            if (r < tile_len) {
                int slot = pow2 ? ((p0 + r) & rmask) : ((p0 + r) % max_ctx);
                const uint4* src_u4 = reinterpret_cast<const uint4*>(k_ring + (size_t)slot * 512);
                reinterpret_cast<uint4*>(s_kv[r])[c4] = __ldg(src_u4 + c4);
            } else {
                reinterpret_cast<uint4*>(s_kv[r])[c4] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        process_tile(tile_len);
    }

    int eff_blk = (m_row < causal_prefix_len) ? (m_row + 1) : blk_len;
    for (int b0 = 0; b0 < eff_blk; b0 += 16) {
        int tile_len = eff_blk - b0;
        if (tile_len > 16) tile_len = 16;
        int n_u4 = tile_len * 64;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(kv_blk + (size_t)b0 * 512);
        for (int i = t; i < 1024; i += 256) {
            int r = i >> 6;
            int c4 = i & 63;
            reinterpret_cast<uint4*>(s_kv[r])[c4] = (i < n_u4) ? __ldg(src_u4 + i) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        process_tile(tile_len);
    }

    int col_w = warp * 64;
    int rope_off = 512 - rope_dim;
    bool in_rope = (rope_dim > 0 && col_w + 64 > rope_off);
    float inv0 = 1.0f / fmaxf(s_l[group_id], 1e-20f);
    float inv1 = 1.0f / fmaxf(s_l[group_id + 8], 1e-20f);
    half* oh0 = out + ((size_t)mr * n_heads + h0 + group_id) * 512 + col_w;
    half* oh1 = out + ((size_t)mr * n_heads + h0 + group_id + 8) * 512 + col_w;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int c0 = nb * 8 + tid * 2;
        float v0 = o0[nb] * inv0;
        float v1 = o1[nb] * inv0;
        float v2 = o2[nb] * inv1;
        float v3 = o3[nb] * inv1;
        if (in_rope) {
            int col_abs = col_w + c0;
            if (col_abs >= rope_off) {
                int ri = (col_abs - rope_off) >> 1;
                int rp = q0 + rope_shift;
                if (rp < 0) rp = 0;
                float ang = router_rope_angle(rp + m_row, ri, rope_dim, rope_theta);
                float sn, cs;
                sincosf(ang, &sn, &cs);
                sn = -sn;
                float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
                float r2 = v2 * cs - v3 * sn, r3 = v2 * sn + v3 * cs;
                v0 = r0; v1 = r1; v2 = r2; v3 = r3;
            }
        }
        oh0[c0] = __float2half(v0);
        oh0[c0 + 1] = __float2half(v1);
        oh1[c0] = __float2half(v2);
        oh1[c0 + 1] = __float2half(v3);
    }
}

__global__ __launch_bounds__(256)
void mqa_flash_mma16_dspark_splitkv_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_ring,
    const half* __restrict__ kv_blk,
    const float* __restrict__ attn_sink,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int n_heads,
    int q0_val,
    const int* __restrict__ d_q0,
    int max_ctx,
    int sliding_window,
    int blk_len,
    float scale,
    int n_splits,
    int causal_prefix_len,
    int q_off
) {
    int h0 = blockIdx.x * 16;
    int mr = blockIdx.y;
    int m_row = q_off + mr;
    int sp = blockIdx.z;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    int q0 = d_q0 ? *d_q0 : q0_val;
    int p_start = (sliding_window > 0 && q0 > sliding_window) ? (q0 - sliding_window) : 0;
    int raw_len = q0 - p_start;
    int raw_tiles = (raw_len + 15) >> 4;
    int eff_blk = (m_row < causal_prefix_len) ? (m_row + 1) : blk_len;
    int tot_tiles = raw_tiles + (eff_blk > 0 ? 1 : 0);
    int t_beg = (tot_tiles * sp) / n_splits;
    int t_end = (tot_tiles * (sp + 1)) / n_splits;

    __shared__ half s_q[16][512];
    __shared__ half s_kv[16][520];
    __shared__ float s_sp[8][16][16];
    __shared__ half s_p[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];

    const uint4* q_u4 = reinterpret_cast<const uint4*>(q + ((size_t)mr * n_heads + h0) * 512);
    uint4* sq_u4 = reinterpret_cast<uint4*>(&s_q[0][0]);
    for (int i = t; i < 1024; i += 256) {
        sq_u4[i] = __ldg(q_u4 + i);
    }
    if (t < 16) {
        s_m[t] = (sp == 0 && attn_sink) ? attn_sink[h0 + t] : -1e30f;
        s_l[t] = (sp == 0 && attn_sink) ? 1.0f : 0.0f;
    }
    __syncthreads();

    float o0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int rmask = max_ctx - 1;
    bool pow2 = (max_ctx & rmask) == 0;
    for (int ti = t_beg; ti < t_end; ++ti) {
        int tile_len;
        if (ti < raw_tiles) {
            int p0 = p_start + ti * 16;
            tile_len = q0 - p0;
            if (tile_len > 16) tile_len = 16;
            for (int i = t; i < 1024; i += 256) {
                int r = i >> 6;
                int c4 = i & 63;
                if (r < tile_len) {
                    int slot = pow2 ? ((p0 + r) & rmask) : ((p0 + r) % max_ctx);
                    const uint4* src_u4 = reinterpret_cast<const uint4*>(k_ring + (size_t)slot * 512);
                    reinterpret_cast<uint4*>(s_kv[r])[c4] = __ldg(src_u4 + c4);
                } else {
                    reinterpret_cast<uint4*>(s_kv[r])[c4] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            tile_len = eff_blk;
            int n_u4 = eff_blk * 64;
            const uint4* src_u4 = reinterpret_cast<const uint4*>(kv_blk);
            for (int i = t; i < 1024; i += 256) {
                int r = i >> 6;
                int c4 = i & 63;
                reinterpret_cast<uint4*>(s_kv[r])[c4] = (i < n_u4) ? __ldg(src_u4 + i) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        int k_base = warp * 64;
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            int ko0 = k_base + ks + tid * 2;
            int ko1 = ko0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[group_id][ko0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[group_id + 8][ko0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[group_id][ko1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[group_id + 8][ko1]);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][ko0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][ko1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][ko0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][ko1]);
            dspark_mma_m16n8k16_f32(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01);
            dspark_mma_m16n8k16_f32(s10, s11, s12, s13, a0, a1, a2, a3, b10, b11);
        }
        s_sp[warp][group_id][tid * 2] = s00;
        s_sp[warp][group_id][tid * 2 + 1] = s01;
        s_sp[warp][group_id + 8][tid * 2] = s02;
        s_sp[warp][group_id + 8][tid * 2 + 1] = s03;
        s_sp[warp][group_id][8 + tid * 2] = s10;
        s_sp[warp][group_id][8 + tid * 2 + 1] = s11;
        s_sp[warp][group_id + 8][8 + tid * 2] = s12;
        s_sp[warp][group_id + 8][8 + tid * 2 + 1] = s13;
        __syncthreads();

        int r = t >> 4;
        int c = t & 15;
        float sc = -1e30f;
        if (c < tile_len) {
            float sum = s_sp[0][r][c] + s_sp[1][r][c] + s_sp[2][r][c] + s_sp[3][r][c]
                      + s_sp[4][r][c] + s_sp[5][r][c] + s_sp[6][r][c] + s_sp[7][r][c];
            sc = sum * scale;
        }
        float rmax = sc;
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
        float old_m = s_m[r];
        float new_m = fmaxf(old_m, rmax);
        float alpha = exp2f((old_m - new_m) * 1.44269504f);
        float p = (c < tile_len) ? exp2f((sc - new_m) * 1.44269504f) : 0.0f;
        s_p[r][c] = __float2half(p);
        float rsum = p;
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
        rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
        if (c == 0) {
            s_l[r] = s_l[r] * alpha + rsum;
            s_m[r] = new_m;
            s_alpha[r] = alpha;
        }
        __syncthreads();

        float a0_sc = s_alpha[group_id];
        float a1_sc = s_alpha[group_id + 8];
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][tid * 2]);
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[group_id + 8][tid * 2]);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][tid * 2 + 8]);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[group_id + 8][tid * 2 + 8]);
        if (a0_sc != 1.0f) {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) { o0[nb] *= a0_sc; o1[nb] *= a0_sc; }
        }
        if (a1_sc != 1.0f) {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) { o2[nb] *= a1_sc; o3[nb] *= a1_sc; }
        }
        int col_w = warp * 64;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int col = col_w + nb * 8 + group_id;
            half2 vb0 = __halves2half2(s_kv[tid * 2][col], s_kv[tid * 2 + 1][col]);
            half2 vb1 = __halves2half2(s_kv[tid * 2 + 8][col], s_kv[tid * 2 + 9][col]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
            dspark_mma_m16n8k16_f32(o0[nb], o1[nb], o2[nb], o3[nb], pa0, pa1, pa2, pa3, b0, b1);
        }
        __syncthreads();
    }

    int col_w = warp * 64;
    float* po0 = partial_o + (((size_t)mr * n_heads + h0 + group_id) * n_splits + sp) * 512 + col_w;
    float* po1 = partial_o + (((size_t)mr * n_heads + h0 + group_id + 8) * n_splits + sp) * 512 + col_w;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int c0 = nb * 8 + tid * 2;
        po0[c0] = o0[nb];
        po0[c0 + 1] = o1[nb];
        po1[c0] = o2[nb];
        po1[c0 + 1] = o3[nb];
    }
    if (t < 16) {
        size_t ml_idx = (((size_t)mr * n_heads + h0 + t) * n_splits + sp) * 2;
        partial_ml[ml_idx] = s_m[t];
        partial_ml[ml_idx + 1] = s_l[t];
    }
}

__global__ void dspark_splitkv_reduce_f16_k(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    half* __restrict__ out,
    int n_heads,
    int n_splits,
    int q0_val,
    const int* __restrict__ d_q0,
    int rope_dim,
    float rope_theta,
    int rope_shift,
    int q_off
) {
    int h = blockIdx.x;
    int mr = blockIdx.y;
    int t = threadIdx.x;
    size_t ml_base = ((size_t)mr * n_heads + h) * n_splits * 2;
    float g_m = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[ml_base + sp * 2];
        if (m > g_m) g_m = m;
    }
    float g_l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    size_t o_base = ((size_t)mr * n_heads + h) * n_splits * 512;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[ml_base + sp * 2];
        float l = partial_ml[ml_base + sp * 2 + 1];
        float w = (l > 0.0f) ? exp2f((m - g_m) * 1.44269504f) : 0.0f;
        g_l += l * w;
        const float* po = partial_o + o_base + (size_t)sp * 512;
        a0 += po[t * 2] * w;
        a1 += po[t * 2 + 1] * w;
    }
    float inv = 1.0f / fmaxf(g_l, 1e-20f);
    float ox = a0 * inv, oy = a1 * inv;
    int rope_off2 = (512 - rope_dim) >> 1;
    if (rope_dim > 0 && t >= rope_off2) {
        int q0 = d_q0 ? *d_q0 : q0_val;
        int rp = q0 + rope_shift;
        if (rp < 0) rp = 0;
        float ang = router_rope_angle(rp + q_off + mr, t - rope_off2, rope_dim, rope_theta);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        sn = -sn;
        float rx = ox * cs - oy * sn, ry = ox * sn + oy * cs;
        ox = rx; oy = ry;
    }
    half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h) * 512);
    oh2[t] = __float22half2_rn(make_float2(ox, oy));
}

void rad_cuda_mqa_attn_sink_dspark_prefix_f16(
    const half* q,
    const half* k_ring,
    const half* v_ring,
    const half* kv_blk,
    const float* attn_sink,
    half* out,
    int M_q,
    int blk_len,
    int n_heads,
    int q0,
    const int* d_q0,
    int max_ctx,
    int sliding_window,
    int head_dim,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_shift,
    int causal_prefix_len,
    int q_off,
    cudaStream_t stream
) {
    (void)head_dim;
    float* split_scratch = const_cast<float*>(reinterpret_cast<const float*>(v_ring));
    int eff_len = (sliding_window > 0 && q0 > sliding_window) ? sliding_window : q0;
    if (causal_prefix_len >= 0 && causal_prefix_len <= blk_len && q_off >= 0 && blk_len <= 16 && split_scratch && split_scratch != reinterpret_cast<const float*>(k_ring) && eff_len >= 256 && M_q <= 16) {
        int n_splits = 4;
        float* partial_ml = split_scratch + (size_t)M_q * n_heads * n_splits * 512;
        dim3 g1(n_heads / 16, M_q, n_splits);
        mqa_flash_mma16_dspark_splitkv_f16_k<<<g1, 256, 0, stream>>>(
            q, k_ring, kv_blk, attn_sink, split_scratch, partial_ml,
            n_heads, q0, d_q0, max_ctx, sliding_window, blk_len, scale, n_splits, causal_prefix_len, q_off
        );
        dim3 g2(n_heads, M_q);
        dspark_splitkv_reduce_f16_k<<<g2, 256, 0, stream>>>(
            split_scratch, partial_ml, out, n_heads, n_splits, q0, d_q0, rope_dim, rope_theta, rope_shift, q_off
        );
        return;
    }
    dim3 grid(n_heads / 16, M_q);
    mqa_flash_mma16_dspark_f16_k<<<grid, 256, 0, stream>>>(
        q, k_ring, kv_blk, attn_sink, out, n_heads, q0, d_q0, max_ctx, sliding_window, blk_len, scale, rope_dim, rope_theta, rope_shift, causal_prefix_len, q_off
    );
}

void rad_cuda_mqa_attn_sink_dspark_f16(
    const half* q,
    const half* k_ring,
    const half* v_ring,
    const half* kv_blk,
    const float* attn_sink,
    half* out,
    int M,
    int n_heads,
    int q0,
    const int* d_q0,
    int max_ctx,
    int sliding_window,
    int head_dim,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_shift,
    cudaStream_t stream
) {
    rad_cuda_mqa_attn_sink_dspark_prefix_f16(
        q, k_ring, v_ring, kv_blk, attn_sink, out, M, M, n_heads, q0, d_q0,
        max_ctx, sliding_window, head_dim, scale, rope_dim, rope_theta, rope_shift,
        0, 0, stream
    );
}

__device__ __forceinline__ void router_warp_wht128_f32(float& v0, float& v1, float& v2, float& v3, int lane, float scale) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3;
    v2 = a0 - a2; v3 = a1 - a3;
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        float sign = (lane & mask) ? -1.0f : 1.0f;
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        v0 = p0 + sign * v0;
        v1 = p1 + sign * v1;
        v2 = p2 + sign * v2;
        v3 = p3 + sign * v3;
    }
    v0 *= scale; v1 *= scale; v2 *= scale; v3 *= scale;
}

__global__ void rms_norm_bf16w_wht128_f16_k(
    const half* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    const half* __restrict__ suh,
    half* __restrict__ y_rot,
    int D,
    float eps,
    float wht_scale
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int n_warps = blockDim.x >> 5;
    int col = warp * 128 + lane * 4;
    const half* xr = x + (size_t)mr * D;
    uint2 xq = *reinterpret_cast<const uint2*>(xr + col);
    float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
    float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
    float ss = x01.x * x01.x + x01.y * x01.y + x23.x * x23.x + x23.y * x23.y;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    __shared__ float sm[32];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < n_warps) ? sm[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) sm[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    uint2 nw = __ldg(reinterpret_cast<const uint2*>(norm_w + col));
    float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw.x));
    float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw.y));
    float v0 = x01.x * inv * w01.x;
    float v1 = x01.y * inv * w01.y;
    float v2 = x23.x * inv * w23.x;
    float v3 = x23.y * inv * w23.y;
    if (suh) {
        uint2 sq = __ldg(reinterpret_cast<const uint2*>(suh + col));
        float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
        float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
        v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
    }
    router_warp_wht128_f32(v0, v1, v2, v3, lane, wht_scale);
    half2 h01 = __float22half2_rn(make_float2(v0, v1));
    half2 h23 = __float22half2_rn(make_float2(v2, v3));
    *reinterpret_cast<uint2*>(y_rot + (size_t)mr * D + col) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
}

void rad_cuda_rms_norm_bf16w_wht128_f16(
    const half* x,
    const __nv_bfloat16* norm_w,
    const half* suh,
    half* y_rot,
    int M,
    int D,
    float eps,
    float wht_scale,
    cudaStream_t stream
) {
    int threads = (D / 128) * 32;
    rms_norm_bf16w_wht128_f16_k<<<M, threads, 0, stream>>>(x, norm_w, suh, y_rot, D, eps, wht_scale);
}

__global__ __launch_bounds__(256)
void markov_argmax_conf_stage1_f16_k(
    const half* __restrict__ logits_row,
    const half* __restrict__ markov_head,
    const __nv_bfloat16* __restrict__ markov_embed,
    int prev_tok,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    float* __restrict__ blk_sums,
    int vocab_local,
    int rank
) {
    __shared__ alignas(16) float s_emb[256];
    int tid = threadIdx.x;
    for (int i = tid; i < rank; i += 256) {
        s_emb[i] = __bfloat162float(markov_embed[(size_t)prev_tok * rank + i]);
    }
    __syncthreads();
    float best_v = -1e30f;
    int best_i = 0;
    float sum_e = 0.0f;
    if ((rank & 7) == 0) {
        int sub_id = tid >> 3;
        int lane8 = tid & 7;
        int r8 = rank >> 3;
        const float4* s_emb4 = reinterpret_cast<const float4*>(s_emb);
        for (int v = blockIdx.x * 32 + sub_id; v < vocab_local; v += gridDim.x * 32) {
            const uint4* mh8 = reinterpret_cast<const uint4*>(markov_head + (size_t)v * rank);
            float dot = 0.0f;
            for (int i8 = lane8; i8 < r8; i8 += 8) {
                uint4 wq = __ldg(mh8 + i8);
                float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wq.x));
                float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wq.y));
                float2 w45 = __half22float2(*reinterpret_cast<const half2*>(&wq.z));
                float2 w67 = __half22float2(*reinterpret_cast<const half2*>(&wq.w));
                float4 e0 = s_emb4[i8 * 2];
                float4 e1 = s_emb4[i8 * 2 + 1];
                dot = fmaf(w01.x, e0.x, fmaf(w01.y, e0.y, fmaf(w23.x, e0.z, fmaf(w23.y, e0.w, dot))));
                dot = fmaf(w45.x, e1.x, fmaf(w45.y, e1.y, fmaf(w67.x, e1.z, fmaf(w67.y, e1.w, dot))));
            }
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (lane8 == 0) {
                float val = __half2float(__ldg(logits_row + v)) + dot;
                if (val > best_v || (val == best_v && v < best_i)) {
                    float d = best_v - val;
                    sum_e = (d > -16.0f ? sum_e * exp2f(d * 1.4426950408889634f) : 0.0f) + 1.0f;
                    best_v = val;
                    best_i = v;
                } else {
                    float d = val - best_v;
                    if (d > -16.0f) sum_e += exp2f(d * 1.4426950408889634f);
                }
            }
        }
    } else {
        int r2 = rank >> 1;
        for (int v = blockIdx.x * 256 + tid; v < vocab_local; v += gridDim.x * 256) {
            const half2* mh2 = reinterpret_cast<const half2*>(markov_head + (size_t)v * rank);
            float dot = 0.0f;
            for (int i = 0; i < r2; ++i) {
                float2 wv = __half22float2(__ldg(mh2 + i));
                dot = fmaf(wv.x, s_emb[2 * i], fmaf(wv.y, s_emb[2 * i + 1], dot));
            }
            float val = __half2float(__ldg(logits_row + v)) + dot;
            if (val > best_v || (val == best_v && v < best_i)) {
                float d = best_v - val;
                sum_e = (d > -16.0f ? sum_e * exp2f(d * 1.4426950408889634f) : 0.0f) + 1.0f;
                best_v = val;
                best_i = v;
            } else {
                float d = val - best_v;
                if (d > -16.0f) sum_e += exp2f(d * 1.4426950408889634f);
            }
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    float wmax = best_v;
    int wid_i = best_i;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, wmax, m);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, wid_i, m);
        if (ov > wmax || (ov == wmax && oi < wid_i)) {
            wmax = ov; wid_i = oi;
        }
    }
    float d_w = best_v - wmax;
    float ws = (sum_e > 0.0f && d_w > -16.0f) ? (sum_e * exp2f(d_w * 1.4426950408889634f)) : 0.0f;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ws += __shfl_xor_sync(0xFFFFFFFFu, ws, m);
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float ss[8];
    if (lane == 0) {
        sv[warp] = wmax;
        si[warp] = wid_i;
        ss[warp] = ws;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? sv[lane] : -1e30f;
        int bi = (lane < 8) ? si[lane] : 0;
        float bs = (lane < 8) ? ss[lane] : 0.0f;
        float gm = bv;
        int gi = bi;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
            if (ov > gm || (ov == gm && oi < gi)) {
                gm = ov; gi = oi;
            }
        }
        float d_b = bv - gm;
        float gs = (bs > 0.0f && d_b > -16.0f) ? (bs * exp2f(d_b * 1.4426950408889634f)) : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) gs += __shfl_xor_sync(0xFFFFFFFFu, gs, m);
        if (lane == 0) {
            blk_vals[blockIdx.x] = gm;
            blk_ids[blockIdx.x] = gi;
            blk_sums[blockIdx.x] = gs;
        }
    }
}

__global__ __launch_bounds__(256)
void markov_argmax_conf_stage2_k(
    const float* __restrict__ blk_vals,
    const int* __restrict__ blk_ids,
    const float* __restrict__ blk_sums,
    float* __restrict__ out_val,
    int* __restrict__ out_id,
    int n_blks
) {
    int tid = threadIdx.x;
    float my_v = (tid < n_blks) ? blk_vals[tid] : -1e30f;
    int my_i = (tid < n_blks) ? blk_ids[tid] : 0;
    float my_s = (tid < n_blks) ? blk_sums[tid] : 0.0f;
    float bv = my_v;
    int bi = my_i;
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov; bi = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float s_gmax;
    __shared__ int s_gid;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float gm = (lane < 8) ? sv[lane] : -1e30f;
        int gi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
            if (ov > gm || (ov == gm && oi < gi)) {
                gm = ov; gi = oi;
            }
        }
        if (lane == 0) {
            s_gmax = gm;
            s_gid = gi;
        }
    }
    __syncthreads();
    float d = my_v - s_gmax;
    float sc = (my_s > 0.0f && d > -16.0f) ? (my_s * exp2f(d * 1.4426950408889634f)) : 0.0f;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) sc += __shfl_xor_sync(0xFFFFFFFFu, sc, m);
    if (lane == 0) sv[warp] = sc;
    __syncthreads();
    if (warp == 0) {
        float gs = (lane < 8) ? sv[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) gs += __shfl_xor_sync(0xFFFFFFFFu, gs, m);
        if (lane == 0) {
            out_val[0] = s_gmax;
            out_val[1] = gs;
            out_id[0] = s_gid;
        }
    }
}

__global__ __launch_bounds__(256)
void markov_argmax_conf_i8_stage1_f16_k(
    const half* __restrict__ logits_row,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const __nv_bfloat16* __restrict__ markov_embed,
    int prev_tok,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    float* __restrict__ blk_sums,
    int vocab_local,
    int rank
) {
    __shared__ alignas(16) float s_emb[256];
    int tid = threadIdx.x;
    for (int i = tid; i < rank; i += 256) {
        s_emb[i] = __bfloat162float(markov_embed[(size_t)prev_tok * rank + i]);
    }
    __syncthreads();
    float best_v = -1e30f;
    int best_i = 0;
    float sum_e = 0.0f;
    int sub_id = tid >> 3;
    int lane8 = tid & 7;
    int r16 = rank >> 4;
    const float4* s_emb4 = reinterpret_cast<const float4*>(s_emb);
    for (int v = blockIdx.x * 32 + sub_id; v < vocab_local; v += gridDim.x * 32) {
        const uint4* mh16 = reinterpret_cast<const uint4*>(markov_head_i8 + (size_t)v * rank);
        float dot = 0.0f;
        for (int i16 = lane8; i16 < r16; i16 += 8) {
            uint4 wq = __ldg(mh16 + i16);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wq);
            float4 e0 = s_emb4[i16 * 4 + 0];
            float4 e1 = s_emb4[i16 * 4 + 1];
            float4 e2 = s_emb4[i16 * 4 + 2];
            float4 e3 = s_emb4[i16 * 4 + 3];
            dot = fmaf((float)wb[0], e0.x, fmaf((float)wb[1], e0.y, fmaf((float)wb[2], e0.z, fmaf((float)wb[3], e0.w, dot))));
            dot = fmaf((float)wb[4], e1.x, fmaf((float)wb[5], e1.y, fmaf((float)wb[6], e1.z, fmaf((float)wb[7], e1.w, dot))));
            dot = fmaf((float)wb[8], e2.x, fmaf((float)wb[9], e2.y, fmaf((float)wb[10], e2.z, fmaf((float)wb[11], e2.w, dot))));
            dot = fmaf((float)wb[12], e3.x, fmaf((float)wb[13], e3.y, fmaf((float)wb[14], e3.z, fmaf((float)wb[15], e3.w, dot))));
        }
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (lane8 == 0) {
            float sc = __half2float(__ldg(markov_scale + v));
            float val = __half2float(__ldg(logits_row + v)) + dot * sc;
            if (val > best_v || (val == best_v && v < best_i)) {
                float d = best_v - val;
                sum_e = (d > -16.0f ? sum_e * exp2f(d * 1.4426950408889634f) : 0.0f) + 1.0f;
                best_v = val;
                best_i = v;
            } else {
                float d = val - best_v;
                if (d > -16.0f) sum_e += exp2f(d * 1.4426950408889634f);
            }
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    float wmax = best_v;
    int wid_i = best_i;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, wmax, m);
        int oi = __shfl_xor_sync(0xFFFFFFFFu, wid_i, m);
        if (ov > wmax || (ov == wmax && oi < wid_i)) {
            wmax = ov; wid_i = oi;
        }
    }
    float d_w = best_v - wmax;
    float ws = (sum_e > 0.0f && d_w > -16.0f) ? (sum_e * exp2f(d_w * 1.4426950408889634f)) : 0.0f;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ws += __shfl_xor_sync(0xFFFFFFFFu, ws, m);
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float ss[8];
    if (lane == 0) {
        sv[warp] = wmax;
        si[warp] = wid_i;
        ss[warp] = ws;
    }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? sv[lane] : -1e30f;
        int bi = (lane < 8) ? si[lane] : 0;
        float bs = (lane < 8) ? ss[lane] : 0.0f;
        float gm = bv;
        int gi = bi;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
            if (ov > gm || (ov == gm && oi < gi)) {
                gm = ov; gi = oi;
            }
        }
        float d_b = bv - gm;
        float gs = (bs > 0.0f && d_b > -16.0f) ? (bs * exp2f(d_b * 1.4426950408889634f)) : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) gs += __shfl_xor_sync(0xFFFFFFFFu, gs, m);
        if (lane == 0) {
            blk_vals[blockIdx.x] = gm;
            blk_ids[blockIdx.x] = gi;
            blk_sums[blockIdx.x] = gs;
        }
    }
}

void rad_cuda_markov_argmax_conf_f16(
    const half* logits_row,
    const half* markov_head,
    const __nv_bfloat16* markov_embed,
    int prev_tok,
    float* blk_vals,
    int* blk_ids,
    float* out_val,
    int* out_id,
    int vocab_local,
    int rank,
    cudaStream_t stream
) {
    int n_blks = (vocab_local + 255) / 256;
    if (n_blks > 256) n_blks = 256;
    if (n_blks < 1) n_blks = 1;
    float* blk_sums = blk_vals + 256;
    markov_argmax_conf_stage1_f16_k<<<n_blks, 256, 0, stream>>>(
        logits_row, markov_head, markov_embed, prev_tok, blk_vals, blk_ids, blk_sums, vocab_local, rank
    );
    markov_argmax_conf_stage2_k<<<1, 256, 0, stream>>>(blk_vals, blk_ids, blk_sums, out_val, out_id, n_blks);
}

__global__ __launch_bounds__(256)
void markov_top2_conf_i8_stage1_f16_k(
    const half* __restrict__ logits_row,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const __nv_bfloat16* __restrict__ markov_embed,
    int prev_tok,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    float* __restrict__ blk_sums,
    float* __restrict__ blk_vals2,
    int* __restrict__ blk_ids2,
    int vocab_local,
    int rank
) {
    __shared__ alignas(16) float s_emb[256];
    int tid = threadIdx.x;
    for (int i = tid; i < rank; i += 256) {
        s_emb[i] = __bfloat162float(markov_embed[(size_t)prev_tok * rank + i]);
    }
    __syncthreads();
    float b1_v = -1e30f, b2_v = -1e30f;
    int b1_i = 0, b2_i = 0;
    float sum_e = 0.0f;
    int sub_id = tid >> 3;
    int lane8 = tid & 7;
    int r16 = rank >> 4;
    const float4* s_emb4 = reinterpret_cast<const float4*>(s_emb);
    for (int v = blockIdx.x * 32 + sub_id; v < vocab_local; v += gridDim.x * 32) {
        const uint4* mh16 = reinterpret_cast<const uint4*>(markov_head_i8 + (size_t)v * rank);
        float dot = 0.0f;
        for (int i16 = lane8; i16 < r16; i16 += 8) {
            uint4 wq = __ldg(mh16 + i16);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wq);
            float4 e0 = s_emb4[i16 * 4 + 0];
            float4 e1 = s_emb4[i16 * 4 + 1];
            float4 e2 = s_emb4[i16 * 4 + 2];
            float4 e3 = s_emb4[i16 * 4 + 3];
            dot = fmaf((float)wb[0], e0.x, fmaf((float)wb[1], e0.y, fmaf((float)wb[2], e0.z, fmaf((float)wb[3], e0.w, dot))));
            dot = fmaf((float)wb[4], e1.x, fmaf((float)wb[5], e1.y, fmaf((float)wb[6], e1.z, fmaf((float)wb[7], e1.w, dot))));
            dot = fmaf((float)wb[8], e2.x, fmaf((float)wb[9], e2.y, fmaf((float)wb[10], e2.z, fmaf((float)wb[11], e2.w, dot))));
            dot = fmaf((float)wb[12], e3.x, fmaf((float)wb[13], e3.y, fmaf((float)wb[14], e3.z, fmaf((float)wb[15], e3.w, dot))));
        }
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (lane8 == 0) {
            float sc = __half2float(__ldg(markov_scale + v));
            float val = __half2float(__ldg(logits_row + v)) + dot * sc;
            if (val > b1_v || (val == b1_v && v < b1_i)) {
                float d = b1_v - val;
                sum_e = (d > -16.0f ? sum_e * exp2f(d * 1.4426950408889634f) : 0.0f) + 1.0f;
                b2_v = b1_v; b2_i = b1_i;
                b1_v = val; b1_i = v;
            } else {
                float d = val - b1_v;
                if (d > -16.0f) sum_e += exp2f(d * 1.4426950408889634f);
                if (val > b2_v || (val == b2_v && v < b2_i)) {
                    b2_v = val; b2_i = v;
                }
            }
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    float w1_v = b1_v, w2_v = b2_v;
    int w1_i = b1_i, w2_i = b2_i;
    auto merge2 = [](float& a1v, int& a1i, float& a2v, int& a2i, float cv, int ci) {
        if (cv > -1e29f) {
            if (cv > a1v || (cv == a1v && ci < a1i)) {
                if (a1i != ci) { a2v = a1v; a2i = a1i; }
                a1v = cv; a1i = ci;
            } else if (ci != a1i && (cv > a2v || (cv == a2v && ci < a2i))) {
                a2v = cv; a2i = ci;
            }
        }
    };
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float o1v = __shfl_xor_sync(0xFFFFFFFFu, w1_v, m);
        int o1i = __shfl_xor_sync(0xFFFFFFFFu, w1_i, m);
        float o2v = __shfl_xor_sync(0xFFFFFFFFu, w2_v, m);
        int o2i = __shfl_xor_sync(0xFFFFFFFFu, w2_i, m);
        merge2(w1_v, w1_i, w2_v, w2_i, o1v, o1i);
        merge2(w1_v, w1_i, w2_v, w2_i, o2v, o2i);
    }
    float d_w = b1_v - w1_v;
    float ws = (sum_e > 0.0f && d_w > -16.0f) ? (sum_e * exp2f(d_w * 1.4426950408889634f)) : 0.0f;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ws += __shfl_xor_sync(0xFFFFFFFFu, ws, m);
    __shared__ float sv1[8], sv2[8], ss[8];
    __shared__ int si1[8], si2[8];
    if (lane == 0) {
        sv1[warp] = w1_v; si1[warp] = w1_i;
        sv2[warp] = w2_v; si2[warp] = w2_i;
        ss[warp] = ws;
    }
    __syncthreads();
    if (warp == 0) {
        float g1v = (lane < 8) ? sv1[lane] : -1e30f;
        int g1i = (lane < 8) ? si1[lane] : 0;
        float g2v = (lane < 8) ? sv2[lane] : -1e30f;
        int g2i = (lane < 8) ? si2[lane] : 0;
        float my1v = g1v;
        float my_s = (lane < 8) ? ss[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            float o1v = __shfl_xor_sync(0xFFFFFFFFu, g1v, m);
            int o1i = __shfl_xor_sync(0xFFFFFFFFu, g1i, m);
            float o2v = __shfl_xor_sync(0xFFFFFFFFu, g2v, m);
            int o2i = __shfl_xor_sync(0xFFFFFFFFu, g2i, m);
            merge2(g1v, g1i, g2v, g2i, o1v, o1i);
            merge2(g1v, g1i, g2v, g2i, o2v, o2i);
        }
        float d_b = my1v - g1v;
        float gs = (my_s > 0.0f && d_b > -16.0f) ? (my_s * exp2f(d_b * 1.4426950408889634f)) : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) gs += __shfl_xor_sync(0xFFFFFFFFu, gs, m);
        if (lane == 0) {
            blk_vals[blockIdx.x] = g1v;
            blk_ids[blockIdx.x] = g1i;
            blk_sums[blockIdx.x] = gs;
            blk_vals2[blockIdx.x] = g2v;
            blk_ids2[blockIdx.x] = g2i;
        }
    }
}

__global__ __launch_bounds__(256)
void markov_top2_conf_stage2_k(
    const float* __restrict__ blk_vals,
    const int* __restrict__ blk_ids,
    const float* __restrict__ blk_sums,
    const float* __restrict__ blk_vals2,
    const int* __restrict__ blk_ids2,
    float* __restrict__ out_val,
    int* __restrict__ out_id,
    int n_blks
) {
    int tid = threadIdx.x;
    float my1v = (tid < n_blks) ? blk_vals[tid] : -1e30f;
    int my1i = (tid < n_blks) ? blk_ids[tid] : 0;
    float my2v = (tid < n_blks) ? blk_vals2[tid] : -1e30f;
    int my2i = (tid < n_blks) ? blk_ids2[tid] : 0;
    float my_s = (tid < n_blks) ? blk_sums[tid] : 0.0f;
    float w1v = my1v, w2v = my2v;
    int w1i = my1i, w2i = my2i;
    auto merge2 = [](float& a1v, int& a1i, float& a2v, int& a2i, float cv, int ci) {
        if (cv > -1e29f) {
            if (cv > a1v || (cv == a1v && ci < a1i)) {
                if (a1i != ci) { a2v = a1v; a2i = a1i; }
                a1v = cv; a1i = ci;
            } else if (ci != a1i && (cv > a2v || (cv == a2v && ci < a2i))) {
                a2v = cv; a2i = ci;
            }
        }
    };
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float o1v = __shfl_xor_sync(0xFFFFFFFFu, w1v, m);
        int o1i = __shfl_xor_sync(0xFFFFFFFFu, w1i, m);
        float o2v = __shfl_xor_sync(0xFFFFFFFFu, w2v, m);
        int o2i = __shfl_xor_sync(0xFFFFFFFFu, w2i, m);
        merge2(w1v, w1i, w2v, w2i, o1v, o1i);
        merge2(w1v, w1i, w2v, w2i, o2v, o2i);
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float sv1[8], sv2[8];
    __shared__ int si1[8], si2[8];
    __shared__ float s_gmax;
    __shared__ float ss[8];
    if (lane == 0) {
        sv1[warp] = w1v; si1[warp] = w1i;
        sv2[warp] = w2v; si2[warp] = w2i;
    }
    __syncthreads();
    if (warp == 0) {
        float g1v = (lane < 8) ? sv1[lane] : -1e30f;
        int g1i = (lane < 8) ? si1[lane] : 0;
        float g2v = (lane < 8) ? sv2[lane] : -1e30f;
        int g2i = (lane < 8) ? si2[lane] : 0;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            float o1v = __shfl_xor_sync(0xFFFFFFFFu, g1v, m);
            int o1i = __shfl_xor_sync(0xFFFFFFFFu, g1i, m);
            float o2v = __shfl_xor_sync(0xFFFFFFFFu, g2v, m);
            int o2i = __shfl_xor_sync(0xFFFFFFFFu, g2i, m);
            merge2(g1v, g1i, g2v, g2i, o1v, o1i);
            merge2(g1v, g1i, g2v, g2i, o2v, o2i);
        }
        if (lane == 0) {
            s_gmax = g1v;
            out_val[0] = g1v;
            out_val[2] = g2v;
            out_id[0] = g1i;
            out_id[1] = g2i;
        }
    }
    __syncthreads();
    float d = my1v - s_gmax;
    float s = (my_s > 0.0f && d > -16.0f) ? (my_s * exp2f(d * 1.4426950408889634f)) : 0.0f;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, m);
    if (lane == 0) ss[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float gs = (lane < 8) ? ss[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) gs += __shfl_xor_sync(0xFFFFFFFFu, gs, m);
        if (lane == 0) out_val[1] = gs;
    }
}

void rad_cuda_markov_top2_conf_i8_f16(
    const half* logits_row,
    const int8_t* markov_head_i8,
    const half* markov_scale,
    const __nv_bfloat16* markov_embed,
    int prev_tok,
    float* blk_vals,
    int* blk_ids,
    float* out_val,
    int* out_id,
    int vocab_local,
    int rank,
    cudaStream_t stream
) {
    int n_blks = (vocab_local + 255) / 256;
    if (n_blks > 256) n_blks = 256;
    if (n_blks < 1) n_blks = 1;
    float* blk_sums = blk_vals + 256;
    float* blk_vals2 = blk_vals + 512;
    int* blk_ids2 = blk_ids + 256;
    markov_top2_conf_i8_stage1_f16_k<<<n_blks, 256, 0, stream>>>(
        logits_row, markov_head_i8, markov_scale, markov_embed, prev_tok,
        blk_vals, blk_ids, blk_sums, blk_vals2, blk_ids2, vocab_local, rank
    );
    markov_top2_conf_stage2_k<<<1, 256, 0, stream>>>(
        blk_vals, blk_ids, blk_sums, blk_vals2, blk_ids2, out_val, out_id, n_blks
    );
}

void rad_cuda_markov_argmax_conf_i8_f16(
    const half* logits_row,
    const int8_t* markov_head_i8,
    const half* markov_scale,
    const __nv_bfloat16* markov_embed,
    int prev_tok,
    float* blk_vals,
    int* blk_ids,
    float* out_val,
    int* out_id,
    int vocab_local,
    int rank,
    cudaStream_t stream
) {
    int n_blks = (vocab_local + 255) / 256;
    if (n_blks > 256) n_blks = 256;
    if (n_blks < 1) n_blks = 1;
    float* blk_sums = blk_vals + 256;
    markov_argmax_conf_i8_stage1_f16_k<<<n_blks, 256, 0, stream>>>(
        logits_row, markov_head_i8, markov_scale, markov_embed, prev_tok, blk_vals, blk_ids, blk_sums, vocab_local, rank
    );
    markov_argmax_conf_stage2_k<<<1, 256, 0, stream>>>(blk_vals, blk_ids, blk_sums, out_val, out_id, n_blks);
}

__global__ __launch_bounds__(256)
void markov_topk32_i8_stage1_f16_k(
    const half* __restrict__ logits_row,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const __nv_bfloat16* __restrict__ markov_embed,
    int prev_tok,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    int vocab_local,
    int rank
) {
    __shared__ alignas(16) float s_emb[256];
    int tid = threadIdx.x;
    for (int i = tid; i < rank; i += 256) {
        s_emb[i] = __bfloat162float(markov_embed[(size_t)prev_tok * rank + i]);
    }
    __syncthreads();
    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int ti[4] = {0, 0, 0, 0};
    int sub_id = tid >> 3;
    int lane8 = tid & 7;
    int r16 = rank >> 4;
    const float4* s_emb4 = reinterpret_cast<const float4*>(s_emb);
    for (int v = blockIdx.x * 32 + sub_id; v < vocab_local; v += gridDim.x * 32) {
        const uint4* mh16 = reinterpret_cast<const uint4*>(markov_head_i8 + (size_t)v * rank);
        float dot = 0.0f;
        for (int i16 = lane8; i16 < r16; i16 += 8) {
            uint4 wq = __ldg(mh16 + i16);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wq);
            float4 e0 = s_emb4[i16 * 4 + 0];
            float4 e1 = s_emb4[i16 * 4 + 1];
            float4 e2 = s_emb4[i16 * 4 + 2];
            float4 e3 = s_emb4[i16 * 4 + 3];
            dot = fmaf((float)wb[0], e0.x, fmaf((float)wb[1], e0.y, fmaf((float)wb[2], e0.z, fmaf((float)wb[3], e0.w, dot))));
            dot = fmaf((float)wb[4], e1.x, fmaf((float)wb[5], e1.y, fmaf((float)wb[6], e1.z, fmaf((float)wb[7], e1.w, dot))));
            dot = fmaf((float)wb[8], e2.x, fmaf((float)wb[9], e2.y, fmaf((float)wb[10], e2.z, fmaf((float)wb[11], e2.w, dot))));
            dot = fmaf((float)wb[12], e3.x, fmaf((float)wb[13], e3.y, fmaf((float)wb[14], e3.z, fmaf((float)wb[15], e3.w, dot))));
        }
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (lane8 == 0) {
            float sc = __half2float(__ldg(markov_scale + v));
            float val = __half2float(__ldg(logits_row + v)) + dot * sc;
            if (val > tv[3]) {
                tv[3] = val; ti[3] = v;
                if (tv[3] > tv[2]) { float fv = tv[2]; int fi = ti[2]; tv[2] = tv[3]; ti[2] = ti[3]; tv[3] = fv; ti[3] = fi; }
                if (tv[2] > tv[1]) { float fv = tv[1]; int fi = ti[1]; tv[1] = tv[2]; ti[1] = ti[2]; tv[2] = fv; ti[2] = fi; }
                if (tv[1] > tv[0]) { float fv = tv[0]; int fi = ti[0]; tv[0] = tv[1]; ti[0] = ti[1]; tv[1] = fv; ti[1] = fi; }
            }
        }
    }
    __shared__ float sv[128];
    __shared__ int si[128];
    __shared__ float wv[4];
    __shared__ int ws[4];
    if (lane8 == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sv[sub_id * 4 + j] = tv[j];
            si[sub_id * 4 + j] = ti[j];
        }
    }
    __syncthreads();
    int lane = tid & 31;
    int warp = tid >> 5;
    for (int k = 0; k < 16; ++k) {
        if (warp < 4) {
            float bv = sv[tid];
            int bs = tid;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, s);
                int os = __shfl_xor_sync(0xFFFFFFFFu, bs, s);
                if (ov > bv || (ov == bv && si[os] < si[bs])) {
                    bv = ov; bs = os;
                }
            }
            if (lane == 0) {
                wv[warp] = bv;
                ws[warp] = bs;
            }
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 4) ? wv[lane] : -1e30f;
            int s_idx = (lane < 4) ? ws[lane] : 0;
            #pragma unroll
            for (int s = 2; s > 0; s >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, s);
                int os = __shfl_xor_sync(0xFFFFFFFFu, s_idx, s);
                if (ov > v || (ov == v && si[os] < si[s_idx])) {
                    v = ov; s_idx = os;
                }
            }
            if (lane == 0) {
                blk_vals[(size_t)blockIdx.x * 16 + k] = sv[s_idx];
                blk_ids[(size_t)blockIdx.x * 16 + k] = si[s_idx];
                sv[s_idx] = -1e30f;
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void markov_topk32_stage2_k(
    const float* __restrict__ blk_vals,
    const int* __restrict__ blk_ids,
    float* __restrict__ out_vals,
    int* __restrict__ out_ids,
    int total
) {
    int t = threadIdx.x;
    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int ti[4] = {0, 0, 0, 0};
    for (int i = t; i < total; i += 256) {
        float v = blk_vals[i];
        int id = blk_ids[i];
        if (v > tv[3]) {
            tv[3] = v; ti[3] = id;
            if (tv[3] > tv[2]) { float fv = tv[2]; int fi = ti[2]; tv[2] = tv[3]; ti[2] = ti[3]; tv[3] = fv; ti[3] = fi; }
            if (tv[2] > tv[1]) { float fv = tv[1]; int fi = ti[1]; tv[1] = tv[2]; ti[1] = ti[2]; tv[2] = fv; ti[2] = fi; }
            if (tv[1] > tv[0]) { float fv = tv[0]; int fi = ti[0]; tv[0] = tv[1]; ti[0] = ti[1]; tv[1] = fv; ti[1] = fi; }
        }
    }
    __shared__ float sv[1024];
    __shared__ int si[1024];
    __shared__ float wv[8];
    __shared__ int ws[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[t * 4 + j] = tv[j];
        si[t * 4 + j] = ti[j];
    }
    __syncthreads();
    int lane = t & 31;
    int warp = t >> 5;
    for (int k = 0; k < 32; ++k) {
        float bv = -1e30f;
        int bs = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int idx = t + j * 256;
            float v = sv[idx];
            if (v > bv) {
                bv = v; bs = idx;
            }
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, s);
            int os = __shfl_xor_sync(0xFFFFFFFFu, bs, s);
            if (ov > bv || (ov == bv && si[os] < si[bs])) {
                bv = ov; bs = os;
            }
        }
        if (lane == 0) {
            wv[warp] = bv;
            ws[warp] = bs;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? wv[lane] : -1e30f;
            int s_idx = (lane < 8) ? ws[lane] : 0;
            #pragma unroll
            for (int s = 4; s > 0; s >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, v, s);
                int os = __shfl_xor_sync(0xFFFFFFFFu, s_idx, s);
                if (ov > v || (ov == v && si[os] < si[s_idx])) {
                    v = ov; s_idx = os;
                }
            }
            if (lane == 0) {
                out_vals[k] = sv[s_idx];
                out_ids[k] = si[s_idx];
                sv[s_idx] = -1e30f;
            }
        }
        __syncthreads();
    }
}

void rad_cuda_markov_topk32_i8_f16(
    const half* logits_row,
    const int8_t* markov_head_i8,
    const half* markov_scale,
    const __nv_bfloat16* markov_embed,
    int prev_tok,
    float* blk_vals,
    int* blk_ids,
    float* out_vals,
    int* out_ids,
    int vocab_local,
    int rank,
    cudaStream_t stream
) {
    int n_blks = 128;
    markov_topk32_i8_stage1_f16_k<<<n_blks, 256, 0, stream>>>(
        logits_row, markov_head_i8, markov_scale, markov_embed, prev_tok, blk_vals, blk_ids, vocab_local, rank
    );
    markov_topk32_stage2_k<<<1, 256, 0, stream>>>(blk_vals, blk_ids, out_vals, out_ids, n_blks * 16);
}

__global__ __launch_bounds__(256)
void dspark_conf_base_f16_k(
    const half* __restrict__ hid,
    const half* __restrict__ cw,
    float* __restrict__ out_base,
    int D
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    int d4 = D >> 2;
    const uint2* h4 = reinterpret_cast<const uint2*>(hid + (size_t)mr * D);
    const uint2* w4 = reinterpret_cast<const uint2*>(cw);
    float acc = 0.0f;
    for (int i = t; i < d4; i += 256) {
        uint2 hq = __ldg(h4 + i);
        uint2 wq = __ldg(w4 + i);
        float2 ha = __half22float2(*reinterpret_cast<const half2*>(&hq.x));
        float2 hb = __half22float2(*reinterpret_cast<const half2*>(&hq.y));
        float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wq.x));
        float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wq.y));
        acc = fmaf(ha.x, wa.x, fmaf(ha.y, wa.y, fmaf(hb.x, wb.x, fmaf(hb.y, wb.y, acc))));
    }
    int lane = t & 31;
    int warp = t >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) out_base[mr] = v;
    }
}

__global__ __launch_bounds__(256)
void dspark_conf_base_streams_k(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ pre_b,
    const half* __restrict__ cw,
    float* __restrict__ out_base,
    int D
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    int d4 = D >> 2;
    float p0 = pre_b ? pre_b[(size_t)mr * 4 + 0] : 1.0f;
    float p1 = pre_b ? pre_b[(size_t)mr * 4 + 1] : 0.0f;
    float p2 = pre_b ? pre_b[(size_t)mr * 4 + 2] : 0.0f;
    float p3 = pre_b ? pre_b[(size_t)mr * 4 + 3] : 0.0f;
    const uint2* sr4 = reinterpret_cast<const uint2*>(streams + (size_t)mr * 4 * D);
    const uint2* w4 = reinterpret_cast<const uint2*>(cw);
    float acc = 0.0f;
    for (int i = t; i < d4; i += 256) {
        float4 x0 = rtr_bf16x4_to_f4(__ldg(sr4 + 0 * d4 + i));
        float4 x1 = rtr_bf16x4_to_f4(__ldg(sr4 + 1 * d4 + i));
        float4 x2 = rtr_bf16x4_to_f4(__ldg(sr4 + 2 * d4 + i));
        float4 x3 = rtr_bf16x4_to_f4(__ldg(sr4 + 3 * d4 + i));
        float vx = p0 * x0.x + p1 * x1.x + p2 * x2.x + p3 * x3.x;
        float vy = p0 * x0.y + p1 * x1.y + p2 * x2.y + p3 * x3.y;
        float vz = p0 * x0.z + p1 * x1.z + p2 * x2.z + p3 * x3.z;
        float vw = p0 * x0.w + p1 * x1.w + p2 * x2.w + p3 * x3.w;
        uint2 wq = __ldg(w4 + i);
        float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wq.x));
        float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wq.y));
        acc = fmaf(vx, wa.x, fmaf(vy, wa.y, fmaf(vz, wb.x, fmaf(vw, wb.y, acc))));
    }
    int lane = t & 31;
    int warp = t >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) out_base[mr] = v;
    }
}

void rad_cuda_dspark_conf_base_streams(
    const __nv_bfloat16* streams,
    const float* pre_b,
    const half* cw,
    float* out_base,
    int M,
    int D,
    cudaStream_t stream
) {
    if (M <= 0 || D <= 0) return;
    dspark_conf_base_streams_k<<<M, 256, 0, stream>>>(streams, pre_b, cw, out_base, D);
}

void rad_cuda_dspark_conf_base_f16(
    const half* hid,
    const half* cw,
    float* out_base,
    int M,
    int D,
    cudaStream_t stream
) {
    if (M <= 0 || D <= 0) return;
    dspark_conf_base_f16_k<<<M, 256, 0, stream>>>(hid, cw, out_base, D);
}

__device__ __forceinline__ float hfd_rademacher_sign_r(uint64_t salt, uint32_t idx) {
    uint64_t z = salt ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float hfd_project_key16_lane_r(const __nv_bfloat16* __restrict__ me_row, int lane16) {
    float a = 0.0f;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        uint32_t d = (uint32_t)(lane16 + (t << 4));
        a = fmaf(hfd_rademacher_sign_r(0x9E3779B97F4A7C15ULL, d), __bfloat162float(__ldg(me_row + d)), a);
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

__global__ __launch_bounds__(256, 4)
void hfd_reset_slot_k(
    __nv_bfloat16* __restrict__ f_slot,
    __nv_bfloat16* __restrict__ b_slot,
    uint8_t* __restrict__ act_slot,
    size_t f_elems,
    size_t b_elems
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    size_t f4 = f_elems >> 3;
    for (size_t i = tid; i < f4; i += stride) reinterpret_cast<uint4*>(f_slot)[i] = z;
    size_t b4 = b_elems >> 3;
    for (size_t i = tid; i < b4; i += stride) reinterpret_cast<uint4*>(b_slot)[i] = z;
    for (size_t i = (b4 << 3) + tid; i < b_elems; i += stride) b_slot[i] = __float2bfloat16(0.0f);
    if (act_slot) {
        size_t a4 = b_elems >> 4;
        for (size_t i = tid; i < a4; i += stride) reinterpret_cast<uint4*>(act_slot)[i] = z;
        for (size_t i = (a4 << 4) + tid; i < b_elems; i += stride) act_slot[i] = 0u;
    }
}

__global__ __launch_bounds__(32, 1)
void hfd_pa_update_miss_k(
    __nv_bfloat16* __restrict__ f_slot,
    __nv_bfloat16* __restrict__ b_slot,
    uint8_t* __restrict__ act_slot,
    const __nv_bfloat16* __restrict__ me_full,
    int prev_tok,
    int target_tok,
    int draft_tok,
    int vocab_off,
    int vocab_local,
    int vocab_total,
    int rank,
    float lr_scale
) {
    int lane = threadIdx.x;
    if (lane >= 16) return;
    int ptok = prev_tok < 0 ? 0 : (prev_tok >= vocab_total ? vocab_total - 1 : prev_tok);
    float k_r = hfd_project_key16_lane_r(me_full + (size_t)ptok * rank, lane);
    float eta_b = 0.22f * lr_scale;
    float eta_f = 0.50f * lr_scale;
    auto update_tok = [&](int v, float db, float df) {
        float fv = __bfloat162float(f_slot[(size_t)v * 16 + lane]) + df * k_r;
        fv = fmaxf(-1.5f, fminf(1.5f, fv));
        f_slot[(size_t)v * 16 + lane] = __float2bfloat16(fv);
        float f2 = fv * fv;
        #pragma unroll
        for (int st = 8; st >= 1; st >>= 1) f2 += __shfl_xor_sync(0x0000FFFFu, f2, st);
        if (lane == 0) {
            float bv = fmaxf(-2.0f, fminf(2.0f, __bfloat162float(b_slot[v]) + db));
            b_slot[v] = __float2bfloat16(bv);
            if (act_slot) {
                float ub = fminf(3.0f, fabsf(bv) + sqrtf(f2) + 0.03f);
                int ub_q = max(1, min(240, __float2int_ru(ub * 80.0f)));
                act_slot[v] = (uint8_t)ub_q;
            }
        }
    };
    if (target_tok >= vocab_off && target_tok < vocab_off + vocab_local) {
        update_tok(target_tok - vocab_off, eta_b, eta_f);
    }
    if (draft_tok >= vocab_off && draft_tok < vocab_off + vocab_local && draft_tok != target_tok) {
        update_tok(draft_tok - vocab_off, -0.5f * eta_b, -0.5f * eta_f);
    }
}

__global__ __launch_bounds__(256)
void markov_top2_conf_hfd_sp_i8_stage1_f16_k(
    const half* __restrict__ logits_row,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const __nv_bfloat16* __restrict__ markov_embed,
    int prev_tok,
    const __nv_bfloat16* __restrict__ hfd_f,
    const __nv_bfloat16* __restrict__ hfd_b,
    const uint8_t* __restrict__ hfd_act,
    int sp_tok,
    float sp_boost,
    int vocab_off,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    float* __restrict__ blk_sums,
    float* __restrict__ blk_vals2,
    int* __restrict__ blk_ids2,
    int vocab_local,
    int rank
) {
    __shared__ alignas(16) float s_emb[256];
    __shared__ float s_hk[16];
    int tid = threadIdx.x;
    for (int i = tid; i < rank; i += 256) {
        s_emb[i] = __bfloat162float(markov_embed[(size_t)prev_tok * rank + i]);
    }
    if (hfd_act && tid < 16) {
        s_hk[tid] = hfd_project_key16_lane_r(markov_embed + (size_t)prev_tok * rank, tid);
    }
    __syncthreads();
    int sp_local = (sp_tok >= vocab_off && sp_tok < vocab_off + vocab_local) ? (sp_tok - vocab_off) : -1;
    float b1_v = -1e30f, b2_v = -1e30f;
    int b1_i = 0, b2_i = 0;
    float sum_e = 0.0f;
    int sub_id = tid >> 3;
    int lane8 = tid & 7;
    int r16 = rank >> 4;
    const float4* s_emb4 = reinterpret_cast<const float4*>(s_emb);
    for (int v = blockIdx.x * 32 + sub_id; v < vocab_local; v += gridDim.x * 32) {
        const uint4* mh16 = reinterpret_cast<const uint4*>(markov_head_i8 + (size_t)v * rank);
        float dot = 0.0f;
        for (int i16 = lane8; i16 < r16; i16 += 8) {
            uint4 wq = __ldg(mh16 + i16);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wq);
            float4 e0 = s_emb4[i16 * 4 + 0];
            float4 e1 = s_emb4[i16 * 4 + 1];
            float4 e2 = s_emb4[i16 * 4 + 2];
            float4 e3 = s_emb4[i16 * 4 + 3];
            dot = fmaf((float)wb[0], e0.x, fmaf((float)wb[1], e0.y, fmaf((float)wb[2], e0.z, fmaf((float)wb[3], e0.w, dot))));
            dot = fmaf((float)wb[4], e1.x, fmaf((float)wb[5], e1.y, fmaf((float)wb[6], e1.z, fmaf((float)wb[7], e1.w, dot))));
            dot = fmaf((float)wb[8], e2.x, fmaf((float)wb[9], e2.y, fmaf((float)wb[10], e2.z, fmaf((float)wb[11], e2.w, dot))));
            dot = fmaf((float)wb[12], e3.x, fmaf((float)wb[13], e3.y, fmaf((float)wb[14], e3.z, fmaf((float)wb[15], e3.w, dot))));
        }
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (lane8 == 0) {
            float sc = __half2float(__ldg(markov_scale + v));
            float val = __half2float(__ldg(logits_row + v)) + dot * sc;
            if (hfd_act && __ldg(hfd_act + v) != 0u) {
                float hd = __bfloat162float(__ldg(hfd_b + v));
                const __nv_bfloat16* fr = hfd_f + (size_t)v * 16;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    hd = fmaf(__bfloat162float(__ldg(fr + r)), s_hk[r], hd);
                }
                val += hd;
            }
            if (v == sp_local) {
                val += sp_boost;
            }
            if (val > b1_v || (val == b1_v && v < b1_i)) {
                float d = b1_v - val;
                sum_e = (d > -16.0f ? sum_e * exp2f(d * 1.4426950408889634f) : 0.0f) + 1.0f;
                b2_v = b1_v; b2_i = b1_i;
                b1_v = val; b1_i = v;
            } else {
                float d = val - b1_v;
                if (d > -16.0f) sum_e += exp2f(d * 1.4426950408889634f);
                if (val > b2_v || (val == b2_v && v < b2_i)) {
                    b2_v = val; b2_i = v;
                }
            }
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    float w1_v = b1_v, w2_v = b2_v;
    int w1_i = b1_i, w2_i = b2_i;
    auto merge2 = [](float& a1v, int& a1i, float& a2v, int& a2i, float cv, int ci) {
        if (cv > -1e29f) {
            if (cv > a1v || (cv == a1v && ci < a1i)) {
                if (a1i != ci) { a2v = a1v; a2i = a1i; }
                a1v = cv; a1i = ci;
            } else if (ci != a1i && (cv > a2v || (cv == a2v && ci < a2i))) {
                a2v = cv; a2i = ci;
            }
        }
    };
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float o1v = __shfl_xor_sync(0xFFFFFFFFu, w1_v, m);
        int o1i = __shfl_xor_sync(0xFFFFFFFFu, w1_i, m);
        float o2v = __shfl_xor_sync(0xFFFFFFFFu, w2_v, m);
        int o2i = __shfl_xor_sync(0xFFFFFFFFu, w2_i, m);
        merge2(w1_v, w1_i, w2_v, w2_i, o1v, o1i);
        merge2(w1_v, w1_i, w2_v, w2_i, o2v, o2i);
    }
    float d_w = b1_v - w1_v;
    float ws = (sum_e > 0.0f && d_w > -16.0f) ? (sum_e * exp2f(d_w * 1.4426950408889634f)) : 0.0f;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ws += __shfl_xor_sync(0xFFFFFFFFu, ws, m);
    __shared__ float sv1[8], sv2[8], ss[8];
    __shared__ int si1[8], si2[8];
    if (lane == 0) {
        sv1[warp] = w1_v; si1[warp] = w1_i;
        sv2[warp] = w2_v; si2[warp] = w2_i;
        ss[warp] = ws;
    }
    __syncthreads();
    if (warp == 0) {
        float g1v = (lane < 8) ? sv1[lane] : -1e30f;
        int g1i = (lane < 8) ? si1[lane] : 0;
        float g2v = (lane < 8) ? sv2[lane] : -1e30f;
        int g2i = (lane < 8) ? si2[lane] : 0;
        float my1v = g1v;
        float my_s = (lane < 8) ? ss[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            float o1v = __shfl_xor_sync(0xFFFFFFFFu, g1v, m);
            int o1i = __shfl_xor_sync(0xFFFFFFFFu, g1i, m);
            float o2v = __shfl_xor_sync(0xFFFFFFFFu, g2v, m);
            int o2i = __shfl_xor_sync(0xFFFFFFFFu, g2i, m);
            merge2(g1v, g1i, g2v, g2i, o1v, o1i);
            merge2(g1v, g1i, g2v, g2i, o2v, o2i);
        }
        float d_b = my1v - g1v;
        float gs = (my_s > 0.0f && d_b > -16.0f) ? (my_s * exp2f(d_b * 1.4426950408889634f)) : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) gs += __shfl_xor_sync(0xFFFFFFFFu, gs, m);
        if (lane == 0) {
            blk_vals[blockIdx.x] = g1v;
            blk_ids[blockIdx.x] = g1i;
            blk_sums[blockIdx.x] = gs;
            blk_vals2[blockIdx.x] = g2v;
            blk_ids2[blockIdx.x] = g2i;
        }
    }
}

void rad_cuda_hfd_reset_slot(
    void* hfd_f,
    void* hfd_b,
    void* hfd_act,
    int vocab_local,
    cudaStream_t stream
) {
    if (!hfd_f || !hfd_b || vocab_local <= 0) return;
    hfd_reset_slot_k<<<96, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(hfd_f),
        reinterpret_cast<__nv_bfloat16*>(hfd_b),
        reinterpret_cast<uint8_t*>(hfd_act),
        (size_t)vocab_local * 16ULL,
        (size_t)vocab_local
    );
}

void rad_cuda_hfd_pa_update_miss(
    void* hfd_f,
    void* hfd_b,
    void* hfd_act,
    const __nv_bfloat16* me_full,
    int prev_tok,
    int target_tok,
    int draft_tok,
    int vocab_off,
    int vocab_local,
    int vocab_total,
    int rank,
    float lr_scale,
    cudaStream_t stream
) {
    if (!hfd_f || !hfd_b || !me_full || target_tok == draft_tok || vocab_local <= 0) return;
    hfd_pa_update_miss_k<<<1, 32, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(hfd_f),
        reinterpret_cast<__nv_bfloat16*>(hfd_b),
        reinterpret_cast<uint8_t*>(hfd_act),
        me_full,
        prev_tok,
        target_tok,
        draft_tok,
        vocab_off,
        vocab_local,
        vocab_total,
        rank,
        lr_scale
    );
}

void rad_cuda_markov_top2_conf_hfd_sp_i8_f16(
    const half* logits_row,
    const int8_t* markov_head_i8,
    const half* markov_scale,
    const __nv_bfloat16* markov_embed,
    int prev_tok,
    const void* hfd_f,
    const void* hfd_b,
    const void* hfd_act,
    int sp_tok,
    float sp_boost,
    int vocab_off,
    float* blk_vals,
    int* blk_ids,
    float* out_val,
    int* out_id,
    int vocab_local,
    int rank,
    cudaStream_t stream
) {
    int n_blks = (vocab_local + 255) / 256;
    if (n_blks > 256) n_blks = 256;
    if (n_blks < 1) n_blks = 1;
    float* blk_sums = blk_vals + 256;
    float* blk_vals2 = blk_vals + 512;
    int* blk_ids2 = blk_ids + 256;
    markov_top2_conf_hfd_sp_i8_stage1_f16_k<<<n_blks, 256, 0, stream>>>(
        logits_row, markov_head_i8, markov_scale, markov_embed, prev_tok,
        reinterpret_cast<const __nv_bfloat16*>(hfd_f),
        reinterpret_cast<const __nv_bfloat16*>(hfd_b),
        reinterpret_cast<const uint8_t*>(hfd_act),
        sp_tok, sp_boost, vocab_off,
        blk_vals, blk_ids, blk_sums, blk_vals2, blk_ids2, vocab_local, rank
    );
    markov_top2_conf_stage2_k<<<1, 256, 0, stream>>>(
        blk_vals, blk_ids, blk_sums, blk_vals2, blk_ids2, out_val, out_id, n_blks
    );
}

__global__ __launch_bounds__(256)
void markov_shortlist512_top2_hfd_sp_i8_k(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_scores,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const __nv_bfloat16* __restrict__ markov_embed,
    int prev_tok,
    const __nv_bfloat16* __restrict__ hfd_f,
    const __nv_bfloat16* __restrict__ hfd_b,
    const uint8_t* __restrict__ hfd_act,
    int sp_tok,
    float sp_boost,
    int vocab_off,
    float* __restrict__ out_val,
    int* __restrict__ out_id,
    int vocab_local,
    int rank
) {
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
    float mf = (tid < rank) ? __bfloat162float(__ldg(markov_embed + (size_t)prev_tok * rank + tid)) : 0.0f;
    float am = fabsf(mf);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    if (lane == 0) s_am[warp] = am;
    if (hfd_act && tid < 16) {
        s_hk[tid] = hfd_project_key16_lane_r(markov_embed + (size_t)prev_tok * rank, tid);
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
    if (tid < 256) {
        int qv = max(-127, min(127, __float2int_rn(mf * inv_me)));
        reinterpret_cast<int8_t*>(s_me_i8)[tid] = (int8_t)qv;
    }
    __syncthreads();
    int32_t me0 = s_me_i8[lane16 * 4 + 0];
    int32_t me1 = s_me_i8[lane16 * 4 + 1];
    int32_t me2 = s_me_i8[lane16 * 4 + 2];
    int32_t me3 = s_me_i8[lane16 * 4 + 3];
    float hk_r = hfd_act ? s_hk[lane16] : 0.0f;
    int sp_local = (sp_tok >= vocab_off && sp_tok < vocab_off + vocab_local) ? (sp_tok - vocab_off) : -1;
    float b1_v = -1e30f, b2_v = -1e30f;
    int b1_i = -1, b2_i = -1;
    float sum_e = 0.0f;
    for (int ci = hw; ci < 512; ci += 16) {
        int v = __ldg(cand_ids + ci);
        if (v < 0 || v >= vocab_local) continue;
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(markov_head_i8 + (size_t)v * rank + lane16 * 16));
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
            float val = __ldg(cand_scores + ci) + (float)acc_i * sc * me_sc;
            if (hfd_on) val += __bfloat162float(__ldg(hfd_b + v)) + hfd_d;
            if (v == sp_local) val += sp_boost;
            if (val > b1_v || (val == b1_v && v < b1_i)) {
                float d = b1_v - val;
                sum_e = (d > -16.0f ? sum_e * exp2f(d * 1.4426950408889634f) : 0.0f) + 1.0f;
                if (b1_i != v) { b2_v = b1_v; b2_i = b1_i; }
                b1_v = val; b1_i = v;
            } else {
                float d = val - b1_v;
                if (d > -16.0f) sum_e += exp2f(d * 1.4426950408889634f);
                if (v != b1_i && (val > b2_v || (val == b2_v && v < b2_i))) {
                    b2_v = val; b2_i = v;
                }
            }
        }
    }
    __shared__ float sv1[16], sv2[16], ss[16];
    __shared__ int si1[16], si2[16];
    if (lane16 == 0) {
        sv1[hw] = b1_v; si1[hw] = b1_i;
        sv2[hw] = b2_v; si2[hw] = b2_i;
        ss[hw] = sum_e;
    }
    __syncthreads();
    if (tid == 0) {
        float g1v = -1e30f, g2v = -1e30f;
        int g1i = 0, g2i = 0;
        auto push = [&](float cv, int ci) {
            if (cv > -1e29f) {
                if (cv > g1v || (cv == g1v && ci < g1i)) {
                    if (g1i != ci) { g2v = g1v; g2i = g1i; }
                    g1v = cv; g1i = ci;
                } else if (ci != g1i && (cv > g2v || (cv == g2v && ci < g2i))) {
                    g2v = cv; g2i = ci;
                }
            }
        };
        for (int w = 0; w < 16; ++w) {
            push(sv1[w], si1[w]);
            push(sv2[w], si2[w]);
        }
        float gs = 0.0f;
        for (int w = 0; w < 16; ++w) {
            float dw = sv1[w] - g1v;
            if (ss[w] > 0.0f && dw > -16.0f) gs += ss[w] * exp2f(dw * 1.4426950408889634f);
        }
        out_val[0] = g1v;
        out_val[1] = gs;
        out_val[2] = g2v;
        out_id[0] = g1i;
        out_id[1] = (g2v > -1e29f) ? g2i : -1;
    }
}

__global__ __launch_bounds__(256)
void markov_shortlist512_multi_hfd_sp_i8_k(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_scores,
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
    float* __restrict__ out_vals,
    int* __restrict__ out_ids,
    int n_users,
    int blk,
    int step_j,
    int vocab_local,
    int rank
) {
    int u = blockIdx.x;
    if (u >= n_users) return;
    int prev_tok = d_prev_toks[u];
    int hslot = d_hfd_slots ? d_hfd_slots[u] : -1;
    const __nv_bfloat16* hfd_f = (hfd_act_all && hslot >= 0) ? (hfd_f_all + (size_t)hslot * vocab_local * 16) : nullptr;
    const __nv_bfloat16* hfd_b = (hfd_act_all && hslot >= 0) ? (hfd_b_all + (size_t)hslot * vocab_local) : nullptr;
    const uint8_t* hfd_act = (hfd_act_all && hslot >= 0) ? (hfd_act_all + (size_t)hslot * vocab_local) : nullptr;
    int sp_tok = d_sp_toks ? d_sp_toks[u] : -1;
    float sp_boost = d_sp_boosts ? d_sp_boosts[u] : 0.0f;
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
    float mf = (tid < rank) ? __bfloat162float(__ldg(markov_embed + (size_t)prev_tok * rank + tid)) : 0.0f;
    float am = fabsf(mf);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    if (lane == 0) s_am[warp] = am;
    if (hfd_act && tid < 16) {
        s_hk[tid] = hfd_project_key16_lane_r(markov_embed + (size_t)prev_tok * rank, tid);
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
    if (tid < 256) {
        int qv = max(-127, min(127, __float2int_rn(mf * inv_me)));
        reinterpret_cast<int8_t*>(s_me_i8)[tid] = (int8_t)qv;
    }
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
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(markov_head_i8 + (size_t)v * rank + lane16 * 16));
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
        out_vals[u] = g1v;
        out_ids[u] = g1i;
    }
}

void rad_cuda_markov_shortlist512_top2_hfd_sp_i8_f16(
    const int32_t* cand_ids,
    const float* cand_scores,
    const int8_t* markov_head_i8,
    const half* markov_scale,
    const __nv_bfloat16* markov_embed,
    int prev_tok,
    const void* hfd_f,
    const void* hfd_b,
    const void* hfd_act,
    int sp_tok,
    float sp_boost,
    int vocab_off,
    float* out_val,
    int* out_id,
    int vocab_local,
    int rank,
    cudaStream_t stream
) {
    markov_shortlist512_top2_hfd_sp_i8_k<<<1, 256, 0, stream>>>(
        cand_ids, cand_scores, markov_head_i8, markov_scale, markov_embed, prev_tok,
        reinterpret_cast<const __nv_bfloat16*>(hfd_f),
        reinterpret_cast<const __nv_bfloat16*>(hfd_b),
        reinterpret_cast<const uint8_t*>(hfd_act),
        sp_tok, sp_boost, vocab_off, out_val, out_id, vocab_local, rank
    );
}

void rad_cuda_markov_shortlist512_multi_hfd_sp_i8_f16(
    const int32_t* cand_ids,
    const float* cand_scores,
    const int8_t* markov_head_i8,
    const half* markov_scale,
    const __nv_bfloat16* markov_embed,
    const int* d_prev_toks,
    const void* hfd_f_all,
    const void* hfd_b_all,
    const void* hfd_act_all,
    const int* d_hfd_slots,
    const int* d_sp_toks,
    const float* d_sp_boosts,
    int vocab_off,
    float* out_vals,
    int* out_ids,
    int n_users,
    int blk,
    int step_j,
    int vocab_local,
    int rank,
    cudaStream_t stream
) {
    if (n_users <= 0) return;
    markov_shortlist512_multi_hfd_sp_i8_k<<<n_users, 256, 0, stream>>>(
        cand_ids, cand_scores, markov_head_i8, markov_scale, markov_embed, d_prev_toks,
        reinterpret_cast<const __nv_bfloat16*>(hfd_f_all),
        reinterpret_cast<const __nv_bfloat16*>(hfd_b_all),
        reinterpret_cast<const uint8_t*>(hfd_act_all),
        d_hfd_slots, d_sp_toks, d_sp_boosts, vocab_off,
        out_vals, out_ids, n_users, blk, step_j, vocab_local, rank
    );
}

__global__ __launch_bounds__(256)
void markov_head_l2_k(
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    float* __restrict__ out_l2,
    int vocab_local,
    int rank
) {
    int hw = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    int lane16 = threadIdx.x & 15;
    uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    if (hw >= vocab_local) return;
    int acc = 0;
    for (int base = lane16 * 16; base < rank; base += 256) {
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(markov_head_i8 + (size_t)hw * rank + base));
        acc = __dp4a((int)raw.x, (int)raw.x, acc);
        acc = __dp4a((int)raw.y, (int)raw.y, acc);
        acc = __dp4a((int)raw.z, (int)raw.z, acc);
        acc = __dp4a((int)raw.w, (int)raw.w, acc);
    }
    acc += __shfl_xor_sync(hw_mask, acc, 8);
    acc += __shfl_xor_sync(hw_mask, acc, 4);
    acc += __shfl_xor_sync(hw_mask, acc, 2);
    acc += __shfl_xor_sync(hw_mask, acc, 1);
    if (lane16 == 0) {
        out_l2[hw] = sqrtf((float)acc) * __half2float(__ldg(markov_scale + hw));
    }
}

struct BaseTop2Row {
    float v1;
    float v2;
    int i1;
    int i2;
};

__global__ __launch_bounds__(256)
void logits_top2_rows_f16_k(
    const half* __restrict__ logits,
    BaseTop2Row* __restrict__ out_top2,
    int M,
    int vocab_local
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const half* row = logits + (size_t)m * vocab_local;
    float b1 = -1e30f, b2 = -1e30f;
    int i1 = 0, i2 = -1;
    if ((vocab_local & 7) == 0 && (((uintptr_t)row & 15u) == 0u)) {
        int v8_lim = vocab_local >> 3;
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        for (int v8 = tid; v8 < v8_lim; v8 += 256) {
            uint4 u = __ldg(row4 + v8);
            half2 h0 = *reinterpret_cast<const half2*>(&u.x);
            half2 h1 = *reinterpret_cast<const half2*>(&u.y);
            half2 h2 = *reinterpret_cast<const half2*>(&u.z);
            half2 h3 = *reinterpret_cast<const half2*>(&u.w);
            float vals[8] = {
                __low2float(h0), __high2float(h0),
                __low2float(h1), __high2float(h1),
                __low2float(h2), __high2float(h2),
                __low2float(h3), __high2float(h3)
            };
            int base = v8 << 3;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float val = vals[k];
                int v = base + k;
                if (val > b1 || (val == b1 && v < i1)) {
                    b2 = b1; i2 = i1;
                    b1 = val; i1 = v;
                } else if (val > b2 || (val == b2 && v < i2)) {
                    b2 = val; i2 = v;
                }
            }
        }
    } else {
        for (int v = tid; v < vocab_local; v += 256) {
            float val = __half2float(__ldg(row + v));
            if (val > b1 || (val == b1 && v < i1)) {
                b2 = b1; i2 = i1;
                b1 = val; i1 = v;
            } else if (val > b2 || (val == b2 && v < i2)) {
                b2 = val; i2 = v;
            }
        }
    }
    auto merge2 = [](float& a1, int& j1, float& a2, int& j2, float cv, int cj) {
        if (cj < 0 || cv <= -1e29f) return;
        if (cv > a1 || (cv == a1 && cj < j1)) {
            if (j1 != cj) { a2 = a1; j2 = j1; }
            a1 = cv; j1 = cj;
        } else if (cj != j1 && (cv > a2 || (cv == a2 && cj < j2))) {
            a2 = cv; j2 = cj;
        }
    };
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, b1, off);
        int oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        float o2 = __shfl_xor_sync(0xFFFFFFFFu, b2, off);
        int oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, off);
        merge2(b1, i1, b2, i2, o1, oi1);
        merge2(b1, i1, b2, i2, o2, oi2);
    }
    __shared__ float sv1[8], sv2[8];
    __shared__ int si1[8], si2[8];
    if (lane == 0) {
        sv1[warp] = b1; si1[warp] = i1;
        sv2[warp] = b2; si2[warp] = i2;
    }
    __syncthreads();
    if (warp == 0) {
        float g1 = (lane < 8) ? sv1[lane] : -1e30f;
        int gi1 = (lane < 8) ? si1[lane] : -1;
        float g2 = (lane < 8) ? sv2[lane] : -1e30f;
        int gi2 = (lane < 8) ? si2[lane] : -1;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float o1 = __shfl_xor_sync(0xFFFFFFFFu, g1, off);
            int oi1 = __shfl_xor_sync(0xFFFFFFFFu, gi1, off);
            float o2 = __shfl_xor_sync(0xFFFFFFFFu, g2, off);
            int oi2 = __shfl_xor_sync(0xFFFFFFFFu, gi2, off);
            merge2(g1, gi1, g2, gi2, o1, oi1);
            merge2(g1, gi1, g2, gi2, o2, oi2);
        }
        if (lane == 0) {
            out_top2[m].v1 = g1;
            out_top2[m].v2 = g2;
            out_top2[m].i1 = gi1;
            out_top2[m].i2 = gi2;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void markov_top2_conf_cs_hfd_sp_i8_stage1_f16_k(
    const half* __restrict__ logits_row,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const float* __restrict__ markov_head_l2,
    const BaseTop2Row* __restrict__ base_top2,
    const __nv_bfloat16* __restrict__ markov_embed,
    int prev_tok,
    const __nv_bfloat16* __restrict__ hfd_f,
    const __nv_bfloat16* __restrict__ hfd_b,
    const uint8_t* __restrict__ hfd_act,
    int sp_tok,
    float sp_boost,
    int vocab_off,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    float* __restrict__ blk_sums,
    float* __restrict__ blk_vals2,
    int* __restrict__ blk_ids2,
    int vocab_local,
    const int* __restrict__ d_prev_tok_opt = nullptr,
    const int* __restrict__ d_sp_tok_opt = nullptr,
    const float* __restrict__ d_sp_boost_opt = nullptr
) {
    __shared__ int32_t s_me_i8[64];
    __shared__ float s_am[8];
    __shared__ float s_sq[8];
    __shared__ float s_me_sc;
    __shared__ float s_me_l2;
    __shared__ float s_hk[16];
    __shared__ float s_exact_lb[2];
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int hw = tid >> 4;
    int lane16 = tid & 15;
    uint32_t hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    if (d_prev_tok_opt) prev_tok = d_prev_tok_opt[0];
    if (d_sp_tok_opt) sp_tok = d_sp_tok_opt[0];
    if (d_sp_boost_opt) sp_boost = d_sp_boost_opt[0];
    const __nv_bfloat16* me_row = markov_embed + (size_t)prev_tok * 256;
    float mf = __bfloat162float(__ldg(me_row + tid));
    float am = fabsf(mf);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    if (lane == 0) s_am[warp] = am;
    if (hfd_act && tid < 16) {
        s_hk[tid] = hfd_project_key16_lane_r(me_row, tid);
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
    int sp_local = (sp_tok >= vocab_off && sp_tok < vocab_off + vocab_local) ? (sp_tok - vocab_off) : -1;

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
        if (tid < 2) s_exact_lb[tid] = -1e30f;
        __syncthreads();
        BaseTop2Row bt = base_top2[0];
        if (hw == 0 && bt.i1 >= 0 && bt.i1 < vocab_local) {
            float sc1 = eval_exact_v(bt.i1, bt.v1);
            if (lane16 == 0) s_exact_lb[0] = sc1;
        } else if (hw == 1 && bt.i2 >= 0 && bt.i2 < vocab_local && bt.i2 != bt.i1) {
            float sc2 = eval_exact_v(bt.i2, bt.v2);
            if (lane16 == 0) s_exact_lb[1] = sc2;
        }
        __syncthreads();
    }
    float me_l2_pad = 1.002f * s_me_l2;
    float cs_lb_f = (use_cs && s_exact_lb[0] > -1e29f && s_exact_lb[1] > -1e29f)
        ? (fminf(s_exact_lb[0], s_exact_lb[1]) - 1e-3f) : -1e30f;

    float b1_v = -1e30f, b2_v = -1e30f;
    int b1_i = 0, b2_i = 0;
    float sum_e = 0.0f;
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
                    float d = b1_v - val;
                    sum_e = (d > -16.0f ? sum_e * exp2f(d * 1.4426950408889634f) : 0.0f) + 1.0f;
                    b2_v = b1_v; b2_i = b1_i;
                    b1_v = val; b1_i = v;
                } else {
                    float d = val - b1_v;
                    if (d > -16.0f) sum_e += exp2f(d * 1.4426950408889634f);
                    if (val > b2_v || (val == b2_v && v < b2_i)) {
                        b2_v = val; b2_i = v;
                    }
                }
            }
        }
    }
    __shared__ float sv1[16], sv2[16], ss[16];
    __shared__ int si1[16], si2[16];
    if (lane16 == 0) {
        sv1[hw] = b1_v; si1[hw] = b1_i;
        sv2[hw] = b2_v; si2[hw] = b2_i;
        ss[hw] = sum_e;
    }
    __syncthreads();
    if (tid == 0) {
        float g1v = -1e30f, g2v = -1e30f;
        int g1i = 0, g2i = 0;
        auto push = [&](float cv, int ci) {
            if (cv > -1e29f) {
                if (cv > g1v || (cv == g1v && ci < g1i)) {
                    if (g1i != ci) { g2v = g1v; g2i = g1i; }
                    g1v = cv; g1i = ci;
                } else if (ci != g1i && (cv > g2v || (cv == g2v && ci < g2i))) {
                    g2v = cv; g2i = ci;
                }
            }
        };
        for (int w = 0; w < 16; ++w) {
            push(sv1[w], si1[w]);
            push(sv2[w], si2[w]);
        }
        float gs = 0.0f;
        for (int w = 0; w < 16; ++w) {
            float dw = sv1[w] - g1v;
            if (ss[w] > 0.0f && dw > -16.0f) gs += ss[w] * exp2f(dw * 1.4426950408889634f);
        }
        blk_vals[blockIdx.x] = g1v;
        blk_ids[blockIdx.x] = g1i;
        blk_sums[blockIdx.x] = gs;
        blk_vals2[blockIdx.x] = g2v;
        blk_ids2[blockIdx.x] = g2i;
    }
}

void rad_cuda_markov_head_l2_f16(
    const int8_t* markov_head_i8,
    const half* markov_scale,
    float* out_l2,
    int vocab_local,
    int rank,
    cudaStream_t stream
) {
    if (vocab_local <= 0) return;
    int n_blks = (vocab_local + 15) / 16;
    markov_head_l2_k<<<n_blks, 256, 0, stream>>>(markov_head_i8, markov_scale, out_l2, vocab_local, rank);
}

void rad_cuda_logits_top2_rows_f16(
    const half* logits,
    void* out_top2,
    int M,
    int vocab_local,
    cudaStream_t stream
) {
    if (M <= 0 || vocab_local <= 0) return;
    logits_top2_rows_f16_k<<<M, 256, 0, stream>>>(logits, reinterpret_cast<BaseTop2Row*>(out_top2), M, vocab_local);
}

void rad_cuda_markov_top2_conf_cs_hfd_sp_i8_f16(
    const half* logits_row,
    const int8_t* markov_head_i8,
    const half* markov_scale,
    const float* markov_head_l2,
    const void* base_top2_row,
    const __nv_bfloat16* markov_embed,
    int prev_tok,
    const void* hfd_f,
    const void* hfd_b,
    const void* hfd_act,
    int sp_tok,
    float sp_boost,
    int vocab_off,
    float* blk_vals,
    int* blk_ids,
    float* out_val,
    int* out_id,
    int vocab_local,
    int rank,
    cudaStream_t stream
) {
    if (rank != 256 || !markov_head_l2 || !base_top2_row) {
        rad_cuda_markov_top2_conf_hfd_sp_i8_f16(
            logits_row, markov_head_i8, markov_scale, markov_embed, prev_tok,
            hfd_f, hfd_b, hfd_act, sp_tok, sp_boost, vocab_off,
            blk_vals, blk_ids, out_val, out_id, vocab_local, rank, stream
        );
        return;
    }
    int n_blks = 96;
    float* blk_sums = blk_vals + 256;
    float* blk_vals2 = blk_vals + 512;
    int* blk_ids2 = blk_ids + 256;
    markov_top2_conf_cs_hfd_sp_i8_stage1_f16_k<<<n_blks, 256, 0, stream>>>(
        logits_row, markov_head_i8, markov_scale, markov_head_l2,
        reinterpret_cast<const BaseTop2Row*>(base_top2_row), markov_embed, prev_tok,
        reinterpret_cast<const __nv_bfloat16*>(hfd_f),
        reinterpret_cast<const __nv_bfloat16*>(hfd_b),
        reinterpret_cast<const uint8_t*>(hfd_act),
        sp_tok, sp_boost, vocab_off,
        blk_vals, blk_ids, blk_sums, blk_vals2, blk_ids2, vocab_local
    );
    markov_top2_conf_stage2_k<<<1, 256, 0, stream>>>(
        blk_vals, blk_ids, blk_sums, blk_vals2, blk_ids2, out_val, out_id, n_blks
    );
}

void rad_cuda_add_f16(half* dst, const half* src, int N, cudaStream_t stream) {
    int n2 = (N + 1) >> 1;
    add_f16_k<<<(n2 + 255) / 256, 256, 0, stream>>>(dst, src, N);
}

}

struct RadSamSpTable {
    uint64_t keys[4096];
    int32_t toks[4096];
    float boosts[4096];
    float scale;
    int32_t pad;
};

struct RadMarkovB1State {
    int32_t cur_tok;
    int32_t cur_sp_tok;
    float cur_sp_boost;
    int32_t sp_ctx_len;
    int32_t sp_ctx[4];
    int32_t out_tok[8];
    float out_val[8];
    float out_sum[8];
    int32_t out_alt_id[8];
    float out_alt_val[8];
};

struct RadMarkovCand2 {
    float v1;
    float sum_e;
    float v2;
    int32_t id1;
    int32_t id2;
    int32_t pad;
};

__device__ __forceinline__ uint64_t rad_sp_hash_gram(int order, int32_t t0, int32_t t1, int32_t t2, int32_t t3) {
    uint64_t h = 14695981039346656037ULL ^ ((uint64_t)order * 0x9E3779B97F4A7C15ULL);
    if (order >= 4) { h ^= (uint64_t)(uint32_t)t0; h *= 1099511628211ULL; }
    if (order >= 3) { h ^= (uint64_t)(uint32_t)t1; h *= 1099511628211ULL; }
    h ^= (uint64_t)(uint32_t)t2; h *= 1099511628211ULL;
    h ^= (uint64_t)(uint32_t)t3; h *= 1099511628211ULL;
    return (h == 0ULL) ? 1ULL : h;
}

__device__ __forceinline__ void rad_sp_lookup_dev(
    const RadSamSpTable* tbl,
    const int32_t* ctx,
    int ctx_len,
    int32_t& out_tok,
    float& out_boost
) {
    out_tok = -1;
    out_boost = 0.0f;
    if (!tbl || tbl->scale <= 0.0f || ctx_len < 2) return;
    int32_t t3 = ctx[ctx_len - 1];
    int32_t t2 = ctx[ctx_len - 2];
    int32_t t1 = (ctx_len >= 3) ? ctx[ctx_len - 3] : 0;
    int32_t t0 = (ctx_len >= 4) ? ctx[ctx_len - 4] : 0;
    for (int ord = 4; ord >= 2; --ord) {
        if (ctx_len < ord) continue;
        uint64_t k = rad_sp_hash_gram(ord, t0, t1, t2, t3);
        int base = (int)(k & 4095ULL);
        for (int p = 0; p < 4; ++p) {
            int idx = (base + p) & 4095;
            uint64_t tk = tbl->keys[idx];
            if (tk == 0ULL) break;
            if (tk == k) {
                float b = tbl->boosts[idx];
                if (b > 0.0f) {
                    out_tok = tbl->toks[idx];
                    out_boost = b * tbl->scale;
                    return;
                }
                break;
            }
        }
    }
}

__global__ __launch_bounds__(32, 1)
void markov_b1_prep_sp_k(RadMarkovB1State* state, const RadSamSpTable* sp_table) {
    if (threadIdx.x == 0) {
        int32_t st = -1;
        float sb = 0.0f;
        rad_sp_lookup_dev(sp_table, state->sp_ctx, state->sp_ctx_len, st, sb);
        state->cur_sp_tok = st;
        state->cur_sp_boost = sb;
    }
}

__global__ __launch_bounds__(256)
void markov_top2_b1_pack_cand_k(
    const float* __restrict__ blk_vals,
    const int* __restrict__ blk_ids,
    const float* __restrict__ blk_sums,
    const float* __restrict__ blk_vals2,
    const int* __restrict__ blk_ids2,
    RadMarkovCand2* __restrict__ out_cand,
    int vocab_off,
    int n_blks
) {
    int tid = threadIdx.x;
    float my1v = (tid < n_blks) ? blk_vals[tid] : -1e30f;
    int my1i = (tid < n_blks) ? blk_ids[tid] : 0;
    float my2v = (tid < n_blks) ? blk_vals2[tid] : -1e30f;
    int my2i = (tid < n_blks) ? blk_ids2[tid] : -1;
    float my_s = (tid < n_blks) ? blk_sums[tid] : 0.0f;
    float w1v = my1v, w2v = my2v;
    int w1i = my1i, w2i = my2i;
    auto merge2 = [](float& a1v, int& a1i, float& a2v, int& a2i, float cv, int ci) {
        if (cv > -1e29f) {
            if (cv > a1v || (cv == a1v && ci < a1i)) {
                if (a1i != ci) { a2v = a1v; a2i = a1i; }
                a1v = cv; a1i = ci;
            } else if (ci != a1i && (cv > a2v || (cv == a2v && ci < a2i))) {
                a2v = cv; a2i = ci;
            }
        }
    };
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float o1v = __shfl_xor_sync(0xFFFFFFFFu, w1v, m);
        int o1i = __shfl_xor_sync(0xFFFFFFFFu, w1i, m);
        float o2v = __shfl_xor_sync(0xFFFFFFFFu, w2v, m);
        int o2i = __shfl_xor_sync(0xFFFFFFFFu, w2i, m);
        merge2(w1v, w1i, w2v, w2i, o1v, o1i);
        merge2(w1v, w1i, w2v, w2i, o2v, o2i);
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float sv1[8], sv2[8], ss[8], s_gmax;
    __shared__ int si1[8], si2[8];
    if (lane == 0) {
        sv1[warp] = w1v; si1[warp] = w1i;
        sv2[warp] = w2v; si2[warp] = w2i;
    }
    __syncthreads();
    if (warp == 0) {
        float g1v = (lane < 8) ? sv1[lane] : -1e30f;
        int g1i = (lane < 8) ? si1[lane] : 0;
        float g2v = (lane < 8) ? sv2[lane] : -1e30f;
        int g2i = (lane < 8) ? si2[lane] : -1;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            float o1v = __shfl_xor_sync(0xFFFFFFFFu, g1v, m);
            int o1i = __shfl_xor_sync(0xFFFFFFFFu, g1i, m);
            float o2v = __shfl_xor_sync(0xFFFFFFFFu, g2v, m);
            int o2i = __shfl_xor_sync(0xFFFFFFFFu, g2i, m);
            merge2(g1v, g1i, g2v, g2i, o1v, o1i);
            merge2(g1v, g1i, g2v, g2i, o2v, o2i);
        }
        if (lane == 0) {
            s_gmax = g1v;
            out_cand->v1 = g1v;
            out_cand->v2 = g2v;
            out_cand->id1 = g1i + vocab_off;
            out_cand->id2 = (g2v > -1e29f && g2i >= 0) ? (g2i + vocab_off) : -1;
            out_cand->pad = 0;
        }
    }
    __syncthreads();
    float gmax = s_gmax;
    float d = my1v - gmax;
    float sc_s = (tid < n_blks && my_s > 0.0f && d > -16.0f) ? my_s * exp2f(d * 1.4426950408889634f) : 0.0f;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) sc_s += __shfl_xor_sync(0xFFFFFFFFu, sc_s, m);
    if (lane == 0) ss[warp] = sc_s;
    __syncthreads();
    if (warp == 0) {
        float ts = (lane < 8) ? ss[lane] : 0.0f;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) ts += __shfl_xor_sync(0xFFFFFFFFu, ts, m);
        if (lane == 0) out_cand->sum_e = ts;
    }
}

__global__ __launch_bounds__(32, 1)
void markov_commit_b1_k(
    const RadMarkovCand2* __restrict__ loc,
    const RadMarkovCand2* __restrict__ peer,
    RadMarkovB1State* __restrict__ state,
    int step_j,
    int is_dist
) {
    if (threadIdx.x == 0) {
        float b1v = loc->v1;
        int b1i = loc->id1;
        float b2v = loc->v2;
        int b2i = loc->id2;
        float tot_s = loc->sum_e;
        if (is_dist && peer) {
            float pv1 = peer->v1;
            int pi1 = peer->id1;
            float pv2 = peer->v2;
            int pi2 = peer->id2;
            float ps = peer->sum_e;
            float gmax = fmaxf(b1v, pv1);
            float d0 = b1v - gmax;
            float d1 = pv1 - gmax;
            tot_s = (d0 > -16.0f ? tot_s * exp2f(d0 * 1.4426950408889634f) : 0.0f)
                  + (d1 > -16.0f ? ps * exp2f(d1 * 1.4426950408889634f) : 0.0f);
            auto merge2 = [](float& a1v, int& a1i, float& a2v, int& a2i, float cv, int ci) {
                if (cv > -1e29f && ci >= 0) {
                    if (cv > a1v || (cv == a1v && ci < a1i)) {
                        if (a1i != ci) { a2v = a1v; a2i = a1i; }
                        a1v = cv; a1i = ci;
                    } else if (ci != a1i && (cv > a2v || (cv == a2v && ci < a2i))) {
                        a2v = cv; a2i = ci;
                    }
                }
            };
            merge2(b1v, b1i, b2v, b2i, pv1, pi1);
            merge2(b1v, b1i, b2v, b2i, pv2, pi2);
        }
        state->out_val[step_j] = b1v;
        state->out_sum[step_j] = tot_s;
        state->out_alt_id[step_j] = b2i;
        state->out_alt_val[step_j] = b2v;
        state->cur_tok = b1i;
        int clen = state->sp_ctx_len;
        if (clen < 4) {
            state->sp_ctx[clen] = b1i;
            state->sp_ctx_len = clen + 1;
        } else {
            state->sp_ctx[0] = state->sp_ctx[1];
            state->sp_ctx[1] = state->sp_ctx[2];
            state->sp_ctx[2] = state->sp_ctx[3];
            state->sp_ctx[3] = b1i;
        }
        __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.s32 [%0], %1;" :: "l"(&state->out_tok[step_j]), "r"(b1i) : "memory");
#else
        state->out_tok[step_j] = b1i;
#endif
    }
}

__global__ __launch_bounds__(256)
void markov_shortlist512_b1_graph_k(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_scores,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const __nv_bfloat16* __restrict__ markov_embed,
    const __nv_bfloat16* __restrict__ hfd_f,
    const __nv_bfloat16* __restrict__ hfd_b,
    const uint8_t* __restrict__ hfd_act,
    RadMarkovB1State* __restrict__ state,
    const RadSamSpTable* __restrict__ sp_table,
    int vocab_off,
    RadMarkovCand2* __restrict__ out_cand,
    int vocab_local
) {
    int prev_tok = state->cur_tok;
    __shared__ int32_t s_me_i8[64];
    __shared__ float s_am[8];
    __shared__ float s_me_sc;
    __shared__ float s_hk[16];
    __shared__ int32_t s_sp_tok;
    __shared__ float s_sp_boost;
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
        s_hk[tid] = hfd_project_key16_lane_r(markov_embed + (size_t)prev_tok * 256, tid);
    }
    if (tid == 0) {
        int32_t st_tok = -1;
        float st_boost = 0.0f;
        rad_sp_lookup_dev(sp_table, state->sp_ctx, state->sp_ctx_len, st_tok, st_boost);
        state->cur_sp_tok = st_tok;
        state->cur_sp_boost = st_boost;
        s_sp_tok = st_tok;
        s_sp_boost = st_boost;
    }
    __syncthreads();
    if (warp == 0) {
        float g = (lane < 8) ? s_am[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) g = fmaxf(g, __shfl_xor_sync(0xFFFFFFFFu, g, off));
        if (lane == 0) s_me_sc = (g > 1e-8f) ? (g * (1.0f / 127.0f)) : 1.0f;
    }
    __syncthreads();
    int sp_tok = s_sp_tok;
    float sp_boost = s_sp_boost;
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
    float b1_v = -1e30f, b2_v = -1e30f;
    int b1_i = -1, b2_i = -1;
    float sum_e = 0.0f;
    for (int ci = hw; ci < 512; ci += 16) {
        int v = __ldg(cand_ids + ci);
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
            float val = __ldg(cand_scores + ci) + (float)acc_i * sc * me_sc;
            if (hfd_on) val += __bfloat162float(__ldg(hfd_b + v)) + hfd_d;
            if (v == sp_local) val += sp_boost;
            if (val > b1_v || (val == b1_v && v < b1_i)) {
                float d = b1_v - val;
                sum_e = (d > -16.0f ? sum_e * exp2f(d * 1.4426950408889634f) : 0.0f) + 1.0f;
                if (b1_i != v) { b2_v = b1_v; b2_i = b1_i; }
                b1_v = val; b1_i = v;
            } else {
                float d = val - b1_v;
                if (d > -16.0f) sum_e += exp2f(d * 1.4426950408889634f);
                if (v != b1_i && (val > b2_v || (val == b2_v && v < b2_i))) {
                    b2_v = val; b2_i = v;
                }
            }
        }
    }
    __shared__ float sv1[16], sv2[16], ss[16];
    __shared__ int si1[16], si2[16];
    if (lane16 == 0) {
        sv1[hw] = b1_v; si1[hw] = b1_i;
        sv2[hw] = b2_v; si2[hw] = b2_i;
        ss[hw] = sum_e;
    }
    __syncthreads();
    if (tid == 0) {
        float g1v = -1e30f, g2v = -1e30f;
        int g1i = 0, g2i = -1;
        auto push = [&](float cv, int ci) {
            if (cv > -1e29f && ci >= 0) {
                if (cv > g1v || (cv == g1v && ci < g1i)) {
                    if (g1i != ci) { g2v = g1v; g2i = g1i; }
                    g1v = cv; g1i = ci;
                } else if (ci != g1i && (cv > g2v || (cv == g2v && ci < g2i))) {
                    g2v = cv; g2i = ci;
                }
            }
        };
        for (int w = 0; w < 16; ++w) {
            push(sv1[w], si1[w]);
            push(sv2[w], si2[w]);
        }
        float gs = 0.0f;
        for (int w = 0; w < 16; ++w) {
            float dw = sv1[w] - g1v;
            if (ss[w] > 0.0f && dw > -16.0f) gs += ss[w] * exp2f(dw * 1.4426950408889634f);
        }
        out_cand->v1 = g1v;
        out_cand->sum_e = gs;
        out_cand->v2 = g2v;
        out_cand->id1 = g1i + vocab_off;
        out_cand->id2 = (g2v > -1e29f && g2i >= 0) ? (g2i + vocab_off) : -1;
        out_cand->pad = 0;
    }
}

extern "C" {

void rad_cuda_markov_shortlist512_b1_graph_step(
    const int32_t* cand_ids,
    const float* cand_scores,
    const int8_t* markov_head_i8,
    const half* markov_scale,
    const __nv_bfloat16* markov_embed,
    const void* hfd_f,
    const void* hfd_b,
    const void* hfd_act,
    void* mk_state,
    const void* sp_table,
    int vocab_off,
    void* out_cand,
    int vocab_local,
    cudaStream_t stream
) {
    RadMarkovB1State* st = reinterpret_cast<RadMarkovB1State*>(mk_state);
    markov_shortlist512_b1_graph_k<<<1, 256, 0, stream>>>(
        cand_ids, cand_scores, markov_head_i8, markov_scale, markov_embed,
        reinterpret_cast<const __nv_bfloat16*>(hfd_f),
        reinterpret_cast<const __nv_bfloat16*>(hfd_b),
        reinterpret_cast<const uint8_t*>(hfd_act),
        st, reinterpret_cast<const RadSamSpTable*>(sp_table),
        vocab_off, reinterpret_cast<RadMarkovCand2*>(out_cand), vocab_local
    );
}

void rad_cuda_markov_top2_b1_graph_step(
    const half* logits_row,
    const int8_t* markov_head_i8,
    const half* markov_scale,
    const float* markov_head_l2,
    const void* base_top2_row,
    const __nv_bfloat16* markov_embed,
    const void* hfd_f,
    const void* hfd_b,
    const void* hfd_act,
    void* mk_state,
    const void* sp_table,
    int vocab_off,
    float* blk_vals,
    int* blk_ids,
    void* out_cand,
    int vocab_local,
    cudaStream_t stream
) {
    RadMarkovB1State* st = reinterpret_cast<RadMarkovB1State*>(mk_state);
    markov_b1_prep_sp_k<<<1, 32, 0, stream>>>(st, reinterpret_cast<const RadSamSpTable*>(sp_table));
    int n_blks = 96;
    float* blk_sums = blk_vals + 256;
    float* blk_vals2 = blk_vals + 512;
    int* blk_ids2 = blk_ids + 256;
    markov_top2_conf_cs_hfd_sp_i8_stage1_f16_k<<<n_blks, 256, 0, stream>>>(
        logits_row, markov_head_i8, markov_scale, markov_head_l2,
        reinterpret_cast<const BaseTop2Row*>(base_top2_row), markov_embed, 0,
        reinterpret_cast<const __nv_bfloat16*>(hfd_f),
        reinterpret_cast<const __nv_bfloat16*>(hfd_b),
        reinterpret_cast<const uint8_t*>(hfd_act),
        -1, 0.0f, vocab_off,
        blk_vals, blk_ids, blk_sums, blk_vals2, blk_ids2, vocab_local,
        &st->cur_tok, &st->cur_sp_tok, &st->cur_sp_boost
    );
    markov_top2_b1_pack_cand_k<<<1, 256, 0, stream>>>(
        blk_vals, blk_ids, blk_sums, blk_vals2, blk_ids2,
        reinterpret_cast<RadMarkovCand2*>(out_cand), vocab_off, n_blks
    );
}

void rad_cuda_markov_commit_b1_graph(
    const void* loc_cand,
    const void* peer_cand,
    void* mk_state,
    int step_j,
    int is_dist,
    cudaStream_t stream
) {
    markov_commit_b1_k<<<1, 32, 0, stream>>>(
        reinterpret_cast<const RadMarkovCand2*>(loc_cand),
        reinterpret_cast<const RadMarkovCand2*>(peer_cand),
        reinterpret_cast<RadMarkovB1State*>(mk_state),
        step_j,
        is_dist
    );
}

}
