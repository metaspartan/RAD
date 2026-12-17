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
    int keep_first_full
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int mr = blockIdx.x * 8 + warp;
    if (mr >= M) return;
    const float* rs = raw_scores + (size_t)mr * n_experts;
    const float* ss = sel_scores + (size_t)mr * n_experts;
    int* ids_out = topk_ids + (size_t)mr * top_k;
    float* w_out = topk_weights + (size_t)mr * top_k;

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
            float thresh = wsum * expert_top_p;
            float cum = 0.0f;
            float kept_sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                if (k == 0 || cum < thresh) {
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

extern "C" {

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
    if (M >= 128 && (D % 16) == 0) {
        rad_cuda_dense_gemm_f16_to_f32(x, gate_w, raw_scores, M, D, n_experts, stream);
        int tot = M * n_experts;
        moe_sqrtsoftplus_bias_k<<<(tot + 255) / 256, 256, 0, stream>>>(raw_scores, sel_scores, gate_bias, M, n_experts);
    } else if (M >= 48 && (D % 16) == 0) {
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
    if (keep_first_full >= 2 && M >= 2 && M <= 32 && n_experts <= 512 && top_k <= 8) {
        int coal_k = keep_first_full - 1;
        if (coal_k > top_k) coal_k = top_k;
        moe_topk_coal_k<<<1, 256, 0, stream>>>(raw_scores, sel_scores, topk_ids, topk_weights, M, n_experts, top_k, scaling_factor, expert_top_p, coal_k);
    } else {
        moe_topk_select_k<<<(M + 7) / 8, 256, 0, stream>>>(raw_scores, sel_scores, topk_ids, topk_weights, M, n_experts, top_k, scaling_factor, expert_top_p, keep_first_full);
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
    if (t == 0) {
        const float* hc = h_coeff + (size_t)mr * 24;
        for (int i = 0; i < 4; ++i) {
            s_post[i] = 2.0f / (1.0f + expf(-hc[4 + i]));
        }
        float m[4][4];
        for (int r = 0; r < 4; ++r) {
            float rmax = hc[8 + r * 4 + 0];
            for (int c = 1; c < 4; ++c) {
                float v = hc[8 + r * 4 + c];
                if (v > rmax) rmax = v;
            }
            float rs = 0.0f;
            for (int c = 0; c < 4; ++c) {
                m[r][c] = expf(hc[8 + r * 4 + c] - rmax);
                rs += m[r][c];
            }
            float inv = 1.0f / rs;
            for (int c = 0; c < 4; ++c) m[r][c] = m[r][c] * inv + hc_eps;
        }
        for (int c = 0; c < 4; ++c) {
            float cs = m[0][c] + m[1][c] + m[2][c] + m[3][c] + hc_eps;
            float inv = 1.0f / cs;
            for (int r = 0; r < 4; ++r) m[r][c] *= inv;
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int r = 0; r < 4; ++r) {
                float rs = m[r][0] + m[r][1] + m[r][2] + m[r][3] + hc_eps;
                float inv = 1.0f / rs;
                for (int c = 0; c < 4; ++c) m[r][c] *= inv;
            }
            for (int c = 0; c < 4; ++c) {
                float cs = m[0][c] + m[1][c] + m[2][c] + m[3][c] + hc_eps;
                float inv = 1.0f / cs;
                for (int r = 0; r < 4; ++r) m[r][c] *= inv;
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) s_res[r * 4 + c] = m[r][c];
        }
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
                uint2 pq = po2[i4];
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

static inline void launch_mhc_coeff_proj(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* hc_fn,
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
    if (M >= 64 && next_pre != nullptr) {
        if (!rsqrt_ready) {
            mhc_streams_rsqrt_only_k<<<M, 256, 0, stream>>>(streams, next_pre, D4, rms_eps);
        }
        rad_cuda_mhc_cublas_proj_f32(streams, hc_fn, h_coeff, M, D4, stream);
        int tot = M * 24;
        mhc_coeff_finalize_k<<<(tot + 191) / 192, 192, 0, stream>>>(h_coeff, next_pre, hc_base, hc_scale, M, hc_eps);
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
    int use_fast = (M >= 64 && next_pre != nullptr && next_pre != prev_pre);
    mhc_sinkhorn_mix_pre_rmsnorm_f16_k<<<M, 256, 0, stream>>>(
        streams, branch_out, peer_branch_out, h_coeff, prev_pre, norm_w, normed_out,
        use_fast ? next_pre : nullptr, D, sinkhorn_iters, rms_eps, hc_eps
    );
    launch_mhc_coeff_proj(streams, hc_fn, hc_base, hc_scale, h_coeff, next_pre, M, D * 4, rms_eps, hc_eps, use_fast, stream);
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

void rad_cuda_mhc_coeff_proj_only(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* hc_fn,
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
    launch_mhc_coeff_proj(streams, hc_fn, hc_base, hc_scale, h_coeff, next_pre, M, D * 4, rms_eps, hc_eps, 0, stream);
}

void rad_cuda_mhc_pre_coeff_rmsnorm(
    const __nv_bfloat16* streams,
    const __nv_bfloat16* hc_fn,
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
    int use_fast = (M >= 64 && next_pre != nullptr && next_pre != prev_pre);
    mhc_pre_mix_rmsnorm_f16_k<<<M, 256, 0, stream>>>(
        streams, prev_pre, norm_w, normed_out, use_fast ? next_pre : nullptr, D, rms_eps
    );
    launch_mhc_coeff_proj(streams, hc_fn, hc_base, hc_scale, h_coeff, next_pre, M, D * 4, rms_eps, hc_eps, use_fast, stream);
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
    launch_mhc_coeff_proj(streams, hc_fn, hc_base, hc_scale, h_coeff, next_pre, M, D * 4, rms_eps, hc_eps, 0, stream);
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

__device__ __forceinline__ float router_rope_angle(int pos, int ri, int rope_dim, float theta) {
    float freq = exp2f(-((float)(2 * ri) / (float)rope_dim) * log2f(theta));
    return (float)pos * freq;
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
    int rope_shift
) {
    int h0 = blockIdx.x * 16;
    int mr = blockIdx.y;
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

    if (blk_len > 0) {
        int n_u4 = blk_len * 64;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(kv_blk);
        for (int i = t; i < 1024; i += 256) {
            int r = i >> 6;
            int c4 = i & 63;
            reinterpret_cast<uint4*>(s_kv[r])[c4] = (i < n_u4) ? __ldg(src_u4 + i) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        process_tile(blk_len);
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
                float ang = router_rope_angle(rp + mr, ri, rope_dim, rope_theta);
                float cs = __cosf(ang), sn = -__sinf(ang);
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

    int q0 = d_q0 ? *d_q0 : q0_val;
    int p_start = (sliding_window > 0 && q0 > sliding_window) ? (q0 - sliding_window) : 0;
    int raw_len = q0 - p_start;
    int raw_tiles = (raw_len + 15) >> 4;
    int tot_tiles = raw_tiles + (blk_len > 0 ? 1 : 0);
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
                    int slot = (p0 + r) % max_ctx;
                    const uint4* src_u4 = reinterpret_cast<const uint4*>(k_ring + (size_t)slot * 512);
                    reinterpret_cast<uint4*>(s_kv[r])[c4] = __ldg(src_u4 + c4);
                } else {
                    reinterpret_cast<uint4*>(s_kv[r])[c4] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            tile_len = blk_len;
            int n_u4 = blk_len * 64;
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
    int rope_shift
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
        float ang = router_rope_angle(rp + mr, t - rope_off2, rope_dim, rope_theta);
        float cs = __cosf(ang), sn = -__sinf(ang);
        float rx = ox * cs - oy * sn, ry = ox * sn + oy * cs;
        ox = rx; oy = ry;
    }
    half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h) * 512);
    oh2[t] = __float22half2_rn(make_float2(ox, oy));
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
    (void)head_dim;
    float* split_scratch = const_cast<float*>(reinterpret_cast<const float*>(v_ring));
    int eff_len = (sliding_window > 0 && q0 > sliding_window) ? sliding_window : q0;
    if (split_scratch && split_scratch != reinterpret_cast<const float*>(k_ring) && eff_len >= 1024 && M <= 16) {
        int n_splits = 4;
        float* partial_ml = split_scratch + (size_t)M * n_heads * n_splits * 512;
        dim3 g1(n_heads / 16, M, n_splits);
        mqa_flash_mma16_dspark_splitkv_f16_k<<<g1, 256, 0, stream>>>(
            q, k_ring, kv_blk, attn_sink, split_scratch, partial_ml,
            n_heads, q0, d_q0, max_ctx, sliding_window, M, scale, n_splits
        );
        dim3 g2(n_heads, M);
        dspark_splitkv_reduce_f16_k<<<g2, 256, 0, stream>>>(
            split_scratch, partial_ml, out, n_heads, n_splits, q0, d_q0, rope_dim, rope_theta, rope_shift
        );
        return;
    }
    dim3 grid(n_heads / 16, M);
    mqa_flash_mma16_dspark_f16_k<<<grid, 256, 0, stream>>>(
        q, k_ring, kv_blk, attn_sink, out, n_heads, q0, d_q0, max_ctx, sliding_window, M, scale, rope_dim, rope_theta, rope_shift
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

void rad_cuda_add_f16(half* dst, const half* src, int N, cudaStream_t stream) {
    int n2 = (N + 1) >> 1;
    add_f16_k<<<(n2 + 255) / 256, 256, 0, stream>>>(dst, src, N);
}

}
