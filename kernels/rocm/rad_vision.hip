#include "rad_rocm_arch.cuh"
#include <math.h>

typedef wmma_h8_v vis_f16x8;
typedef wmma_f8_v vis_f32x8;

extern "C" __global__ void gemm_f16_bias_wmma_k(const __half* __restrict__ W,
                                                const float* __restrict__ bias,
                                                const float* __restrict__ X,
                                                float* __restrict__ Y,
                                                int N, int K, int B) {
    int n0 = blockIdx.x * 64;
    int m0 = blockIdx.y * 64;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32;
    int wn = (wid & 1) * 32;
    int lrow = lane & 15;
    int half_g = lane >> 4;

    __shared__ _Float16 smA[64][32];
    __shared__ _Float16 smB[64][32];

    vis_f32x8 c00 = {0,0,0,0,0,0,0,0}, c01 = {0,0,0,0,0,0,0,0};
    vis_f32x8 c10 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};

    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            int gm = m0 + r;
            int gk = k0 + c;
            float xv = (gm < B && gk < K) ? X[(size_t)gm * K + gk] : 0.0f;
            smA[r][c] = (_Float16)fminf(fmaxf(xv, -65500.0f), 65500.0f);
            int gn = n0 + r;
            smB[r][c] = (gn < N && gk < K) ? *reinterpret_cast<const _Float16*>(W + (size_t)gn * K + gk) : (_Float16)0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            vis_f16x8 a0, a1, b0, b1;
            int kbase = kk + half_g * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                a0[i] = smA[wm + lrow][kbase + i];
                a1[i] = smA[wm + 16 + lrow][kbase + i];
                b0[i] = smB[wn + lrow][kbase + i];
                b1[i] = smB[wn + 16 + lrow][kbase + i];
            }
            c00 = rad_wmma_f32_16x16x16_f16(a0, b0, c00);
            c01 = rad_wmma_f32_16x16x16_f16(a0, b1, c01);
            c10 = rad_wmma_f32_16x16x16_f16(a1, b0, c10);
            c11 = rad_wmma_f32_16x16x16_f16(a1, b1, c11);
        }
        __syncthreads();
    }

    int gn0 = n0 + wn + lrow;
    int gn1 = n0 + wn + 16 + lrow;
    float b_val0 = (bias != nullptr && gn0 < N) ? bias[gn0] : 0.0f;
    float b_val1 = (bias != nullptr && gn1 < N) ? bias[gn1] : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r0 = m0 + wm + half_g * 8 + i;
        int r1 = m0 + wm + 16 + half_g * 8 + i;
        if (r0 < B && gn0 < N) Y[(size_t)r0 * N + gn0] = c00[i] + b_val0;
        if (r0 < B && gn1 < N) Y[(size_t)r0 * N + gn1] = c01[i] + b_val1;
        if (r1 < B && gn0 < N) Y[(size_t)r1 * N + gn0] = c10[i] + b_val0;
        if (r1 < B && gn1 < N) Y[(size_t)r1 * N + gn1] = c11[i] + b_val1;
    }
}

extern "C" __global__ void gemm_f16_bias_k(const __half* __restrict__ W,
                                           const float* __restrict__ bias,
                                           const float* __restrict__ X,
                                           float* __restrict__ Y,
                                           int N, int K, int B) {
    int col = blockIdx.x * 16 + (threadIdx.x & 15);
    int row = blockIdx.y * 16 + (threadIdx.x >> 4);
    __shared__ float smA[16][16];
    __shared__ float smB[16][16];
    int tx = threadIdx.x & 15;
    int ty = threadIdx.x >> 4;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        smA[ty][tx] = (row < B && (k0 + tx) < K) ? X[(size_t)row * K + (k0 + tx)] : 0.0f;
        smB[ty][tx] = (col < N && (k0 + ty) < K) ? __half2float(W[(size_t)col * K + (k0 + ty)]) : 0.0f;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(smA[ty][i], smB[i][tx], acc);
        }
        __syncthreads();
    }
    if (row < B && col < N) {
        if (bias != nullptr) acc += bias[col];
        Y[(size_t)row * N + col] = acc;
    }
}

extern "C" __global__ void layernorm_f32_k(const float* __restrict__ X,
                                           const float* __restrict__ W,
                                           const float* __restrict__ B,
                                           float* __restrict__ Y,
                                           int N, float eps) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = X + (size_t)r * N;
    float* yr = Y + (size_t)r * N;
    __shared__ float sm_sum[256];
    __shared__ float sm_sq[256];
    float s = 0.0f;
    float sq = 0.0f;
    for (int i = tid; i < N; i += 256) {
        float v = xr[i];
        s += v;
        sq += v * v;
    }
    sm_sum[tid] = s;
    sm_sq[tid] = sq;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_sum[tid] += sm_sum[tid + st];
            sm_sq[tid] += sm_sq[tid + st];
        }
        __syncthreads();
    }
    float mean = sm_sum[0] / (float)N;
    float var = fmaxf(0.0f, sm_sq[0] / (float)N - mean * mean);
    float inv = rsqrtf(var + eps);
    for (int i = tid; i < N; i += 256) {
        float v = (xr[i] - mean) * inv * W[i];
        if (B != nullptr) v += B[i];
        yr[i] = v;
    }
}

extern "C" __global__ void gelu_f32_k(float* __restrict__ X, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = X[i];
        X[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

extern "C" __global__ void ls_res_add_f32_k(float* __restrict__ X,
                                            const float* __restrict__ delta,
                                            const float* __restrict__ ls_w,
                                            int N, int rows) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (c < N && r < rows) {
        size_t idx = (size_t)r * N + c;
        X[idx] += delta[idx] * ls_w[c];
    }
}

__device__ __forceinline__ void vit_rope_angles(int tok, int gs, int dim_in_half, int half_dim, float& c_col, float& s_col, float& c_row, float& s_row) {
    if (tok <= 0 || gs <= 0) {
        c_col = 1.0f; s_col = 0.0f;
        c_row = 1.0f; s_row = 0.0f;
        return;
    }
    int p_idx = tok - 1;
    int row = (p_idx / gs) + 1;
    int col = (p_idx % gs) + 1;
    int pair = dim_in_half >> 1;
    float inv_freq = powf(10000.0f, -float(2 * pair) / float(half_dim));
    sincosf(float(col) * inv_freq, &s_col, &c_col);
    sincosf(float(row) * inv_freq, &s_row, &c_row);
}

extern "C" __global__ void vit_qkv_rope_f16_k(const float* __restrict__ Q,
                                              const float* __restrict__ K,
                                              const float* __restrict__ V,
                                              __half* __restrict__ Qh,
                                              __half* __restrict__ Kh,
                                              __half* __restrict__ Vh,
                                              int seq_len, int seq_pad, int n_head, int gs, float q_scale) {
    int h = blockIdx.x;
    int t = blockIdx.y * 4 + (threadIdx.x >> 5);
    int d = threadIdx.x & 31;
    if (h >= n_head || t >= seq_pad) return;
    size_t dst_base = ((size_t)h * seq_pad + t) * 64;
    if (t >= seq_len) {
        Qh[dst_base + d] = __float2half(0.0f);
        Qh[dst_base + d + 32] = __float2half(0.0f);
        Kh[dst_base + d] = __float2half(0.0f);
        Kh[dst_base + d + 32] = __float2half(0.0f);
        Vh[dst_base + d] = __float2half(0.0f);
        Vh[dst_base + d + 32] = __float2half(0.0f);
        return;
    }
    int dim = n_head * 64;
    size_t src_base = (size_t)t * dim + h * 64;
    const float* qp = Q + src_base;
    const float* kp = K + src_base;
    const float* vp = V + src_base;
    float cc, sc, cr, sr;
    vit_rope_angles(t, gs, d, 32, cc, sc, cr, sr);
    int pd = d ^ 1;
    float sgn = (d & 1) ? 1.0f : -1.0f;
    Qh[dst_base + d] = __float2half((qp[d] * cc + sgn * qp[pd] * sc) * q_scale);
    Qh[dst_base + d + 32] = __float2half((qp[d + 32] * cr + sgn * qp[pd + 32] * sr) * q_scale);
    Kh[dst_base + d] = __float2half(kp[d] * cc + sgn * kp[pd] * sc);
    Kh[dst_base + d + 32] = __float2half(kp[d + 32] * cr + sgn * kp[pd + 32] * sr);
    Vh[dst_base + d] = __float2half(vp[d]);
    Vh[dst_base + d + 32] = __float2half(vp[d + 32]);
}

extern "C" __global__ void vit_attn_wmma_f16_k(const __half* __restrict__ Qh,
                                               const __half* __restrict__ Kh,
                                               const __half* __restrict__ Vh,
                                               float* __restrict__ O,
                                               int seq_len, int seq_pad, int n_head) {
    int h = blockIdx.x;
    int q0 = blockIdx.y * 32;
    if (h >= n_head || q0 >= seq_len) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int lrow = lane & 15;
    int half_g = lane >> 4;
    size_t h_off = (size_t)h * seq_pad * 64;
    const _Float16* Qp = reinterpret_cast<const _Float16*>(Qh + h_off);
    const _Float16* Kp = reinterpret_cast<const _Float16*>(Kh + h_off);
    const _Float16* Vp = reinterpret_cast<const _Float16*>(Vh + h_off);

    __shared__ _Float16 sm_q[32][64];
    __shared__ _Float16 sm_k[32][64];
    __shared__ _Float16 sm_v[32][64];
    __shared__ float sm_s[32][32];
    __shared__ _Float16 sm_p[32][32];
    __shared__ float sm_m[32];
    __shared__ float sm_l[32];
    __shared__ float sm_eo[32];

    for (int idx = tid; idx < 32 * 64; idx += 128) {
        int r = idx >> 6;
        int d = idx & 63;
        sm_q[r][d] = (q0 + r < seq_len) ? Qp[(size_t)(q0 + r) * 64 + d] : (_Float16)0.0f;
    }
    if (tid < 32) { sm_m[tid] = -1e30f; sm_l[tid] = 0.0f; sm_eo[tid] = 1.0f; }
    __syncthreads();

    int qr_half = wid >> 1;
    int d_grp = wid & 1;
    vis_f32x8 acc_o0 = {0,0,0,0,0,0,0,0};
    vis_f32x8 acc_o1 = {0,0,0,0,0,0,0,0};

    for (int k0 = 0; k0 < seq_len; k0 += 32) {
        int klim = min(32, seq_len - k0);
        for (int idx = tid; idx < 32 * 64; idx += 128) {
            int r = idx >> 6;
            int d = idx & 63;
            sm_k[r][d] = (r < klim) ? Kp[(size_t)(k0 + r) * 64 + d] : (_Float16)0.0f;
            sm_v[r][d] = (r < klim) ? Vp[(size_t)(k0 + r) * 64 + d] : (_Float16)0.0f;
        }
        __syncthreads();

        int q_row_off = qr_half * 16;
        int k_col_off = d_grp * 16;
        vis_f32x8 s_acc = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            vis_f16x8 aq, bk;
            int kb = kk + half_g * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                aq[i] = sm_q[q_row_off + lrow][kb + i];
                bk[i] = sm_k[k_col_off + lrow][kb + i];
            }
            s_acc = rad_wmma_f32_16x16x16_f16(aq, bk, s_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm_s[q_row_off + half_g * 8 + i][k_col_off + lrow] = s_acc[i];
        }
        __syncthreads();

        int rbase = wid * 8;
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            bool ok = (lane < klim);
            float sc = ok ? sm_s[row][lane] : -1e30f;
            float mt = sc;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor(mt, off, 32));
            float m_old = sm_m[row];
            float m_new = fmaxf(m_old, mt);
            float eo = (m_old > -1e29f) ? exp2f(m_old - m_new) : 0.0f;
            float pv = ok ? exp2f(sc - m_new) : 0.0f;
            float lsum = pv;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
            sm_p[row][lane] = (_Float16)pv;
            if (lane == 0) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float eo = sm_eo[q_row_off + half_g * 8 + i];
            acc_o0[i] *= eo;
            acc_o1[i] *= eo;
        }
        int d_off0 = d_grp * 32;
        int d_off1 = d_off0 + 16;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            vis_f16x8 ap, bv0, bv1;
            int kb = kk + half_g * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ap[i] = sm_p[q_row_off + lrow][kb + i];
                bv0[i] = sm_v[kb + i][d_off0 + lrow];
                bv1[i] = sm_v[kb + i][d_off1 + lrow];
            }
            acc_o0 = rad_wmma_f32_16x16x16_f16(ap, bv0, acc_o0);
            acc_o1 = rad_wmma_f32_16x16x16_f16(ap, bv1, acc_o1);
        }
        __syncthreads();
    }

    int dim = n_head * 64;
    int q_row_off = qr_half * 16;
    int d_off0 = d_grp * 32;
    int d_off1 = d_off0 + 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = q_row_off + half_g * 8 + i;
        int gt = q0 + r;
        if (gt < seq_len) {
            float inv_l = (sm_l[r] > 0.0f) ? (1.0f / sm_l[r]) : 0.0f;
            float* op = O + (size_t)gt * dim + h * 64;
            op[d_off0 + lrow] = acc_o0[i] * inv_l;
            op[d_off1 + lrow] = acc_o1[i] * inv_l;
        }
    }
}

extern "C" __global__ void vit_attn_f32_k(const float* __restrict__ Q,
                                          const float* __restrict__ K,
                                          const float* __restrict__ V,
                                          float* __restrict__ O,
                                          int seq_len, int n_head, int dh) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int tq = blockIdx.y * 4 + warp;
    int dim = n_head * dh;
    int half_dim = dh >> 1;
    int gs = (int)lrintf(sqrtf((float)max(seq_len - 1, 0)));
    float scale = rsqrtf((float)dh);
    float sign = (lane & 1) ? 1.0f : -1.0f;

    float q0 = 0.0f, q1 = 0.0f;
    if (tq < seq_len) {
        const float* qp = Q + (size_t)tq * dim + h * dh;
        float cc, sc, cr, sr;
        vit_rope_angles(tq, gs, lane, half_dim, cc, sc, cr, sr);
        int pl = lane ^ 1;
        q0 = (qp[lane] * cc + sign * qp[pl] * sc) * scale;
        q1 = (qp[lane + 32] * cr + sign * qp[pl + 32] * sr) * scale;
    }

    __shared__ float s_k[32][64];
    __shared__ float s_v[32][64];
    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (int base = 0; base < seq_len; base += 32) {
        int tile = min(32, seq_len - base);
        for (int idx = tid; idx < tile * 32; idx += 128) {
            int r = idx >> 5;
            int d = idx & 31;
            int pd = d ^ 1;
            float sgn = (d & 1) ? 1.0f : -1.0f;
            int tk = base + r;
            const float* kp = K + (size_t)tk * dim + h * dh;
            const float* vp = V + (size_t)tk * dim + h * dh;
            float cc, sc, cr, sr;
            vit_rope_angles(tk, gs, d, half_dim, cc, sc, cr, sr);
            s_k[r][d] = kp[d] * cc + sgn * kp[pd] * sc;
            s_k[r][d + 32] = kp[d + 32] * cr + sgn * kp[pd + 32] * sr;
            s_v[r][d] = vp[d];
            s_v[r][d + 32] = vp[d + 32];
        }
        __syncthreads();
        if (tq < seq_len) {
            for (int r = 0; r < tile; ++r) {
                float dot = q0 * s_k[r][lane] + q1 * s_k[r][lane + 32];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor(dot, off, 32);
                }
                float m_new = fmaxf(m, dot);
                float alpha = expf(m - m_new);
                float p = expf(dot - m_new);
                o0 = fmaf(p, s_v[r][lane], o0 * alpha);
                o1 = fmaf(p, s_v[r][lane + 32], o1 * alpha);
                l = l * alpha + p;
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (tq < seq_len) {
        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* op = O + (size_t)tq * dim + h * dh;
        op[lane] = o0 * inv_l;
        op[lane + 32] = o1 * inv_l;
    }
}

extern "C" __global__ void vit_merge_2x2_k(const float* __restrict__ X,
                                           float* __restrict__ Y,
                                           int grid_h, int grid_w, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int out_idx = blockIdx.y;
    int out_w = grid_w / 2;
    int oh = out_idx / out_w;
    int ow = out_idx % out_w;
    if (c >= C) return;
    float* yp = Y + (size_t)out_idx * (4 * C);
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int in_idx = (oh * 2 + dy) * grid_w + (ow * 2 + dx);
            yp[(dy * 2 + dx) * C + c] = X[(size_t)in_idx * C + c];
        }
    }
}

extern "C" void rad_rocm_invalidate_xi8(const void* xq);

static __half* g_rocm_vis_qkv = nullptr;
static size_t g_rocm_vis_qkv_cap = 0;

extern "C" int rad_gemm_f16_bias(hipStream_t s, const __half* W, const float* bias, const float* X, float* Y, int N, int K, int B) {
    rad_rocm_invalidate_xi8(Y);
    if (B >= 32 && (K & 15) == 0) {
        dim3 grid((N + 63) / 64, (B + 63) / 64);
        gemm_f16_bias_wmma_k<<<grid, dim3(128), 0, s>>>(W, bias, X, Y, N, K, B);
        return 0;
    }
    dim3 grid((N + 15) / 16, (B + 15) / 16);
    gemm_f16_bias_k<<<grid, dim3(256), 0, s>>>(W, bias, X, Y, N, K, B);
    return 0;
}

extern "C" int rad_layernorm_f32(hipStream_t s, const float* X, const float* W, const float* B, float* Y, int N, int rows, float eps) {
    rad_rocm_invalidate_xi8(Y);
    layernorm_f32_k<<<dim3(rows), dim3(256), 0, s>>>(X, W, B, Y, N, eps);
    return 0;
}

extern "C" int rad_gelu_f32(hipStream_t s, float* X, size_t n) {
    rad_rocm_invalidate_xi8(X);
    gelu_f32_k<<<dim3((unsigned int)((n + 255) / 256)), dim3(256), 0, s>>>(X, n);
    return 0;
}

extern "C" int rad_ls_res_add_f32(hipStream_t s, float* X, const float* delta, const float* ls_w, int N, int rows) {
    rad_rocm_invalidate_xi8(X);
    ls_res_add_f32_k<<<dim3((N + 255) / 256, rows), dim3(256), 0, s>>>(X, delta, ls_w, N, rows);
    return 0;
}

extern "C" int rad_vit_attn_f32(hipStream_t s, const float* Q, const float* K, const float* V, float* O, int seq_len, int n_head, int dh) {
    rad_rocm_invalidate_xi8(O);
    if (dh == 64 && seq_len >= 32) {
        int seq_pad = (seq_len + 31) & ~31;
        size_t one = (size_t)n_head * seq_pad * 64;
        size_t need = one * 3 * sizeof(__half);
        if (need > g_rocm_vis_qkv_cap || g_rocm_vis_qkv == nullptr) {
            if (g_rocm_vis_qkv) {
                (void)hipDeviceSynchronize();
                (void)hipFree(g_rocm_vis_qkv);
                g_rocm_vis_qkv = nullptr;
                g_rocm_vis_qkv_cap = 0;
            }
            if (hipMalloc(&g_rocm_vis_qkv, need) != hipSuccess || g_rocm_vis_qkv == nullptr) {
                g_rocm_vis_qkv = nullptr;
                g_rocm_vis_qkv_cap = 0;
                vit_attn_f32_k<<<dim3(n_head, (seq_len + 3) / 4), dim3(128), 0, s>>>(Q, K, V, O, seq_len, n_head, dh);
                return 0;
            }
            g_rocm_vis_qkv_cap = need;
        }
        __half* qh = g_rocm_vis_qkv;
        __half* kh = g_rocm_vis_qkv + one;
        __half* vh = g_rocm_vis_qkv + one * 2;
        int gs = (int)lrintf(sqrtf((float)(seq_len > 1 ? seq_len - 1 : 0)));
        float q_scale = (1.0f / 8.0f) * 1.44269504f;
        vit_qkv_rope_f16_k<<<dim3(n_head, (seq_pad + 3) / 4), dim3(128), 0, s>>>(Q, K, V, qh, kh, vh, seq_len, seq_pad, n_head, gs, q_scale);
        vit_attn_wmma_f16_k<<<dim3(n_head, (seq_len + 31) / 32), dim3(128), 0, s>>>(qh, kh, vh, O, seq_len, seq_pad, n_head);
        return 0;
    }
    vit_attn_f32_k<<<dim3(n_head, (seq_len + 3) / 4), dim3(128), 0, s>>>(Q, K, V, O, seq_len, n_head, dh);
    return 0;
}

extern "C" int rad_vit_merge_2x2(hipStream_t s, const float* X, float* Y, int grid_h, int grid_w, int C) {
    rad_rocm_invalidate_xi8(Y);
    int out_tokens = (grid_h / 2) * (grid_w / 2);
    vit_merge_2x2_k<<<dim3((C + 255) / 256, out_tokens), dim3(256), 0, s>>>(X, Y, grid_h, grid_w, C);
    return 0;
}
