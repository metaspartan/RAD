#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <math.h>

static cublasHandle_t g_vis_cublas = nullptr;

static cublasHandle_t get_vis_cublas(cudaStream_t stream) {
    if (!g_vis_cublas) {
        cublasCreate(&g_vis_cublas);
        cublasSetMathMode(g_vis_cublas, CUBLAS_DEFAULT_MATH);
    }
    cublasSetStream(g_vis_cublas, stream);
    return g_vis_cublas;
}

__global__ void vis_add_bias_bf16_k(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    int M,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx < total) {
        int col = idx % N;
        float v = __bfloat162float(y[idx]) + __bfloat162float(bias[col]);
        y[idx] = __float2bfloat16(v);
    }
}

__global__ void vis_rmsnorm_bf16_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int D,
    float eps
) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16* yr = y + (size_t)row * D;
    float ss = 0.0f;
    for (int i = t; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss = fmaf(v, v, ss);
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
        if (lane == 0) sm[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = t; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
        yr[i] = __float2bfloat16(v);
    }
}

__global__ void vis_rope2d_table_k(
    float* __restrict__ cos_out,
    float* __restrict__ sin_out,
    int nh,
    int nw,
    float theta
) {
    int n = nh * nw;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * 32) {
        int r = idx >> 5;
        int c = idx & 31;
        float pos = (c < 16) ? (float)(r / nw) : (float)(r % nw);
        int k = c & 15;
        float inv_freq = powf(theta, -2.0f * (float)k / 32.0f);
        float ang = pos * inv_freq;
        float s, co;
        sincosf(ang, &s, &co);
        cos_out[idx] = co;
        sin_out[idx] = s;
    }
}

__global__ void vis_qkv_rope_bf16_k(
    __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int N,
    int n_heads,
    int head_dim
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int half_hd = head_dim >> 1;
    if (t >= N || h >= n_heads || d >= half_hd) return;
    int D = n_heads * head_dim;
    float co = cos_tbl[t * half_hd + d];
    float si = sin_tbl[t * half_hd + d];
    __nv_bfloat16* base = qkv + (size_t)t * (3 * D);
    for (int qk = 0; qk < 2; ++qk) {
        __nv_bfloat16* p = base + qk * D + h * head_dim;
        float x0 = __bfloat162float(p[d]);
        float x1 = __bfloat162float(p[d + half_hd]);
        p[d] = __float2bfloat16(x0 * co - x1 * si);
        p[d + half_hd] = __float2bfloat16(x1 * co + x0 * si);
    }
}

__global__ void vis_attn_hd64_bf16_k(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ out,
    int N,
    int n_heads,
    float scale
) {
    constexpr int TILE = 32;
    int h = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_idx = blockIdx.x * 4 + warp;
    int D = n_heads * 64;

    __shared__ __nv_bfloat16 s_k[TILE][64];
    __shared__ __nv_bfloat16 s_v[TILE][64];

    float q0 = 0.0f, q1 = 0.0f;
    if (q_idx < N) {
        const __nv_bfloat16* qp = qkv + (size_t)q_idx * (3 * D) + h * 64;
        q0 = __bfloat162float(qp[lane]) * scale;
        q1 = __bfloat162float(qp[lane + 32]) * scale;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int base = 0; base < N; base += TILE) {
        int tile_len = min(TILE, N - base);
        for (int idx = threadIdx.x; idx < tile_len * 64; idx += 128) {
            int r = idx >> 6;
            int c = idx & 63;
            const __nv_bfloat16* row_ptr = qkv + (size_t)(base + r) * (3 * D) + h * 64;
            s_k[r][c] = row_ptr[D + c];
            s_v[r][c] = row_ptr[2 * D + c];
        }
        __syncthreads();

        if (q_idx < N) {
            for (int r = 0; r < tile_len; ++r) {
                float k0 = __bfloat162float(s_k[r][lane]);
                float k1 = __bfloat162float(s_k[r][lane + 32]);
                float dot = q0 * k0 + q1 * k1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                float v0 = __bfloat162float(s_v[r][lane]);
                float v1 = __bfloat162float(s_v[r][lane + 32]);
                acc0 = acc0 * alpha + p * v0;
                acc1 = acc1 * alpha + p * v1;
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_idx < N) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* op = out + (size_t)q_idx * D + h * 64;
        op[lane] = __float2bfloat16(acc0 * inv_l);
        op[lane + 32] = __float2bfloat16(acc1 * inv_l);
    }
}

__global__ void vis_swiglu_bf16_k(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int N,
    int inter
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * inter;
    if (idx < total) {
        int r = idx / inter;
        int c = idx - r * inter;
        const __nv_bfloat16* row = gu + (size_t)r * (2 * inter);
        float g = __bfloat162float(row[c]);
        float u = __bfloat162float(row[inter + c]);
        float silu = g / (1.0f + expf(-g));
        out[idx] = __float2bfloat16(silu * u);
    }
}

__global__ void vis_unfold3x3_bf16_k(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int nh,
    int nw,
    int n_llm_h,
    int n_llm_w,
    int D
) {
    int cell = blockIdx.y;
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    int feat_dim = D * 9;
    if (cell >= n_llm_h * n_llm_w || f >= feat_dim) return;
    int oh = cell / n_llm_w;
    int ow = cell - oh * n_llm_w;
    int c = f / 9;
    int rem = f - c * 9;
    int ki = rem / 3;
    int kj = rem - ki * 3;
    int ih = oh * 3 + ki;
    int iw = ow * 3 + kj;
    __nv_bfloat16 v = __float2bfloat16(0.0f);
    if (ih < nh && iw < nw) {
        v = x[((size_t)ih * nw + iw) * D + c];
    }
    out[(size_t)cell * feat_dim + f] = v;
}

__global__ void vis_gelu_bf16_k(__nv_bfloat16* __restrict__ x, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        float v = __bfloat162float(x[idx]);
        float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
        x[idx] = __float2bfloat16(g);
    }
}

__global__ void vis_build_span_bf16_k(
    const __nv_bfloat16* __restrict__ cells_in,
    const __nv_bfloat16* __restrict__ img_start,
    const __nv_bfloat16* __restrict__ img_nl,
    const __nv_bfloat16* __restrict__ img_end,
    __nv_bfloat16* __restrict__ span_out,
    int n_llm_h,
    int n_llm_w,
    int D
) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int total_rows = n_llm_h * (n_llm_w + 1) + 2;
    if (row >= total_rows || col >= D) return;
    __nv_bfloat16 v;
    if (row == 0) {
        v = img_start[col];
    } else if (row == total_rows - 1) {
        v = img_end[col];
    } else {
        int r1 = row - 1;
        int stride = n_llm_w + 1;
        int gh = r1 / stride;
        int gw = r1 - gh * stride;
        if (gw == n_llm_w) {
            v = img_nl[col];
        } else {
            v = cells_in[((size_t)gh * n_llm_w + gw) * D + col];
        }
    }
    span_out[(size_t)row * D + col] = v;
}

__global__ void overlay_vis_mhc_bf16_k(
    const __nv_bfloat16* __restrict__ vis_bf16,
    __nv_bfloat16* __restrict__ streams,
    int D
) {
    int mr = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        __nv_bfloat16 v = vis_bf16[(size_t)mr * D + i];
        __nv_bfloat16* sr = streams + (size_t)mr * 4 * D;
        sr[0 * D + i] = v;
        sr[1 * D + i] = v;
        sr[2 * D + i] = v;
        sr[3 * D + i] = v;
    }
}

extern "C" {

void rad_cuda_vis_gemm_bias_bf16(
    const void* x,
    const void* w,
    const void* bias,
    void* y,
    int M,
    int K,
    int N,
    int add_to_y,
    cudaStream_t stream
) {
    cublasHandle_t h = get_vis_cublas(stream);
    float alpha = 1.0f;
    float beta = add_to_y ? 1.0f : 0.0f;
    cublasGemmEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &alpha,
        w,
        CUDA_R_16BF,
        K,
        x,
        CUDA_R_16BF,
        K,
        &beta,
        y,
        CUDA_R_16BF,
        N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (bias) {
        int total = M * N;
        vis_add_bias_bf16_k<<<(total + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(y),
            reinterpret_cast<const __nv_bfloat16*>(bias),
            M,
            N
        );
    }
}

void rad_cuda_vis_rmsnorm_bf16(
    const void* x,
    const void* w,
    void* y,
    int M,
    int D,
    float eps,
    cudaStream_t stream
) {
    int threads = (D >= 256) ? 256 : 128;
    vis_rmsnorm_bf16_k<<<M, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(w),
        reinterpret_cast<__nv_bfloat16*>(y),
        D,
        eps
    );
}

void rad_cuda_vis_rope2d_table(
    void* cos_out,
    void* sin_out,
    int nh,
    int nw,
    float theta,
    cudaStream_t stream
) {
    int total = nh * nw * 32;
    vis_rope2d_table_k<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<float*>(cos_out),
        reinterpret_cast<float*>(sin_out),
        nh,
        nw,
        theta
    );
}

void rad_cuda_vis_qkv_rope_bf16(
    void* qkv,
    const void* cos_tbl,
    const void* sin_tbl,
    int N,
    int n_heads,
    int head_dim,
    cudaStream_t stream
) {
    dim3 grid(N, n_heads);
    vis_qkv_rope_bf16_k<<<grid, head_dim / 2, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(qkv),
        reinterpret_cast<const float*>(cos_tbl),
        reinterpret_cast<const float*>(sin_tbl),
        N,
        n_heads,
        head_dim
    );
}

void rad_cuda_vis_attn_bf16(
    const void* qkv,
    void* out,
    int N,
    int n_heads,
    float scale,
    cudaStream_t stream
) {
    dim3 grid((N + 3) / 4, n_heads);
    vis_attn_hd64_bf16_k<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<__nv_bfloat16*>(out),
        N,
        n_heads,
        scale
    );
}

void rad_cuda_vis_swiglu_bf16(
    const void* gu,
    void* out,
    int N,
    int inter,
    cudaStream_t stream
) {
    int total = N * inter;
    vis_swiglu_bf16_k<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu),
        reinterpret_cast<__nv_bfloat16*>(out),
        N,
        inter
    );
}

void rad_cuda_vis_unfold3x3_bf16(
    const void* x,
    void* out,
    int nh,
    int nw,
    int n_llm_h,
    int n_llm_w,
    int D,
    cudaStream_t stream
) {
    int feat_dim = D * 9;
    int cells = n_llm_h * n_llm_w;
    dim3 grid((feat_dim + 255) / 256, cells);
    vis_unfold3x3_bf16_k<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<__nv_bfloat16*>(out),
        nh,
        nw,
        n_llm_h,
        n_llm_w,
        D
    );
}

void rad_cuda_vis_gelu_bf16(
    void* x,
    int total,
    cudaStream_t stream
) {
    vis_gelu_bf16_k<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x),
        total
    );
}

void rad_cuda_vis_build_span_bf16(
    const void* cells_in,
    const void* img_start,
    const void* img_nl,
    const void* img_end,
    void* span_out,
    int n_llm_h,
    int n_llm_w,
    int D,
    cudaStream_t stream
) {
    int total_rows = n_llm_h * (n_llm_w + 1) + 2;
    dim3 grid((D + 255) / 256, total_rows);
    vis_build_span_bf16_k<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(cells_in),
        reinterpret_cast<const __nv_bfloat16*>(img_start),
        reinterpret_cast<const __nv_bfloat16*>(img_nl),
        reinterpret_cast<const __nv_bfloat16*>(img_end),
        reinterpret_cast<__nv_bfloat16*>(span_out),
        n_llm_h,
        n_llm_w,
        D
    );
}

void rad_cuda_overlay_vis_mhc_bf16(
    const void* vis_bf16,
    void* streams,
    int M,
    int D,
    cudaStream_t stream
) {
    if (M <= 0) return;
    dim3 grid((D + 255) / 256, M);
    overlay_vis_mhc_bf16_k<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(vis_bf16),
        reinterpret_cast<__nv_bfloat16*>(streams),
        D
    );
}

}
