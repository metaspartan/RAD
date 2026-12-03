#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <math.h>

static cublasHandle_t g_glm5_cublas = nullptr;

static cublasHandle_t glm5_cublas_handle() {
    if (!g_glm5_cublas) {
        cublasCreate(&g_glm5_cublas);
        cublasSetMathMode(g_glm5_cublas, CUBLAS_TENSOR_OP_MATH);
    }
    return g_glm5_cublas;
}

__global__ void rad_cuda_l2_prefetch_k(const uint8_t* __restrict__ ptr, size_t n_lines) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_lines; i += stride) {
        const uint8_t* p = ptr + (i << 7);
#if __CUDA_ARCH__ >= 800
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
        (void)p;
#endif
    }
}

__global__ void rad_cuda_bf16_to_f16_k(const __nv_bfloat16* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__bfloat162float(src[i]));
}

__global__ void rad_cuda_embed_bf16_to_f16_k(const __nv_bfloat16* __restrict__ tbl, const int* __restrict__ tids, half* __restrict__ out, int m, int d) {
    int t = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m || j >= d) return;
    int id = tids[t];
    out[(size_t)t * d + j] = __float2half(__bfloat162float(tbl[(size_t)id * d + j]));
}

__global__ void rad_cuda_glm5_add_f16_k(const half* __restrict__ a, const half* __restrict__ b, half* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
}

__global__ void rad_cuda_moe_gate_route_f16_k(
    const half* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ gate_w,
    const float* __restrict__ gate_bias,
    float* __restrict__ raw_out,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    int m,
    int d,
    int n_exp,
    int topk,
    float scale
) {
    int t = blockIdx.x;
    if (t >= m) return;
    int tid = threadIdx.x;
    const half* xr = x_in + (size_t)t * d;
    __shared__ float s_prob[512];
    __shared__ float s_score[512];
    for (int e = tid; e < n_exp; e += blockDim.x) {
        const __nv_bfloat16* wr = gate_w + (size_t)e * d;
        float acc = 0.0f;
        for (int j = 0; j < d; ++j) {
            acc = fmaf(__half2float(xr[j]), __bfloat162float(wr[j]), acc);
        }
        float p = 1.0f / (1.0f + expf(-acc));
        s_prob[e] = p;
        s_score[e] = gate_bias ? (p + gate_bias[e]) : p;
        if (raw_out) raw_out[(size_t)t * n_exp + e] = p;
    }
    __syncthreads();
    if (tid == 0) {
        int* ito = topk_ids + (size_t)t * topk;
        float* wto = topk_w + (size_t)t * topk;
        float ssum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            float bv = -1e30f;
            int bi = 0;
            for (int e = 0; e < n_exp; ++e) {
                if (s_score[e] > bv) {
                    bv = s_score[e];
                    bi = e;
                }
            }
            ito[k] = bi;
            wto[k] = s_prob[bi];
            ssum += s_prob[bi];
            s_score[bi] = -1e30f;
        }
        float inv = (ssum > 0.0f) ? (scale / ssum) : scale;
        for (int k = 0; k < topk; ++k) wto[k] *= inv;
    }
}

__global__ void rad_cuda_kda_conv_silu_f16_k(
    const half* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_conv,
    float* __restrict__ state,
    half* __restrict__ x_out,
    int dim,
    int d_conv,
    int m_tok
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    int hist = d_conv - 1;
    float w0 = __bfloat162float(w_conv[c * d_conv + 0]);
    float w1 = (d_conv > 1) ? __bfloat162float(w_conv[c * d_conv + 1]) : 0.0f;
    float w2 = (d_conv > 2) ? __bfloat162float(w_conv[c * d_conv + 2]) : 0.0f;
    float w3 = (d_conv > 3) ? __bfloat162float(w_conv[c * d_conv + 3]) : 0.0f;
    float s0 = (hist > 0) ? state[0 * dim + c] : 0.0f;
    float s1 = (hist > 1) ? state[1 * dim + c] : 0.0f;
    float s2 = (hist > 2) ? state[2 * dim + c] : 0.0f;
    for (int t = 0; t < m_tok; ++t) {
        float xv = __half2float(x_in[(size_t)t * dim + c]);
        float acc = xv * w3 + s2 * w2 + s1 * w1 + s0 * w0;
        if (d_conv == 3) acc = xv * w2 + s1 * w1 + s0 * w0;
        float y = acc / (1.0f + expf(-acc));
        x_out[(size_t)t * dim + c] = __float2half(y);
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
    if (hist > 0) state[0 * dim + c] = s0;
    if (hist > 1) state[1 * dim + c] = s1;
    if (hist > 2) state[2 * dim + c] = s2;
}

__global__ void rad_cuda_kda_recur_f16_k(
    const half* __restrict__ q_in,
    const half* __restrict__ k_in,
    const half* __restrict__ v_in,
    const half* __restrict__ f_in,
    const half* __restrict__ b_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ out_f32,
    int n_heads,
    int head_dim,
    int m_tok,
    float gate_lower_bound,
    float eps
) {
    int h = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + warp) * 4;
    if (h >= n_heads || row0 >= head_dim) return;
    int r1 = min(row0 + 1, head_dim - 1);
    int r2 = min(row0 + 2, head_dim - 1);
    int r3 = min(row0 + 3, head_dim - 1);
    size_t sb = (size_t)h * head_dim * head_dim;
    float4* sp0 = reinterpret_cast<float4*>(ssm_state + sb + (size_t)row0 * head_dim);
    float4* sp1 = reinterpret_cast<float4*>(ssm_state + sb + (size_t)r1 * head_dim);
    float4* sp2 = reinterpret_cast<float4*>(ssm_state + sb + (size_t)r2 * head_dim);
    float4* sp3 = reinterpret_cast<float4*>(ssm_state + sb + (size_t)r3 * head_dim);
    float4 sr0 = sp0[lane];
    float4 sr1 = sp1[lane];
    float4 sr2 = sp2[lane];
    float4 sr3 = sp3[lane];
    float neg_exp_a = -expf(a_log[h]);
    int d_off = lane * 4;
    float dt0 = dt_bias[h * head_dim + d_off + 0];
    float dt1 = dt_bias[h * head_dim + d_off + 1];
    float dt2 = dt_bias[h * head_dim + d_off + 2];
    float dt3 = dt_bias[h * head_dim + d_off + 3];
    float inv_sqrt_d = rsqrtf((float)head_dim);
    for (int t = 0; t < m_tok; ++t) {
        size_t hb = ((size_t)t * n_heads + h) * head_dim;
        const half* qh = q_in + hb;
        const half* kh = k_in + hb;
        const half* vh = v_in + hb;
        const half* fh = f_in + hb;
        float4 qv = make_float4(
            __half2float(qh[d_off + 0]), __half2float(qh[d_off + 1]),
            __half2float(qh[d_off + 2]), __half2float(qh[d_off + 3]));
        float4 kv = make_float4(
            __half2float(kh[d_off + 0]), __half2float(kh[d_off + 1]),
            __half2float(kh[d_off + 2]), __half2float(kh[d_off + 3]));
        float qn = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        float kn = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            qn += __shfl_xor_sync(0xffffffffu, qn, off);
            kn += __shfl_xor_sync(0xffffffffu, kn, off);
        }
        float qs = rsqrtf(qn + eps) * inv_sqrt_d;
        float ks = rsqrtf(kn + eps);
        qv.x *= qs; qv.y *= qs; qv.z *= qs; qv.w *= qs;
        kv.x *= ks; kv.y *= ks; kv.z *= ks; kv.w *= ks;
        auto decay_fn = [&](float fv, float dt) -> float {
            float x = fv + dt;
            float sp = (x > 20.0f) ? x : log1pf(expf(x));
            float g = fmaxf(neg_exp_a * sp, gate_lower_bound);
            return expf(g);
        };
        float g0 = decay_fn(__half2float(fh[d_off + 0]), dt0);
        float g1 = decay_fn(__half2float(fh[d_off + 1]), dt1);
        float g2 = decay_fn(__half2float(fh[d_off + 2]), dt2);
        float g3 = decay_fn(__half2float(fh[d_off + 3]), dt3);
        sr0.x *= g0; sr0.y *= g1; sr0.z *= g2; sr0.w *= g3;
        sr1.x *= g0; sr1.y *= g1; sr1.z *= g2; sr1.w *= g3;
        sr2.x *= g0; sr2.y *= g1; sr2.z *= g2; sr2.w *= g3;
        sr3.x *= g0; sr3.y *= g1; sr3.z *= g2; sr3.w *= g3;
        float km0 = sr0.x * kv.x + sr0.y * kv.y + sr0.z * kv.z + sr0.w * kv.w;
        float km1 = sr1.x * kv.x + sr1.y * kv.y + sr1.z * kv.z + sr1.w * kv.w;
        float km2 = sr2.x * kv.x + sr2.y * kv.y + sr2.z * kv.z + sr2.w * kv.w;
        float km3 = sr3.x * kv.x + sr3.y * kv.y + sr3.z * kv.z + sr3.w * kv.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            km0 += __shfl_xor_sync(0xffffffffu, km0, off);
            km1 += __shfl_xor_sync(0xffffffffu, km1, off);
            km2 += __shfl_xor_sync(0xffffffffu, km2, off);
            km3 += __shfl_xor_sync(0xffffffffu, km3, off);
        }
        float bv = 1.0f / (1.0f + expf(-__half2float(b_in[(size_t)t * n_heads + h])));
        float d0 = (__half2float(vh[row0]) - km0) * bv;
        float d1 = (__half2float(vh[r1]) - km1) * bv;
        float d2 = (__half2float(vh[r2]) - km2) * bv;
        float d3 = (__half2float(vh[r3]) - km3) * bv;
        sr0.x = fmaf(kv.x, d0, sr0.x); sr0.y = fmaf(kv.y, d0, sr0.y); sr0.z = fmaf(kv.z, d0, sr0.z); sr0.w = fmaf(kv.w, d0, sr0.w);
        sr1.x = fmaf(kv.x, d1, sr1.x); sr1.y = fmaf(kv.y, d1, sr1.y); sr1.z = fmaf(kv.z, d1, sr1.z); sr1.w = fmaf(kv.w, d1, sr1.w);
        sr2.x = fmaf(kv.x, d2, sr2.x); sr2.y = fmaf(kv.y, d2, sr2.y); sr2.z = fmaf(kv.z, d2, sr2.z); sr2.w = fmaf(kv.w, d2, sr2.w);
        sr3.x = fmaf(kv.x, d3, sr3.x); sr3.y = fmaf(kv.y, d3, sr3.y); sr3.z = fmaf(kv.z, d3, sr3.z); sr3.w = fmaf(kv.w, d3, sr3.w);
        float y0 = sr0.x * qv.x + sr0.y * qv.y + sr0.z * qv.z + sr0.w * qv.w;
        float y1 = sr1.x * qv.x + sr1.y * qv.y + sr1.z * qv.z + sr1.w * qv.w;
        float y2 = sr2.x * qv.x + sr2.y * qv.y + sr2.z * qv.z + sr2.w * qv.w;
        float y3 = sr3.x * qv.x + sr3.y * qv.y + sr3.z * qv.z + sr3.w * qv.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            y0 += __shfl_xor_sync(0xffffffffu, y0, off);
            y1 += __shfl_xor_sync(0xffffffffu, y1, off);
            y2 += __shfl_xor_sync(0xffffffffu, y2, off);
            y3 += __shfl_xor_sync(0xffffffffu, y3, off);
        }
        if (lane == 0) {
            out_f32[hb + row0] = y0;
            if (row0 + 1 < head_dim) out_f32[hb + row0 + 1] = y1;
            if (row0 + 2 < head_dim) out_f32[hb + row0 + 2] = y2;
            if (row0 + 3 < head_dim) out_f32[hb + row0 + 3] = y3;
        }
    }
    sp0[lane] = sr0;
    if (row0 + 1 < head_dim) sp1[lane] = sr1;
    if (row0 + 2 < head_dim) sp2[lane] = sr2;
    if (row0 + 3 < head_dim) sp3[lane] = sr3;
}

__global__ void rad_cuda_kda_norm_gate_f16_k(
    const float* __restrict__ y_f32,
    const half* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ o_norm_w,
    half* __restrict__ y_out,
    int n_heads,
    int head_dim,
    int m_tok,
    float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (h >= n_heads || t >= m_tok) return;
    size_t hb = ((size_t)t * n_heads + h) * head_dim;
    int d_off = lane * 4;
    float4 yv = *reinterpret_cast<const float4*>(y_f32 + hb + d_off);
    float ss = yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    float g0 = 1.0f / (1.0f + expf(-__half2float(g_in[hb + d_off + 0])));
    float g1 = 1.0f / (1.0f + expf(-__half2float(g_in[hb + d_off + 1])));
    float g2 = 1.0f / (1.0f + expf(-__half2float(g_in[hb + d_off + 2])));
    float g3 = 1.0f / (1.0f + expf(-__half2float(g_in[hb + d_off + 3])));
    y_out[hb + d_off + 0] = __float2half(yv.x * inv * __bfloat162float(o_norm_w[d_off + 0]) * g0);
    y_out[hb + d_off + 1] = __float2half(yv.y * inv * __bfloat162float(o_norm_w[d_off + 1]) * g1);
    y_out[hb + d_off + 2] = __float2half(yv.z * inv * __bfloat162float(o_norm_w[d_off + 2]) * g2);
    y_out[hb + d_off + 3] = __float2half(yv.w * inv * __bfloat162float(o_norm_w[d_off + 3]) * g3);
}

__global__ void rad_cuda_mla_nope_attn_f16_k(
    const half* __restrict__ q_in,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    half* __restrict__ out,
    int n_heads,
    int head_dim,
    int kv_len,
    int q_len,
    int pos0
) {
    int h = blockIdx.x;
    int qi = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_heads || qi >= q_len) return;
    int max_pos = pos0 + qi + 1;
    if (max_pos > kv_len) max_pos = kv_len;
    const half* qh = q_in + ((size_t)qi * n_heads + h) * head_dim;
    float qv = (tid < head_dim) ? __half2float(qh[tid]) : 0.0f;
    float scale = rsqrtf((float)head_dim);
    __shared__ float sm[8];
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    int wid = tid >> 5;
    int lane = tid & 31;
    for (int p = 0; p < max_pos; ++p) {
        const half* kh = k_cache + ((size_t)p * n_heads + h) * head_dim;
        float prod = (tid < head_dim) ? (qv * __half2float(kh[tid])) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
        if (lane == 0) sm[wid] = prod;
        __syncthreads();
        float dot = 0.0f;
        if (tid == 0) {
            for (int w = 0; w < 8; ++w) dot += sm[w];
            sm[0] = dot * scale;
        }
        __syncthreads();
        float s = sm[0];
        float nm = fmaxf(m_max, s);
        float exp_old = expf(m_max - nm);
        float exp_cur = expf(s - nm);
        l_sum = l_sum * exp_old + exp_cur;
        const half* vh = v_cache + ((size_t)p * n_heads + h) * head_dim;
        float vv = (tid < head_dim) ? __half2float(vh[tid]) : 0.0f;
        acc = acc * exp_old + exp_cur * vv;
        m_max = nm;
    }
    if (tid < head_dim) {
        float inv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        out[((size_t)qi * n_heads + h) * head_dim + tid] = __float2half(acc * inv);
    }
}

extern "C" {

void rad_cuda_l2_prefetch(const void* ptr, size_t bytes, cudaStream_t stream) {
    if (!ptr || bytes < 128) return;
    size_t n_lines = bytes >> 7;
    if (n_lines > 65536) n_lines = 65536;
    int blocks = (int)((n_lines + 255) / 256);
    if (blocks > 64) blocks = 64;
    rad_cuda_l2_prefetch_k<<<blocks, 256, 0, stream>>>(reinterpret_cast<const uint8_t*>(ptr), n_lines);
}

void rad_cuda_bf16_to_f16(const void* src, void* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int blocks = (int)((n + 255) / 256);
    rad_cuda_bf16_to_f16_k<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<half*>(dst),
        n);
}

void rad_cuda_embed_bf16_to_f16(const void* tbl, const int* tids, void* out, int m, int d, cudaStream_t stream) {
    rad_cuda_embed_bf16_to_f16_k<<<dim3((d + 255) / 256, m), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(tbl), tids, reinterpret_cast<half*>(out), m, d);
}

void rad_cuda_glm5_add_f16(const void* a, const void* b, void* c, int n, cudaStream_t stream) {
    rad_cuda_glm5_add_f16_k<<<(n + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const half*>(a), reinterpret_cast<const half*>(b), reinterpret_cast<half*>(c), n);
}

void rad_cuda_moe_gate_route_f16(
    const void* x_in,
    const void* gate_w_bf16,
    const void* gate_bias_f32,
    float* raw_out,
    int* topk_ids,
    float* topk_w,
    int m,
    int d,
    int n_exp,
    int topk,
    float scale,
    cudaStream_t stream
) {
    rad_cuda_moe_gate_route_f16_k<<<m, 256, 0, stream>>>(
        reinterpret_cast<const half*>(x_in),
        reinterpret_cast<const __nv_bfloat16*>(gate_w_bf16),
        reinterpret_cast<const float*>(gate_bias_f32),
        raw_out,
        topk_ids,
        topk_w,
        m,
        d,
        n_exp,
        topk,
        scale);
}

void rad_cuda_f16_gemm(
    const void* x_f16,
    const void* w_f16,
    void* y_f16,
    int m,
    int k,
    int n,
    int add_to_y,
    cudaStream_t stream
) {
    cublasHandle_t h = glm5_cublas_handle();
    cublasSetStream(h, stream);
    float alpha = 1.0f;
    float beta = add_to_y ? 1.0f : 0.0f;
    cublasGemmEx(
        h,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        w_f16,
        CUDA_R_16F,
        k,
        x_f16,
        CUDA_R_16F,
        k,
        &beta,
        y_f16,
        CUDA_R_16F,
        n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void rad_cuda_kda_conv_silu_f16(
    const void* x_in,
    const void* w_conv_bf16,
    void* state_f32,
    void* x_out,
    int dim,
    int d_conv,
    int m_tok,
    cudaStream_t stream
) {
    rad_cuda_kda_conv_silu_f16_k<<<(dim + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const half*>(x_in),
        reinterpret_cast<const __nv_bfloat16*>(w_conv_bf16),
        reinterpret_cast<float*>(state_f32),
        reinterpret_cast<half*>(x_out),
        dim,
        d_conv,
        m_tok);
}

void rad_cuda_kda_recur_norm_gate_f16(
    const void* q_in,
    const void* k_in,
    const void* v_in,
    const void* f_in,
    const void* b_in,
    const void* g_in,
    const void* a_log_f32,
    const void* dt_bias_f32,
    const void* o_norm_bf16,
    void* ssm_state_f32,
    void* tmp_f32,
    void* y_out_f16,
    int n_heads,
    int head_dim,
    int m_tok,
    float gate_lower_bound,
    float eps,
    cudaStream_t stream
) {
    rad_cuda_kda_recur_f16_k<<<dim3((head_dim + 15) / 16, n_heads), 128, 0, stream>>>(
        reinterpret_cast<const half*>(q_in),
        reinterpret_cast<const half*>(k_in),
        reinterpret_cast<const half*>(v_in),
        reinterpret_cast<const half*>(f_in),
        reinterpret_cast<const half*>(b_in),
        reinterpret_cast<const float*>(a_log_f32),
        reinterpret_cast<const float*>(dt_bias_f32),
        reinterpret_cast<float*>(ssm_state_f32),
        reinterpret_cast<float*>(tmp_f32),
        n_heads,
        head_dim,
        m_tok,
        gate_lower_bound,
        eps);
    rad_cuda_kda_norm_gate_f16_k<<<dim3(n_heads, m_tok), 32, 0, stream>>>(
        reinterpret_cast<const float*>(tmp_f32),
        reinterpret_cast<const half*>(g_in),
        reinterpret_cast<const __nv_bfloat16*>(o_norm_bf16),
        reinterpret_cast<half*>(y_out_f16),
        n_heads,
        head_dim,
        m_tok,
        eps);
}

void rad_cuda_mla_nope_attn_f16(
    const void* q_in,
    const void* k_cache,
    const void* v_cache,
    void* out,
    int n_heads,
    int head_dim,
    int kv_len,
    int q_len,
    int pos0,
    cudaStream_t stream
) {
    rad_cuda_mla_nope_attn_f16_k<<<dim3(n_heads, q_len), 256, 0, stream>>>(
        reinterpret_cast<const half*>(q_in),
        reinterpret_cast<const half*>(k_cache),
        reinterpret_cast<const half*>(v_cache),
        reinterpret_cast<half*>(out),
        n_heads,
        head_dim,
        kv_len,
        q_len,
        pos0);
}

}
