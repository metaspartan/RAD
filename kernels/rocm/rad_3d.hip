#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

__global__ void rad_3d_gelu_k(const float* __restrict__ x, float* __restrict__ y, int n, int approx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (approx != 0) {
        float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        c = fminf(fmaxf(c, -15.0f), 15.0f);
        y[i] = 0.5f * v * (1.0f + tanhf(c));
    } else {
        y[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

__global__ void rad_3d_layernorm_adaln_k(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ shift,
    const float* __restrict__ scale,
    float* __restrict__ y,
    int n_tokens,
    int dim,
    float eps,
    int per_token_mod
) {
    int row = blockIdx.x;
    if (row >= n_tokens) return;
    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    const float* xr = x + (size_t)row * (size_t)dim;
    float* yr = y + (size_t)row * (size_t)dim;
    int tid = threadIdx.x;
    int tpg = blockDim.x;
    float sum = 0.0f;
    for (int i = tid; i < dim; i += tpg) sum += xr[i];
    s_sum[tid] = sum;
    __syncthreads();
    for (int s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    float mean = s_sum[0] / (float)dim;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += tpg) {
        float d = xr[i] - mean;
        sq += d * d;
    }
    s_sq[tid] = sq;
    __syncthreads();
    for (int s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sq[tid] += s_sq[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(s_sq[0] / (float)dim + eps);
    size_t mod_off = (per_token_mod == 2) ? ((size_t)row * 6 * (size_t)dim) : (per_token_mod ? ((size_t)row * (size_t)dim) : 0);
    for (int i = tid; i < dim; i += tpg) {
        float v = (xr[i] - mean) * inv;
        if (gamma) v *= gamma[i];
        if (beta) v += beta[i];
        if (shift && scale) v = v * (1.0f + scale[mod_off + i]) + shift[mod_off + i];
        yr[i] = v;
    }
}

__global__ void rad_3d_qk_rmsnorm_rope3d_k(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ q_gamma,
    const float* __restrict__ k_gamma,
    const int* __restrict__ coords,
    int n_tokens,
    int n_heads,
    int dh,
    float eps,
    float rope_base,
    int order_norm_first,
    int per_head_gamma
) {
    int h = blockIdx.x;
    int tok = blockIdx.y;
    if (h >= n_heads || tok >= n_tokens) return;
    int tid = threadIdx.x;
    int tpg = blockDim.x;
    size_t base = ((size_t)tok * (size_t)n_heads + (size_t)h) * (size_t)dh;
    int fdim = (dh / 2) / 3;
    float cx = coords ? (float)coords[tok * 3 + 0] : 0.0f;
    float cy = coords ? (float)coords[tok * 3 + 1] : 0.0f;
    float cz = coords ? (float)coords[tok * 3 + 2] : 0.0f;
    __shared__ float s_buf[256];
    int passes = k ? 2 : 1;
    for (int pass = 0; pass < passes; ++pass) {
        float* ptr = (pass == 0) ? (q + base) : (k + base);
        const float* gptr = (pass == 0) ? q_gamma : k_gamma;
        size_t goff = per_head_gamma ? (size_t)h * (size_t)dh : 0;
        if (!order_norm_first && coords && fdim > 0) {
            for (int m = tid; m < 3 * fdim; m += tpg) {
                int axis = m / fdim;
                int fi = m - axis * fdim;
                float coord = (axis == 0) ? cx : ((axis == 1) ? cy : cz);
                float omega = 1.0f / powf(rope_base, (float)fi / (float)fdim);
                float ang = coord * omega;
                float c = cosf(ang);
                float s = sinf(ang);
                float v0 = ptr[2 * m];
                float v1 = ptr[2 * m + 1];
                ptr[2 * m] = v0 * c - v1 * s;
                ptr[2 * m + 1] = v0 * s + v1 * c;
            }
            __syncthreads();
        }
        if (gptr) {
            float ss = 0.0f;
            for (int i = tid; i < dh; i += tpg) {
                float v = ptr[i];
                ss += v * v;
            }
            s_buf[tid] = ss;
            __syncthreads();
            for (int s = tpg >> 1; s > 0; s >>= 1) {
                if (tid < s) s_buf[tid] += s_buf[tid + s];
                __syncthreads();
            }
            float inv = rsqrtf(s_buf[0] / (float)dh + eps);
            for (int i = tid; i < dh; i += tpg) {
                ptr[i] = ptr[i] * inv * gptr[goff + i];
            }
            __syncthreads();
        }
        if (order_norm_first && coords && fdim > 0) {
            for (int m = tid; m < 3 * fdim; m += tpg) {
                int axis = m / fdim;
                int fi = m - axis * fdim;
                float coord = (axis == 0) ? cx : ((axis == 1) ? cy : cz);
                float omega = 1.0f / powf(rope_base, (float)fi / (float)fdim);
                float ang = coord * omega;
                float c = cosf(ang);
                float s = sinf(ang);
                float v0 = ptr[2 * m];
                float v1 = ptr[2 * m + 1];
                ptr[2 * m] = v0 * c - v1 * s;
                ptr[2 * m + 1] = v0 * s + v1 * c;
            }
            __syncthreads();
        }
    }
}

__global__ void rad_3d_rope2d_k(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int n_tokens,
    int n_prefix,
    int n_heads,
    int dh
) {
    int half_d = dh >> 1;
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y;
    int tok = blockIdx.z + n_prefix;
    if (m >= half_d || h >= n_heads || tok >= n_tokens) return;
    int pt = tok - n_prefix;
    float c = cos_tbl[(size_t)pt * (size_t)dh + (size_t)m];
    float s = sin_tbl[(size_t)pt * (size_t)dh + (size_t)m];
    size_t base = ((size_t)tok * (size_t)n_heads + (size_t)h) * (size_t)dh;
    float q0 = q[base + m];
    float q1 = q[base + m + half_d];
    q[base + m] = q0 * c - q1 * s;
    q[base + m + half_d] = q1 * c + q0 * s;
    float k0 = k[base + m];
    float k1 = k[base + m + half_d];
    k[base + m] = k0 * c - k1 * s;
    k[base + m + half_d] = k1 * c + k0 * s;
}

__global__ void rad_3d_sparse_gather_k(
    const float* __restrict__ x,
    const int* __restrict__ nbr_idx,
    float* __restrict__ out,
    int n_vox,
    int c_in,
    int k_tap
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= c_in || n >= n_vox) return;
    int src = nbr_idx[(size_t)n * 27 + (size_t)k_tap];
    out[(size_t)n * (size_t)c_in + (size_t)c] = (src >= 0) ? x[(size_t)src * (size_t)c_in + (size_t)c] : 0.0f;
}

__global__ void rad_3d_sparse_conv3d_k(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const int* __restrict__ nbr_idx,
    float* __restrict__ y,
    int n_vox,
    int c_in,
    int c_out
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int co = blockIdx.y * blockDim.y + threadIdx.y;
    if (co >= c_out || n >= n_vox) return;
    float acc = bias ? bias[co] : 0.0f;
    size_t w_co = (size_t)co * 27 * (size_t)c_in;
    const int* nbr = nbr_idx + (size_t)n * 27;
    for (int k = 0; k < 27; ++k) {
        int src = nbr[k];
        if (src < 0) continue;
        const float* xp = x + (size_t)src * (size_t)c_in;
        const float* wp = w + w_co + (size_t)k * (size_t)c_in;
        for (int ci = 0; ci < c_in; ++ci) acc += xp[ci] * wp[ci];
    }
    y[(size_t)n * (size_t)c_out + (size_t)co] = acc;
}

__global__ void rad_3d_varlen_attn_k(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    const int* __restrict__ fwd_idx,
    const int* __restrict__ cu_seqlens,
    int n_windows,
    int n_tokens,
    int n_heads,
    int dh,
    int head_offset,
    int head_count
) {
    int qi = blockIdx.x;
    int lh = blockIdx.y;
    int lane = threadIdx.x;
    if (qi >= n_tokens || lh >= head_count) return;
    int lo = 0;
    int hi = n_windows - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu_seqlens[mid] <= qi) lo = mid;
        else hi = mid - 1;
    }
    int s0 = cu_seqlens[lo];
    int s1 = cu_seqlens[lo + 1];
    int h = head_offset + lh;
    float scale = rsqrtf((float)dh);
    int q_tok = fwd_idx[qi];
    const float* qp = q + ((size_t)q_tok * (size_t)n_heads + (size_t)h) * (size_t)dh;
    float q_r[4];
    float acc[4];
    for (int r = 0; r < 4; ++r) {
        int d = lane + r * 32;
        q_r[r] = (d < dh) ? qp[d] : 0.0f;
        acc[r] = 0.0f;
    }
    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (int ki = s0; ki < s1; ++ki) {
        int k_tok = fwd_idx[ki];
        size_t kv_off = ((size_t)k_tok * (size_t)n_heads + (size_t)h) * (size_t)dh;
        const float* kp = k + kv_off;
        const float* vp = v + kv_off;
        float dot = 0.0f;
        for (int r = 0; r < 4; ++r) {
            int d = lane + r * 32;
            if (d < dh) dot = fmaf(q_r[r], kp[d], dot);
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor(dot, off, 32);
        }
        float sc = dot * scale;
        float m_new = fmaxf(m_max, sc);
        float alpha = expf(m_max - m_new);
        float beta = expf(sc - m_new);
        l_sum = l_sum * alpha + beta;
        for (int r = 0; r < 4; ++r) {
            int d = lane + r * 32;
            if (d < dh) acc[r] = fmaf(beta, vp[d], acc[r] * alpha);
        }
        m_max = m_new;
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* op = out + ((size_t)q_tok * (size_t)n_heads + (size_t)h) * (size_t)dh;
    for (int r = 0; r < 4; ++r) {
        int d = lane + r * 32;
        if (d < dh) op[d] = acc[r] * inv_l;
    }
}

__global__ void rad_3d_strided_gated_add_k(
    float* __restrict__ h,
    const float* __restrict__ u,
    const float* __restrict__ gate_buf,
    int n_rows,
    int dim,
    int gate_stride,
    int gate_offset
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)n_rows * (size_t)dim;
    if (idx >= total) return;
    size_t row = idx / (size_t)dim;
    size_t c = idx - row * (size_t)dim;
    float g = gate_buf[row * (size_t)gate_stride + (size_t)gate_offset + c];
    h[idx] = fmaf(g, u[idx], h[idx]);
}

__global__ void rad_3d_conv3d_dense_k(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int c_in,
    int c_out,
    int d,
    int h,
    int w_sp
) {
    int spatial = d * h * w_sp;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int co = blockIdx.y * blockDim.y + threadIdx.y;
    if (idx >= spatial || co >= c_out) return;
    int wz = idx % w_sp;
    int tmp = idx / w_sp;
    int hy = tmp % h;
    int dx = tmp / h;
    float acc = bias ? bias[co] : 0.0f;
    size_t hw = (size_t)h * (size_t)w_sp;
    size_t dhw = (size_t)spatial;
    size_t w_co = (size_t)co * (size_t)c_in * 27;
    for (int ci = 0; ci < c_in; ++ci) {
        size_t xc = (size_t)ci * dhw;
        size_t wc = w_co + (size_t)ci * 27;
        for (int kd = 0; kd < 3; ++kd) {
            int ix = dx + kd - 1;
            if (ix < 0 || ix >= d) continue;
            for (int kh = 0; kh < 3; ++kh) {
                int iy = hy + kh - 1;
                if (iy < 0 || iy >= h) continue;
                size_t x_row = xc + (size_t)ix * hw + (size_t)iy * (size_t)w_sp;
                size_t w_row = wc + (size_t)(kd * 9 + kh * 3);
                if (wz > 0) acc += x[x_row + wz - 1] * w[w_row + 0];
                acc += x[x_row + wz] * w[w_row + 1];
                if (wz + 1 < w_sp) acc += x[x_row + wz + 1] * w[w_row + 2];
            }
        }
    }
    y[(size_t)co * dhw + (size_t)idx] = acc;
}

__global__ void rad_3d_channel_ln_silu_k(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    int c,
    int spatial,
    float eps,
    int do_silu
) {
    int pos = blockIdx.x;
    if (pos >= spatial) return;
    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    int tid = threadIdx.x;
    int tpg = blockDim.x;
    float sum = 0.0f;
    for (int ci = tid; ci < c; ci += tpg) sum += x[(size_t)ci * (size_t)spatial + (size_t)pos];
    s_sum[tid] = sum;
    __syncthreads();
    for (int s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    float mean = s_sum[0] / (float)c;
    float sq = 0.0f;
    for (int ci = tid; ci < c; ci += tpg) {
        float d = x[(size_t)ci * (size_t)spatial + (size_t)pos] - mean;
        sq += d * d;
    }
    s_sq[tid] = sq;
    __syncthreads();
    for (int s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sq[tid] += s_sq[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(s_sq[0] / (float)c + eps);
    for (int ci = tid; ci < c; ci += tpg) {
        float v = (x[(size_t)ci * (size_t)spatial + (size_t)pos] - mean) * inv;
        if (gamma) v *= gamma[ci];
        if (beta) v += beta[ci];
        if (do_silu) v = v / (1.0f + expf(-v));
        y[(size_t)ci * (size_t)spatial + (size_t)pos] = v;
    }
}

__global__ void rad_3d_pixel_shuffle3d_k(
    const float* __restrict__ x,
    float* __restrict__ y,
    int c_out,
    int d,
    int h,
    int w_sp
) {
    int d2 = d * 2;
    int h2 = h * 2;
    int w2 = w_sp * 2;
    int out_sp = d2 * h2 * w2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int co = blockIdx.y * blockDim.y + threadIdx.y;
    if (idx >= out_sp || co >= c_out) return;
    int ow = idx % w2;
    int tmp = idx / w2;
    int oh = tmp % h2;
    int od = tmp / h2;
    int id = od >> 1;
    int ih = oh >> 1;
    int iw = ow >> 1;
    int sub = ((od & 1) << 2) | ((oh & 1) << 1) | (ow & 1);
    int ci = co * 8 + sub;
    size_t in_idx = ((size_t)ci * (size_t)(d * h * w_sp)) + (size_t)((id * h + ih) * w_sp + iw);
    y[(size_t)co * (size_t)out_sp + (size_t)idx] = x[in_idx];
}

extern "C" {

void rad_rocm_invalidate_xi8(const void* xq);

int rad_3d_gelu(hipStream_t s, const float* x, float* y, int n, int approx) {
    rad_rocm_invalidate_xi8(y);
    if (n <= 0) return 0;
    hipLaunchKernelGGL(rad_3d_gelu_k, dim3((n + 255) / 256), dim3(256), 0, s, x, y, n, approx);
    return 0;
}

int rad_3d_layernorm_adaln(
    hipStream_t s,
    const float* x,
    const float* gamma,
    const float* beta,
    const float* shift,
    const float* scale,
    float* y,
    int n_tokens,
    int dim,
    float eps,
    int per_token_mod
) {
    rad_rocm_invalidate_xi8(y);
    if (n_tokens <= 0 || dim <= 0) return 0;
    int tx = dim >= 256 ? 256 : (dim >= 128 ? 128 : 64);
    hipLaunchKernelGGL(rad_3d_layernorm_adaln_k, dim3(n_tokens), dim3(tx), 0, s, x, gamma, beta, shift, scale, y, n_tokens, dim, eps, per_token_mod);
    return 0;
}

int rad_3d_qk_rmsnorm_rope3d(
    hipStream_t s,
    float* q,
    float* k,
    const float* q_gamma,
    const float* k_gamma,
    const int* coords,
    int n_tokens,
    int n_heads,
    int dh,
    float eps,
    float rope_base,
    int order_norm_first,
    int per_head_gamma
) {
    rad_rocm_invalidate_xi8(q);
    if (k) rad_rocm_invalidate_xi8(k);
    if (n_tokens <= 0 || n_heads <= 0 || dh <= 0) return 0;
    int tx = dh >= 128 ? 128 : 64;
    hipLaunchKernelGGL(rad_3d_qk_rmsnorm_rope3d_k, dim3(n_heads, n_tokens), dim3(tx), 0, s, q, k, q_gamma, k_gamma, coords, n_tokens, n_heads, dh, eps, rope_base, order_norm_first, per_head_gamma);
    return 0;
}

int rad_3d_rope2d(
    hipStream_t s,
    float* q,
    float* k,
    const float* cos_tbl,
    const float* sin_tbl,
    int n_tokens,
    int n_prefix,
    int n_heads,
    int dh
) {
    rad_rocm_invalidate_xi8(q);
    rad_rocm_invalidate_xi8(k);
    int n_patch = n_tokens - n_prefix;
    if (n_patch <= 0 || n_heads <= 0 || dh <= 0) return 0;
    int half_d = dh >> 1;
    int tx = half_d < 64 ? half_d : 64;
    hipLaunchKernelGGL(rad_3d_rope2d_k, dim3((half_d + tx - 1) / tx, n_heads, n_patch), dim3(tx), 0, s, q, k, cos_tbl, sin_tbl, n_tokens, n_prefix, n_heads, dh);
    return 0;
}

int rad_3d_sparse_gather(hipStream_t s, const float* x, const int* nbr_idx, float* out, int n_vox, int c_in, int k_tap) {
    rad_rocm_invalidate_xi8(out);
    if (n_vox <= 0 || c_in <= 0) return 0;
    hipLaunchKernelGGL(rad_3d_sparse_gather_k, dim3((n_vox + 3) / 4, (c_in + 63) / 64), dim3(4, 64), 0, s, x, nbr_idx, out, n_vox, c_in, k_tap);
    return 0;
}

int rad_3d_sparse_conv3d(hipStream_t s, const float* x, const float* w, const float* bias, const int* nbr_idx, float* y, int n_vox, int c_in, int c_out) {
    rad_rocm_invalidate_xi8(y);
    if (n_vox <= 0 || c_in <= 0 || c_out <= 0) return 0;
    hipLaunchKernelGGL(rad_3d_sparse_conv3d_k, dim3((n_vox + 7) / 8, (c_out + 31) / 32), dim3(8, 32), 0, s, x, w, bias, nbr_idx, y, n_vox, c_in, c_out);
    return 0;
}

int rad_3d_varlen_attn(
    hipStream_t s,
    const float* q,
    const float* k,
    const float* v,
    float* out,
    const int* fwd_idx,
    const int* bwd_idx,
    const int* cu_seqlens,
    int n_windows,
    int n_tokens,
    int n_heads,
    int dh,
    int head_offset,
    int head_count
) {
    (void)bwd_idx;
    rad_rocm_invalidate_xi8(out);
    if (n_windows <= 0 || n_tokens <= 0 || head_count <= 0) return 0;
    hipLaunchKernelGGL(rad_3d_varlen_attn_k, dim3(n_tokens, head_count), dim3(32), 0, s, q, k, v, out, fwd_idx, cu_seqlens, n_windows, n_tokens, n_heads, dh, head_offset, head_count);
    return 0;
}

int rad_3d_strided_gated_add(hipStream_t s, float* h, const float* u, const float* gate_buf, int n_rows, int dim, int gate_stride, int gate_offset) {
    rad_rocm_invalidate_xi8(h);
    size_t total = (size_t)n_rows * (size_t)dim;
    if (total == 0) return 0;
    hipLaunchKernelGGL(rad_3d_strided_gated_add_k, dim3((unsigned int)((total + 255) / 256)), dim3(256), 0, s, h, u, gate_buf, n_rows, dim, gate_stride, gate_offset);
    return 0;
}

int rad_3d_conv3d_dense(hipStream_t s, const float* x, const float* w, const float* bias, float* y, int c_in, int c_out, int d, int h, int w_sp) {
    rad_rocm_invalidate_xi8(y);
    int spatial = d * h * w_sp;
    if (spatial <= 0 || c_out <= 0) return 0;
    hipLaunchKernelGGL(rad_3d_conv3d_dense_k, dim3((spatial + 63) / 64, (c_out + 3) / 4), dim3(64, 4), 0, s, x, w, bias, y, c_in, c_out, d, h, w_sp);
    return 0;
}

int rad_3d_channel_ln_silu(hipStream_t s, const float* x, const float* gamma, const float* beta, float* y, int c, int spatial, float eps, int do_silu) {
    rad_rocm_invalidate_xi8(y);
    if (c <= 0 || spatial <= 0) return 0;
    int tx = c >= 256 ? 256 : (c >= 128 ? 128 : 64);
    hipLaunchKernelGGL(rad_3d_channel_ln_silu_k, dim3(spatial), dim3(tx), 0, s, x, gamma, beta, y, c, spatial, eps, do_silu);
    return 0;
}

int rad_3d_pixel_shuffle3d(hipStream_t s, const float* x, float* y, int c_out, int d, int h, int w_sp) {
    rad_rocm_invalidate_xi8(y);
    int out_sp = (d * 2) * (h * 2) * (w_sp * 2);
    if (out_sp <= 0 || c_out <= 0) return 0;
    hipLaunchKernelGGL(rad_3d_pixel_shuffle3d_k, dim3((out_sp + 63) / 64, (c_out + 3) / 4), dim3(64, 4), 0, s, x, y, c_out, d, h, w_sp);
    return 0;
}

}
