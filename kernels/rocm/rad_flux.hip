#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

struct q8_1_blk_flux {
    float d;
    int s;
    int8_t q[32];
};

static __device__ __forceinline__ float flux_block_sum256(float v, float* sm) {
    int tid = threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    return sm[0];
}

extern "C" __global__ void rad_flux_adaln_mod_k(
    const float* __restrict__ x, const float* __restrict__ mod_vec,
    float* __restrict__ y, int dim, int seq_len, float eps, int mode)
{
    int row = blockIdx.x;
    if (row >= seq_len) return;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * dim;
    float* yr = y + (size_t)row * dim;
    __shared__ float sm[256];
    float s = 0.0f;
    for (int i = tid; i < dim; i += 256) s += xr[i];
    float mean = flux_block_sum256(s, sm) / (float)dim;
    float var = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float d = xr[i] - mean;
        var += d * d;
    }
    float inv = rsqrtf(flux_block_sum256(var, sm) / (float)dim + eps);
    int shift_off = (mode == 0) ? 0 : dim;
    int scale_off = (mode == 0) ? dim : 0;
    for (int i = tid; i < dim; i += 256) {
        float nh = (xr[i] - mean) * inv;
        yr[i] = nh * (1.0f + mod_vec[scale_off + i]) + mod_vec[shift_off + i];
    }
}

extern "C" __global__ void rad_flux_gated_res_add_k(
    float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ b_in,
    const float* __restrict__ gate, int dim, int seq_len)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (i < dim && r < seq_len) {
        size_t idx = (size_t)r * dim + i;
        x[idx] += gate[i] * (a[idx] + b_in[idx]);
    }
}

extern "C" __global__ void rad_flux_qk_norm_rope_k(
    float* __restrict__ q, float* __restrict__ k,
    const float* __restrict__ norm_q, const float* __restrict__ norm_k,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    int seq_len, int n_head, int dh, float eps)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_head || t >= seq_len) return;
    int tid = threadIdx.x;
    int half_d = dh >> 1;
    size_t off = ((size_t)t * n_head + h) * dh;
    const float* ct = cos_tbl + (size_t)t * dh;
    const float* st = sin_tbl + (size_t)t * dh;
    __shared__ float sm_v[256];
    __shared__ float sm_sq[32];

    float sq = 0.0f;
    for (int d = tid; d < dh; d += 32) {
        float v = q[off + d];
        sm_v[d] = v;
        sq += v * v;
    }
    sm_sq[tid] = sq;
    __syncthreads();
    for (int stp = 16; stp > 0; stp >>= 1) {
        if (tid < stp) sm_sq[tid] += sm_sq[tid + stp];
        __syncthreads();
    }
    float inv_q = rsqrtf(sm_sq[0] / (float)dh + eps);
    for (int d = tid; d < dh; d += 32) sm_v[d] = sm_v[d] * inv_q * norm_q[d];
    __syncthreads();
    for (int i = tid; i < half_d; i += 32) {
        int i0 = 2 * i;
        int i1 = i0 + 1;
        float x0 = sm_v[i0];
        float x1 = sm_v[i1];
        q[off + i0] = x0 * ct[i0] - x1 * st[i0];
        q[off + i1] = x0 * st[i0] + x1 * ct[i0];
    }

    float sk = 0.0f;
    for (int d = tid; d < dh; d += 32) {
        float v = k[off + d];
        sm_v[d] = v;
        sk += v * v;
    }
    sm_sq[tid] = sk;
    __syncthreads();
    for (int stp = 16; stp > 0; stp >>= 1) {
        if (tid < stp) sm_sq[tid] += sm_sq[tid + stp];
        __syncthreads();
    }
    float inv_k = rsqrtf(sm_sq[0] / (float)dh + eps);
    for (int d = tid; d < dh; d += 32) sm_v[d] = sm_v[d] * inv_k * norm_k[d];
    __syncthreads();
    for (int i = tid; i < half_d; i += 32) {
        int i0 = 2 * i;
        int i1 = i0 + 1;
        float x0 = sm_v[i0];
        float x1 = sm_v[i1];
        k[off + i0] = x0 * ct[i0] - x1 * st[i0];
        k[off + i1] = x0 * st[i0] + x1 * ct[i0];
    }
}

extern "C" __global__ void rad_flux_bidir_attn_k(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, int seq_len, int n_head, int dh)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_head || t >= seq_len) return;
    int tid = threadIdx.x;
    float scale = rsqrtf((float)dh);
    int stride_tok = n_head * dh;
    __shared__ float sm_q[128];
    __shared__ float sm_o[128];
    __shared__ float sm_red[128];
    size_t qoff = (size_t)t * stride_tok + h * dh;
    if (tid < dh) {
        sm_q[tid] = q[qoff + tid];
        sm_o[tid] = 0.0f;
    }
    __syncthreads();
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s = 0; s < seq_len; ++s) {
        size_t koff = (size_t)s * stride_tok + h * dh;
        float prod = (tid < dh) ? (sm_q[tid] * k[koff + tid]) : 0.0f;
        sm_red[tid] = prod;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st) sm_red[tid] += sm_red[tid + st];
            __syncthreads();
        }
        float sc = sm_red[0] * scale;
        float m_new = fmaxf(m_loc, sc);
        float eo = expf(m_loc - m_new);
        float ec = expf(sc - m_new);
        l_loc = l_loc * eo + ec;
        if (tid < dh) sm_o[tid] = sm_o[tid] * eo + ec * v[koff + tid];
        m_loc = m_new;
        __syncthreads();
    }
    float inv_l = l_loc > 0.0f ? (1.0f / l_loc) : 0.0f;
    if (tid < dh) out[qoff + tid] = sm_o[tid] * inv_l;
}

extern "C" __global__ void rad_flux_swiglu_split_k(
    const float* __restrict__ x, float* __restrict__ out_f32, q8_1_blk_flux* __restrict__ out_q8,
    int inner_dim, int seq_len, int write_q8)
{
    int blk = blockIdx.x;
    int r = blockIdx.y;
    int nblk = inner_dim >> 5;
    if (blk >= nblk || r >= seq_len) return;
    int lane = threadIdx.x;
    int col = blk * 32 + lane;
    size_t src_base = (size_t)r * (inner_dim * 2);
    float g = x[src_base + col];
    float u = x[src_base + inner_dim + col];
    float act = (g / (1.0f + expf(-g))) * u;
    out_f32[(size_t)r * inner_dim + col] = act;
    if (write_q8) {
        __shared__ float sm_a[32];
        __shared__ int sm_s[32];
        sm_a[lane] = fabsf(act);
        __syncthreads();
        for (int st = 16; st > 0; st >>= 1) {
            if (lane < st) sm_a[lane] = fmaxf(sm_a[lane], sm_a[lane + st]);
            __syncthreads();
        }
        float d = sm_a[0] / 127.0f;
        float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        int q = (int)lrintf(act * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        sm_s[lane] = q;
        __syncthreads();
        for (int st = 16; st > 0; st >>= 1) {
            if (lane < st) sm_s[lane] += sm_s[lane + st];
            __syncthreads();
        }
        q8_1_blk_flux& dst = out_q8[(size_t)r * nblk + blk];
        dst.q[lane] = (int8_t)q;
        if (lane == 0) {
            dst.d = d;
            dst.s = sm_s[0];
        }
    }
}

extern "C" __global__ void rad_flux_silu_k(const float* __restrict__ x, float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        y[i] = v / (1.0f + expf(-v));
    }
}

extern "C" __global__ void rad_flux_euler_step_k(float* __restrict__ lat, const float* __restrict__ vel, float dt, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) lat[i] += dt * vel[i];
}

extern "C" __global__ void rad_vae_groupnorm_silu_k(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ y, int c, int h, int w_sp, int groups, float eps, int do_silu)
{
    int g = blockIdx.x;
    if (g >= groups) return;
    int tid = threadIdx.x;
    int cpg = c / groups;
    int hw = h * w_sp;
    int total = cpg * hw;
    int c0 = g * cpg;
    __shared__ float sm[256];
    float s = 0.0f;
    for (int idx = tid; idx < total; idx += 256) {
        int lc = idx / hw;
        int sp = idx - lc * hw;
        s += x[(size_t)(c0 + lc) * hw + sp];
    }
    float mean = flux_block_sum256(s, sm) / (float)total;
    float var = 0.0f;
    for (int idx = tid; idx < total; idx += 256) {
        int lc = idx / hw;
        int sp = idx - lc * hw;
        float d = x[(size_t)(c0 + lc) * hw + sp] - mean;
        var += d * d;
    }
    float inv = rsqrtf(flux_block_sum256(var, sm) / (float)total + eps);
    for (int idx = tid; idx < total; idx += 256) {
        int lc = idx / hw;
        int sp = idx - lc * hw;
        int ch = c0 + lc;
        size_t off = (size_t)ch * hw + sp;
        float v = (x[off] - mean) * inv * w[ch] + b[ch];
        if (do_silu) v = v / (1.0f + expf(-v));
        y[off] = v;
    }
}

extern "C" __global__ void rad_vae_conv2d_k(
    const float* __restrict__ x, const float* __restrict__ weight, const float* __restrict__ bias,
    float* __restrict__ y, int cin, int cout, int hin, int win, int hout, int wout,
    int kh, int kw, int stride, int pad)
{
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int oc = blockIdx.z;
    if (ox >= wout || oy >= hout || oc >= cout) return;
    float acc = bias ? bias[oc] : 0.0f;
    size_t in_hw = (size_t)hin * win;
    size_t w_oc = (size_t)oc * cin * kh * kw;
    for (int ic = 0; ic < cin; ++ic) {
        size_t xc = (size_t)ic * in_hw;
        size_t wc = w_oc + (size_t)ic * kh * kw;
        for (int ky = 0; ky < kh; ++ky) {
            int iy = oy * stride - pad + ky;
            if (iy < 0 || iy >= hin) continue;
            for (int kx = 0; kx < kw; ++kx) {
                int ix = ox * stride - pad + kx;
                if (ix >= 0 && ix < win) {
                    acc = fmaf(x[xc + (size_t)iy * win + ix], weight[wc + ky * kw + kx], acc);
                }
            }
        }
    }
    y[((size_t)oc * hout + oy) * wout + ox] = acc;
}

extern "C" __global__ void rad_vae_upsample2x_k(const float* __restrict__ x, float* __restrict__ y, int c, int h, int w) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int ch = blockIdx.z;
    int oh = h * 2;
    int ow = w * 2;
    if (ox >= ow || oy >= oh || ch >= c) return;
    y[((size_t)ch * oh + oy) * ow + ox] = x[((size_t)ch * h + (oy >> 1)) * w + (ox >> 1)];
}

extern "C" __global__ void rad_vae_mid_attn_k(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, int c, int hw)
{
    int qi = blockIdx.x;
    if (qi >= hw) return;
    int tid = threadIdx.x;
    size_t hw_u = (size_t)hw;
    float scale = rsqrtf((float)c);
    __shared__ float sm_q[512];
    __shared__ float sm_o[512];
    __shared__ float sm_red[256];
    for (int d = tid; d < c; d += 256) {
        sm_q[d] = q[(size_t)d * hw_u + (size_t)qi];
        sm_o[d] = 0.0f;
    }
    __syncthreads();
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int ki = 0; ki < hw; ++ki) {
        float dot = 0.0f;
        for (int d = tid; d < c; d += 256) dot += sm_q[d] * k[(size_t)d * hw_u + (size_t)ki];
        float sc = flux_block_sum256(dot, sm_red) * scale;
        float m_new = fmaxf(m_loc, sc);
        float eo = expf(m_loc - m_new);
        float ec = expf(sc - m_new);
        l_loc = l_loc * eo + ec;
        for (int d = tid; d < c; d += 256) sm_o[d] = sm_o[d] * eo + ec * v[(size_t)d * hw_u + (size_t)ki];
        m_loc = m_new;
        __syncthreads();
    }
    float inv_l = l_loc > 0.0f ? (1.0f / l_loc) : 0.0f;
    for (int d = tid; d < c; d += 256) out[(size_t)d * hw_u + (size_t)qi] = sm_o[d] * inv_l;
}

extern "C" __global__ void rad_vae_bn_unpatchify_k(
    const float* __restrict__ lat_seq, const float* __restrict__ bn_mean, const float* __restrict__ bn_var,
    float* __restrict__ out, int c_lat, int lh, int lw, float eps)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;
    int oh = lh * 2;
    int ow = lw * 2;
    if (x >= ow || y >= oh || c >= c_lat) return;
    int ch_pack = c * 4 + (y & 1) * 2 + (x & 1);
    int tok = (y >> 1) * lw + (x >> 1);
    float v = lat_seq[(size_t)tok * (c_lat * 4) + ch_pack];
    v = v * sqrtf(bn_var[ch_pack] + eps) + bn_mean[ch_pack];
    out[((size_t)c * oh + y) * ow + x] = v;
}

extern "C" __global__ void rad_vae_patchify_bn_k(
    const float* __restrict__ lat, const float* __restrict__ bn_mean, const float* __restrict__ bn_var,
    float* __restrict__ out_seq, int c_lat, int lh, int lw, float eps)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;
    int oh = lh * 2;
    int ow = lw * 2;
    if (x >= ow || y >= oh || c >= c_lat) return;
    int ch_pack = c * 4 + (y & 1) * 2 + (x & 1);
    int tok = (y >> 1) * lw + (x >> 1);
    float v = lat[((size_t)c * oh + y) * ow + x];
    out_seq[(size_t)tok * (c_lat * 4) + ch_pack] = (v - bn_mean[ch_pack]) / sqrtf(bn_var[ch_pack] + eps);
}

extern "C" {

int rad_flux_adaln_mod(hipStream_t s, const float* x, const float* mod_vec, float* y, int dim, int seq_len, float eps, int mode) {
    rad_flux_adaln_mod_k<<<dim3(seq_len), dim3(256), 0, s>>>(x, mod_vec, y, dim, seq_len, eps, mode);
    return 0;
}
int rad_flux_gated_res_add(hipStream_t s, float* x, const float* a, const float* b_in, const float* gate, int dim, int seq_len) {
    rad_flux_gated_res_add_k<<<dim3((dim + 255) / 256, seq_len), dim3(256), 0, s>>>(x, a, b_in, gate, dim, seq_len);
    return 0;
}
int rad_flux_qk_norm_rope(hipStream_t s, float* q, float* k, const float* norm_q, const float* norm_k, const float* cos_tbl, const float* sin_tbl, int seq_len, int n_head, int dh, float eps) {
    rad_flux_qk_norm_rope_k<<<dim3(n_head, seq_len), dim3(32), 0, s>>>(q, k, norm_q, norm_k, cos_tbl, sin_tbl, seq_len, n_head, dh, eps);
    return 0;
}
int rad_flux_bidir_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int seq_len, int n_head, int dh) {
    rad_flux_bidir_attn_k<<<dim3(n_head, seq_len), dim3(128), 0, s>>>(q, k, v, out, seq_len, n_head, dh);
    return 0;
}
int rad_flux_swiglu_split(hipStream_t s, const float* x, float* out_f32, void* out_q8, int inner_dim, int seq_len, int write_q8) {
    rad_flux_swiglu_split_k<<<dim3(inner_dim >> 5, seq_len), dim3(32), 0, s>>>(x, out_f32, reinterpret_cast<q8_1_blk_flux*>(out_q8), inner_dim, seq_len, write_q8);
    return 0;
}
int rad_flux_silu(hipStream_t s, const float* x, float* y, int n) {
    rad_flux_silu_k<<<dim3((n + 255) / 256), dim3(256), 0, s>>>(x, y, n);
    return 0;
}
int rad_flux_euler_step(hipStream_t s, float* latents, const float* vel, float dt, int n) {
    rad_flux_euler_step_k<<<dim3((n + 255) / 256), dim3(256), 0, s>>>(latents, vel, dt, n);
    return 0;
}
int rad_vae_groupnorm_silu(hipStream_t s, const float* x, const float* w, const float* b, float* y, int c, int h, int w_sp, int groups, float eps, int do_silu) {
    rad_vae_groupnorm_silu_k<<<dim3(groups), dim3(256), 0, s>>>(x, w, b, y, c, h, w_sp, groups, eps, do_silu);
    return 0;
}
int rad_vae_conv2d(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    rad_vae_conv2d_k<<<dim3((wout + 15) / 16, (hout + 15) / 16, cout), dim3(16, 16), 0, s>>>(x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad);
    return 0;
}
int rad_vae_upsample2x(hipStream_t s, const float* x, float* y, int c, int h, int w) {
    rad_vae_upsample2x_k<<<dim3((w * 2 + 15) / 16, (h * 2 + 15) / 16, c), dim3(16, 16), 0, s>>>(x, y, c, h, w);
    return 0;
}
int rad_vae_mid_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int c, int hw) {
    rad_vae_mid_attn_k<<<dim3(hw), dim3(256), 0, s>>>(q, k, v, out, c, hw);
    return 0;
}
int rad_vae_bn_unpatchify(hipStream_t s, const float* latents_seq, const float* bn_mean, const float* bn_var, float* out, int c_lat, int lh, int lw, float eps) {
    rad_vae_bn_unpatchify_k<<<dim3((lw * 2 + 15) / 16, (lh * 2 + 15) / 16, c_lat), dim3(16, 16), 0, s>>>(latents_seq, bn_mean, bn_var, out, c_lat, lh, lw, eps);
    return 0;
}
int rad_vae_patchify_bn(hipStream_t s, const float* latents, const float* bn_mean, const float* bn_var, float* out_seq, int c_lat, int lh, int lw, float eps) {
    rad_vae_patchify_bn_k<<<dim3((lw * 2 + 15) / 16, (lh * 2 + 15) / 16, c_lat), dim3(16, 16), 0, s>>>(latents, bn_mean, bn_var, out_seq, c_lat, lh, lw, eps);
    return 0;
}

}
