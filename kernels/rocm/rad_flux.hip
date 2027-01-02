#include "rad_wmma_common.cuh"
#include <unordered_map>

struct q8_1_blk_flux {
    float d;
    int s;
    int8_t q[32];
};

static __device__ __forceinline__ float flux_block_sum256(float v, float* sm) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    v = w_warp_sum32(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        sm[0] = tot;
    }
    __syncthreads();
    float res = sm[0];
    __syncthreads();
    return res;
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
    __shared__ float sm[8];
    int no_shift = (mode == 2);
    if (mode == 3 || mode == 4) {
        if ((dim & 3) == 0) {
            const float4* x4 = reinterpret_cast<const float4*>(xr);
            const float4* sh4 = reinterpret_cast<const float4*>(mod_vec);
            const float4* sc4 = reinterpret_cast<const float4*>(mod_vec + dim);
            float4* y4 = reinterpret_cast<float4*>(yr);
            int d4 = dim >> 2;
            for (int i = tid; i < d4; i += 256) {
                float4 v = x4[i], sc = sc4[i], sh = sh4[i];
                y4[i] = make_float4(fmaf(v.x, 1.0f + sc.x, sh.x), fmaf(v.y, 1.0f + sc.y, sh.y), fmaf(v.z, 1.0f + sc.z, sh.z), fmaf(v.w, 1.0f + sc.w, sh.w));
            }
        } else {
            for (int i = tid; i < dim; i += 256) yr[i] = fmaf(xr[i], 1.0f + mod_vec[dim + i], mod_vec[i]);
        }
        return;
    }
    int shift_off = (mode == 0) ? 0 : dim;
    int scale_off = (mode == 0) ? dim : 0;
    if ((dim & 3) == 0 && (dim >> 2) <= 1024) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* sc4 = reinterpret_cast<const float4*>(mod_vec + scale_off);
        const float4* sh4 = no_shift ? nullptr : reinterpret_cast<const float4*>(mod_vec + shift_off);
        float4* y4 = reinterpret_cast<float4*>(yr);
        int d4 = dim >> 2;
        float4 cache[4];
        int n_it = (d4 + 255) >> 8;
        float s = 0.0f;
        for (int it = 0; it < n_it; ++it) {
            int i = it * 256 + tid;
            if (i < d4) {
                float4 v = x4[i];
                cache[it] = v;
                s += (v.x + v.y) + (v.z + v.w);
            }
        }
        float mean = flux_block_sum256(s, sm) / (float)dim;
        float var = 0.0f;
        for (int it = 0; it < n_it; ++it) {
            int i = it * 256 + tid;
            if (i < d4) {
                float4 v = cache[it];
                float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
                var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
            }
        }
        float inv = rsqrtf(flux_block_sum256(var, sm) / (float)dim + eps);
        for (int it = 0; it < n_it; ++it) {
            int i = it * 256 + tid;
            if (i < d4) {
                float4 v = cache[it];
                float4 sc = sc4[i];
                float4 sh = sh4 ? sh4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                y4[i] = make_float4(
                    fmaf((v.x - mean) * inv, 1.0f + sc.x, sh.x),
                    fmaf((v.y - mean) * inv, 1.0f + sc.y, sh.y),
                    fmaf((v.z - mean) * inv, 1.0f + sc.z, sh.z),
                    fmaf((v.w - mean) * inv, 1.0f + sc.w, sh.w));
            }
        }
        return;
    }
    float s = 0.0f;
    if ((dim & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        int d4 = dim >> 2;
        for (int i = tid; i < d4; i += 256) {
            float4 v = x4[i];
            s += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (int i = tid; i < dim; i += 256) s += xr[i];
    }
    float mean = flux_block_sum256(s, sm) / (float)dim;
    float var = 0.0f;
    if ((dim & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        int d4 = dim >> 2;
        for (int i = tid; i < d4; i += 256) {
            float4 v = x4[i];
            float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
            var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        }
    } else {
        for (int i = tid; i < dim; i += 256) {
            float d = xr[i] - mean;
            var += d * d;
        }
    }
    float inv = rsqrtf(flux_block_sum256(var, sm) / (float)dim + eps);
    if ((dim & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* sc4 = reinterpret_cast<const float4*>(mod_vec + scale_off);
        const float4* sh4 = no_shift ? nullptr : reinterpret_cast<const float4*>(mod_vec + shift_off);
        float4* y4 = reinterpret_cast<float4*>(yr);
        int d4 = dim >> 2;
        for (int i = tid; i < d4; i += 256) {
            float4 v = x4[i];
            float4 sc = sc4[i];
            float4 sh = sh4 ? sh4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            y4[i] = make_float4(
                fmaf((v.x - mean) * inv, 1.0f + sc.x, sh.x),
                fmaf((v.y - mean) * inv, 1.0f + sc.y, sh.y),
                fmaf((v.z - mean) * inv, 1.0f + sc.z, sh.z),
                fmaf((v.w - mean) * inv, 1.0f + sc.w, sh.w));
        }
    } else {
        for (int i = tid; i < dim; i += 256) {
            float sh = no_shift ? 0.0f : mod_vec[shift_off + i];
            yr[i] = fmaf((xr[i] - mean) * inv, 1.0f + mod_vec[scale_off + i], sh);
        }
    }
}

extern "C" __global__ void rad_flux_gated_res_add_k(
    float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ b_in,
    const float* __restrict__ gate, int dim, int seq_len, int use_tanh)
{
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    int d4 = dim >> 2;
    if (i4 < d4 && r < seq_len) {
        size_t idx = (size_t)r * d4 + i4;
        float4 xv = reinterpret_cast<float4*>(x)[idx];
        float4 av = reinterpret_cast<const float4*>(a)[idx];
        float4 bv = b_in ? reinterpret_cast<const float4*>(b_in)[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 gv = reinterpret_cast<const float4*>(gate)[i4];
        if (use_tanh) {
            gv = make_float4(tanhf(gv.x), tanhf(gv.y), tanhf(gv.z), tanhf(gv.w));
        }
        reinterpret_cast<float4*>(x)[idx] = make_float4(
            fmaf(gv.x, av.x + bv.x, xv.x),
            fmaf(gv.y, av.y + bv.y, xv.y),
            fmaf(gv.z, av.z + bv.z, xv.z),
            fmaf(gv.w, av.w + bv.w, xv.w));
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
    int lane = threadIdx.x;
    int half_d = dh >> 1;
    size_t off = ((size_t)t * n_head + h) * dh;
    if (eps <= -1.5f) {
        bool q_only = (eps <= -2.5f);
        size_t cs_base = ((size_t)t * n_head + h) * half_d;
        for (int i = lane; i < half_d; i += 32) {
            float c = cos_tbl[cs_base + i];
            float s = sin_tbl[cs_base + i];
            float q0 = q[off + i];
            float q1 = q[off + i + half_d];
            q[off + i] = q0 * c - q1 * s;
            q[off + i + half_d] = q1 * c + q0 * s;
            if (!q_only && k != nullptr) {
                float k0 = k[off + i];
                float k1 = k[off + i + half_d];
                k[off + i] = k0 * c - k1 * s;
                k[off + i + half_d] = k1 * c + k0 * s;
            }
        }
        return;
    }
    const float* ct = cos_tbl + (size_t)t * dh;
    const float* st = sin_tbl + (size_t)t * dh;
    if (eps == 0.0f) {
        for (int i = lane; i < half_d; i += 32) {
            int i0 = 2 * i;
            int i1 = i0 + 1;
            float c = ct[i0];
            float s = st[i0];
            float q0 = q[off + i0];
            float q1 = q[off + i1];
            q[off + i0] = q0 * c - q1 * s;
            q[off + i1] = q0 * s + q1 * c;
            if (k != nullptr) {
                float k0 = k[off + i0];
                float k1 = k[off + i1];
                k[off + i0] = k0 * c - k1 * s;
                k[off + i1] = k0 * s + k1 * c;
            }
        }
        return;
    }
    if (dh == 128) {
        float4 qv = reinterpret_cast<const float4*>(q + off)[lane];
        float sq = __shfl(w_warp_sum32((qv.x * qv.x + qv.y * qv.y) + (qv.z * qv.z + qv.w * qv.w)), 0, 32);
        float inv_q = rsqrtf(sq * (1.0f / 128.0f) + eps);
        float4 nq = reinterpret_cast<const float4*>(norm_q)[lane];
        float4 cv = reinterpret_cast<const float4*>(ct)[lane];
        float4 sv = reinterpret_cast<const float4*>(st)[lane];
        float q0 = qv.x * inv_q * nq.x, q1 = qv.y * inv_q * nq.y;
        float q2 = qv.z * inv_q * nq.z, q3 = qv.w * inv_q * nq.w;
        reinterpret_cast<float4*>(q + off)[lane] = make_float4(
            q0 * cv.x - q1 * sv.x, q0 * sv.x + q1 * cv.x,
            q2 * cv.z - q3 * sv.z, q2 * sv.z + q3 * cv.z);
        float4 kv = reinterpret_cast<const float4*>(k + off)[lane];
        float sk = __shfl(w_warp_sum32((kv.x * kv.x + kv.y * kv.y) + (kv.z * kv.z + kv.w * kv.w)), 0, 32);
        float inv_k = rsqrtf(sk * (1.0f / 128.0f) + eps);
        float4 nk = reinterpret_cast<const float4*>(norm_k)[lane];
        float k0 = kv.x * inv_k * nk.x, k1 = kv.y * inv_k * nk.y;
        float k2 = kv.z * inv_k * nk.z, k3 = kv.w * inv_k * nk.w;
        reinterpret_cast<float4*>(k + off)[lane] = make_float4(
            k0 * cv.x - k1 * sv.x, k0 * sv.x + k1 * cv.x,
            k2 * cv.z - k3 * sv.z, k2 * sv.z + k3 * cv.z);
        return;
    }
    __shared__ float sm_v[256];

    float sq = 0.0f;
    for (int d = lane; d < dh; d += 32) {
        float v = q[off + d];
        sm_v[d] = v;
        sq += v * v;
    }
    sq = __shfl(w_warp_sum32(sq), 0, 32);
    float inv_q = rsqrtf(sq / (float)dh + eps);
    for (int d = lane; d < dh; d += 32) sm_v[d] = sm_v[d] * inv_q * norm_q[d];
    __syncwarp();
    for (int i = lane; i < half_d; i += 32) {
        int i0 = 2 * i;
        int i1 = i0 + 1;
        float x0 = sm_v[i0];
        float x1 = sm_v[i1];
        q[off + i0] = x0 * ct[i0] - x1 * st[i0];
        q[off + i1] = x0 * st[i0] + x1 * ct[i0];
    }

    float sk = 0.0f;
    for (int d = lane; d < dh; d += 32) {
        float v = k[off + d];
        sm_v[d] = v;
        sk += v * v;
    }
    sk = __shfl(w_warp_sum32(sk), 0, 32);
    float inv_k = rsqrtf(sk / (float)dh + eps);
    for (int d = lane; d < dh; d += 32) sm_v[d] = sm_v[d] * inv_k * norm_k[d];
    __syncwarp();
    for (int i = lane; i < half_d; i += 32) {
        int i0 = 2 * i;
        int i1 = i0 + 1;
        float x0 = sm_v[i0];
        float x1 = sm_v[i1];
        k[off + i0] = x0 * ct[i0] - x1 * st[i0];
        k[off + i1] = x0 * st[i0] + x1 * ct[i0];
    }
}

extern "C" __global__ void rad_flux_bidir_attn_scalar_k(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, int seq_len, int n_head, int dh)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_head || t >= seq_len) return;
    int tid = threadIdx.x;
    float scale = rsqrtf((float)dh);
    int stride_tok = n_head * dh;
    __shared__ float sm_q[2048];
    __shared__ float sm_o[2048];
    __shared__ float sm_red[128];
    size_t qoff = (size_t)t * stride_tok + (size_t)h * dh;
    for (int d = tid; d < dh; d += 128) {
        sm_q[d] = q[qoff + d];
        sm_o[d] = 0.0f;
    }
    __syncthreads();
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    for (int s = 0; s < seq_len; ++s) {
        size_t koff = (size_t)s * stride_tok + (size_t)h * dh;
        float prod = 0.0f;
        for (int d = tid; d < dh; d += 128) {
            prod += sm_q[d] * k[koff + d];
        }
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
        for (int d = tid; d < dh; d += 128) {
            sm_o[d] = sm_o[d] * eo + ec * v[koff + d];
        }
        m_loc = m_new;
        __syncthreads();
    }
    float inv_l = l_loc > 0.0f ? (1.0f / l_loc) : 0.0f;
    for (int d = tid; d < dh; d += 128) {
        out[qoff + d] = sm_o[d] * inv_l;
    }
}

extern "C" __global__ void rad_flux_swiglu_split_k(
    const float* __restrict__ x, float* __restrict__ out_f32, q8_1_blk_flux* __restrict__ out_q8,
    int inner_dim, int seq_len, int write_q8)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 4 + wid;
    int r = blockIdx.y;
    int nblk = inner_dim >> 5;
    if (blk >= nblk || r >= seq_len) return;
    int col = blk * 32 + lane;
    size_t src_base = (size_t)r * (inner_dim * 2);
    float g = x[src_base + col];
    float u = x[src_base + inner_dim + col];
    float act = (g / (1.0f + expf(-g))) * u;
    if (write_q8) {
        float amax = __shfl(w_fmax32_top(fabsf(act)), 0, 32);
        float d = amax / 127.0f;
        float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        int q = (int)lrintf(act * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        int sumi = __shfl(w_isum32_top(q), 0, 32);
        q8_1_blk_flux& dst = out_q8[(size_t)r * nblk + blk];
        dst.q[lane] = (int8_t)q;
        if (lane == 0) {
            dst.d = d;
            dst.s = sumi;
        }
    } else {
        out_f32[(size_t)r * inner_dim + col] = act;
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

extern "C" __global__ void rad_vae_gn_stats_p1_k(
    const float* __restrict__ x, float2* __restrict__ partial, int c, int hw, int groups, int chunks)
{
    int ch_idx = blockIdx.x;
    int g = blockIdx.y;
    if (g >= groups || ch_idx >= chunks) return;
    int tid = threadIdx.x;
    int cpg = c / groups;
    int hw4 = hw >> 2;
    int tot4 = cpg * hw4;
    int per = (tot4 + chunks - 1) / chunks;
    int s0 = ch_idx * per;
    int s1 = min(s0 + per, tot4);
    int c0 = g * cpg;
    float sum = 0.0f;
    float sq = 0.0f;
    for (int idx = s0 + tid; idx < s1; idx += 256) {
        int lc = idx / hw4;
        int sp4 = idx - lc * hw4;
        float4 v = *reinterpret_cast<const float4*>(x + (size_t)(c0 + lc) * hw + sp4 * 4);
        sum += (v.x + v.y) + (v.z + v.w);
        sq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
    __shared__ float sm[8];
    float ts = flux_block_sum256(sum, sm);
    float tq = flux_block_sum256(sq, sm);
    if (tid == 0) partial[g * chunks + ch_idx] = make_float2(ts, tq);
}

extern "C" __global__ void rad_vae_gn_stats_reduce_k(
    const float2* __restrict__ partial, float2* __restrict__ stats, int c, int hw, int groups, int chunks)
{
    int g = blockIdx.x;
    if (g >= groups) return;
    int lane = threadIdx.x;
    float s = 0.0f;
    float q = 0.0f;
    for (int i = lane; i < chunks; i += 32) {
        float2 p = partial[g * chunks + i];
        s += p.x;
        q += p.y;
    }
    s = w_warp_sum32(s);
    q = w_warp_sum32(q);
    if (lane == 0) {
        float inv_n = 1.0f / (float)((c / groups) * hw);
        float mean = s * inv_n;
        float var = fmaxf(q * inv_n - mean * mean, 0.0f);
        stats[g] = make_float2(mean, var);
    }
}

extern "C" __global__ void rad_vae_gn_apply_p2_k(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    const float2* __restrict__ stats, float* __restrict__ y,
    int c, int hw, int groups, float eps, int do_silu)
{
    int sp4 = blockIdx.x * blockDim.x + threadIdx.x;
    int ch = blockIdx.y * blockDim.y + threadIdx.y;
    if (sp4 >= (hw >> 2) || ch >= c) return;
    int g = ch / (c / groups);
    float2 st = stats[g];
    float inv = rsqrtf(st.y + eps);
    float sc = inv * w[ch];
    float bi = b[ch] - st.x * sc;
    size_t off = (size_t)ch * hw + sp4 * 4;
    float4 v = *reinterpret_cast<const float4*>(x + off);
    v.x = fmaf(v.x, sc, bi);
    v.y = fmaf(v.y, sc, bi);
    v.z = fmaf(v.z, sc, bi);
    v.w = fmaf(v.w, sc, bi);
    if (do_silu) {
        v.x = v.x / (1.0f + expf(-v.x));
        v.y = v.y / (1.0f + expf(-v.y));
        v.z = v.z / (1.0f + expf(-v.z));
        v.w = v.w / (1.0f + expf(-v.w));
    }
    *reinterpret_cast<float4*>(y + off) = v;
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
    __shared__ float sm[8];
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

extern "C" __global__ void rad_vae_pack_w_f16_k(
    const float* __restrict__ w, _Float16* __restrict__ wh, int cout, int k_raw, int k_pad)
{
    int k = blockIdx.x * 16 + threadIdx.x;
    int oc = blockIdx.y * 16 + threadIdx.y;
    if (k < k_pad && oc < cout) {
        wh[(size_t)oc * k_pad + k] = (k < k_raw) ? (_Float16)w[(size_t)oc * k_raw + k] : (_Float16)0.0f;
    }
}

extern "C" __global__ void rad_vae_im2col_f16_k(
    const float* __restrict__ x, _Float16* __restrict__ xh,
    int cin, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad,
    int y0, int strip_h, int k_raw, int k_pad)
{
    int p = blockIdx.x * 16 + threadIdx.x;
    int k = blockIdx.y * 16 + threadIdx.y;
    int spix = strip_h * wout;
    if (p >= spix || k >= k_pad) return;
    _Float16 val = (_Float16)0.0f;
    if (k < k_raw) {
        int kk = kh * kw;
        int ic = k / kk;
        int rem = k - ic * kk;
        int ky = rem / kw;
        int kx = rem - ky * kw;
        int oy = y0 + p / wout;
        int ox = p % wout;
        int iy = oy * stride - pad + ky;
        int ix = ox * stride - pad + kx;
        if (iy >= 0 && iy < hin && ix >= 0 && ix < win) {
            val = (_Float16)x[((size_t)ic * hin + iy) * win + ix];
        }
    }
    xh[(size_t)p * k_pad + k] = val;
}

extern "C" __global__ void rad_vae_wmma_gemm_f16_k(
    const _Float16* __restrict__ W, const _Float16* __restrict__ X,
    const float* __restrict__ bias, float* __restrict__ y_chw,
    int N, int K, int M, int hout, int wout, int y0, int has_bias)
{
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = wid >> 1;
    int wn = wid & 1;
    int m_blk = blockIdx.x * 64;
    int n_blk = blockIdx.y * 64;
    if (m_blk >= M || n_blk >= N) return;

    __shared__ _Float16 sm_w[64][36];
    __shared__ _Float16 sm_x[64][36];

    wmma_f8_v acc00 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v acc01 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v acc10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    wmma_f8_v acc11 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int idx = tid; idx < 64 * 8; idx += 128) {
            int r = idx >> 3;
            int k4 = (idx & 7) * 4;
            int gn = n_blk + r;
            int gm = m_blk + r;
            if (gn < N && k0 + k4 + 3 < K) {
                const uint2 v = *reinterpret_cast<const uint2*>(W + (size_t)gn * K + k0 + k4);
                *reinterpret_cast<uint2*>(&sm_w[r][k4]) = v;
            } else {
                for (int j = 0; j < 4; ++j) {
                    sm_w[r][k4 + j] = (gn < N && k0 + k4 + j < K) ? W[(size_t)gn * K + k0 + k4 + j] : (_Float16)0.0f;
                }
            }
            if (gm < M && k0 + k4 + 3 < K) {
                const uint2 v = *reinterpret_cast<const uint2*>(X + (size_t)gm * K + k0 + k4);
                *reinterpret_cast<uint2*>(&sm_x[r][k4]) = v;
            } else {
                for (int j = 0; j < 4; ++j) {
                    sm_x[r][k4 + j] = (gm < M && k0 + k4 + j < K) ? X[(size_t)gm * K + k0 + k4 + j] : (_Float16)0.0f;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16 + half * 8;
            wmma_h8_v w0, w1, x0, x1;
            int rn0 = wn * 32 + col;
            int rn1 = rn0 + 16;
            int rm0 = wm * 32 + col;
            int rm1 = rm0 + 16;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                w0[j] = sm_w[rn0][koff + j];
                w1[j] = sm_w[rn1][koff + j];
                x0[j] = sm_x[rm0][koff + j];
                x1[j] = sm_x[rm1][koff + j];
            }
            acc00 = rad_wmma_f32_16x16x16_f16(w0, x0, acc00);
            acc01 = rad_wmma_f32_16x16x16_f16(w1, x0, acc01);
            acc10 = rad_wmma_f32_16x16x16_f16(w0, x1, acc10);
            acc11 = rad_wmma_f32_16x16x16_f16(w1, x1, acc11);
        }
        __syncthreads();
    }

    __shared__ float sm_out[64][65];
    int lm0 = wm * 32 + col;
    int lm1 = lm0 + 16;
    int ln0 = wn * 32 + half * 8;
    int ln1 = ln0 + 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm_out[ln0 + i][lm0] = acc00[i];
        sm_out[ln1 + i][lm0] = acc01[i];
        sm_out[ln0 + i][lm1] = acc10[i];
        sm_out[ln1 + i][lm1] = acc11[i];
    }
    __syncthreads();
    size_t hw = (size_t)hout * (size_t)wout;
    size_t p_base = (size_t)y0 * (size_t)wout + (size_t)m_blk;
    int c_lim = min(64, N - n_blk);
    int m_lim = min(64, M - m_blk);
    for (int lc = wid; lc < c_lim; lc += 4) {
        int gn = n_blk + lc;
        float bv = has_bias ? bias[gn] : 0.0f;
        float* dst = y_chw + (size_t)gn * hw + p_base;
        if (lane < m_lim) dst[lane] = sm_out[lc][lane] + bv;
        if (lane + 32 < m_lim) dst[lane + 32] = sm_out[lc][lane + 32] + bv;
    }
}

extern "C" __global__ void rad_vae_hwc_to_chw_bias_k(
    const float* __restrict__ y_hwc, const float* __restrict__ bias, float* __restrict__ y_chw,
    int cout, int hout, int wout, int y0, int strip_h, int has_bias)
{
    __shared__ float sm[16][17];
    int c = blockIdx.x * 16 + threadIdx.x;
    int p = blockIdx.y * 16 + threadIdx.y;
    int spix = strip_h * wout;
    float v = 0.0f;
    if (c < cout && p < spix) {
        v = y_hwc[(size_t)p * cout + c] + (has_bias ? bias[c] : 0.0f);
    }
    sm[threadIdx.y][threadIdx.x] = v;
    __syncthreads();
    int oc = blockIdx.x * 16 + threadIdx.y;
    int op = blockIdx.y * 16 + threadIdx.x;
    if (oc < cout && op < spix) {
        size_t hw = (size_t)hout * wout;
        y_chw[(size_t)oc * hw + (size_t)y0 * wout + op] = sm[threadIdx.x][threadIdx.y];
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

extern "C" __global__ void rad_vae_chw_to_hwc_f16_k(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    _Float16* __restrict__ qh, _Float16* __restrict__ kh, _Float16* __restrict__ vh,
    int c, int hw)
{
    int p = blockIdx.x * 16 + threadIdx.x;
    int ch = blockIdx.y * 16 + threadIdx.y;
    if (p < hw && ch < c) {
        size_t src = (size_t)ch * hw + p;
        size_t dst = (size_t)p * c + ch;
        qh[dst] = (_Float16)q[src];
        kh[dst] = (_Float16)k[src];
        vh[dst] = (_Float16)v[src];
    }
}

extern "C" __global__ void rad_vae_mid_attn_wmma_k(
    const _Float16* __restrict__ qh, const _Float16* __restrict__ kh, const _Float16* __restrict__ vh,
    float* __restrict__ out_chw, int c, int hw)
{
    int c_blk = blockIdx.x * 128;
    int q_blk = blockIdx.y * 64;
    if (c_blk >= c || q_blk >= hw) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int q_idx = q_blk + wid * 16 + col;
    bool vq = (q_idx < hw);
    float scale = rsqrtf((float)c) * LOG2E;

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ _Float16 sm_k[32][136];
    __shared__ _Float16 sm_vt[128][40];

    for (int k_base = 0; k_base < hw; k_base += 32) {
        int n_kv_big = min(32, hw - k_base);
        wmma_f8_v s_all[2];
        s_all[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        s_all[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int ch0 = 0; ch0 < c; ch0 += 128) {
            for (int idx = tid; idx < 32 * 32; idx += 128) {
                int tk = idx >> 5;
                int d4 = (idx & 31) * 4;
                if (tk < n_kv_big) {
                    const uint2 kv = *reinterpret_cast<const uint2*>(kh + (size_t)(k_base + tk) * c + ch0 + d4);
                    *reinterpret_cast<uint2*>(&sm_k[tk][d4]) = kv;
                } else {
                    *reinterpret_cast<uint2*>(&sm_k[tk][d4]) = make_uint2(0, 0);
                }
            }
            __syncthreads();

#pragma unroll
            for (int db = 0; db < 8; ++db) {
                wmma_h8_v q_v;
                int dbase = db * 16 + half * 8;
                if (vq) {
                    const uint4 qraw = *reinterpret_cast<const uint4*>(qh + (size_t)q_idx * c + ch0 + dbase);
                    const _Float16* qp = reinterpret_cast<const _Float16*>(&qraw);
#pragma unroll
                    for (int j = 0; j < 8; ++j) q_v[j] = (_Float16)((float)qp[j] * scale);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) q_v[j] = (_Float16)0.0f;
                }
                for (int sub = 0; sub < 2; ++sub) {
                    wmma_h8_v kv_v;
#pragma unroll
                    for (int j = 0; j < 8; ++j) kv_v[j] = sm_k[sub * 16 + col][dbase + j];
                    s_all[sub] = rad_wmma_f32_16x16x16_f16(kv_v, q_v, s_all[sub]);
                }
            }
            __syncthreads();
        }

        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int tk = idx >> 5;
            int d4 = (idx & 31) * 4;
            if (tk < n_kv_big) {
                const _Float16* vp = vh + (size_t)(k_base + tk) * c + c_blk + d4;
                sm_vt[d4 + 0][tk] = vp[0];
                sm_vt[d4 + 1][tk] = vp[1];
                sm_vt[d4 + 2][tk] = vp[2];
                sm_vt[d4 + 3][tk] = vp[3];
            } else {
                sm_vt[d4 + 0][tk] = (_Float16)0.0f;
                sm_vt[d4 + 1][tk] = (_Float16)0.0f;
                sm_vt[d4 + 2][tk] = (_Float16)0.0f;
                sm_vt[d4 + 3][tk] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        for (int sub = 0; sub < 2; ++sub) {
            int sub_off = sub * 16;
            int n_kv = min(16, n_kv_big - sub_off);
            if (n_kv <= 0) break;
            float local_max = -1e30f;
            float sc_arr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                if (vq && tk < n_kv) {
                    sc_arr[i] = s_all[sub][i];
                    local_max = fmaxf(local_max, s_all[sub][i]);
                } else {
                    sc_arr[i] = -1e30f;
                }
            }
            float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
            float m_new = fmaxf(m_q, tile_max);
            bool need_rescale = (m_q > -1e29f && m_new > m_q);
            float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
            wmma_h8_v p_reg;
            float local_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float p = (sc_arr[i] > -1e20f) ? exp2f(sc_arr[i] - m_new) : 0.0f;
                p_reg[i] = (_Float16)p;
                local_sum += p;
            }
            l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
            m_q = m_new;
            if (alpha != 1.0f) {
#pragma unroll
                for (int db = 0; db < 8; ++db) o_acc[db] *= alpha;
            }
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                wmma_h8_v vt_v;
                int d_row = db * 16 + col;
#pragma unroll
                for (int j = 0; j < 8; ++j) vt_v[j] = sm_vt[d_row][sub_off + half * 8 + j];
                o_acc[db] = rad_wmma_f32_16x16x16_f16(vt_v, p_reg, o_acc[db]);
            }
        }
        __syncthreads();
    }

    if (vq) {
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int ch = c_blk + db * 16 + half * 8 + i;
                out_chw[(size_t)ch * hw + q_idx] = o_acc[db][i] * inv_l;
            }
        }
    }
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
    __shared__ float sm_q[2048];
    __shared__ float sm_o[2048];
    __shared__ float sm_red[8];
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

static std::unordered_map<const void*, _Float16*> g_rocm_vae_wf16;
static void* g_rocm_im2col = nullptr;
static size_t g_rocm_im2col_cap = 0;
static void* g_rocm_y_hwc = nullptr;
static size_t g_rocm_y_hwc_cap = 0;
static void* g_rocm_gn_part = nullptr;
static size_t g_rocm_gn_part_cap = 0;
static void* g_rocm_gn_stat = nullptr;
static size_t g_rocm_gn_stat_cap = 0;
static void* g_rocm_mid_qkv = nullptr;
static size_t g_rocm_mid_qkv_cap = 0;

static void* grow_rocm_buf(void*& ptr, size_t& cap, size_t need) {
    if (need > cap) {
        if (ptr) { (void)hipFree(ptr); ptr = nullptr; cap = 0; }
        if (hipMalloc(&ptr, need) != hipSuccess) { ptr = nullptr; cap = 0; return nullptr; }
        cap = need;
    }
    return ptr;
}

static _Float16* get_rocm_vae_wf16(hipStream_t s, const float* w, int cout, int k_raw, int k_pad) {
    auto it = g_rocm_vae_wf16.find(w);
    if (it != g_rocm_vae_wf16.end()) return it->second;
    _Float16* wh = nullptr;
    (void)hipMalloc(&wh, (size_t)cout * k_pad * sizeof(_Float16));
    rad_vae_pack_w_f16_k<<<dim3((k_pad + 15) / 16, (cout + 15) / 16), dim3(16, 16), 0, s>>>(w, wh, cout, k_raw, k_pad);
    g_rocm_vae_wf16[w] = wh;
    return wh;
}

extern "C" __global__ void rad_flux_qkv_to_h16_rocm_k(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    _Float16* __restrict__ qh, _Float16* __restrict__ kh, _Float16* __restrict__ vh,
    int seq_len, int seq_pad, int n_head, int dh)
{
    int tok = blockIdx.x, h = blockIdx.y, which = blockIdx.z, lane = threadIdx.x;
    if (tok >= seq_pad || h >= n_head || which >= 3) return;
    int d4 = dh >> 2;
    _Float16* dst = (which == 0) ? qh : ((which == 1) ? kh : vh);
    size_t row_dst = ((size_t)h * seq_pad + tok) * (size_t)dh;
    if (tok >= seq_len) {
        for (int c4 = lane; c4 < d4; c4 += 32) {
            size_t ho = row_dst + (size_t)c4 * 4u;
            dst[ho + 0] = (_Float16)0.0f; dst[ho + 1] = (_Float16)0.0f;
            dst[ho + 2] = (_Float16)0.0f; dst[ho + 3] = (_Float16)0.0f;
        }
        return;
    }
    const float* src = (which == 0) ? q : ((which == 1) ? k : v);
    size_t row_src = ((size_t)tok * n_head + h) * (size_t)dh;
    float sc = (which == 0) ? (rsqrtf((float)dh) * LOG2E) : 1.0f;
    for (int c4 = lane; c4 < d4; c4 += 32) {
        float4 fv = *reinterpret_cast<const float4*>(src + row_src + (size_t)c4 * 4u);
        size_t ho = row_dst + (size_t)c4 * 4u;
        dst[ho + 0] = (_Float16)(fv.x * sc); dst[ho + 1] = (_Float16)(fv.y * sc);
        dst[ho + 2] = (_Float16)(fv.z * sc); dst[ho + 3] = (_Float16)(fv.w * sc);
    }
}

extern "C" __global__ void rad_flux_qk_norm_rope_to_h16_rocm_k(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ norm_q, const float* __restrict__ norm_k,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    _Float16* __restrict__ qh, _Float16* __restrict__ kh,
    int seq_len, int seq_pad, int n_head, int dh, float eps)
{
    int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (h >= n_head || t >= seq_pad) return;
    int d4 = dh >> 2;
    size_t ho = ((size_t)h * seq_pad + t) * (size_t)dh + (size_t)lane * 4u;
    if (t >= seq_len) {
        if (lane < d4) {
            qh[ho] = (_Float16)0.f; qh[ho + 1] = (_Float16)0.f; qh[ho + 2] = (_Float16)0.f; qh[ho + 3] = (_Float16)0.f;
            kh[ho] = (_Float16)0.f; kh[ho + 1] = (_Float16)0.f; kh[ho + 2] = (_Float16)0.f; kh[ho + 3] = (_Float16)0.f;
        }
        return;
    }
    size_t off = ((size_t)t * n_head + h) * (size_t)dh;
    float4 qv = (lane < d4) ? reinterpret_cast<const float4*>(q + off)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float sq = __shfl(w_warp_sum32((qv.x * qv.x + qv.y * qv.y) + (qv.z * qv.z + qv.w * qv.w)), 0, 32);
    float inv_q = rsqrtf(sq / (float)dh + eps) * (rsqrtf((float)dh) * LOG2E);
    float4 kv = (lane < d4) ? reinterpret_cast<const float4*>(k + off)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float sk = __shfl(w_warp_sum32((kv.x * kv.x + kv.y * kv.y) + (kv.z * kv.z + kv.w * kv.w)), 0, 32);
    float inv_k = rsqrtf(sk / (float)dh + eps);
    if (lane < d4) {
        float4 nq = reinterpret_cast<const float4*>(norm_q)[lane];
        float4 nk = reinterpret_cast<const float4*>(norm_k)[lane];
        float4 cv = reinterpret_cast<const float4*>(cos_tbl + (size_t)t * dh)[lane];
        float4 sv = reinterpret_cast<const float4*>(sin_tbl + (size_t)t * dh)[lane];
        float q0 = qv.x * inv_q * nq.x, q1 = qv.y * inv_q * nq.y, q2 = qv.z * inv_q * nq.z, q3 = qv.w * inv_q * nq.w;
        qh[ho + 0] = (_Float16)(q0 * cv.x - q1 * sv.x); qh[ho + 1] = (_Float16)(q0 * sv.x + q1 * cv.x);
        qh[ho + 2] = (_Float16)(q2 * cv.z - q3 * sv.z); qh[ho + 3] = (_Float16)(q2 * sv.z + q3 * cv.z);
        float k0 = kv.x * inv_k * nk.x, k1 = kv.y * inv_k * nk.y, k2 = kv.z * inv_k * nk.z, k3 = kv.w * inv_k * nk.w;
        kh[ho + 0] = (_Float16)(k0 * cv.x - k1 * sv.x); kh[ho + 1] = (_Float16)(k0 * sv.x + k1 * cv.x);
        kh[ho + 2] = (_Float16)(k2 * cv.z - k3 * sv.z); kh[ho + 3] = (_Float16)(k2 * sv.z + k3 * cv.z);
    }
}

extern "C" __global__ void rad_flux_v_to_h16_t32_rocm_k(
    const float* __restrict__ v, _Float16* __restrict__ vh_t,
    int seq_len, int seq_pad, int n_head, int dh)
{
    int tile = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    int k_base = tile * 32;
    if (k_base >= seq_pad || h >= n_head) return;
    __shared__ _Float16 sm[32][260];
    int d4 = dh >> 2;
    int total4 = 32 * d4;
    for (int idx = tid; idx < total4; idx += 256) {
        int tk = idx / d4;
        int c4 = idx - tk * d4;
        int d = c4 << 2;
        int gt = k_base + tk;
        if (gt < seq_len) {
            float4 fv = *reinterpret_cast<const float4*>(v + ((size_t)gt * n_head + h) * (size_t)dh + d);
            sm[tk][d + 0] = (_Float16)fv.x;
            sm[tk][d + 1] = (_Float16)fv.y;
            sm[tk][d + 2] = (_Float16)fv.z;
            sm[tk][d + 3] = (_Float16)fv.w;
        } else {
            sm[tk][d + 0] = (_Float16)0.0f;
            sm[tk][d + 1] = (_Float16)0.0f;
            sm[tk][d + 2] = (_Float16)0.0f;
            sm[tk][d + 3] = (_Float16)0.0f;
        }
    }
    __syncthreads();
    _Float16* dst_base = vh_t + ((size_t)h * seq_pad + k_base) * (size_t)dh;
    int total8 = dh * 4;
    for (int idx = tid; idx < total8; idx += 256) {
        int d = idx >> 2;
        int t8 = (idx & 3) << 3;
        _Float16 pack[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) pack[j] = sm[t8 + j][d];
        *reinterpret_cast<uint4*>(dst_base + (size_t)d * 32u + t8) = *reinterpret_cast<const uint4*>(pack);
    }
}

extern "C" __global__ void rad_flux_mat_to_h16_rocm_k(
    const float* __restrict__ src, _Float16* __restrict__ dst,
    int seq_len, int seq_pad, int n_head, int dh, float scale)
{
    int tok = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (tok >= seq_pad || h >= n_head) return;
    int d4 = dh >> 2;
    size_t row_dst = ((size_t)h * seq_pad + tok) * (size_t)dh;
    if (tok >= seq_len) {
        for (int c4 = lane; c4 < d4; c4 += 32) {
            size_t ho = row_dst + (size_t)c4 * 4u;
            dst[ho] = (_Float16)0.f; dst[ho + 1] = (_Float16)0.f; dst[ho + 2] = (_Float16)0.f; dst[ho + 3] = (_Float16)0.f;
        }
        return;
    }
    size_t row_src = ((size_t)tok * n_head + h) * (size_t)dh;
    for (int c4 = lane; c4 < d4; c4 += 32) {
        float4 fv = *reinterpret_cast<const float4*>(src + row_src + (size_t)c4 * 4u);
        size_t ho = row_dst + (size_t)c4 * 4u;
        dst[ho + 0] = (_Float16)(fv.x * scale); dst[ho + 1] = (_Float16)(fv.y * scale);
        dst[ho + 2] = (_Float16)(fv.z * scale); dst[ho + 3] = (_Float16)(fv.w * scale);
    }
}

template <int DH>
__global__ __launch_bounds__(256) void rad_flux_bidir_attn_wmma_h16_t(
    const _Float16* __restrict__ qh, const _Float16* __restrict__ kh, const _Float16* __restrict__ vh_t,
    float* __restrict__ out, int q_len, int q_pad, int kv_len, int kv_pad, int n_head, int is_causal)
{
    constexpr int DB = DH >> 4;
    constexpr int D8 = DH >> 3;
    int h = blockIdx.x, q_blk = blockIdx.y * 128;
    if (h >= n_head || q_blk >= q_len) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int stride_tok = n_head * DH;
    int q_idx = q_blk + wid * 16 + col;
    bool vq = (q_idx < q_len);
    const _Float16 *qh_h = qh + (size_t)h * q_pad * (size_t)DH;
    const _Float16 *kh_h = kh + (size_t)h * kv_pad * (size_t)DH;
    const _Float16 *vh_h = vh_t + (size_t)h * kv_pad * (size_t)DH;
    wmma_h8_v q_reg[DB];
    if (vq) {
        const uint4* qp = reinterpret_cast<const uint4*>(qh_h + (size_t)q_idx * (size_t)DH);
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            uint4 v8 = qp[db * 2 + half];
            const _Float16* fp = reinterpret_cast<const _Float16*>(&v8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = fp[j];
        }
    } else {
        #pragma unroll
        for (int db = 0; db < DB; ++db) for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
    }
    float m_q = -1e30f, l_q = 0.0f;
    wmma_f8_v o_acc[DB];
    #pragma unroll
    for (int db = 0; db < DB; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    __shared__ _Float16 sm_k[2][32][DH + 8];
    __shared__ _Float16 sm_vt[2][DH][36];
    auto load_kv = [&](int buf, int k_base) {
        #pragma unroll
        for (int it = 0; it < (32 * D8) / 256; ++it) {
            int idx8 = it * 256 + tid;
            int tk = idx8 / D8, d = (idx8 % D8) * 8;
            *reinterpret_cast<uint4*>(&sm_k[buf][tk][d]) =
                *reinterpret_cast<const uint4*>(kh_h + (size_t)(k_base + tk) * (size_t)DH + d);
        }
        #pragma unroll
        for (int it = 0; it < (DH * 4) / 256; ++it) {
            int idx8 = it * 256 + tid;
            int d = idx8 >> 2, t8 = (idx8 & 3) << 3;
            *reinterpret_cast<uint4*>(&sm_vt[buf][d][t8]) =
                *reinterpret_cast<const uint4*>(vh_h + (size_t)k_base * (size_t)DH + (size_t)d * 32u + t8);
        }
    };
    int k_lim = is_causal ? min(kv_len, q_blk + 128) : kv_len;
    int n_tiles = (k_lim + 31) >> 5;
    if (n_tiles > 0) {
        load_kv(0, 0);
        __syncthreads();
    }
    for (int tile = 0; tile < n_tiles; ++tile) {
        int cur = tile & 1, nxt = cur ^ 1;
        int k_base = tile * 32;
        if (tile + 1 < n_tiles) load_kv(nxt, k_base + 32);
        int n_kv_big = min(32, kv_len - k_base);
        wmma_f8_v s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f8_v s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            int dbase = db * 16 + half * 8;
            wmma_h8_v kv0, kv1;
            uint4 k0u = *reinterpret_cast<const uint4*>(&sm_k[cur][col][dbase]);
            uint4 k1u = *reinterpret_cast<const uint4*>(&sm_k[cur][16 + col][dbase]);
            const _Float16* kp0 = reinterpret_cast<const _Float16*>(&k0u);
            const _Float16* kp1 = reinterpret_cast<const _Float16*>(&k1u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) { kv0[j] = kp0[j]; kv1[j] = kp1[j]; }
            s0 = rad_wmma_f32_16x16x16_f16(kv0, q_reg[db], s0);
            s1 = rad_wmma_f32_16x16x16_f16(kv1, q_reg[db], s1);
        }
        float local_max = -1e30f;
        float sc0[8], sc1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk0 = half * 8 + i;
            bool ok0 = vq && (tk0 < n_kv_big) && (!is_causal || (k_base + tk0) <= q_idx);
            sc0[i] = ok0 ? s0[i] : -1e30f;
            local_max = fmaxf(local_max, sc0[i]);
            int tk1 = 16 + half * 8 + i;
            bool ok1 = vq && (tk1 < n_kv_big) && (!is_causal || (k_base + tk1) <= q_idx);
            sc1[i] = ok1 ? s1[i] : -1e30f;
            local_max = fmaxf(local_max, sc1[i]);
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        bool need_rescale = (m_q > -1e29f && m_new > m_q);
        float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
        wmma_h8_v p0_reg, p1_reg;
        float local_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float p0 = (sc0[i] > -1e20f) ? exp2f(sc0[i] - m_new) : 0.0f;
            float p1 = (sc1[i] > -1e20f) ? exp2f(sc1[i] - m_new) : 0.0f;
            p0_reg[i] = (_Float16)p0; p1_reg[i] = (_Float16)p1;
            local_sum += p0 + p1;
        }
        l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
        m_q = m_new;
        if (alpha != 1.0f) {
            #pragma unroll
            for (int db = 0; db < DB; ++db) o_acc[db] *= alpha;
        }
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            int d_row = db * 16 + col;
            wmma_h8_v vt0, vt1;
            uint4 v0u = *reinterpret_cast<const uint4*>(&sm_vt[cur][d_row][half * 8]);
            uint4 v1u = *reinterpret_cast<const uint4*>(&sm_vt[cur][d_row][16 + half * 8]);
            const _Float16* vp0 = reinterpret_cast<const _Float16*>(&v0u);
            const _Float16* vp1 = reinterpret_cast<const _Float16*>(&v1u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) { vt0[j] = vp0[j]; vt1[j] = vp1[j]; }
            o_acc[db] = rad_wmma_f32_16x16x16_f16(vt0, p0_reg, o_acc[db]);
            if (n_kv_big > 16) o_acc[db] = rad_wmma_f32_16x16x16_f16(vt1, p1_reg, o_acc[db]);
        }
        if (tile + 1 < n_tiles) __syncthreads();
    }
    if (vq) {
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
        float* oh = out + (size_t)q_idx * stride_tok + (size_t)h * (size_t)DH;
        #pragma unroll
        for (int db = 0; db < DB; ++db) for (int i = 0; i < 8; ++i) oh[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
    }
}

__global__ __launch_bounds__(256) void rad_flux_bidir_attn_wmma_h16_d256_k(
    const _Float16* __restrict__ qh, const _Float16* __restrict__ kh, const _Float16* __restrict__ vh_t,
    float* __restrict__ out, int q_len, int q_pad, int kv_len, int kv_pad, int n_head, int is_causal)
{
    constexpr int DH = 256;
    constexpr int DB = 16;
    constexpr int D8 = 32;
    int h = blockIdx.x, q_blk = blockIdx.y * 128;
    if (h >= n_head || q_blk >= q_len) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int stride_tok = n_head * DH;
    int q_idx = q_blk + wid * 16 + col;
    bool vq = (q_idx < q_len);
    const _Float16 *qh_h = qh + (size_t)h * q_pad * (size_t)DH;
    const _Float16 *kh_h = kh + (size_t)h * kv_pad * (size_t)DH;
    const _Float16 *vh_h = vh_t + (size_t)h * kv_pad * (size_t)DH;
    wmma_h8_v q_reg[DB];
    if (vq) {
        const uint4* qp = reinterpret_cast<const uint4*>(qh_h + (size_t)q_idx * (size_t)DH);
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            uint4 v8 = qp[db * 2 + half];
            const _Float16* fp = reinterpret_cast<const _Float16*>(&v8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = fp[j];
        }
    } else {
        #pragma unroll
        for (int db = 0; db < DB; ++db) for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
    }
    float m_q = -1e30f, l_q = 0.0f;
    wmma_f8_v o_acc[DB];
    #pragma unroll
    for (int db = 0; db < DB; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    __shared__ _Float16 sm_k[32][DH + 8];
    __shared__ _Float16 sm_vt[DH][36];
    int k_lim = is_causal ? min(kv_len, q_blk + 128) : kv_len;
    int n_tiles = (k_lim + 31) >> 5;
    for (int tile = 0; tile < n_tiles; ++tile) {
        int k_base = tile * 32;
        #pragma unroll
        for (int it = 0; it < (32 * D8) / 256; ++it) {
            int idx8 = it * 256 + tid;
            int tk = idx8 / D8, d = (idx8 % D8) * 8;
            *reinterpret_cast<uint4*>(&sm_k[tk][d]) =
                *reinterpret_cast<const uint4*>(kh_h + (size_t)(k_base + tk) * (size_t)DH + d);
        }
        #pragma unroll
        for (int it = 0; it < (DH * 4) / 256; ++it) {
            int idx8 = it * 256 + tid;
            int d = idx8 >> 2, t8 = (idx8 & 3) << 3;
            *reinterpret_cast<uint4*>(&sm_vt[d][t8]) =
                *reinterpret_cast<const uint4*>(vh_h + (size_t)k_base * (size_t)DH + (size_t)d * 32u + t8);
        }
        __syncthreads();
        int n_kv_big = min(32, kv_len - k_base);
        wmma_f8_v s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wmma_f8_v s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            int dbase = db * 16 + half * 8;
            wmma_h8_v kv0, kv1;
            uint4 k0u = *reinterpret_cast<const uint4*>(&sm_k[col][dbase]);
            uint4 k1u = *reinterpret_cast<const uint4*>(&sm_k[16 + col][dbase]);
            const _Float16* kp0 = reinterpret_cast<const _Float16*>(&k0u);
            const _Float16* kp1 = reinterpret_cast<const _Float16*>(&k1u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) { kv0[j] = kp0[j]; kv1[j] = kp1[j]; }
            s0 = rad_wmma_f32_16x16x16_f16(kv0, q_reg[db], s0);
            s1 = rad_wmma_f32_16x16x16_f16(kv1, q_reg[db], s1);
        }
        float local_max = -1e30f;
        float sc0[8], sc1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tk0 = half * 8 + i;
            bool ok0 = vq && (tk0 < n_kv_big) && (!is_causal || (k_base + tk0) <= q_idx);
            sc0[i] = ok0 ? s0[i] : -1e30f;
            local_max = fmaxf(local_max, sc0[i]);
            int tk1 = 16 + half * 8 + i;
            bool ok1 = vq && (tk1 < n_kv_big) && (!is_causal || (k_base + tk1) <= q_idx);
            sc1[i] = ok1 ? s1[i] : -1e30f;
            local_max = fmaxf(local_max, sc1[i]);
        }
        float tile_max = fmaxf(local_max, __shfl_xor(local_max, 16, 32));
        float m_new = fmaxf(m_q, tile_max);
        bool need_rescale = (m_q > -1e29f && m_new > m_q);
        float alpha = (m_q > -1e29f) ? (need_rescale ? exp2f(m_q - m_new) : 1.0f) : 0.0f;
        wmma_h8_v p0_reg, p1_reg;
        float local_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float p0 = (sc0[i] > -1e20f) ? exp2f(sc0[i] - m_new) : 0.0f;
            float p1 = (sc1[i] > -1e20f) ? exp2f(sc1[i] - m_new) : 0.0f;
            p0_reg[i] = (_Float16)p0; p1_reg[i] = (_Float16)p1;
            local_sum += p0 + p1;
        }
        l_q = l_q * alpha + local_sum + __shfl_xor(local_sum, 16, 32);
        m_q = m_new;
        if (alpha != 1.0f) {
            #pragma unroll
            for (int db = 0; db < DB; ++db) o_acc[db] *= alpha;
        }
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            int d_row = db * 16 + col;
            wmma_h8_v vt0, vt1;
            uint4 v0u = *reinterpret_cast<const uint4*>(&sm_vt[d_row][half * 8]);
            uint4 v1u = *reinterpret_cast<const uint4*>(&sm_vt[d_row][16 + half * 8]);
            const _Float16* vp0 = reinterpret_cast<const _Float16*>(&v0u);
            const _Float16* vp1 = reinterpret_cast<const _Float16*>(&v1u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) { vt0[j] = vp0[j]; vt1[j] = vp1[j]; }
            o_acc[db] = rad_wmma_f32_16x16x16_f16(vt0, p0_reg, o_acc[db]);
            if (n_kv_big > 16) o_acc[db] = rad_wmma_f32_16x16x16_f16(vt1, p1_reg, o_acc[db]);
        }
        if (tile + 1 < n_tiles) __syncthreads();
    }
    if (vq) {
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
        float* oh = out + (size_t)q_idx * stride_tok + (size_t)h * (size_t)DH;
        #pragma unroll
        for (int db = 0; db < DB; ++db) for (int i = 0; i < 8; ++i) oh[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
    }
}

extern "C" __global__ void rad_flux_vec_op_k(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n, int op) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float av = a[i];
    if (op == 0) {
        y[i] = av * (1.0f + b[i]);
    } else if (op == 1) {
        float u = 0.7978845608f * (av + 0.044715f * av * av * av);
        y[i] = 0.5f * av * (1.0f + tanhf(u));
    } else {
        y[i] = tanhf(av);
    }
}

extern "C" __global__ void rad_vae_rmsnorm_silu_k(const float* __restrict__ x, const float* __restrict__ gamma, float* __restrict__ y, int c, int hw, int do_silu) {
    if ((hw & 3) == 0) {
        int sp4 = blockIdx.x * blockDim.x + threadIdx.x;
        int hw4 = hw >> 2;
        if (sp4 >= hw4) return;
        float4 sq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* y4 = reinterpret_cast<float4*>(y);
        for (int ch = 0; ch < c; ++ch) {
            float4 v = x4[(size_t)ch * hw4 + sp4];
            sq.x = fmaf(v.x, v.x, sq.x);
            sq.y = fmaf(v.y, v.y, sq.y);
            sq.z = fmaf(v.z, v.z, sq.z);
            sq.w = fmaf(v.w, v.w, sq.w);
        }
        float sc = sqrtf((float)c);
        float4 inv = make_float4(
            sc / fmaxf(sqrtf(sq.x), 1e-12f),
            sc / fmaxf(sqrtf(sq.y), 1e-12f),
            sc / fmaxf(sqrtf(sq.z), 1e-12f),
            sc / fmaxf(sqrtf(sq.w), 1e-12f));
        for (int ch = 0; ch < c; ++ch) {
            size_t off = (size_t)ch * hw4 + sp4;
            float g = gamma[ch];
            float4 v = x4[off];
            float v0 = v.x * inv.x * g;
            float v1 = v.y * inv.y * g;
            float v2 = v.z * inv.z * g;
            float v3 = v.w * inv.w * g;
            if (do_silu) {
                v0 = v0 / (1.0f + expf(-v0));
                v1 = v1 / (1.0f + expf(-v1));
                v2 = v2 / (1.0f + expf(-v2));
                v3 = v3 / (1.0f + expf(-v3));
            }
            y4[off] = make_float4(v0, v1, v2, v3);
        }
        return;
    }
    int sp = blockIdx.x * blockDim.x + threadIdx.x;
    if (sp >= hw) return;
    float sq = 0.0f;
    for (int ch = 0; ch < c; ++ch) {
        float v = x[(size_t)ch * hw + sp];
        sq += v * v;
    }
    float inv = sqrtf((float)c) / fmaxf(sqrtf(sq), 1e-12f);
    for (int ch = 0; ch < c; ++ch) {
        size_t off = (size_t)ch * hw + sp;
        float v = x[off] * inv * gamma[ch];
        if (do_silu) v = v / (1.0f + expf(-v));
        y[off] = v;
    }
}

extern "C" __global__ void rad_vae_dup_up2x_add_k(const float* __restrict__ x, float* __restrict__ y, int c_in, int c_out, int h, int w, int factor_t) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int oc = blockIdx.z;
    int ow = w * 2, oh = h * 2;
    if (ox >= ow || oy >= oh || oc >= c_out) return;
    int ft = factor_t < 0 ? -factor_t : factor_t;
    int dt = factor_t < 0 ? 0 : (ft - 1);
    int repeats = (c_out * ft * 4) / c_in;
    int dy = oy & 1, dx = ox & 1;
    int k = ((oc * ft + dt) * 2 + dy) * 2 + dx;
    int ic = k / repeats;
    y[((size_t)oc * oh + oy) * ow + ox] += x[((size_t)ic * h + (oy >> 1)) * w + (ox >> 1)];
}

static void* g_rocm_fa_qkv = nullptr;
static size_t g_rocm_fa_qkv_cap = 0;
static const void* g_rocm_fa_qk_tag = nullptr;
static int g_rocm_fa_seq = 0;
static int g_rocm_fa_heads = 0;
static int g_rocm_fa_dh = 0;

extern "C" {

int rad_flux_adaln_mod(hipStream_t s, const float* x, const float* mod_vec, float* y, int dim, int seq_len, float eps, int mode) {
    rad_flux_adaln_mod_k<<<dim3(seq_len), dim3(256), 0, s>>>(x, mod_vec, y, dim, seq_len, eps, mode);
    return 0;
}
int rad_flux_gated_res_add(hipStream_t s, float* x, const float* a, const float* b_in, const float* gate, int dim, int seq_len) {
    int use_tanh = (dim < 0) ? 1 : 0;
    int d = use_tanh ? -dim : dim;
    int d4 = d >> 2;
    rad_flux_gated_res_add_k<<<dim3((d4 + 255) / 256, seq_len), dim3(256), 0, s>>>(x, a, b_in, gate, d, seq_len, use_tanh);
    return 0;
}
extern "C" void rad_rocm_set_flux_mode(int v);
extern "C" int rad_rocm_flux_swiglu_try(hipStream_t s, const float* x, float* out_f32, void* out_q8, int inner_dim, int seq_len, int write_q8);
extern "C" int rad_rocm_flux_qk_norm_rope_sage(hipStream_t s, float* q, float* k, const float* norm_q, const float* norm_k, const float* cos_tbl, const float* sin_tbl, int seq_len, int n_head, int dh, float eps);
extern "C" int rad_rocm_flux_bidir_attn_sage(hipStream_t s, const float* q, const float* k, const _Float16* vh_t, float* out, int seq_len, int seq_pad, int n_head, int dh);
extern "C" void rad_rocm_flux_sage_invalidate();
int rad_flux_qk_norm_rope(hipStream_t s, float* q, float* k, const float* norm_q, const float* norm_k, const float* cos_tbl, const float* sin_tbl, int seq_len, int n_head, int dh, float eps) {
    rad_rocm_set_flux_mode(1);
    if (norm_q == nullptr) {
        rad_rocm_flux_sage_invalidate();
        g_rocm_fa_qk_tag = nullptr;
        rad_flux_qk_norm_rope_k<<<dim3(n_head, seq_len), dim3(32), 0, s>>>(q, k, norm_q, norm_k, cos_tbl, sin_tbl, seq_len, n_head, dh, eps);
        return 0;
    }
    bool force_inplace = (eps < 0.0f);
    if (force_inplace) eps = -eps;
    if (!force_inplace && rad_rocm_flux_qk_norm_rope_sage(s, q, k, norm_q, norm_k, cos_tbl, sin_tbl, seq_len, n_head, dh, eps)) {
        g_rocm_fa_qk_tag = nullptr;
        return 0;
    }
    rad_rocm_flux_sage_invalidate();
    if (!force_inplace && (dh == 128 || dh == 64)) {
        int seq_pad = (seq_len + 31) & ~31;
        size_t one = (size_t)n_head * (size_t)seq_pad * (size_t)dh * sizeof(_Float16);
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_rocm_buf(g_rocm_fa_qkv, g_rocm_fa_qkv_cap, one * 3u));
        rad_flux_qk_norm_rope_to_h16_rocm_k<<<dim3(n_head, seq_pad), dim3(32), 0, s>>>(
            q, k, norm_q, norm_k, cos_tbl, sin_tbl, reinterpret_cast<_Float16*>(base), reinterpret_cast<_Float16*>(base + one), seq_len, seq_pad, n_head, dh, eps);
        g_rocm_fa_qk_tag = q; g_rocm_fa_seq = seq_len; g_rocm_fa_heads = n_head; g_rocm_fa_dh = dh;
        return 0;
    }
    g_rocm_fa_qk_tag = nullptr;
    rad_flux_qk_norm_rope_k<<<dim3(n_head, seq_len), dim3(32), 0, s>>>(q, k, norm_q, norm_k, cos_tbl, sin_tbl, seq_len, n_head, dh, eps);
    return 0;
}
int rad_flux_bidir_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int seq_len, int n_head, int dh) {
    if (dh == 256 || dh == 128 || dh == 64) {
        int seq_pad = (seq_len + 31) & ~31;
        size_t one = (size_t)n_head * (size_t)seq_pad * (size_t)dh * sizeof(_Float16);
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_rocm_buf(g_rocm_fa_qkv, g_rocm_fa_qkv_cap, one * 3u));
        _Float16* qh = reinterpret_cast<_Float16*>(base);
        _Float16* kh = reinterpret_cast<_Float16*>(base + one);
        _Float16* vh = reinterpret_cast<_Float16*>(base + one * 2u);
        rad_flux_v_to_h16_t32_rocm_k<<<dim3(seq_pad >> 5, n_head), dim3(256), 0, s>>>(v, vh, seq_len, seq_pad, n_head, dh);
        if (dh != 256 && rad_rocm_flux_bidir_attn_sage(s, q, k, vh, out, seq_len, seq_pad, n_head, dh)) {
            g_rocm_fa_qk_tag = nullptr;
            return 0;
        }
        bool qk_ready = (dh != 256 && g_rocm_fa_qk_tag == q && g_rocm_fa_seq == seq_len && g_rocm_fa_heads == n_head && g_rocm_fa_dh == dh);
        g_rocm_fa_qk_tag = nullptr;
        if (!qk_ready) {
            rad_flux_qkv_to_h16_rocm_k<<<dim3(seq_pad, n_head, 2), dim3(32), 0, s>>>(q, k, v, qh, kh, vh, seq_len, seq_pad, n_head, dh);
        }
        if (dh == 256) rad_flux_bidir_attn_wmma_h16_d256_k<<<dim3(n_head, (seq_len + 127) / 128), dim3(256), 0, s>>>(qh, kh, vh, out, seq_len, seq_pad, seq_len, seq_pad, n_head, 0);
        else if (dh == 128) rad_flux_bidir_attn_wmma_h16_t<128><<<dim3(n_head, (seq_len + 127) / 128), dim3(256), 0, s>>>(qh, kh, vh, out, seq_len, seq_pad, seq_len, seq_pad, n_head, 0);
        else rad_flux_bidir_attn_wmma_h16_t<64><<<dim3(n_head, (seq_len + 127) / 128), dim3(256), 0, s>>>(qh, kh, vh, out, seq_len, seq_pad, seq_len, seq_pad, n_head, 0);
        return 0;
    }
    rad_rocm_flux_sage_invalidate();
    g_rocm_fa_qk_tag = nullptr;
    rad_flux_bidir_attn_scalar_k<<<dim3(n_head, seq_len), dim3(128), 0, s>>>(q, k, v, out, seq_len, n_head, dh);
    return 0;
}
int rad_flux_cross_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int q_len, int kv_len, int n_head, int dh, int is_causal) {
    g_rocm_fa_qk_tag = nullptr;
    if (dh == 256 || dh == 128 || dh == 64) {
        int q_pad = (q_len + 31) & ~31;
        int kv_pad = (kv_len + 31) & ~31;
        size_t q_bytes = (size_t)n_head * (size_t)q_pad * (size_t)dh * sizeof(_Float16);
        size_t kv_bytes = (size_t)n_head * (size_t)kv_pad * (size_t)dh * sizeof(_Float16);
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_rocm_buf(g_rocm_fa_qkv, g_rocm_fa_qkv_cap, q_bytes + kv_bytes * 2u));
        _Float16* qh = reinterpret_cast<_Float16*>(base);
        _Float16* kh = reinterpret_cast<_Float16*>(base + q_bytes);
        _Float16* vh = reinterpret_cast<_Float16*>(base + q_bytes + kv_bytes);
        float qsc = (1.0f / sqrtf((float)dh)) * LOG2E;
        rad_flux_mat_to_h16_rocm_k<<<dim3(q_pad, n_head), dim3(32), 0, s>>>(q, qh, q_len, q_pad, n_head, dh, qsc);
        rad_flux_mat_to_h16_rocm_k<<<dim3(kv_pad, n_head), dim3(32), 0, s>>>(k, kh, kv_len, kv_pad, n_head, dh, 1.0f);
        rad_flux_v_to_h16_t32_rocm_k<<<dim3(kv_pad >> 5, n_head), dim3(256), 0, s>>>(v, vh, kv_len, kv_pad, n_head, dh);
        if (dh == 256) rad_flux_bidir_attn_wmma_h16_d256_k<<<dim3(n_head, (q_len + 127) / 128), dim3(256), 0, s>>>(qh, kh, vh, out, q_len, q_pad, kv_len, kv_pad, n_head, is_causal);
        else if (dh == 128) rad_flux_bidir_attn_wmma_h16_t<128><<<dim3(n_head, (q_len + 127) / 128), dim3(256), 0, s>>>(qh, kh, vh, out, q_len, q_pad, kv_len, kv_pad, n_head, is_causal);
        else rad_flux_bidir_attn_wmma_h16_t<64><<<dim3(n_head, (q_len + 127) / 128), dim3(256), 0, s>>>(qh, kh, vh, out, q_len, q_pad, kv_len, kv_pad, n_head, is_causal);
        return 0;
    }
    return -1;
}
int rad_flux_vec_op(hipStream_t s, const float* a, const float* b, float* y, int n, int op) {
    rad_flux_vec_op_k<<<dim3((n + 255) / 256), dim3(256), 0, s>>>(a, b, y, n, op);
    return 0;
}
extern "C" void rad_rocm_vae_invalidate_amax(const void* ptr);
int rad_vae_rmsnorm_silu(hipStream_t s, const float* x, const float* gamma, float* y, int c, int h, int w_sp, int do_silu) {
    rad_rocm_vae_invalidate_amax(y);
    int hw = h * w_sp;
    int n_thr = ((hw & 3) == 0) ? (hw >> 2) : hw;
    rad_vae_rmsnorm_silu_k<<<dim3((n_thr + 255) / 256), dim3(256), 0, s>>>(x, gamma, y, c, hw, do_silu);
    return 0;
}
int rad_vae_dup_up2x_add(hipStream_t s, const float* x, float* y, int c_in, int c_out, int h, int w_sp, int factor_t) {
    rad_rocm_vae_invalidate_amax(y);
    rad_vae_dup_up2x_add_k<<<dim3((w_sp * 2 + 15) / 16, (h * 2 + 15) / 16, c_out), dim3(16, 16), 0, s>>>(x, y, c_in, c_out, h, w_sp, factor_t);
    return 0;
}
extern "C" void rad_rocm_invalidate_xi8(const void* xq);
extern "C" int rad_rocm_vae_conv2d_w8a8(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad);
extern "C" int rad_rocm_vae_conv2d_w8a8_ex(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad, int force_w8);
extern "C" int rad_rocm_vae_gn_apply_amax_try(hipStream_t s, const float* x, const float* w, const float* b, const float2* stats, float* y, int c, int hw, int groups, float eps, int do_silu);
extern "C" void rad_rocm_vae_invalidate_amax(const void* ptr);

int rad_flux_swiglu_split(hipStream_t s, const float* x, float* out_f32, void* out_q8, int inner_dim, int seq_len, int write_q8) {
    if (rad_rocm_flux_swiglu_try(s, x, out_f32, out_q8, inner_dim, seq_len, write_q8)) return 0;
    if (write_q8 != 0) rad_rocm_invalidate_xi8(out_q8);
    int nblk = inner_dim >> 5;
    rad_flux_swiglu_split_k<<<dim3((nblk + 3) / 4, seq_len), dim3(128), 0, s>>>(x, out_f32, reinterpret_cast<q8_1_blk_flux*>(out_q8), inner_dim, seq_len, write_q8);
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
    int hw = h * w_sp;
    if ((hw & 3) == 0 && groups > 0 && (c % groups) == 0 && hw >= 256) {
        int chunks = 16;
        float2* partial = reinterpret_cast<float2*>(grow_rocm_buf(g_rocm_gn_part, g_rocm_gn_part_cap, (size_t)groups * chunks * sizeof(float2)));
        float2* stats = reinterpret_cast<float2*>(grow_rocm_buf(g_rocm_gn_stat, g_rocm_gn_stat_cap, (size_t)groups * sizeof(float2)));
        rad_vae_gn_stats_p1_k<<<dim3(chunks, groups), dim3(256), 0, s>>>(x, partial, c, hw, groups, chunks);
        rad_vae_gn_stats_reduce_k<<<dim3(groups), dim3(32), 0, s>>>(partial, stats, c, hw, groups, chunks);
        if (rad_rocm_vae_gn_apply_amax_try(s, x, w, b, stats, y, c, hw, groups, eps, do_silu)) return 0;
        rad_rocm_vae_invalidate_amax(y);
        rad_vae_gn_apply_p2_k<<<dim3(((hw >> 2) + 15) / 16, (c + 15) / 16), dim3(16, 16), 0, s>>>(x, w, b, stats, y, c, hw, groups, eps, do_silu);
        return 0;
    }
    rad_rocm_vae_invalidate_amax(y);
    rad_vae_groupnorm_silu_k<<<dim3(groups), dim3(256), 0, s>>>(x, w, b, y, c, h, w_sp, groups, eps, do_silu);
    return 0;
}
__global__ void rocm_vae_conv3x3_small_cout_k(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias,
    float* __restrict__ y, int cin, int cout, int h, int wp)
{
    int tx = threadIdx.x, ty = threadIdx.y;
    int ox = blockIdx.x * 16 + tx;
    int oy = blockIdx.y * 16 + ty;
    int tid = ty * 16 + tx;
    __shared__ float sm_x[18][18];
    float acc[8];
#pragma unroll
    for (int o = 0; o < 8; ++o) acc[o] = (bias && o < cout) ? bias[o] : 0.0f;
    size_t hw = (size_t)h * (size_t)wp;
    int bx0 = blockIdx.x * 16 - 1;
    int by0 = blockIdx.y * 16 - 1;
    for (int ci = 0; ci < cin; ++ci) {
        const float* xc = x + (size_t)ci * hw;
        for (int idx = tid; idx < 324; idx += 256) {
            int sy = idx / 18;
            int sx = idx - sy * 18;
            int iy = by0 + sy;
            int ix = bx0 + sx;
            sm_x[sy][sx] = (iy >= 0 && iy < h && ix >= 0 && ix < wp) ? xc[(size_t)iy * wp + ix] : 0.0f;
        }
        __syncthreads();
        if (ox < wp && oy < h) {
            float p00 = sm_x[ty][tx], p01 = sm_x[ty][tx + 1], p02 = sm_x[ty][tx + 2];
            float p10 = sm_x[ty + 1][tx], p11 = sm_x[ty + 1][tx + 1], p12 = sm_x[ty + 1][tx + 2];
            float p20 = sm_x[ty + 2][tx], p21 = sm_x[ty + 2][tx + 1], p22 = sm_x[ty + 2][tx + 2];
            for (int o = 0; o < cout; ++o) {
                const float* wo = w + ((size_t)o * cin + ci) * 9u;
                float s = acc[o];
                s = fmaf(p00, wo[0], s); s = fmaf(p01, wo[1], s); s = fmaf(p02, wo[2], s);
                s = fmaf(p10, wo[3], s); s = fmaf(p11, wo[4], s); s = fmaf(p12, wo[5], s);
                s = fmaf(p20, wo[6], s); s = fmaf(p21, wo[7], s); s = fmaf(p22, wo[8], s);
                acc[o] = s;
            }
        }
        __syncthreads();
    }
    if (ox < wp && oy < h) {
        size_t pos = (size_t)oy * wp + ox;
        for (int o = 0; o < cout; ++o) y[(size_t)o * hw + pos] = acc[o];
    }
}

int rad_vae_conv2d(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    rad_rocm_set_flux_mode(0);
    if (cout >= 1 && cout <= 8 && kh == 3 && kw == 3 && stride == 1 && pad == 1 && hin == hout && win == wout) {
        rad_rocm_vae_invalidate_amax(y);
        rocm_vae_conv3x3_small_cout_k<<<dim3((wout + 15) / 16, (hout + 15) / 16), dim3(16, 16), 0, s>>>(x, weight, bias, y, cin, cout, hout, wout);
        return 0;
    }
    if (rad_rocm_vae_conv2d_w8a8(s, x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad)) return 0;
    rad_rocm_vae_invalidate_amax(y);
    if (cout >= 1 && (hout * wout) >= 64) {
        int k_raw = cin * kh * kw;
        int k_pad = (k_raw + 31) & ~31;
        _Float16* wh = get_rocm_vae_wf16(s, weight, cout, k_raw, k_pad);
        int max_rows = 65536 / (wout > 0 ? wout : 1);
        if (max_rows < 1) max_rows = 1;
        if (max_rows > hout) max_rows = hout;
        size_t max_pix = (size_t)max_rows * wout;
        _Float16* xh = reinterpret_cast<_Float16*>(grow_rocm_buf(g_rocm_im2col, g_rocm_im2col_cap, max_pix * k_pad * sizeof(_Float16)));
        if (wh && xh) {
            for (int y0 = 0; y0 < hout; y0 += max_rows) {
                int sh = hout - y0;
                if (sh > max_rows) sh = max_rows;
                int spix = sh * wout;
                rad_vae_im2col_f16_k<<<dim3((spix + 15) / 16, (k_pad + 15) / 16), dim3(16, 16), 0, s>>>(
                    x, xh, cin, hin, win, hout, wout, kh, kw, stride, pad, y0, sh, k_raw, k_pad);
                rad_vae_wmma_gemm_f16_k<<<dim3((spix + 63) / 64, (cout + 63) / 64), dim3(128), 0, s>>>(
                    wh, xh, bias ? bias : y, y, cout, k_pad, spix, hout, wout, y0, bias != nullptr ? 1 : 0);
            }
            return 0;
        }
    }
    rad_vae_conv2d_k<<<dim3((wout + 15) / 16, (hout + 15) / 16, cout), dim3(16, 16), 0, s>>>(x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad);
    return 0;
}
int rad_vae_upsample2x(hipStream_t s, const float* x, float* y, int c, int h, int w) {
    rad_rocm_vae_invalidate_amax(y);
    rad_vae_upsample2x_k<<<dim3((w * 2 + 15) / 16, (h * 2 + 15) / 16, c), dim3(16, 16), 0, s>>>(x, y, c, h, w);
    return 0;
}
int rad_vae_mid_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int c, int hw) {
    if ((c & 127) == 0 && hw >= 32) {
        size_t one = (size_t)hw * c * sizeof(_Float16);
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_rocm_buf(g_rocm_mid_qkv, g_rocm_mid_qkv_cap, one * 3u));
        _Float16* qh = reinterpret_cast<_Float16*>(base);
        _Float16* kh = reinterpret_cast<_Float16*>(base + one);
        _Float16* vh = reinterpret_cast<_Float16*>(base + one * 2u);
        rad_vae_chw_to_hwc_f16_k<<<dim3((hw + 15) / 16, (c + 15) / 16), dim3(16, 16), 0, s>>>(q, k, v, qh, kh, vh, c, hw);
        rad_vae_mid_attn_wmma_k<<<dim3(c / 128, (hw + 63) / 64), dim3(128), 0, s>>>(qh, kh, vh, out, c, hw);
        return 0;
    }
    rad_vae_mid_attn_k<<<dim3(hw), dim3(256), 0, s>>>(q, k, v, out, c, hw);
    return 0;
}
int rad_vae_bn_unpatchify(hipStream_t s, const float* latents_seq, const float* bn_mean, const float* bn_var, float* out, int c_lat, int lh, int lw, float eps) {
    rad_vae_bn_unpatchify_k<<<dim3((lw * 2 + 15) / 16, (lh * 2 + 15) / 16, c_lat), dim3(16, 16), 0, s>>>(latents_seq, bn_mean, bn_var, out, c_lat, lh, lw, eps);
    return 0;
}
extern "C" __global__ void rad_ace_snake_beta_2d_k(
    const float* __restrict__ x, const float* __restrict__ alpha, const float* __restrict__ inv_beta,
    float* __restrict__ y, int rows, int f_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)rows * (size_t)f_dim;
    if (idx >= tot) return;
    int fi = (int)(idx % (size_t)f_dim);
    float v = x[idx];
    float s = __sinf(v * alpha[fi]);
    y[idx] = fmaf(s * s, inv_beta[fi], v);
}

extern "C" __global__ void rad_ace_phase_upsample_add_k(
    const float* __restrict__ h_up, const float* __restrict__ sc, const float* __restrict__ bias,
    float* __restrict__ out, int cout, int t, int f, int t_up, int f_up, int st, int sf)
{
    int t_out = t * st;
    int f_out = f * sf;
    size_t hw_out = (size_t)t_out * (size_t)f_out;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)cout * hw_out;
    if (idx >= tot) return;
    int co = (int)(idx / hw_out);
    size_t rem = idx - (size_t)co * hw_out;
    int yo = (int)(rem / (size_t)f_out);
    int xo = (int)(rem - (size_t)yo * (size_t)f_out);
    int off_t = (st > 1) ? (st >> 1) : 0;
    int off_f = (sf > 1) ? (sf >> 1) : 0;
    int yt_full = yo + off_t;
    int xf_full = xo + off_f;
    int ti = yt_full / st;
    int slot_t = yt_full - ti * st;
    int fi = xf_full / sf;
    int slot_f = xf_full - fi * sf;
    int ch_src = (co * st + slot_t) * sf + slot_f;
    size_t hw_up = (size_t)t_up * (size_t)f_up;
    size_t hw_sc = (size_t)t * (size_t)f;
    float v_up = h_up[(size_t)ch_src * hw_up + (size_t)ti * (size_t)f_up + (size_t)fi];
    float v_sc = sc[(size_t)co * hw_sc + (size_t)(yo / st) * (size_t)f + (size_t)(xo / sf)];
    out[idx] = v_up + v_sc + bias[co];
}

extern "C" __global__ void rad_ace_kv_repeat_k(
    const float* __restrict__ src, float* __restrict__ dst,
    int seq, int n_heads, int n_kv_heads, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t q_dim = (size_t)n_heads * (size_t)head_dim;
    size_t tot = (size_t)seq * q_dim;
    if (idx >= tot) return;
    int t = (int)(idx / q_dim);
    int rem = (int)(idx - (size_t)t * q_dim);
    int h = rem / head_dim;
    int d = rem - h * head_dim;
    int rep = n_heads / n_kv_heads;
    int kh = h / rep;
    dst[idx] = src[((size_t)t * (size_t)n_kv_heads + (size_t)kh) * (size_t)head_dim + (size_t)d];
}

extern "C" __global__ void rad_ace_reverse_rows_k(
    const float* __restrict__ src, float* __restrict__ dst, int seq, int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)seq * (size_t)dim;
    if (idx >= tot) return;
    int r = (int)(idx / (size_t)dim);
    int c = (int)(idx - (size_t)r * (size_t)dim);
    dst[idx] = src[(size_t)(seq - 1 - r) * (size_t)dim + (size_t)c];
}

extern "C" __global__ void rad_ace_orthoinj_k(
    float* __restrict__ x, float* __restrict__ write,
    const float* __restrict__ init_state, const float* __restrict__ scale,
    const float* __restrict__ decay, const int* __restrict__ d_pos,
    int rows, int h, int max_init_rows, float ortho_eps, int use_ortho, int use_init_state)
{
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    int tid = (int)threadIdx.x;
    int p = 0;
    if (use_init_state != 0) {
        p = d_pos[r];
        if (p < 0) p = 0;
        if (p >= max_init_rows) p = max_init_rows - 1;
    }
    size_t row_off = (size_t)r * (size_t)h;
    size_t st_off = (size_t)p * (size_t)h;
    float va = 0.0f;
    float aa = 0.0f;
    for (int i = tid; i < h; i += 256) {
        float w = write[row_off + i];
        if (use_init_state != 0) {
            w *= scale[i];
            write[row_off + i] = w;
        }
        float st = (use_init_state != 0) ? init_state[st_off + i] : x[row_off + i];
        float ret = st * decay[i];
        va = fmaf(ret, w, va);
        aa = fmaf(w, w, aa);
    }
    __shared__ float sm_va[256];
    __shared__ float sm_aa[256];
    sm_va[tid] = va;
    sm_aa[tid] = aa;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            sm_va[tid] += sm_va[tid + off];
            sm_aa[tid] += sm_aa[tid + off];
        }
        __syncthreads();
    }
    float coeff = (use_ortho != 0) ? (sm_va[0] / (sm_aa[0] + ortho_eps)) : 0.0f;
    for (int i = tid; i < h; i += 256) {
        float w = write[row_off + i];
        float st = (use_init_state != 0) ? init_state[st_off + i] : x[row_off + i];
        x[row_off + i] = fmaf(-coeff, w, st * decay[i]) + w;
    }
}

extern "C" __global__ void rad_ace_refiner_sdpa_add_k(
    float* __restrict__ dst_proj, const float* __restrict__ q_buf,
    const float* __restrict__ rf_key, const float* __restrict__ rf_val,
    int audio_start, int audio_len, int seq, int q_stride,
    int n_heads, int head_dim, int n_keys, float scale, int reverse)
{
    int hi = (int)blockIdx.x;
    int ai = (int)blockIdx.y;
    if (hi >= n_heads || ai >= audio_len) return;
    int tid = (int)threadIdx.x;
    int pos = audio_start + ai;
    int src_t = (reverse != 0) ? (seq - 1 - pos) : pos;
    int h_dim = n_heads * head_dim;
    int q_off = hi * head_dim;
    float qv = (tid < head_dim) ? q_buf[(size_t)src_t * (size_t)q_stride + (size_t)(q_off + tid)] : 0.0f;
    float inv_sqrt = rsqrtf((float)head_dim);
    int nk = (n_keys < 64) ? n_keys : 64;
    __shared__ float sm_red[256];
    __shared__ float sm_prob[64];
    for (int ki = 0; ki < nk; ++ki) {
        float kv = (tid < head_dim) ? rf_key[(size_t)ki * (size_t)h_dim + (size_t)(q_off + tid)] : 0.0f;
        sm_red[tid] = qv * kv;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) sm_red[tid] += sm_red[tid + off];
            __syncthreads();
        }
        if (tid == 0) sm_prob[ki] = sm_red[0] * inv_sqrt;
        __syncthreads();
    }
    if (tid == 0) {
        float mx = -1e30f;
        for (int ki = 0; ki < nk; ++ki) mx = fmaxf(mx, sm_prob[ki]);
        float denom = 0.0f;
        for (int ki = 0; ki < nk; ++ki) {
            float e = expf(sm_prob[ki] - mx);
            sm_prob[ki] = e;
            denom += e;
        }
        float inv_d = 1.0f / fmaxf(denom, 1e-12f);
        for (int ki = 0; ki < nk; ++ki) sm_prob[ki] *= inv_d;
    }
    __syncthreads();
    if (tid < head_dim) {
        float acc = 0.0f;
        for (int ki = 0; ki < nk; ++ki) {
            acc = fmaf(sm_prob[ki], rf_val[(size_t)ki * (size_t)h_dim + (size_t)(q_off + tid)], acc);
        }
        dst_proj[(size_t)pos * (size_t)h_dim + (size_t)(q_off + tid)] += scale * acc;
    }
}

extern "C" __global__ void rad_ace_conv2d_small_cout_k(
    const float* __restrict__ x, const float* __restrict__ weight, const float* __restrict__ bias,
    float* __restrict__ y, int cin, int cout, int hin, int win, int kh, int kw, int pad)
{
    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int ox0 = (int)blockIdx.x * 16;
    int oy0 = (int)blockIdx.y * 16;
    int ox = ox0 + tx;
    int oy = oy0 + ty;
    int th = 16 + kh - 1;
    int tw = 16 + kw - 1;
    __shared__ float sm_x[22 * 22];
    float acc[8];
    for (int oc = 0; oc < cout; ++oc) acc[oc] = bias ? bias[oc] : 0.0f;
    size_t hw = (size_t)hin * (size_t)win;
    int ksz = kh * kw;
    int t_tot = th * tw;
    int tid = ty * 16 + tx;
    for (int ic = 0; ic < cin; ++ic) {
        size_t xc = (size_t)ic * hw;
        for (int idx = tid; idx < t_tot; idx += 256) {
            int sy = idx / tw;
            int sx = idx - sy * tw;
            int iy = oy0 - pad + sy;
            int ix = ox0 - pad + sx;
            sm_x[idx] = (iy >= 0 && iy < hin && ix >= 0 && ix < win) ? x[xc + (size_t)iy * (size_t)win + (size_t)ix] : 0.0f;
        }
        __syncthreads();
        if (ox < win && oy < hin) {
            for (int ky = 0; ky < kh; ++ky) {
                int srow = (ty + ky) * tw + tx;
                for (int kx = 0; kx < kw; ++kx) {
                    float xv = sm_x[srow + kx];
                    int kidx = ky * kw + kx;
                    for (int oc = 0; oc < cout; ++oc) {
                        acc[oc] = fmaf(xv, weight[((size_t)oc * (size_t)cin + (size_t)ic) * (size_t)ksz + (size_t)kidx], acc[oc]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (ox < win && oy < hin) {
        for (int oc = 0; oc < cout; ++oc) {
            y[(size_t)oc * hw + (size_t)oy * (size_t)win + (size_t)ox] = acc[oc];
        }
    }
}

extern "C" __global__ void rad_ace_bn_add_transpose_k(
    const float* __restrict__ h2, const float* __restrict__ sc, float* __restrict__ out,
    int t_frames, int c_2d, int f_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tf = (size_t)t_frames * (size_t)f_dim;
    size_t tot = (size_t)c_2d * tf;
    if (idx >= tot) return;
    int ch = (int)(idx / tf);
    size_t rem = idx - (size_t)ch * tf;
    int ti = (int)(rem / (size_t)f_dim);
    int fi = (int)(rem - (size_t)ti * (size_t)f_dim);
    size_t src = ((size_t)ti * (size_t)c_2d + (size_t)ch) * (size_t)f_dim + (size_t)fi;
    out[idx] = h2[src] + sc[src];
}

int rad_vae_patchify_bn(hipStream_t s, const float* latents, const float* bn_mean, const float* bn_var, float* out_seq, int c_lat, int lh, int lw, float eps) {
    rad_vae_patchify_bn_k<<<dim3((lw * 2 + 15) / 16, (lh * 2 + 15) / 16, c_lat), dim3(16, 16), 0, s>>>(latents, bn_mean, bn_var, out_seq, c_lat, lh, lw, eps);
    return 0;
}
int rad_ace_snake_beta_2d(hipStream_t s, const float* x, const float* alpha, const float* inv_beta, float* y, int c, int hw) {
    rad_rocm_vae_invalidate_amax(y);
    size_t tot = (size_t)c * (size_t)hw;
    if (tot > 0) {
        rad_ace_snake_beta_2d_k<<<dim3((unsigned int)((tot + 255u) / 256u)), dim3(256), 0, s>>>(x, alpha, inv_beta, y, c, hw);
    }
    return 0;
}
int rad_ace_phase_upsample_add(hipStream_t s, const float* h_up, const float* sc, const float* bias, float* out, int cout, int t, int f, int t_up, int f_up, int st, int sf) {
    rad_rocm_vae_invalidate_amax(out);
    size_t tot = (size_t)cout * (size_t)(t * st) * (size_t)(f * sf);
    if (tot > 0) {
        rad_ace_phase_upsample_add_k<<<dim3((unsigned int)((tot + 255u) / 256u)), dim3(256), 0, s>>>(h_up, sc, bias, out, cout, t, f, t_up, f_up, st, sf);
    }
    return 0;
}
int rad_ace_kv_repeat(hipStream_t s, const float* src, float* dst, int seq, int n_heads, int n_kv_heads, int head_dim) {
    size_t tot = (size_t)seq * (size_t)n_heads * (size_t)head_dim;
    if (tot > 0) {
        rad_ace_kv_repeat_k<<<dim3((unsigned int)((tot + 255u) / 256u)), dim3(256), 0, s>>>(src, dst, seq, n_heads, n_kv_heads, head_dim);
    }
    return 0;
}
int rad_ace_reverse_rows(hipStream_t s, const float* src, float* dst, int seq, int dim) {
    size_t tot = (size_t)seq * (size_t)dim;
    if (tot > 0) {
        rad_ace_reverse_rows_k<<<dim3((unsigned int)((tot + 255u) / 256u)), dim3(256), 0, s>>>(src, dst, seq, dim);
    }
    return 0;
}
int rad_ace_orthoinj(hipStream_t s, float* x, float* write, const float* init_state, const float* scale, const float* decay, const int* d_pos, int rows, int h, int max_init_rows, float ortho_eps, int use_ortho, int use_init_state) {
    if (rows > 0 && h > 0) {
        rad_ace_orthoinj_k<<<dim3((unsigned int)rows), dim3(256), 0, s>>>(x, write, init_state, scale, decay, d_pos, rows, h, max_init_rows, ortho_eps, use_ortho, use_init_state);
    }
    return 0;
}
int rad_ace_refiner_sdpa_add(hipStream_t s, float* dst_proj, const float* q_buf, const float* rf_key, const float* rf_val, int audio_start, int audio_len, int seq, int q_stride, int n_heads, int head_dim, int n_keys, float scale, int reverse) {
    if (audio_len > 0 && n_heads > 0 && n_keys > 0) {
        rad_ace_refiner_sdpa_add_k<<<dim3((unsigned int)n_heads, (unsigned int)audio_len), dim3(256), 0, s>>>(dst_proj, q_buf, rf_key, rf_val, audio_start, audio_len, seq, q_stride, n_heads, head_dim, n_keys, scale, reverse);
    }
    return 0;
}
int rad_ace_conv2d_small_cout(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int kh, int kw, int pad) {
    rad_rocm_vae_invalidate_amax(y);
    if (cout > 0 && cout <= 8 && hin > 0 && win > 0 && kh <= 7 && kw <= 7) {
        rad_ace_conv2d_small_cout_k<<<dim3((unsigned int)((win + 15) / 16), (unsigned int)((hin + 15) / 16)), dim3(16, 16), 0, s>>>(x, weight, bias, y, cin, cout, hin, win, kh, kw, pad);
        return 0;
    }
    return rad_vae_conv2d(s, x, weight, bias, y, cin, cout, hin, win, hin, win, kh, kw, 1, pad);
}
int rad_ace_conv2d(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    rad_rocm_set_flux_mode(0);
    static int ace_use_w8 = (getenv("RAD_ACE_W8A8") != nullptr && getenv("RAD_ACE_W8A8")[0] == '1') ? 1 : 0;
    if (ace_use_w8 && rad_rocm_vae_conv2d_w8a8_ex(s, x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad, 1)) return 0;
    return rad_vae_conv2d(s, x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad);
}
int rad_ace_bn_add_transpose(hipStream_t s, const float* h2, const float* sc, float* out, int t_frames, int c_2d, int f_dim) {
    rad_rocm_vae_invalidate_amax(out);
    size_t tot = (size_t)t_frames * (size_t)c_2d * (size_t)f_dim;
    if (tot > 0) {
        rad_ace_bn_add_transpose_k<<<dim3((unsigned int)((tot + 255u) / 256u)), dim3(256), 0, s>>>(h2, sc, out, t_frames, c_2d, f_dim);
    }
    return 0;
}

}


extern "C" void rad_rocm_flux_sage_clear();
extern "C" void rad_rocm_flux_clear_f16_caches() {
    g_rocm_fa_qk_tag = nullptr;
    rad_rocm_flux_sage_clear();
    for (auto& kv : g_rocm_vae_wf16) {
        if (kv.second) (void)hipFree(kv.second);
    }
    g_rocm_vae_wf16.clear();
    if (g_rocm_im2col) { (void)hipFree(g_rocm_im2col); g_rocm_im2col = nullptr; g_rocm_im2col_cap = 0; }
    if (g_rocm_y_hwc) { (void)hipFree(g_rocm_y_hwc); g_rocm_y_hwc = nullptr; g_rocm_y_hwc_cap = 0; }
    if (g_rocm_gn_part) { (void)hipFree(g_rocm_gn_part); g_rocm_gn_part = nullptr; g_rocm_gn_part_cap = 0; }
    if (g_rocm_gn_stat) { (void)hipFree(g_rocm_gn_stat); g_rocm_gn_stat = nullptr; g_rocm_gn_stat_cap = 0; }
    if (g_rocm_mid_qkv) { (void)hipFree(g_rocm_mid_qkv); g_rocm_mid_qkv = nullptr; g_rocm_mid_qkv_cap = 0; }
    if (g_rocm_fa_qkv) { (void)hipFree(g_rocm_fa_qkv); g_rocm_fa_qkv = nullptr; g_rocm_fa_qkv_cap = 0; }
}
