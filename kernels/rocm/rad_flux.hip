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
    __shared__ float sm[8];
    int shift_off = (mode == 0) ? 0 : dim;
    int scale_off = (mode == 0) ? dim : 0;
    if ((dim & 3) == 0 && (dim >> 2) <= 1024) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* sc4 = reinterpret_cast<const float4*>(mod_vec + scale_off);
        const float4* sh4 = reinterpret_cast<const float4*>(mod_vec + shift_off);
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
                float4 sh = sh4[i];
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
        const float4* sh4 = reinterpret_cast<const float4*>(mod_vec + shift_off);
        float4* y4 = reinterpret_cast<float4*>(yr);
        int d4 = dim >> 2;
        for (int i = tid; i < d4; i += 256) {
            float4 v = x4[i];
            float4 sc = sc4[i];
            float4 sh = sh4[i];
            y4[i] = make_float4(
                fmaf((v.x - mean) * inv, 1.0f + sc.x, sh.x),
                fmaf((v.y - mean) * inv, 1.0f + sc.y, sh.y),
                fmaf((v.z - mean) * inv, 1.0f + sc.z, sh.z),
                fmaf((v.w - mean) * inv, 1.0f + sc.w, sh.w));
        }
    } else {
        for (int i = tid; i < dim; i += 256) {
            yr[i] = fmaf((xr[i] - mean) * inv, 1.0f + mod_vec[scale_off + i], mod_vec[shift_off + i]);
        }
    }
}

extern "C" __global__ void rad_flux_gated_res_add_k(
    float* __restrict__ x, const float* __restrict__ a, const float* __restrict__ b_in,
    const float* __restrict__ gate, int dim, int seq_len)
{
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    int d4 = dim >> 2;
    if (i4 < d4 && r < seq_len) {
        size_t idx = (size_t)r * d4 + i4;
        float4 xv = reinterpret_cast<float4*>(x)[idx];
        float4 av = reinterpret_cast<const float4*>(a)[idx];
        float4 bv = reinterpret_cast<const float4*>(b_in)[idx];
        float4 gv = reinterpret_cast<const float4*>(gate)[i4];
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
    const float* ct = cos_tbl + (size_t)t * dh;
    const float* st = sin_tbl + (size_t)t * dh;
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

extern "C" __global__ void rad_flux_bidir_attn_wmma_k(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, int seq_len, int n_head, int dh)
{
    int h = blockIdx.x;
    int q_blk = blockIdx.y * 64;
    if (h >= n_head || q_blk >= seq_len) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int stride_tok = n_head * dh;
    int q_idx = q_blk + wid * 16 + col;
    bool vq = (q_idx < seq_len);

    float q_scale = rsqrtf((float)dh) * LOG2E;
    wmma_h8_v q_reg[8];
    if (vq) {
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)q_idx * stride_tok + (size_t)h * dh);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d4 = (db * 16 + half * 8) >> 2;
            float4 qv0 = qh4[d4];
            float4 qv1 = qh4[d4 + 1];
            q_reg[db][0] = (_Float16)(qv0.x * q_scale);
            q_reg[db][1] = (_Float16)(qv0.y * q_scale);
            q_reg[db][2] = (_Float16)(qv0.z * q_scale);
            q_reg[db][3] = (_Float16)(qv0.w * q_scale);
            q_reg[db][4] = (_Float16)(qv1.x * q_scale);
            q_reg[db][5] = (_Float16)(qv1.y * q_scale);
            q_reg[db][6] = (_Float16)(qv1.z * q_scale);
            q_reg[db][7] = (_Float16)(qv1.w * q_scale);
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ _Float16 sm_k[32][136];
    __shared__ _Float16 sm_vt[128][40];

    for (int k_base = 0; k_base < seq_len; k_base += 32) {
        int n_kv_big = min(32, seq_len - k_base);
        for (int idx = tid; idx < 32 * 32; idx += 128) {
            int tk = idx >> 5;
            int d4 = (idx & 31) * 4;
            if (tk < n_kv_big) {
                size_t koff = (size_t)(k_base + tk) * stride_tok + (size_t)h * dh + d4;
                float4 kv = *reinterpret_cast<const float4*>(k + koff);
                float4 vv = *reinterpret_cast<const float4*>(v + koff);
                sm_k[tk][d4 + 0] = (_Float16)kv.x;
                sm_k[tk][d4 + 1] = (_Float16)kv.y;
                sm_k[tk][d4 + 2] = (_Float16)kv.z;
                sm_k[tk][d4 + 3] = (_Float16)kv.w;
                sm_vt[d4 + 0][tk] = (_Float16)vv.x;
                sm_vt[d4 + 1][tk] = (_Float16)vv.y;
                sm_vt[d4 + 2][tk] = (_Float16)vv.z;
                sm_vt[d4 + 3][tk] = (_Float16)vv.w;
            } else {
                sm_k[tk][d4 + 0] = (_Float16)0.0f;
                sm_k[tk][d4 + 1] = (_Float16)0.0f;
                sm_k[tk][d4 + 2] = (_Float16)0.0f;
                sm_k[tk][d4 + 3] = (_Float16)0.0f;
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
            wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                wmma_h8_v kv_v;
                int dbase = db * 16 + half * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) kv_v[j] = sm_k[sub_off + col][dbase + j];
                s_v = rad_wmma_f32_16x16x16_f16(kv_v, q_reg[db], s_v);
            }

            float local_max = -1e30f;
            float sc_arr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                if (vq && tk < n_kv) {
                    sc_arr[i] = s_v[i];
                    local_max = fmaxf(local_max, s_v[i]);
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
        float* oh = out + (size_t)q_idx * stride_tok + (size_t)h * dh;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                oh[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
            }
        }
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
    out_f32[(size_t)r * inner_dim + col] = act;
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
                    const _Float16* qp = qh + (size_t)q_idx * c + ch0 + dbase;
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
    __shared__ float sm_q[512];
    __shared__ float sm_o[512];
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
        if (ptr) (void)hipFree(ptr);
        (void)hipMalloc(&ptr, need);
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
    int tok = blockIdx.x;
    int h = blockIdx.y;
    int which = blockIdx.z;
    int lane = threadIdx.x;
    if (tok >= seq_pad || h >= n_head || which >= 3) return;
    _Float16* dst = (which == 0) ? qh : ((which == 1) ? kh : vh);
    size_t ho = ((size_t)h * seq_pad + tok) * 128u + (size_t)lane * 4u;
    if (tok >= seq_len || lane >= (dh >> 2)) {
        dst[ho + 0] = (_Float16)0.0f;
        dst[ho + 1] = (_Float16)0.0f;
        dst[ho + 2] = (_Float16)0.0f;
        dst[ho + 3] = (_Float16)0.0f;
        return;
    }
    const float* src = (which == 0) ? q : ((which == 1) ? k : v);
    size_t so = ((size_t)tok * n_head + h) * (size_t)dh + (size_t)lane * 4u;
    float4 fv = *reinterpret_cast<const float4*>(src + so);
    float sc = (which == 0) ? (rsqrtf((float)dh) * LOG2E) : 1.0f;
    dst[ho + 0] = (_Float16)(fv.x * sc);
    dst[ho + 1] = (_Float16)(fv.y * sc);
    dst[ho + 2] = (_Float16)(fv.z * sc);
    dst[ho + 3] = (_Float16)(fv.w * sc);
}

extern "C" __global__ void rad_flux_bidir_attn_wmma_h16_k(
    const _Float16* __restrict__ qh, const _Float16* __restrict__ kh, const _Float16* __restrict__ vh,
    float* __restrict__ out, int seq_len, int seq_pad, int n_head, int dh)
{
    int h = blockIdx.x;
    int q_blk = blockIdx.y * 64;
    if (h >= n_head || q_blk >= seq_len) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int stride_tok = n_head * dh;
    int q_idx = q_blk + wid * 16 + col;
    bool vq = (q_idx < seq_len);

    size_t h_off = (size_t)h * seq_pad * 128u;
    const _Float16* qh_h = qh + h_off;
    const _Float16* kh_h = kh + h_off;
    const _Float16* vh_h = vh + h_off;

    wmma_h8_v q_reg[8];
    if (vq) {
        const uint4* qp = reinterpret_cast<const uint4*>(qh_h + (size_t)q_idx * 128u);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            uint4 v8 = qp[db * 2 + half];
            const _Float16* fp = reinterpret_cast<const _Float16*>(&v8);
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = fp[j];
        }
    } else {
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int j = 0; j < 8; ++j) q_reg[db][j] = (_Float16)0.0f;
        }
    }

    float m_q = -1e30f;
    float l_q = 0.0f;
    wmma_f8_v o_acc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) o_acc[db] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ _Float16 sm_k[32][136];
    __shared__ _Float16 sm_vt[128][40];

    for (int k_base = 0; k_base < seq_len; k_base += 32) {
        int n_kv_big = min(32, seq_len - k_base);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx8 = it * 128 + tid;
            int tk = idx8 >> 4;
            int d = (idx8 & 15) * 8;
            size_t koff = (size_t)(k_base + tk) * 128u + d;
            *reinterpret_cast<uint4*>(&sm_k[tk][d]) = *reinterpret_cast<const uint4*>(kh_h + koff);
            uint4 vv = *reinterpret_cast<const uint4*>(vh_h + koff);
            const _Float16* vp = reinterpret_cast<const _Float16*>(&vv);
#pragma unroll
            for (int j = 0; j < 8; ++j) sm_vt[d + j][tk] = vp[j];
        }
        __syncthreads();

        for (int sub = 0; sub < 2; ++sub) {
            int sub_off = sub * 16;
            int n_kv = min(16, n_kv_big - sub_off);
            if (n_kv <= 0) break;
            wmma_f8_v s_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                wmma_h8_v kv_v;
                int dbase = db * 16 + half * 8;
                uint4 kv8 = *reinterpret_cast<const uint4*>(&sm_k[sub_off + col][dbase]);
                const _Float16* kp = reinterpret_cast<const _Float16*>(&kv8);
#pragma unroll
                for (int j = 0; j < 8; ++j) kv_v[j] = kp[j];
                s_v = rad_wmma_f32_16x16x16_f16(kv_v, q_reg[db], s_v);
            }

            float local_max = -1e30f;
            float sc_arr[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tk = half * 8 + i;
                if (vq && tk < n_kv) {
                    sc_arr[i] = s_v[i];
                    local_max = fmaxf(local_max, s_v[i]);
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
                uint4 vt8 = *reinterpret_cast<const uint4*>(&sm_vt[d_row][sub_off + half * 8]);
                const _Float16* vtp = reinterpret_cast<const _Float16*>(&vt8);
#pragma unroll
                for (int j = 0; j < 8; ++j) vt_v[j] = vtp[j];
                o_acc[db] = rad_wmma_f32_16x16x16_f16(vt_v, p_reg, o_acc[db]);
            }
        }
        __syncthreads();
    }

    if (vq) {
        float inv_l = l_q > 0.0f ? (1.0f / l_q) : 0.0f;
        float* oh = out + (size_t)q_idx * stride_tok + (size_t)h * (size_t)dh;
        int db_lim = dh >> 4;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            if (db >= db_lim) break;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                oh[db * 16 + half * 8 + i] = o_acc[db][i] * inv_l;
            }
        }
    }
}

static void* g_rocm_fa_qkv = nullptr;
static size_t g_rocm_fa_qkv_cap = 0;

extern "C" {

int rad_flux_adaln_mod(hipStream_t s, const float* x, const float* mod_vec, float* y, int dim, int seq_len, float eps, int mode) {
    rad_flux_adaln_mod_k<<<dim3(seq_len), dim3(256), 0, s>>>(x, mod_vec, y, dim, seq_len, eps, mode);
    return 0;
}
int rad_flux_gated_res_add(hipStream_t s, float* x, const float* a, const float* b_in, const float* gate, int dim, int seq_len) {
    int d4 = dim >> 2;
    rad_flux_gated_res_add_k<<<dim3((d4 + 255) / 256, seq_len), dim3(256), 0, s>>>(x, a, b_in, gate, dim, seq_len);
    return 0;
}
int rad_flux_qk_norm_rope(hipStream_t s, float* q, float* k, const float* norm_q, const float* norm_k, const float* cos_tbl, const float* sin_tbl, int seq_len, int n_head, int dh, float eps) {
    rad_flux_qk_norm_rope_k<<<dim3(n_head, seq_len), dim3(32), 0, s>>>(q, k, norm_q, norm_k, cos_tbl, sin_tbl, seq_len, n_head, dh, eps);
    return 0;
}
int rad_flux_bidir_attn(hipStream_t s, const float* q, const float* k, const float* v, float* out, int seq_len, int n_head, int dh) {
    if (dh == 128 || dh == 64) {
        int seq_pad = (seq_len + 31) & ~31;
        size_t one = (size_t)n_head * (size_t)seq_pad * 128u * sizeof(_Float16);
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_rocm_buf(g_rocm_fa_qkv, g_rocm_fa_qkv_cap, one * 3u));
        _Float16* qh = reinterpret_cast<_Float16*>(base);
        _Float16* kh = reinterpret_cast<_Float16*>(base + one);
        _Float16* vh = reinterpret_cast<_Float16*>(base + one * 2u);
        rad_flux_qkv_to_h16_rocm_k<<<dim3(seq_pad, n_head, 3), dim3(32), 0, s>>>(q, k, v, qh, kh, vh, seq_len, seq_pad, n_head, dh);
        rad_flux_bidir_attn_wmma_h16_k<<<dim3(n_head, (seq_len + 63) / 64), dim3(128), 0, s>>>(qh, kh, vh, out, seq_len, seq_pad, n_head, dh);
        return 0;
    }
    rad_flux_bidir_attn_scalar_k<<<dim3(n_head, seq_len), dim3(128), 0, s>>>(q, k, v, out, seq_len, n_head, dh);
    return 0;
}
extern "C" void rad_rocm_invalidate_xi8(const void* xq);
static int rad_rocm_vae_conv2d_w8a8(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad);

int rad_flux_swiglu_split(hipStream_t s, const float* x, float* out_f32, void* out_q8, int inner_dim, int seq_len, int write_q8) {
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
        rad_vae_gn_apply_p2_k<<<dim3(((hw >> 2) + 15) / 16, (c + 15) / 16), dim3(16, 16), 0, s>>>(x, w, b, stats, y, c, hw, groups, eps, do_silu);
        return 0;
    }
    rad_vae_groupnorm_silu_k<<<dim3(groups), dim3(256), 0, s>>>(x, w, b, y, c, h, w_sp, groups, eps, do_silu);
    return 0;
}
int rad_vae_conv2d(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    if (rad_rocm_vae_conv2d_w8a8(s, x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad)) return 0;
    if (cout >= 1 && (hout * wout) >= 64) {
        int k_raw = cin * kh * kw;
        int k_pad = (k_raw + 31) & ~31;
        _Float16* wh = get_rocm_vae_wf16(s, weight, cout, k_raw, k_pad);
        int max_rows = 65536 / (wout > 0 ? wout : 1);
        if (max_rows < 1) max_rows = 1;
        if (max_rows > hout) max_rows = hout;
        size_t max_pix = (size_t)max_rows * wout;
        _Float16* xh = reinterpret_cast<_Float16*>(grow_rocm_buf(g_rocm_im2col, g_rocm_im2col_cap, max_pix * k_pad * sizeof(_Float16)));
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
    rad_vae_conv2d_k<<<dim3((wout + 15) / 16, (hout + 15) / 16, cout), dim3(16, 16), 0, s>>>(x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad);
    return 0;
}
int rad_vae_upsample2x(hipStream_t s, const float* x, float* y, int c, int h, int w) {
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
int rad_vae_patchify_bn(hipStream_t s, const float* latents, const float* bn_mean, const float* bn_var, float* out_seq, int c_lat, int lh, int lw, float eps) {
    rad_vae_patchify_bn_k<<<dim3((lw * 2 + 15) / 16, (lh * 2 + 15) / 16, c_lat), dim3(16, 16), 0, s>>>(latents, bn_mean, bn_var, out_seq, c_lat, lh, lw, eps);
    return 0;
}

}

typedef wmma_i2_v wmma_i2_f;
typedef wmma_i8_v wmma_i8_f;

struct RocmW8Entry {
    int8_t* w;
    float* sw;
};

static std::unordered_map<const void*, RocmW8Entry> g_rocm_q4_i8_cache;
static size_t g_rocm_q4_i8_bytes = 0;
static constexpr size_t kMaxRocmQ4I8Cache = 8ULL * 1024ULL * 1024ULL * 1024ULL;
static int8_t* g_rocm_tmp_xi8 = nullptr;
static size_t g_rocm_tmp_xi8_cap = 0;
static float* g_rocm_tmp_sx = nullptr;
static size_t g_rocm_tmp_sx_cap = 0;

static inline __device__ __host__ size_t rocm_q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~(size_t)15u);
}

static __device__ __forceinline__ int32_t rocm_pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return ((int32_t)(uint8_t)a) | (((int32_t)(uint8_t)b) << 8) | (((int32_t)(uint8_t)c) << 16) | (((int32_t)(uint8_t)d) << 24);
}

extern "C" __global__ void rocm_dequant_q4_soa_to_i8_k(const uint8_t* __restrict__ W, int8_t* __restrict__ Wi8, float* __restrict__ sw, int n, int k) {
    int r = blockIdx.x;
    if (r >= n) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nblk = k >> 5;
    size_t rbytes = rocm_q4_soa_row_bytes(nblk);
    const uint8_t* wr = W + (size_t)r * rbytes;
    const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    float amax = 0.0f;
    for (int b = tid; b < nblk; b += 128) {
        float d = __half2float(wd[b]);
        const uint8_t* wq = wr + (size_t)b * 16u;
        float bm = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = wq[j];
            bm = fmaxf(bm, fabsf((float)((int)(byte & 0x0fu) - 8)));
            bm = fmaxf(bm, fabsf((float)((int)(byte >> 4) - 8)));
        }
        amax = fmaxf(amax, fabsf(d) * bm);
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor(g, 2, 32));
        g = fmaxf(g, __shfl_xor(g, 1, 32));
        if (lane == 0) {
            sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f;
            sw[r] = g * (1.0f / 127.0f);
        }
    }
    __syncthreads();
    float inv = sm[0];
    int8_t* dst = Wi8 + (size_t)r * k;
    for (int b = tid; b < nblk; b += 128) {
        float sc = __half2float(wd[b]) * inv;
        const uint8_t* wq = wr + (size_t)b * 16u;
        int8_t* db = dst + (size_t)b * 32u;
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = wq[j];
            int q0 = __float2int_rn(sc * (float)((int)(byte & 0x0fu) - 8));
            int q1 = __float2int_rn(sc * (float)((int)(byte >> 4) - 8));
            if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
            if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
            db[j] = (int8_t)q0;
            db[j + 16] = (int8_t)q1;
        }
    }
}

extern "C" __global__ void rocm_q8_1_to_i8_row_k(const q8_1_blk_flux* __restrict__ Xq, int8_t* __restrict__ Xi8, float* __restrict__ sx, int k, int B) {
    int t = blockIdx.x;
    if (t >= B) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nblk = k >> 5;
    const q8_1_blk_flux* xr = Xq + (size_t)t * nblk;
    float amax = 0.0f;
    for (int b = tid; b < nblk; b += 128) {
        amax = fmaxf(amax, fabsf(xr[b].d) * 127.0f);
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor(g, 2, 32));
        g = fmaxf(g, __shfl_xor(g, 1, 32));
        if (lane == 0) {
            sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f;
            sx[t] = g * (1.0f / 127.0f);
        }
    }
    __syncthreads();
    float inv = sm[0];
    int32_t* dst = reinterpret_cast<int32_t*>(Xi8 + (size_t)t * k);
    for (int b = tid; b < nblk; b += 128) {
        const q8_1_blk_flux& blk = xr[b];
        float ratio = blk.d * inv;
        const int8_t* qb = reinterpret_cast<const int8_t*>(blk.q);
        int32_t* d8 = dst + (size_t)b * 8u;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int q0 = max(-127, min(127, __float2int_rn(ratio * (float)qb[g * 4 + 0])));
            int q1 = max(-127, min(127, __float2int_rn(ratio * (float)qb[g * 4 + 1])));
            int q2 = max(-127, min(127, __float2int_rn(ratio * (float)qb[g * 4 + 2])));
            int q3 = max(-127, min(127, __float2int_rn(ratio * (float)qb[g * 4 + 3])));
            d8[g] = rocm_pack4_i8((int8_t)q0, (int8_t)q1, (int8_t)q2, (int8_t)q3);
        }
    }
}

extern "C" __global__ void rocm_gemm_w8a8_wmma128_k(
    const int8_t* __restrict__ W_i8,
    const int8_t* __restrict__ X_i8,
    const float* __restrict__ sw,
    const float* __restrict__ sx,
    float* __restrict__ Y,
    int n, int k, int B)
{
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int col = lane & 15;
    int half = lane >> 4;
    int wm = warp >> 1;
    int wn = warp & 1;
    int blk_n0 = blockIdx.x * 128;
    int blk_b0 = blockIdx.y * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;

    __shared__ int32_t sm_x[2][128][9];
    __shared__ int32_t sm_w[2][128][9];

    int lr = tid >> 1;
    int lc4 = (tid & 1) << 2;
    int bg = blk_b0 + lr;
    int ng = blk_n0 + lr;

    auto load_tile = [&](int buf, int k0) {
        int4 xv = (bg < B) ? *reinterpret_cast<const int4*>(X_i8 + (size_t)bg * k + k0 + lc4 * 4) : make_int4(0, 0, 0, 0);
        sm_x[buf][lr][lc4 + 0] = xv.x;
        sm_x[buf][lr][lc4 + 1] = xv.y;
        sm_x[buf][lr][lc4 + 2] = xv.z;
        sm_x[buf][lr][lc4 + 3] = xv.w;
        int4 wv = (ng < n) ? *reinterpret_cast<const int4*>(W_i8 + (size_t)ng * k + k0 + lc4 * 4) : make_int4(0, 0, 0, 0);
        sm_w[buf][lr][lc4 + 0] = wv.x;
        sm_w[buf][lr][lc4 + 1] = wv.y;
        sm_w[buf][lr][lc4 + 2] = wv.z;
        sm_w[buf][lr][lc4 + 3] = wv.w;
    };

    wmma_i8_f c0[4], c1[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        c0[j] = {0, 0, 0, 0, 0, 0, 0, 0};
        c1[j] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    int xm0 = wm * 32 + col;
    int xm1 = wm * 32 + 16 + col;
    int wn0 = wn * 64 + col;

    load_tile(0, 0);
    __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 32, ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        if (k0 + 32 < k) load_tile(nxt, k0 + 32);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int ko = ks * 4 + half * 2;
            wmma_i2_f ax0 = {sm_x[cur][xm0][ko], sm_x[cur][xm0][ko + 1]};
            wmma_i2_f ax1 = {sm_x[cur][xm1][ko], sm_x[cur][xm1][ko + 1]};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma_i2_f bw = {sm_w[cur][wn0 + j * 16][ko], sm_w[cur][wn0 + j * 16][ko + 1]};
                c0[j] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw, c0[j], false);
                c1[j] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw, c1[j], false);
            }
        }
        if (k0 + 32 < k) __syncthreads();
    }

    float sw_c[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rn = blk_n0 + wn * 64 + j * 16 + col;
        sw_c[j] = (rn < n) ? sw[rn] : 0.0f;
    }
    int bt0 = blk_b0 + wm * 32 + half * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = bt0 + i;
        if (bt < B) {
            float sx_v = sx[bt];
            float* yr = Y + (size_t)bt * n;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn * 64 + j * 16 + col;
                if (rn < n) yr[rn] = (float)c0[j][i] * sw_c[j] * sx_v;
            }
        }
    }
    int bt1 = blk_b0 + wm * 32 + 16 + half * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int bt = bt1 + i;
        if (bt < B) {
            float sx_v = sx[bt];
            float* yr = Y + (size_t)bt * n;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int rn = blk_n0 + wn * 64 + j * 16 + col;
                if (rn < n) yr[rn] = (float)c1[j][i] * sw_c[j] * sx_v;
            }
        }
    }
}

static bool rocm_get_q4_as_i8(hipStream_t s, const uint8_t* w, int n, int k, RocmW8Entry& out) {
    auto it = g_rocm_q4_i8_cache.find(w);
    if (it != g_rocm_q4_i8_cache.end()) {
        out = it->second;
        return true;
    }
    size_t w_bytes = (size_t)n * (size_t)k;
    size_t s_bytes = (size_t)n * sizeof(float);
    if (g_rocm_q4_i8_bytes + w_bytes + s_bytes > kMaxRocmQ4I8Cache) return false;
    int8_t* wi8 = nullptr;
    float* sw = nullptr;
    if (hipMalloc(&wi8, w_bytes) != hipSuccess) return false;
    if (hipMalloc(&sw, s_bytes) != hipSuccess) {
        (void)hipFree(wi8);
        return false;
    }
    rocm_dequant_q4_soa_to_i8_k<<<n, 128, 0, s>>>(w, wi8, sw, n, k);
    out = RocmW8Entry{wi8, sw};
    g_rocm_q4_i8_cache[w] = out;
    g_rocm_q4_i8_bytes += w_bytes + s_bytes;
    return true;
}

static const void* g_rocm_xi8_tag = nullptr;
static int g_rocm_xi8_k = 0;
static int g_rocm_xi8_b = 0;
static std::unordered_map<const void*, RocmW8Entry> g_rocm_vae_wi8_cache;
static int8_t* g_rocm_vae_xi8 = nullptr;
static size_t g_rocm_vae_xi8_cap = 0;
static float* g_rocm_vae_sx = nullptr;
static size_t g_rocm_vae_sx_cap = 0;

extern "C" void rad_rocm_invalidate_xi8(const void* xq) {
    if (xq == nullptr || xq == g_rocm_xi8_tag) g_rocm_xi8_tag = nullptr;
}

extern "C" __global__ void rocm_vae_pack_w_i8_k(const float* __restrict__ w, int8_t* __restrict__ wi8, float* __restrict__ sw, int cout, int k_raw, int k_pad) {
    int co = blockIdx.x;
    if (co >= cout) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const float* wr = w + (size_t)co * k_raw;
    float amax = 0.0f;
    for (int i = tid; i < k_raw; i += 128) amax = fmaxf(amax, fabsf(wr[i]));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor(g, 2, 32));
        g = fmaxf(g, __shfl_xor(g, 1, 32));
        if (lane == 0) { sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f; sw[co] = g * (1.0f / 127.0f); }
    }
    __syncthreads();
    float inv = sm[0];
    int8_t* dst = wi8 + (size_t)co * k_pad;
    for (int i = tid; i < k_pad; i += 128) {
        if (i < k_raw) {
            int q = __float2int_rn(wr[i] * inv);
            dst[i] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
        } else dst[i] = 0;
    }
}

extern "C" __global__ void rocm_vae_im2col_i8_k(const float* __restrict__ x, int8_t* __restrict__ xi8, float* __restrict__ sx, int cin, int hin, int win, int wout, int kh, int kw, int stride, int pad, int y0, int spix, int k_raw, int k_pad) {
    int p = blockIdx.x;
    if (p >= spix) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, oy = y0 + p / wout, ox = p % wout, khw = kh * kw;
    size_t hw = (size_t)hin * win;
    float amax = 0.0f;
    for (int k = tid; k < k_raw; k += 128) {
        int ci = k / khw, rem = k - ci * khw, ky = rem / kw, kx = rem - ky * kw, iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
        if (iy >= 0 && iy < hin && ix >= 0 && ix < win) amax = fmaxf(amax, fabsf(x[(size_t)ci * hw + (size_t)iy * win + ix]));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor(g, 2, 32)); g = fmaxf(g, __shfl_xor(g, 1, 32));
        if (lane == 0) { sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f; sx[p] = g * (1.0f / 127.0f); }
    }
    __syncthreads();
    float inv = sm[0];
    int8_t* dst = xi8 + (size_t)p * k_pad;
    for (int k = tid; k < k_pad; k += 128) {
        if (k < k_raw) {
            int ci = k / khw, rem = k - ci * khw, ky = rem / kw, kx = rem - ky * kw, iy = oy * stride + ky - pad, ix = ox * stride + kx - pad;
            float v = (iy >= 0 && iy < hin && ix >= 0 && ix < win) ? x[(size_t)ci * hw + (size_t)iy * win + ix] : 0.0f;
            int q = __float2int_rn(v * inv);
            dst[k] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
        } else dst[k] = 0;
    }
}

extern "C" __global__ void rocm_vae_im2col_3x3_i8_k(const float* __restrict__ x, int8_t* __restrict__ xi8, float* __restrict__ sx, int cin, int hin, int win, int wout, int y0, int k_raw, int k_pad) {
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, ox0 = blockIdx.x * 32, oy = y0 + blockIdx.y, ox = ox0 + lane, n_px = min(32, wout - ox0), p0 = blockIdx.y * wout + ox0;
    size_t hw = (size_t)hin * win;
    __shared__ float sm_r[4][3][34], sm_am[4][32];
    __shared__ int8_t sm_t[32][36];
    auto load3 = [&](int w, int ci) {
        size_t cb = (size_t)ci * hw;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            int iy = oy + r - 1; bool vy = (iy >= 0 && iy < hin);
            const float* rp = vy ? (x + cb + (size_t)iy * win) : nullptr;
            sm_r[w][r][lane + 1] = (vy && ox < win) ? rp[ox] : 0.0f;
            if (lane == 0) sm_r[w][r][0] = (vy && ox0 > 0) ? rp[ox0 - 1] : 0.0f;
            if (lane == 31) sm_r[w][r][33] = (vy && ox0 + 32 < win) ? rp[ox0 + 32] : 0.0f;
        }
    };
    float am = 0.0f;
    for (int c0 = 0; c0 < cin; c0 += 4) {
        int ci = c0 + warp;
        if (ci < cin) load3(warp, ci);
        __syncthreads();
        if (ci < cin) for (int r = 0; r < 3; ++r) am = fmaxf(am, fmaxf(fabsf(sm_r[warp][r][lane]), fmaxf(fabsf(sm_r[warp][r][lane + 1]), fabsf(sm_r[warp][r][lane + 2]))));
        __syncthreads();
    }
    sm_am[warp][lane] = am;
    __syncthreads();
    if (warp == 0) {
        float g = fmaxf(fmaxf(sm_am[0][lane], sm_am[1][lane]), fmaxf(sm_am[2][lane], sm_am[3][lane]));
        if (lane < n_px) sx[p0 + lane] = g * (1.0f / 127.0f);
        sm_am[0][lane] = (g > 1e-8f) ? (127.0f / g) : 0.0f;
    }
    __syncthreads();
    float inv = sm_am[0][lane];
    for (int c0 = 0; c0 < cin; c0 += 4) {
        int ci = c0 + warp;
        if (ci < cin) load3(warp, ci);
        __syncthreads();
        if (ci < cin) {
            int base = warp * 9;
            for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) {
                int q = __float2int_rn(sm_r[warp][r][lane + c] * inv);
                sm_t[lane][base + r * 3 + c] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
            }
        }
        __syncthreads();
        int n_k = min(4, cin - c0) * 9, k_off = c0 * 9;
        for (int px = warp; px < n_px; px += 4) {
            int8_t* dst = xi8 + (size_t)(p0 + px) * k_pad + k_off;
            if (lane < n_k) dst[lane] = sm_t[px][lane];
            if (lane + 32 < n_k) dst[lane + 32] = sm_t[px][lane + 32];
        }
        __syncthreads();
    }
    if (k_pad > k_raw) for (int px = warp; px < n_px; px += 4) {
        int8_t* dst = xi8 + (size_t)(p0 + px) * k_pad;
        for (int k = k_raw + lane; k < k_pad; k += 32) dst[k] = 0;
    }
}

extern "C" __global__ void rocm_gemm_w8a8_wmma128_vae_chw_k(
    const int8_t* __restrict__ W_i8, const int8_t* __restrict__ X_i8,
    const float* __restrict__ sw, const float* __restrict__ sx,
    const float* __restrict__ bias, float* __restrict__ y_chw,
    int n, int k, int B, int hout, int wout, int y0, int has_bias)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    int wm = warp >> 1, wn = warp & 1, blk_n0 = blockIdx.x * 128, blk_b0 = blockIdx.y * 128;
    if (blk_n0 >= n || blk_b0 >= B) return;
    __shared__ union {
        struct { int32_t x[2][128][9]; int32_t w[2][128][9]; } k;
        float out[32][128];
    } sm;
    int lr = tid >> 1, lc4 = (tid & 1) << 2, bg = blk_b0 + lr, ng = blk_n0 + lr;
    auto load_tile = [&](int buf, int k0) {
        int4 xv = (bg < B) ? *reinterpret_cast<const int4*>(X_i8 + (size_t)bg * k + k0 + lc4 * 4) : make_int4(0, 0, 0, 0);
        sm.k.x[buf][lr][lc4] = xv.x; sm.k.x[buf][lr][lc4 + 1] = xv.y; sm.k.x[buf][lr][lc4 + 2] = xv.z; sm.k.x[buf][lr][lc4 + 3] = xv.w;
        int4 wv = (ng < n) ? *reinterpret_cast<const int4*>(W_i8 + (size_t)ng * k + k0 + lc4 * 4) : make_int4(0, 0, 0, 0);
        sm.k.w[buf][lr][lc4] = wv.x; sm.k.w[buf][lr][lc4 + 1] = wv.y; sm.k.w[buf][lr][lc4 + 2] = wv.z; sm.k.w[buf][lr][lc4 + 3] = wv.w;
    };
    wmma_i8_f c0[4], c1[4];
    for (int j = 0; j < 4; ++j) { c0[j] = {0,0,0,0,0,0,0,0}; c1[j] = {0,0,0,0,0,0,0,0}; }
    int xm0 = wm * 32 + col, xm1 = wm * 32 + 16 + col, wn0 = wn * 64 + col;
    load_tile(0, 0); __syncthreads();
    for (int k0 = 0, step = 0; k0 < k; k0 += 32, ++step) {
        int cur = step & 1, nxt = cur ^ 1;
        if (k0 + 32 < k) load_tile(nxt, k0 + 32);
        for (int ks = 0; ks < 2; ++ks) {
            int ko = ks * 4 + half * 2;
            wmma_i2_f ax0 = {sm.k.x[cur][xm0][ko], sm.k.x[cur][xm0][ko + 1]};
            wmma_i2_f ax1 = {sm.k.x[cur][xm1][ko], sm.k.x[cur][xm1][ko + 1]};
            for (int j = 0; j < 4; ++j) {
                wmma_i2_f bw = {sm.k.w[cur][wn0 + j * 16][ko], sm.k.w[cur][wn0 + j * 16][ko + 1]};
                c0[j] = rad_wmma_i32_16x16x16_iu8(true, ax0, true, bw, c0[j], false);
                c1[j] = rad_wmma_i32_16x16x16_iu8(true, ax1, true, bw, c1[j], false);
            }
        }
        if (k0 + 32 < k) __syncthreads();
    }
    __syncthreads();
    float sw_c[4], bi_c[4], sx0[8], sx1[8];
    size_t hw = (size_t)hout * wout, y_base = (size_t)y0 * wout;
    for (int j = 0; j < 4; ++j) {
        int rn = blk_n0 + wn * 64 + j * 16 + col;
        sw_c[j] = (rn < n) ? sw[rn] : 0.0f; bi_c[j] = (has_bias && rn < n) ? bias[rn] : 0.0f;
    }
    int lm0 = wm * 32 + half * 8, lm1 = lm0 + 16;
    for (int i = 0; i < 8; ++i) {
        sx0[i] = (blk_b0 + lm0 + i < B) ? sx[blk_b0 + lm0 + i] : 0.0f;
        sx1[i] = (blk_b0 + lm1 + i < B) ? sx[blk_b0 + lm1 + i] : 0.0f;
    }
    bool aligned4 = (blk_b0 + 128 <= B) && (((y_base + blk_b0) & 3u) == 0u) && ((hw & 3u) == 0u);
    for (int cp = 0; cp < 4; ++cp) {
        int n_off = cp * 32;
        if (blk_n0 + n_off >= n) break;
        if (wn == (cp >> 1)) {
            int j0 = (cp & 1) * 2;
            #pragma unroll
            for (int dj = 0; dj < 2; ++dj) {
                int j = j0 + dj, lc = dj * 16 + col;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sm.out[lc][lm0 + i] = (float)c0[j][i] * sw_c[j] * sx0[i] + bi_c[j];
                    sm.out[lc][lm1 + i] = (float)c1[j][i] * sw_c[j] * sx1[i] + bi_c[j];
                }
            }
        }
        __syncthreads();
        if (aligned4 && blk_n0 + n_off + 32 <= n) {
            int col32 = tid & 31, ch0 = tid >> 5;
            for (int ch = ch0; ch < 32; ch += 8) {
                *reinterpret_cast<float4*>(y_chw + (size_t)(blk_n0 + n_off + ch) * hw + y_base + blk_b0 + col32 * 4) =
                    *reinterpret_cast<const float4*>(&sm.out[ch][col32 * 4]);
            }
        } else {
            int c_lim = min(32, n - (blk_n0 + n_off)), m_lim = min(128, B - blk_b0);
            for (int idx = tid; idx < c_lim * m_lim; idx += 256) {
                int lc = idx / m_lim, lm = idx - lc * m_lim;
                y_chw[(size_t)(blk_n0 + n_off + lc) * hw + y_base + blk_b0 + lm] = sm.out[lc][lm];
            }
        }
        if (cp < 3) __syncthreads();
    }
}

static int rad_rocm_vae_conv2d_w8a8(hipStream_t s, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    int k_raw = cin * kh * kw;
    if (cout < 64 || (cout & 15) != 0 || (hout * wout) < 256 || k_raw < 128) return 0;
    int k_pad = (k_raw + 31) & ~31;
    auto it = g_rocm_vae_wi8_cache.find(weight);
    RocmW8Entry we;
    if (it != g_rocm_vae_wi8_cache.end()) {
        we = it->second;
    } else {
        int8_t* wi8 = nullptr;
        float* sw = nullptr;
        if (hipMalloc(&wi8, (size_t)cout * k_pad) != hipSuccess) return 0;
        if (hipMalloc(&sw, (size_t)cout * sizeof(float)) != hipSuccess) { (void)hipFree(wi8); return 0; }
        rocm_vae_pack_w_i8_k<<<cout, 128, 0, s>>>(weight, wi8, sw, cout, k_raw, k_pad);
        we = RocmW8Entry{wi8, sw};
        g_rocm_vae_wi8_cache[weight] = we;
    }
    int max_rows = 65536 / (wout > 0 ? wout : 1);
    if (max_rows < 1) max_rows = 1;
    if (max_rows > hout) max_rows = hout;
    size_t max_pix = (size_t)max_rows * wout;
    if (max_pix * k_pad > g_rocm_vae_xi8_cap) {
        if (g_rocm_vae_xi8) (void)hipFree(g_rocm_vae_xi8);
        (void)hipMalloc(&g_rocm_vae_xi8, max_pix * k_pad);
        g_rocm_vae_xi8_cap = max_pix * k_pad;
    }
    if (max_pix > g_rocm_vae_sx_cap) {
        if (g_rocm_vae_sx) (void)hipFree(g_rocm_vae_sx);
        (void)hipMalloc(&g_rocm_vae_sx, max_pix * sizeof(float));
        g_rocm_vae_sx_cap = max_pix;
    }
    for (int y0 = 0; y0 < hout; y0 += max_rows) {
        int sh = hout - y0;
        if (sh > max_rows) sh = max_rows;
        int spix = sh * wout;
        if (kh == 3 && kw == 3 && stride == 1 && pad == 1) {
            rocm_vae_im2col_3x3_i8_k<<<dim3((wout + 31) / 32, sh), dim3(128), 0, s>>>(x, g_rocm_vae_xi8, g_rocm_vae_sx, cin, hin, win, wout, y0, k_raw, k_pad);
        } else {
            rocm_vae_im2col_i8_k<<<spix, 128, 0, s>>>(x, g_rocm_vae_xi8, g_rocm_vae_sx, cin, hin, win, wout, kh, kw, stride, pad, y0, spix, k_raw, k_pad);
        }
        rocm_gemm_w8a8_wmma128_vae_chw_k<<<dim3((cout + 127) / 128, (spix + 127) / 128), dim3(256), 0, s>>>(
            we.w, g_rocm_vae_xi8, we.sw, g_rocm_vae_sx, bias ? bias : y, y, cout, k_pad, spix, hout, wout, y0, bias != nullptr ? 1 : 0);
    }
    return 1;
}

extern "C" int rad_rocm_gemm_q4_w8a8(hipStream_t s, const uint8_t* W, const void* Xq, float* Y, int n, int k, int B) {
    if (B < 128 || (k & 31) != 0 || (n & 31) != 0) return 0;
    hipStreamCaptureStatus cstat = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &cstat) == hipSuccess && cstat != hipStreamCaptureStatusNone) return 0;
    RocmW8Entry we;
    if (!rocm_get_q4_as_i8(s, W, n, k, we)) return 0;
    size_t need_x = (size_t)B * (size_t)k;
    if (need_x > g_rocm_tmp_xi8_cap) {
        if (g_rocm_tmp_xi8) (void)hipFree(g_rocm_tmp_xi8);
        (void)hipMalloc(&g_rocm_tmp_xi8, need_x);
        g_rocm_tmp_xi8_cap = need_x;
    }
    if ((size_t)B > g_rocm_tmp_sx_cap) {
        if (g_rocm_tmp_sx) (void)hipFree(g_rocm_tmp_sx);
        (void)hipMalloc(&g_rocm_tmp_sx, (size_t)B * sizeof(float));
        g_rocm_tmp_sx_cap = (size_t)B;
    }
    if (g_rocm_xi8_tag != Xq || g_rocm_xi8_k != k || g_rocm_xi8_b != B) {
        rocm_q8_1_to_i8_row_k<<<B, 128, 0, s>>>(reinterpret_cast<const q8_1_blk_flux*>(Xq), g_rocm_tmp_xi8, g_rocm_tmp_sx, k, B);
        g_rocm_xi8_tag = Xq;
        g_rocm_xi8_k = k;
        g_rocm_xi8_b = B;
    }
    rocm_gemm_w8a8_wmma128_k<<<dim3((n + 127) / 128, (B + 127) / 128), dim3(256), 0, s>>>(we.w, g_rocm_tmp_xi8, we.sw, g_rocm_tmp_sx, Y, n, k, B);
    return 1;
}
extern "C" int rad_cache_clear() {
    (void)hipDeviceSynchronize();
    for (auto& kv : g_rocm_q4_i8_cache) {
        if (kv.second.w) (void)hipFree(kv.second.w);
        if (kv.second.sw) (void)hipFree(kv.second.sw);
    }
    g_rocm_q4_i8_cache.clear();
    g_rocm_q4_i8_bytes = 0;
    g_rocm_xi8_tag = nullptr;
    for (auto& kv : g_rocm_vae_wi8_cache) {
        if (kv.second.w) (void)hipFree(kv.second.w);
        if (kv.second.sw) (void)hipFree(kv.second.sw);
    }
    g_rocm_vae_wi8_cache.clear();
    for (auto& kv : g_rocm_vae_wf16) {
        if (kv.second) (void)hipFree(kv.second);
    }
    g_rocm_vae_wf16.clear();
    return 0;
}

extern "C" __global__ void rocm_gqa_decode_dpos_k(
    const float* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    const int* __restrict__ d_pos,
    float* __restrict__ O,
    int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap)
{
    int h = blockIdx.x;
    if (h >= n_head) return;
    int seq_len = d_pos[0] + 1;
    if (seq_len < 1) seq_len = 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    int kv_h = (h * n_head_kv) / n_head;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    float scale = rsqrtf((float)dh);
    int k_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    const float* qh = Q + (size_t)h * dh;
    __shared__ float sq[256];
    for (int d = tid; d < dh; d += 128) sq[d] = qh[d] * scale;
    __syncthreads();
    float m_w = -1e30f;
    float l_w = 0.0f;
    float acc[8];
    int d_per_lane = (dh + 31) >> 5;
    for (int i = 0; i < d_per_lane; ++i) acc[i] = 0.0f;
    for (int pos = k_start + wid; pos < seq_len; pos += 4) {
        size_t off = ((size_t)pos * n_head_kv + kv_h) * dh;
        const __half* kp = K_cache + off;
        const __half* vp = V_cache + off;
        float dot = 0.0f;
        for (int i = 0; i < d_per_lane; ++i) {
            int d = lane + i * 32;
            if (d < dh) dot = fmaf(sq[d], __half2float(kp[d]), dot);
        }
        for (int sft = 16; sft > 0; sft >>= 1) dot += __shfl_xor(dot, sft, 32);
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        float d2 = dot * 1.4426950408889634f;
        if (d2 > m_w) {
            float eo = exp2f(m_w - d2);
            l_w = fmaf(l_w, eo, 1.0f);
            m_w = d2;
            for (int i = 0; i < d_per_lane; ++i) {
                int d = lane + i * 32;
                float vv = (d < dh) ? __half2float(vp[d]) : 0.0f;
                acc[i] = fmaf(acc[i], eo, vv);
            }
        } else {
            float ec = exp2f(d2 - m_w);
            l_w += ec;
            for (int i = 0; i < d_per_lane; ++i) {
                int d = lane + i * 32;
                float vv = (d < dh) ? __half2float(vp[d]) : 0.0f;
                acc[i] = fmaf(ec, vv, acc[i]);
            }
        }
    }
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4 * 256];
    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    for (int i = 0; i < d_per_lane; ++i) {
        int d = lane + i * 32;
        if (d < dh) sm_o[wid * 256 + d] = acc[i];
    }
    __syncthreads();
    if (tid < dh) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = exp2f(sm_m[0] - mg);
        float w1 = exp2f(sm_m[1] - mg);
        float w2 = exp2f(sm_m[2] - mg);
        float w3 = exp2f(sm_m[3] - mg);
        float denom = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int d = tid; d < dh; d += 128) {
            float o = sm_o[0 * 256 + d] * w0 + sm_o[1 * 256 + d] * w1
                    + sm_o[2 * 256 + d] * w2 + sm_o[3 * 256 + d] * w3;
            O[(size_t)h * dh + d] = o * inv;
        }
    }
}

extern "C" int rad_llm_prepack_q2_0(hipStream_t s, const uint8_t* w, int n, int k) {
    (void)s; (void)w; (void)n; (void)k;
    return 0;
}

extern "C" int rad_llm_gqa_decode_dpos(hipStream_t s, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, const int* d_pos, int n_head, int n_head_kv, int dh, int max_ctx, int swa_window, float softcap) {
    rocm_gqa_decode_dpos_k<<<dim3(n_head), dim3(128), 0, s>>>(
        q, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc),
        d_pos, out, n_head, n_head_kv, dh, max_ctx, swa_window, softcap);
    return 0;
}
