#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <mma.h>
#include <stdint.h>
#include <math.h>
#include <unordered_map>

using namespace nvcuda;

extern "C" cublasHandle_t rad_cuda_cublas_handle(cudaStream_t s);

static constexpr float LOG2E_CU = 1.4426950408889634f;

struct q8_1_blk_cu {
    float d;
    int s;
    int8_t q[32];
};

static __device__ __forceinline__ float cu_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float cu_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ int cu_warp_isum(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float cu_block_sum256(float v, float* sm) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    v = cu_warp_sum(v);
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
        float mean = cu_block_sum256(s, sm) / (float)dim;
        float var = 0.0f;
        for (int it = 0; it < n_it; ++it) {
            int i = it * 256 + tid;
            if (i < d4) {
                float4 v = cache[it];
                float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
                var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
            }
        }
        float inv = rsqrtf(cu_block_sum256(var, sm) / (float)dim + eps);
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
    float mean = cu_block_sum256(s, sm) / (float)dim;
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
    float inv = rsqrtf(cu_block_sum256(var, sm) / (float)dim + eps);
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
        float sq = cu_warp_sum((qv.x * qv.x + qv.y * qv.y) + (qv.z * qv.z + qv.w * qv.w));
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
        float sk = cu_warp_sum((kv.x * kv.x + kv.y * kv.y) + (kv.z * kv.z + kv.w * kv.w));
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
    sq = cu_warp_sum(sq);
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
    sk = cu_warp_sum(sk);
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

extern "C" __global__ void rad_flux_bidir_attn_tc_k(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, int seq_len, int n_head, int dh)
{
    int h = blockIdx.x;
    int q0 = blockIdx.y * 32;
    if (h >= n_head || q0 >= seq_len) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int stride_tok = n_head * dh;
    float q_scale = rsqrtf((float)dh) * LOG2E_CU;

    __shared__ half sm_q[32][136];
    __shared__ half sm_v[32][136];
    __shared__ union {
        half k[32][136];
        float o[32][132];
    } sm_ko;
    __shared__ float sm_s[32][36];
    __shared__ half sm_p[32][40];
    __shared__ float sm_m[32];
    __shared__ float sm_l[32];
    __shared__ float sm_eo[32];
    __shared__ int sm_any[4];

    for (int idx4 = tid; idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d = (idx4 & 31) * 4;
        int gt = q0 + r;
        half2* dq = reinterpret_cast<half2*>(&sm_q[r][d]);
        if (gt < seq_len) {
            float4 fv = *reinterpret_cast<const float4*>(q + (size_t)gt * stride_tok + (size_t)h * dh + d);
            dq[0] = __float22half2_rn(make_float2(fv.x * q_scale, fv.y * q_scale));
            dq[1] = __float22half2_rn(make_float2(fv.z * q_scale, fv.w * q_scale));
        } else {
            dq[0] = __float2half2_rn(0.0f);
            dq[1] = __float2half2_rn(0.0f);
        }
    }
    if (tid < 32) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_eo[tid] = 1.0f;
    }
    __syncthreads();

    int wr = wid >> 1;
    int wc = wid & 1;
    int col_base = wc * 64;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[4];
#pragma unroll
    for (int cb = 0; cb < 4; ++cb) wmma::fill_fragment(o_frag[cb], 0.0f);

    for (int k0 = 0; k0 < seq_len; k0 += 32) {
        int klim = min(32, seq_len - k0);
        for (int idx4 = tid; idx4 < 32 * 32; idx4 += 128) {
            int r = idx4 >> 5;
            int d = (idx4 & 31) * 4;
            half2* dk = reinterpret_cast<half2*>(&sm_ko.k[r][d]);
            half2* dv = reinterpret_cast<half2*>(&sm_v[r][d]);
            if (r < klim) {
                size_t koff = (size_t)(k0 + r) * stride_tok + (size_t)h * dh + d;
                float4 kv = *reinterpret_cast<const float4*>(k + koff);
                float4 vv = *reinterpret_cast<const float4*>(v + koff);
                dk[0] = __float22half2_rn(make_float2(kv.x, kv.y));
                dk[1] = __float22half2_rn(make_float2(kv.z, kv.w));
                dv[0] = __float22half2_rn(make_float2(vv.x, vv.y));
                dv[1] = __float22half2_rn(make_float2(vv.z, vv.w));
            } else {
                half2 z2 = __float2half2_rn(0.0f);
                dk[0] = z2; dk[1] = z2;
                dv[0] = z2; dv[1] = z2;
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> k_frag;
            wmma::load_matrix_sync(q_frag, &sm_q[wr * 16][db * 16], 136);
            wmma::load_matrix_sync(k_frag, &sm_ko.k[wc * 16][db * 16], 136);
            wmma::mma_sync(s_frag, q_frag, k_frag, s_frag);
        }
        wmma::store_matrix_sync(&sm_s[wr * 16][wc * 16], s_frag, 36, wmma::mem_row_major);
        __syncthreads();

        int rbase = wid * 8;
        bool local_rescale = false;
        for (int r = 0; r < 8; ++r) {
            int row = rbase + r;
            float sc = (lane < klim) ? sm_s[row][lane] : -1e30f;
            float mt = cu_warp_max(sc);
            float m_old = sm_m[row];
            float m_new = fmaxf(m_old, mt);
            float eo = (m_old > -1e29f) ? ((m_new > m_old) ? exp2f(m_old - m_new) : 1.0f) : 0.0f;
            if (eo != 1.0f && m_old > -1e29f) local_rescale = true;
            float pv = (lane < klim && m_new > -1e29f) ? exp2f(sc - m_new) : 0.0f;
            float lsum = cu_warp_sum(pv);
            sm_p[row][lane] = __float2half(pv);
            if (lane == 0) {
                sm_eo[row] = eo;
                sm_m[row] = m_new;
                sm_l[row] = sm_l[row] * eo + lsum;
            }
        }
        if (lane == 0) sm_any[wid] = local_rescale ? 1 : 0;
        __syncthreads();

        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0) {
#pragma unroll
            for (int cb = 0; cb < 4; ++cb) {
                wmma::store_matrix_sync(&sm_ko.o[wr * 16][col_base + cb * 16], o_frag[cb], 132, wmma::mem_row_major);
            }
            __syncthreads();
            for (int idx4 = tid; idx4 < 32 * 32; idx4 += 128) {
                int r = idx4 >> 5;
                int d = (idx4 & 31) * 4;
                float eo = sm_eo[r];
                if (eo != 1.0f) {
                    sm_ko.o[r][d + 0] *= eo;
                    sm_ko.o[r][d + 1] *= eo;
                    sm_ko.o[r][d + 2] *= eo;
                    sm_ko.o[r][d + 3] *= eo;
                }
            }
            __syncthreads();
#pragma unroll
            for (int cb = 0; cb < 4; ++cb) {
                wmma::load_matrix_sync(o_frag[cb], &sm_ko.o[wr * 16][col_base + cb * 16], 132, wmma::mem_row_major);
            }
        }

#pragma unroll
        for (int cb = 0; cb < 4; ++cb) {
            int c_off = col_base + cb * 16;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> p_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v_frag;
                wmma::load_matrix_sync(p_frag, &sm_p[wr * 16][ks * 16], 40);
                wmma::load_matrix_sync(v_frag, &sm_v[ks * 16][c_off], 136);
                wmma::mma_sync(o_frag[cb], p_frag, v_frag, o_frag[cb]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int cb = 0; cb < 4; ++cb) {
        wmma::store_matrix_sync(&sm_ko.o[wr * 16][col_base + cb * 16], o_frag[cb], 132, wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx4 = tid; idx4 < 32 * 32; idx4 += 128) {
        int r = idx4 >> 5;
        int d = (idx4 & 31) * 4;
        int gt = q0 + r;
        if (gt < seq_len) {
            float inv_l = sm_l[r] > 0.0f ? (1.0f / sm_l[r]) : 0.0f;
            float4 ov = make_float4(
                sm_ko.o[r][d + 0] * inv_l,
                sm_ko.o[r][d + 1] * inv_l,
                sm_ko.o[r][d + 2] * inv_l,
                sm_ko.o[r][d + 3] * inv_l);
            *reinterpret_cast<float4*>(out + (size_t)gt * stride_tok + (size_t)h * dh + d) = ov;
        }
    }
}

extern "C" __global__ void rad_flux_bidir_attn_scalar_k(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, int q_len, int kv_len, int n_head, int dh, int is_causal)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_head || t >= q_len) return;
    int tid = threadIdx.x;
    float scale = rsqrtf((float)dh);
    int stride_tok = n_head * dh;
    __shared__ float sm_q[512];
    __shared__ float sm_o[512];
    __shared__ float sm_red[128];
    size_t qoff = (size_t)t * stride_tok + (size_t)h * dh;
    for (int d = tid; d < dh; d += 128) {
        sm_q[d] = q[qoff + d];
        sm_o[d] = 0.0f;
    }
    __syncthreads();
    float m_loc = -1e30f;
    float l_loc = 0.0f;
    int s_end = is_causal ? ((t + 1) < kv_len ? (t + 1) : kv_len) : kv_len;
    for (int s = 0; s < s_end; ++s) {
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
    const float* __restrict__ x, float* __restrict__ out_f32, q8_1_blk_cu* __restrict__ out_q8,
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
        float amax = cu_warp_max(fabsf(act));
        float d = amax / 127.0f;
        float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        int q = (int)lrintf(act * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        int sumi = cu_warp_isum(q);
        int q1 = __shfl_down_sync(0xffffffffu, q, 1);
        int q2 = __shfl_down_sync(0xffffffffu, q, 2);
        int q3 = __shfl_down_sync(0xffffffffu, q, 3);
        int32_t p4 = ((int32_t)(uint8_t)(int8_t)q) | (((int32_t)(uint8_t)(int8_t)q1) << 8) | (((int32_t)(uint8_t)(int8_t)q2) << 16) | (((int32_t)(uint8_t)(int8_t)q3) << 24);
        int32_t qword = __shfl_sync(0xffffffffu, p4, (lane - 2) << 2);
        if (lane < 10) {
            int32_t wv = (lane == 0) ? __float_as_int(d) : ((lane == 1) ? sumi : qword);
            reinterpret_cast<int32_t*>(out_q8 + (size_t)r * nblk + blk)[lane] = wv;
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
    float ts = cu_block_sum256(sum, sm);
    float tq = cu_block_sum256(sq, sm);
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
    s = cu_warp_sum(s);
    q = cu_warp_sum(q);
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
    float mean = cu_block_sum256(s, sm) / (float)total;
    float var = 0.0f;
    for (int idx = tid; idx < total; idx += 256) {
        int lc = idx / hw;
        int sp = idx - lc * hw;
        float d = x[(size_t)(c0 + lc) * hw + sp] - mean;
        var += d * d;
    }
    float inv = rsqrtf(cu_block_sum256(var, sm) / (float)total + eps);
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
    const float* __restrict__ w, half* __restrict__ wh, int cout, int k_raw, int k_pad)
{
    int k = blockIdx.x * 16 + threadIdx.x;
    int oc = blockIdx.y * 16 + threadIdx.y;
    if (k < k_pad && oc < cout) {
        wh[(size_t)oc * k_pad + k] = (k < k_raw) ? __float2half(w[(size_t)oc * k_raw + k]) : __float2half(0.0f);
    }
}

extern "C" __global__ void rad_vae_im2col_f16_k(
    const float* __restrict__ x, half* __restrict__ xh,
    int cin, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad,
    int y0, int strip_h, int k_raw, int k_pad)
{
    int p = blockIdx.x * 16 + threadIdx.x;
    int k = blockIdx.y * 16 + threadIdx.y;
    int spix = strip_h * wout;
    if (p >= spix || k >= k_pad) return;
    half val = __float2half(0.0f);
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
            val = __float2half(x[((size_t)ic * hin + iy) * win + ix]);
        }
    }
    xh[(size_t)p * k_pad + k] = val;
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

extern "C" __global__ void rad_vae_f32_to_f16_mat_k(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

extern "C" __global__ void rad_vae_softmax_rows_to_f16_k(const float* __restrict__ scores, half* __restrict__ probs, int hw, float scale) {
    int r = blockIdx.x;
    if (r >= hw) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* sr = scores + (size_t)r * hw;
    half* pr = probs + (size_t)r * hw;
    __shared__ float sm[8];
    float mx = -1e30f;
    for (int c = tid; c < hw; c += 256) mx = fmaxf(mx, sr[c] * scale);
    mx = cu_warp_max(mx);
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = -1e30f;
        for (int i = 0; i < 8; ++i) g = fmaxf(g, sm[i]);
        sm[0] = g;
    }
    __syncthreads();
    float m = sm[0];
    float sum = 0.0f;
    for (int c = tid; c < hw; c += 256) sum += expf(sr[c] * scale - m);
    float tot = cu_block_sum256(sum, sm);
    float inv = tot > 0.0f ? (1.0f / tot) : 0.0f;
    for (int c = tid; c < hw; c += 256) pr[c] = __float2half(expf(sr[c] * scale - m) * inv);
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

static std::unordered_map<const void*, half*> g_cu_vae_wf16;
static void* g_cu_im2col = nullptr;
static size_t g_cu_im2col_cap = 0;
static void* g_cu_y_hwc = nullptr;
static size_t g_cu_y_hwc_cap = 0;
static void* g_cu_gn_part = nullptr;
static size_t g_cu_gn_part_cap = 0;
static void* g_cu_gn_stat = nullptr;
static size_t g_cu_gn_stat_cap = 0;
static void* g_cu_mid_tmp = nullptr;
static size_t g_cu_mid_tmp_cap = 0;

static void* grow_cu_buf(void*& ptr, size_t& cap, size_t need) {
    if (need > cap) {
        if (ptr) cudaFree(ptr);
        cudaMalloc(&ptr, need);
        cap = need;
    }
    return ptr;
}

static half* get_cu_vae_wf16(cudaStream_t s, const float* w, int cout, int k_raw, int k_pad) {
    auto it = g_cu_vae_wf16.find(w);
    if (it != g_cu_vae_wf16.end()) return it->second;
    half* wh = nullptr;
    cudaMalloc(&wh, (size_t)cout * k_pad * sizeof(half));
    rad_vae_pack_w_f16_k<<<dim3((k_pad + 15) / 16, (cout + 15) / 16), dim3(16, 16), 0, s>>>(w, wh, cout, k_raw, k_pad);
    g_cu_vae_wf16[w] = wh;
    return wh;
}

extern "C" __global__ void rad_flux_qkv_to_h16_k(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    half* __restrict__ qh, half* __restrict__ kh, half* __restrict__ vh,
    int seq_len, int seq_pad, int n_head, int dh)
{
    int tok = blockIdx.x, h = blockIdx.y, which = blockIdx.z, lane = threadIdx.x;
    if (tok >= seq_pad || h >= n_head || which >= 3 || lane >= (dh >> 2)) return;
    half* dst = (which == 0) ? qh : ((which == 1) ? kh : vh);
    size_t ho = ((size_t)h * seq_pad + tok) * (size_t)dh + (size_t)lane * 4u;
    half2* d2 = reinterpret_cast<half2*>(dst + ho);
    if (tok >= seq_len) {
        half2 z2 = __float2half2_rn(0.0f);
        d2[0] = z2; d2[1] = z2;
        return;
    }
    const float* src = (which == 0) ? q : ((which == 1) ? k : v);
    float4 fv = *reinterpret_cast<const float4*>(src + ((size_t)tok * n_head + h) * (size_t)dh + (size_t)lane * 4u);
    if (which == 0) {
        float sc = rsqrtf((float)dh) * LOG2E_CU;
        d2[0] = __float22half2_rn(make_float2(fv.x * sc, fv.y * sc));
        d2[1] = __float22half2_rn(make_float2(fv.z * sc, fv.w * sc));
    } else {
        d2[0] = __float22half2_rn(make_float2(fv.x, fv.y));
        d2[1] = __float22half2_rn(make_float2(fv.z, fv.w));
    }
}

extern "C" __global__ void rad_flux_qk_norm_rope_to_h16_cu_k(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ norm_q, const float* __restrict__ norm_k,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    half* __restrict__ qh, half* __restrict__ kh,
    int seq_len, int seq_pad, int n_head, int dh, float eps)
{
    int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    if (h >= n_head || t >= seq_pad) return;
    int d4 = dh >> 2;
    size_t ho = ((size_t)h * seq_pad + t) * (size_t)dh + (size_t)lane * 4u;
    if (t >= seq_len) {
        if (lane < d4) {
            half2 z2 = __float2half2_rn(0.0f);
            reinterpret_cast<half2*>(qh + ho)[0] = z2; reinterpret_cast<half2*>(qh + ho)[1] = z2;
            reinterpret_cast<half2*>(kh + ho)[0] = z2; reinterpret_cast<half2*>(kh + ho)[1] = z2;
        }
        return;
    }
    size_t off = ((size_t)t * n_head + h) * (size_t)dh;
    float4 qv = (lane < d4) ? reinterpret_cast<const float4*>(q + off)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float sq = cu_warp_sum((qv.x * qv.x + qv.y * qv.y) + (qv.z * qv.z + qv.w * qv.w));
    float inv_q = rsqrtf(sq / (float)dh + eps) * (rsqrtf((float)dh) * LOG2E_CU);
    float4 kv = (lane < d4) ? reinterpret_cast<const float4*>(k + off)[lane] : make_float4(0.f, 0.f, 0.f, 0.f);
    float sk = cu_warp_sum((kv.x * kv.x + kv.y * kv.y) + (kv.z * kv.z + kv.w * kv.w));
    float inv_k = rsqrtf(sk / (float)dh + eps);
    if (lane < d4) {
        float4 nq = reinterpret_cast<const float4*>(norm_q)[lane];
        float4 nk = reinterpret_cast<const float4*>(norm_k)[lane];
        float4 cv = reinterpret_cast<const float4*>(cos_tbl + (size_t)t * dh)[lane];
        float4 sv = reinterpret_cast<const float4*>(sin_tbl + (size_t)t * dh)[lane];
        float q0 = qv.x * inv_q * nq.x, q1 = qv.y * inv_q * nq.y, q2 = qv.z * inv_q * nq.z, q3 = qv.w * inv_q * nq.w;
        reinterpret_cast<half2*>(qh + ho)[0] = __float22half2_rn(make_float2(q0 * cv.x - q1 * sv.x, q0 * sv.x + q1 * cv.x));
        reinterpret_cast<half2*>(qh + ho)[1] = __float22half2_rn(make_float2(q2 * cv.z - q3 * sv.z, q2 * sv.z + q3 * cv.z));
        float k0 = kv.x * inv_k * nk.x, k1 = kv.y * inv_k * nk.y, k2 = kv.z * inv_k * nk.z, k3 = kv.w * inv_k * nk.w;
        reinterpret_cast<half2*>(kh + ho)[0] = __float22half2_rn(make_float2(k0 * cv.x - k1 * sv.x, k0 * sv.x + k1 * cv.x));
        reinterpret_cast<half2*>(kh + ho)[1] = __float22half2_rn(make_float2(k2 * cv.z - k3 * sv.z, k2 * sv.z + k3 * cv.z));
    }
}

extern "C" __global__ void rad_flux_v_to_h16_t32_cu_k(
    const float* __restrict__ v, half* __restrict__ vh_t,
    int seq_len, int seq_pad, int n_head, int dh)
{
    int tile = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    int k_base = tile * 32;
    if (k_base >= seq_pad || h >= n_head) return;
    __shared__ half sm[32][130];
    int d4 = dh >> 2;
    int total4 = 32 * d4;
    for (int idx = tid; idx < total4; idx += 256) {
        int tk = idx / d4;
        int c4 = idx - tk * d4;
        int d = c4 << 2;
        int gt = k_base + tk;
        if (gt < seq_len) {
            float4 fv = *reinterpret_cast<const float4*>(v + ((size_t)gt * n_head + h) * (size_t)dh + d);
            half2 h01 = __float22half2_rn(make_float2(fv.x, fv.y));
            half2 h23 = __float22half2_rn(make_float2(fv.z, fv.w));
            *reinterpret_cast<half2*>(&sm[tk][d + 0]) = h01;
            *reinterpret_cast<half2*>(&sm[tk][d + 2]) = h23;
        } else {
            half2 z2 = __float2half2_rn(0.0f);
            *reinterpret_cast<half2*>(&sm[tk][d + 0]) = z2;
            *reinterpret_cast<half2*>(&sm[tk][d + 2]) = z2;
        }
    }
    __syncthreads();
    half* dst_base = vh_t + ((size_t)h * seq_pad + k_base) * (size_t)dh;
    int total8 = dh * 4;
    for (int idx = tid; idx < total8; idx += 256) {
        int d = idx >> 2;
        int t8 = (idx & 3) << 3;
        half pack[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) pack[j] = sm[t8 + j][d];
        *reinterpret_cast<uint4*>(dst_base + (size_t)d * 32u + t8) = *reinterpret_cast<const uint4*>(pack);
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void fa2_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void rad_flux_mat_to_h16_cu_k(
    const float* __restrict__ src, half* __restrict__ dst,
    int seq_len, int seq_pad, int n_head, int dh, float scale)
{
    int tok = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (tok >= seq_pad || h >= n_head || lane >= (dh >> 2)) return;
    half2* d2 = reinterpret_cast<half2*>(dst + ((size_t)h * seq_pad + tok) * (size_t)dh + (size_t)lane * 4u);
    if (tok >= seq_len) {
        half2 z2 = __float2half2_rn(0.0f);
        d2[0] = z2; d2[1] = z2;
        return;
    }
    float4 fv = *reinterpret_cast<const float4*>(src + ((size_t)tok * n_head + h) * (size_t)dh + (size_t)lane * 4u);
    d2[0] = __float22half2_rn(make_float2(fv.x * scale, fv.y * scale));
    d2[1] = __float22half2_rn(make_float2(fv.z * scale, fv.w * scale));
}

template <int DH>
__global__ void __launch_bounds__(256) rad_flux_bidir_attn_fa2_t(
    const half* __restrict__ qh, const half* __restrict__ kh, const half* __restrict__ vh_t,
    float* __restrict__ out, int q_len, int q_pad, int kv_len, int kv_pad, int n_head, int is_causal)
{
    constexpr int DB = DH >> 4;
    constexpr int CB = DH >> 3;
    constexpr int D8 = DH >> 3;
    int h = blockIdx.x, q0 = blockIdx.y * 128;
    if (h >= n_head || q0 >= q_len) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    int stride_tok = n_head * DH;
    const half *qh_h = qh + (size_t)h * q_pad * (size_t)DH;
    const half *kh_h = kh + (size_t)h * kv_pad * (size_t)DH;
    const half *vh_h = vh_t + (size_t)h * kv_pad * (size_t)DH;
    int r0 = q0 + wid * 16 + gid, r1 = r0 + 8;
    uint32_t q_reg[DB][4];
    #pragma unroll
    for (int db = 0; db < DB; ++db) {
        int c0 = db * 16 + tid4 * 2, c1 = c0 + 8;
        if (r0 < q_len) {
            q_reg[db][0] = *reinterpret_cast<const uint32_t*>(qh_h + (size_t)r0 * (size_t)DH + c0);
            q_reg[db][2] = *reinterpret_cast<const uint32_t*>(qh_h + (size_t)r0 * (size_t)DH + c1);
        } else { q_reg[db][0] = 0u; q_reg[db][2] = 0u; }
        if (r1 < q_len) {
            q_reg[db][1] = *reinterpret_cast<const uint32_t*>(qh_h + (size_t)r1 * (size_t)DH + c0);
            q_reg[db][3] = *reinterpret_cast<const uint32_t*>(qh_h + (size_t)r1 * (size_t)DH + c1);
        } else { q_reg[db][1] = 0u; q_reg[db][3] = 0u; }
    }
    float o[CB][4];
    #pragma unroll
    for (int cb = 0; cb < CB; ++cb) { o[cb][0] = 0.0f; o[cb][1] = 0.0f; o[cb][2] = 0.0f; o[cb][3] = 0.0f; }
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    __shared__ alignas(16) half sm_k[2][32][DH + 8];
    __shared__ alignas(16) half sm_vt[2][DH][40];
    auto load_kv_async = [&](int buf, int k_base) {
        #pragma unroll
        for (int it = 0; it < (32 * D8) / 256; ++it) {
            int idx8 = it * 256 + tid;
            int r = idx8 / D8, d = (idx8 % D8) * 8;
            uint32_t dst_s = (uint32_t)__cvta_generic_to_shared(&sm_k[buf][r][d]);
            const void* src_g = kh_h + (size_t)(k_base + r) * (size_t)DH + d;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst_s), "l"(src_g));
        }
        #pragma unroll
        for (int it = 0; it < (DH * 4) / 256; ++it) {
            int idx8 = it * 256 + tid;
            int d = idx8 >> 2, t8 = (idx8 & 3) << 3;
            uint32_t dst_s = (uint32_t)__cvta_generic_to_shared(&sm_vt[buf][d][t8]);
            const void* src_g = vh_h + (size_t)k_base * (size_t)DH + (size_t)d * 32u + t8;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst_s), "l"(src_g));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    int k_lim = is_causal ? min(kv_len, q0 + 128) : kv_len;
    int n_tiles = (k_lim + 31) >> 5;
    if (n_tiles > 0) {
        load_kv_async(0, 0);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
    }
    for (int tile = 0; tile < n_tiles; ++tile) {
        int cur = tile & 1, nxt = cur ^ 1;
        int k0 = tile * 32;
        if (tile + 1 < n_tiles) load_kv_async(nxt, k0 + 32);
        float s[4][4];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) { s[nb][0] = 0.0f; s[nb][1] = 0.0f; s[nb][2] = 0.0f; s[nb][3] = 0.0f; }
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            int c0 = db * 16 + tid4 * 2, c1 = c0 + 8;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int kn = nb * 8 + gid;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_k[cur][kn][c0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_k[cur][kn][c1]);
                fa2_mma_m16n8k16(s[nb][0], s[nb][1], s[nb][2], s[nb][3], q_reg[db][0], q_reg[db][1], q_reg[db][2], q_reg[db][3], b0, b1);
            }
        }
        if (is_causal || k0 + 32 > kv_len) {
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int kc0 = k0 + nb * 8 + tid4 * 2;
                if (kc0 >= kv_len || (is_causal && kc0 > r0)) s[nb][0] = -1e30f;
                if (kc0 + 1 >= kv_len || (is_causal && kc0 + 1 > r0)) s[nb][1] = -1e30f;
                if (kc0 >= kv_len || (is_causal && kc0 > r1)) s[nb][2] = -1e30f;
                if (kc0 + 1 >= kv_len || (is_causal && kc0 + 1 > r1)) s[nb][3] = -1e30f;
            }
        }
        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
            rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1)); rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1)); rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
        float eo0 = (m0 > -1e29f) ? ((mn0 > m0) ? exp2f(m0 - mn0) : 1.0f) : 0.0f;
        float eo1 = (m1 > -1e29f) ? ((mn1 > m1) ? exp2f(m1 - mn1) : 1.0f) : 0.0f;
        if (eo0 != 1.0f) {
            #pragma unroll
            for (int cb = 0; cb < CB; ++cb) { o[cb][0] *= eo0; o[cb][1] *= eo0; }
        }
        if (eo1 != 1.0f) {
            #pragma unroll
            for (int cb = 0; cb < CB; ++cb) { o[cb][2] *= eo1; o[cb][3] *= eo1; }
        }
        uint32_t pa[2][4];
        float ls0 = 0.0f, ls1 = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float p0 = (s[nb][0] > -1e20f) ? exp2f(s[nb][0] - mn0) : 0.0f;
            float p1 = (s[nb][1] > -1e20f) ? exp2f(s[nb][1] - mn0) : 0.0f;
            float p2 = (s[nb][2] > -1e20f) ? exp2f(s[nb][2] - mn1) : 0.0f;
            float p3 = (s[nb][3] > -1e20f) ? exp2f(s[nb][3] - mn1) : 0.0f;
            ls0 += p0 + p1; ls1 += p2 + p3;
            half2 h01 = __float22half2_rn(make_float2(p0, p1)), h23 = __float22half2_rn(make_float2(p2, p3));
            uint32_t u01 = *reinterpret_cast<uint32_t*>(&h01), u23 = *reinterpret_cast<uint32_t*>(&h23);
            if ((nb & 1) == 0) { pa[nb >> 1][0] = u01; pa[nb >> 1][1] = u23; }
            else { pa[nb >> 1][2] = u01; pa[nb >> 1][3] = u23; }
        }
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1); ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1); ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
        l0 = l0 * eo0 + ls0; l1 = l1 * eo1 + ls1; m0 = mn0; m1 = mn1;
        #pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            int vn = cb * 8 + gid;
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&sm_vt[cur][vn][tid4 * 2]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&sm_vt[cur][vn][8 + tid4 * 2]);
            fa2_mma_m16n8k16(o[cb][0], o[cb][1], o[cb][2], o[cb][3], pa[0][0], pa[0][1], pa[0][2], pa[0][3], b00, b01);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&sm_vt[cur][vn][16 + tid4 * 2]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&sm_vt[cur][vn][24 + tid4 * 2]);
            fa2_mma_m16n8k16(o[cb][0], o[cb][1], o[cb][2], o[cb][3], pa[1][0], pa[1][1], pa[1][2], pa[1][3], b10, b11);
        }
        if (tile + 1 < n_tiles) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }
    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f, inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (r0 < q_len) {
        float* o0p = out + (size_t)r0 * stride_tok + (size_t)h * (size_t)DH;
        #pragma unroll
        for (int cb = 0; cb < CB; ++cb) *reinterpret_cast<float2*>(o0p + cb * 8 + tid4 * 2) = make_float2(o[cb][0] * inv0, o[cb][1] * inv0);
    }
    if (r1 < q_len) {
        float* o1p = out + (size_t)r1 * stride_tok + (size_t)h * (size_t)DH;
        #pragma unroll
        for (int cb = 0; cb < CB; ++cb) *reinterpret_cast<float2*>(o1p + cb * 8 + tid4 * 2) = make_float2(o[cb][2] * inv1, o[cb][3] * inv1);
    }
}
#endif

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

static void* g_cu_fa2_qkv = nullptr;
static size_t g_cu_fa2_qkv_cap = 0;
static const void* g_cu_fa2_qk_tag = nullptr;
static int g_cu_fa2_seq = 0;
static int g_cu_fa2_heads = 0;
static int g_cu_fa2_dh = 0;

extern "C" {

int rad_flux_adaln_mod(void* s_v, const float* x, const float* mod_vec, float* y, int dim, int seq_len, float eps, int mode) {
    cudaStream_t s = (cudaStream_t)s_v;
    rad_flux_adaln_mod_k<<<dim3(seq_len), dim3(256), 0, s>>>(x, mod_vec, y, dim, seq_len, eps, mode);
    return 0;
}
int rad_flux_gated_res_add(void* s_v, float* x, const float* a, const float* b_in, const float* gate, int dim, int seq_len) {
    cudaStream_t s = (cudaStream_t)s_v;
    int use_tanh = (dim < 0) ? 1 : 0;
    int d = use_tanh ? -dim : dim;
    int d4 = d >> 2;
    rad_flux_gated_res_add_k<<<dim3((d4 + 255) / 256, seq_len), dim3(256), 0, s>>>(x, a, b_in, gate, d, seq_len, use_tanh);
    return 0;
}
extern "C" void rad_cu_set_flux_mode(int v);
extern "C" int rad_cu_alloc_xi8(const void* xq, int k, int b, int8_t** out_xi8, float** out_sx);
extern "C" int rad_cu_consume_i32_tag(const void* ptr, const float** out_sw, const float** out_sx);
int rad_flux_qk_norm_rope(void* s_v, float* q, float* k, const float* norm_q, const float* norm_k, const float* cos_tbl, const float* sin_tbl, int seq_len, int n_head, int dh, float eps) {
    rad_cu_set_flux_mode(1);
    cudaStream_t s = (cudaStream_t)s_v;
    if (norm_q == nullptr) {
        g_cu_fa2_qk_tag = nullptr;
        rad_flux_qk_norm_rope_k<<<dim3(n_head, seq_len), dim3(32), 0, s>>>(q, k, norm_q, norm_k, cos_tbl, sin_tbl, seq_len, n_head, dh, eps);
        return 0;
    }
    bool force_inplace = (eps < 0.0f);
    if (force_inplace) eps = -eps;
    if (!force_inplace && (dh == 128 || dh == 64)) {
        int seq_pad = (seq_len + 31) & ~31;
        size_t one = (size_t)n_head * (size_t)seq_pad * (size_t)dh * sizeof(half);
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_cu_buf(g_cu_fa2_qkv, g_cu_fa2_qkv_cap, one * 3u));
        rad_flux_qk_norm_rope_to_h16_cu_k<<<dim3(n_head, seq_pad), dim3(32), 0, s>>>(
            q, k, norm_q, norm_k, cos_tbl, sin_tbl, reinterpret_cast<half*>(base), reinterpret_cast<half*>(base + one), seq_len, seq_pad, n_head, dh, eps);
        g_cu_fa2_qk_tag = q; g_cu_fa2_seq = seq_len; g_cu_fa2_heads = n_head; g_cu_fa2_dh = dh;
        return 0;
    }
    g_cu_fa2_qk_tag = nullptr;
    rad_flux_qk_norm_rope_k<<<dim3(n_head, seq_len), dim3(32), 0, s>>>(q, k, norm_q, norm_k, cos_tbl, sin_tbl, seq_len, n_head, dh, eps);
    return 0;
}
int rad_flux_bidir_attn(void* s_v, const float* q, const float* k, const float* v, float* out, int seq_len, int n_head, int dh) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (dh == 128 || dh == 64) {
        int seq_pad = (seq_len + 31) & ~31;
        size_t one = (size_t)n_head * (size_t)seq_pad * (size_t)dh * sizeof(half);
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_cu_buf(g_cu_fa2_qkv, g_cu_fa2_qkv_cap, one * 3u));
        half* qh = reinterpret_cast<half*>(base);
        half* kh = reinterpret_cast<half*>(base + one);
        half* vh = reinterpret_cast<half*>(base + one * 2u);
        bool qk_ready = (g_cu_fa2_qk_tag == q && g_cu_fa2_seq == seq_len && g_cu_fa2_heads == n_head && g_cu_fa2_dh == dh);
        g_cu_fa2_qk_tag = nullptr;
        if (!qk_ready) {
            rad_flux_qkv_to_h16_k<<<dim3(seq_pad, n_head, 2), dim3(32), 0, s>>>(q, k, v, qh, kh, vh, seq_len, seq_pad, n_head, dh);
        }
        rad_flux_v_to_h16_t32_cu_k<<<dim3(seq_pad >> 5, n_head), dim3(256), 0, s>>>(v, vh, seq_len, seq_pad, n_head, dh);
        if (dh == 128) rad_flux_bidir_attn_fa2_t<128><<<dim3(n_head, (seq_len + 127) / 128), dim3(256), 0, s>>>(qh, kh, vh, out, seq_len, seq_pad, seq_len, seq_pad, n_head, 0);
        else rad_flux_bidir_attn_fa2_t<64><<<dim3(n_head, (seq_len + 127) / 128), dim3(256), 0, s>>>(qh, kh, vh, out, seq_len, seq_pad, seq_len, seq_pad, n_head, 0);
        return 0;
    }
    g_cu_fa2_qk_tag = nullptr;
    rad_flux_bidir_attn_scalar_k<<<dim3(n_head, seq_len), dim3(128), 0, s>>>(q, k, v, out, seq_len, seq_len, n_head, dh, 0);
    return 0;
}
int rad_flux_cross_attn(void* s_v, const float* q, const float* k, const float* v, float* out, int q_len, int kv_len, int n_head, int dh, int is_causal) {
    cudaStream_t s = (cudaStream_t)s_v;
    g_cu_fa2_qk_tag = nullptr;
    if (dh == 128 || dh == 64) {
        int q_pad = (q_len + 31) & ~31;
        int kv_pad = (kv_len + 31) & ~31;
        size_t q_bytes = (size_t)n_head * (size_t)q_pad * (size_t)dh * sizeof(half);
        size_t kv_bytes = (size_t)n_head * (size_t)kv_pad * (size_t)dh * sizeof(half);
        uint8_t* base = reinterpret_cast<uint8_t*>(grow_cu_buf(g_cu_fa2_qkv, g_cu_fa2_qkv_cap, q_bytes + kv_bytes * 2u));
        half* qh = reinterpret_cast<half*>(base);
        half* kh = reinterpret_cast<half*>(base + q_bytes);
        half* vh = reinterpret_cast<half*>(base + q_bytes + kv_bytes);
        float qsc = (1.0f / sqrtf((float)dh)) * LOG2E_CU;
        rad_flux_mat_to_h16_cu_k<<<dim3(q_pad, n_head), dim3(32), 0, s>>>(q, qh, q_len, q_pad, n_head, dh, qsc);
        rad_flux_mat_to_h16_cu_k<<<dim3(kv_pad, n_head), dim3(32), 0, s>>>(k, kh, kv_len, kv_pad, n_head, dh, 1.0f);
        rad_flux_v_to_h16_t32_cu_k<<<dim3(kv_pad >> 5, n_head), dim3(256), 0, s>>>(v, vh, kv_len, kv_pad, n_head, dh);
        if (dh == 128) rad_flux_bidir_attn_fa2_t<128><<<dim3(n_head, (q_len + 127) / 128), dim3(256), 0, s>>>(qh, kh, vh, out, q_len, q_pad, kv_len, kv_pad, n_head, is_causal);
        else rad_flux_bidir_attn_fa2_t<64><<<dim3(n_head, (q_len + 127) / 128), dim3(256), 0, s>>>(qh, kh, vh, out, q_len, q_pad, kv_len, kv_pad, n_head, is_causal);
        return 0;
    }
    if (dh > 0 && dh <= 512) {
        rad_flux_bidir_attn_scalar_k<<<dim3(n_head, q_len), dim3(128), 0, s>>>(q, k, v, out, q_len, kv_len, n_head, dh, is_causal);
        return 0;
    }
    return -1;
}
int rad_flux_vec_op(void* s_v, const float* a, const float* b, float* y, int n, int op) {
    cudaStream_t s = (cudaStream_t)s_v;
    rad_flux_vec_op_k<<<dim3((n + 255) / 256), dim3(256), 0, s>>>(a, b, y, n, op);
    return 0;
}
int rad_vae_rmsnorm_silu(void* s_v, const float* x, const float* gamma, float* y, int c, int h, int w_sp, int do_silu) {
    cudaStream_t s = (cudaStream_t)s_v;
    int hw = h * w_sp;
    int n_thr = ((hw & 3) == 0) ? (hw >> 2) : hw;
    rad_vae_rmsnorm_silu_k<<<dim3((n_thr + 255) / 256), dim3(256), 0, s>>>(x, gamma, y, c, hw, do_silu);
    return 0;
}
int rad_vae_dup_up2x_add(void* s_v, const float* x, float* y, int c_in, int c_out, int h, int w_sp, int factor_t) {
    cudaStream_t s = (cudaStream_t)s_v;
    rad_vae_dup_up2x_add_k<<<dim3((w_sp * 2 + 15) / 16, (h * 2 + 15) / 16, c_out), dim3(16, 16), 0, s>>>(x, y, c_in, c_out, h, w_sp, factor_t);
    return 0;
}
struct CuVaeW8Entry {
    int8_t* w;
    float* sw;
};

static std::unordered_map<const void*, CuVaeW8Entry> g_cu_vae_wi8_cache;
static void* g_cu_vae_xi8 = nullptr;
static size_t g_cu_vae_xi8_cap = 0;
static void* g_cu_vae_sx = nullptr;
static size_t g_cu_vae_sx_cap = 0;
static void* g_cu_vae_ci32 = nullptr;
static size_t g_cu_vae_ci32_cap = 0;

extern "C" void rad_cu_invalidate_xi8(const void* xq);

extern "C" void rad_cu_vae_i8_cache_clear() {
    g_cu_fa2_qk_tag = nullptr;
    for (auto& kv : g_cu_vae_wi8_cache) {
        if (kv.second.w) cudaFree(kv.second.w);
        if (kv.second.sw) cudaFree(kv.second.sw);
    }
    g_cu_vae_wi8_cache.clear();
}

extern "C" __global__ void cu_vae_pack_w_i8_k(const float* __restrict__ w, int8_t* __restrict__ wi8, float* __restrict__ sw, int cout, int k_raw, int k_pad) {
    int co = blockIdx.x;
    if (co >= cout) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const float* wr = w + (size_t)co * k_raw;
    float amax = 0.0f;
    for (int i = tid; i < k_raw; i += 128) amax = fmaxf(amax, fabsf(wr[i]));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor_sync(0xFFFFFFFFu, g, 2));
        g = fmaxf(g, __shfl_xor_sync(0xFFFFFFFFu, g, 1));
        if (lane == 0) {
            sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f;
            sw[co] = g * (1.0f / 127.0f);
        }
    }
    __syncthreads();
    float inv = sm[0];
    int8_t* dst = wi8 + (size_t)co * k_pad;
    for (int i = tid; i < k_pad; i += 128) {
        if (i < k_raw) {
            int q = __float2int_rn(wr[i] * inv);
            dst[i] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
        } else {
            dst[i] = 0;
        }
    }
}

extern "C" __global__ void cu_vae_im2col_i8_k(
    const float* __restrict__ x, int8_t* __restrict__ xi8, float* __restrict__ sx,
    int cin, int hin, int win, int wout, int kh, int kw, int stride, int pad,
    int y0, int spix, int k_raw, int k_pad)
{
    int p = blockIdx.x;
    if (p >= spix) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int oy = y0 + p / wout;
    int ox = p % wout;
    int khw = kh * kw;
    size_t hw = (size_t)hin * win;
    float amax = 0.0f;
    for (int k = tid; k < k_raw; k += 128) {
        int ci = k / khw;
        int rem = k - ci * khw;
        int ky = rem / kw;
        int kx = rem - ky * kw;
        int iy = oy * stride + ky - pad;
        int ix = ox * stride + kx - pad;
        float v = (iy >= 0 && iy < hin && ix >= 0 && ix < win) ? x[(size_t)ci * hw + (size_t)iy * win + ix] : 0.0f;
        amax = fmaxf(amax, fabsf(v));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float g = (lane < 4) ? sm[lane] : 0.0f;
        g = fmaxf(g, __shfl_xor_sync(0xFFFFFFFFu, g, 2));
        g = fmaxf(g, __shfl_xor_sync(0xFFFFFFFFu, g, 1));
        if (lane == 0) {
            sm[0] = (g > 1e-8f) ? (127.0f / g) : 0.0f;
            sx[p] = g * (1.0f / 127.0f);
        }
    }
    __syncthreads();
    float inv = sm[0];
    int8_t* dst = xi8 + (size_t)p * k_pad;
    for (int k = tid; k < k_pad; k += 128) {
        if (k < k_raw) {
            int ci = k / khw;
            int rem = k - ci * khw;
            int ky = rem / kw;
            int kx = rem - ky * kw;
            int iy = oy * stride + ky - pad;
            int ix = ox * stride + kx - pad;
            float v = (iy >= 0 && iy < hin && ix >= 0 && ix < win) ? x[(size_t)ci * hw + (size_t)iy * win + ix] : 0.0f;
            int q = __float2int_rn(v * inv);
            dst[k] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
        } else {
            dst[k] = 0;
        }
    }
}

extern "C" __global__ void cu_vae_im2col_3x3_i8_k(
    const float* __restrict__ x, int8_t* __restrict__ xi8, float* __restrict__ sx,
    int cin, int hin, int win, int wout, int y0, int k_raw, int k_pad)
{
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int ox0 = blockIdx.x * 32, oy = y0 + blockIdx.y;
    int ox = ox0 + lane, n_px = min(32, wout - ox0);
    int p0 = blockIdx.y * wout + ox0;
    size_t hw = (size_t)hin * win;
    __shared__ float sm_r[4][3][34];
    __shared__ float sm_am[4][32];
    __shared__ int8_t sm_t[32][36];
    auto load3 = [&](int w, int ci) {
        size_t cb = (size_t)ci * hw;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            int iy = oy + r - 1;
            bool vy = (iy >= 0 && iy < hin);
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
        if (ci < cin) {
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                am = fmaxf(am, fmaxf(fabsf(sm_r[warp][r][lane]), fmaxf(fabsf(sm_r[warp][r][lane + 1]), fabsf(sm_r[warp][r][lane + 2]))));
            }
        }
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
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    int q = __float2int_rn(sm_r[warp][r][lane + c] * inv);
                    sm_t[lane][base + r * 3 + c] = (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
                }
            }
        }
        __syncthreads();
        int n_ch = min(4, cin - c0), n_k = n_ch * 9, k_off = c0 * 9;
        for (int px = warp; px < n_px; px += 4) {
            int8_t* dst = xi8 + (size_t)(p0 + px) * k_pad + k_off;
            if (lane < n_k) dst[lane] = sm_t[px][lane];
            if (lane + 32 < n_k) dst[lane + 32] = sm_t[px][lane + 32];
        }
        __syncthreads();
    }
    if (k_pad > k_raw) {
        for (int px = warp; px < n_px; px += 4) {
            int8_t* dst = xi8 + (size_t)(p0 + px) * k_pad;
            for (int k = k_raw + lane; k < k_pad; k += 32) dst[k] = 0;
        }
    }
}

extern "C" __global__ void cu_vae_i32_hwc_to_chw_bias_k(
    const int32_t* __restrict__ c_hwc, const float* __restrict__ sw, const float* __restrict__ sx,
    const float* __restrict__ bias, float* __restrict__ y_chw,
    int cout, int hout, int wout, int y0, int sh, int has_bias)
{
    __shared__ float tile[32][33];
    int co0 = blockIdx.x * 32, p0 = blockIdx.y * 32;
    int tx = threadIdx.x, ty = threadIdx.y;
    int spix = sh * wout;
    int co_r = co0 + tx;
    float sw_v = (co_r < cout) ? sw[co_r] : 0.0f;
    float bi_v = (has_bias && co_r < cout) ? bias[co_r] : 0.0f;
    for (int j = ty; j < 32; j += 8) {
        int p = p0 + j;
        tile[j][tx] = (co_r < cout && p < spix) ? ((float)c_hwc[(size_t)p * cout + co_r] * sw_v * sx[p] + bi_v) : 0.0f;
    }
    __syncthreads();
    int p_w = p0 + tx;
    size_t hw = (size_t)hout * wout, y_base = (size_t)y0 * wout;
    for (int j = ty; j < 32; j += 8) {
        int co = co0 + j;
        if (co < cout && p_w < spix) y_chw[(size_t)co * hw + y_base + p_w] = tile[tx][j];
    }
}

static CuVaeW8Entry get_cu_vae_wi8(cudaStream_t s, const float* w, int cout, int k_raw, int k_pad) {
    auto it = g_cu_vae_wi8_cache.find(w);
    if (it != g_cu_vae_wi8_cache.end()) return it->second;
    int8_t* wi8 = nullptr;
    float* sw = nullptr;
    cudaMalloc(&wi8, (size_t)cout * k_pad);
    cudaMalloc(&sw, (size_t)cout * sizeof(float));
    cu_vae_pack_w_i8_k<<<cout, 128, 0, s>>>(w, wi8, sw, cout, k_raw, k_pad);
    CuVaeW8Entry ent{wi8, sw};
    g_cu_vae_wi8_cache[w] = ent;
    return ent;
}

__global__ void rad_flux_swiglu_to_i8_cu_k(
    const void* __restrict__ x_in,
    const float* __restrict__ sw,
    const float* __restrict__ sx_in,
    int8_t* __restrict__ xi8,
    float* __restrict__ sx_out,
    float* __restrict__ out_f32,
    int inner_dim,
    int seq_len,
    int write_i8,
    int is_i32)
{
    int row = blockIdx.x;
    if (row >= seq_len) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    __shared__ half sm_act[16384];
    __shared__ float sm_red[8];
    float sx_r = is_i32 ? sx_in[row] : 1.0f;
    size_t base = (size_t)row * (size_t)(inner_dim * 2);
    float mx = 0.0f;
    for (int c = tid; c < inner_dim; c += 256) {
        float g, u;
        if (is_i32) {
            const int32_t* xi = reinterpret_cast<const int32_t*>(x_in);
            g = (float)xi[base + c] * (sw[c] * sx_r);
            u = (float)xi[base + inner_dim + c] * (sw[inner_dim + c] * sx_r);
        } else {
            const float* xf = reinterpret_cast<const float*>(x_in);
            g = xf[base + c];
            u = xf[base + inner_dim + c];
        }
        float act = (g / (1.0f + expf(-g))) * u;
        if (!write_i8) {
            out_f32[(size_t)row * inner_dim + c] = act;
        } else {
            if (act > 65000.0f) act = 65000.0f;
            else if (act < -65000.0f) act = -65000.0f;
            sm_act[c] = __float2half(act);
            mx = fmaxf(mx, fabsf(act));
        }
    }
    if (!write_i8) return;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0) sm_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            sm_red[0] = (m > 1e-8f) ? (127.0f / m) : 0.0f;
            sx_out[row] = (m > 1e-8f) ? (m * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    float inv = sm_red[0];
    int8_t* dst = xi8 + (size_t)row * inner_dim;
    for (int c = tid; c < inner_dim; c += 256) {
        int q = __float2int_rn(__half2float(sm_act[c]) * inv);
        if (q > 127) q = 127; else if (q < -127) q = -127;
        dst[c] = (int8_t)q;
    }
}

static __device__ __forceinline__ int8_t cu_q_i8_f(float f, float inv) {
    int q = __float2int_rn(f * inv);
    return (int8_t)(q > 127 ? 127 : (q < -127 ? -127 : q));
}

__global__ void rad_cu_f32_to_i8_row_k(const float* __restrict__ x, int8_t* __restrict__ xi8, float* __restrict__ sx, int k, int b) {
    int row = blockIdx.x;
    if (row >= b) return;
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int k4 = k >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * k);
    float mx = 0.0f;
    for (int i = tid; i < k4; i += 256) {
        float4 v = x4[i];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            sm[0] = (m > 1e-8f) ? (127.0f / m) : 0.0f;
            sx[row] = (m > 1e-8f) ? (m * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    float inv = sm[0];
    char4* dst = reinterpret_cast<char4*>(xi8 + (size_t)row * k);
    for (int i = tid; i < k4; i += 256) {
        float4 v = x4[i];
        dst[i] = make_char4(cu_q_i8_f(v.x, inv), cu_q_i8_f(v.y, inv), cu_q_i8_f(v.z, inv), cu_q_i8_f(v.w, inv));
    }
}

int rad_cu_f32_to_i8_row_launch(void* s_v, const float* x, int8_t* xi8, float* sx, int k, int b) {
    rad_cu_f32_to_i8_row_k<<<dim3(b), dim3(256), 0, (cudaStream_t)s_v>>>(x, xi8, sx, k, b);
    return 0;
}

int rad_flux_swiglu_split(void* s_v, const float* x, float* out_f32, void* out_q8, int inner_dim, int seq_len, int write_q8) {
    cudaStream_t s = (cudaStream_t)s_v;
    const float* sw = nullptr;
    const float* sx_in = nullptr;
    int is_i32 = rad_cu_consume_i32_tag(x, &sw, &sx_in);
    if ((is_i32 || (write_q8 != 0 && seq_len >= 64)) && inner_dim <= 16384 && (inner_dim & 31) == 0) {
        int do_i8 = (write_q8 != 0 && seq_len >= 64) ? 1 : 0;
        int8_t* xi8 = nullptr;
        float* sx_out = nullptr;
        if (do_i8) rad_cu_alloc_xi8(out_q8, inner_dim, seq_len, &xi8, &sx_out);
        else if (write_q8 != 0) rad_cu_invalidate_xi8(out_q8);
        rad_flux_swiglu_to_i8_cu_k<<<dim3(seq_len), dim3(256), 0, s>>>(x, sw, sx_in, xi8, sx_out, out_f32, inner_dim, seq_len, do_i8, is_i32);
        return 0;
    }
    if (write_q8 != 0) rad_cu_invalidate_xi8(out_q8);
    int nblk = inner_dim >> 5;
    rad_flux_swiglu_split_k<<<dim3((nblk + 3) / 4, seq_len), dim3(128), 0, s>>>(x, out_f32, reinterpret_cast<q8_1_blk_cu*>(out_q8), inner_dim, seq_len, write_q8);
    return 0;
}
int rad_flux_silu(void* s_v, const float* x, float* y, int n) {
    cudaStream_t s = (cudaStream_t)s_v;
    rad_flux_silu_k<<<dim3((n + 255) / 256), dim3(256), 0, s>>>(x, y, n);
    return 0;
}
int rad_flux_euler_step(void* s_v, float* latents, const float* vel, float dt, int n) {
    cudaStream_t s = (cudaStream_t)s_v;
    rad_flux_euler_step_k<<<dim3((n + 255) / 256), dim3(256), 0, s>>>(latents, vel, dt, n);
    return 0;
}
int rad_vae_groupnorm_silu(void* s_v, const float* x, const float* w, const float* b, float* y, int c, int h, int w_sp, int groups, float eps, int do_silu) {
    cudaStream_t s = (cudaStream_t)s_v;
    int hw = h * w_sp;
    if ((hw & 3) == 0 && groups > 0 && (c % groups) == 0 && hw >= 256) {
        int chunks = 16;
        float2* partial = reinterpret_cast<float2*>(grow_cu_buf(g_cu_gn_part, g_cu_gn_part_cap, (size_t)groups * chunks * sizeof(float2)));
        float2* stats = reinterpret_cast<float2*>(grow_cu_buf(g_cu_gn_stat, g_cu_gn_stat_cap, (size_t)groups * sizeof(float2)));
        rad_vae_gn_stats_p1_k<<<dim3(chunks, groups), dim3(256), 0, s>>>(x, partial, c, hw, groups, chunks);
        rad_vae_gn_stats_reduce_k<<<dim3(groups), dim3(32), 0, s>>>(partial, stats, c, hw, groups, chunks);
        rad_vae_gn_apply_p2_k<<<dim3(((hw >> 2) + 15) / 16, (c + 15) / 16), dim3(16, 16), 0, s>>>(x, w, b, stats, y, c, hw, groups, eps, do_silu);
        return 0;
    }
    rad_vae_groupnorm_silu_k<<<dim3(groups), dim3(256), 0, s>>>(x, w, b, y, c, h, w_sp, groups, eps, do_silu);
    return 0;
}
int rad_vae_conv2d(void* s_v, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    rad_cu_set_flux_mode(0);
    cudaStream_t s = (cudaStream_t)s_v;
    int k_raw = cin * kh * kw;
    if (cout >= 64 && (cout & 3) == 0 && (hout * wout) >= 256 && k_raw >= 128) {
        int k_pad = (k_raw + 31) & ~31;
        CuVaeW8Entry we = get_cu_vae_wi8(s, weight, cout, k_raw, k_pad);
        int max_rows = 65536 / (wout > 0 ? wout : 1);
        if (max_rows < 1) max_rows = 1;
        if (max_rows > hout) max_rows = hout;
        size_t max_pix = (size_t)max_rows * wout;
        int8_t* xi8 = reinterpret_cast<int8_t*>(grow_cu_buf(g_cu_vae_xi8, g_cu_vae_xi8_cap, max_pix * k_pad));
        float* sx = reinterpret_cast<float*>(grow_cu_buf(g_cu_vae_sx, g_cu_vae_sx_cap, max_pix * sizeof(float)));
        int32_t* ci32 = reinterpret_cast<int32_t*>(grow_cu_buf(g_cu_vae_ci32, g_cu_vae_ci32_cap, max_pix * cout * sizeof(int32_t)));
        cublasHandle_t h = rad_cuda_cublas_handle(s);
        int32_t alpha_i = 1;
        int32_t beta_i = 0;
        for (int y0 = 0; y0 < hout; y0 += max_rows) {
            int sh = hout - y0;
            if (sh > max_rows) sh = max_rows;
            int spix = sh * wout;
            if (kh == 3 && kw == 3 && stride == 1 && pad == 1) {
                cu_vae_im2col_3x3_i8_k<<<dim3((wout + 31) / 32, sh), dim3(128), 0, s>>>(x, xi8, sx, cin, hin, win, wout, y0, k_raw, k_pad);
            } else {
                cu_vae_im2col_i8_k<<<spix, 128, 0, s>>>(x, xi8, sx, cin, hin, win, wout, kh, kw, stride, pad, y0, spix, k_raw, k_pad);
            }
            cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                cout, spix, k_pad,
                &alpha_i,
                we.w, CUDA_R_8I, k_pad,
                xi8, CUDA_R_8I, k_pad,
                &beta_i,
                ci32, CUDA_R_32I, cout,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cu_vae_i32_hwc_to_chw_bias_k<<<dim3((cout + 31) / 32, (spix + 31) / 32), dim3(32, 8), 0, s>>>(
                ci32, we.sw, sx, bias, y, cout, hout, wout, y0, sh, bias != nullptr ? 1 : 0);
        }
        return 0;
    }
    if (cout >= 1 && (hout * wout) >= 64) {
        int k_pad = (k_raw + 15) & ~15;
        half* wh = get_cu_vae_wf16(s, weight, cout, k_raw, k_pad);
        int max_rows = 65536 / (wout > 0 ? wout : 1);
        if (max_rows < 1) max_rows = 1;
        if (max_rows > hout) max_rows = hout;
        size_t max_pix = (size_t)max_rows * wout;
        half* xh = reinterpret_cast<half*>(grow_cu_buf(g_cu_im2col, g_cu_im2col_cap, max_pix * k_pad * sizeof(half)));
        float* y_hwc = reinterpret_cast<float*>(grow_cu_buf(g_cu_y_hwc, g_cu_y_hwc_cap, max_pix * cout * sizeof(float)));
        cublasHandle_t h = rad_cuda_cublas_handle(s);
        float alpha = 1.0f;
        float beta = 0.0f;
        for (int y0 = 0; y0 < hout; y0 += max_rows) {
            int sh = hout - y0;
            if (sh > max_rows) sh = max_rows;
            int spix = sh * wout;
            rad_vae_im2col_f16_k<<<dim3((spix + 15) / 16, (k_pad + 15) / 16), dim3(16, 16), 0, s>>>(
                x, xh, cin, hin, win, hout, wout, kh, kw, stride, pad, y0, sh, k_raw, k_pad);
            cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N,
                cout, spix, k_pad,
                &alpha,
                wh, CUDA_R_16F, k_pad,
                xh, CUDA_R_16F, k_pad,
                &beta,
                y_hwc, CUDA_R_32F, cout,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            rad_vae_hwc_to_chw_bias_k<<<dim3((cout + 15) / 16, (spix + 15) / 16), dim3(16, 16), 0, s>>>(
                y_hwc, bias, y, cout, hout, wout, y0, sh, bias != nullptr ? 1 : 0);
        }
        return 0;
    }
    rad_vae_conv2d_k<<<dim3((wout + 15) / 16, (hout + 15) / 16, cout), dim3(16, 16), 0, s>>>(x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad);
    return 0;
}
int rad_vae_upsample2x(void* s_v, const float* x, float* y, int c, int h, int w) {
    cudaStream_t s = (cudaStream_t)s_v;
    rad_vae_upsample2x_k<<<dim3((w * 2 + 15) / 16, (h * 2 + 15) / 16, c), dim3(16, 16), 0, s>>>(x, y, c, h, w);
    return 0;
}
int rad_vae_mid_attn(void* s_v, const float* q, const float* k, const float* v, float* out, int c, int hw) {
    cudaStream_t s = (cudaStream_t)s_v;
    size_t chw = (size_t)c * hw;
    int q_blk = (hw > 1024) ? 1024 : hw;
    size_t scores_b = (size_t)hw * (size_t)q_blk * 4u;
    size_t probs_b = (size_t)hw * (size_t)q_blk * 2u;
    size_t qkv_b = chw * 2u * 3u;
    uint8_t* base = reinterpret_cast<uint8_t*>(grow_cu_buf(g_cu_mid_tmp, g_cu_mid_tmp_cap, qkv_b + scores_b + probs_b + 512u));
    half* qh = reinterpret_cast<half*>(base);
    half* kh = reinterpret_cast<half*>(base + chw * 2u);
    half* vh = reinterpret_cast<half*>(base + chw * 4u);
    float* scores = reinterpret_cast<float*>(base + ((qkv_b + 255u) & ~255u));
    half* probs = reinterpret_cast<half*>(reinterpret_cast<uint8_t*>(scores) + ((scores_b + 255u) & ~255u));
    size_t blk = (chw + 255u) / 256u;
    rad_vae_f32_to_f16_mat_k<<<(unsigned int)blk, 256, 0, s>>>(q, qh, chw);
    rad_vae_f32_to_f16_mat_k<<<(unsigned int)blk, 256, 0, s>>>(k, kh, chw);
    rad_vae_f32_to_f16_mat_k<<<(unsigned int)blk, 256, 0, s>>>(v, vh, chw);
    cublasHandle_t h = rad_cuda_cublas_handle(s);
    float alpha = 1.0f;
    float beta = 0.0f;
    float scale = 1.0f / sqrtf((float)c);
    for (int q0 = 0; q0 < hw; q0 += q_blk) {
        int qb = hw - q0;
        if (qb > q_blk) qb = q_blk;
        cublasGemmEx(
            h, CUBLAS_OP_N, CUBLAS_OP_T,
            hw, qb, c,
            &alpha,
            kh, CUDA_R_16F, hw,
            qh + q0, CUDA_R_16F, hw,
            &beta,
            scores, CUDA_R_32F, hw,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        rad_vae_softmax_rows_to_f16_k<<<dim3(qb), dim3(256), 0, s>>>(scores, probs, hw, scale);
        cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            qb, c, hw,
            &alpha,
            probs, CUDA_R_16F, hw,
            vh, CUDA_R_16F, hw,
            &beta,
            out + q0, CUDA_R_32F, hw,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    return 0;
}
int rad_vae_bn_unpatchify(void* s_v, const float* latents_seq, const float* bn_mean, const float* bn_var, float* out, int c_lat, int lh, int lw, float eps) {
    cudaStream_t s = (cudaStream_t)s_v;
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

int rad_vae_patchify_bn(void* s_v, const float* latents, const float* bn_mean, const float* bn_var, float* out_seq, int c_lat, int lh, int lw, float eps) {
    cudaStream_t s = (cudaStream_t)s_v;
    rad_vae_patchify_bn_k<<<dim3((lw * 2 + 15) / 16, (lh * 2 + 15) / 16, c_lat), dim3(16, 16), 0, s>>>(latents, bn_mean, bn_var, out_seq, c_lat, lh, lw, eps);
    return 0;
}
int rad_ace_snake_beta_2d(void* s_v, const float* x, const float* alpha, const float* inv_beta, float* y, int c, int hw) {
    cudaStream_t s = (cudaStream_t)s_v;
    size_t tot = (size_t)c * (size_t)hw;
    if (tot > 0) {
        rad_ace_snake_beta_2d_k<<<dim3((unsigned int)((tot + 255u) / 256u)), dim3(256), 0, s>>>(x, alpha, inv_beta, y, c, hw);
    }
    return 0;
}
int rad_ace_phase_upsample_add(void* s_v, const float* h_up, const float* sc, const float* bias, float* out, int cout, int t, int f, int t_up, int f_up, int st, int sf) {
    cudaStream_t s = (cudaStream_t)s_v;
    size_t tot = (size_t)cout * (size_t)(t * st) * (size_t)(f * sf);
    if (tot > 0) {
        rad_ace_phase_upsample_add_k<<<dim3((unsigned int)((tot + 255u) / 256u)), dim3(256), 0, s>>>(h_up, sc, bias, out, cout, t, f, t_up, f_up, st, sf);
    }
    return 0;
}
int rad_ace_kv_repeat(void* s_v, const float* src, float* dst, int seq, int n_heads, int n_kv_heads, int head_dim) {
    cudaStream_t s = (cudaStream_t)s_v;
    size_t tot = (size_t)seq * (size_t)n_heads * (size_t)head_dim;
    if (tot > 0) {
        rad_ace_kv_repeat_k<<<dim3((unsigned int)((tot + 255u) / 256u)), dim3(256), 0, s>>>(src, dst, seq, n_heads, n_kv_heads, head_dim);
    }
    return 0;
}
int rad_ace_reverse_rows(void* s_v, const float* src, float* dst, int seq, int dim) {
    cudaStream_t s = (cudaStream_t)s_v;
    size_t tot = (size_t)seq * (size_t)dim;
    if (tot > 0) {
        rad_ace_reverse_rows_k<<<dim3((unsigned int)((tot + 255u) / 256u)), dim3(256), 0, s>>>(src, dst, seq, dim);
    }
    return 0;
}
int rad_ace_orthoinj(void* s_v, float* x, float* write, const float* init_state, const float* scale, const float* decay, const int* d_pos, int rows, int h, int max_init_rows, float ortho_eps, int use_ortho, int use_init_state) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (rows > 0 && h > 0) {
        rad_ace_orthoinj_k<<<dim3((unsigned int)rows), dim3(256), 0, s>>>(x, write, init_state, scale, decay, d_pos, rows, h, max_init_rows, ortho_eps, use_ortho, use_init_state);
    }
    return 0;
}
int rad_ace_refiner_sdpa_add(void* s_v, float* dst_proj, const float* q_buf, const float* rf_key, const float* rf_val, int audio_start, int audio_len, int seq, int q_stride, int n_heads, int head_dim, int n_keys, float scale, int reverse) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (audio_len > 0 && n_heads > 0 && n_keys > 0) {
        rad_ace_refiner_sdpa_add_k<<<dim3((unsigned int)n_heads, (unsigned int)audio_len), dim3(256), 0, s>>>(dst_proj, q_buf, rf_key, rf_val, audio_start, audio_len, seq, q_stride, n_heads, head_dim, n_keys, scale, reverse);
    }
    return 0;
}
int rad_ace_conv2d_small_cout(void* s_v, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int kh, int kw, int pad) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (cout > 0 && cout <= 8 && hin > 0 && win > 0 && kh <= 7 && kw <= 7) {
        rad_ace_conv2d_small_cout_k<<<dim3((unsigned int)((win + 15) / 16), (unsigned int)((hin + 15) / 16)), dim3(16, 16), 0, s>>>(x, weight, bias, y, cin, cout, hin, win, kh, kw, pad);
        return 0;
    }
    return rad_vae_conv2d(s_v, x, weight, bias, y, cin, cout, hin, win, hin, win, kh, kw, 1, pad);
}
int rad_ace_conv2d(void* s_v, const float* x, const float* weight, const float* bias, float* y, int cin, int cout, int hin, int win, int hout, int wout, int kh, int kw, int stride, int pad) {
    return rad_vae_conv2d(s_v, x, weight, bias, y, cin, cout, hin, win, hout, wout, kh, kw, stride, pad);
}
int rad_ace_bn_add_transpose(void* s_v, const float* h2, const float* sc, float* out, int t_frames, int c_2d, int f_dim) {
    cudaStream_t s = (cudaStream_t)s_v;
    size_t tot = (size_t)t_frames * (size_t)c_2d * (size_t)f_dim;
    if (tot > 0) {
        rad_ace_bn_add_transpose_k<<<dim3((unsigned int)((tot + 255u) / 256u)), dim3(256), 0, s>>>(h2, sc, out, t_frames, c_2d, f_dim);
    }
    return 0;
}

}
