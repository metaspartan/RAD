#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ uint8_t ops_ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 0u;
    uint32_t bits = __float_as_uint(val);
    int exp = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    int biased = exp + (mant != 0u ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return (uint8_t)biased;
}

__device__ __forceinline__ size_t ops_swz128x4_off(int r, int kb, int k_blk_pad) {
    size_t bm = (size_t)(r >> 7);
    size_t bk = (size_t)(kb >> 2);
    size_t kb4 = (size_t)(k_blk_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           (size_t)(r & 31) * 16ULL +
           (size_t)((r >> 5) & 3) * 4ULL +
           (size_t)(kb & 3);
}

__device__ __forceinline__ float ops_ue8m0_f32(uint8_t u) {
    if (u == 0u || u == 255u) return 0.0f;
    return __uint_as_float((uint32_t)u << 23);
}

__global__ void ops_pad_mxfp8_scales_127_k(
    uint8_t* __restrict__ sc_swz,
    int G,
    int M,
    int M_pad,
    int K_blk_pad
) {
    int pad_rows = M_pad - M;
    size_t tot = (size_t)G * pad_rows * K_blk_pad;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int g = (int)(idx / ((size_t)pad_rows * K_blk_pad));
    size_t rem = idx - (size_t)g * pad_rows * K_blk_pad;
    int r = M + (int)(rem / K_blk_pad);
    int kb = (int)(rem % K_blk_pad);
    sc_swz[(size_t)g * M_pad * K_blk_pad + ops_swz128x4_off(r, kb, K_blk_pad)] = 127u;
}

__global__ void rms_norm_bf16w_f16_k(
    const half* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    half* __restrict__ y,
    int D,
    float eps
) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    const half* xr = x + (size_t)row * D;
    half* yr = y + (size_t)row * D;
    float ss = 0.0f;
    int d4 = D >> 2;
    const uint2* xr4 = reinterpret_cast<const uint2*>(xr);
    for (int i = t; i < d4; i += blockDim.x) {
        uint2 xq = xr4[i];
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        ss = fmaf(x01.x, x01.x, fmaf(x01.y, x01.y, fmaf(x23.x, x23.x, fmaf(x23.y, x23.y, ss))));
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
    const uint2* w4 = reinterpret_cast<const uint2*>(w);
    uint2* yr4 = reinterpret_cast<uint2*>(yr);
    for (int i = t; i < d4; i += blockDim.x) {
        uint2 xq = xr4[i];
        uint2 wq = __ldg(w4 + i);
        float2 x01 = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
        float2 x23 = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
        float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
        float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
        half2 h01 = __float22half2_rn(make_float2(x01.x * inv * w01.x, x01.y * inv * w01.y));
        half2 h23 = __float22half2_rn(make_float2(x23.x * inv * w23.x, x23.y * inv * w23.y));
        uint2 oq;
        oq.x = *reinterpret_cast<const uint32_t*>(&h01);
        oq.y = *reinterpret_cast<const uint32_t*>(&h23);
        yr4[i] = oq;
    }
}

__global__ void clamped_swiglu_f16_k(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    int N,
    float limit
) {
    if ((N & 3) == 0) {
        int i4 = blockIdx.x * blockDim.x + threadIdx.x;
        int n4 = N >> 2;
        if (i4 < n4) {
            uint2 gq = reinterpret_cast<const uint2*>(gate)[i4];
            uint2 uq = reinterpret_cast<const uint2*>(up)[i4];
            float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gq.x));
            float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gq.y));
            float2 u01 = __half22float2(*reinterpret_cast<const half2*>(&uq.x));
            float2 u23 = __half22float2(*reinterpret_cast<const half2*>(&uq.y));
            float g0 = fminf(g01.x, limit), g1 = fminf(g01.y, limit);
            float g2 = fminf(g23.x, limit), g3 = fminf(g23.y, limit);
            float u0 = fminf(fmaxf(u01.x, -limit), limit), u1 = fminf(fmaxf(u01.y, -limit), limit);
            float u2 = fminf(fmaxf(u23.x, -limit), limit), u3 = fminf(fmaxf(u23.y, -limit), limit);
            half2 h01 = __float22half2_rn(make_float2((g0 / (1.0f + __expf(-g0))) * u0, (g1 / (1.0f + __expf(-g1))) * u1));
            half2 h23 = __float22half2_rn(make_float2((g2 / (1.0f + __expf(-g2))) * u2, (g3 / (1.0f + __expf(-g3))) * u3));
            uint2 oq;
            oq.x = *reinterpret_cast<const uint32_t*>(&h01);
            oq.y = *reinterpret_cast<const uint32_t*>(&h23);
            reinterpret_cast<uint2*>(out)[i4] = oq;
        }
        return;
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float g = fminf(__half2float(gate[i]), limit);
        float u = fminf(fmaxf(__half2float(up[i]), -limit), limit);
        out[i] = __float2half((g / (1.0f + __expf(-g))) * u);
    }
}

__global__ void moe_weighted_sum_f16_k(
    const half* __restrict__ expert_outs,
    const float* __restrict__ weights,
    const int* __restrict__ expert_ids,
    const half* __restrict__ shared_out,
    half* __restrict__ dst,
    int top_k,
    int D,
    int expert_start,
    int n_local_experts
) {
    int mr = blockIdx.y;
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int d4 = D >> 2;
    if (i4 < d4) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (shared_out) {
            uint2 sq = reinterpret_cast<const uint2*>(shared_out + (size_t)mr * D)[i4];
            float2 s01 = __half22float2(*reinterpret_cast<const half2*>(&sq.x));
            float2 s23 = __half22float2(*reinterpret_cast<const half2*>(&sq.y));
            a0 = s01.x; a1 = s01.y; a2 = s23.x; a3 = s23.y;
        }
        const float* wm = weights + (size_t)mr * top_k;
        const int* em_id = expert_ids ? (expert_ids + (size_t)mr * top_k) : nullptr;
        const half* em = expert_outs + (size_t)mr * top_k * D;
        for (int k = 0; k < top_k; ++k) {
            if (em_id) {
                int le = em_id[k] - expert_start;
                if (le < 0 || le >= n_local_experts) continue;
            }
            float w = wm[k];
            uint2 eq = reinterpret_cast<const uint2*>(em + (size_t)k * D)[i4];
            float2 e01 = __half22float2(*reinterpret_cast<const half2*>(&eq.x));
            float2 e23 = __half22float2(*reinterpret_cast<const half2*>(&eq.y));
            a0 = fmaf(w, e01.x, a0);
            a1 = fmaf(w, e01.y, a1);
            a2 = fmaf(w, e23.x, a2);
            a3 = fmaf(w, e23.y, a3);
        }
        half2 h01 = __float22half2_rn(make_float2(a0, a1));
        half2 h23 = __float22half2_rn(make_float2(a2, a3));
        uint2 oq;
        oq.x = *reinterpret_cast<const uint32_t*>(&h01);
        oq.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(dst + (size_t)mr * D)[i4] = oq;
    }
}

__device__ __forceinline__ float4 ops_bf16x4_to_f4(uint2 u) {
    float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ uint2 ops_f4_to_bf16x4(float4 v) {
    __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&a);
    out.y = *reinterpret_cast<const uint32_t*>(&b);
    return out;
}

__global__ void embed_to_mhc_f16_k(
    const __nv_bfloat16* __restrict__ table,
    const int* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ streams,
    int D
) {
    int mr = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        int tid = tok_ids[mr];
        __nv_bfloat16 v = table[(size_t)tid * D + i];
        __nv_bfloat16* sr = streams + (size_t)mr * 4 * D;
        sr[0 * D + i] = v;
        sr[1 * D + i] = v;
        sr[2 * D + i] = v;
        sr[3 * D + i] = v;
    }
}

__global__ void rms_norm_f32_bf16w_f16_k(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    half* __restrict__ y,
    int D,
    float eps
) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    const float* xr = x + (size_t)row * D;
    half* yr = y + (size_t)row * D;
    float ss = 0.0f;
    if ((D & 3) == 0) {
        int d4 = D >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = t; i < d4; i += blockDim.x) {
            float4 v = x4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    } else {
        for (int i = t; i < D; i += blockDim.x) {
            float v = xr[i];
            ss = fmaf(v, v, ss);
        }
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
    if ((D & 3) == 0) {
        int d4 = D >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const uint2* w4 = reinterpret_cast<const uint2*>(w);
        uint2* y4 = reinterpret_cast<uint2*>(yr);
        for (int i = t; i < d4; i += blockDim.x) {
            float4 xv = x4[i];
            uint2 wq = __ldg(w4 + i);
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wq.y));
            half2 h01 = __float22half2_rn(make_float2(xv.x * inv * w01.x, xv.y * inv * w01.y));
            half2 h23 = __float22half2_rn(make_float2(xv.z * inv * w23.x, xv.w * inv * w23.y));
            uint2 oq;
            oq.x = *reinterpret_cast<const uint32_t*>(&h01);
            oq.y = *reinterpret_cast<const uint32_t*>(&h23);
            y4[i] = oq;
        }
    } else {
        for (int i = t; i < D; i += blockDim.x) {
            yr[i] = __float2half(xr[i] * inv * __bfloat162float(w[i]));
        }
    }
}

__global__ void mhc_collapse_mean_f16_k(
    const __nv_bfloat16* __restrict__ streams,
    float* __restrict__ out,
    int D
) {
    int mr = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        const __nv_bfloat16* sr = streams + (size_t)mr * 4 * D;
        out[(size_t)mr * D + i] = 0.25f * (
            __bfloat162float(sr[0 * D + i]) +
            __bfloat162float(sr[1 * D + i]) +
            __bfloat162float(sr[2 * D + i]) +
            __bfloat162float(sr[3 * D + i])
        );
    }
}

__global__ void kv_scatter_f16_k(
    const half* __restrict__ k_in,
    const half* __restrict__ v_in,
    half* __restrict__ k_cache,
    half* __restrict__ v_cache,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int head_dim
) {
    int mr = blockIdx.y;
    int i8 = blockIdx.x * blockDim.x + threadIdx.x;
    int d8 = head_dim >> 3;
    if (i8 < d8) {
        int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
        int p = (start_pos + mr) % max_ctx;
        reinterpret_cast<uint4*>(k_cache + (size_t)p * head_dim)[i8] =
            reinterpret_cast<const uint4*>(k_in + (size_t)mr * head_dim)[i8];
        if (v_cache != k_cache) {
            reinterpret_cast<uint4*>(v_cache + (size_t)p * head_dim)[i8] =
                reinterpret_cast<const uint4*>(v_in + (size_t)mr * head_dim)[i8];
        }
    }
}

__global__ void rope_yarn_f16_k(
    half* __restrict__ q,
    half* __restrict__ k,
    int M,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    float theta,
    int orig_len,
    float sign,
    int head_par
) {
    int warp = threadIdx.x >> 5;
    int i = threadIdx.x & 31;
    int mr = head_par ? blockIdx.x : (blockIdx.x * 8 + warp);
    int half_r = rope_dim >> 1;
    if (mr >= M || i >= half_r) return;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    float freq = exp2f(-((float)(2 * i) / (float)rope_dim) * log2f(theta));
    if (orig_len > 0) {
        float factor = 16.0f;
        float orig_ctx = (float)orig_len;
        float inv_2logt = 0.5f / logf(theta);
        float low = floorf((float)rope_dim * logf(orig_ctx / (32.0f * 6.2831853f)) * inv_2logt);
        float high = ceilf((float)rope_dim * logf(orig_ctx / 6.2831853f) * inv_2logt);
        low = fmaxf(low, 0.0f);
        high = fminf(high, (float)(rope_dim - 1));
        float ramp = fminf(fmaxf(((float)i - low) / fmaxf(high - low, 0.001f), 0.0f), 1.0f);
        freq = (freq / factor) * ramp + freq * (1.0f - ramp);
    }
    float ang = (float)(start_pos + mr) * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    sn *= sign;
    int rope_off = head_dim - rope_dim;
    if (head_par) {
        int h = blockIdx.y * 8 + warp;
        if (h < n_q_heads) {
            half2* p2 = reinterpret_cast<half2*>(q + ((size_t)mr * n_q_heads + h) * head_dim + rope_off);
            float2 xv = __half22float2(p2[i]);
            p2[i] = __float22half2_rn(make_float2(xv.x * cs - xv.y * sn, xv.x * sn + xv.y * cs));
        }
        if (blockIdx.y == 0 && warp < n_kv_heads) {
            half2* p2 = reinterpret_cast<half2*>(k + ((size_t)mr * n_kv_heads + warp) * head_dim + rope_off);
            float2 xv = __half22float2(p2[i]);
            p2[i] = __float22half2_rn(make_float2(xv.x * cs - xv.y * sn, xv.x * sn + xv.y * cs));
        }
        return;
    }
    for (int h = 0; h < n_q_heads; ++h) {
        half2* p2 = reinterpret_cast<half2*>(q + ((size_t)mr * n_q_heads + h) * head_dim + rope_off);
        float2 xv = __half22float2(p2[i]);
        p2[i] = __float22half2_rn(make_float2(xv.x * cs - xv.y * sn, xv.x * sn + xv.y * cs));
    }
    for (int kh = 0; kh < n_kv_heads; ++kh) {
        half2* p2 = reinterpret_cast<half2*>(k + ((size_t)mr * n_kv_heads + kh) * head_dim + rope_off);
        float2 xv = __half22float2(p2[i]);
        p2[i] = __float22half2_rn(make_float2(xv.x * cs - xv.y * sn, xv.x * sn + xv.y * cs));
    }
}

__global__ void mhc_sinkhorn_mix_f16_k(
    __nv_bfloat16* __restrict__ streams,
    const half* __restrict__ branch_out,
    const half* __restrict__ peer_branch_out,
    const float* __restrict__ h_coeff,
    int D,
    int sinkhorn_iters,
    float eps
) {
    int mr = blockIdx.y;
    __shared__ float s_post[4];
    __shared__ float s_res[16];
    int t = threadIdx.x;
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
        v = v / rs + eps;
        float cs = v;
        cs += __shfl_xor_sync(0xFFFFu, cs, 4);
        cs += __shfl_xor_sync(0xFFFFu, cs, 8);
        v = v / (cs + eps);
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rsum = v;
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFu, rsum, 2);
            v = v / (rsum + eps);
            float csum = v;
            csum += __shfl_xor_sync(0xFFFFu, csum, 4);
            csum += __shfl_xor_sync(0xFFFFu, csum, 8);
            v = v / (csum + eps);
        }
        s_res[t] = v;
    }
    __syncthreads();
    int i4 = blockIdx.x * blockDim.x + t;
    int d4 = D >> 2;
    if (i4 < d4) {
        uint2* sr4 = reinterpret_cast<uint2*>(streams + (size_t)mr * 4 * D);
        float4 x0 = ops_bf16x4_to_f4(sr4[0 * d4 + i4]);
        float4 x1 = ops_bf16x4_to_f4(sr4[1 * d4 + i4]);
        float4 x2 = ops_bf16x4_to_f4(sr4[2 * d4 + i4]);
        float4 x3 = ops_bf16x4_to_f4(sr4[3 * d4 + i4]);
        const half2* bo2 = reinterpret_cast<const half2*>(branch_out + (size_t)mr * D);
        float2 b0 = __half22float2(bo2[i4 * 2]);
        float2 b1 = __half22float2(bo2[i4 * 2 + 1]);
        if (peer_branch_out) {
            const uint32_t* po2 = reinterpret_cast<const uint32_t*>(peer_branch_out + (size_t)mr * D);
            uint32_t p0_raw = __ldcv(po2 + i4 * 2);
            uint32_t p1_raw = __ldcv(po2 + i4 * 2 + 1);
            float2 p0 = __half22float2(*reinterpret_cast<const half2*>(&p0_raw));
            float2 p1 = __half22float2(*reinterpret_cast<const half2*>(&p1_raw));
            b0.x += p0.x; b0.y += p0.y;
            b1.x += p1.x; b1.y += p1.y;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float m0 = s_res[0 * 4 + r], m1 = s_res[1 * 4 + r], m2 = s_res[2 * 4 + r], m3 = s_res[3 * 4 + r];
            float sp = s_post[r];
            float4 outv;
            outv.x = m0 * x0.x + m1 * x1.x + m2 * x2.x + m3 * x3.x + sp * b0.x;
            outv.y = m0 * x0.y + m1 * x1.y + m2 * x2.y + m3 * x3.y + sp * b0.y;
            outv.z = m0 * x0.z + m1 * x1.z + m2 * x2.z + m3 * x3.z + sp * b1.x;
            outv.w = m0 * x0.w + m1 * x1.w + m2 * x2.w + m3 * x3.w + sp * b1.y;
            sr4[r * d4 + i4] = ops_f4_to_bf16x4(outv);
        }
    }
}

__device__ __forceinline__ float ops_yarn_angle(int pos, int ri, int rope_dim, float theta, int orig_len) {
    float freq = exp2f(-((float)(2 * ri) / (float)rope_dim) * log2f(theta));
    if (orig_len > 0) {
        float orig_ctx = (float)orig_len;
        float inv_2logt = 0.5f / logf(theta);
        float low = fmaxf(floorf((float)rope_dim * logf(orig_ctx / (32.0f * 6.2831853f)) * inv_2logt), 0.0f);
        float high = fminf(ceilf((float)rope_dim * logf(orig_ctx / 6.2831853f) * inv_2logt), (float)(rope_dim - 1));
        float ramp = fminf(fmaxf(((float)ri - low) / fmaxf(high - low, 0.001f), 0.0f), 1.0f);
        freq = (freq / 16.0f) * ramp + freq * (1.0f - ramp);
    }
    return (float)pos * freq;
}

__global__ void mqa_attn_sink_causal_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    const half* __restrict__ comp_kv,
    const float* __restrict__ attn_sink,
    half* __restrict__ out,
    int n_heads,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int comp_ratio,
    int head_dim,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_orig
) {
    int h = blockIdx.x;
    int mr = blockIdx.y;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int seq_len = start_pos + mr + 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
    float m_max = attn_sink ? attn_sink[h] : -1e30f;
    float l_sum = attn_sink ? 1.0f : 0.0f;
    __shared__ float wsum[8];

    if (head_dim == 512) {
        __shared__ float wsum4[4][8];
        const half2* qh2 = reinterpret_cast<const half2*>(q + ((size_t)mr * n_heads + h) * 512);
        float2 qv = __half22float2(__ldg(qh2 + t));
        float a0 = 0.0f;
        float a1 = 0.0f;
        bool same_kv = (k_cache == v_cache);
        int p = p_start;
        for (; p + 3 < seq_len; p += 4) {
            int p0 = (p + 0) % raw_ring;
            int p1 = (p + 1) % raw_ring;
            int p2 = (p + 2) % raw_ring;
            int p3 = (p + 3) % raw_ring;
            float2 kv0 = __half22float2(__ldg(reinterpret_cast<const half2*>(k_cache + (size_t)p0 * 512) + t));
            float2 kv1 = __half22float2(__ldg(reinterpret_cast<const half2*>(k_cache + (size_t)p1 * 512) + t));
            float2 kv2 = __half22float2(__ldg(reinterpret_cast<const half2*>(k_cache + (size_t)p2 * 512) + t));
            float2 kv3 = __half22float2(__ldg(reinterpret_cast<const half2*>(k_cache + (size_t)p3 * 512) + t));
            float d0 = fmaf(qv.x, kv0.x, qv.y * kv0.y);
            float d1 = fmaf(qv.x, kv1.x, qv.y * kv1.y);
            float d2 = fmaf(qv.x, kv2.x, qv.y * kv2.y);
            float d3 = fmaf(qv.x, kv3.x, qv.y * kv3.y);
            for (int m = 16; m > 0; m >>= 1) {
                d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, m);
                d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, m);
                d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, m);
                d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, m);
            }
            if (lane == 0) {
                wsum4[0][warp] = d0;
                wsum4[1][warp] = d1;
                wsum4[2][warp] = d2;
                wsum4[3][warp] = d3;
            }
            __syncthreads();
            if (warp < 4) {
                float v = (lane < 8) ? wsum4[warp][lane] : 0.0f;
                for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
                if (lane == 0) wsum4[warp][0] = v * scale;
            }
            __syncthreads();
            float s0 = wsum4[0][0], s1 = wsum4[1][0], s2 = wsum4[2][0], s3 = wsum4[3][0];
            float new_max = fmaxf(m_max, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
            float alpha = expf(m_max - new_max);
            float b0 = expf(s0 - new_max);
            float b1 = expf(s1 - new_max);
            float b2 = expf(s2 - new_max);
            float b3 = expf(s3 - new_max);
            l_sum = l_sum * alpha + b0 + b1 + b2 + b3;
            m_max = new_max;
            float2 v0 = same_kv ? kv0 : __half22float2(__ldg(reinterpret_cast<const half2*>(v_cache + (size_t)p0 * 512) + t));
            float2 v1 = same_kv ? kv1 : __half22float2(__ldg(reinterpret_cast<const half2*>(v_cache + (size_t)p1 * 512) + t));
            float2 v2 = same_kv ? kv2 : __half22float2(__ldg(reinterpret_cast<const half2*>(v_cache + (size_t)p2 * 512) + t));
            float2 v3 = same_kv ? kv3 : __half22float2(__ldg(reinterpret_cast<const half2*>(v_cache + (size_t)p3 * 512) + t));
            a0 = a0 * alpha + b0 * v0.x + b1 * v1.x + b2 * v2.x + b3 * v3.x;
            a1 = a1 * alpha + b0 * v0.y + b1 * v1.y + b2 * v2.y + b3 * v3.y;
        }
        for (; p < seq_len; ++p) {
            int pr = p % raw_ring;
            const half2* kp2 = reinterpret_cast<const half2*>(k_cache + (size_t)pr * 512);
            float2 kv = __half22float2(__ldg(kp2 + t));
            float dot = fmaf(qv.x, kv.x, qv.y * kv.y);
            for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
            if (lane == 0) wsum[warp] = dot;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 8) ? wsum[lane] : 0.0f;
                for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
                if (lane == 0) wsum[0] = v * scale;
            }
            __syncthreads();
            float score = wsum[0];
            float new_max = fmaxf(m_max, score);
            float alpha = expf(m_max - new_max);
            float beta = expf(score - new_max);
            l_sum = l_sum * alpha + beta;
            m_max = new_max;
            float2 vv = same_kv ? kv : __half22float2(__ldg(reinterpret_cast<const half2*>(v_cache + (size_t)pr * 512) + t));
            a0 = fmaf(a0, alpha, beta * vv.x);
            a1 = fmaf(a1, alpha, beta * vv.y);
        }
        if (comp_kv && comp_ratio > 0) {
            int n_comp = seq_len / comp_ratio;
            int c = 0;
            for (; c + 3 < n_comp; c += 4) {
                float2 kv0 = __half22float2(__ldg(reinterpret_cast<const half2*>(comp_kv + (size_t)(c + 0) * 512) + t));
                float2 kv1 = __half22float2(__ldg(reinterpret_cast<const half2*>(comp_kv + (size_t)(c + 1) * 512) + t));
                float2 kv2 = __half22float2(__ldg(reinterpret_cast<const half2*>(comp_kv + (size_t)(c + 2) * 512) + t));
                float2 kv3 = __half22float2(__ldg(reinterpret_cast<const half2*>(comp_kv + (size_t)(c + 3) * 512) + t));
                float d0 = fmaf(qv.x, kv0.x, qv.y * kv0.y);
                float d1 = fmaf(qv.x, kv1.x, qv.y * kv1.y);
                float d2 = fmaf(qv.x, kv2.x, qv.y * kv2.y);
                float d3 = fmaf(qv.x, kv3.x, qv.y * kv3.y);
                for (int m = 16; m > 0; m >>= 1) {
                    d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, m);
                    d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, m);
                    d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, m);
                    d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, m);
                }
                if (lane == 0) {
                    wsum4[0][warp] = d0;
                    wsum4[1][warp] = d1;
                    wsum4[2][warp] = d2;
                    wsum4[3][warp] = d3;
                }
                __syncthreads();
                if (warp < 4) {
                    float v = (lane < 8) ? wsum4[warp][lane] : 0.0f;
                    for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
                    if (lane == 0) wsum4[warp][0] = v * scale;
                }
                __syncthreads();
                float s0 = wsum4[0][0], s1 = wsum4[1][0], s2 = wsum4[2][0], s3 = wsum4[3][0];
                float new_max = fmaxf(m_max, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
                float alpha = expf(m_max - new_max);
                float b0 = expf(s0 - new_max);
                float b1 = expf(s1 - new_max);
                float b2 = expf(s2 - new_max);
                float b3 = expf(s3 - new_max);
                l_sum = l_sum * alpha + b0 + b1 + b2 + b3;
                m_max = new_max;
                a0 = a0 * alpha + b0 * kv0.x + b1 * kv1.x + b2 * kv2.x + b3 * kv3.x;
                a1 = a1 * alpha + b0 * kv0.y + b1 * kv1.y + b2 * kv2.y + b3 * kv3.y;
            }
            for (; c < n_comp; ++c) {
                const half2* ck2 = reinterpret_cast<const half2*>(comp_kv + (size_t)c * 512);
                float2 kv = __half22float2(__ldg(ck2 + t));
                float dot = fmaf(qv.x, kv.x, qv.y * kv.y);
                for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
                if (lane == 0) wsum[warp] = dot;
                __syncthreads();
                if (warp == 0) {
                    float v = (lane < 8) ? wsum[lane] : 0.0f;
                    for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
                    if (lane == 0) wsum[0] = v * scale;
                }
                __syncthreads();
                float score = wsum[0];
                float new_max = fmaxf(m_max, score);
                float alpha = expf(m_max - new_max);
                float beta = expf(score - new_max);
                l_sum = l_sum * alpha + beta;
                m_max = new_max;
                a0 = fmaf(a0, alpha, beta * kv.x);
                a1 = fmaf(a1, alpha, beta * kv.y);
            }
        }
        float inv = 1.0f / fmaxf(l_sum, 1e-20f);
        float ox = a0 * inv, oy = a1 * inv;
        int rope_off2 = (512 - rope_dim) >> 1;
        if (rope_dim > 0 && t >= rope_off2) {
            float ang = ops_yarn_angle(start_pos + mr, t - rope_off2, rope_dim, rope_theta, rope_orig);
            float cs = __cosf(ang), sn = -__sinf(ang);
            float rx = ox * cs - oy * sn, ry = ox * sn + oy * cs;
            ox = rx; oy = ry;
        }
        half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h) * 512);
        oh2[t] = __float22half2_rn(make_float2(ox, oy));
        return;
    }

    const half* qh = q + ((size_t)mr * n_heads + h) * head_dim;
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_acc = smem + head_dim;
    for (int d = t; d < head_dim; d += blockDim.x) {
        s_q[d] = __half2float(qh[d]);
        s_acc[d] = 0.0f;
    }
    __syncthreads();
    for (int p = p_start; p < seq_len; ++p) {
        int pr = p % raw_ring;
        const half* kp = k_cache + (size_t)pr * head_dim;
        float dot = 0.0f;
        for (int d = t; d < head_dim; d += blockDim.x) {
            dot += s_q[d] * __half2float(kp[d]);
        }
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, m);
        if (lane == 0) wsum[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? wsum[lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) wsum[0] = v * scale;
        }
        __syncthreads();
        float score = wsum[0];
        __syncthreads();
        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float beta = expf(score - new_max);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;
        const half* vp = v_cache + (size_t)pr * head_dim;
        for (int d = t; d < head_dim; d += blockDim.x) {
            s_acc[d] = s_acc[d] * alpha + beta * __half2float(vp[d]);
        }
    }
    float inv = 1.0f / fmaxf(l_sum, 1e-20f);
    half* oh = out + ((size_t)mr * n_heads + h) * head_dim;
    for (int d = t; d < head_dim; d += blockDim.x) {
        oh[d] = __float2half(s_acc[d] * inv);
    }
}

__global__ void csa2_compress_pair_f16_k(
    const half* __restrict__ raw_kv,
    const half* __restrict__ raw_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ comp_out,
    int c_start,
    const int* __restrict__ d_start_pos,
    int m_tokens,
    int raw_ring,
    int head_dim,
    int rope_dim,
    float theta,
    int orig_len,
    float eps
) {
    int c_beg = c_start;
    if (d_start_pos) {
        int sp = *d_start_pos;
        c_beg = sp >> 1;
        int c_end = (sp + m_tokens) >> 1;
        if ((int)blockIdx.x >= (c_end - c_beg)) return;
    }
    int c = c_beg + blockIdx.x;
    int t = threadIdx.x;
    int r0 = (2 * c) % raw_ring;
    int r1 = (2 * c + 1) % raw_ring;
    const half* k0 = raw_kv + (size_t)r0 * head_dim;
    const half* k1 = raw_kv + (size_t)r1 * head_dim;
    const half* g0 = raw_gate + (size_t)r0 * head_dim;
    const half* g1 = raw_gate + (size_t)r1 * head_dim;
    __shared__ float s_v[512];
    __shared__ float sm[32];
    float ss = 0.0f;
    for (int i = t; i < head_dim; i += blockDim.x) {
        float sc0 = __half2float(g0[i]);
        float sc1 = __half2float(g1[i]);
        float mx = fmaxf(sc0, sc1);
        float e0 = exp2f((sc0 - mx) * 1.44269504f);
        float e1 = exp2f((sc1 - mx) * 1.44269504f);
        float w0 = e0 / (e0 + e1);
        float v = w0 * __half2float(k0[i]) + (1.0f - w0) * __half2float(k1[i]);
        s_v[i] = v;
        ss += v * v;
    }
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) sm[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = t; i < head_dim; i += blockDim.x) {
        s_v[i] = s_v[i] * inv * __bfloat162float(norm_w[i]);
    }
    __syncthreads();
    int rope_off = head_dim - rope_dim;
    int half_r = rope_dim >> 1;
    if (t < half_r) {
        float freq = exp2f(-((float)(2 * t) / (float)rope_dim) * log2f(theta));
        if (orig_len > 0) {
            float factor = 16.0f;
            float orig_ctx = (float)orig_len;
            float inv_2logt = 0.5f / logf(theta);
            float low = floorf((float)rope_dim * logf(orig_ctx / (32.0f * 6.2831853f)) * inv_2logt);
            float high = ceilf((float)rope_dim * logf(orig_ctx / 6.2831853f) * inv_2logt);
            low = fmaxf(low, 0.0f);
            high = fminf(high, (float)(rope_dim - 1));
            float ramp = fminf(fmaxf(((float)t - low) / fmaxf(high - low, 0.001f), 0.0f), 1.0f);
            freq = (freq / factor) * ramp + freq * (1.0f - ramp);
        }
        float ang = (float)(2 * c) * freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float x0 = s_v[rope_off + 2 * t];
        float x1 = s_v[rope_off + 2 * t + 1];
        s_v[rope_off + 2 * t] = x0 * cs - x1 * sn;
        s_v[rope_off + 2 * t + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    half* dst = comp_out + (size_t)c * head_dim;
    for (int i = t; i < head_dim; i += blockDim.x) {
        dst[i] = __float2half(s_v[i]);
    }
}

template <int HB>
__global__ void mqa_attn_sink_causal_mh_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    const half* __restrict__ comp_kv,
    const float* __restrict__ attn_sink,
    half* __restrict__ out,
    int n_heads,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int comp_ratio,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_orig
) {
    int h0 = blockIdx.x * HB;
    int mr = blockIdx.y;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int seq_len = start_pos + mr + 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;

    float qx[HB], qy[HB], ax[HB], ay[HB], m_max[HB], l_sum[HB];
    #pragma unroll
    for (int j = 0; j < HB; ++j) {
        const half2* qh2 = reinterpret_cast<const half2*>(q + ((size_t)mr * n_heads + h0 + j) * 512);
        float2 qv = __half22float2(__ldg(qh2 + t));
        qx[j] = qv.x;
        qy[j] = qv.y;
        ax[j] = 0.0f;
        ay[j] = 0.0f;
        m_max[j] = attn_sink ? attn_sink[h0 + j] : -1e30f;
        l_sum[j] = attn_sink ? 1.0f : 0.0f;
    }

    __shared__ float wsum[HB][8];
    __shared__ float s_score[HB];
    bool same_kv = (k_cache == v_cache);

    for (int p = p_start; p < seq_len; ++p) {
        int pr = p % raw_ring;
        float2 kv = __half22float2(__ldg(reinterpret_cast<const half2*>(k_cache + (size_t)pr * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float d = fmaf(qx[j], kv.x, qy[j] * kv.y);
            for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
            if (lane == 0) wsum[j][warp] = d;
        }
        __syncthreads();
        if (warp < HB) {
            float v = (lane < 8) ? wsum[warp][lane] : 0.0f;
            for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
            if (lane == 0) s_score[warp] = v * scale;
        }
        __syncthreads();
        float2 vv = same_kv ? kv : __half22float2(__ldg(reinterpret_cast<const half2*>(v_cache + (size_t)pr * 512) + t));
        #pragma unroll
        for (int j = 0; j < HB; ++j) {
            float score = s_score[j];
            float nm = fmaxf(m_max[j], score);
            float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
            float beta = exp2f((score - nm) * 1.44269504f);
            l_sum[j] = l_sum[j] * alpha + beta;
            m_max[j] = nm;
            ax[j] = fmaf(ax[j], alpha, beta * vv.x);
            ay[j] = fmaf(ay[j], alpha, beta * vv.y);
        }
    }

    if (comp_kv && comp_ratio > 0) {
        int n_comp = seq_len / comp_ratio;
        for (int c = 0; c < n_comp; ++c) {
            float2 kv = __half22float2(__ldg(reinterpret_cast<const half2*>(comp_kv + (size_t)c * 512) + t));
            #pragma unroll
            for (int j = 0; j < HB; ++j) {
                float d = fmaf(qx[j], kv.x, qy[j] * kv.y);
                for (int m = 16; m > 0; m >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, m);
                if (lane == 0) wsum[j][warp] = d;
            }
            __syncthreads();
            if (warp < HB) {
                float v = (lane < 8) ? wsum[warp][lane] : 0.0f;
                for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
                if (lane == 0) s_score[warp] = v * scale;
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < HB; ++j) {
                float score = s_score[j];
                float nm = fmaxf(m_max[j], score);
                float alpha = exp2f((m_max[j] - nm) * 1.44269504f);
                float beta = exp2f((score - nm) * 1.44269504f);
                l_sum[j] = l_sum[j] * alpha + beta;
                m_max[j] = nm;
                ax[j] = fmaf(ax[j], alpha, beta * kv.x);
                ay[j] = fmaf(ay[j], alpha, beta * kv.y);
            }
        }
    }

    int rope_off2 = (512 - rope_dim) >> 1;
    bool do_inv_rope = (rope_dim > 0 && t >= rope_off2);
    float r_cs = 1.0f, r_sn = 0.0f;
    if (do_inv_rope) {
        float ang = ops_yarn_angle(start_pos + mr, t - rope_off2, rope_dim, rope_theta, rope_orig);
        r_cs = __cosf(ang);
        r_sn = -__sinf(ang);
    }
    #pragma unroll
    for (int j = 0; j < HB; ++j) {
        float inv = 1.0f / fmaxf(l_sum[j], 1e-20f);
        float ox = ax[j] * inv, oy = ay[j] * inv;
        if (do_inv_rope) {
            float rx = ox * r_cs - oy * r_sn, ry = ox * r_sn + oy * r_cs;
            ox = rx; oy = ry;
        }
        half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h0 + j) * 512);
        oh2[t] = __float22half2_rn(make_float2(ox, oy));
    }
}

__device__ __forceinline__ void mqa_mma_m16n8k16_f32(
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

template <int NH_BLK, int NT_BLK, bool OUT_FP8_WOA = false>
__global__ __launch_bounds__(256)
void mqa_flash_mma_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ comp_kv,
    const float* __restrict__ attn_sink,
    half* __restrict__ out,
    int M,
    int n_heads,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int comp_ratio,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_orig
) {
    constexpr int P = NH_BLK * NT_BLK;
    int h0 = blockIdx.x * (16 * NH_BLK);
    int mr0 = blockIdx.y * NT_BLK;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int seq_len_t[NT_BLK];
    int p_start_t[NT_BLK];
    int p_min = max_ctx;
    int s_max = 0;
    #pragma unroll
    for (int tg = 0; tg < NT_BLK; ++tg) {
        int mr = mr0 + tg;
        if (mr < M) {
            int sl = start_pos + mr + 1;
            if (sl > max_ctx) sl = max_ctx;
            int ps = (sliding_window > 0 && sl > sliding_window) ? (sl - sliding_window) : 0;
            seq_len_t[tg] = sl;
            p_start_t[tg] = ps;
            if (ps < p_min) p_min = ps;
            if (sl > s_max) s_max = sl;
        } else {
            seq_len_t[tg] = 0;
            p_start_t[tg] = 0;
        }
    }

    __shared__ half s_kv[16][520];
    __shared__ float s_sp[8][16][16];
    __shared__ half s_p[P][16][16];
    __shared__ float s_m[P][16];
    __shared__ float s_l[P][16];
    __shared__ float s_alpha[P][16];

    uint32_t qa0[P][4], qa1[P][4], qa2[P][4], qa3[P][4];
    int k_base = warp * 64;
    #pragma unroll
    for (int pg = 0; pg < P; ++pg) {
        int hg = pg % NH_BLK;
        int tg = pg / NH_BLK;
        int mr = mr0 + tg;
        if (mr < M) {
            const half* qr0 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + k_base;
            const half* qr1 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + k_base;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c0 = ks * 16 + tid * 2;
                qa0[pg][ks] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + c0));
                qa1[pg][ks] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + c0));
                qa2[pg][ks] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + c0 + 8));
                qa3[pg][ks] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + c0 + 8));
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                qa0[pg][ks] = 0u; qa1[pg][ks] = 0u; qa2[pg][ks] = 0u; qa3[pg][ks] = 0u;
            }
        }
        if (t < 16) {
            s_m[pg][t] = attn_sink ? attn_sink[h0 + hg * 16 + t] : -1e30f;
            s_l[pg][t] = attn_sink ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    float o0[P][8], o1[P][8], o2[P][8], o3[P][8];
    #pragma unroll
    for (int pg = 0; pg < P; ++pg) {
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            o0[pg][nb] = 0.0f; o1[pg][nb] = 0.0f; o2[pg][nb] = 0.0f; o3[pg][nb] = 0.0f;
        }
    }

    auto process_tile = [&](int kv_base, bool is_comp) {
        int r = t >> 4;
        int c = t & 15;
        #pragma unroll
        for (int pg = 0; pg < P; ++pg) {
            int tg = pg / NH_BLK;
            float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
            float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko0 = k_base + ks * 16 + tid * 2;
                int ko1 = ko0 + 8;
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][ko0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][ko1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][ko0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][ko1]);
                mqa_mma_m16n8k16_f32(s00, s01, s02, s03, qa0[pg][ks], qa1[pg][ks], qa2[pg][ks], qa3[pg][ks], b00, b01);
                mqa_mma_m16n8k16_f32(s10, s11, s12, s13, qa0[pg][ks], qa1[pg][ks], qa2[pg][ks], qa3[pg][ks], b10, b11);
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

            int kp = kv_base + c;
            bool ok = (mr0 + tg < M) && (is_comp
                ? (kp < (seq_len_t[tg] / comp_ratio))
                : (kp >= p_start_t[tg] && kp < seq_len_t[tg]));
            float sc = -1e30f;
            if (ok) {
                float sum = s_sp[0][r][c] + s_sp[1][r][c] + s_sp[2][r][c] + s_sp[3][r][c]
                          + s_sp[4][r][c] + s_sp[5][r][c] + s_sp[6][r][c] + s_sp[7][r][c];
                sc = sum * scale;
            }
            float rmax = sc;
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 8));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            float old_m = s_m[pg][r];
            float new_m = fmaxf(old_m, rmax);
            float alpha = (rmax > -1e29f) ? exp2f((old_m - new_m) * 1.44269504f) : 1.0f;
            float p = ok ? exp2f((sc - new_m) * 1.44269504f) : 0.0f;
            s_p[pg][r][c] = __float2half(p);
            float rsum = p;
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            if (c == 0) {
                s_l[pg][r] = s_l[pg][r] * alpha + rsum;
                s_m[pg][r] = new_m;
                s_alpha[pg][r] = alpha;
            }
            __syncthreads();
        }

        float a0_sc[P], a1_sc[P];
        uint32_t pa0[P], pa1[P], pa2[P], pa3[P];
        #pragma unroll
        for (int pg = 0; pg < P; ++pg) {
            a0_sc[pg] = s_alpha[pg][group_id];
            a1_sc[pg] = s_alpha[pg][group_id + 8];
            pa0[pg] = *reinterpret_cast<const uint32_t*>(&s_p[pg][group_id][tid * 2]);
            pa1[pg] = *reinterpret_cast<const uint32_t*>(&s_p[pg][group_id + 8][tid * 2]);
            pa2[pg] = *reinterpret_cast<const uint32_t*>(&s_p[pg][group_id][tid * 2 + 8]);
            pa3[pg] = *reinterpret_cast<const uint32_t*>(&s_p[pg][group_id + 8][tid * 2 + 8]);
            if (a0_sc[pg] != 1.0f) {
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) { o0[pg][nb] *= a0_sc[pg]; o1[pg][nb] *= a0_sc[pg]; }
            }
            if (a1_sc[pg] != 1.0f) {
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) { o2[pg][nb] *= a1_sc[pg]; o3[pg][nb] *= a1_sc[pg]; }
            }
        }
        int col_w = warp * 64;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int col = col_w + nb * 8 + group_id;
            half2 vb0 = __halves2half2(s_kv[tid * 2][col], s_kv[tid * 2 + 1][col]);
            half2 vb1 = __halves2half2(s_kv[tid * 2 + 8][col], s_kv[tid * 2 + 9][col]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
            #pragma unroll
            for (int pg = 0; pg < P; ++pg) {
                mqa_mma_m16n8k16_f32(o0[pg][nb], o1[pg][nb], o2[pg][nb], o3[pg][nb], pa0[pg], pa1[pg], pa2[pg], pa3[pg], b0, b1);
            }
        }
        __syncthreads();
    };

    if (p_min < s_max) {
        int rmask = raw_ring - 1;
        bool pow2 = (raw_ring & rmask) == 0;
        int tile_len0 = s_max - p_min;
        if (tile_len0 > 16) tile_len0 = 16;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = t + k * 256;
            int r = i >> 6;
            int c8 = i & 63;
            if (r < tile_len0) {
                int rp = pow2 ? ((p_min + r) & rmask) : ((p_min + r) % raw_ring);
                reinterpret_cast<uint4*>(s_kv[r])[c8] = __ldg(reinterpret_cast<const uint4*>(k_cache + (size_t)rp * 512) + c8);
            } else {
                reinterpret_cast<uint4*>(s_kv[r])[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        for (int p0 = p_min; p0 < s_max; p0 += 16) {
            uint4 nxt[4];
            bool has_next = (p0 + 16 < s_max);
            if (has_next) {
                int nlen = s_max - (p0 + 16);
                if (nlen > 16) nlen = 16;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int i = t + k * 256;
                    int r = i >> 6;
                    int c8 = i & 63;
                    if (r < nlen) {
                        int rp = pow2 ? ((p0 + 16 + r) & rmask) : ((p0 + 16 + r) % raw_ring);
                        nxt[k] = __ldg(reinterpret_cast<const uint4*>(k_cache + (size_t)rp * 512) + c8);
                    } else {
                        nxt[k] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            process_tile(p0, false);
            if (has_next) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int i = t + k * 256;
                    reinterpret_cast<uint4*>(s_kv[i >> 6])[i & 63] = nxt[k];
                }
                __syncthreads();
            }
        }
    }

    if (comp_kv && comp_ratio > 0) {
        int c_end = s_max / comp_ratio;
        if (c_end > 0) {
            int tile_len0 = (c_end > 16) ? 16 : c_end;
            int n_u4_0 = tile_len0 * 64;
            const uint4* src0 = reinterpret_cast<const uint4*>(comp_kv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = t + k * 256;
                reinterpret_cast<uint4*>(s_kv[i >> 6])[i & 63] = (i < n_u4_0) ? __ldg(src0 + i) : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
            for (int c0 = 0; c0 < c_end; c0 += 16) {
                uint4 nxt[4];
                bool has_next = (c0 + 16 < c_end);
                if (has_next) {
                    int nlen = c_end - (c0 + 16);
                    if (nlen > 16) nlen = 16;
                    int nu4 = nlen * 64;
                    const uint4* nsrc = reinterpret_cast<const uint4*>(comp_kv + (size_t)(c0 + 16) * 512);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int i = t + k * 256;
                        nxt[k] = (i < nu4) ? __ldg(nsrc + i) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                process_tile(c0, true);
                if (has_next) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int i = t + k * 256;
                        reinterpret_cast<uint4*>(s_kv[i >> 6])[i & 63] = nxt[k];
                    }
                    __syncthreads();
                }
            }
        }
    }

    int col_w = warp * 64;
    int rope_off = 512 - rope_dim;
    bool in_rope = (rope_dim > 0 && col_w + 64 > rope_off);
    int m_pad128 = (M + 127) & ~127;
    uint8_t* out_fp8_base = reinterpret_cast<uint8_t*>(out);
    uint8_t* out_sc_base = out_fp8_base + (size_t)M * n_heads * 512ULL;
    #pragma unroll
    for (int pg = 0; pg < P; ++pg) {
        int hg = pg % NH_BLK;
        int tg = pg / NH_BLK;
        int mr = mr0 + tg;
        if (mr < M) {
            float inv0 = 1.0f / fmaxf(s_l[pg][group_id], 1e-20f);
            float inv1 = 1.0f / fmaxf(s_l[pg][group_id + 8], 1e-20f);
            if constexpr (OUT_FP8_WOA) {
                float a0[8], a1[8], b0[8], b1[8];
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int c0 = nb * 8 + tid * 2;
                    float v0 = o0[pg][nb] * inv0;
                    float v1 = o1[pg][nb] * inv0;
                    float v2 = o2[pg][nb] * inv1;
                    float v3 = o3[pg][nb] * inv1;
                    if (in_rope) {
                        int col_abs = col_w + c0;
                        if (col_abs >= rope_off) {
                            int ri = (col_abs - rope_off) >> 1;
                            float ang = ops_yarn_angle(start_pos + mr, ri, rope_dim, rope_theta, rope_orig);
                            float cs = __cosf(ang), sn = -__sinf(ang);
                            float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
                            float r2 = v2 * cs - v3 * sn, r3 = v2 * sn + v3 * cs;
                            v0 = r0; v1 = r1; v2 = r2; v3 = r3;
                        }
                    }
                    a0[nb] = v0; a1[nb] = v1;
                    b0[nb] = v2; b1[nb] = v3;
                }
                auto emit_head_fp8 = [&](int h_abs, const float* va, const float* vb) {
                    int g_idx = h_abs >> 3;
                    int h_in_g = h_abs & 7;
                    uint8_t* dst_fp8 = out_fp8_base + ((size_t)g_idx * M + mr) * 4096ULL + h_in_g * 512 + col_w;
                    uint8_t* dst_sc = out_sc_base + (size_t)g_idx * m_pad128 * 128ULL;
                    #pragma unroll
                    for (int blk = 0; blk < 2; ++blk) {
                        float amax = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            amax = fmaxf(amax, fmaxf(fabsf(va[blk * 4 + j]), fabsf(vb[blk * 4 + j])));
                        }
                        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                        uint8_t sc_u8 = ops_ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
                        float inv_sc = (sc_u8 == 0u) ? 0.0f : __uint_as_float((uint32_t)(254u - sc_u8) << 23);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int nb = blk * 4 + j;
                            int c0 = nb * 8 + tid * 2;
                            __nv_fp8x2_e4m3 q2(make_float2(
                                fminf(fmaxf(va[nb] * inv_sc, -448.0f), 448.0f),
                                fminf(fmaxf(vb[nb] * inv_sc, -448.0f), 448.0f)
                            ));
                            *reinterpret_cast<uint16_t*>(dst_fp8 + c0) = q2.__x;
                        }
                        if (tid == 0) {
                            int kb = h_in_g * 16 + warp * 2 + blk;
                            dst_sc[ops_swz128x4_off(mr, kb, 128)] = sc_u8;
                        }
                    }
                };
                emit_head_fp8(h0 + hg * 16 + group_id, a0, a1);
                emit_head_fp8(h0 + hg * 16 + group_id + 8, b0, b1);
            } else {
                half* oh0 = out + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + col_w;
                half* oh1 = out + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + col_w;
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    int c0 = nb * 8 + tid * 2;
                    float v0 = o0[pg][nb] * inv0;
                    float v1 = o1[pg][nb] * inv0;
                    float v2 = o2[pg][nb] * inv1;
                    float v3 = o3[pg][nb] * inv1;
                    if (in_rope) {
                        int col_abs = col_w + c0;
                        if (col_abs >= rope_off) {
                            int ri = (col_abs - rope_off) >> 1;
                            float ang = ops_yarn_angle(start_pos + mr, ri, rope_dim, rope_theta, rope_orig);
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
        }
    }
}

__global__ __launch_bounds__(256)
void mqa_flash_mma_tree_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ comp_kv,
    const int* __restrict__ topk_idx,
    const float* __restrict__ attn_sink,
    half* __restrict__ out,
    int M,
    int n_heads,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int main_len,
    int fork_depth,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int comp_ratio,
    int topk,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_orig
) {
    int h0 = blockIdx.x * 16;
    int mr = blockIdx.y;
    if (mr >= M) return;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    int start_pos = d_start_pos ? d_start_pos[0] : start_pos_val;
    int eff_main = (main_len < 0 && d_start_pos) ? d_start_pos[1] : main_len;
    int eff_fdep = (fork_depth < 0 && d_start_pos) ? d_start_pos[2] : fork_depth;
    bool is_gen = (eff_main == -2 && d_start_pos != nullptr);
    bool is_fork = (!is_gen) && (mr >= eff_main);
    int log_pos = is_gen ? (start_pos + d_start_pos[4 + mr])
                         : (is_fork ? (start_pos + eff_fdep + 1 + (mr - eff_main)) : (start_pos + mr));
    uint32_t anc_mask = is_gen ? (uint32_t)d_start_pos[36 + mr] : 0u;
    int comp_lim_pos = is_gen ? (start_pos + d_start_pos[68 + mr]) : (log_pos + 1);
    int log_seq_len = log_pos + 1;
    if (log_seq_len > max_ctx) log_seq_len = max_ctx;
    if (comp_lim_pos > max_ctx) comp_lim_pos = max_ctx;
    int p_start = (sliding_window > 0 && log_seq_len > sliding_window) ? (log_seq_len - sliding_window) : 0;
    int s_end = (is_gen || is_fork) ? (start_pos + mr + 1) : log_seq_len;
    if (s_end > max_ctx) s_end = max_ctx;
    int skip_lo = start_pos + eff_fdep + 1;
    int skip_hi = start_pos + eff_main;

    __shared__ half s_kv[16][520];
    __shared__ float s_sp[8][16][16];
    __shared__ half s_p[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ int s_tidx[16];

    uint32_t qa0[4], qa1[4], qa2[4], qa3[4];
    int k_base = warp * 64;
    const half* qr0 = q + ((size_t)mr * n_heads + h0 + group_id) * 512 + k_base;
    const half* qr1 = q + ((size_t)mr * n_heads + h0 + group_id + 8) * 512 + k_base;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + tid * 2;
        qa0[ks] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + c0));
        qa1[ks] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + c0));
        qa2[ks] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + c0 + 8));
        qa3[ks] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + c0 + 8));
    }
    if (t < 16) {
        s_m[t] = attn_sink ? attn_sink[h0 + t] : -1e30f;
        s_l[t] = attn_sink ? 1.0f : 0.0f;
    }
    __syncthreads();

    float o0[8], o1[8], o2[8], o3[8];
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        o0[nb] = 0.0f; o1[nb] = 0.0f; o2[nb] = 0.0f; o3[nb] = 0.0f;
    }

    auto process_tile = [&](int kv_base, bool is_comp, bool is_sparse) {
        int r = t >> 4;
        int c = t & 15;
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko0 = k_base + ks * 16 + tid * 2;
            int ko1 = ko0 + 8;
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][ko0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id][ko1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][ko0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_kv[group_id + 8][ko1]);
            mqa_mma_m16n8k16_f32(s00, s01, s02, s03, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
            mqa_mma_m16n8k16_f32(s10, s11, s12, s13, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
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

        int kp = is_sparse ? s_tidx[c] : (kv_base + c);
        bool ok = false;
        if (is_comp) {
            int c_lim = (comp_ratio == 1) ? s_end : (comp_lim_pos / comp_ratio);
            ok = (kp >= 0 && kp < c_lim);
            if (ok && comp_ratio == 1) {
                if (is_gen) {
                    if (kp >= start_pos) {
                        int krow = kp - start_pos;
                        ok = (krow < 32) && (((anc_mask >> krow) & 1u) != 0u);
                    }
                } else if (is_fork && kp >= skip_lo && kp < skip_hi) {
                    ok = false;
                }
            }
        } else {
            ok = (kp >= p_start && kp < s_end);
            if (ok) {
                if (is_gen) {
                    if (kp >= start_pos) {
                        int krow = kp - start_pos;
                        ok = (krow < 32) && (((anc_mask >> krow) & 1u) != 0u);
                    }
                } else if (is_fork && kp >= skip_lo && kp < skip_hi) {
                    ok = false;
                }
            }
        }
        float sc = -1e30f;
        if (ok) {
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
        float alpha = (rmax > -1e29f) ? exp2f((old_m - new_m) * 1.44269504f) : 1.0f;
        float p = ok ? exp2f((sc - new_m) * 1.44269504f) : 0.0f;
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
            mqa_mma_m16n8k16_f32(o0[nb], o1[nb], o2[nb], o3[nb], pa0, pa1, pa2, pa3, b0, b1);
        }
        __syncthreads();
    };

    if (p_start < s_end) {
        int rmask = raw_ring - 1;
        bool pow2 = (raw_ring & rmask) == 0;
        for (int p0 = p_start; p0 < s_end; p0 += 16) {
            int nlen = s_end - p0;
            if (nlen > 16) nlen = 16;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = t + k * 256;
                int r = i >> 6;
                int c8 = i & 63;
                if (r < nlen) {
                    int rp = pow2 ? ((p0 + r) & rmask) : ((p0 + r) % raw_ring);
                    reinterpret_cast<uint4*>(s_kv[r])[c8] = __ldg(reinterpret_cast<const uint4*>(k_cache + (size_t)rp * 512) + c8);
                } else {
                    reinterpret_cast<uint4*>(s_kv[r])[c8] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            process_tile(p0, false, false);
        }
    }

    if (comp_kv && comp_ratio > 0) {
        if (topk_idx && topk > 0) {
            const int* row_idx = topk_idx + (size_t)mr * topk;
            for (int j0 = 0; j0 < topk; j0 += 16) {
                if (t < 16) {
                    int j = j0 + t;
                    s_tidx[t] = (j < topk) ? row_idx[j] : -1;
                }
                __syncthreads();
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int i = t + k * 256;
                    int r = i >> 6;
                    int c8 = i & 63;
                    int ci = s_tidx[r];
                    reinterpret_cast<uint4*>(s_kv[r])[c8] = (ci >= 0)
                        ? __ldg(reinterpret_cast<const uint4*>(comp_kv + (size_t)ci * 512) + c8)
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
                process_tile(0, true, true);
            }
        } else {
            int c_end = (comp_ratio == 1) ? s_end : (comp_lim_pos / comp_ratio);
            for (int c0 = 0; c0 < c_end; c0 += 16) {
                int nlen = c_end - c0;
                if (nlen > 16) nlen = 16;
                int nu4 = nlen * 64;
                const uint4* nsrc = reinterpret_cast<const uint4*>(comp_kv + (size_t)c0 * 512);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int i = t + k * 256;
                    reinterpret_cast<uint4*>(s_kv[i >> 6])[i & 63] = (i < nu4) ? __ldg(nsrc + i) : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
                process_tile(c0, true, false);
            }
        }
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
                float ang = ops_yarn_angle(log_pos, ri, rope_dim, rope_theta, rope_orig);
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
void rope_yarn_tree_f16_k(
    half* __restrict__ q,
    half* __restrict__ k,
    int n_q_heads,
    int n_k_heads,
    int head_dim,
    int rope_dim,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int main_len,
    int fork_depth,
    float theta,
    int orig_len,
    float mscale
) {
    int mr = blockIdx.y;
    int h = blockIdx.x;
    int t = threadIdx.x;
    int half_r = rope_dim >> 1;
    if (t >= half_r) return;
    int start_pos = d_start_pos ? d_start_pos[0] : start_pos_val;
    int eff_main = (main_len < 0 && d_start_pos) ? d_start_pos[1] : main_len;
    int eff_fdep = (fork_depth < 0 && d_start_pos) ? d_start_pos[2] : fork_depth;
    int pos = (eff_main == -2 && d_start_pos != nullptr)
        ? (start_pos + d_start_pos[4 + mr])
        : ((mr >= eff_main) ? (start_pos + eff_fdep + 1 + (mr - eff_main)) : (start_pos + mr));
    float ang = ops_yarn_angle(pos, t, rope_dim, theta, orig_len);
    float cs = __cosf(ang) * mscale;
    float sn = __sinf(ang) * mscale;
    int off = head_dim - rope_dim + t * 2;
    if (h < n_q_heads) {
        half* p = q + ((size_t)mr * n_q_heads + h) * head_dim + off;
        float x0 = __half2float(p[0]);
        float x1 = __half2float(p[1]);
        p[0] = __float2half(x0 * cs - x1 * sn);
        p[1] = __float2half(x0 * sn + x1 * cs);
    } else if (k) {
        int kh = h - n_q_heads;
        if (kh < n_k_heads) {
            half* p = k + ((size_t)mr * n_k_heads + kh) * head_dim + off;
            float x0 = __half2float(p[0]);
            float x1 = __half2float(p[1]);
            p[0] = __float2half(x0 * cs - x1 * sn);
            p[1] = __float2half(x0 * sn + x1 * cs);
        }
    }
}

__global__ __launch_bounds__(256)
void kv_copy_rows_f16_k(
    half* __restrict__ k_ring,
    int src_pos,
    int dst_pos,
    int count,
    int raw_ring,
    int head_dim
) {
    int row = blockIdx.y;
    if (row >= count) return;
    int sr = (src_pos + row) % raw_ring;
    int dr = (dst_pos + row) % raw_ring;
    int d8 = head_dim >> 3;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d8) {
        const uint4* src = reinterpret_cast<const uint4*>(k_ring + (size_t)sr * head_dim);
        uint4* dst = reinterpret_cast<uint4*>(k_ring + (size_t)dr * head_dim);
        dst[i] = src[i];
    }
}

__global__ __launch_bounds__(256)
void engram_decode_fp8_to_f16_k(
    const uint8_t* __restrict__ packed,
    half* __restrict__ out_f16,
    int total_cols
) {
    int col = blockIdx.x;
    if (col >= total_cols) return;
    int t = threadIdx.x;
    const uint8_t* p = packed + (size_t)col * 264ULL;
    float sc = ops_ue8m0_f32(p[256 + (t >> 5)]);
    __nv_fp8_e4m3 q;
    q.__x = p[t];
    out_f16[(size_t)col * 256ULL + t] = __float2half((float)q * sc);
}

__global__ __launch_bounds__(256)
void mqa_flash_mma16_splitkv_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ comp_kv,
    const float* __restrict__ attn_sink,
    half* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int n_heads,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int comp_ratio,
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

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int seq_len = start_pos + mr + 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
    int raw_len = seq_len - p_start;
    int c_end = (comp_kv && comp_ratio > 0) ? (seq_len / comp_ratio) : 0;

    int raw_tiles = (raw_len + 15) >> 4;
    int comp_tiles = (c_end + 15) >> 4;
    int tot_tiles = raw_tiles + comp_tiles;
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

    int rmask = raw_ring - 1;
    bool pow2 = (raw_ring & rmask) == 0;
    auto load_tile = [&](int ti, uint4 out_u4[4]) {
        if (ti < raw_tiles) {
            int p0 = p_start + ti * 16;
            int tile_len = seq_len - p0;
            if (tile_len > 16) tile_len = 16;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = t + k * 256;
                int r = i >> 6;
                int c8 = i & 63;
                if (r < tile_len) {
                    int rp = pow2 ? ((p0 + r) & rmask) : ((p0 + r) % raw_ring);
                    out_u4[k] = __ldg(reinterpret_cast<const uint4*>(k_cache + (size_t)rp * 512) + c8);
                } else {
                    out_u4[k] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            int c0 = (ti - raw_tiles) * 16;
            int tile_len = c_end - c0;
            if (tile_len > 16) tile_len = 16;
            int nu4 = tile_len * 64;
            const uint4* src_u4 = reinterpret_cast<const uint4*>(comp_kv + (size_t)c0 * 512);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = t + k * 256;
                out_u4[k] = (i < nu4) ? __ldg(src_u4 + i) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto get_tile_len = [&](int ti) -> int {
        int tl = (ti < raw_tiles) ? (seq_len - (p_start + ti * 16)) : (c_end - (ti - raw_tiles) * 16);
        return (tl > 16) ? 16 : tl;
    };

    if (t_beg < t_end) {
        uint4 cur[4];
        load_tile(t_beg, cur);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = t + k * 256;
            reinterpret_cast<uint4*>(s_kv[i >> 6])[i & 63] = cur[k];
        }
        __syncthreads();
        for (int ti = t_beg; ti < t_end; ++ti) {
            int tile_len = get_tile_len(ti);
            uint4 nxt[4];
            bool has_next = (ti + 1 < t_end);
            if (has_next) {
                load_tile(ti + 1, nxt);
            }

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
                mqa_mma_m16n8k16_f32(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01);
                mqa_mma_m16n8k16_f32(s10, s11, s12, s13, a0, a1, a2, a3, b10, b11);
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
                mqa_mma_m16n8k16_f32(o0[nb], o1[nb], o2[nb], o3[nb], pa0, pa1, pa2, pa3, b0, b1);
            }
            __syncthreads();
            if (has_next) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int i = t + k * 256;
                    reinterpret_cast<uint4*>(s_kv[i >> 6])[i & 63] = nxt[k];
                }
                __syncthreads();
            }
        }
    }

    int col_w = warp * 64;
    float inv_l0 = (s_l[group_id] > 0.0f) ? (1.0f / s_l[group_id]) : 0.0f;
    float inv_l1 = (s_l[group_id + 8] > 0.0f) ? (1.0f / s_l[group_id + 8]) : 0.0f;
    size_t base0 = (((size_t)mr * n_heads + h0 + group_id) * n_splits + sp) * 512 + col_w;
    size_t base1 = (((size_t)mr * n_heads + h0 + group_id + 8) * n_splits + sp) * 512 + col_w;
    half2* po0 = reinterpret_cast<half2*>(partial_o + base0);
    half2* po1 = reinterpret_cast<half2*>(partial_o + base1);
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int c2 = nb * 4 + tid;
        po0[c2] = __float22half2_rn(make_float2(o0[nb] * inv_l0, o1[nb] * inv_l0));
        po1[c2] = __float22half2_rn(make_float2(o2[nb] * inv_l1, o3[nb] * inv_l1));
    }
    if (t < 16) {
        size_t ml_idx = (((size_t)mr * n_heads + h0 + t) * n_splits + sp) * 2;
        partial_ml[ml_idx] = s_m[t];
        partial_ml[ml_idx + 1] = s_l[t];
    }
}

__global__ void mqa_splitkv_reduce_f16_k(
    const half* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    half* __restrict__ out,
    int n_heads,
    int n_splits,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int rope_dim,
    float rope_theta,
    int rope_orig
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
        float w = (l > 0.0f) ? (l * exp2f((m - g_m) * 1.44269504f)) : 0.0f;
        g_l += w;
        const half2* po = reinterpret_cast<const half2*>(partial_o + o_base + (size_t)sp * 512);
        float2 pv = __half22float2(__ldg(po + t));
        a0 = fmaf(pv.x, w, a0);
        a1 = fmaf(pv.y, w, a1);
    }
    float inv = 1.0f / fmaxf(g_l, 1e-20f);
    float ox = a0 * inv, oy = a1 * inv;
    int rope_off2 = (512 - rope_dim) >> 1;
    if (rope_dim > 0 && t >= rope_off2) {
        int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
        float ang = ops_yarn_angle(start_pos + mr, t - rope_off2, rope_dim, rope_theta, rope_orig);
        float cs = __cosf(ang), sn = -__sinf(ang);
        float rx = ox * cs - oy * sn, ry = ox * sn + oy * cs;
        ox = rx; oy = ry;
    }
    half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h) * 512);
    oh2[t] = __float22half2_rn(make_float2(ox, oy));
}

extern "C" {

void rad_cuda_rms_norm_bf16w_f16(
    const half* x,
    const __nv_bfloat16* w,
    half* y,
    int M,
    int D,
    float eps,
    cudaStream_t stream
) {
    rms_norm_bf16w_f16_k<<<M, 256, 0, stream>>>(x, w, y, D, eps);
}

void rad_cuda_clamped_swiglu_f16(
    const half* gate,
    const half* up,
    half* out,
    int N,
    float limit,
    cudaStream_t stream
) {
    int elems = ((N & 3) == 0) ? (N >> 2) : N;
    clamped_swiglu_f16_k<<<(elems + 255) / 256, 256, 0, stream>>>(gate, up, out, N, limit);
}

void rad_cuda_moe_weighted_sum_f16(
    const half* expert_outs,
    const float* weights,
    const int* expert_ids,
    const half* shared_out,
    half* dst,
    int M,
    int top_k,
    int D,
    int expert_start,
    int n_local_experts,
    cudaStream_t stream
) {
    dim3 g(((D >> 2) + 255) / 256, M);
    moe_weighted_sum_f16_k<<<g, 256, 0, stream>>>(expert_outs, weights, expert_ids, shared_out, dst, top_k, D, expert_start, n_local_experts);
}

void rad_cuda_embed_to_mhc_f16(
    const __nv_bfloat16* table,
    const int* tok_ids,
    __nv_bfloat16* streams,
    int M,
    int D,
    cudaStream_t stream
) {
    dim3 grid((D + 255) / 256, M);
    embed_to_mhc_f16_k<<<grid, 256, 0, stream>>>(table, tok_ids, streams, D);
}

void rad_cuda_rms_norm_f32_bf16w_f16(
    const float* x,
    const __nv_bfloat16* w,
    half* y,
    int M,
    int D,
    float eps,
    cudaStream_t stream
) {
    rms_norm_f32_bf16w_f16_k<<<M, 256, 0, stream>>>(x, w, y, D, eps);
}

void rad_cuda_mhc_collapse_mean_f16(
    const __nv_bfloat16* streams,
    float* out,
    int M,
    int D,
    cudaStream_t stream
) {
    dim3 grid((D + 255) / 256, M);
    mhc_collapse_mean_f16_k<<<grid, 256, 0, stream>>>(streams, out, D);
}

void rad_cuda_kv_scatter_f16(
    const half* k_in, const half* v_in, half* k_cache, half* v_cache,
    int M, int start_pos, const int* d_start_pos, int max_ctx, int head_dim, cudaStream_t stream
) {
    int d8 = head_dim >> 3;
    int threads = (d8 < 64) ? 32 : ((d8 < 128) ? 64 : 128);
    dim3 grid((d8 + threads - 1) / threads, M);
    kv_scatter_f16_k<<<grid, threads, 0, stream>>>(k_in, v_in, k_cache, v_cache, start_pos, d_start_pos, max_ctx, head_dim);
}

void rad_cuda_rope_yarn_f16(
    half* q, half* k, int M, int n_q_heads, int n_kv_heads, int head_dim, int rope_dim,
    int start_pos, const int* d_start_pos, float theta, int orig_len, float sign, cudaStream_t stream
) {
    if (M <= 8 && n_q_heads >= 8 && n_kv_heads <= 8) {
        dim3 grid(M, (n_q_heads + 7) / 8);
        rope_yarn_f16_k<<<grid, 256, 0, stream>>>(
            q, k, M, n_q_heads, n_kv_heads, head_dim, rope_dim, start_pos, d_start_pos, theta, orig_len, sign, 1
        );
        return;
    }
    int n_blks = (M + 7) / 8;
    if (n_blks < 1) n_blks = 1;
    rope_yarn_f16_k<<<n_blks, 256, 0, stream>>>(
        q, k, M, n_q_heads, n_kv_heads, head_dim, rope_dim, start_pos, d_start_pos, theta, orig_len, sign, 0
    );
}

void rad_cuda_mhc_sinkhorn_mix_f16(
    __nv_bfloat16* streams,
    const half* branch_out,
    const half* peer_branch_out,
    const float* h_coeff,
    int M,
    int D,
    int sinkhorn_iters,
    float eps,
    cudaStream_t stream
) {
    dim3 grid(((D >> 2) + 255) / 256, M);
    mhc_sinkhorn_mix_f16_k<<<grid, 256, 0, stream>>>(
        streams, branch_out, peer_branch_out, h_coeff, D, sinkhorn_iters, eps
    );
}

__global__ void mtp_add_proj_to_mhc_f32_k(
    const __nv_bfloat16* __restrict__ embed,
    const int* __restrict__ tok_ids,
    const half* __restrict__ proj,
    __nv_bfloat16* __restrict__ streams,
    int D
) {
    int mr = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        int tid = tok_ids[mr];
        __nv_bfloat16 v = __float2bfloat16(__bfloat162float(embed[(size_t)tid * D + i]) + __half2float(proj[i]));
        __nv_bfloat16* sr = streams + (size_t)mr * 4 * D;
        sr[0 * D + i] = v;
        sr[1 * D + i] = v;
        sr[2 * D + i] = v;
        sr[3 * D + i] = v;
    }
}

void rad_cuda_mqa_attn_sink_causal_f16(
    const half* q, const half* k_cache, const half* v_cache, const half* comp_kv, const float* attn_sink,
    half* out, float* split_scratch, int M, int n_heads, int start_pos, const int* d_start_pos,
    int max_ctx, int raw_ring, int sliding_window, int comp_ratio, int head_dim, float scale,
    int rope_dim, float rope_theta, int rope_orig, cudaStream_t stream
) {
    if (head_dim == 512 && k_cache == v_cache && (n_heads % 16) == 0) {
        int base_ctas = (n_heads / 16) * M;
        if (split_scratch && M <= 16 && base_ctas < 48) {
            int n_splits = (48 + base_ctas - 1) / base_ctas;
            int sp_cap = 16;
            if (n_splits > sp_cap) n_splits = sp_cap;
            if (n_splits > 1) {
                half* partial_o_h = reinterpret_cast<half*>(split_scratch);
                size_t o_f32_elems = ((size_t)M * n_heads * n_splits * 512 + 1ULL) >> 1;
                float* partial_ml = split_scratch + o_f32_elems;
                mqa_flash_mma16_splitkv_f16_k<<<dim3(n_heads / 16, M, n_splits), 256, 0, stream>>>(
                    q, k_cache, comp_kv, attn_sink, partial_o_h, partial_ml,
                    n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio, scale, n_splits
                );
                mqa_splitkv_reduce_f16_k<<<dim3(n_heads, M), 256, 0, stream>>>(
                    partial_o_h, partial_ml, out, n_heads, n_splits, start_pos, d_start_pos, rope_dim, rope_theta, rope_orig
                );
                return;
            }
        }
        if (M >= 32 && (n_heads % 32) == 0) {
            mqa_flash_mma_f16_k<2, 1, false><<<dim3(n_heads / 32, M), 256, 0, stream>>>(q, k_cache, comp_kv, attn_sink, out, M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig);
            return;
        }
        if (M >= 1) { mqa_flash_mma_f16_k<1, 1, false><<<dim3(n_heads / 16, M), 256, 0, stream>>>(q, k_cache, comp_kv, attn_sink, out, M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig); return; }
    }
    if (head_dim == 512 && M >= 16 && (n_heads % 8) == 0) {
        mqa_attn_sink_causal_mh_f16_k<8><<<dim3(n_heads / 8, M), 256, 0, stream>>>(
            q, k_cache, v_cache, comp_kv, attn_sink, out, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    if (head_dim == 512 && M >= 2 && (n_heads % 4) == 0) {
        mqa_attn_sink_causal_mh_f16_k<4><<<dim3(n_heads / 4, M), 256, 0, stream>>>(
            q, k_cache, v_cache, comp_kv, attn_sink, out, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    size_t smem = (head_dim == 512) ? 0 : (size_t)head_dim * 2 * sizeof(float);
    mqa_attn_sink_causal_f16_k<<<dim3(n_heads, M), 256, smem, stream>>>(
        q, k_cache, v_cache, comp_kv, attn_sink, out, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio, head_dim, scale, rope_dim, rope_theta, rope_orig
    );
}

void rad_cuda_csa2_compress_pair_f16(
    const half* raw_kv, const half* raw_gate, const __nv_bfloat16* norm_w, half* comp_out,
    int c_start, int n_pairs, const int* d_start_pos, int m_tokens, int raw_ring,
    int head_dim, int rope_dim, float theta, int orig_len, float eps, cudaStream_t stream
) {
    if (n_pairs <= 0) return;
    csa2_compress_pair_f16_k<<<n_pairs, 256, 0, stream>>>(
        raw_kv, raw_gate, norm_w, comp_out, c_start, d_start_pos, m_tokens, raw_ring, head_dim, rope_dim, theta, orig_len, eps
    );
}

__global__ void engram_gate_f32_k(
    __nv_bfloat16* __restrict__ streams,
    const half* __restrict__ kv,
    const float* __restrict__ q_weight,
    const float* __restrict__ k_weight,
    int D,
    float eps
) {
    int r = blockIdx.x;
    int mr = blockIdx.y;
    int t = threadIdx.x;
    __nv_bfloat16* sr = streams + ((size_t)mr * 4 + r) * D;
    const half* kr = kv + ((size_t)mr * 5 + r) * D;
    const half* vr = kv + ((size_t)mr * 5 + 4) * D;
    const float* qw = q_weight + (size_t)r * D;
    const float* kw = k_weight + (size_t)r * D;

    float qss = 0.0f;
    float kss = 0.0f;
    float dot_raw = 0.0f;
    int d4 = D >> 2;
    uint2* sr4 = reinterpret_cast<uint2*>(sr);
    const uint2* kr4 = reinterpret_cast<const uint2*>(kr);
    const float4* qw4 = reinterpret_cast<const float4*>(qw);
    const float4* kw4 = reinterpret_cast<const float4*>(kw);
    for (int i = t; i < d4; i += blockDim.x) {
        uint2 sv = sr4[i];
        uint2 kvv = __ldg(kr4 + i);
        float4 qwv = __ldg(qw4 + i);
        float4 kwv = __ldg(kw4 + i);
        float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
        float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
        float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kvv.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kvv.y));
        qss = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, fmaf(q1.y, q1.y, qss))));
        kss = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k1.x, k1.x, fmaf(k1.y, k1.y, kss))));
        dot_raw = fmaf(q0.x * qwv.x, k0.x * kwv.x, fmaf(q0.y * qwv.y, k0.y * kwv.y, fmaf(q1.x * qwv.z, k1.x * kwv.z, fmaf(q1.y * qwv.w, k1.y * kwv.w, dot_raw))));
    }
    int lane = t & 31;
    int warp = t >> 5;
    __shared__ float sm_q[32];
    __shared__ float sm_k[32];
    __shared__ float sm_d[32];
    for (int m = 16; m > 0; m >>= 1) {
        qss += __shfl_xor_sync(0xFFFFFFFFu, qss, m);
        kss += __shfl_xor_sync(0xFFFFFFFFu, kss, m);
        dot_raw += __shfl_xor_sync(0xFFFFFFFFu, dot_raw, m);
    }
    if (lane == 0) {
        sm_q[warp] = qss;
        sm_k[warp] = kss;
        sm_d[warp] = dot_raw;
    }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float vq = (lane < nw) ? sm_q[lane] : 0.0f;
        float vk = (lane < nw) ? sm_k[lane] : 0.0f;
        float vd = (lane < nw) ? sm_d[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) {
            vq += __shfl_xor_sync(0xFFFFFFFFu, vq, m);
            vk += __shfl_xor_sync(0xFFFFFFFFu, vk, m);
            vd += __shfl_xor_sync(0xFFFFFFFFu, vd, m);
        }
        if (lane == 0) {
            float qinv = rsqrtf(vq / (float)D + eps);
            float kinv = rsqrtf(vk / (float)D + eps);
            float sc = (vd * (qinv * kinv)) * rsqrtf((float)D);
            float sc_s = copysignf(sqrtf(fmaxf(fabsf(sc), 1e-6f)), sc);
            sm_q[0] = 1.0f / (1.0f + expf(-sc_s));
        }
    }
    __syncthreads();
    float gate = sm_q[0];
    const uint2* vr4 = reinterpret_cast<const uint2*>(vr);
    for (int i = t; i < d4; i += blockDim.x) {
        uint2 sv = sr4[i];
        uint2 vv = __ldg(vr4 + i);
        float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
        float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
        float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(fmaf(gate, v0.x, q0.x), fmaf(gate, v0.y, q0.y));
        __nv_bfloat162 b1 = __floats2bfloat162_rn(fmaf(gate, v1.x, q1.x), fmaf(gate, v1.y, q1.y));
        sr4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }
}

void rad_cuda_engram_gate_f32(
    __nv_bfloat16* streams,
    const half* kv,
    const float* q_weight,
    const float* k_weight,
    int M,
    int D,
    float eps,
    cudaStream_t stream
) {
    dim3 grid(4, M);
    engram_gate_f32_k<<<grid, 256, 0, stream>>>(streams, kv, q_weight, k_weight, D, eps);
}

__global__ void engram_gate_split_f32_k(
    __nv_bfloat16* __restrict__ streams,
    const half* __restrict__ kv_lo,
    const half* __restrict__ kv_hi,
    const float* __restrict__ q_weight,
    const float* __restrict__ k_weight,
    int D,
    float eps
) {
    int r = blockIdx.x;
    int mr = blockIdx.y;
    int t = threadIdx.x;
    int half_n = (5 * D) >> 1;
    __nv_bfloat16* sr = streams + ((size_t)mr * 4 + r) * D;
    const half* lo_row = kv_lo + (size_t)mr * half_n;
    const half* hi_row = kv_hi + (size_t)mr * half_n;
    const float* qw = q_weight + (size_t)r * D;
    const float* kw = k_weight + (size_t)r * D;
    int k_base = r * D;
    int v_base = 4 * D - half_n;

    float qss = 0.0f;
    float kss = 0.0f;
    float dot_raw = 0.0f;
    int d4 = D >> 2;
    uint2* sr4 = reinterpret_cast<uint2*>(sr);
    const float4* qw4 = reinterpret_cast<const float4*>(qw);
    const float4* kw4 = reinterpret_cast<const float4*>(kw);
    for (int i = t; i < d4; i += blockDim.x) {
        uint2 sv = sr4[i];
        int kc = k_base + (i << 2);
        uint2 kvv = (kc < half_n)
            ? __ldg(reinterpret_cast<const uint2*>(lo_row + kc))
            : __ldg(reinterpret_cast<const uint2*>(hi_row + (kc - half_n)));
        float4 qwv = __ldg(qw4 + i);
        float4 kwv = __ldg(kw4 + i);
        float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
        float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
        float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kvv.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kvv.y));
        qss = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, fmaf(q1.y, q1.y, qss))));
        kss = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k1.x, k1.x, fmaf(k1.y, k1.y, kss))));
        dot_raw = fmaf(q0.x * qwv.x, k0.x * kwv.x, fmaf(q0.y * qwv.y, k0.y * kwv.y, fmaf(q1.x * qwv.z, k1.x * kwv.z, fmaf(q1.y * qwv.w, k1.y * kwv.w, dot_raw))));
    }
    int lane = t & 31;
    int warp = t >> 5;
    __shared__ float sm_q[32];
    __shared__ float sm_k[32];
    __shared__ float sm_d[32];
    for (int m = 16; m > 0; m >>= 1) {
        qss += __shfl_xor_sync(0xFFFFFFFFu, qss, m);
        kss += __shfl_xor_sync(0xFFFFFFFFu, kss, m);
        dot_raw += __shfl_xor_sync(0xFFFFFFFFu, dot_raw, m);
    }
    if (lane == 0) {
        sm_q[warp] = qss;
        sm_k[warp] = kss;
        sm_d[warp] = dot_raw;
    }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float vq = (lane < nw) ? sm_q[lane] : 0.0f;
        float vk = (lane < nw) ? sm_k[lane] : 0.0f;
        float vd = (lane < nw) ? sm_d[lane] : 0.0f;
        for (int m = 16; m > 0; m >>= 1) {
            vq += __shfl_xor_sync(0xFFFFFFFFu, vq, m);
            vk += __shfl_xor_sync(0xFFFFFFFFu, vk, m);
            vd += __shfl_xor_sync(0xFFFFFFFFu, vd, m);
        }
        if (lane == 0) {
            float qinv = rsqrtf(vq / (float)D + eps);
            float kinv = rsqrtf(vk / (float)D + eps);
            float sc = (vd * (qinv * kinv)) * rsqrtf((float)D);
            float sc_s = copysignf(sqrtf(fmaxf(fabsf(sc), 1e-6f)), sc);
            sm_q[0] = 1.0f / (1.0f + expf(-sc_s));
        }
    }
    __syncthreads();
    float gate = sm_q[0];
    const uint2* vr4 = reinterpret_cast<const uint2*>(hi_row + v_base);
    for (int i = t; i < d4; i += blockDim.x) {
        uint2 sv = sr4[i];
        uint2 vv = __ldg(vr4 + i);
        float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
        float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
        float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vv.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vv.y));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(fmaf(gate, v0.x, q0.x), fmaf(gate, v0.y, q0.y));
        __nv_bfloat162 b1 = __floats2bfloat162_rn(fmaf(gate, v1.x, q1.x), fmaf(gate, v1.y, q1.y));
        sr4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }
}

void rad_cuda_engram_gate_split_f32(
    __nv_bfloat16* streams,
    const half* kv_lo,
    const half* kv_hi,
    const float* q_weight,
    const float* k_weight,
    int M,
    int D,
    float eps,
    cudaStream_t stream
) {
    dim3 grid(4, M);
    engram_gate_split_f32_k<<<grid, 256, 0, stream>>>(streams, kv_lo, kv_hi, q_weight, k_weight, D, eps);
}

void rad_cuda_mtp_add_proj_to_mhc_f32(
    const __nv_bfloat16* embed,
    const int* tok_ids,
    const half* proj,
    __nv_bfloat16* streams,
    int M,
    int D,
    cudaStream_t stream
) {
    dim3 grid((D + 255) / 256, M);
    mtp_add_proj_to_mhc_f32_k<<<grid, 256, 0, stream>>>(embed, tok_ids, proj, streams, D);
}

__global__ void mhc_collapse_mean_to_f16_k(
    const __nv_bfloat16* __restrict__ streams,
    half* __restrict__ out,
    int D,
    int out_stride,
    int out_col_off
) {
    int mr = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        const __nv_bfloat16* sr = streams + (size_t)mr * 4 * D;
        float v = (0.25f / 16.0f) * (
            __bfloat162float(sr[0 * D + i]) +
            __bfloat162float(sr[1 * D + i]) +
            __bfloat162float(sr[2 * D + i]) +
            __bfloat162float(sr[3 * D + i])
        );
        v = fmaxf(fminf(v, 65000.0f), -65000.0f);
        out[(size_t)mr * out_stride + out_col_off + i] = __float2half(v);
    }
}

void rad_cuda_mhc_collapse_mean_to_f16(
    const __nv_bfloat16* streams,
    half* out,
    int M,
    int D,
    int out_stride,
    int out_col_off,
    cudaStream_t stream
) {
    dim3 grid((D + 255) / 256, M);
    mhc_collapse_mean_to_f16_k<<<grid, 256, 0, stream>>>(streams, out, D, out_stride, out_col_off);
}

__global__ __launch_bounds__(128)
void rms_norm_unit_f16_k(
    half* __restrict__ x,
    int D,
    float eps
) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    int d4 = D >> 2;
    uint2* xr = reinterpret_cast<uint2*>(x + (size_t)row * D);
    float ss = 0.0f;
    for (int i = t; i < d4; i += 128) {
        uint2 q = xr[i];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
        ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
    }
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? sm[lane] : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) sm[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = t; i < d4; i += 128) {
        uint2 q = xr[i];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
        half2 h0 = __float22half2_rn(make_float2(f0.x * inv, f0.y * inv));
        half2 h1 = __float22half2_rn(make_float2(f1.x * inv, f1.y * inv));
        xr[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

void rad_cuda_rms_norm_unit_f16(
    half* x,
    int rows,
    int D,
    float eps,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    rms_norm_unit_f16_k<<<rows, 128, 0, stream>>>(x, D, eps);
}

__global__ __launch_bounds__(256)
void row_logsumexp_target_f16_k(
    const half* __restrict__ logits,
    const int* __restrict__ target_ids,
    float* __restrict__ out_stats,
    int vocab_offset,
    int V_local
) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    const half* lr = logits + (size_t)row * V_local;

    float mx = -1e30f;
    int v4 = V_local >> 2;
    const uint2* lr4 = reinterpret_cast<const uint2*>(lr);
    for (int i = t; i < v4; i += 256) {
        uint2 q = lr4[i];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
        mx = fmaxf(mx, fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)));
    }
    for (int j = (v4 << 2) + t; j < V_local; j += 256) {
        mx = fmaxf(mx, __half2float(lr[j]));
    }
    for (int m = 16; m > 0; m >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
    }
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : -1e30f;
        for (int m = 4; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float row_mx = sm[0];

    float se = 0.0f;
    for (int i = t; i < v4; i += 256) {
        uint2 q = lr4[i];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&q.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&q.y));
        se += expf(f0.x - row_mx) + expf(f0.y - row_mx) + expf(f1.x - row_mx) + expf(f1.y - row_mx);
    }
    for (int j = (v4 << 2) + t; j < V_local; j += 256) {
        se += expf(__half2float(lr[j]) - row_mx);
    }
    for (int m = 16; m > 0; m >>= 1) {
        se += __shfl_xor_sync(0xFFFFFFFFu, se, m);
    }
    if (lane == 0) sm[warp] = se;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
        if (lane == 0) {
            int tid = target_ids[row];
            float tval = nanf("");
            if (tid >= vocab_offset && tid < vocab_offset + V_local) {
                tval = __half2float(lr[tid - vocab_offset]);
            }
            out_stats[row * 3 + 0] = row_mx;
            out_stats[row * 3 + 1] = v;
            out_stats[row * 3 + 2] = tval;
        }
    }
}

void rad_cuda_row_logsumexp_target_f16(
    const half* logits,
    const int* target_ids,
    float* out_stats,
    int M,
    int vocab_offset,
    int V_local,
    cudaStream_t stream
) {
    if (M <= 0 || V_local <= 0) return;
    row_logsumexp_target_f16_k<<<M, 256, 0, stream>>>(logits, target_ids, out_stats, vocab_offset, V_local);
}

void rad_cuda_mqa_attn_sink_causal_fp8_woa_f16(
    const half* q, const half* k_cache, const half* comp_kv, const float* attn_sink,
    void* out_fp8_and_sc, int M, int n_heads, int start_pos, const int* d_start_pos,
    int max_ctx, int raw_ring, int sliding_window, int comp_ratio, float scale,
    int rope_dim, float rope_theta, int rope_orig, cudaStream_t stream
) {
    static const bool use_nt2 = []() {
        const char* e = std::getenv("RAD_MQA_PF_NT2");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    if ((n_heads % 32) == 0) {
        if (use_nt2 && M >= 2) {
            mqa_flash_mma_f16_k<2, 2, true><<<dim3(n_heads / 32, (M + 1) / 2), 256, 0, stream>>>(
                q, k_cache, comp_kv, attn_sink, reinterpret_cast<half*>(out_fp8_and_sc),
                M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio,
                scale, rope_dim, rope_theta, rope_orig
            );
        } else {
            mqa_flash_mma_f16_k<2, 1, true><<<dim3(n_heads / 32, M), 256, 0, stream>>>(
                q, k_cache, comp_kv, attn_sink, reinterpret_cast<half*>(out_fp8_and_sc),
                M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio,
                scale, rope_dim, rope_theta, rope_orig
            );
        }
    } else {
        mqa_flash_mma_f16_k<1, 1, true><<<dim3(n_heads / 16, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, reinterpret_cast<half*>(out_fp8_and_sc),
            M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio,
            scale, rope_dim, rope_theta, rope_orig
        );
    }
    int m_pad = (M + 127) & ~127;
    if (m_pad > M) {
        int G = n_heads >> 3;
        uint8_t* sc_base = reinterpret_cast<uint8_t*>(out_fp8_and_sc) + (size_t)M * n_heads * 512ULL;
        size_t tot = (size_t)G * (m_pad - M) * 128ULL;
        ops_pad_mxfp8_scales_127_k<<<(int)((tot + 255) / 256), 256, 0, stream>>>(sc_base, G, M, m_pad, 128);
    }
}

void rad_cuda_mqa_attn_sink_causal_tree_f16(
    const half* q, const half* k_cache, const half* comp_kv, const int* topk_idx, const float* attn_sink,
    half* out, int M, int n_heads, int start_pos, const int* d_start_pos,
    int main_len, int fork_depth, int max_ctx, int raw_ring, int sliding_window,
    int comp_ratio, int topk, float scale, int rope_dim, float rope_theta, int rope_orig, cudaStream_t stream
) {
    mqa_flash_mma_tree_f16_k<<<dim3(n_heads / 16, M), 256, 0, stream>>>(
        q, k_cache, comp_kv, topk_idx, attn_sink, out, M, n_heads, start_pos, d_start_pos,
        main_len, fork_depth, max_ctx, raw_ring, sliding_window, comp_ratio, topk,
        scale, rope_dim, rope_theta, rope_orig
    );
}

void rad_cuda_rope_yarn_tree_f16(
    half* q, half* k, int M, int n_q_heads, int n_k_heads, int head_dim, int rope_dim,
    int start_pos, const int* d_start_pos, int main_len, int fork_depth,
    float theta, int orig_len, float mscale, cudaStream_t stream
) {
    if (M <= 0 || rope_dim <= 0) return;
    int tot_h = n_q_heads + (k ? n_k_heads : 0);
    int threads = (rope_dim >> 1);
    if (threads < 32) threads = 32;
    rope_yarn_tree_f16_k<<<dim3(tot_h, M), threads, 0, stream>>>(
        q, k, n_q_heads, n_k_heads, head_dim, rope_dim, start_pos, d_start_pos,
        main_len, fork_depth, theta, orig_len, mscale
    );
}

void rad_cuda_kv_copy_rows_f16(
    half* k_ring, int src_pos, int dst_pos, int count, int raw_ring, int head_dim, cudaStream_t stream
) {
    if (count <= 0) return;
    int d8 = head_dim >> 3;
    kv_copy_rows_f16_k<<<dim3((d8 + 255) / 256, count), 256, 0, stream>>>(
        k_ring, src_pos, dst_pos, count, raw_ring, head_dim
    );
}

__global__ void dspark_l0_dedup_scatter_f16_k(
    __nv_bfloat16* __restrict__ streams,
    half* __restrict__ q,
    half* __restrict__ kv_normed,
    float* __restrict__ h_coeff,
    float* __restrict__ pre_a,
    int blk,
    int d_hidden,
    int q_dim,
    int head_dim
) {
    int r = blockIdx.y + 1;
    if (r >= blk) return;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s_u4 = (4 * d_hidden) >> 3;
    int q_u4 = q_dim >> 3;
    int k_u4 = head_dim >> 3;
    if (tid < s_u4) {
        const uint4* src = reinterpret_cast<const uint4*>(streams + (size_t)4 * d_hidden);
        uint4* dst = reinterpret_cast<uint4*>(streams + (size_t)r * 4 * d_hidden);
        dst[tid] = src[tid];
    } else if (tid < s_u4 + q_u4) {
        int qi = tid - s_u4;
        const uint4* src = reinterpret_cast<const uint4*>(q + (size_t)q_dim);
        uint4* dst = reinterpret_cast<uint4*>(q + (size_t)r * q_dim);
        dst[qi] = src[qi];
    } else if (tid < s_u4 + q_u4 + k_u4) {
        int ki = tid - s_u4 - q_u4;
        const uint4* src = reinterpret_cast<const uint4*>(kv_normed + (size_t)head_dim);
        uint4* dst = reinterpret_cast<uint4*>(kv_normed + (size_t)r * head_dim);
        dst[ki] = src[ki];
    } else if (tid == s_u4 + q_u4 + k_u4) {
        for (int c = 0; c < 24; ++c) h_coeff[(size_t)r * 24 + c] = h_coeff[24 + c];
        for (int c = 0; c < 4; ++c) pre_a[(size_t)r * 4 + c] = pre_a[4 + c];
    }
}

void rad_cuda_dspark_l0_dedup_scatter_f16(
    __nv_bfloat16* streams,
    half* q,
    half* kv_normed,
    float* h_coeff,
    float* pre_a,
    int blk,
    int d_hidden,
    int q_dim,
    int head_dim,
    cudaStream_t stream
) {
    if (blk <= 2) return;
    int tot = ((4 * d_hidden + q_dim + head_dim) >> 3) + 1;
    dim3 grid((tot + 255) / 256, blk - 1);
    dspark_l0_dedup_scatter_f16_k<<<grid, 256, 0, stream>>>(
        streams, q, kv_normed, h_coeff, pre_a, blk, d_hidden, q_dim, head_dim
    );
}

__global__ void dspark_l0_prefix_dedup_scatter_f16_k(
    __nv_bfloat16* __restrict__ streams,
    half* __restrict__ q,
    half* __restrict__ kv_normed,
    float* __restrict__ h_coeff,
    float* __restrict__ pre_a,
    int src_r,
    int cur_blk,
    int d_hidden,
    int q_dim,
    int head_dim
) {
    int r = src_r + 1 + (int)blockIdx.y;
    if (r >= cur_blk) return;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s_u4 = (4 * d_hidden) >> 3;
    int q_u4 = q_dim >> 3;
    int k_u4 = head_dim >> 3;
    if (tid < s_u4) {
        const uint4* src = reinterpret_cast<const uint4*>(streams + (size_t)src_r * 4 * d_hidden);
        uint4* dst = reinterpret_cast<uint4*>(streams + (size_t)r * 4 * d_hidden);
        dst[tid] = src[tid];
    } else if (tid < s_u4 + q_u4) {
        int qi = tid - s_u4;
        const uint4* src = reinterpret_cast<const uint4*>(q + (size_t)src_r * q_dim);
        uint4* dst = reinterpret_cast<uint4*>(q + (size_t)r * q_dim);
        dst[qi] = src[qi];
    } else if (tid < s_u4 + q_u4 + k_u4) {
        int ki = tid - s_u4 - q_u4;
        const uint4* src = reinterpret_cast<const uint4*>(kv_normed + (size_t)src_r * head_dim);
        uint4* dst = reinterpret_cast<uint4*>(kv_normed + (size_t)r * head_dim);
        dst[ki] = src[ki];
    } else if (tid == s_u4 + q_u4 + k_u4) {
        for (int c = 0; c < 24; ++c) h_coeff[(size_t)r * 24 + c] = h_coeff[(size_t)src_r * 24 + c];
        for (int c = 0; c < 4; ++c) pre_a[(size_t)r * 4 + c] = pre_a[(size_t)src_r * 4 + c];
    }
}

void rad_cuda_dspark_l0_prefix_dedup_scatter_f16(
    __nv_bfloat16* streams,
    half* q,
    half* kv_normed,
    float* h_coeff,
    float* pre_a,
    int head_off,
    int cur_blk,
    int d_hidden,
    int q_dim,
    int head_dim,
    cudaStream_t stream
) {
    int src_r = head_off + 1;
    int n_dst = cur_blk - (src_r + 1);
    if (n_dst <= 0) return;
    int tot = ((4 * d_hidden + q_dim + head_dim) >> 3) + 1;
    dim3 grid((tot + 255) / 256, n_dst);
    dspark_l0_prefix_dedup_scatter_f16_k<<<grid, 256, 0, stream>>>(
        streams, q, kv_normed, h_coeff, pre_a, src_r, cur_blk, d_hidden, q_dim, head_dim
    );
}

__global__ void dspark_l0_dedup_multi_s1_f16_k(
    __nv_bfloat16* __restrict__ streams,
    half* __restrict__ q,
    half* __restrict__ kv_normed,
    float* __restrict__ h_coeff,
    float* __restrict__ pre_a,
    int n_users,
    int blk,
    int d_hidden,
    int q_dim,
    int head_dim
) {
    int dst_r = blockIdx.y + blk;
    if (dst_r >= n_users * blk) return;
    int u = dst_r / blk;
    int j = dst_r - u * blk;
    int src_r = (j == 0) ? u : n_users;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s_u4 = (4 * d_hidden) >> 3;
    int q_u4 = q_dim >> 3;
    int k_u4 = head_dim >> 3;
    if (tid < s_u4) {
        const uint4* src = reinterpret_cast<const uint4*>(streams + (size_t)src_r * 4 * d_hidden);
        uint4* dst = reinterpret_cast<uint4*>(streams + (size_t)dst_r * 4 * d_hidden);
        dst[tid] = src[tid];
    } else if (tid < s_u4 + q_u4) {
        int qi = tid - s_u4;
        const uint4* src = reinterpret_cast<const uint4*>(q + (size_t)src_r * q_dim);
        uint4* dst = reinterpret_cast<uint4*>(q + (size_t)dst_r * q_dim);
        dst[qi] = src[qi];
    } else if (tid < s_u4 + q_u4 + k_u4) {
        int ki = tid - s_u4 - q_u4;
        const uint4* src = reinterpret_cast<const uint4*>(kv_normed + (size_t)src_r * head_dim);
        uint4* dst = reinterpret_cast<uint4*>(kv_normed + (size_t)dst_r * head_dim);
        dst[ki] = src[ki];
    } else if (tid == s_u4 + q_u4 + k_u4) {
        for (int c = 0; c < 24; ++c) h_coeff[(size_t)dst_r * 24 + c] = h_coeff[(size_t)src_r * 24 + c];
        for (int c = 0; c < 4; ++c) pre_a[(size_t)dst_r * 4 + c] = pre_a[(size_t)src_r * 4 + c];
    }
}

__global__ void dspark_l0_dedup_multi_s2_f16_k(
    __nv_bfloat16* __restrict__ streams,
    half* __restrict__ q,
    half* __restrict__ kv_normed,
    float* __restrict__ h_coeff,
    float* __restrict__ pre_a,
    int blk,
    int d_hidden,
    int q_dim,
    int head_dim
) {
    int dst_r = blockIdx.y + 1;
    if (dst_r >= blk) return;
    int src_r = blk + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s_u4 = (4 * d_hidden) >> 3;
    int q_u4 = q_dim >> 3;
    int k_u4 = head_dim >> 3;
    if (tid < s_u4) {
        const uint4* src = reinterpret_cast<const uint4*>(streams + (size_t)src_r * 4 * d_hidden);
        uint4* dst = reinterpret_cast<uint4*>(streams + (size_t)dst_r * 4 * d_hidden);
        dst[tid] = src[tid];
    } else if (tid < s_u4 + q_u4) {
        int qi = tid - s_u4;
        const uint4* src = reinterpret_cast<const uint4*>(q + (size_t)src_r * q_dim);
        uint4* dst = reinterpret_cast<uint4*>(q + (size_t)dst_r * q_dim);
        dst[qi] = src[qi];
    } else if (tid < s_u4 + q_u4 + k_u4) {
        int ki = tid - s_u4 - q_u4;
        const uint4* src = reinterpret_cast<const uint4*>(kv_normed + (size_t)src_r * head_dim);
        uint4* dst = reinterpret_cast<uint4*>(kv_normed + (size_t)dst_r * head_dim);
        dst[ki] = src[ki];
    } else if (tid == s_u4 + q_u4 + k_u4) {
        for (int c = 0; c < 24; ++c) h_coeff[(size_t)dst_r * 24 + c] = h_coeff[(size_t)src_r * 24 + c];
        for (int c = 0; c < 4; ++c) pre_a[(size_t)dst_r * 4 + c] = pre_a[(size_t)src_r * 4 + c];
    }
}

void rad_cuda_dspark_l0_dedup_multi_scatter_f16(
    __nv_bfloat16* streams,
    half* q,
    half* kv_normed,
    float* h_coeff,
    float* pre_a,
    int n_users,
    int blk,
    int d_hidden,
    int q_dim,
    int head_dim,
    cudaStream_t stream
) {
    if (n_users < 2 || n_users >= blk || blk <= 2) return;
    int tot = ((4 * d_hidden + q_dim + head_dim) >> 3) + 1;
    int gx = (tot + 255) / 256;
    dim3 g1(gx, (n_users - 1) * blk);
    dspark_l0_dedup_multi_s1_f16_k<<<g1, 256, 0, stream>>>(
        streams, q, kv_normed, h_coeff, pre_a, n_users, blk, d_hidden, q_dim, head_dim
    );
    dim3 g2(gx, blk - 1);
    dspark_l0_dedup_multi_s2_f16_k<<<g2, 256, 0, stream>>>(
        streams, q, kv_normed, h_coeff, pre_a, blk, d_hidden, q_dim, head_dim
    );
}

void rad_cuda_engram_decode_fp8_to_f16(
    const void* packed_fp8_sc, void* out_f16, int total_cols, cudaStream_t stream
) {
    if (total_cols <= 0) return;
    engram_decode_fp8_to_f16_k<<<total_cols, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(packed_fp8_sc), reinterpret_cast<half*>(out_f16), total_cols
    );
}

}
