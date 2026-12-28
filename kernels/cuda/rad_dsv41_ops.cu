#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include <cstdlib>
#include <mutex>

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
    sc_swz[(size_t)g * M_pad * K_blk_pad + ops_swz128x4_off(r, kb, K_blk_pad)] = 0u;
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

static __device__ __constant__ double c_ops_rope_raw_10k[32] = {
    1.00000000000000000e+00, 7.49894209332455874e-01, 5.62341325190349073e-01, 4.21696503428582226e-01,
    3.16227766016837941e-01, 2.37137370566165517e-01, 1.77827941003892293e-01, 1.33352143216332403e-01,
    1.00000000000000006e-01, 7.49894209332455791e-02, 5.62341325190349114e-02, 4.21696503428582239e-02,
    3.16227766016837913e-02, 2.37137370566165538e-02, 1.77827941003892293e-02, 1.33352143216332406e-02,
    1.00000000000000002e-02, 7.49894209332455791e-03, 5.62341325190349097e-03, 4.21696503428582292e-03,
    3.16227766016837939e-03, 2.37137370566165538e-03, 1.77827941003892275e-03, 1.33352143216332406e-03,
    1.00000000000000002e-03, 7.49894209332455856e-04, 5.62341325190349097e-04, 4.21696503428582237e-04,
    3.16227766016837939e-04, 2.37137370566165538e-04, 1.77827941003892270e-04, 1.33352143216332395e-04
};

static __device__ __constant__ double c_ops_rope_raw_160k[32] = {
    1.00000000000000000e+00, 6.87656021933632067e-01, 4.72870804501587916e-01, 3.25172456312118163e-01,
    2.23606797749978964e-01, 1.53764561018068763e-01, 1.05737126344056409e-01, 7.27107716724476882e-02,
    5.00000000000000028e-02, 3.43828010966816047e-02, 2.36435402250793937e-02, 1.62586228156059096e-02,
    1.11803398874989485e-02, 7.68822805090343866e-03, 5.28685631720282080e-03, 3.63553858362238415e-03,
    2.50000000000000005e-03, 1.71914005483408028e-03, 1.18217701125396973e-03, 8.12931140780295434e-04,
    5.59016994374947470e-04, 3.84411402545171922e-04, 2.64342815860141040e-04, 1.81776929181119202e-04,
    1.25000000000000003e-04, 8.59570027417040167e-05, 5.91088505626984905e-05, 4.06465570390147717e-05,
    2.79508497187473722e-05, 1.92205701272585975e-05, 1.32171407930070517e-05, 9.08884645905596112e-06
};

static __device__ __constant__ double c_ops_rope_yarn_10k[32] = {
    1.00000000000000000e+00, 7.49894209332455874e-01, 5.62341325190349073e-01, 4.21696503428582226e-01,
    3.16227766016837941e-01, 2.37137370566165517e-01, 1.77827941003892293e-01, 1.33352143216332403e-01,
    1.00000000000000006e-01, 7.49894209332455791e-02, 5.62341325190349114e-02, 4.21696503428582239e-02,
    3.16227766016837913e-02, 2.37137370566165538e-02, 1.77827941003892293e-02, 1.33352143216332406e-02,
    1.00000000000000002e-02, 7.49894209332455791e-03, 5.62341325190349097e-03, 4.21696503428582292e-03,
    3.16227766016837939e-03, 2.20036117881105501e-03, 1.52179680282177039e-03, 1.04501919924337408e-03,
    7.11538461538461478e-04, 4.79499662698156914e-04, 3.19020559482986515e-04, 2.08820864678576783e-04,
    1.33788670237892964e-04, 8.32260964006254167e-05, 4.95866373953161025e-05, 2.75679911456841033e-05
};

static __device__ __constant__ double c_ops_rope_yarn_160k[32] = {
    1.00000000000000000e+00, 6.87656021933632067e-01, 4.72870804501587916e-01, 3.25172456312118163e-01,
    2.23606797749978964e-01, 1.53764561018068763e-01, 1.05737126344056409e-01, 7.27107716724476882e-02,
    5.00000000000000028e-02, 3.43828010966816047e-02, 2.36435402250793937e-02, 1.62586228156059096e-02,
    1.11803398874989485e-02, 7.68822805090343866e-03, 5.28685631720282080e-03, 3.63553858362238415e-03,
    2.26562500000000028e-03, 1.39680129455269021e-03, 8.49689726838790695e-04, 5.08081962987684673e-04,
    2.96977778261690850e-04, 1.68179988613512740e-04, 9.08678429519234961e-05, 4.54442322952797938e-05,
    1.95312499999999970e-05, 5.37231267135650104e-06, 3.69430316016865566e-06, 2.54040981493842323e-06,
    1.74692810742171076e-06, 1.20128563295366234e-06, 8.26071299562940729e-07, 5.68052903690997570e-07
};

__device__ __forceinline__ float ops_yarn_angle(int pos, int ri, int rope_dim, float theta, int orig_len) {
    double freq;
    if (rope_dim == 64 && (unsigned)ri < 32u && (orig_len == 65536 || orig_len <= 0) && (theta == 160000.0f || theta == 10000.0f)) {
        if (orig_len == 65536) {
            freq = (theta == 160000.0f) ? c_ops_rope_yarn_160k[ri] : c_ops_rope_yarn_10k[ri];
        } else {
            freq = (theta == 160000.0f) ? c_ops_rope_raw_160k[ri] : c_ops_rope_raw_10k[ri];
        }
    } else {
        double d_theta = (double)theta;
        double d_rdim = (double)rope_dim;
        freq = pow(d_theta, -(double)(2 * ri) / d_rdim);
        if (orig_len > 0) {
            constexpr double two_pi = 6.28318530717958647692;
            double orig_ctx = (double)orig_len;
            double inv_2logt = 0.5 / log(d_theta);
            double low = fmax(floor(d_rdim * log(orig_ctx / (32.0 * two_pi)) * inv_2logt), 0.0);
            double high = fmin(ceil(d_rdim * log(orig_ctx / two_pi) * inv_2logt), (double)(rope_dim - 1));
            double ramp = fmin(fmax(((double)ri - low) / fmax(high - low, 0.001), 0.0), 1.0);
            freq = (freq / 16.0) * ramp + freq * (1.0 - ramp);
        }
    }
    double ang = (double)pos * freq;
    ang -= rint(ang * 0.15915494309189533577) * 6.28318530717958647692;
    return (float)ang;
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
    float ang = ops_yarn_angle(start_pos + mr, i, rope_dim, theta, orig_len);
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
            float sn, cs;
            sincosf(ang, &sn, &cs);
            sn = -sn;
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

__global__ void __launch_bounds__(128, 8) csa2_compress_pair_u2_f16_k(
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
    int d4 = head_dim >> 2;
    int r0 = (2 * c) % raw_ring;
    int r1 = (2 * c + 1) % raw_ring;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    float ss = 0.0f;
    if (t < d4) {
        uint2 g0q = __ldg(reinterpret_cast<const uint2*>(raw_gate + (size_t)r0 * head_dim) + t);
        uint2 g1q = __ldg(reinterpret_cast<const uint2*>(raw_gate + (size_t)r1 * head_dim) + t);
        uint2 k0q = __ldg(reinterpret_cast<const uint2*>(raw_kv + (size_t)r0 * head_dim) + t);
        uint2 k1q = __ldg(reinterpret_cast<const uint2*>(raw_kv + (size_t)r1 * head_dim) + t);
        float2 g0a = __half22float2(*reinterpret_cast<const half2*>(&g0q.x));
        float2 g0b = __half22float2(*reinterpret_cast<const half2*>(&g0q.y));
        float2 g1a = __half22float2(*reinterpret_cast<const half2*>(&g1q.x));
        float2 g1b = __half22float2(*reinterpret_cast<const half2*>(&g1q.y));
        float2 k0a = __half22float2(*reinterpret_cast<const half2*>(&k0q.x));
        float2 k0b = __half22float2(*reinterpret_cast<const half2*>(&k0q.y));
        float2 k1a = __half22float2(*reinterpret_cast<const half2*>(&k1q.x));
        float2 k1b = __half22float2(*reinterpret_cast<const half2*>(&k1q.y));
        auto mix1 = [](float sc0, float sc1, float a, float b) -> float {
            float mx = fmaxf(sc0, sc1);
            float e0 = exp2f((sc0 - mx) * 1.44269504f);
            float e1 = exp2f((sc1 - mx) * 1.44269504f);
            float w0 = e0 / (e0 + e1);
            return w0 * a + (1.0f - w0) * b;
        };
        v0 = mix1(g0a.x, g1a.x, k0a.x, k1a.x);
        v1 = mix1(g0a.y, g1a.y, k0a.y, k1a.y);
        v2 = mix1(g0b.x, g1b.x, k0b.x, k1b.x);
        v3 = mix1(g0b.y, g1b.y, k0b.y, k1b.y);
        ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    }
    int lane = t & 31;
    int warp = t >> 5;
    __shared__ float sm[4];
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? sm[lane] : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) sm[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();
    if (t < d4) {
        float inv = sm[0];
        uint2 nwq = __ldg(reinterpret_cast<const uint2*>(norm_w) + t);
        float2 nwa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwq.x));
        float2 nwb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwq.y));
        v0 = v0 * inv * nwa.x;
        v1 = v1 * inv * nwa.y;
        v2 = v2 * inv * nwb.x;
        v3 = v3 * inv * nwb.y;
        int col = t << 2;
        int rope_off = head_dim - rope_dim;
        if (col >= rope_off) {
            int ri = (col - rope_off) >> 1;
            float ang0 = ops_yarn_angle(2 * c, ri, rope_dim, theta, orig_len);
            float sn0, cs0;
            sincosf(ang0, &sn0, &cs0);
            float r0a = v0 * cs0 - v1 * sn0;
            float r1a = v0 * sn0 + v1 * cs0;
            v0 = r0a; v1 = r1a;
            float ang1 = ops_yarn_angle(2 * c, ri + 1, rope_dim, theta, orig_len);
            float sn1, cs1;
            sincosf(ang1, &sn1, &cs1);
            float r0b = v2 * cs1 - v3 * sn1;
            float r1b = v2 * sn1 + v3 * cs1;
            v2 = r0b; v3 = r1b;
        }
        half2 h01 = __floats2half2_rn(v0, v1);
        half2 h23 = __floats2half2_rn(v2, v3);
        uint2 oq;
        oq.x = *reinterpret_cast<const uint32_t*>(&h01);
        oq.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(comp_out + (size_t)c * head_dim)[t] = oq;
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
        float ang = ops_yarn_angle(2 * c, t, rope_dim, theta, orig_len);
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
        sincosf(ang, &r_sn, &r_cs);
        r_sn = -r_sn;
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

__device__ __forceinline__ void mqa_mma_m16n8k16_f16_acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mqa_mma_m16n8k16_f16_zero(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    uint32_t z = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z)
    );
}

__device__ __forceinline__ uint32_t ops_scale_h2_u32(uint32_t h2_u32, float scale) {
    float2 f = __half22float2(*reinterpret_cast<const half2*>(&h2_u32));
    half2 h = __float22half2_rn(make_float2(f.x * scale, f.y * scale));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void ops_cp_async16(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#else
    *reinterpret_cast<uint4*>(smem_dst) = valid ? __ldg(reinterpret_cast<const uint4*>(gmem_src)) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void ops_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}

__device__ __forceinline__ void ops_cp_async_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n");
#endif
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

    __shared__ alignas(16) half s_kv[2][16][520];
    __shared__ float s_sp[8][16][16];
    __shared__ half s_p[P][16][16];
    __shared__ float s_m[P][16];
    __shared__ float s_l[P][16];
    __shared__ float s_alpha[P][16];

    const bool do_q_rope = (rope_dim < 0);
    const int rdim = do_q_rope ? -rope_dim : rope_dim;
    const int rope_off = 512 - rdim;
    const int half_r = rdim >> 1;
    float* s_qcs = &s_sp[0][0][0];
    float* s_qsn = s_qcs + NT_BLK * 256;
    if (do_q_rope && half_r > 0) {
        int tot_r = NT_BLK * half_r;
        for (int idx = t; idx < tot_r; idx += 256) {
            int tg_i = idx / half_r;
            int ri = idx - tg_i * half_r;
            int m_i = mr0 + tg_i;
            if (m_i < M) {
                float ang = ops_yarn_angle(start_pos + m_i, ri, rdim, rope_theta, rope_orig);
                float sn, cs;
                sincosf(ang, &sn, &cs);
                s_qcs[tg_i * 256 + ri] = cs;
                s_qsn[tg_i * 256 + ri] = sn;
            }
        }
        __syncthreads();
    }

    uint32_t qa0[P][4], qa1[P][4], qa2[P][4], qa3[P][4];
    int k_base = warp * 64;
    bool q_in_rope = (do_q_rope && half_r > 0 && k_base + 64 > rope_off);
    #pragma unroll
    for (int pg = 0; pg < P; ++pg) {
        int hg = pg % NH_BLK;
        int tg = pg / NH_BLK;
        int mr = mr0 + tg;
        if (mr < M) {
            const half* qr0 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + k_base;
            const half* qr1 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + k_base;
            auto load_q_raw = [&](const half* ptr, int c_local) -> uint32_t {
                uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(ptr + c_local));
                if (q_in_rope) {
                    int col_abs = k_base + c_local;
                    if (col_abs >= rope_off) {
                        int ri = (col_abs - rope_off) >> 1;
                        float cs = s_qcs[tg * 256 + ri];
                        float sn = s_qsn[tg * 256 + ri];
                        float2 xv = __half22float2(*reinterpret_cast<const half2*>(&raw));
                        half2 rh = __float22half2_rn(make_float2(xv.x * cs - xv.y * sn, xv.x * sn + xv.y * cs));
                        raw = *reinterpret_cast<const uint32_t*>(&rh);
                    }
                }
                return raw;
            };
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c0 = ks * 16 + tid * 2;
                qa0[pg][ks] = load_q_raw(qr0, c0);
                qa1[pg][ks] = load_q_raw(qr1, c0);
                qa2[pg][ks] = load_q_raw(qr0, c0 + 8);
                qa3[pg][ks] = load_q_raw(qr1, c0 + 8);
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

    auto process_tile = [&](int kv_base, bool is_comp, int buf, bool has_next) {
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
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko1]);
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
            half2 vb0 = __halves2half2(s_kv[buf][tid * 2][col], s_kv[buf][tid * 2 + 1][col]);
            half2 vb1 = __halves2half2(s_kv[buf][tid * 2 + 8][col], s_kv[buf][tid * 2 + 9][col]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
            #pragma unroll
            for (int pg = 0; pg < P; ++pg) {
                mqa_mma_m16n8k16_f32(o0[pg][nb], o1[pg][nb], o2[pg][nb], o3[pg][nb], pa0[pg], pa1[pg], pa2[pg], pa3[pg], b0, b1);
            }
        }
        if (has_next) ops_cp_async_wait0();
        __syncthreads();
    };

    if (p_min < s_max) {
        int rmask = raw_ring - 1;
        bool pow2 = (raw_ring & rmask) == 0;
        auto issue_raw = [&](int dst_buf, int p_base) {
            int tlen = s_max - p_base;
            if (tlen > 16) tlen = 16;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = t + k * 256;
                int r = i >> 6;
                int c8 = i & 63;
                bool ok = (r < tlen);
                int rp = ok ? (pow2 ? ((p_base + r) & rmask) : ((p_base + r) % raw_ring)) : 0;
                ops_cp_async16(&s_kv[dst_buf][r][c8 * 8], k_cache + (size_t)rp * 512 + c8 * 8, ok);
            }
            ops_cp_async_commit();
        };
        int buf = 0;
        issue_raw(0, p_min);
        ops_cp_async_wait0();
        __syncthreads();
        for (int p0 = p_min; p0 < s_max; p0 += 16) {
            bool has_next = (p0 + 16 < s_max);
            if (has_next) issue_raw(buf ^ 1, p0 + 16);
            process_tile(p0, false, buf, has_next);
            if (has_next) buf ^= 1;
        }
    }

    if (comp_kv && comp_ratio > 0) {
        int c_end = s_max / comp_ratio;
        if (c_end > 0) {
            auto issue_comp = [&](int dst_buf, int c_base) {
                int tlen = c_end - c_base;
                if (tlen > 16) tlen = 16;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int i = t + k * 256;
                    int r = i >> 6;
                    int c8 = i & 63;
                    bool ok = (r < tlen);
                    int ci = ok ? (c_base + r) : 0;
                    ops_cp_async16(&s_kv[dst_buf][r][c8 * 8], comp_kv + (size_t)ci * 512 + c8 * 8, ok);
                }
                ops_cp_async_commit();
            };
            int buf = 0;
            issue_comp(0, 0);
            ops_cp_async_wait0();
            __syncthreads();
            for (int c0 = 0; c0 < c_end; c0 += 16) {
                bool has_next = (c0 + 16 < c_end);
                if (has_next) issue_comp(buf ^ 1, c0 + 16);
                process_tile(c0, true, buf, has_next);
                if (has_next) buf ^= 1;
            }
        }
    }

    int col_w = warp * 64;
    bool in_rope = (rdim > 0 && col_w + 64 > rope_off);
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
                            float ang = ops_yarn_angle(start_pos + mr, ri, rdim, rope_theta, rope_orig);
                            float sn, cs;
                            sincosf(ang, &sn, &cs);
                            sn = -sn;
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
                            float ang = ops_yarn_angle(start_pos + mr, ri, rdim, rope_theta, rope_orig);
                            float sn, cs;
                            sincosf(ang, &sn, &cs);
                            sn = -sn;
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

template <int NH_BLK, int NT_BLK, bool OUT_FP8_WOA = false>
__global__ __launch_bounds__(NH_BLK * NT_BLK * 128, (NH_BLK * NT_BLK <= 2) ? 2 : 1)
void mqa_flash_mma_p2_f16_k(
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
    constexpr int N_WARPS = P * 4;
    constexpr int N_THREADS = P * 128;
    constexpr int KV_ITERS = 1024 / N_THREADS;
    int h0 = blockIdx.x * (16 * NH_BLK);
    int mr0 = blockIdx.y * NT_BLK;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int pg = warp >> 2;
    int kw = warp & 3;
    int hg = pg % NH_BLK;
    int tg = pg / NH_BLK;
    int mr = mr0 + tg;
    int k_base = kw * 128;
    int sp_off = pg * 4;

    __shared__ alignas(16) half s_kv[2][16][520];
    __shared__ alignas(16) float s_sp_static[(P <= 2) ? (N_WARPS * 256) : 1];
    __shared__ float s_rc[NT_BLK][64];
    __shared__ float s_rs[NT_BLK][64];
    __shared__ int s_pst[NT_BLK];
    __shared__ int s_seq[NT_BLK];
    __shared__ int s_cend[NT_BLK];
    extern __shared__ float s_sp_dyn[];
    float* const s_sp_base = (P <= 2) ? s_sp_static : s_sp_dyn;
    auto s_sp = reinterpret_cast<float (*)[16][16]>(s_sp_base);

    int p_min = max_ctx;
    int s_max = 0;
    {
        int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
        #pragma unroll
        for (int i = 0; i < NT_BLK; ++i) {
            int m_i = mr0 + i;
            if (m_i < M) {
                int sl = start_pos + m_i + 1;
                if (sl > max_ctx) sl = max_ctx;
                int ps = (sliding_window > 0 && sl > sliding_window) ? (sl - sliding_window) : 0;
                if (t == 0) {
                    s_pst[i] = ps;
                    s_seq[i] = sl;
                    s_cend[i] = (comp_ratio > 0) ? (sl / comp_ratio) : 0;
                }
                if (ps < p_min) p_min = ps;
                if (sl > s_max) s_max = sl;
            } else {
                if (t == 0) {
                    s_pst[i] = 0;
                    s_seq[i] = 0;
                    s_cend[i] = 0;
                }
            }
        }
    }

    {
        const int rdim = (rope_dim < 0) ? -rope_dim : rope_dim;
        const int half_r = rdim >> 1;
        if (half_r > 0 && half_r <= 64) {
            int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
            int tot_r = NT_BLK * half_r;
            for (int idx = t; idx < tot_r; idx += N_THREADS) {
                int tg_i = idx / half_r;
                int ri = idx - tg_i * half_r;
                int m_i = mr0 + tg_i;
                if (m_i < M) {
                    float ang = ops_yarn_angle(start_pos + m_i, ri, rdim, rope_theta, rope_orig);
                    float sn, cs;
                    sincosf(ang, &sn, &cs);
                    s_rc[tg_i][ri] = cs;
                    s_rs[tg_i][ri] = sn;
                }
            }
        }
    }
    __syncthreads();

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    {
        const bool do_q_rope = (rope_dim < 0);
        const int rdim = do_q_rope ? -rope_dim : rope_dim;
        const int rope_off = 512 - rdim;
        bool q_in_rope = (do_q_rope && rdim > 0 && k_base + 128 > rope_off);
        auto load_q_h2 = [&](const half* ptr, int c_local) -> uint32_t {
            uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(ptr + c_local));
            if (q_in_rope) {
                int col_abs = k_base + c_local;
                if (col_abs >= rope_off) {
                    int ri = (col_abs - rope_off) >> 1;
                    float cs = s_rc[tg][ri];
                    float sn = s_rs[tg][ri];
                    float2 xv = __half22float2(*reinterpret_cast<const half2*>(&raw));
                    half2 rh = __float22half2_rn(make_float2(xv.x * cs - xv.y * sn, xv.x * sn + xv.y * cs));
                    raw = *reinterpret_cast<const uint32_t*>(&rh);
                }
            }
            return ops_scale_h2_u32(raw, scale);
        };
        if (mr < M) {
            const half* qr0 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + k_base;
            const half* qr1 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + k_base;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int c0 = ks * 16 + tid * 2;
                qa0[ks] = load_q_h2(qr0, c0);
                qa1[ks] = load_q_h2(qr1, c0);
                qa2[ks] = load_q_h2(qr0, c0 + 8);
                qa3[ks] = load_q_h2(qr1, c0 + 8);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa0[ks] = 0u; qa1[ks] = 0u; qa2[ks] = 0u; qa3[ks] = 0u;
            }
        }
    }
    float m_pack = attn_sink ? __ldg(attn_sink + h0 + hg * 16 + group_id + ((tid & 1) << 3)) : -1e30f;
    float l_pack = attn_sink ? 1.0f : 0.0f;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        o0[nb] = 0.0f; o1[nb] = 0.0f; o2[nb] = 0.0f; o3[nb] = 0.0f;
    }

    auto process_tile = [&](int kv_base, bool is_comp, int buf, bool has_next) {
        float2 s0_01 = make_float2(0.0f, 0.0f);
        float2 s0_23 = make_float2(0.0f, 0.0f);
        float2 s1_01 = make_float2(0.0f, 0.0f);
        float2 s1_23 = make_float2(0.0f, 0.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int kr = (lane & 7) + ((lane >> 4) << 3);
        int kc = ((lane >> 3) & 1) << 3;
        uint32_t kb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][kr][k_base + kc]));
#endif
        #pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            uint32_t c00, c01, c10, c11;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ks = ch * 4 + j;
                uint32_t b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                uint32_t kb_addr = kb_base + (uint32_t)(ks * 32);
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                    : "r"(kb_addr)
                );
#else
                int ko0 = k_base + ks * 16 + tid * 2;
                int ko1 = ko0 + 8;
                b00 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko0]);
                b01 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko1]);
                b10 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko0]);
                b11 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko1]);
#endif
                if (j == 0) {
                    mqa_mma_m16n8k16_f16_zero(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    mqa_mma_m16n8k16_f16_zero(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                } else {
                    mqa_mma_m16n8k16_f16_acc(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                    mqa_mma_m16n8k16_f16_acc(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                }
            }
            float2 t0_01 = __half22float2(*reinterpret_cast<const half2*>(&c00));
            float2 t0_23 = __half22float2(*reinterpret_cast<const half2*>(&c01));
            float2 t1_01 = __half22float2(*reinterpret_cast<const half2*>(&c10));
            float2 t1_23 = __half22float2(*reinterpret_cast<const half2*>(&c11));
            if (ch == 0) {
                s0_01 = t0_01; s0_23 = t0_23; s1_01 = t1_01; s1_23 = t1_23;
            } else {
                s0_01.x += t0_01.x; s0_01.y += t0_01.y;
                s0_23.x += t0_23.x; s0_23.y += t0_23.y;
                s1_01.x += t1_01.x; s1_01.y += t1_01.y;
                s1_23.x += t1_23.x; s1_23.y += t1_23.y;
            }
        }
        int c2_lo = (lane & 3) ^ ((lane & 8) >> 1);
        if constexpr (NT_BLK > 1) asm volatile("" : "+r"(c2_lo));
        int c2_hi = c2_lo ^ 4;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_lo] = s0_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_lo] = s0_23;
        reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_hi] = s1_01;
        reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_hi] = s1_23;
        __syncthreads();

        int kp0 = kv_base + tid * 2;
        int kv_lo = is_comp ? 0 : s_pst[tg];
        int kv_hi = is_comp ? s_cend[tg] : s_seq[tg];
        uint32_t ok_bits = 0u;
        if (kp0 >= kv_lo && kp0 < kv_hi) ok_bits |= 1u;
        if (kp0 + 1 >= kv_lo && kp0 + 1 < kv_hi) ok_bits |= 2u;
        if (kp0 + 8 >= kv_lo && kp0 + 8 < kv_hi) ok_bits |= 4u;
        if (kp0 + 9 >= kv_lo && kp0 + 9 < kv_hi) ok_bits |= 8u;

        float2 r0_lo = make_float2(0.0f, 0.0f);
        float2 r0_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_hi];
            r0_lo.x += a.x; r0_lo.y += a.y;
            r0_hi.x += b.x; r0_hi.y += b.y;
        }
        float sc00 = (ok_bits & 1u) ? r0_lo.x : -1e30f;
        float sc01 = (ok_bits & 2u) ? r0_lo.y : -1e30f;
        float sc02 = (ok_bits & 4u) ? r0_hi.x : -1e30f;
        float sc03 = (ok_bits & 8u) ? r0_hi.y : -1e30f;
        float rmax0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        float m0_cur = __shfl_sync(0xFFFFFFFFu, m_pack, group_id << 2);
        float new_m0 = fmaxf(m0_cur, rmax0);
        float a0_sc = (new_m0 > m0_cur) ? exp2f((m0_cur - new_m0) * 1.44269504f) : 1.0f;
        float p00 = (ok_bits & 1u) ? exp2f((sc00 - new_m0) * 1.44269504f) : 0.0f;
        float p01 = (ok_bits & 2u) ? exp2f((sc01 - new_m0) * 1.44269504f) : 0.0f;
        float p02 = (ok_bits & 4u) ? exp2f((sc02 - new_m0) * 1.44269504f) : 0.0f;
        float p03 = (ok_bits & 8u) ? exp2f((sc03 - new_m0) * 1.44269504f) : 0.0f;
        float rsum0 = (p00 + p01) + (p02 + p03);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
        if ((tid & 1) == 0) {
            l_pack = fmaf(l_pack, a0_sc, rsum0);
            m_pack = new_m0;
        }
        half2 hp0 = __float22half2_rn(make_float2(p00, p01));
        half2 hp2 = __float22half2_rn(make_float2(p02, p03));
        uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
        uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);

        float2 r1_lo = make_float2(0.0f, 0.0f);
        float2 r1_hi = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_lo];
            float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_hi];
            r1_lo.x += a.x; r1_lo.y += a.y;
            r1_hi.x += b.x; r1_hi.y += b.y;
        }
        float sc10 = (ok_bits & 1u) ? r1_lo.x : -1e30f;
        float sc11 = (ok_bits & 2u) ? r1_lo.y : -1e30f;
        float sc12 = (ok_bits & 4u) ? r1_hi.x : -1e30f;
        float sc13 = (ok_bits & 8u) ? r1_hi.y : -1e30f;
        float rmax1 = fmaxf(fmaxf(sc10, sc11), fmaxf(sc12, sc13));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
        float m1_cur = __shfl_sync(0xFFFFFFFFu, m_pack, (group_id << 2) | 1);
        float new_m1 = fmaxf(m1_cur, rmax1);
        float a1_sc = (new_m1 > m1_cur) ? exp2f((m1_cur - new_m1) * 1.44269504f) : 1.0f;
        float p10 = (ok_bits & 1u) ? exp2f((sc10 - new_m1) * 1.44269504f) : 0.0f;
        float p11 = (ok_bits & 2u) ? exp2f((sc11 - new_m1) * 1.44269504f) : 0.0f;
        float p12 = (ok_bits & 4u) ? exp2f((sc12 - new_m1) * 1.44269504f) : 0.0f;
        float p13 = (ok_bits & 8u) ? exp2f((sc13 - new_m1) * 1.44269504f) : 0.0f;
        float rsum1 = (p10 + p11) + (p12 + p13);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
        if ((tid & 1) == 1) {
            l_pack = fmaf(l_pack, a1_sc, rsum1);
            m_pack = new_m1;
        }
        half2 hp1 = __float22half2_rn(make_float2(p10, p11));
        half2 hp3 = __float22half2_rn(make_float2(p12, p13));
        uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
        uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int vr = lane & 15;
        int v_sub = lane >> 4;
        uint32_t va_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][vr][k_base + v_sub * 8]));
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            uint32_t v00, v10, v01, v11;
            asm volatile(
                "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(v00), "=r"(v10), "=r"(v01), "=r"(v11)
                : "r"(va_base + (uint32_t)(dt * 32))
            );
            int j0 = dt * 2;
            uint32_t d0, d1;
            mqa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v00, v10);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0] = fmaf(o0[j0], a0_sc, f01.x);
            o1[j0] = fmaf(o1[j0], a0_sc, f01.y);
            o2[j0] = fmaf(o2[j0], a1_sc, f23.x);
            o3[j0] = fmaf(o3[j0], a1_sc, f23.y);
            mqa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v01, v11);
            f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[j0 + 1] = fmaf(o0[j0 + 1], a0_sc, f01.x);
            o1[j0 + 1] = fmaf(o1[j0 + 1], a0_sc, f01.y);
            o2[j0 + 1] = fmaf(o2[j0 + 1], a1_sc, f23.x);
            o3[j0 + 1] = fmaf(o3[j0 + 1], a1_sc, f23.y);
        }
#else
        #pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
            int col = k_base + nb * 8 + group_id;
            half2 vb0 = __halves2half2(s_kv[buf][tid * 2][col], s_kv[buf][tid * 2 + 1][col]);
            half2 vb1 = __halves2half2(s_kv[buf][tid * 2 + 8][col], s_kv[buf][tid * 2 + 9][col]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
            uint32_t d0, d1;
            mqa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, b0, b1);
            float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
            float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
            o0[nb] = fmaf(o0[nb], a0_sc, f01.x);
            o1[nb] = fmaf(o1[nb], a0_sc, f01.y);
            o2[nb] = fmaf(o2[nb], a1_sc, f23.x);
            o3[nb] = fmaf(o3[nb], a1_sc, f23.y);
        }
#endif
        if (has_next) ops_cp_async_wait0();
        __syncthreads();
    };

    if (p_min < s_max) {
        int rmask = raw_ring - 1;
        bool pow2 = (raw_ring & rmask) == 0;
        auto issue_raw = [&](int dst_buf, int p_base) {
            int tlen = s_max - p_base;
            if (tlen > 16) tlen = 16;
            int tt = threadIdx.x;
            #pragma unroll 1
            for (int k = 0; k < KV_ITERS; ++k) {
                int i = tt + k * N_THREADS;
                int r = i >> 6;
                int c8 = i & 63;
                bool ok = (r < tlen);
                int rp = ok ? (pow2 ? ((p_base + r) & rmask) : ((p_base + r) % raw_ring)) : 0;
                ops_cp_async16(&s_kv[dst_buf][r][c8 * 8], k_cache + (size_t)rp * 512 + c8 * 8, ok);
            }
            ops_cp_async_commit();
        };
        int buf = 0;
        issue_raw(0, p_min);
        ops_cp_async_wait0();
        __syncthreads();
        for (int p0 = p_min; p0 < s_max; p0 += 16) {
            bool has_next = (p0 + 16 < s_max);
            if (has_next) issue_raw(buf ^ 1, p0 + 16);
            process_tile(p0, false, buf, has_next);
            if (has_next) buf ^= 1;
        }
    }

    if (comp_kv && comp_ratio > 0) {
        int c_end = s_max / comp_ratio;
        if (c_end > 0) {
            auto issue_comp = [&](int dst_buf, int c_base) {
                int tlen = c_end - c_base;
                if (tlen > 16) tlen = 16;
                int tt = threadIdx.x;
                #pragma unroll 1
                for (int k = 0; k < KV_ITERS; ++k) {
                    int i = tt + k * N_THREADS;
                    int r = i >> 6;
                    int c8 = i & 63;
                    bool ok = (r < tlen);
                    int ci = ok ? (c_base + r) : 0;
                    ops_cp_async16(&s_kv[dst_buf][r][c8 * 8], comp_kv + (size_t)ci * 512 + c8 * 8, ok);
                }
                ops_cp_async_commit();
            };
            int buf = 0;
            issue_comp(0, 0);
            ops_cp_async_wait0();
            __syncthreads();
            for (int c0 = 0; c0 < c_end; c0 += 16) {
                bool has_next = (c0 + 16 < c_end);
                if (has_next) issue_comp(buf ^ 1, c0 + 16);
                process_tile(c0, true, buf, has_next);
                if (has_next) buf ^= 1;
            }
        }
    }

    int rdim = (rope_dim < 0) ? -rope_dim : rope_dim;
    asm volatile("" : "+r"(rdim));
    int rope_off = 512 - rdim;
    int ep_t = threadIdx.x;
    asm volatile("" : "+r"(ep_t));
    int ep_warp = ep_t >> 5;
    int ep_lane = ep_t & 31;
    int ep_gid = ep_lane >> 2;
    int ep_tid = ep_lane & 3;
    int ep_pg = ep_warp >> 2;
    int ep_kw = ep_warp & 3;
    int ep_hg = ep_pg % NH_BLK;
    int ep_tg = ep_pg / NH_BLK;
    int ep_mr = blockIdx.y * NT_BLK + ep_tg;
    int ep_h0 = blockIdx.x * (16 * NH_BLK);
    asm volatile("" : "+r"(ep_h0), "+r"(ep_mr));
    int ep_k_base = ep_kw * 128;
    bool in_rope = (rdim > 0 && ep_k_base + 128 > rope_off);
    int m_pad128 = (M + 127) & ~127;
    uint8_t* out_fp8_base = reinterpret_cast<uint8_t*>(out);
    uint8_t* out_sc_base = out_fp8_base + (size_t)M * n_heads * 512ULL;
    if (ep_mr < M) {
        float inv0 = 1.0f / fmaxf(__shfl_sync(0xFFFFFFFFu, l_pack, ep_gid << 2), 1e-20f);
        float inv1 = 1.0f / fmaxf(__shfl_sync(0xFFFFFFFFu, l_pack, (ep_gid << 2) | 1), 1e-20f);
        if constexpr (OUT_FP8_WOA) {
            int h_abs0 = ep_h0 + ep_hg * 16 + ep_gid;
            int h_abs1 = h_abs0 + 8;
            int g0 = h_abs0 >> 3;
            int hig0 = h_abs0 & 7;
            int g1 = h_abs1 >> 3;
            int hig1 = h_abs1 & 7;
            uint8_t* dst_fp8_0 = out_fp8_base + ((size_t)g0 * M + ep_mr) * 4096ULL + hig0 * 512 + ep_k_base;
            uint8_t* dst_sc_0 = out_sc_base + (size_t)g0 * m_pad128 * 128ULL;
            uint8_t* dst_fp8_1 = out_fp8_base + ((size_t)g1 * M + ep_mr) * 4096ULL + hig1 * 512 + ep_k_base;
            uint8_t* dst_sc_1 = out_sc_base + (size_t)g1 * m_pad128 * 128ULL;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                float a0[4], a1[4], b0[4], b1[4];
                float amax0 = 0.0f, amax1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int nb = blk * 4 + j;
                    int c0 = nb * 8 + ep_tid * 2;
                    float v0 = o0[nb] * inv0;
                    float v1 = o1[nb] * inv0;
                    float v2 = o2[nb] * inv1;
                    float v3 = o3[nb] * inv1;
                    if (in_rope) {
                        int col_abs = ep_k_base + c0;
                        if (col_abs >= rope_off) {
                            int ri = (col_abs - rope_off) >> 1;
                            float cs = s_rc[ep_tg][ri];
                            float sn = -s_rs[ep_tg][ri];
                            float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
                            float r2 = v2 * cs - v3 * sn, r3 = v2 * sn + v3 * cs;
                            v0 = r0; v1 = r1; v2 = r2; v3 = r3;
                        }
                    }
                    a0[j] = v0; a1[j] = v1;
                    b0[j] = v2; b1[j] = v3;
                    amax0 = fmaxf(amax0, fmaxf(fabsf(v0), fabsf(v1)));
                    amax1 = fmaxf(amax1, fmaxf(fabsf(v2), fabsf(v3)));
                }
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
                uint8_t sc0 = ops_ceil_pow2_ue8m0(amax0 * (1.0f / 448.0f));
                float inv_sc0 = (sc0 == 0u) ? 0.0f : __uint_as_float((uint32_t)(254u - sc0) << 23);
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
                uint8_t sc1 = ops_ceil_pow2_ue8m0(amax1 * (1.0f / 448.0f));
                float inv_sc1 = (sc1 == 0u) ? 0.0f : __uint_as_float((uint32_t)(254u - sc1) << 23);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int c0 = (blk * 4 + j) * 8 + ep_tid * 2;
                    __nv_fp8x2_e4m3 q0(make_float2(
                        fminf(fmaxf(a0[j] * inv_sc0, -448.0f), 448.0f),
                        fminf(fmaxf(a1[j] * inv_sc0, -448.0f), 448.0f)
                    ));
                    *reinterpret_cast<uint16_t*>(dst_fp8_0 + c0) = q0.__x;
                    __nv_fp8x2_e4m3 q1(make_float2(
                        fminf(fmaxf(b0[j] * inv_sc1, -448.0f), 448.0f),
                        fminf(fmaxf(b1[j] * inv_sc1, -448.0f), 448.0f)
                    ));
                    *reinterpret_cast<uint16_t*>(dst_fp8_1 + c0) = q1.__x;
                }
                if (ep_tid == 0) {
                    dst_sc_0[ops_swz128x4_off(ep_mr, hig0 * 16 + ep_kw * 4 + blk, 128)] = sc0;
                    dst_sc_1[ops_swz128x4_off(ep_mr, hig1 * 16 + ep_kw * 4 + blk, 128)] = sc1;
                }
            }
        } else {
            half* oh0 = out + ((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid) * 512 + ep_k_base;
            half* oh1 = out + ((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid + 8) * 512 + ep_k_base;
            #pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                int c0 = nb * 8 + ep_tid * 2;
                float v0 = o0[nb] * inv0;
                float v1 = o1[nb] * inv0;
                float v2 = o2[nb] * inv1;
                float v3 = o3[nb] * inv1;
                if (in_rope) {
                    int col_abs = ep_k_base + c0;
                    if (col_abs >= rope_off) {
                        int ri = (col_abs - rope_off) >> 1;
                        float cs = s_rc[ep_tg][ri];
                        float sn = -s_rs[ep_tg][ri];
                        float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
                        float r2 = v2 * cs - v3 * sn, r3 = v2 * sn + v3 * cs;
                        v0 = r0; v1 = r1; v2 = r2; v3 = r3;
                    }
                }
                *reinterpret_cast<half2*>(oh0 + c0) = __float22half2_rn(make_float2(v0, v1));
                *reinterpret_cast<half2*>(oh1 + c0) = __float22half2_rn(make_float2(v2, v3));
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
                float sn, cs;
                sincosf(ang, &sn, &cs);
                sn = -sn;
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
    float sn, cs;
    sincosf(ang, &sn, &cs);
    cs *= mscale;
    sn *= mscale;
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
    uint8_t b = p[t];
    float v = 0.0f;
    if ((b & 0x7fu) != 0x7fu) {
        __nv_fp8_e4m3 q;
        q.__x = b;
        v = (float)q * sc;
    }
    out_f16[(size_t)col * 256ULL + t] = __float2half(v);
}

__global__ __launch_bounds__(256, 2)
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
    int swz = (group_id & 2) << 1;
    int c2_lo = tid ^ swz;
    int c2_hi = c2_lo ^ 4;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int seq_len = start_pos + mr + 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
    int raw_len = seq_len - p_start;
    int c_end = (comp_kv && comp_ratio > 0) ? (seq_len / comp_ratio) : 0;
    int eff_kv = raw_len + c_end;

    int raw_tiles = (raw_len + 15) >> 4;
    int comp_tiles = (c_end + 15) >> 4;
    int tot_tiles = raw_tiles + comp_tiles;
    int eff_splits = (eff_kv < 512) ? 1 : n_splits;
    if (eff_splits > tot_tiles) eff_splits = (tot_tiles > 0) ? tot_tiles : 1;
    if (sp >= eff_splits) {
        if (t < 16) {
            size_t ml_idx = (((size_t)mr * n_heads + h0 + t) * n_splits + sp) * 2;
            partial_ml[ml_idx] = -1e30f;
            partial_ml[ml_idx + 1] = 0.0f;
        }
        return;
    }
    int t_beg = (tot_tiles * sp) / eff_splits;
    int t_end = (tot_tiles * (sp + 1)) / eff_splits;

    __shared__ alignas(16) half s_kv[2][16][520];
    __shared__ alignas(16) float s_sp[8][16][16];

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
    float m0 = (sp == 0 && attn_sink) ? __ldg(attn_sink + h0 + group_id) : -1e30f;
    float m1 = (sp == 0 && attn_sink) ? __ldg(attn_sink + h0 + group_id + 8) : -1e30f;
    float l0 = (sp == 0 && attn_sink) ? 1.0f : 0.0f;
    float l1 = (sp == 0 && attn_sink) ? 1.0f : 0.0f;

    float o0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int rmask = raw_ring - 1;
    bool pow2 = (raw_ring & rmask) == 0;
    auto issue_tile = [&](int dst_buf, int ti) {
        if (ti < raw_tiles) {
            int p0 = p_start + ti * 16;
            int tile_len = seq_len - p0;
            if (tile_len > 16) tile_len = 16;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = t + k * 256;
                int r = i >> 6;
                int c8 = i & 63;
                bool ok = (r < tile_len);
                int rp = ok ? (pow2 ? ((p0 + r) & rmask) : ((p0 + r) % raw_ring)) : 0;
                ops_cp_async16(&s_kv[dst_buf][r][c8 * 8], k_cache + (size_t)rp * 512 + c8 * 8, ok);
            }
        } else {
            int c0 = (ti - raw_tiles) * 16;
            int tile_len = c_end - c0;
            if (tile_len > 16) tile_len = 16;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = t + k * 256;
                int r = i >> 6;
                int c8 = i & 63;
                bool ok = (r < tile_len);
                int ci = ok ? (c0 + r) : 0;
                ops_cp_async16(&s_kv[dst_buf][r][c8 * 8], comp_kv + (size_t)ci * 512 + c8 * 8, ok);
            }
        }
        ops_cp_async_commit();
    };
    auto get_tile_len = [&](int ti) -> int {
        int tl = (ti < raw_tiles) ? (seq_len - (p_start + ti * 16)) : (c_end - (ti - raw_tiles) * 16);
        return (tl > 16) ? 16 : tl;
    };

    if (t_beg < t_end) {
        int buf = 0;
        issue_tile(0, t_beg);
        ops_cp_async_wait0();
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        int kr = (lane & 7) + ((lane >> 4) << 3);
        int kc = ((lane >> 3) & 1) << 3;
        int vr = lane & 15;
        int v_sub = lane >> 4;
#endif
        for (int ti = t_beg; ti < t_end; ++ti) {
            int tile_len = get_tile_len(ti);
            bool has_next = (ti + 1 < t_end);
            if (has_next) {
                issue_tile(buf ^ 1, ti + 1);
            }

            float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
            float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                uint32_t kb_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][kr][k_base + ks * 16 + kc]));
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                    : "r"(kb_addr)
                );
#else
                int ko0 = k_base + ks * 16 + tid * 2;
                int ko1 = ko0 + 8;
                b00 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko0]);
                b01 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko1]);
                b10 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko0]);
                b11 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko1]);
#endif
                mqa_mma_m16n8k16_f32(s00, s01, s02, s03, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                mqa_mma_m16n8k16_f32(s10, s11, s12, s13, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
            }
            reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_lo] = make_float2(s00, s01);
            reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_lo] = make_float2(s02, s03);
            reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_hi] = make_float2(s10, s11);
            reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_hi] = make_float2(s12, s13);
            __syncthreads();

            int col0 = tid * 2;
            bool ok0 = (col0 < tile_len);
            bool ok1 = (col0 + 1 < tile_len);
            bool ok2 = (col0 + 8 < tile_len);
            bool ok3 = (col0 + 9 < tile_len);

            float2 r0_lo = make_float2(0.0f, 0.0f);
            float2 r0_hi = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float2 a = reinterpret_cast<const float2*>(&s_sp[w][group_id][0])[c2_lo];
                float2 b = reinterpret_cast<const float2*>(&s_sp[w][group_id][0])[c2_hi];
                r0_lo.x += a.x; r0_lo.y += a.y;
                r0_hi.x += b.x; r0_hi.y += b.y;
            }
            float sc00 = ok0 ? (r0_lo.x * scale) : -1e30f;
            float sc01 = ok1 ? (r0_lo.y * scale) : -1e30f;
            float sc02 = ok2 ? (r0_hi.x * scale) : -1e30f;
            float sc03 = ok3 ? (r0_hi.y * scale) : -1e30f;
            float rmax0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            float new_m0 = fmaxf(m0, rmax0);
            float a0_sc = (new_m0 > m0) ? exp2f((m0 - new_m0) * 1.44269504f) : 1.0f;
            float p00 = ok0 ? exp2f((sc00 - new_m0) * 1.44269504f) : 0.0f;
            float p01 = ok1 ? exp2f((sc01 - new_m0) * 1.44269504f) : 0.0f;
            float p02 = ok2 ? exp2f((sc02 - new_m0) * 1.44269504f) : 0.0f;
            float p03 = ok3 ? exp2f((sc03 - new_m0) * 1.44269504f) : 0.0f;
            float rsum0 = (p00 + p01) + (p02 + p03);
            rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
            l0 = l0 * a0_sc + rsum0;
            m0 = new_m0;
            half2 hp0 = __float22half2_rn(make_float2(p00, p01));
            half2 hp2 = __float22half2_rn(make_float2(p02, p03));
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);

            float2 r1_lo = make_float2(0.0f, 0.0f);
            float2 r1_hi = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                float2 a = reinterpret_cast<const float2*>(&s_sp[w][group_id + 8][0])[c2_lo];
                float2 b = reinterpret_cast<const float2*>(&s_sp[w][group_id + 8][0])[c2_hi];
                r1_lo.x += a.x; r1_lo.y += a.y;
                r1_hi.x += b.x; r1_hi.y += b.y;
            }
            float sc10 = ok0 ? (r1_lo.x * scale) : -1e30f;
            float sc11 = ok1 ? (r1_lo.y * scale) : -1e30f;
            float sc12 = ok2 ? (r1_hi.x * scale) : -1e30f;
            float sc13 = ok3 ? (r1_hi.y * scale) : -1e30f;
            float rmax1 = fmaxf(fmaxf(sc10, sc11), fmaxf(sc12, sc13));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
            float new_m1 = fmaxf(m1, rmax1);
            float a1_sc = (new_m1 > m1) ? exp2f((m1 - new_m1) * 1.44269504f) : 1.0f;
            float p10 = ok0 ? exp2f((sc10 - new_m1) * 1.44269504f) : 0.0f;
            float p11 = ok1 ? exp2f((sc11 - new_m1) * 1.44269504f) : 0.0f;
            float p12 = ok2 ? exp2f((sc12 - new_m1) * 1.44269504f) : 0.0f;
            float p13 = ok3 ? exp2f((sc13 - new_m1) * 1.44269504f) : 0.0f;
            float rsum1 = (p10 + p11) + (p12 + p13);
            rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
            l1 = l1 * a1_sc + rsum1;
            m1 = new_m1;
            half2 hp1 = __float22half2_rn(make_float2(p10, p11));
            half2 hp3 = __float22half2_rn(make_float2(p12, p13));
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                uint32_t va_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][vr][k_base + dt * 16 + v_sub * 8]));
                uint32_t v00, v10, v01, v11;
                asm volatile(
                    "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(v00), "=r"(v10), "=r"(v01), "=r"(v11)
                    : "r"(va_addr)
                );
                int j0 = dt * 2;
                int j1 = j0 + 1;
                uint32_t d0, d1, d2, d3;
                mqa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v00, v10);
                mqa_mma_m16n8k16_f16_zero(d2, d3, pa0, pa1, pa2, pa3, v01, v11);
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
                o0[j0] = fmaf(o0[j0], a0_sc, f01.x);
                o1[j0] = fmaf(o1[j0], a0_sc, f01.y);
                o2[j0] = fmaf(o2[j0], a1_sc, f23.x);
                o3[j0] = fmaf(o3[j0], a1_sc, f23.y);
                float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&d2));
                float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&d3));
                o0[j1] = fmaf(o0[j1], a0_sc, g01.x);
                o1[j1] = fmaf(o1[j1], a0_sc, g01.y);
                o2[j1] = fmaf(o2[j1], a1_sc, g23.x);
                o3[j1] = fmaf(o3[j1], a1_sc, g23.y);
            }
#else
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int col = k_base + nb * 8 + group_id;
                half2 vb0 = __halves2half2(s_kv[buf][tid * 2][col], s_kv[buf][tid * 2 + 1][col]);
                half2 vb1 = __halves2half2(s_kv[buf][tid * 2 + 8][col], s_kv[buf][tid * 2 + 9][col]);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
                uint32_t d0, d1;
                mqa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, b0, b1);
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
                o0[nb] = fmaf(o0[nb], a0_sc, f01.x);
                o1[nb] = fmaf(o1[nb], a0_sc, f01.y);
                o2[nb] = fmaf(o2[nb], a1_sc, f23.x);
                o3[nb] = fmaf(o3[nb], a1_sc, f23.y);
            }
#endif
            if (has_next) ops_cp_async_wait0();
            __syncthreads();
            if (has_next) buf ^= 1;
        }
    }

    int col_w = warp * 64;
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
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
    if (warp == 0 && tid == 0) {
        size_t ml_idx0 = (((size_t)mr * n_heads + h0 + group_id) * n_splits + sp) * 2;
        size_t ml_idx1 = (((size_t)mr * n_heads + h0 + group_id + 8) * n_splits + sp) * 2;
        partial_ml[ml_idx0] = m0;
        partial_ml[ml_idx0 + 1] = l0;
        partial_ml[ml_idx1] = m1;
        partial_ml[ml_idx1 + 1] = l1;
    }
}

__global__ __launch_bounds__(512, 1)
void mqa_flash_mma64_splitkv_f16_k(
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
    int h0 = blockIdx.x * 64;
    int mr = blockIdx.y;
    int sp = blockIdx.z;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int hg = warp >> 2;
    int kw = warp & 3;
    int k_base = kw * 128;
    int sp_off = hg * 4;

    __shared__ alignas(16) half s_kv[2][16][520];
    __shared__ int s_meta[8];
    extern __shared__ float s_sp_dyn[];
    auto s_sp = reinterpret_cast<float (*)[16][16]>(s_sp_dyn);

    if (t == 0) {
        int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
        int seq_len = start_pos + mr + 1;
        if (seq_len > max_ctx) seq_len = max_ctx;
        int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
        int raw_len = seq_len - p_start;
        int c_end = (comp_kv && comp_ratio > 0) ? (seq_len / comp_ratio) : 0;
        int eff_kv = raw_len + c_end;
        int raw_tiles = (raw_len > 0) ? ((raw_len + 15) >> 4) : 0;
        int comp_tiles = (c_end > 0) ? ((c_end + 15) >> 4) : 0;
        int tot_tiles = raw_tiles + comp_tiles;
        int eff_splits = (eff_kv < 512) ? 1 : n_splits;
        if (eff_splits > tot_tiles) eff_splits = (tot_tiles > 0) ? tot_tiles : 1;
        int t_beg = (sp < eff_splits) ? ((tot_tiles * sp) / eff_splits) : 0;
        int t_end = (sp < eff_splits) ? ((tot_tiles * (sp + 1)) / eff_splits) : 0;
        s_meta[0] = seq_len;
        s_meta[1] = p_start;
        s_meta[2] = raw_tiles;
        s_meta[3] = c_end;
        s_meta[4] = t_beg;
        s_meta[5] = t_end;
        s_meta[6] = (sp < eff_splits) ? 1 : 0;
    }
    __syncthreads();

    if (s_meta[6] == 0) {
        if (t < 64) {
            size_t ml_idx = (((size_t)mr * n_heads + h0 + t) * n_splits + sp) * 2;
            partial_ml[ml_idx] = -1e30f;
            partial_ml[ml_idx + 1] = 0.0f;
        }
        return;
    }

    uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
    {
        const half* qr0 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + k_base;
        const half* qr1 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + k_base;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int c0 = ks * 16 + tid * 2;
            qa0[ks] = ops_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr0 + c0)), scale);
            qa1[ks] = ops_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr1 + c0)), scale);
            qa2[ks] = ops_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr0 + c0 + 8)), scale);
            qa3[ks] = ops_scale_h2_u32(__ldg(reinterpret_cast<const uint32_t*>(qr1 + c0 + 8)), scale);
        }
    }
    float m_pack = (sp == 0 && attn_sink) ? __ldg(attn_sink + h0 + hg * 16 + group_id + ((tid & 1) << 3)) : -1e30f;
    float l_pack = (sp == 0 && attn_sink) ? 1.0f : 0.0f;

    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        o0[nb] = 0.0f; o1[nb] = 0.0f; o2[nb] = 0.0f; o3[nb] = 0.0f;
    }

    int seq_len = s_meta[0];
    int p_start = s_meta[1];
    int raw_tiles = s_meta[2];
    int c_end = s_meta[3];
    int t_beg = s_meta[4];
    int t_end = s_meta[5];
    int rmask = raw_ring - 1;
    bool pow2 = (raw_ring & rmask) == 0;

    auto issue_tile = [&](int dst_buf, int ti) {
        int tt = threadIdx.x;
        asm volatile("" : "+r"(tt));
        int r0 = tt >> 6;
        int c8 = tt & 63;
        if (ti < raw_tiles) {
            int p0 = p_start + ti * 16;
            int tile_len = seq_len - p0;
            if (tile_len > 16) tile_len = 16;
            #pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                int r = r0 + k * 8;
                bool ok = (r < tile_len);
                int rp = ok ? (pow2 ? ((p0 + r) & rmask) : ((p0 + r) % raw_ring)) : 0;
                ops_cp_async16(&s_kv[dst_buf][r][c8 * 8], k_cache + (size_t)rp * 512 + c8 * 8, ok);
            }
        } else {
            int c0 = (ti - raw_tiles) * 16;
            int tile_len = c_end - c0;
            if (tile_len > 16) tile_len = 16;
            #pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                int r = r0 + k * 8;
                bool ok = (r < tile_len);
                int ci = ok ? (c0 + r) : 0;
                ops_cp_async16(&s_kv[dst_buf][r][c8 * 8], comp_kv + (size_t)ci * 512 + c8 * 8, ok);
            }
        }
        ops_cp_async_commit();
    };

    if (t_beg < t_end) {
        int buf = 0;
        issue_tile(0, t_beg);
        ops_cp_async_wait0();
        __syncthreads();
        for (int ti = t_beg; ti < t_end; ++ti) {
            int tile_len = (ti < raw_tiles) ? (seq_len - (p_start + ti * 16)) : (c_end - (ti - raw_tiles) * 16);
            if (tile_len > 16) tile_len = 16;
            bool has_next = (ti + 1 < t_end);
            if (has_next) issue_tile(buf ^ 1, ti + 1);

            float2 s0_01 = make_float2(0.0f, 0.0f);
            float2 s0_23 = make_float2(0.0f, 0.0f);
            float2 s1_01 = make_float2(0.0f, 0.0f);
            float2 s1_23 = make_float2(0.0f, 0.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
            int kr = (lane & 7) + ((lane >> 4) << 3);
            int kc = ((lane >> 3) & 1) << 3;
            uint32_t kb_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][kr][k_base + kc]));
#endif
            #pragma unroll
            for (int ch = 0; ch < 2; ++ch) {
                uint32_t c00, c01, c10, c11;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int ks = ch * 4 + j;
                    uint32_t b00, b01, b10, b11;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                    uint32_t kb_addr = kb_base + (uint32_t)(ks * 32);
                    asm volatile(
                        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                        : "r"(kb_addr)
                    );
#else
                    int ko0 = k_base + ks * 16 + tid * 2;
                    int ko1 = ko0 + 8;
                    b00 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko0]);
                    b01 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id][ko1]);
                    b10 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko0]);
                    b11 = *reinterpret_cast<const uint32_t*>(&s_kv[buf][group_id + 8][ko1]);
#endif
                    if (j == 0) {
                        mqa_mma_m16n8k16_f16_zero(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                        mqa_mma_m16n8k16_f16_zero(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                    } else {
                        mqa_mma_m16n8k16_f16_acc(c00, c01, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b00, b01);
                        mqa_mma_m16n8k16_f16_acc(c10, c11, qa0[ks], qa1[ks], qa2[ks], qa3[ks], b10, b11);
                    }
                }
                float2 t0_01 = __half22float2(*reinterpret_cast<const half2*>(&c00));
                float2 t0_23 = __half22float2(*reinterpret_cast<const half2*>(&c01));
                float2 t1_01 = __half22float2(*reinterpret_cast<const half2*>(&c10));
                float2 t1_23 = __half22float2(*reinterpret_cast<const half2*>(&c11));
                if (ch == 0) {
                    s0_01 = t0_01; s0_23 = t0_23; s1_01 = t1_01; s1_23 = t1_23;
                } else {
                    s0_01.x += t0_01.x; s0_01.y += t0_01.y;
                    s0_23.x += t0_23.x; s0_23.y += t0_23.y;
                    s1_01.x += t1_01.x; s1_01.y += t1_01.y;
                    s1_23.x += t1_23.x; s1_23.y += t1_23.y;
                }
            }
            int c2_lo = tid ^ ((group_id & 2) << 1);
            int c2_hi = c2_lo ^ 4;
            reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_lo] = s0_01;
            reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_lo] = s0_23;
            reinterpret_cast<float2*>(&s_sp[warp][group_id][0])[c2_hi] = s1_01;
            reinterpret_cast<float2*>(&s_sp[warp][group_id + 8][0])[c2_hi] = s1_23;
            __syncthreads();

            uint32_t valid_mask = (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u);
            int col0 = tid * 2;
            uint32_t m_lo = (valid_mask >> col0) & 3u;
            uint32_t m_hi = (valid_mask >> (col0 + 8)) & 3u;

            float2 r0_lo = make_float2(0.0f, 0.0f);
            float2 r0_hi = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_lo];
                float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id][0])[c2_hi];
                r0_lo.x += a.x; r0_lo.y += a.y;
                r0_hi.x += b.x; r0_hi.y += b.y;
            }
            float sc00 = (m_lo & 1u) ? r0_lo.x : -1e30f;
            float sc01 = (m_lo & 2u) ? r0_lo.y : -1e30f;
            float sc02 = (m_hi & 1u) ? r0_hi.x : -1e30f;
            float sc03 = (m_hi & 2u) ? r0_hi.y : -1e30f;
            float rmax0 = fmaxf(fmaxf(sc00, sc01), fmaxf(sc02, sc03));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            float m0_cur = __shfl_sync(0xFFFFFFFFu, m_pack, group_id << 2);
            float new_m0 = fmaxf(m0_cur, rmax0);
            float a0_sc = (new_m0 > m0_cur) ? exp2f((m0_cur - new_m0) * 1.44269504f) : 1.0f;
            float p00 = (m_lo & 1u) ? exp2f((sc00 - new_m0) * 1.44269504f) : 0.0f;
            float p01 = (m_lo & 2u) ? exp2f((sc01 - new_m0) * 1.44269504f) : 0.0f;
            float p02 = (m_hi & 1u) ? exp2f((sc02 - new_m0) * 1.44269504f) : 0.0f;
            float p03 = (m_hi & 2u) ? exp2f((sc03 - new_m0) * 1.44269504f) : 0.0f;
            float rsum0 = (p00 + p01) + (p02 + p03);
            rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
            if ((tid & 1) == 0) {
                l_pack = fmaf(l_pack, a0_sc, rsum0);
                m_pack = new_m0;
            }
            half2 hp0 = __float22half2_rn(make_float2(p00, p01));
            half2 hp2 = __float22half2_rn(make_float2(p02, p03));
            uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&hp0);
            uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&hp2);

            float2 r1_lo = make_float2(0.0f, 0.0f);
            float2 r1_hi = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 a = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_lo];
                float2 b = reinterpret_cast<const float2*>(&s_sp[sp_off + w][group_id + 8][0])[c2_hi];
                r1_lo.x += a.x; r1_lo.y += a.y;
                r1_hi.x += b.x; r1_hi.y += b.y;
            }
            float sc10 = (m_lo & 1u) ? r1_lo.x : -1e30f;
            float sc11 = (m_lo & 2u) ? r1_lo.y : -1e30f;
            float sc12 = (m_hi & 1u) ? r1_hi.x : -1e30f;
            float sc13 = (m_hi & 2u) ? r1_hi.y : -1e30f;
            float rmax1 = fmaxf(fmaxf(sc10, sc11), fmaxf(sc12, sc13));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
            float m1_cur = __shfl_sync(0xFFFFFFFFu, m_pack, (group_id << 2) | 1);
            float new_m1 = fmaxf(m1_cur, rmax1);
            float a1_sc = (new_m1 > m1_cur) ? exp2f((m1_cur - new_m1) * 1.44269504f) : 1.0f;
            float p10 = (m_lo & 1u) ? exp2f((sc10 - new_m1) * 1.44269504f) : 0.0f;
            float p11 = (m_lo & 2u) ? exp2f((sc11 - new_m1) * 1.44269504f) : 0.0f;
            float p12 = (m_hi & 1u) ? exp2f((sc12 - new_m1) * 1.44269504f) : 0.0f;
            float p13 = (m_hi & 2u) ? exp2f((sc13 - new_m1) * 1.44269504f) : 0.0f;
            float rsum1 = (p10 + p11) + (p12 + p13);
            rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
            if ((tid & 1) == 1) {
                l_pack = fmaf(l_pack, a1_sc, rsum1);
                m_pack = new_m1;
            }
            half2 hp1 = __float22half2_rn(make_float2(p10, p11));
            half2 hp3 = __float22half2_rn(make_float2(p12, p13));
            uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&hp1);
            uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&hp3);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
            int vr = lane & 15;
            int v_sub = lane >> 4;
            uint32_t va_base = static_cast<uint32_t>(__cvta_generic_to_shared(&s_kv[buf][vr][k_base + v_sub * 8]));
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                uint32_t v00, v10, v01, v11;
                asm volatile(
                    "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(v00), "=r"(v10), "=r"(v01), "=r"(v11)
                    : "r"(va_base + (uint32_t)(dt * 32))
                );
                int j0 = dt * 2;
                uint32_t d0, d1;
                mqa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v00, v10);
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
                o0[j0] = fmaf(o0[j0], a0_sc, f01.x);
                o1[j0] = fmaf(o1[j0], a0_sc, f01.y);
                o2[j0] = fmaf(o2[j0], a1_sc, f23.x);
                o3[j0] = fmaf(o3[j0], a1_sc, f23.y);
                mqa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, v01, v11);
                f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
                f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
                o0[j0 + 1] = fmaf(o0[j0 + 1], a0_sc, f01.x);
                o1[j0 + 1] = fmaf(o1[j0 + 1], a0_sc, f01.y);
                o2[j0 + 1] = fmaf(o2[j0 + 1], a1_sc, f23.x);
                o3[j0 + 1] = fmaf(o3[j0 + 1], a1_sc, f23.y);
            }
#else
            #pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                int col = k_base + nb * 8 + group_id;
                half2 vb0 = __halves2half2(s_kv[buf][tid * 2][col], s_kv[buf][tid * 2 + 1][col]);
                half2 vb1 = __halves2half2(s_kv[buf][tid * 2 + 8][col], s_kv[buf][tid * 2 + 9][col]);
                uint32_t b0 = *reinterpret_cast<uint32_t*>(&vb0);
                uint32_t b1 = *reinterpret_cast<uint32_t*>(&vb1);
                uint32_t d0, d1;
                mqa_mma_m16n8k16_f16_zero(d0, d1, pa0, pa1, pa2, pa3, b0, b1);
                float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&d0));
                float2 f23 = __half22float2(*reinterpret_cast<const half2*>(&d1));
                o0[nb] = fmaf(o0[nb], a0_sc, f01.x);
                o1[nb] = fmaf(o1[nb], a0_sc, f01.y);
                o2[nb] = fmaf(o2[nb], a1_sc, f23.x);
                o3[nb] = fmaf(o3[nb], a1_sc, f23.y);
            }
#endif
            if (has_next) ops_cp_async_wait0();
            __syncthreads();
            if (has_next) buf ^= 1;
        }
    }

    int ep_t = threadIdx.x;
    asm volatile("" : "+r"(ep_t));
    int ep_warp = ep_t >> 5;
    int ep_lane = ep_t & 31;
    int ep_gid = ep_lane >> 2;
    int ep_tid = ep_lane & 3;
    int ep_hg = ep_warp >> 2;
    int ep_kw = ep_warp & 3;
    int ep_h0 = blockIdx.x * 64;
    int ep_mr = blockIdx.y;
    int ep_sp = blockIdx.z;
    asm volatile("" : "+r"(ep_h0), "+r"(ep_mr), "+r"(ep_sp));
    int col_w = ep_kw * 128;
    float l0_v = __shfl_sync(0xFFFFFFFFu, l_pack, ep_gid << 2);
    float l1_v = __shfl_sync(0xFFFFFFFFu, l_pack, (ep_gid << 2) | 1);
    float inv_l0 = (l0_v > 0.0f) ? (1.0f / l0_v) : 0.0f;
    float inv_l1 = (l1_v > 0.0f) ? (1.0f / l1_v) : 0.0f;
    size_t base0 = (((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid) * n_splits + ep_sp) * 512 + col_w;
    size_t base1 = (((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + ep_gid + 8) * n_splits + ep_sp) * 512 + col_w;
    half2* po0 = reinterpret_cast<half2*>(partial_o + base0);
    half2* po1 = reinterpret_cast<half2*>(partial_o + base1);
    #pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        int c2 = nb * 4 + ep_tid;
        po0[c2] = __float22half2_rn(make_float2(o0[nb] * inv_l0, o1[nb] * inv_l0));
        po1[c2] = __float22half2_rn(make_float2(o2[nb] * inv_l1, o3[nb] * inv_l1));
    }
    if (ep_kw == 0 && ep_tid < 2) {
        int hr = ep_gid + (ep_tid << 3);
        size_t ml_idx = (((size_t)ep_mr * n_heads + ep_h0 + ep_hg * 16 + hr) * n_splits + ep_sp) * 2;
        partial_ml[ml_idx] = m_pack;
        partial_ml[ml_idx + 1] = l_pack;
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
        float l = partial_ml[ml_base + sp * 2 + 1];
        if (l > 0.0f) {
            float m = partial_ml[ml_base + sp * 2];
            if (m > g_m) g_m = m;
        }
    }
    float g_l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    size_t o_base = ((size_t)mr * n_heads + h) * n_splits * 512;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = partial_ml[ml_base + sp * 2 + 1];
        if (l <= 0.0f) continue;
        float m = partial_ml[ml_base + sp * 2];
        float w = l * exp2f((m - g_m) * 1.44269504f);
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
        float sn, cs;
        sincosf(ang, &sn, &cs);
        sn = -sn;
        float rx = ox * cs - oy * sn, ry = ox * sn + oy * cs;
        ox = rx; oy = ry;
    }
    half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h) * 512);
    oh2[t] = __float22half2_rn(make_float2(ox, oy));
}

__global__ __launch_bounds__(256)
void k_quant_f16_to_i8_blk32(
    const half* __restrict__ src_f16,
    uint8_t* __restrict__ dst_blk32,
    int n_blocks
) {
    int tid_g = blockIdx.x * 256 + threadIdx.x;
    int blk = tid_g >> 2;
    int sub = tid_g & 3;
    bool valid = (blk < n_blocks);
    float2 f01 = make_float2(0.0f, 0.0f);
    float2 f23 = make_float2(0.0f, 0.0f);
    float2 f45 = make_float2(0.0f, 0.0f);
    float2 f67 = make_float2(0.0f, 0.0f);
    float amax = 0.0f;
    if (valid) {
        uint4 v = reinterpret_cast<const uint4*>(src_f16)[(size_t)blk * 4 + sub];
        f01 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
        f23 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
        f45 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
        f67 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
        amax = fmaxf(
            fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))),
            fmaxf(fmaxf(fabsf(f45.x), fabsf(f45.y)), fmaxf(fabsf(f67.x), fabsf(f67.y)))
        );
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    if (valid) {
        float scale_f = fmaxf(amax, 1e-12f) * (1.0f / 127.0f);
        half scale_h = __float2half(scale_f);
        float scale_q = __half2float(scale_h);
        float inv_s = (scale_q > 0.0f) ? (1.0f / scale_q) : 0.0f;
        int q0 = __float2int_rn(fminf(fmaxf(f01.x * inv_s, -127.0f), 127.0f));
        int q1 = __float2int_rn(fminf(fmaxf(f01.y * inv_s, -127.0f), 127.0f));
        int q2 = __float2int_rn(fminf(fmaxf(f23.x * inv_s, -127.0f), 127.0f));
        int q3 = __float2int_rn(fminf(fmaxf(f23.y * inv_s, -127.0f), 127.0f));
        int q4 = __float2int_rn(fminf(fmaxf(f45.x * inv_s, -127.0f), 127.0f));
        int q5 = __float2int_rn(fminf(fmaxf(f45.y * inv_s, -127.0f), 127.0f));
        int q6 = __float2int_rn(fminf(fmaxf(f67.x * inv_s, -127.0f), 127.0f));
        int q7 = __float2int_rn(fminf(fmaxf(f67.y * inv_s, -127.0f), 127.0f));
        uint32_t w0 = ((uint32_t)(uint8_t)(int8_t)q0)
                    | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
                    | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
                    | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
        uint32_t w1 = ((uint32_t)(uint8_t)(int8_t)q4)
                    | (((uint32_t)(uint8_t)(int8_t)q5) << 8)
                    | (((uint32_t)(uint8_t)(int8_t)q6) << 16)
                    | (((uint32_t)(uint8_t)(int8_t)q7) << 24);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_blk32 + (size_t)blk * 36ULL);
        dst_u32[sub * 2] = w0;
        dst_u32[sub * 2 + 1] = w1;
        if (sub == 0) {
            dst_u32[8] = (uint32_t)__half_as_ushort(scale_h);
        }
    }
}

__global__ __launch_bounds__(256)
void k_dequant_i8_blk32_to_f16(
    const uint8_t* __restrict__ src_blk32,
    half* __restrict__ dst_f16,
    int n_blocks
) {
    int tid_g = blockIdx.x * 256 + threadIdx.x;
    int blk = tid_g >> 2;
    int sub = tid_g & 3;
    if (blk >= n_blocks) return;
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src_blk32 + (size_t)blk * 36ULL);
    uint32_t w0 = __ldg(src_u32 + sub * 2);
    uint32_t w1 = __ldg(src_u32 + sub * 2 + 1);
    uint16_t sc_bits = (uint16_t)(__ldg(src_u32 + 8) & 0xFFFFu);
    float sc = __half2float(__ushort_as_half(sc_bits));
    float v0 = fminf(fmaxf((float)(int8_t)(w0 & 0xFFu) * sc, -65504.0f), 65504.0f);
    float v1 = fminf(fmaxf((float)(int8_t)((w0 >> 8) & 0xFFu) * sc, -65504.0f), 65504.0f);
    float v2 = fminf(fmaxf((float)(int8_t)((w0 >> 16) & 0xFFu) * sc, -65504.0f), 65504.0f);
    float v3 = fminf(fmaxf((float)(int8_t)((w0 >> 24) & 0xFFu) * sc, -65504.0f), 65504.0f);
    float v4 = fminf(fmaxf((float)(int8_t)(w1 & 0xFFu) * sc, -65504.0f), 65504.0f);
    float v5 = fminf(fmaxf((float)(int8_t)((w1 >> 8) & 0xFFu) * sc, -65504.0f), 65504.0f);
    float v6 = fminf(fmaxf((float)(int8_t)((w1 >> 16) & 0xFFu) * sc, -65504.0f), 65504.0f);
    float v7 = fminf(fmaxf((float)(int8_t)((w1 >> 24) & 0xFFu) * sc, -65504.0f), 65504.0f);
    half2 h01 = __float22half2_rn(make_float2(v0, v1));
    half2 h23 = __float22half2_rn(make_float2(v2, v3));
    half2 h45 = __float22half2_rn(make_float2(v4, v5));
    half2 h67 = __float22half2_rn(make_float2(v6, v7));
    uint4 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&h01);
    out_v.y = *reinterpret_cast<const uint32_t*>(&h23);
    out_v.z = *reinterpret_cast<const uint32_t*>(&h45);
    out_v.w = *reinterpret_cast<const uint32_t*>(&h67);
    reinterpret_cast<uint4*>(dst_f16)[(size_t)blk * 4 + sub] = out_v;
}

template <int TAG, typename KernelFn>
static inline bool ops_ensure_smem_attr(KernelFn fn, int smem_bytes) {
    static std::once_flag once[16];
    static bool ok[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    int dslot = (dev >= 0 && dev < 16) ? dev : 0;
    std::call_once(once[dslot], [&]() {
        cudaError_t err = cudaFuncSetAttribute(
            fn,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes
        );
        if (err != cudaSuccess) (void)cudaGetLastError();
        ok[dslot] = (err == cudaSuccess);
    });
    return ok[dslot];
}

template <bool OUT_FP8_WOA>
static inline bool ensure_mqa_p4_smem_attr(int smem_bytes) {
    return ops_ensure_smem_attr<OUT_FP8_WOA ? 1 : 0>(mqa_flash_mma_p2_f16_k<1, 4, OUT_FP8_WOA>, smem_bytes);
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
        int eff_kv;
        if (d_start_pos != nullptr) {
            eff_kv = (comp_kv == nullptr && sliding_window > 0) ? sliding_window : max_ctx;
        } else if (comp_kv != nullptr && comp_ratio > 0) {
            int raw_kv = (sliding_window > 0 && sliding_window < start_pos) ? sliding_window : start_pos;
            eff_kv = (start_pos / comp_ratio) + raw_kv;
        } else {
            int tot_kv = start_pos + M;
            eff_kv = (sliding_window > 0 && sliding_window < tot_kv) ? sliding_window : tot_kv;
        }
        int min_kv = 512;
        bool allow_splitkv = (rope_dim >= 0) && ((eff_kv >= min_kv) || (comp_kv != nullptr && (d_start_pos != nullptr || start_pos >= min_kv)));
        if (split_scratch && allow_splitkv && M >= 1 && M <= 16) {
            if ((n_heads % 64) == 0 && ops_ensure_smem_attr<3>(mqa_flash_mma64_splitkv_f16_k, 16384)) {
                int base64 = (n_heads / 64) * M;
                if (base64 > 0 && base64 < 48) {
                    int n_splits = (48 + base64 - 1) / base64;
                    if (n_splits > 16) n_splits = 16;
                    if (n_splits > 1) {
                        half* partial_o_h = reinterpret_cast<half*>(split_scratch);
                        size_t o_f32_elems = ((size_t)M * n_heads * n_splits * 512 + 1ULL) >> 1;
                        float* partial_ml = split_scratch + o_f32_elems;
                        mqa_flash_mma64_splitkv_f16_k<<<dim3(n_heads / 64, M, n_splits), 512, 16384, stream>>>(
                            q, k_cache, comp_kv, attn_sink, partial_o_h, partial_ml,
                            n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio, scale, n_splits
                        );
                        mqa_splitkv_reduce_f16_k<<<dim3(n_heads, M), 256, 0, stream>>>(
                            partial_o_h, partial_ml, out, n_heads, n_splits, start_pos, d_start_pos, rope_dim, rope_theta, rope_orig
                        );
                        return;
                    }
                }
            }
            if (base_ctas > 0 && base_ctas < 48) {
                int n_splits = (48 + base_ctas - 1) / base_ctas;
                if (n_splits > 16) n_splits = 16;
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
        }
        static const int force_nt2_f16 = []() {
            const char* e = std::getenv("RAD_MQA_NT2");
            return (e != nullptr && std::atoi(e) != 0) ? 1 : 0;
        }();
        if (M >= 64 && !force_nt2_f16 && ensure_mqa_p4_smem_attr<false>(16384)) {
            mqa_flash_mma_p2_f16_k<1, 4, false><<<dim3(n_heads / 16, (M + 3) / 4), 512, 16384, stream>>>(q, k_cache, comp_kv, attn_sink, out, M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig);
            return;
        }
        if (M >= 1 && (n_heads % 64) == 0 && ((n_heads / 64) * M >= 48 || ((n_heads / 64) * M >= 16 && eff_kv >= 512)) && ops_ensure_smem_attr<2>(mqa_flash_mma_p2_f16_k<4, 1, false>, 16384)) {
            mqa_flash_mma_p2_f16_k<4, 1, false><<<dim3(n_heads / 64, M), 512, 16384, stream>>>(q, k_cache, comp_kv, attn_sink, out, M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig);
            return;
        }
        if (M >= 1 && (n_heads % 32) == 0) {
            mqa_flash_mma_p2_f16_k<2, 1, false><<<dim3(n_heads / 32, M), 256, 0, stream>>>(q, k_cache, comp_kv, attn_sink, out, M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio, scale, rope_dim, rope_theta, rope_orig);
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
    if (head_dim <= 512 && (head_dim & 3) == 0 && (rope_dim & 3) == 0) {
        csa2_compress_pair_u2_f16_k<<<n_pairs, 128, 0, stream>>>(
            raw_kv, raw_gate, norm_w, comp_out, c_start, d_start_pos, m_tokens, raw_ring, head_dim, rope_dim, theta, orig_len, eps
        );
        return;
    }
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
    static const int nt2_mode = []() {
        const char* e = std::getenv("RAD_MQA_PF_NT2");
        return (e == nullptr) ? 0 : std::atoi(e);
    }();
    static const int force_nt2 = []() {
        const char* e = std::getenv("RAD_MQA_NT2");
        return (e != nullptr && std::atoi(e) != 0) ? 1 : 0;
    }();
    if (nt2_mode == 1 && (n_heads % 32) == 0 && M >= 2) {
        mqa_flash_mma_f16_k<2, 2, true><<<dim3(n_heads / 32, (M + 1) / 2), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, reinterpret_cast<half*>(out_fp8_and_sc),
            M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio,
            scale, rope_dim, rope_theta, rope_orig
        );
    } else if (nt2_mode == 2 && (n_heads % 32) == 0) {
        mqa_flash_mma_p2_f16_k<2, 1, true><<<dim3(n_heads / 32, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, reinterpret_cast<half*>(out_fp8_and_sc),
            M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio,
            scale, rope_dim, rope_theta, rope_orig
        );
    } else if (M >= 64 && !force_nt2 && nt2_mode == 0 && (n_heads % 16) == 0 && ensure_mqa_p4_smem_attr<true>(16384)) {
        mqa_flash_mma_p2_f16_k<1, 4, true><<<dim3(n_heads / 16, (M + 3) / 4), 512, 16384, stream>>>(
            q, k_cache, comp_kv, attn_sink, reinterpret_cast<half*>(out_fp8_and_sc),
            M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio,
            scale, rope_dim, rope_theta, rope_orig
        );
    } else if (M >= 2) {
        mqa_flash_mma_p2_f16_k<1, 2, true><<<dim3(n_heads / 16, (M + 1) / 2), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, reinterpret_cast<half*>(out_fp8_and_sc),
            M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio,
            scale, rope_dim, rope_theta, rope_orig
        );
    } else if ((n_heads % 32) == 0) {
        mqa_flash_mma_p2_f16_k<2, 1, true><<<dim3(n_heads / 32, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, attn_sink, reinterpret_cast<half*>(out_fp8_and_sc),
            M, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, comp_ratio,
            scale, rope_dim, rope_theta, rope_orig
        );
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

__device__ __forceinline__ void dspark_l0_copy_row_elem(
    __nv_bfloat16* __restrict__ streams,
    half* __restrict__ q,
    half* __restrict__ kv_normed,
    float* __restrict__ h_coeff,
    float* __restrict__ pre_a,
    int src_r,
    int dst_r,
    int tid,
    int d_hidden,
    int q_dim,
    int head_dim
) {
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
    int dst_r = (int)blockIdx.y + n_users + 1;
    if (dst_r >= n_users * blk) return;
    int u = dst_r / blk;
    int j = dst_r - u * blk;
    int src_r = (j == 0) ? u : n_users;
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    dspark_l0_copy_row_elem(streams, q, kv_normed, h_coeff, pre_a, src_r, dst_r, tid, d_hidden, q_dim, head_dim);
}

__global__ void dspark_l0_dedup_multi_anch_f16_k(
    __nv_bfloat16* __restrict__ streams,
    half* __restrict__ q,
    half* __restrict__ kv_normed,
    float* __restrict__ h_coeff,
    float* __restrict__ pre_a,
    int u_lo,
    int u_hi,
    int blk,
    int d_hidden,
    int q_dim,
    int head_dim
) {
    int u = u_lo + (int)blockIdx.y;
    if (u > u_hi) return;
    int dst_r = u * blk;
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    dspark_l0_copy_row_elem(streams, q, kv_normed, h_coeff, pre_a, u, dst_r, tid, d_hidden, q_dim, head_dim);
}

__global__ void dspark_l0_dedup_multi_s2_f16_k(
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
    int dst_r = (int)blockIdx.y + 1;
    if (dst_r > n_users || (dst_r % blk) == 0) return;
    int src_r = n_users * blk - 1;
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    dspark_l0_copy_row_elem(streams, q, kv_normed, h_coeff, pre_a, src_r, dst_r, tid, d_hidden, q_dim, head_dim);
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
    if (n_users < 2 || blk < 2) return;
    int tot = ((4 * d_hidden + q_dim + head_dim) >> 3) + 1;
    int gx = (tot + 255) / 256;
    int n_s1 = n_users * blk - (n_users + 1);
    if (n_s1 > 0) {
        dim3 g1(gx, n_s1);
        dspark_l0_dedup_multi_s1_f16_k<<<g1, 256, 0, stream>>>(
            streams, q, kv_normed, h_coeff, pre_a, n_users, blk, d_hidden, q_dim, head_dim
        );
    }
    int cur_hi = n_users;
    while (cur_hi >= blk) {
        int next_hi = cur_hi / blk;
        int u_lo = (next_hi / blk) + 1;
        int u_hi = next_hi;
        if (u_hi >= u_lo) {
            dim3 ga(gx, u_hi - u_lo + 1);
            dspark_l0_dedup_multi_anch_f16_k<<<ga, 256, 0, stream>>>(
                streams, q, kv_normed, h_coeff, pre_a, u_lo, u_hi, blk, d_hidden, q_dim, head_dim
            );
        }
        cur_hi = next_hi;
    }
    dim3 g2(gx, n_users);
    dspark_l0_dedup_multi_s2_f16_k<<<g2, 256, 0, stream>>>(
        streams, q, kv_normed, h_coeff, pre_a, n_users, blk, d_hidden, q_dim, head_dim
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

void rad_cuda_quant_f16_to_i8_blk32(
    const void* src_f16,
    void* dst_blk32,
    int n_elems,
    cudaStream_t stream
) {
    if (n_elems <= 0) return;
    int n_blocks = n_elems >> 5;
    if (n_blocks <= 0) return;
    int grid = (n_blocks + 63) >> 6;
    k_quant_f16_to_i8_blk32<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const half*>(src_f16),
        reinterpret_cast<uint8_t*>(dst_blk32),
        n_blocks
    );
}

void rad_cuda_dequant_i8_blk32_to_f16(
    const void* src_blk32,
    void* dst_f16,
    int n_elems,
    cudaStream_t stream
) {
    if (n_elems <= 0) return;
    int n_blocks = n_elems >> 5;
    if (n_blocks <= 0) return;
    int grid = (n_blocks + 63) >> 6;
    k_dequant_i8_blk32_to_f16<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(src_blk32),
        reinterpret_cast<half*>(dst_f16),
        n_blocks
    );
}

}
