#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ void dsa_mma_m16n8k16_f32(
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

__device__ __forceinline__ void dsa_mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint16_t dsa_h2_to_e4m3x2(half2 h) {
    return static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(*reinterpret_cast<const __half2_raw*>(&h), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t dsa_float_to_ord(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float dsa_yarn_angle(int pos, int ri, int rope_dim, float theta, int orig_len) {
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

__global__ void idx_weights_proj_f16_k(
    const half* __restrict__ x,
    const half* __restrict__ w,
    float* __restrict__ out,
    int M,
    int H,
    int D
) {
    int h = blockIdx.x;
    int m0 = blockIdx.y * 4;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int d4 = D >> 2;
    const uint2* w2 = reinterpret_cast<const uint2*>(w + (size_t)h * D);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    bool v0 = (m0 + 0 < M), v1 = (m0 + 1 < M), v2 = (m0 + 2 < M), v3 = (m0 + 3 < M);
    const uint2* x0 = v0 ? reinterpret_cast<const uint2*>(x + (size_t)(m0 + 0) * D) : nullptr;
    const uint2* x1 = v1 ? reinterpret_cast<const uint2*>(x + (size_t)(m0 + 1) * D) : nullptr;
    const uint2* x2 = v2 ? reinterpret_cast<const uint2*>(x + (size_t)(m0 + 2) * D) : nullptr;
    const uint2* x3 = v3 ? reinterpret_cast<const uint2*>(x + (size_t)(m0 + 3) * D) : nullptr;
    for (int i = t; i < d4; i += blockDim.x) {
        uint2 wq = __ldg(w2 + i);
        float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wq.x));
        float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wq.y));
        if (v0) {
            uint2 xq = __ldg(x0 + i);
            float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            acc0 = fmaf(wa.x, xa.x, fmaf(wa.y, xa.y, fmaf(wb.x, xb.x, fmaf(wb.y, xb.y, acc0))));
        }
        if (v1) {
            uint2 xq = __ldg(x1 + i);
            float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            acc1 = fmaf(wa.x, xa.x, fmaf(wa.y, xa.y, fmaf(wb.x, xb.x, fmaf(wb.y, xb.y, acc1))));
        }
        if (v2) {
            uint2 xq = __ldg(x2 + i);
            float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            acc2 = fmaf(wa.x, xa.x, fmaf(wa.y, xa.y, fmaf(wb.x, xb.x, fmaf(wb.y, xb.y, acc2))));
        }
        if (v3) {
            uint2 xq = __ldg(x3 + i);
            float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xq.x));
            float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xq.y));
            acc3 = fmaf(wa.x, xa.x, fmaf(wa.y, xa.y, fmaf(wb.x, xb.x, fmaf(wb.y, xb.y, acc3))));
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, m);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, m);
        acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, m);
        acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, m);
    }
    __shared__ float sm[4][8];
    if (lane == 0) {
        sm[0][warp] = acc0;
        sm[1][warp] = acc1;
        sm[2][warp] = acc2;
        sm[3][warp] = acc3;
    }
    __syncthreads();
    if (warp < 4) {
        float val = (lane < 8) ? sm[warp][lane] : 0.0f;
        for (int m = 4; m > 0; m >>= 1) val += __shfl_xor_sync(0xFFFFFFFFu, val, m);
        if (lane == 0 && m0 + warp < M) {
            out[(size_t)(m0 + warp) * H + h] = val;
        }
    }
}

__global__ void idx_k_norm_rope_scatter_f16_k(
    const half* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ k_cache,
    int c_start,
    int n_new,
    const int* __restrict__ d_start_pos,
    int m_tokens,
    int comp_ratio,
    int comp_cap,
    int rope_dim,
    float theta,
    int orig_len,
    float eps
) {
    int c_beg = c_start;
    int count = n_new;
    if (d_start_pos) {
        int sp = *d_start_pos;
        c_beg = sp / comp_ratio;
        int c_end = (sp + m_tokens) / comp_ratio;
        count = c_end - c_beg;
    }
    int idx = blockIdx.x;
    if (idx >= count) return;
    int c = c_beg + idx;
    int t = threadIdx.x;
    const half* src = k_in + (size_t)idx * 128;
    __shared__ float s_v[128];
    __shared__ float sm[4];
    float v = __half2float(src[t]);
    s_v[t] = v;
    float ss = v * v;
    int lane = t & 31;
    int warp = t >> 5;
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, m);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? sm[lane] : 0.0f;
        for (int m = 2; m > 0; m >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, m);
        if (lane == 0) sm[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_v[t] = v * sm[0] * __bfloat162float(norm_w[t]);
    __syncthreads();
    int half_r = rope_dim >> 1;
    int rope_off = 128 - rope_dim;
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
        float ang = (float)(c * comp_ratio) * freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float x0 = s_v[rope_off + 2 * t];
        float x1 = s_v[rope_off + 2 * t + 1];
        s_v[rope_off + 2 * t] = x0 * cs - x1 * sn;
        s_v[rope_off + 2 * t + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    half* dst = k_cache + (size_t)(c % comp_cap) * 128;
    dst[t] = __float2half(s_v[t]);
}

__global__ void idx_gather_comp_new_f16_k(
    const half* __restrict__ comp_kv,
    half* __restrict__ out_tmp,
    int c_start,
    int n_new,
    const int* __restrict__ d_start_pos,
    int m_tokens,
    int comp_ratio,
    int comp_cap
) {
    int c_beg = c_start;
    int count = n_new;
    if (d_start_pos) {
        int sp = *d_start_pos;
        c_beg = sp / comp_ratio;
        int c_end = (sp + m_tokens) / comp_ratio;
        count = c_end - c_beg;
    }
    int idx = blockIdx.y;
    if (idx >= count) return;
    int i8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i8 < 64) {
        int c = (c_beg + idx) % comp_cap;
        reinterpret_cast<uint4*>(out_tmp + (size_t)idx * 512)[i8] =
            __ldg(reinterpret_cast<const uint4*>(comp_kv + (size_t)c * 512) + i8);
    }
}

__device__ __forceinline__ uint16_t dsa_float_to_ord16(float x) {
    __nv_bfloat16 bf = __float2bfloat16_rn(x);
    uint16_t u = __bfloat16_as_ushort(bf);
    return (u & 0x8000u) ? (uint16_t)(~u) : (uint16_t)(u | 0x8000u);
}

__global__ __launch_bounds__(256)
void idx_score_mma_f16_k(
    const half* __restrict__ q_idx,
    const half* __restrict__ k_cache,
    const float* __restrict__ w_idx,
    uint16_t* __restrict__ scores_out,
    int row_off,
    int n_rows,
    int rows_per_cta,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int score_stride
) {
    int c0 = blockIdx.x * 64;
    int mr0 = blockIdx.y * rows_per_cta;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int mr_max = mr0 + rows_per_cta - 1;
    if (mr_max >= n_rows) mr_max = n_rows - 1;
    int sl_max = start_pos + row_off + mr_max + 1;
    if (sl_max > max_ctx) sl_max = max_ctx;
    int vis_max = sl_max / comp_ratio;
    if (c0 >= vis_max) return;

    __shared__ half s_k[64][136];
    __shared__ half s_q[32][136];
    __shared__ float s_w[32];
    __shared__ float s_part[4][2][16];

    for (int i = t; i < 1024; i += 256) {
        int r = i >> 4;
        int c8 = i & 15;
        int cp = c0 + r;
        uint4 v = (cp < vis_max)
            ? __ldg(reinterpret_cast<const uint4*>(k_cache + (size_t)cp * 128) + c8)
            : make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(s_k[r])[c8] = v;
    }
    __syncthreads();

    int h_base = hg * 16;
    int k_base = wg * 16;

    for (int sub = 0; sub < rows_per_cta; ++sub) {
        int local_r = mr0 + sub;
        if (local_r >= n_rows) break;
        int global_r = row_off + local_r;
        int sl = start_pos + global_r + 1;
        if (sl > max_ctx) sl = max_ctx;
        int vis = sl / comp_ratio;
        if (c0 >= vis) continue;

        const half* q_ptr = q_idx + (size_t)global_r * 32 * 128;
        for (int i = t; i < 512; i += 256) {
            int r = i >> 4;
            int c8 = i & 15;
            reinterpret_cast<uint4*>(s_q[r])[c8] =
                __ldg(reinterpret_cast<const uint4*>(q_ptr + (size_t)r * 128) + c8);
        }
        if (t < 32) {
            s_w[t] = w_idx[(size_t)global_r * 32 + t];
        }
        __syncthreads();

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            int ko0 = ks + tid * 2;
            int ko1 = ko0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko1]);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko1]);
            dsa_mma_m16n8k16_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
            dsa_mma_m16n8k16_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
        }

        float w0 = s_w[h_base + group_id];
        float w1 = s_w[h_base + group_id + 8];
        float p0 = w0 * fmaxf(d00, 0.0f) + w1 * fmaxf(d02, 0.0f);
        float p1 = w0 * fmaxf(d01, 0.0f) + w1 * fmaxf(d03, 0.0f);
        float p2 = w0 * fmaxf(d10, 0.0f) + w1 * fmaxf(d12, 0.0f);
        float p3 = w0 * fmaxf(d11, 0.0f) + w1 * fmaxf(d13, 0.0f);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 16);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 16);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 8);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 8);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 4);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 4);

        if (group_id == 0) {
            s_part[wg][hg][tid * 2] = p0;
            s_part[wg][hg][tid * 2 + 1] = p1;
            s_part[wg][hg][8 + tid * 2] = p2;
            s_part[wg][hg][8 + tid * 2 + 1] = p3;
        }
        __syncthreads();
        if (t < 64) {
            int cp = c0 + t;
            if (cp < vis) {
                int swg = t >> 4;
                int sk = t & 15;
                scores_out[(size_t)local_r * score_stride + cp] = dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]);
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void idx_score_mma_fp8_k(
    const half* __restrict__ q_idx,
    const half* __restrict__ k_cache,
    const float* __restrict__ w_idx,
    uint16_t* __restrict__ scores_out,
    int row_off,
    int n_rows,
    int rows_per_cta,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int score_stride
) {
    int c0 = blockIdx.x * 64;
    int mr0 = blockIdx.y * rows_per_cta;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int mr_max = mr0 + rows_per_cta - 1;
    if (mr_max >= n_rows) mr_max = n_rows - 1;
    int sl_max = start_pos + row_off + mr_max + 1;
    if (sl_max > max_ctx) sl_max = max_ctx;
    int vis_max = sl_max / comp_ratio;
    if (c0 >= vis_max) return;

    __shared__ alignas(16) uint8_t s_k[64][144];
    __shared__ float s_ks[64];
    __shared__ alignas(16) uint8_t s_q[32][144];
    __shared__ float s_ws[32];
    __shared__ float s_part[4][2][16];

    for (int r = warp; r < 64; r += 8) {
        int cp = c0 + r;
        uint2 v = (cp < vis_max)
            ? __ldg(reinterpret_cast<const uint2*>(k_cache + (size_t)cp * 128) + lane)
            : make_uint2(0u, 0u);
        half2 h0 = *reinterpret_cast<const half2*>(&v.x);
        half2 h1 = *reinterpret_cast<const half2*>(&v.y);
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
        }
        float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0) s_ks[r] = sc;
        half2 inv_h2 = __float2half2_rn(inv);
        uint16_t lo = dsa_h2_to_e4m3x2(__hmul2(h0, inv_h2));
        uint16_t hi = dsa_h2_to_e4m3x2(__hmul2(h1, inv_h2));
        *reinterpret_cast<uint32_t*>(&s_k[r][lane * 4]) = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    __syncthreads();

    int h_base = hg * 16;
    int k_base = wg * 16;

    for (int sub = 0; sub < rows_per_cta; ++sub) {
        int local_r = mr0 + sub;
        if (local_r >= n_rows) break;
        int global_r = row_off + local_r;
        int sl = start_pos + global_r + 1;
        if (sl > max_ctx) sl = max_ctx;
        int vis = sl / comp_ratio;
        if (c0 >= vis) continue;

        const half* q_ptr = q_idx + (size_t)global_r * 32 * 128;
        for (int r = warp; r < 32; r += 8) {
            uint2 v = __ldg(reinterpret_cast<const uint2*>(q_ptr + (size_t)r * 128) + lane);
            half2 h0 = *reinterpret_cast<const half2*>(&v.x);
            half2 h1 = *reinterpret_cast<const half2*>(&v.y);
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
            }
            float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            if (lane == 0) s_ws[r] = w_idx[(size_t)global_r * 32 + r] * sc;
            half2 inv_h2 = __float2half2_rn(inv);
            uint16_t lo = dsa_h2_to_e4m3x2(__hmul2(h0, inv_h2));
            uint16_t hi = dsa_h2_to_e4m3x2(__hmul2(h1, inv_h2));
            *reinterpret_cast<uint32_t*>(&s_q[r][lane * 4]) = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        __syncthreads();

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 32) {
            int ko0 = ks + tid * 4;
            int ko1 = ko0 + 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko1]);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko1]);
            dsa_mma_m16n8k32_e4m3_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
            dsa_mma_m16n8k32_e4m3_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
        }

        float w0 = s_ws[h_base + group_id];
        float w1 = s_ws[h_base + group_id + 8];
        float p0 = w0 * fmaxf(d00, 0.0f) + w1 * fmaxf(d02, 0.0f);
        float p1 = w0 * fmaxf(d01, 0.0f) + w1 * fmaxf(d03, 0.0f);
        float p2 = w0 * fmaxf(d10, 0.0f) + w1 * fmaxf(d12, 0.0f);
        float p3 = w0 * fmaxf(d11, 0.0f) + w1 * fmaxf(d13, 0.0f);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 16);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 16);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 8);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 8);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 4);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 4);

        if (group_id == 0) {
            s_part[wg][hg][tid * 2] = p0 * s_ks[k_base + tid * 2];
            s_part[wg][hg][tid * 2 + 1] = p1 * s_ks[k_base + tid * 2 + 1];
            s_part[wg][hg][8 + tid * 2] = p2 * s_ks[k_base + 8 + tid * 2];
            s_part[wg][hg][8 + tid * 2 + 1] = p3 * s_ks[k_base + 8 + tid * 2 + 1];
        }
        __syncthreads();
        if (t < 64) {
            int cp = c0 + t;
            if (cp < vis) {
                int swg = t >> 4;
                int sk = t & 15;
                scores_out[(size_t)local_r * score_stride + cp] = dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]);
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint16_t dsa_blk8_max(const uint16_t* row, int b, int vis) {
    int base = b << 3;
    if (base + 8 <= vis) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(row) + b);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        uint32_t mx = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t a = w[j] & 0xffffu;
            uint32_t c = w[j] >> 16;
            if (a > mx) mx = a;
            if (c > mx) mx = c;
        }
        return (uint16_t)mx;
    }
    uint16_t mx = 0u;
    for (int i = base; i < vis; ++i) {
        uint16_t u = row[i];
        if (u > mx) mx = u;
    }
    return mx;
}

__global__ __launch_bounds__(256)
void idx_cand_pool_topk2048_k(
    const uint16_t* __restrict__ scores,
    int* __restrict__ cand_blks_out,
    int row_off,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int score_stride,
    int cand_topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int sl = start_pos + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    int n_blk = (vis + 7) >> 3;
    int* out = cand_blks_out + (size_t)global_r * cand_topk;

    if (n_blk <= cand_topk) {
        for (int i = t; i < cand_topk; i += 256) {
            out[i] = (i < n_blk) ? i : -1;
        }
        return;
    }

    const uint16_t* row = scores + (size_t)local_r * score_stride;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_gt_cnt;

    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();
    for (int b = t; b < n_blk; b += 256) {
        uint32_t u = dsa_blk8_max(row, b, vis);
        atomicAdd(&s_hist[u >> 8], 1u);
    }
    __syncthreads();
    if (t == 0) {
        uint32_t acc = 0u;
        uint32_t b1 = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= (uint32_t)cand_topk) {
                b1 = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_prefix = b1;
        s_rem = (uint32_t)cand_topk - acc;
    }
    __syncthreads();
    uint32_t b1 = s_prefix;

    s_hist[t] = 0u;
    __syncthreads();
    for (int b = t; b < n_blk; b += 256) {
        uint32_t u = dsa_blk8_max(row, b, vis);
        uint32_t hi = u >> 8;
        if (hi > b1) {
            uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
            if (pos < (uint32_t)cand_topk) out[pos] = b;
        } else if (hi == b1) {
            atomicAdd(&s_hist[u & 255u], 1u);
        }
    }
    __syncthreads();
    if (t == 0) {
        uint32_t acc = 0u;
        uint32_t b2 = 0u;
        uint32_t need = s_rem;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= need) {
                b2 = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_prefix = (b1 << 8) | b2;
    }
    __syncthreads();
    uint32_t p16 = s_prefix;
    if (s_gt_cnt >= (uint32_t)cand_topk) return;

    for (int b = t; b < n_blk; b += 256) {
        uint32_t u = dsa_blk8_max(row, b, vis);
        if ((u >> 8) == b1 && u > p16) {
            uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
            if (pos < (uint32_t)cand_topk) out[pos] = b;
        }
    }
    __syncthreads();
    if (s_gt_cnt >= (uint32_t)cand_topk) return;

    for (int b = t; b < n_blk; b += 256) {
        if (s_gt_cnt >= (uint32_t)cand_topk) break;
        if (dsa_blk8_max(row, b, vis) == p16) {
            uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
            if (pos < (uint32_t)cand_topk) out[pos] = b;
        }
    }
}

__global__ __launch_bounds__(256)
void idx_score_cand_fp8_k(
    const half* __restrict__ q_idx,
    const half* __restrict__ k_cache,
    const float* __restrict__ w_idx,
    const int* __restrict__ cand_blks,
    uint16_t* __restrict__ scores_out,
    int row_off,
    int n_rows,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int cand_topk,
    int tiles_per_cta
) {
    int local_r = blockIdx.y;
    if (local_r >= n_rows) return;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;
    int wg = warp >> 1;
    int hg = warp & 1;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int sl = start_pos + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    int n_cand_keys = cand_topk * 8;
    int total_tiles = n_cand_keys >> 6;
    int tile0 = blockIdx.x * tiles_per_cta;
    if (tile0 >= total_tiles) return;

    __shared__ alignas(16) uint8_t s_q[32][144];
    __shared__ float s_ws[32];
    __shared__ alignas(16) uint8_t s_k[64][144];
    __shared__ float s_ks[64];
    __shared__ int s_cb[8];
    __shared__ float s_part[4][2][16];

    const half* q_ptr = q_idx + (size_t)global_r * 32 * 128;
    for (int r = warp; r < 32; r += 8) {
        uint2 v = __ldg(reinterpret_cast<const uint2*>(q_ptr + (size_t)r * 128) + lane);
        half2 h0 = *reinterpret_cast<const half2*>(&v.x);
        half2 h1 = *reinterpret_cast<const half2*>(&v.y);
        float2 f0 = __half22float2(h0);
        float2 f1 = __half22float2(h1);
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
        }
        float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0) s_ws[r] = w_idx[(size_t)global_r * 32 + r] * sc;
        half2 inv_h2 = __float2half2_rn(inv);
        uint16_t lo = dsa_h2_to_e4m3x2(__hmul2(h0, inv_h2));
        uint16_t hi = dsa_h2_to_e4m3x2(__hmul2(h1, inv_h2));
        *reinterpret_cast<uint32_t*>(&s_q[r][lane * 4]) = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    __syncthreads();

    int h_base = hg * 16;
    int k_base = wg * 16;
    const int* row_cb = cand_blks + (size_t)global_r * cand_topk;
    uint16_t* row_sc = scores_out + (size_t)local_r * n_cand_keys;

    for (int tt = 0; tt < tiles_per_cta; ++tt) {
        int tile = tile0 + tt;
        if (tile >= total_tiles) break;
        if (t < 8) {
            s_cb[t] = row_cb[tile * 8 + t];
        }
        __syncthreads();

        for (int r = warp; r < 64; r += 8) {
            int b = s_cb[r >> 3];
            int cp = (b >= 0) ? ((b << 3) + (r & 7)) : vis;
            uint2 v = (cp < vis)
                ? __ldg(reinterpret_cast<const uint2*>(k_cache + (size_t)cp * 128) + lane)
                : make_uint2(0u, 0u);
            half2 h0 = *reinterpret_cast<const half2*>(&v.x);
            half2 h1 = *reinterpret_cast<const half2*>(&v.y);
            float2 f0 = __half22float2(h0);
            float2 f1 = __half22float2(h1);
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
            }
            float sc = (amax > 1e-12f) ? (amax * (1.0f / 448.0f)) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            if (lane == 0) s_ks[r] = sc;
            half2 inv_h2 = __float2half2_rn(inv);
            uint16_t lo = dsa_h2_to_e4m3x2(__hmul2(h0, inv_h2));
            uint16_t hi = dsa_h2_to_e4m3x2(__hmul2(h1, inv_h2));
            *reinterpret_cast<uint32_t*>(&s_k[r][lane * 4]) = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        __syncthreads();

        float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
        float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 32) {
            int ko0 = ks + tid * 4;
            int ko1 = ko0 + 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id][ko1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[h_base + group_id + 8][ko1]);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + group_id][ko1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[k_base + 8 + group_id][ko1]);
            dsa_mma_m16n8k32_e4m3_f32(d00, d01, d02, d03, a0, a1, a2, a3, b00, b01);
            dsa_mma_m16n8k32_e4m3_f32(d10, d11, d12, d13, a0, a1, a2, a3, b10, b11);
        }

        float w0 = s_ws[h_base + group_id];
        float w1 = s_ws[h_base + group_id + 8];
        float p0 = w0 * fmaxf(d00, 0.0f) + w1 * fmaxf(d02, 0.0f);
        float p1 = w0 * fmaxf(d01, 0.0f) + w1 * fmaxf(d03, 0.0f);
        float p2 = w0 * fmaxf(d10, 0.0f) + w1 * fmaxf(d12, 0.0f);
        float p3 = w0 * fmaxf(d11, 0.0f) + w1 * fmaxf(d13, 0.0f);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 16);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 16);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 16);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 16);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 8);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 8);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 8);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 8);
        p0 += __shfl_xor_sync(0xFFFFFFFFu, p0, 4);
        p1 += __shfl_xor_sync(0xFFFFFFFFu, p1, 4);
        p2 += __shfl_xor_sync(0xFFFFFFFFu, p2, 4);
        p3 += __shfl_xor_sync(0xFFFFFFFFu, p3, 4);

        if (group_id == 0) {
            s_part[wg][hg][tid * 2] = p0 * s_ks[k_base + tid * 2];
            s_part[wg][hg][tid * 2 + 1] = p1 * s_ks[k_base + tid * 2 + 1];
            s_part[wg][hg][8 + tid * 2] = p2 * s_ks[k_base + 8 + tid * 2];
            s_part[wg][hg][8 + tid * 2 + 1] = p3 * s_ks[k_base + 8 + tid * 2 + 1];
        }
        __syncthreads();
        if (t < 64) {
            int b = s_cb[t >> 3];
            int cp = (b >= 0) ? ((b << 3) + (t & 7)) : vis;
            int swg = t >> 4;
            int sk = t & 15;
            row_sc[tile * 64 + t] = (cp < vis) ? dsa_float_to_ord16(s_part[swg][0][sk] + s_part[swg][1][sk]) : 0u;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void idx_topk512_cand_k(
    const uint16_t* __restrict__ scores,
    const int* __restrict__ cand_blks,
    int* __restrict__ topk_out,
    int row_off,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int cand_topk,
    int topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int sl = start_pos + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    int* out = topk_out + (size_t)global_r * topk;
    int n_cand = cand_topk * 8;
    const int* row_cb = cand_blks + (size_t)global_r * cand_topk;

    auto map_key = [&](int j) -> int {
        int b = row_cb[j >> 3];
        if (b < 0) return -1;
        int cp = (b << 3) + (j & 7);
        return (cp < vis) ? cp : -1;
    };

    const uint16_t* row = scores + (size_t)local_r * n_cand;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_gt_cnt;

    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();
    int n8 = n_cand >> 3;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (int i8 = t; i8 < n8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            atomicAdd(&s_hist[(w[j] >> 8) & 255u], 1u);
            atomicAdd(&s_hist[(w[j] >> 24) & 255u], 1u);
        }
    }
    __syncthreads();
    if (t == 0) {
        uint32_t acc = 0u;
        uint32_t b1 = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= (uint32_t)topk) {
                b1 = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_prefix = b1;
        s_rem = (uint32_t)topk - acc;
    }
    __syncthreads();
    uint32_t b1 = s_prefix;

    s_hist[t] = 0u;
    __syncthreads();
    for (int i8 = t; i8 < n8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            uint32_t hi0 = u0 >> 8;
            if (hi0 > b1) {
                uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
                if (pos < (uint32_t)topk) out[pos] = map_key(base + j * 2);
            } else if (hi0 == b1) {
                atomicAdd(&s_hist[u0 & 255u], 1u);
            }
            uint32_t u1 = w[j] >> 16;
            uint32_t hi1 = u1 >> 8;
            if (hi1 > b1) {
                uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
                if (pos < (uint32_t)topk) out[pos] = map_key(base + j * 2 + 1);
            } else if (hi1 == b1) {
                atomicAdd(&s_hist[u1 & 255u], 1u);
            }
        }
    }
    __syncthreads();
    if (t == 0) {
        uint32_t acc = 0u;
        uint32_t b2 = 0u;
        uint32_t need = s_rem;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= need) {
                b2 = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_prefix = (b1 << 8) | b2;
    }
    __syncthreads();
    uint32_t p16 = s_prefix;
    if (s_gt_cnt >= (uint32_t)topk) return;

    for (int i8 = t; i8 < n8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            if ((u0 >> 8) == b1 && u0 > p16) {
                uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
                if (pos < (uint32_t)topk) out[pos] = map_key(base + j * 2);
            }
            uint32_t u1 = w[j] >> 16;
            if ((u1 >> 8) == b1 && u1 > p16) {
                uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
                if (pos < (uint32_t)topk) out[pos] = map_key(base + j * 2 + 1);
            }
        }
    }
    __syncthreads();
    if (s_gt_cnt >= (uint32_t)topk) return;

    for (int i = t; i < n_cand; i += 256) {
        if (s_gt_cnt >= (uint32_t)topk) break;
        if (row[i] == p16) {
            uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
            if (pos < (uint32_t)topk) out[pos] = map_key(i);
        }
    }
}

__global__ __launch_bounds__(256)
void idx_topk512_k(
    const uint16_t* __restrict__ scores,
    int* __restrict__ topk_out,
    int row_off,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int comp_ratio,
    int score_stride,
    int topk
) {
    int local_r = blockIdx.x;
    int global_r = row_off + local_r;
    int t = threadIdx.x;
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int sl = start_pos + global_r + 1;
    if (sl > max_ctx) sl = max_ctx;
    int vis = sl / comp_ratio;
    int* out = topk_out + (size_t)global_r * topk;

    if (vis <= topk) {
        for (int i = t; i < topk; i += 256) {
            out[i] = (i < vis) ? i : -1;
        }
        return;
    }

    const uint16_t* row = scores + (size_t)local_r * score_stride;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_gt_cnt;

    s_hist[t] = 0u;
    if (t == 0) s_gt_cnt = 0u;
    __syncthreads();
    int vis8 = vis >> 3;
    const uint4* row8 = reinterpret_cast<const uint4*>(row);
    for (int i8 = t; i8 < vis8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            atomicAdd(&s_hist[(w[j] >> 8) & 255u], 1u);
            atomicAdd(&s_hist[(w[j] >> 24) & 255u], 1u);
        }
    }
    for (int i = (vis8 << 3) + t; i < vis; i += 256) {
        uint32_t u = row[i];
        atomicAdd(&s_hist[u >> 8], 1u);
    }
    __syncthreads();
    if (t == 0) {
        uint32_t acc = 0u;
        uint32_t b1 = 0u;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= (uint32_t)topk) {
                b1 = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_prefix = b1;
        s_rem = (uint32_t)topk - acc;
    }
    __syncthreads();
    uint32_t b1 = s_prefix;

    s_hist[t] = 0u;
    __syncthreads();
    for (int i8 = t; i8 < vis8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            uint32_t hi0 = u0 >> 8;
            if (hi0 > b1) {
                uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
                if (pos < (uint32_t)topk) out[pos] = base + j * 2;
            } else if (hi0 == b1) {
                atomicAdd(&s_hist[u0 & 255u], 1u);
            }
            uint32_t u1 = w[j] >> 16;
            uint32_t hi1 = u1 >> 8;
            if (hi1 > b1) {
                uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
                if (pos < (uint32_t)topk) out[pos] = base + j * 2 + 1;
            } else if (hi1 == b1) {
                atomicAdd(&s_hist[u1 & 255u], 1u);
            }
        }
    }
    for (int i = (vis8 << 3) + t; i < vis; i += 256) {
        uint32_t u = row[i];
        uint32_t hi = u >> 8;
        if (hi > b1) {
            uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
            if (pos < (uint32_t)topk) out[pos] = i;
        } else if (hi == b1) {
            atomicAdd(&s_hist[u & 255u], 1u);
        }
    }
    __syncthreads();
    if (t == 0) {
        uint32_t acc = 0u;
        uint32_t b2 = 0u;
        uint32_t need = s_rem;
        for (int b = 255; b >= 0; --b) {
            uint32_t c = s_hist[b];
            if (acc + c >= need) {
                b2 = (uint32_t)b;
                break;
            }
            acc += c;
        }
        s_prefix = (b1 << 8) | b2;
    }
    __syncthreads();
    uint32_t p16 = s_prefix;
    if (s_gt_cnt >= (uint32_t)topk) return;

    for (int i8 = t; i8 < vis8; i8 += 256) {
        uint4 v = __ldg(row8 + i8);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t u0 = w[j] & 0xffffu;
            if ((u0 >> 8) == b1 && u0 > p16) {
                uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
                if (pos < (uint32_t)topk) out[pos] = base + j * 2;
            }
            uint32_t u1 = w[j] >> 16;
            if ((u1 >> 8) == b1 && u1 > p16) {
                uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
                if (pos < (uint32_t)topk) out[pos] = base + j * 2 + 1;
            }
        }
    }
    for (int i = (vis8 << 3) + t; i < vis; i += 256) {
        uint32_t u = row[i];
        if ((u >> 8) == b1 && u > p16) {
            uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
            if (pos < (uint32_t)topk) out[pos] = i;
        }
    }
    __syncthreads();
    if (s_gt_cnt >= (uint32_t)topk) return;

    for (int i = t; i < vis; i += 256) {
        if (s_gt_cnt >= (uint32_t)topk) break;
        if (row[i] == p16) {
            uint32_t pos = atomicAdd(&s_gt_cnt, 1u);
            if (pos < (uint32_t)topk) out[pos] = i;
        }
    }
}

template <int NH_BLK>
__global__ __launch_bounds__(256)
void mqa_flash_mma_sparse_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ comp_kv,
    const int* __restrict__ topk_idx,
    const float* __restrict__ attn_sink,
    half* __restrict__ out,
    int n_heads,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int topk,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_orig
) {
    int h0 = blockIdx.x * (16 * NH_BLK);
    int mr = blockIdx.y;
    int t = threadIdx.x;
    int warp = t >> 5;
    int lane = t & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int seq_len = start_pos + mr + 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    int p_start = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;

    __shared__ half s_kv[16][520];
    __shared__ float s_sp[8][16][16];
    __shared__ half s_p[NH_BLK][16][16];
    __shared__ float s_m[NH_BLK][16];
    __shared__ float s_l[NH_BLK][16];
    __shared__ float s_alpha[NH_BLK][16];
    __shared__ int s_idx[16];

    uint32_t qa0[NH_BLK][4], qa1[NH_BLK][4], qa2[NH_BLK][4], qa3[NH_BLK][4];
    int k_base = warp * 64;
    #pragma unroll
    for (int hg = 0; hg < NH_BLK; ++hg) {
        const half* qr0 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + k_base;
        const half* qr1 = q + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + k_base;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 16 + tid * 2;
            qa0[hg][ks] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + c0));
            qa1[hg][ks] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + c0));
            qa2[hg][ks] = __ldg(reinterpret_cast<const uint32_t*>(qr0 + c0 + 8));
            qa3[hg][ks] = __ldg(reinterpret_cast<const uint32_t*>(qr1 + c0 + 8));
        }
        if (t < 16) {
            s_m[hg][t] = attn_sink ? attn_sink[h0 + hg * 16 + t] : -1e30f;
            s_l[hg][t] = attn_sink ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    float o0[NH_BLK][8], o1[NH_BLK][8], o2[NH_BLK][8], o3[NH_BLK][8];
    #pragma unroll
    for (int hg = 0; hg < NH_BLK; ++hg) {
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            o0[hg][nb] = 0.0f; o1[hg][nb] = 0.0f; o2[hg][nb] = 0.0f; o3[hg][nb] = 0.0f;
        }
    }

    auto process_tile = [&](uint32_t valid_mask) {
        int r = t >> 4;
        int c = t & 15;
        bool ok = (valid_mask >> c) & 1u;
        #pragma unroll
        for (int hg = 0; hg < NH_BLK; ++hg) {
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
                dsa_mma_m16n8k16_f32(s00, s01, s02, s03, qa0[hg][ks], qa1[hg][ks], qa2[hg][ks], qa3[hg][ks], b00, b01);
                dsa_mma_m16n8k16_f32(s10, s11, s12, s13, qa0[hg][ks], qa1[hg][ks], qa2[hg][ks], qa3[hg][ks], b10, b11);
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
            float old_m = s_m[hg][r];
            float new_m = fmaxf(old_m, rmax);
            float alpha = (rmax > -1e29f) ? exp2f((old_m - new_m) * 1.44269504f) : 1.0f;
            float p = ok ? exp2f((sc - new_m) * 1.44269504f) : 0.0f;
            s_p[hg][r][c] = __float2half(p);
            float rsum = p;
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 8);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 4);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            if (c == 0) {
                s_l[hg][r] = s_l[hg][r] * alpha + rsum;
                s_m[hg][r] = new_m;
                s_alpha[hg][r] = alpha;
            }
            __syncthreads();
        }

        float a0_sc[NH_BLK], a1_sc[NH_BLK];
        uint32_t pa0[NH_BLK], pa1[NH_BLK], pa2[NH_BLK], pa3[NH_BLK];
        #pragma unroll
        for (int hg = 0; hg < NH_BLK; ++hg) {
            a0_sc[hg] = s_alpha[hg][group_id];
            a1_sc[hg] = s_alpha[hg][group_id + 8];
            pa0[hg] = *reinterpret_cast<const uint32_t*>(&s_p[hg][group_id][tid * 2]);
            pa1[hg] = *reinterpret_cast<const uint32_t*>(&s_p[hg][group_id + 8][tid * 2]);
            pa2[hg] = *reinterpret_cast<const uint32_t*>(&s_p[hg][group_id][tid * 2 + 8]);
            pa3[hg] = *reinterpret_cast<const uint32_t*>(&s_p[hg][group_id + 8][tid * 2 + 8]);
            if (a0_sc[hg] != 1.0f) {
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) { o0[hg][nb] *= a0_sc[hg]; o1[hg][nb] *= a0_sc[hg]; }
            }
            if (a1_sc[hg] != 1.0f) {
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) { o2[hg][nb] *= a1_sc[hg]; o3[hg][nb] *= a1_sc[hg]; }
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
            for (int hg = 0; hg < NH_BLK; ++hg) {
                dsa_mma_m16n8k16_f32(o0[hg][nb], o1[hg][nb], o2[hg][nb], o3[hg][nb], pa0[hg], pa1[hg], pa2[hg], pa3[hg], b0, b1);
            }
        }
        __syncthreads();
    };

    if (p_start < seq_len) {
        int rmask = raw_ring - 1;
        bool pow2 = (raw_ring & rmask) == 0;
        int tile_len0 = seq_len - p_start;
        if (tile_len0 > 16) tile_len0 = 16;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = t + k * 256;
            int r = i >> 6;
            int c8 = i & 63;
            if (r < tile_len0) {
                int rp = pow2 ? ((p_start + r) & rmask) : ((p_start + r) % raw_ring);
                reinterpret_cast<uint4*>(s_kv[r])[c8] = __ldg(reinterpret_cast<const uint4*>(k_cache + (size_t)rp * 512) + c8);
            } else {
                reinterpret_cast<uint4*>(s_kv[r])[c8] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        for (int p0 = p_start; p0 < seq_len; p0 += 16) {
            int tile_len = seq_len - p0;
            if (tile_len > 16) tile_len = 16;
            uint4 nxt[4];
            bool has_next = (p0 + 16 < seq_len);
            if (has_next) {
                int nlen = seq_len - (p0 + 16);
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
            uint32_t vm = (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u);
            process_tile(vm);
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

    if (comp_kv && topk_idx && topk > 0) {
        const int* row_idx = topk_idx + (size_t)mr * topk;
        for (int j0 = 0; j0 < topk; j0 += 16) {
            if (t < 16) {
                int j = j0 + t;
                s_idx[t] = (j < topk) ? row_idx[j] : -1;
            }
            __syncthreads();
            uint32_t vm = 0u;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (s_idx[r] >= 0) vm |= (1u << r);
            }
            if (vm == 0u) continue;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = t + k * 256;
                int r = i >> 6;
                int c8 = i & 63;
                int ci = s_idx[r];
                reinterpret_cast<uint4*>(s_kv[r])[c8] = (ci >= 0)
                    ? __ldg(reinterpret_cast<const uint4*>(comp_kv + (size_t)ci * 512) + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
            process_tile(vm);
        }
    }

    int col_w = warp * 64;
    int rope_off = 512 - rope_dim;
    int pos = start_pos + mr;
    float r_cs[8], r_sn[8];
    bool in_rope = (rope_dim > 0 && col_w + 64 > rope_off);
    if (in_rope) {
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int col_abs = col_w + nb * 8 + tid * 2;
            if (col_abs >= rope_off) {
                int ri = (col_abs - rope_off) >> 1;
                float ang = dsa_yarn_angle(pos, ri, rope_dim, rope_theta, rope_orig);
                r_cs[nb] = __cosf(ang);
                r_sn[nb] = -__sinf(ang);
            } else {
                r_cs[nb] = 1.0f;
                r_sn[nb] = 0.0f;
            }
        }
    }
    #pragma unroll
    for (int hg = 0; hg < NH_BLK; ++hg) {
        float inv0 = 1.0f / fmaxf(s_l[hg][group_id], 1e-20f);
        float inv1 = 1.0f / fmaxf(s_l[hg][group_id + 8], 1e-20f);
        half* oh0 = out + ((size_t)mr * n_heads + h0 + hg * 16 + group_id) * 512 + col_w;
        half* oh1 = out + ((size_t)mr * n_heads + h0 + hg * 16 + group_id + 8) * 512 + col_w;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int c0 = nb * 8 + tid * 2;
            float v0 = o0[hg][nb] * inv0;
            float v1 = o1[hg][nb] * inv0;
            float v2 = o2[hg][nb] * inv1;
            float v3 = o3[hg][nb] * inv1;
            if (in_rope) {
                float cs = r_cs[nb], sn = r_sn[nb];
                float r0 = v0 * cs - v1 * sn, r1 = v0 * sn + v1 * cs;
                float r2 = v2 * cs - v3 * sn, r3 = v2 * sn + v3 * cs;
                v0 = r0; v1 = r1; v2 = r2; v3 = r3;
            }
            oh0[c0] = __float2half(v0);
            oh0[c0 + 1] = __float2half(v1);
            oh1[c0] = __float2half(v2);
            oh1[c0 + 1] = __float2half(v3);
        }
    }
}

__global__ __launch_bounds__(256)
void mqa_flash_mma16_sparse_splitkv_f16_k(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ comp_kv,
    const int* __restrict__ topk_idx,
    const float* __restrict__ attn_sink,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int n_heads,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int topk,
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

    int raw_tiles = (raw_len + 15) >> 4;
    int comp_tiles = (comp_kv && topk_idx && topk > 0) ? ((topk + 15) >> 4) : 0;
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
    __shared__ int s_idx[16];

    const uint4* q_u4 = reinterpret_cast<const uint4*>(q + ((size_t)mr * n_heads + h0) * 512);
    uint4* sq_u4 = reinterpret_cast<uint4*>(&s_q[0][0]);
    for (int i = t; i < 1024; i += 256) sq_u4[i] = __ldg(q_u4 + i);
    if (t < 16) {
        s_m[t] = (sp == 0 && attn_sink) ? attn_sink[h0 + t] : -1e30f;
        s_l[t] = (sp == 0 && attn_sink) ? 1.0f : 0.0f;
    }
    __syncthreads();

    float o0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int* row_idx = topk_idx ? (topk_idx + (size_t)mr * topk) : nullptr;
    for (int ti = t_beg; ti < t_end; ++ti) {
        uint32_t vm = 0u;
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
                    int rp = (p0 + r) % raw_ring;
                    reinterpret_cast<uint4*>(s_kv[r])[c8] = __ldg(reinterpret_cast<const uint4*>(k_cache + (size_t)rp * 512) + c8);
                } else {
                    reinterpret_cast<uint4*>(s_kv[r])[c8] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            vm = (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u);
            __syncthreads();
        } else {
            int j0 = (ti - raw_tiles) * 16;
            if (t < 16) {
                int j = j0 + t;
                s_idx[t] = (j < topk) ? row_idx[j] : -1;
            }
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (s_idx[r] >= 0) vm |= (1u << r);
            }
            if (vm == 0u) continue;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = t + k * 256;
                int r = i >> 6;
                int c8 = i & 63;
                int ci = s_idx[r];
                reinterpret_cast<uint4*>(s_kv[r])[c8] = (ci >= 0)
                    ? __ldg(reinterpret_cast<const uint4*>(comp_kv + (size_t)ci * 512) + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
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
            dsa_mma_m16n8k16_f32(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01);
            dsa_mma_m16n8k16_f32(s10, s11, s12, s13, a0, a1, a2, a3, b10, b11);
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
        bool ok = (vm >> c) & 1u;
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
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vb0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vb1);
            dsa_mma_m16n8k16_f32(o0[nb], o1[nb], o2[nb], o3[nb], pa0, pa1, pa2, pa3, b0, b1);
        }
        __syncthreads();
    }

    int col_w = warp * 64;
    size_t base0 = (((size_t)mr * n_heads + h0 + group_id) * n_splits + sp) * 512 + col_w;
    size_t base1 = (((size_t)mr * n_heads + h0 + group_id + 8) * n_splits + sp) * 512 + col_w;
    float* po0 = partial_o + base0;
    float* po1 = partial_o + base1;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int c0 = nb * 8 + tid * 2;
        po0[c0] = o0[nb];
        po0[c0 + 1] = o1[nb];
        po1[c0] = o2[nb];
        po1[c0 + 1] = o3[nb];
    }
    if (t < 16) {
        size_t ml_idx = (((size_t)mr * n_heads + h0 + t) * n_splits + sp) * 2;
        partial_ml[ml_idx] = s_m[t];
        partial_ml[ml_idx + 1] = s_l[t];
    }
}

__global__ void dsa_splitkv_reduce_f16_k(
    const float* __restrict__ partial_o,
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
        float w = (l > 0.0f) ? exp2f((m - g_m) * 1.44269504f) : 0.0f;
        g_l += l * w;
        const float* po = partial_o + o_base + (size_t)sp * 512;
        a0 += po[t * 2] * w;
        a1 += po[t * 2 + 1] * w;
    }
    float inv = 1.0f / fmaxf(g_l, 1e-20f);
    float ox = a0 * inv, oy = a1 * inv;
    int rope_off2 = (512 - rope_dim) >> 1;
    if (rope_dim > 0 && t >= rope_off2) {
        int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
        float ang = dsa_yarn_angle(start_pos + mr, t - rope_off2, rope_dim, rope_theta, rope_orig);
        float cs = __cosf(ang), sn = -__sinf(ang);
        float rx = ox * cs - oy * sn, ry = ox * sn + oy * cs;
        ox = rx; oy = ry;
    }
    half2* oh2 = reinterpret_cast<half2*>(out + ((size_t)mr * n_heads + h) * 512);
    oh2[t] = __float22half2_rn(make_float2(ox, oy));
}

extern "C" {

void rad_cuda_idx_weights_proj_f16(
    const half* x,
    const half* w,
    float* out,
    int M,
    int H,
    int D,
    cudaStream_t stream
) {
    dim3 grid(H, (M + 3) / 4);
    idx_weights_proj_f16_k<<<grid, 256, 0, stream>>>(x, w, out, M, H, D);
}

void rad_cuda_idx_gather_comp_new_f16(
    const half* comp_kv,
    half* out_tmp,
    int c_start,
    int n_new,
    const int* d_start_pos,
    int m_tokens,
    int comp_ratio,
    int comp_cap,
    cudaStream_t stream
) {
    if (n_new <= 0) return;
    dim3 grid(1, n_new);
    idx_gather_comp_new_f16_k<<<grid, 64, 0, stream>>>(
        comp_kv, out_tmp, c_start, n_new, d_start_pos, m_tokens, comp_ratio, comp_cap
    );
}

void rad_cuda_idx_k_norm_rope_scatter_f16(
    const half* k_in,
    const __nv_bfloat16* norm_w,
    half* k_cache,
    int c_start,
    int n_new,
    const int* d_start_pos,
    int m_tokens,
    int comp_ratio,
    int comp_cap,
    int rope_dim,
    float theta,
    int orig_len,
    float eps,
    cudaStream_t stream
) {
    if (n_new <= 0) return;
    idx_k_norm_rope_scatter_f16_k<<<n_new, 128, 0, stream>>>(
        k_in, norm_w, k_cache, c_start, n_new, d_start_pos, m_tokens, comp_ratio, comp_cap, rope_dim, theta, orig_len, eps
    );
}

void rad_cuda_idx_score_topk512_range_f16(
    const half* q_idx,
    const half* k_cache,
    const float* w_idx,
    float* scores_scratch,
    int* topk_out,
    int* cand_blks,
    int cand_mode,
    int cand_topk,
    int row_begin,
    int row_count,
    int start_pos,
    const int* d_start_pos,
    int max_ctx,
    int comp_ratio,
    int n_comp_grid,
    int score_stride,
    int topk,
    cudaStream_t stream
) {
    if (row_count <= 0) return;
    int row_blk = 128;
    uint16_t* scores_u16 = reinterpret_cast<uint16_t*>(scores_scratch);
    if (cand_mode == 2 && cand_blks != nullptr && cand_topk > 0) {
        int total_tiles = (cand_topk * 8) >> 6;
        int tpc = 8;
        int n_ctas_x = (total_tiles + tpc - 1) / tpc;
        for (int off = 0; off < row_count; off += row_blk) {
            int nr = row_count - off;
            if (nr > row_blk) nr = row_blk;
            int r0 = row_begin + off;
            dim3 sgrid(n_ctas_x, nr);
            idx_score_cand_fp8_k<<<sgrid, 256, 0, stream>>>(
                q_idx, k_cache, w_idx, cand_blks, scores_u16, r0, nr, start_pos, d_start_pos, max_ctx, comp_ratio, cand_topk, tpc
            );
            idx_topk512_cand_k<<<nr, 256, 0, stream>>>(
                scores_u16, cand_blks, topk_out, r0, start_pos, d_start_pos, max_ctx, comp_ratio, cand_topk, topk
            );
        }
        return;
    }
    int c_blks = (n_comp_grid + 63) / 64;
    if (c_blks < 1) c_blks = 1;
    int rows_per_cta = (c_blks >= 96) ? 128 : ((c_blks >= 24) ? 32 : 8);
    int use_fp8 = (row_count >= 32);
    for (int off = 0; off < row_count; off += row_blk) {
        int nr = row_count - off;
        if (nr > row_blk) nr = row_blk;
        int r0 = row_begin + off;
        int rpc = (nr < rows_per_cta) ? nr : rows_per_cta;
        dim3 sgrid(c_blks, (nr + rpc - 1) / rpc);
        if (use_fp8) {
            idx_score_mma_fp8_k<<<sgrid, 256, 0, stream>>>(
                q_idx, k_cache, w_idx, scores_u16, r0, nr, rpc, start_pos, d_start_pos, max_ctx, comp_ratio, score_stride
            );
        } else {
            idx_score_mma_f16_k<<<sgrid, 256, 0, stream>>>(
                q_idx, k_cache, w_idx, scores_u16, r0, nr, rpc, start_pos, d_start_pos, max_ctx, comp_ratio, score_stride
            );
        }
        idx_topk512_k<<<nr, 256, 0, stream>>>(
            scores_u16, topk_out, r0, start_pos, d_start_pos, max_ctx, comp_ratio, score_stride, topk
        );
        if (cand_mode == 1 && cand_blks != nullptr && cand_topk > 0) {
            idx_cand_pool_topk2048_k<<<nr, 256, 0, stream>>>(
                scores_u16, cand_blks, r0, start_pos, d_start_pos, max_ctx, comp_ratio, score_stride, cand_topk
            );
        }
    }
}

void rad_cuda_idx_score_topk512_f16(
    const half* q_idx,
    const half* k_cache,
    const float* w_idx,
    float* scores_scratch,
    int* topk_out,
    int M,
    int start_pos,
    const int* d_start_pos,
    int max_ctx,
    int comp_ratio,
    int n_comp_grid,
    int score_stride,
    int topk,
    cudaStream_t stream
) {
    rad_cuda_idx_score_topk512_range_f16(
        q_idx, k_cache, w_idx, scores_scratch, topk_out, nullptr, 0, 0, 0, M,
        start_pos, d_start_pos, max_ctx, comp_ratio, n_comp_grid, score_stride, topk, stream
    );
}

void rad_cuda_mqa_attn_sink_sparse_f16(
    const half* q,
    const half* k_cache,
    const half* comp_kv,
    const int* topk_idx,
    const float* attn_sink,
    half* out,
    float* split_scratch,
    int M,
    int n_heads,
    int start_pos,
    const int* d_start_pos,
    int max_ctx,
    int raw_ring,
    int sliding_window,
    int topk,
    float scale,
    int rope_dim,
    float rope_theta,
    int rope_orig,
    cudaStream_t stream
) {
    int base_ctas = (n_heads / 16) * M;
    if (split_scratch && M <= 16 && base_ctas < 48) {
        int n_splits = (48 + base_ctas - 1) / base_ctas;
        if (n_splits > 8) n_splits = 8;
        if (n_splits > 1) {
            size_t o_elems = (size_t)M * n_heads * n_splits * 512;
            float* partial_ml = split_scratch + o_elems;
            mqa_flash_mma16_sparse_splitkv_f16_k<<<dim3(n_heads / 16, M, n_splits), 256, 0, stream>>>(
                q, k_cache, comp_kv, topk_idx, attn_sink, split_scratch, partial_ml,
                n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, topk, scale, n_splits
            );
            dsa_splitkv_reduce_f16_k<<<dim3(n_heads, M), 256, 0, stream>>>(
                split_scratch, partial_ml, out, n_heads, n_splits, start_pos, d_start_pos, rope_dim, rope_theta, rope_orig
            );
            return;
        }
    }
    if ((n_heads % 32) == 0) {
        mqa_flash_mma_sparse_f16_k<2><<<dim3(n_heads / 32, M), 256, 0, stream>>>(
            q, k_cache, comp_kv, topk_idx, attn_sink, out, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, topk, scale, rope_dim, rope_theta, rope_orig
        );
        return;
    }
    mqa_flash_mma_sparse_f16_k<1><<<dim3(n_heads / 16, M), 256, 0, stream>>>(
        q, k_cache, comp_kv, topk_idx, attn_sink, out, n_heads, start_pos, d_start_pos, max_ctx, raw_ring, sliding_window, topk, scale, rope_dim, rope_theta, rope_orig
    );
}

}

__global__ void kv_norm_rope_scatter_f16_k(
    const half* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ k_cache,
    int start_pos_val,
    const int* __restrict__ d_start_pos,
    int max_ctx,
    int head_dim,
    int rope_dim,
    float theta,
    int orig_len,
    float eps
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    const half* xr = kv_in + (size_t)mr * head_dim;
    int d2 = head_dim >> 1;
    const half2* x2 = reinterpret_cast<const half2*>(xr);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(norm_w);
    float ss = 0.0f;
    for (int i = t; i < d2; i += blockDim.x) {
        float2 v = __half22float2(x2[i]);
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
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
        if (lane == 0) sm[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = sm[0];
    int start_pos = d_start_pos ? *d_start_pos : start_pos_val;
    int pos = start_pos + mr;
    int slot = pos % max_ctx;
    half2* dst2 = reinterpret_cast<half2*>(k_cache + (size_t)slot * head_dim);
    int rope_off2 = (head_dim - rope_dim) >> 1;
    for (int i = t; i < d2; i += blockDim.x) {
        float2 xv = __half22float2(x2[i]);
        float2 wv = __bfloat1622float2(__ldg(w2 + i));
        float a = xv.x * inv * wv.x;
        float b = xv.y * inv * wv.y;
        if (i >= rope_off2) {
            int ri = i - rope_off2;
            float freq = exp2f(-((float)(2 * ri) / (float)rope_dim) * log2f(theta));
            if (orig_len > 0) {
                float orig_ctx = (float)orig_len;
                float inv_2logt = 0.5f / logf(theta);
                float low = fmaxf(floorf((float)rope_dim * logf(orig_ctx / (32.0f * 6.2831853f)) * inv_2logt), 0.0f);
                float high = fminf(ceilf((float)rope_dim * logf(orig_ctx / 6.2831853f) * inv_2logt), (float)(rope_dim - 1));
                float ramp = fminf(fmaxf(((float)ri - low) / fmaxf(high - low, 0.001f), 0.0f), 1.0f);
                freq = (freq / 16.0f) * ramp + freq * (1.0f - ramp);
            }
            float sn, cs;
            sincosf((float)pos * freq, &sn, &cs);
            float ra = a * cs - b * sn;
            float rb = a * sn + b * cs;
            a = ra;
            b = rb;
        }
        dst2[i] = __float22half2_rn(make_float2(a, b));
    }
}

extern "C" void rad_cuda_kv_norm_rope_scatter_f16(
    const half* kv_in,
    const __nv_bfloat16* norm_w,
    half* k_cache,
    int M,
    int start_pos,
    const int* d_start_pos,
    int max_ctx,
    int head_dim,
    int rope_dim,
    float theta,
    int orig_len,
    float eps,
    cudaStream_t stream
) {
    kv_norm_rope_scatter_f16_k<<<M, 256, 0, stream>>>(
        kv_in, norm_w, k_cache, start_pos, d_start_pos, max_ctx, head_dim, rope_dim, theta, orig_len, eps
    );
}

__global__ void rope_yarn_multi_f16_k(
    half* __restrict__ q,
    half* __restrict__ k,
    int M,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    const int* __restrict__ d_pos,
    float theta,
    int orig_len,
    float sign
) {
    int warp = threadIdx.x >> 5;
    int i = threadIdx.x & 31;
    int mr = blockIdx.x;
    int half_r = rope_dim >> 1;
    if (mr >= M || i >= half_r) return;
    int pos = d_pos[mr];
    float freq = exp2f(-((float)(2 * i) / (float)rope_dim) * log2f(theta));
    if (orig_len > 0) {
        float orig_ctx = (float)orig_len;
        float inv_2logt = 0.5f / logf(theta);
        float low = fmaxf(floorf((float)rope_dim * logf(orig_ctx / (32.0f * 6.2831853f)) * inv_2logt), 0.0f);
        float high = fminf(ceilf((float)rope_dim * logf(orig_ctx / 6.2831853f) * inv_2logt), (float)(rope_dim - 1));
        float ramp = fminf(fmaxf(((float)i - low) / fmaxf(high - low, 0.001f), 0.0f), 1.0f);
        freq = (freq / 16.0f) * ramp + freq * (1.0f - ramp);
    }
    float ang = (float)pos * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    sn *= sign;
    int rope_off = head_dim - rope_dim;
    for (int h = warp; h < n_q_heads; h += 8) {
        half2* p2 = reinterpret_cast<half2*>(q + ((size_t)mr * n_q_heads + h) * head_dim + rope_off);
        float2 xv = __half22float2(p2[i]);
        p2[i] = __float22half2_rn(make_float2(xv.x * cs - xv.y * sn, xv.x * sn + xv.y * cs));
    }
    if (warp < n_kv_heads) {
        half2* p2 = reinterpret_cast<half2*>(k + ((size_t)mr * n_kv_heads + warp) * head_dim + rope_off);
        float2 xv = __half22float2(p2[i]);
        p2[i] = __float22half2_rn(make_float2(xv.x * cs - xv.y * sn, xv.x * sn + xv.y * cs));
    }
}

__global__ void kv_scatter_multi_f16_k(
    const half* __restrict__ k_in,
    half* __restrict__ k_cache,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos,
    int slot_ctx,
    int raw_ring,
    int head_dim
) {
    int mr = blockIdx.y;
    int d8 = head_dim >> 3;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d8) return;
    int base = d_slot_base[mr];
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    int slot = raw_base + (d_pos[mr] % raw_ring);
    const uint4* src = reinterpret_cast<const uint4*>(k_in + (size_t)mr * head_dim);
    uint4* dst = reinterpret_cast<uint4*>(k_cache + (size_t)slot * head_dim);
    dst[i] = src[i];
}

__global__ void kv_norm_rope_scatter_multi_f16_k(
    const half* __restrict__ kv_in,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ k_cache,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos,
    int slot_ctx,
    int raw_ring,
    int head_dim,
    int rope_dim,
    float theta,
    int orig_len,
    float eps
) {
    int mr = blockIdx.x;
    int t = threadIdx.x;
    int d2 = head_dim >> 1;
    const half2* x2 = reinterpret_cast<const half2*>(kv_in + (size_t)mr * head_dim);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(norm_w);
    float ss = 0.0f;
    for (int i = t; i < d2; i += blockDim.x) {
        float2 v = __half22float2(x2[i]);
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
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
        if (lane == 0) sm[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = sm[0];
    int pos = d_pos[mr];
    int base = d_slot_base[mr];
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    int slot = raw_base + (pos % raw_ring);
    half2* dst2 = reinterpret_cast<half2*>(k_cache + (size_t)slot * head_dim);
    int rope_off2 = (head_dim - rope_dim) >> 1;
    for (int i = t; i < d2; i += blockDim.x) {
        float2 xv = __half22float2(x2[i]);
        float2 wv = __bfloat1622float2(__ldg(w2 + i));
        float a = xv.x * inv * wv.x;
        float b = xv.y * inv * wv.y;
        if (i >= rope_off2) {
            int ri = i - rope_off2;
            float freq = exp2f(-((float)(2 * ri) / (float)rope_dim) * log2f(theta));
            if (orig_len > 0) {
                float orig_ctx = (float)orig_len;
                float inv_2logt = 0.5f / logf(theta);
                float low = fmaxf(floorf((float)rope_dim * logf(orig_ctx / (32.0f * 6.2831853f)) * inv_2logt), 0.0f);
                float high = fminf(ceilf((float)rope_dim * logf(orig_ctx / 6.2831853f) * inv_2logt), (float)(rope_dim - 1));
                float ramp = fminf(fmaxf(((float)ri - low) / fmaxf(high - low, 0.001f), 0.0f), 1.0f);
                freq = (freq / 16.0f) * ramp + freq * (1.0f - ramp);
            }
            float sn, cs;
            sincosf((float)pos * freq, &sn, &cs);
            float ra = a * cs - b * sn;
            float rb = a * sn + b * cs;
            a = ra;
            b = rb;
        }
        dst2[i] = __float22half2_rn(make_float2(a, b));
    }
}

__global__ void csa2_compress_pair_multi_f16_k(
    const half* __restrict__ raw_kv,
    const half* __restrict__ raw_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    half* __restrict__ comp_out,
    const int* __restrict__ d_slot_base,
    const int* __restrict__ d_pos,
    int slot_ctx,
    int raw_ring,
    int head_dim,
    int rope_dim,
    float theta,
    int orig_len,
    float eps
) {
    int mr = blockIdx.x;
    int pos = d_pos[mr];
    if ((pos & 1) == 0) return;
    int c_local = pos >> 1;
    int base = d_slot_base[mr];
    int c_global = (base >> 1) + c_local;
    int raw_base = (raw_ring == slot_ctx) ? base : ((base / slot_ctx) * raw_ring);
    int r0 = raw_base + ((2 * c_local) % raw_ring);
    int r1 = raw_base + ((2 * c_local + 1) % raw_ring);
    int t = threadIdx.x;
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
            float orig_ctx = (float)orig_len;
            float inv_2logt = 0.5f / logf(theta);
            float low = fmaxf(floorf((float)rope_dim * logf(orig_ctx / (32.0f * 6.2831853f)) * inv_2logt), 0.0f);
            float high = fminf(ceilf((float)rope_dim * logf(orig_ctx / 6.2831853f) * inv_2logt), (float)(rope_dim - 1));
            float ramp = fminf(fmaxf(((float)t - low) / fmaxf(high - low, 0.001f), 0.0f), 1.0f);
            freq = (freq / 16.0f) * ramp + freq * (1.0f - ramp);
        }
        float ang = (float)(2 * c_local) * freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float x0 = s_v[rope_off + 2 * t];
        float x1 = s_v[rope_off + 2 * t + 1];
        s_v[rope_off + 2 * t] = x0 * cs - x1 * sn;
        s_v[rope_off + 2 * t + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    half* dst = comp_out + (size_t)c_global * head_dim;
    for (int i = t; i < head_dim; i += blockDim.x) {
        dst[i] = __float2half(s_v[i]);
    }
}

extern "C" void rad_cuda_rope_yarn_multi_f16(
    half* q, half* k, int M, int n_q_heads, int n_kv_heads, int head_dim, int rope_dim,
    const int* d_pos, float theta, int orig_len, float sign, cudaStream_t stream
) {
    rope_yarn_multi_f16_k<<<M, 256, 0, stream>>>(
        q, k, M, n_q_heads, n_kv_heads, head_dim, rope_dim, d_pos, theta, orig_len, sign
    );
}

extern "C" void rad_cuda_kv_scatter_multi_f16(
    const half* k_in, half* k_cache, int M, const int* d_slot_base, const int* d_pos,
    int slot_ctx, int raw_ring, int head_dim, cudaStream_t stream
) {
    int d8 = head_dim >> 3;
    int threads = (d8 < 64) ? 32 : ((d8 < 128) ? 64 : 128);
    dim3 grid((d8 + threads - 1) / threads, M);
    kv_scatter_multi_f16_k<<<grid, threads, 0, stream>>>(k_in, k_cache, d_slot_base, d_pos, slot_ctx, raw_ring, head_dim);
}

extern "C" void rad_cuda_kv_norm_rope_scatter_multi_f16(
    const half* kv_in, const __nv_bfloat16* norm_w, half* k_cache,
    int M, const int* d_slot_base, const int* d_pos, int slot_ctx, int raw_ring, int head_dim, int rope_dim,
    float theta, int orig_len, float eps, cudaStream_t stream
) {
    kv_norm_rope_scatter_multi_f16_k<<<M, 256, 0, stream>>>(
        kv_in, norm_w, k_cache, d_slot_base, d_pos, slot_ctx, raw_ring, head_dim, rope_dim, theta, orig_len, eps
    );
}

extern "C" void rad_cuda_csa2_compress_pair_multi_f16(
    const half* raw_kv, const half* raw_gate, const __nv_bfloat16* norm_w, half* comp_out,
    int M, const int* d_slot_base, const int* d_pos, int slot_ctx, int raw_ring, int head_dim, int rope_dim,
    float theta, int orig_len, float eps, cudaStream_t stream
) {
    csa2_compress_pair_multi_f16_k<<<M, 256, 0, stream>>>(
        raw_kv, raw_gate, norm_w, comp_out, d_slot_base, d_pos, slot_ctx, raw_ring, head_dim, rope_dim, theta, orig_len, eps
    );
}

__global__ void gather_rows_f16_k(
    const half* __restrict__ src,
    half* __restrict__ dst,
    const int* __restrict__ d_idx,
    int dim
) {
    int r = blockIdx.y;
    int d8 = dim >> 3;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d8) return;
    int src_row = d_idx[r];
    const uint4* sp = reinterpret_cast<const uint4*>(src + (size_t)src_row * dim);
    uint4* dp = reinterpret_cast<uint4*>(dst + (size_t)r * dim);
    dp[i] = sp[i];
}

extern "C" void rad_cuda_gather_rows_f16(
    const half* src, half* dst, const int* d_idx, int n_rows, int dim, cudaStream_t stream
) {
    int d8 = dim >> 3;
    dim3 grid((d8 + 255) / 256, n_rows);
    gather_rows_f16_k<<<grid, 256, 0, stream>>>(src, dst, d_idx, dim);
}

__global__ __launch_bounds__(256)
void markov_argmax_multi_stage1_f16_k(
    const half* __restrict__ logits,
    const half* __restrict__ markov_head,
    const __nv_bfloat16* __restrict__ markov_embed,
    const int* __restrict__ d_prev_toks,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    int n_users,
    int blk,
    int step_j,
    int vocab_local,
    int rank,
    int n_blks
) {
    int u0 = blockIdx.y * 8;
    int nu = n_users - u0;
    if (nu > 8) nu = 8;
    int tid = threadIdx.x;
    __shared__ alignas(16) float s_emb[8][256];
    for (int k = 0; k < nu; ++k) {
        int prev_tok = d_prev_toks[u0 + k];
        for (int i = tid; i < rank; i += 256) {
            s_emb[k][i] = __bfloat162float(markov_embed[(size_t)prev_tok * rank + i]);
        }
    }
    __syncthreads();
    float best_v[8];
    int best_i[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { best_v[k] = -1e30f; best_i[k] = 0; }
    if ((rank & 7) == 0) {
        int sub_id = tid >> 3;
        int lane8 = tid & 7;
        int r8 = rank >> 3;
        for (int v = blockIdx.x * 32 + sub_id; v < vocab_local; v += gridDim.x * 32) {
            const uint4* mh8 = reinterpret_cast<const uint4*>(markov_head + (size_t)v * rank);
            float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int i8 = lane8; i8 < r8; i8 += 8) {
                uint4 wq = __ldg(mh8 + i8);
                float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&wq.x));
                float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&wq.y));
                float2 w45 = __half22float2(*reinterpret_cast<const half2*>(&wq.z));
                float2 w67 = __half22float2(*reinterpret_cast<const half2*>(&wq.w));
                for (int k = 0; k < nu; ++k) {
                    const float4* e4 = reinterpret_cast<const float4*>(s_emb[k]);
                    float4 e0 = e4[i8 * 2];
                    float4 e1 = e4[i8 * 2 + 1];
                    dot[k] = fmaf(w01.x, e0.x, fmaf(w01.y, e0.y, fmaf(w23.x, e0.z, fmaf(w23.y, e0.w, dot[k]))));
                    dot[k] = fmaf(w45.x, e1.x, fmaf(w45.y, e1.y, fmaf(w67.x, e1.z, fmaf(w67.y, e1.w, dot[k]))));
                }
            }
            for (int k = 0; k < nu; ++k) {
                float d = dot[k];
                d += __shfl_xor_sync(0xFFFFFFFFu, d, 4);
                d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
                d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
                if (lane8 == 0) {
                    const half* lr = logits + ((size_t)(u0 + k) * blk + step_j) * vocab_local;
                    float val = __half2float(__ldg(lr + v)) + d;
                    if (val > best_v[k] || (val == best_v[k] && v < best_i[k])) { best_v[k] = val; best_i[k] = v; }
                }
            }
        }
    } else {
        int r2 = rank >> 1;
        for (int v = blockIdx.x * 256 + tid; v < vocab_local; v += gridDim.x * 256) {
            const half2* mh2 = reinterpret_cast<const half2*>(markov_head + (size_t)v * rank);
            float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = 0; i < r2; ++i) {
                float2 wv = __half22float2(__ldg(mh2 + i));
                for (int k = 0; k < nu; ++k) {
                    dot[k] = fmaf(wv.x, s_emb[k][2 * i], fmaf(wv.y, s_emb[k][2 * i + 1], dot[k]));
                }
            }
            for (int k = 0; k < nu; ++k) {
                const half* lr = logits + ((size_t)(u0 + k) * blk + step_j) * vocab_local;
                float val = __half2float(__ldg(lr + v)) + dot[k];
                if (val > best_v[k] || (val == best_v[k] && v < best_i[k])) { best_v[k] = val; best_i[k] = v; }
            }
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int k = 0; k < nu; ++k) {
        float bv = best_v[k];
        int bi = best_i[k];
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float gm = (lane < 8) ? sv[lane] : -1e30f;
            int gi = (lane < 8) ? si[lane] : 0;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
                if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
            }
            if (lane == 0) {
                blk_vals[(size_t)(u0 + k) * n_blks + blockIdx.x] = gm;
                blk_ids[(size_t)(u0 + k) * n_blks + blockIdx.x] = gi;
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void markov_argmax_multi_stage2_k(
    const float* __restrict__ blk_vals,
    const int* __restrict__ blk_ids,
    float* __restrict__ out_vals,
    int* __restrict__ out_ids,
    int n_blks
) {
    int u = blockIdx.x;
    int tid = threadIdx.x;
    float bv = (tid < n_blks) ? blk_vals[(size_t)u * n_blks + tid] : -1e30f;
    int bi = (tid < n_blks) ? blk_ids[(size_t)u * n_blks + tid] : 0;
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m); int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        float gm = (lane < 8) ? sv[lane] : -1e30f; int gi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int m = 4; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, m); int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
            if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
        }
        if (lane == 0) { out_vals[u] = gm; out_ids[u] = gi; }
    }
}

__global__ __launch_bounds__(256)
void markov_argmax_multi_i8_stage1_f16_k(
    const half* __restrict__ logits,
    const int8_t* __restrict__ markov_head_i8,
    const half* __restrict__ markov_scale,
    const __nv_bfloat16* __restrict__ markov_embed,
    const int* __restrict__ d_prev_toks,
    float* __restrict__ blk_vals,
    int* __restrict__ blk_ids,
    int n_users,
    int blk,
    int step_j,
    int vocab_local,
    int rank,
    int n_blks
) {
    int u0 = blockIdx.y * 8;
    int nu = n_users - u0;
    if (nu > 8) nu = 8;
    int tid = threadIdx.x;
    __shared__ alignas(16) float s_emb[8][256];
    for (int k = 0; k < nu; ++k) {
        int prev_tok = d_prev_toks[u0 + k];
        for (int i = tid; i < rank; i += 256) {
            s_emb[k][i] = __bfloat162float(markov_embed[(size_t)prev_tok * rank + i]);
        }
    }
    __syncthreads();
    float best_v[8];
    int best_i[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) { best_v[k] = -1e30f; best_i[k] = 0; }
    int sub_id = tid >> 3;
    int lane8 = tid & 7;
    int r8 = rank >> 3;
    for (int v = blockIdx.x * 32 + sub_id; v < vocab_local; v += gridDim.x * 32) {
        const uint2* mh8 = reinterpret_cast<const uint2*>(markov_head_i8 + (size_t)v * rank);
        float dot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int i8 = lane8; i8 < r8; i8 += 8) {
            uint2 wq = __ldg(mh8 + i8);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wq);
            for (int k = 0; k < nu; ++k) {
                const float4* e4 = reinterpret_cast<const float4*>(s_emb[k]);
                float4 e0 = e4[i8 * 2];
                float4 e1 = e4[i8 * 2 + 1];
                dot[k] = fmaf((float)wb[0], e0.x, fmaf((float)wb[1], e0.y, fmaf((float)wb[2], e0.z, fmaf((float)wb[3], e0.w, dot[k]))));
                dot[k] = fmaf((float)wb[4], e1.x, fmaf((float)wb[5], e1.y, fmaf((float)wb[6], e1.z, fmaf((float)wb[7], e1.w, dot[k]))));
            }
        }
        float sc = __half2float(__ldg(markov_scale + v));
        for (int k = 0; k < nu; ++k) {
            float d = dot[k];
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 4);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            if (lane8 == 0) {
                const half* lr = logits + ((size_t)(u0 + k) * blk + step_j) * vocab_local;
                float val = __half2float(__ldg(lr + v)) + d * sc;
                if (val > best_v[k] || (val == best_v[k] && v < best_i[k])) { best_v[k] = val; best_i[k] = v; }
            }
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int k = 0; k < nu; ++k) {
        float bv = best_v[k];
        int bi = best_i[k];
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float gm = (lane < 8) ? sv[lane] : -1e30f;
            int gi = (lane < 8) ? si[lane] : 0;
            #pragma unroll
            for (int m = 4; m > 0; m >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, gm, m);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, gi, m);
                if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
            }
            if (lane == 0) {
                blk_vals[(size_t)(u0 + k) * n_blks + blockIdx.x] = gm;
                blk_ids[(size_t)(u0 + k) * n_blks + blockIdx.x] = gi;
            }
        }
        __syncthreads();
    }
}

extern "C" void rad_cuda_markov_argmax_multi_f16(
    const half* logits, const half* markov_head, const __nv_bfloat16* markov_embed,
    const int* d_prev_toks, float* blk_vals, int* blk_ids, float* out_vals, int* out_ids,
    int n_users, int blk, int step_j, int vocab_local, int rank, cudaStream_t stream
) {
    int n_blks = (vocab_local + 255) / 256;
    if (n_blks > 256) n_blks = 256;
    if (n_blks < 1) n_blks = 1;
    int u_blks = (n_users + 7) / 8;
    markov_argmax_multi_stage1_f16_k<<<dim3(n_blks, u_blks), 256, 0, stream>>>(logits, markov_head, markov_embed, d_prev_toks, blk_vals, blk_ids, n_users, blk, step_j, vocab_local, rank, n_blks);
    markov_argmax_multi_stage2_k<<<n_users, 256, 0, stream>>>(blk_vals, blk_ids, out_vals, out_ids, n_blks);
}

extern "C" void rad_cuda_markov_argmax_multi_i8_f16(
    const half* logits, const int8_t* markov_head_i8, const half* markov_scale, const __nv_bfloat16* markov_embed,
    const int* d_prev_toks, float* blk_vals, int* blk_ids, float* out_vals, int* out_ids,
    int n_users, int blk, int step_j, int vocab_local, int rank, cudaStream_t stream
) {
    int n_blks = (vocab_local + 255) / 256;
    if (n_blks > 256) n_blks = 256;
    if (n_blks < 1) n_blks = 1;
    int u_blks = (n_users + 7) / 8;
    markov_argmax_multi_i8_stage1_f16_k<<<dim3(n_blks, u_blks), 256, 0, stream>>>(logits, markov_head_i8, markov_scale, markov_embed, d_prev_toks, blk_vals, blk_ids, n_users, blk, step_j, vocab_local, rank, n_blks);
    markov_argmax_multi_stage2_k<<<n_users, 256, 0, stream>>>(blk_vals, blk_ids, out_vals, out_ids, n_blks);
}
