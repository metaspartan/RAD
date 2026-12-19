#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

struct q8_1_blk_qm {
    float d;
    int s;
    int8_t q[32];
};

static __device__ __forceinline__ size_t qm_q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
}

static __device__ __forceinline__ float qm_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float qm_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

static __device__ __forceinline__ int qm_warp_isum(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float qm_block_sum256(float v, float* sm) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    v = qm_warp_sum(v);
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

static __device__ __forceinline__ float qm_dot_q4_soa_q8_1(uint4 q4, float dw, const q8_1_blk_qm& xb) {
    const int32_t* xq = reinterpret_cast<const int32_t*>(xb.q);
    int32_t s0 = 0, s1 = 0;
    s0 = __dp4a((int32_t)(q4.x & 0x0F0F0F0Fu), xq[0], s0);
    s1 = __dp4a((int32_t)(q4.y & 0x0F0F0F0Fu), xq[1], s1);
    s0 = __dp4a((int32_t)(q4.z & 0x0F0F0F0Fu), xq[2], s0);
    s1 = __dp4a((int32_t)(q4.w & 0x0F0F0F0Fu), xq[3], s1);
    s0 = __dp4a((int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), xq[4], s0);
    s1 = __dp4a((int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), xq[5], s1);
    s0 = __dp4a((int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), xq[6], s0);
    s1 = __dp4a((int32_t)((q4.w >> 4) & 0x0F0F0F0Fu), xq[7], s1);
    return dw * xb.d * (float)((s0 + s1) - 8 * xb.s);
}

static __device__ __forceinline__ void qm_store_q8_1_warp(q8_1_blk_qm* dst, float v, int lane) {
    float amax = qm_warp_max(fabsf(v));
    float d = amax / 127.0f;
    float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * inv_q);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    int qsum = qm_warp_isum(qi);
    dst->q[lane] = (int8_t)qi;
    if (lane == 0) {
        dst->d = d;
        dst->s = qsum;
    }
}

static __device__ __forceinline__ void qm_store_q8_1_quad(q8_1_blk_qm* dst, float4 v, int lane) {
    int sub = lane & 7;
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    float d = am / 127.0f;
    float inv_q = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv_q)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv_q)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv_q)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv_q)));
    int qs = q0 + q1 + q2 + q3;
    qs += __shfl_xor_sync(0xffffffffu, qs, 1);
    qs += __shfl_xor_sync(0xffffffffu, qs, 2);
    qs += __shfl_xor_sync(0xffffffffu, qs, 4);
    uint32_t pk = ((uint32_t)(uint8_t)(int8_t)q0)
        | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
        | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
        | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
    reinterpret_cast<uint32_t*>(dst->q)[sub] = pk;
    if (sub == 0) {
        dst->d = d;
        dst->s = qs;
    }
}

extern "C" __global__ void rad_llm_hc_init_k(
    const float* __restrict__ x_in, float* __restrict__ streams,
    int n_embd, int hc_mult, int b_cnt)
{
    int t = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= b_cnt || j >= n_embd) return;
    float v = x_in[(size_t)t * n_embd + j];
    size_t base = (size_t)t * (size_t)(hc_mult * n_embd);
    for (int m = 0; m < hc_mult; ++m) {
        streams[base + (size_t)m * n_embd + j] = v;
    }
}

extern "C" __global__ void rad_llm_hc_group_rmsnorm_k(
    const float* __restrict__ streams,
    const float* __restrict__ w_norm,
    float* __restrict__ norm_buf,
    int n_embd, int hc_mult, int b_cnt, float eps)
{
    int m = blockIdx.x;
    int t = blockIdx.y;
    if (m >= hc_mult || t >= b_cnt) return;
    int tid = threadIdx.x;
    size_t off = ((size_t)t * (size_t)hc_mult + (size_t)m) * (size_t)n_embd;
    const float* x = streams + off;
    const float* w = w_norm + (size_t)m * (size_t)n_embd;
    float* y = norm_buf + off;
    __shared__ float sm[8];
    float ss = 0.0f;
    if ((n_embd & 3) == 0 && n_embd <= 4096) {
        int n4 = n_embd >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y);
        float4 vr[4];
        for (int k = 0, i = tid; i < n4; ++k, i += 256) {
            float4 v = x4[i];
            vr[k] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)n_embd + eps);
        for (int k = 0, i = tid; i < n4; ++k, i += 256) {
            float4 v = vr[k], wv = w4[i];
            y4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        }
        return;
    }
    for (int i = tid; i < n_embd; i += 256) {
        float v = x[i];
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)n_embd + eps);
    for (int i = tid; i < n_embd; i += 256) {
        y[i] = x[i] * inv * w[i];
    }
}

extern "C" __global__ void rad_llm_hc_scale_silu_k(float* __restrict__ x, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] * scale;
        x[i] = v / (1.0f + expf(-v));
    }
}

extern "C" __global__ void rad_llm_hc_mean_collapse_k(
    const float* __restrict__ src, const float* __restrict__ gate, float* __restrict__ dst,
    int n_embd, int hc_mult, int b_cnt)
{
    int t = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= b_cnt || j >= n_embd) return;
    size_t base = (size_t)t * (size_t)(hc_mult * n_embd);
    float acc = 0.0f;
    if (gate != nullptr) {
        for (int m = 0; m < hc_mult; ++m) {
            size_t idx = base + (size_t)m * n_embd + j;
            float g = 1.0f / (1.0f + expf(-gate[idx]));
            acc = fmaf(src[idx], g, acc);
        }
    } else {
        for (int m = 0; m < hc_mult; ++m) {
            acc += src[base + (size_t)m * n_embd + j];
        }
    }
    dst[(size_t)t * n_embd + j] = acc / (float)hc_mult;
}

extern "C" __global__ void rad_llm_hc_group_rmsnorm_q8_k(
    const float* __restrict__ streams,
    const float* __restrict__ w_norm,
    float* __restrict__ norm_buf,
    q8_1_blk_qm* __restrict__ q8_out,
    int n_embd, int hc_mult, int b_cnt, float eps, int write_q8)
{
    int m = blockIdx.x;
    int t = blockIdx.y;
    if (m >= hc_mult || t >= b_cnt) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    size_t off = ((size_t)t * (size_t)hc_mult + (size_t)m) * (size_t)n_embd;
    const float* x = streams + off;
    const float* w = w_norm + (size_t)m * (size_t)n_embd;
    float* y = norm_buf + off;
    __shared__ float sm[8];
    float ss = 0.0f;
    if ((n_embd & 31) == 0 && n_embd <= 4096) {
        int n4 = n_embd >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y);
        float4 vr[4];
        for (int k = 0, i = tid; i < n4; ++k, i += 256) {
            float4 v = x4[i]; vr[k] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)n_embd + eps);
        q8_1_blk_qm* qb = write_q8 ? (q8_out + ((size_t)t * (size_t)hc_mult + (size_t)m) * (size_t)(n_embd >> 5)) : nullptr;
        for (int k = 0, i = tid; i < n4; ++k, i += 256) {
            float4 v = vr[k], wv = w4[i];
            float4 o = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
            y4[i] = o;
            if (qb != nullptr) qm_store_q8_1_quad(qb + (i >> 3), o, lane);
        }
        return;
    }
    for (int i = tid; i < n_embd; i += 256) { float v = x[i]; ss = fmaf(v, v, ss); }
    float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)n_embd + eps);
    q8_1_blk_qm* qb = write_q8 ? (q8_out + ((size_t)t * (size_t)hc_mult + (size_t)m) * (size_t)(n_embd >> 5)) : nullptr;
    for (int i = tid; i < n_embd; i += 256) {
        float v = x[i] * inv * w[i]; y[i] = v;
        if (qb != nullptr) qm_store_q8_1_warp(qb + (i >> 5), v, lane);
    }
}

extern "C" __global__ void rad_llm_hc_scale_silu_inject_q8_k(
    const float* __restrict__ low_in,
    float* __restrict__ low_out,
    float* __restrict__ inject_g,
    q8_1_blk_qm* __restrict__ q8_out,
    int low_stride, int low_rank, int hc_mult, int b_cnt, int write_q8)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    float inv_hc = 1.0f / (float)hc_mult;
    const float* inp = low_in + (size_t)t * (size_t)low_stride;
    float* outp = low_out + (size_t)t * (size_t)low_rank;
    q8_1_blk_qm* qb = write_q8 ? (q8_out + (size_t)t * (size_t)(low_rank >> 5)) : nullptr;
    for (int i = tid; i < low_rank; i += 256) {
        float v = inp[i] * inv_hc;
        v = v / (1.0f + expf(-v));
        outp[i] = v;
        if (qb != nullptr) {
            qm_store_q8_1_warp(qb + (i >> 5), v, lane);
        }
    }
    if (inject_g != nullptr && tid < hc_mult) {
        float d = inp[low_rank + tid] * inv_hc;
        inject_g[(size_t)t * (size_t)hc_mult + tid] = 2.0f / (1.0f + expf(-d));
    }
}

extern "C" __global__ void rad_llm_hc_mean_collapse_q8_f4_k(
    const float* __restrict__ src, const float* __restrict__ gate,
    float* __restrict__ dst, q8_1_blk_qm* __restrict__ q8_out,
    int n_embd, int b_cnt, int write_q8)
{
    int t = blockIdx.y;
    int n4 = n_embd >> 2;
    int j4 = blockIdx.x * 256 + threadIdx.x;
    if (t >= b_cnt || j4 >= n4) return;
    int lane = threadIdx.x & 31;
    size_t base4 = (size_t)t * (size_t)(4 * n4);
    const float4* s4 = reinterpret_cast<const float4*>(src) + base4;
    const float4* g4 = reinterpret_cast<const float4*>(gate) + base4;
    float4 a0 = s4[j4], b0 = g4[j4];
    float4 a1 = s4[n4 + j4], b1 = g4[n4 + j4];
    float4 a2 = s4[(size_t)n4 * 2u + j4], b2 = g4[(size_t)n4 * 2u + j4];
    float4 a3 = s4[(size_t)n4 * 3u + j4], b3 = g4[(size_t)n4 * 3u + j4];
    float4 v = make_float4(
        0.25f * (a0.x / (1.0f + __expf(-b0.x)) + a1.x / (1.0f + __expf(-b1.x)) + a2.x / (1.0f + __expf(-b2.x)) + a3.x / (1.0f + __expf(-b3.x))),
        0.25f * (a0.y / (1.0f + __expf(-b0.y)) + a1.y / (1.0f + __expf(-b1.y)) + a2.y / (1.0f + __expf(-b2.y)) + a3.y / (1.0f + __expf(-b3.y))),
        0.25f * (a0.z / (1.0f + __expf(-b0.z)) + a1.z / (1.0f + __expf(-b1.z)) + a2.z / (1.0f + __expf(-b2.z)) + a3.z / (1.0f + __expf(-b3.z))),
        0.25f * (a0.w / (1.0f + __expf(-b0.w)) + a1.w / (1.0f + __expf(-b1.w)) + a2.w / (1.0f + __expf(-b2.w)) + a3.w / (1.0f + __expf(-b3.w))));
    reinterpret_cast<float4*>(dst + (size_t)t * n_embd)[j4] = v;
    if (write_q8 && q8_out != nullptr) qm_store_q8_1_quad(q8_out + (size_t)t * (size_t)(n_embd >> 5) + (j4 >> 3), v, lane);
}

extern "C" __global__ void rad_llm_hc_mean_collapse_q8_k(
    const float* __restrict__ src, const float* __restrict__ gate,
    float* __restrict__ dst, q8_1_blk_qm* __restrict__ q8_out,
    int n_embd, int hc_mult, int b_cnt, int write_q8)
{
    int t = blockIdx.y;
    int j = blockIdx.x * 256 + threadIdx.x;
    if (t >= b_cnt || j >= n_embd) return;
    int lane = threadIdx.x & 31;
    size_t base = (size_t)t * (size_t)(hc_mult * n_embd);
    float acc = 0.0f;
    if (gate != nullptr) {
        for (int m = 0; m < hc_mult; ++m) { size_t idx = base + (size_t)m * n_embd + j; acc = fmaf(src[idx], 1.0f / (1.0f + __expf(-gate[idx])), acc); }
    } else {
        for (int m = 0; m < hc_mult; ++m) acc += src[base + (size_t)m * n_embd + j];
    }
    float val = acc / (float)hc_mult;
    dst[(size_t)t * n_embd + j] = val;
    if (write_q8 && q8_out != nullptr) qm_store_q8_1_warp(q8_out + (size_t)t * (size_t)(n_embd >> 5) + (j >> 5), val, lane);
}

extern "C" __global__ void rad_llm_hc_inject_scalars_k(
    float* __restrict__ streams,
    const float* __restrict__ delta,
    const float* __restrict__ inject_g,
    int n_embd, int hc_mult, int b_cnt)
{
    int t = blockIdx.y;
    int j = blockIdx.x * 256 + threadIdx.x;
    if (t >= b_cnt || j >= n_embd) return;
    float dv = delta[(size_t)t * (size_t)n_embd + j];
    float* st = streams + (size_t)t * (size_t)(hc_mult * n_embd);
    const float* gs = inject_g + (size_t)t * (size_t)hc_mult;
    for (int m = 0; m < hc_mult; ++m) {
        st[(size_t)m * (size_t)n_embd + j] = fmaf(gs[m], dv, st[(size_t)m * (size_t)n_embd + j]);
    }
}

extern "C" __global__ void rad_llm_hc_inject_k(
    float* __restrict__ streams,
    const float* __restrict__ norm_buf,
    const float* __restrict__ delta,
    const float* __restrict__ inject_w,
    int n_embd, int hc_mult, int b_cnt, int has_w)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x;
    int hc_dim = hc_mult * n_embd;
    const float* nrm = norm_buf + (size_t)t * hc_dim;
    const float* del = delta + (size_t)t * n_embd;
    float* st = streams + (size_t)t * hc_dim;
    __shared__ float sm[8];
    __shared__ float s_g[16];
    float inv_hc = 1.0f / (float)hc_mult;
    for (int m = 0; m < hc_mult; ++m) {
        if (has_w) {
            const float* wm = inject_w + (size_t)m * hc_dim;
            float acc = 0.0f;
            for (int i = tid; i < hc_dim; i += 256) acc = fmaf(wm[i], nrm[i], acc);
            float dot = qm_block_sum256(acc, sm) * inv_hc;
            if (tid == 0) s_g[m] = 2.0f / (1.0f + expf(-dot));
        } else {
            if (tid == 0) s_g[m] = 1.0f;
        }
        __syncthreads();
    }
    __syncthreads();
    for (int j = tid; j < n_embd; j += 256) {
        float dv = del[j];
        for (int m = 0; m < hc_mult; ++m) {
            st[(size_t)m * n_embd + j] = fmaf(s_g[m], dv, st[(size_t)m * n_embd + j]);
        }
    }
}

extern "C" __global__ void rad_llm_shared_gate_k(
    const float* __restrict__ norm_buf,
    const float* __restrict__ gate_w,
    float* __restrict__ proj_out,
    int n_embd, int b_cnt)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x;
    const float* nr = norm_buf + (size_t)t * n_embd;
    float* pr = proj_out + (size_t)t * n_embd;
    __shared__ float sm[8];
    float acc = 0.0f;
    for (int i = tid; i < n_embd; i += 256) acc = fmaf(nr[i], gate_w[i], acc);
    float dot = qm_block_sum256(acc, sm);
    float g = 1.0f / (1.0f + expf(-dot));
    for (int i = tid; i < n_embd; i += 256) pr[i] *= g;
}

extern "C" __global__ void rad_llm_moe_route_topk_fast_k(
    const float* __restrict__ logits,
    int* __restrict__ d_itop,
    float* __restrict__ d_wtop,
    int n_exp, int topk, int b_cnt, float scale,
    float pf_tau, int pf_kmin, int norm_k)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int lane = threadIdx.x;
    const float* lr = logits + (size_t)t * n_exp;
    int n_slots = (n_exp + 31) >> 5;
    float ss[16];
    for (int j = 0; j < n_slots; ++j) {
        int idx = lane + (j << 5);
        ss[j] = (idx < n_exp) ? lr[idx] : -1e30f;
    }
    int sel_i[16];
    float sel_v[16];
    for (int k = 0; k < topk; ++k) {
        float lv = -1e30f;
        int li = 0x7fffffff;
        for (int j = 0; j < n_slots; ++j) {
            if (ss[j] > lv) { lv = ss[j]; li = lane + (j << 5); }
        }
        float bv = lv;
        int bi = li;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        int wlane = bi & 31;
        int wj = bi >> 5;
        if (lane == wlane && wj < n_slots) ss[wj] = -1e30f;
        if (lane == 0) { sel_i[k] = bi; sel_v[k] = bv; }
    }
    if (lane == 0) {
        float m0 = sel_v[0];
        float ssum = 0.0f;
        int nk = (norm_k > 0 && norm_k < topk) ? norm_k : topk;
        for (int k = 0; k < topk; ++k) {
            sel_v[k] = expf(sel_v[k] - m0);
            if (k < nk) ssum += sel_v[k];
        }
        if (pf_tau > 0.0f && ssum > 0.0f) {
            float thresh = pf_tau * ssum;
            float ksum = 0.0f;
            for (int k = 0; k < topk; ++k) {
                if (k >= pf_kmin && sel_v[k] < thresh) {
                    sel_i[k] = -1;
                    sel_v[k] = 0.0f;
                } else {
                    ksum += sel_v[k];
                }
            }
            ssum = ksum;
        }
        float inv = (ssum > 0.0f) ? (scale / ssum) : scale;
        size_t ob = (size_t)t * (size_t)topk;
        for (int k = 0; k < topk; ++k) {
            d_itop[ob + k] = sel_i[k];
            d_wtop[ob + k] = sel_v[k] * inv;
        }
    }
}

extern "C" __global__ void rad_llm_moe_route_topk_k(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ d_itop,
    float* __restrict__ d_wtop,
    int n_exp, int topk, int b_cnt, int use_sigmoid, int norm_topk, float scale)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x;
    const float* lr = logits + (size_t)t * n_exp;
    __shared__ float sm[8];
    __shared__ float s_prob[1024];
    __shared__ float s_score[1024];
    if (use_sigmoid == 2) {
        for (int i = tid; i < n_exp; i += 256) {
            float v = lr[i];
            float sp = (v > 20.0f) ? v : log1pf(expf(v));
            float p = sqrtf(fmaxf(sp, 0.0f));
            s_prob[i] = p;
            s_score[i] = bias ? (p + bias[i]) : p;
        }
        __syncthreads();
    } else if (use_sigmoid) {
        for (int i = tid; i < n_exp; i += 256) {
            float p = 1.0f / (1.0f + expf(-lr[i]));
            s_prob[i] = p;
            s_score[i] = bias ? (p + bias[i]) : p;
        }
        __syncthreads();
    } else {
        float mx = -1e30f;
        for (int i = tid; i < n_exp; i += 256) mx = fmaxf(mx, lr[i]);
        int wid = tid >> 5;
        int lane = tid & 31;
        mx = qm_warp_max(mx);
        if (lane == 0) sm[wid] = mx;
        __syncthreads();
        if (tid == 0) {
            float gm = sm[0];
            for (int i = 1; i < 8; ++i) gm = fmaxf(gm, sm[i]);
            sm[0] = gm;
        }
        __syncthreads();
        float gmax = sm[0];
        float sum = 0.0f;
        for (int i = tid; i < n_exp; i += 256) {
            float e = expf(lr[i] - gmax);
            s_prob[i] = e;
            sum += e;
        }
        float tot = qm_block_sum256(sum, sm);
        float inv = (tot > 0.0f) ? (1.0f / tot) : 0.0f;
        for (int i = tid; i < n_exp; i += 256) {
            float p = s_prob[i] * inv;
            s_prob[i] = p;
            s_score[i] = bias ? (p + bias[i]) : p;
        }
        __syncthreads();
    }
    __shared__ float w_mv[8];
    __shared__ int w_mi[8];
    __shared__ float sel_w[32];
    __shared__ int sel_i[32];
    int wid = tid >> 5;
    int lane = tid & 31;
    for (int k = 0; k < topk; ++k) {
        float bv = -1e30f;
        int bi = 0;
        for (int i = tid; i < n_exp; i += 256) {
            float v = s_score[i];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            w_mv[wid] = bv;
            w_mi[wid] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gm = w_mv[0];
            int gi = w_mi[0];
            for (int w = 1; w < 8; ++w) {
                if (w_mv[w] > gm || (w_mv[w] == gm && w_mi[w] < gi)) {
                    gm = w_mv[w];
                    gi = w_mi[w];
                }
            }
            sel_i[k] = gi;
            sel_w[k] = s_prob[gi];
            s_score[gi] = -1e30f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float ssum = 0.0f;
        if (norm_topk) {
            for (int k = 0; k < topk; ++k) ssum += sel_w[k];
        }
        float inv = (norm_topk && ssum > 0.0f) ? (scale / ssum) : scale;
        int* ito = d_itop + (size_t)t * topk;
        float* wto = d_wtop + (size_t)t * topk;
        for (int k = 0; k < topk; ++k) {
            ito[k] = sel_i[k];
            wto[k] = sel_w[k] * inv;
        }
    }
}

extern "C" __global__ void rad_llm_moe_gu_act_q4_0_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const q8_1_blk_qm* __restrict__ xq,
    const int* __restrict__ d_itop,
    q8_1_blk_qm* __restrict__ act_q8,
    int n_ff, int k_dim, int topk, int b_cnt, int act_kind)
{
    int n_tile = blockIdx.x;
    int pair = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_ff || pair >= b_cnt * topk) return;
    int tok = pair / topk;
    int eid = d_itop[pair];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = qm_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg = w_gate_exps + (size_t)eid * ebytes;
    const uint8_t* wu = w_up_exps + (size_t)eid * ebytes;
    const q8_1_blk_qm* xqt = xq + (size_t)tok * nblk;
    const uint4* gq[4];
    const __half* gd[4];
    const uint4* uq[4];
    const __half* ud[4];
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rc = min(row_base + wid * 4 + j, n_ff - 1);
        size_t off = (size_t)rc * rbytes;
        gq[j] = reinterpret_cast<const uint4*>(wg + off);
        gd[j] = reinterpret_cast<const __half*>(wg + off + (size_t)nblk * 16u);
        uq[j] = reinterpret_cast<const uint4*>(wu + off);
        ud[j] = reinterpret_cast<const __half*>(wu + off + (size_t)nblk * 16u);
    }
    for (int bi = lane; bi < nblk; bi += 32) {
        q8_1_blk_qm xb = xqt[bi];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ag[j] += qm_dot_q4_soa_q8_1(gq[j][bi], __half2float(gd[j][bi]), xb);
            au[j] += qm_dot_q4_soa_q8_1(uq[j][bi], __half2float(ud[j][bi]), xb);
        }
    }
    __shared__ float sm_g[32];
    __shared__ float sm_u[32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ag[j] = qm_warp_sum(ag[j]);
        au[j] = qm_warp_sum(au[j]);
        if (lane == 0) {
            sm_g[wid * 4 + j] = ag[j];
            sm_u[wid * 4 + j] = au[j];
        }
    }
    __syncthreads();
    if (tid < 32) {
        float g = sm_g[tid];
        float u = sm_u[tid];
        float yv;
        if (act_kind == 3) {
            float gc = fminf(g, 10.0f);
            float uc = fminf(fmaxf(u, -10.0f), 10.0f);
            yv = (gc / (1.0f + expf(-gc))) * uc;
        } else if (act_kind == 1) {
            yv = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
        } else {
            yv = (g / (1.0f + expf(-g))) * u;
        }
        float y = (row_base + tid < n_ff) ? yv : 0.0f;
        int ff_nblk = n_ff >> 5;
        qm_store_q8_1_warp(act_q8 + (size_t)pair * ff_nblk + n_tile, y, tid);
    }
}

extern "C" __global__ void rad_llm_moe_dn_q4_0_k(
    const uint8_t* __restrict__ w_down_exps,
    const q8_1_blk_qm* __restrict__ act_q8,
    const int* __restrict__ d_itop,
    const float* __restrict__ d_wtop,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk, int b_cnt)
{
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tok = blockIdx.y;
    if (tok >= b_cnt) return;
    int nblk = n_ff >> 5;
    size_t rbytes = qm_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_embd * rbytes;
    if (nblk <= 16) {
        int half_id = lane >> 4;
        int hl = lane & 15;
        int row = blockIdx.x * 16 + wid * 2 + half_id;
        if (row >= n_embd) return;
        float total = 0.0f;
        int p0 = tok * topk;
        int eid_cur = d_itop[p0];
        float wt_cur = d_wtop[p0];
        uint4 wv_cur = make_uint4(0, 0, 0, 0);
        float wdv_cur = 0.0f;
        q8_1_blk_qm xq_cur;
        if (hl < nblk) {
            const uint8_t* wr = w_down_exps + (size_t)eid_cur * ebytes + (size_t)row * rbytes;
            wv_cur = reinterpret_cast<const uint4*>(wr)[hl];
            wdv_cur = __half2float(reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u)[hl]);
            xq_cur = act_q8[(size_t)p0 * nblk + hl];
        }
        for (int s = 0; s < topk; ++s) {
            uint4 wv_nxt = make_uint4(0, 0, 0, 0);
            float wdv_nxt = 0.0f;
            q8_1_blk_qm xq_nxt;
            float wt_nxt = 0.0f;
            if (s + 1 < topk) {
                int pn = p0 + s + 1;
                int eid_n = d_itop[pn];
                wt_nxt = d_wtop[pn];
                if (hl < nblk) {
                    const uint8_t* wrn = w_down_exps + (size_t)eid_n * ebytes + (size_t)row * rbytes;
                    wv_nxt = reinterpret_cast<const uint4*>(wrn)[hl];
                    wdv_nxt = __half2float(reinterpret_cast<const __half*>(wrn + (size_t)nblk * 16u)[hl]);
                    xq_nxt = act_q8[(size_t)pn * nblk + hl];
                }
            }
            float acc = (hl < nblk) ? qm_dot_q4_soa_q8_1(wv_cur, wdv_cur, xq_cur) : 0.0f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            total += wt_cur * acc;
            wv_cur = wv_nxt;
            wdv_cur = wdv_nxt;
            xq_cur = xq_nxt;
            wt_cur = wt_nxt;
        }
        if (hl == 0) out_f32[(size_t)tok * n_embd + row] = total;
        return;
    }
    int row = blockIdx.x * 8 + wid;
    if (row >= n_embd) return;
    float total = 0.0f;
    for (int s = 0; s < topk; ++s) {
        int pair = tok * topk + s;
        int eid = d_itop[pair];
        float wt = d_wtop[pair];
        const uint8_t* wr = w_down_exps + (size_t)eid * ebytes + (size_t)row * rbytes;
        const uint4* wq = reinterpret_cast<const uint4*>(wr);
        const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
        const q8_1_blk_qm* xq = act_q8 + (size_t)pair * nblk;
        float acc = 0.0f;
        for (int bi = lane; bi < nblk; bi += 32) {
            acc += qm_dot_q4_soa_q8_1(wq[bi], __half2float(wd[bi]), xq[bi]);
        }
        total += wt * qm_warp_sum(acc);
    }
    if (lane == 0) out_f32[(size_t)tok * n_embd + row] = total;
}

extern "C" __global__ void rad_llm_moe_group_experts_k(
    const int* __restrict__ d_itop,
    int* __restrict__ d_act_exps,
    int* __restrict__ d_exp_offsets,
    int* __restrict__ d_exp_pairs,
    int* __restrict__ d_n_act,
    int n_exp,
    int total_pairs
) {
    int tid = threadIdx.x;
    __shared__ int s_cnt[1024];
    __shared__ int s_pos[1024];
    for (int i = tid; i < n_exp; i += 256) s_cnt[i] = 0;
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 256) {
        int e = d_itop[p];
        if (e >= 0 && e < n_exp) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (n_exp <= 256) {
        int wid = tid >> 5, lane = tid & 31;
        int c = (tid < n_exp) ? s_cnt[tid] : 0;
        int act = (c > 0) ? 1 : 0;
        int p_act = act, p_off = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int va = __shfl_up_sync(0xffffffffu, p_act, off);
            int vo = __shfl_up_sync(0xffffffffu, p_off, off);
            if (lane >= off) { p_act += va; p_off += vo; }
        }
        __shared__ int sm_wa[8];
        __shared__ int sm_wo[8];
        if (lane == 31) { sm_wa[wid] = p_act; sm_wo[wid] = p_off; }
        __syncthreads();
        if (tid == 0) {
            int sa = 0, so = 0;
            for (int w = 0; w < 8; ++w) {
                int ta = sm_wa[w], to = sm_wo[w];
                sm_wa[w] = sa; sm_wo[w] = so;
                sa += ta; so += to;
            }
            d_exp_offsets[sa] = so;
            d_n_act[0] = sa;
        }
        __syncthreads();
        if (act) {
            int na_i = sm_wa[wid] + p_act - 1;
            int of_i = sm_wo[wid] + p_off - c;
            d_act_exps[na_i] = tid;
            d_exp_offsets[na_i] = of_i;
            s_pos[tid] = of_i;
        }
    } else if (tid == 0) {
        int na = 0;
        int off = 0;
        for (int e = 0; e < n_exp; ++e) {
            int c = s_cnt[e];
            if (c > 0) {
                d_act_exps[na] = e;
                d_exp_offsets[na] = off;
                s_pos[e] = off;
                off += c;
                na += 1;
            }
        }
        d_exp_offsets[na] = off;
        d_n_act[0] = na;
    }
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 256) {
        int e = d_itop[p];
        if (e >= 0 && e < n_exp) {
            int dst = atomicAdd(&s_pos[e], 1);
            d_exp_pairs[dst] = p;
        }
    }
}

extern "C" __global__ void rad_llm_moe_gu_act_grouped_smallb_q4_0_k(
    const uint8_t* __restrict__ w_gate_exps, const uint8_t* __restrict__ w_up_exps,
    const q8_1_blk_qm* __restrict__ xq, const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets, const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act, q8_1_blk_qm* __restrict__ act_q8,
    int n_ff, int k_dim, int topk, int act_kind)
{
    int n_tile = blockIdx.x, ai = blockIdx.y, row_base = n_tile * 32;
    if (row_base >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai], p0 = d_exp_offsets[ai], p1 = d_exp_offsets[ai + 1];
    if (p0 >= p1) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5, ff_nblk = n_ff >> 5;
    size_t rbytes = qm_q4_soa_row_bytes(nblk), ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg = w_gate_exps + (size_t)eid * ebytes;
    const uint8_t* wu = w_up_exps + (size_t)eid * ebytes;
    const uint4* gq[4]; const __half* gd[4]; const uint4* uq[4]; const __half* ud[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        size_t off = (size_t)min(row_base + wid * 4 + j, n_ff - 1) * rbytes;
        gq[j] = reinterpret_cast<const uint4*>(wg + off);
        gd[j] = reinterpret_cast<const __half*>(wg + off + (size_t)nblk * 16u);
        uq[j] = reinterpret_cast<const uint4*>(wu + off);
        ud[j] = reinterpret_cast<const __half*>(wu + off + (size_t)nblk * 16u);
    }
    __shared__ float sm_g[2][32];
    __shared__ float sm_u[2][32];
    for (int cur = p0; cur < p1; cur += 2) {
        int cnt = min(2, p1 - cur);
        int pr0 = d_exp_pairs[cur], pr1 = (cnt > 1) ? d_exp_pairs[cur + 1] : pr0;
        const q8_1_blk_qm* x0 = xq + (size_t)(pr0 / topk) * nblk;
        const q8_1_blk_qm* x1 = xq + (size_t)(pr1 / topk) * nblk;
        float ag0_0 = 0.0f, ag1_0 = 0.0f, ag2_0 = 0.0f, ag3_0 = 0.0f, au0_0 = 0.0f, au1_0 = 0.0f, au2_0 = 0.0f, au3_0 = 0.0f;
        float ag0_1 = 0.0f, ag1_1 = 0.0f, ag2_1 = 0.0f, ag3_1 = 0.0f, au0_1 = 0.0f, au1_1 = 0.0f, au2_1 = 0.0f, au3_1 = 0.0f;
        for (int bi = lane; bi < nblk; bi += 32) {
            uint4 gv0 = gq[0][bi], uv0 = uq[0][bi]; float gd0 = __half2float(gd[0][bi]), ud0 = __half2float(ud[0][bi]);
            uint4 gv1 = gq[1][bi], uv1 = uq[1][bi]; float gd1 = __half2float(gd[1][bi]), ud1 = __half2float(ud[1][bi]);
            uint4 gv2 = gq[2][bi], uv2 = uq[2][bi]; float gd2 = __half2float(gd[2][bi]), ud2 = __half2float(ud[2][bi]);
            uint4 gv3 = gq[3][bi], uv3 = uq[3][bi]; float gd3 = __half2float(gd[3][bi]), ud3 = __half2float(ud[3][bi]);
            q8_1_blk_qm xb0 = x0[bi];
            ag0_0 += qm_dot_q4_soa_q8_1(gv0, gd0, xb0); au0_0 += qm_dot_q4_soa_q8_1(uv0, ud0, xb0);
            ag1_0 += qm_dot_q4_soa_q8_1(gv1, gd1, xb0); au1_0 += qm_dot_q4_soa_q8_1(uv1, ud1, xb0);
            ag2_0 += qm_dot_q4_soa_q8_1(gv2, gd2, xb0); au2_0 += qm_dot_q4_soa_q8_1(uv2, ud2, xb0);
            ag3_0 += qm_dot_q4_soa_q8_1(gv3, gd3, xb0); au3_0 += qm_dot_q4_soa_q8_1(uv3, ud3, xb0);
            if (cnt > 1) {
                q8_1_blk_qm xb1 = x1[bi];
                ag0_1 += qm_dot_q4_soa_q8_1(gv0, gd0, xb1); au0_1 += qm_dot_q4_soa_q8_1(uv0, ud0, xb1);
                ag1_1 += qm_dot_q4_soa_q8_1(gv1, gd1, xb1); au1_1 += qm_dot_q4_soa_q8_1(uv1, ud1, xb1);
                ag2_1 += qm_dot_q4_soa_q8_1(gv2, gd2, xb1); au2_1 += qm_dot_q4_soa_q8_1(uv2, ud2, xb1);
                ag3_1 += qm_dot_q4_soa_q8_1(gv3, gd3, xb1); au3_1 += qm_dot_q4_soa_q8_1(uv3, ud3, xb1);
            }
        }
        float vg0 = qm_warp_sum(ag0_0), vu0 = qm_warp_sum(au0_0), vg1 = qm_warp_sum(ag1_0), vu1 = qm_warp_sum(au1_0);
        float vg2 = qm_warp_sum(ag2_0), vu2 = qm_warp_sum(au2_0), vg3 = qm_warp_sum(ag3_0), vu3 = qm_warp_sum(au3_0);
        if (lane == 0) {
            sm_g[0][wid * 4 + 0] = vg0; sm_u[0][wid * 4 + 0] = vu0; sm_g[0][wid * 4 + 1] = vg1; sm_u[0][wid * 4 + 1] = vu1;
            sm_g[0][wid * 4 + 2] = vg2; sm_u[0][wid * 4 + 2] = vu2; sm_g[0][wid * 4 + 3] = vg3; sm_u[0][wid * 4 + 3] = vu3;
        }
        if (cnt > 1) {
            float wg0 = qm_warp_sum(ag0_1), wu0 = qm_warp_sum(au0_1), wg1 = qm_warp_sum(ag1_1), wu1 = qm_warp_sum(au1_1);
            float wg2 = qm_warp_sum(ag2_1), wu2 = qm_warp_sum(au2_1), wg3 = qm_warp_sum(ag3_1), wu3 = qm_warp_sum(au3_1);
            if (lane == 0) {
                sm_g[1][wid * 4 + 0] = wg0; sm_u[1][wid * 4 + 0] = wu0; sm_g[1][wid * 4 + 1] = wg1; sm_u[1][wid * 4 + 1] = wu1;
                sm_g[1][wid * 4 + 2] = wg2; sm_u[1][wid * 4 + 2] = wu2; sm_g[1][wid * 4 + 3] = wg3; sm_u[1][wid * 4 + 3] = wu3;
            }
        }
        __syncthreads();
        if (wid < cnt) {
            float g = sm_g[wid][lane], u = sm_u[wid][lane];
            float yv;
            if (act_kind == 3) {
                float gc = fminf(g, 10.0f);
                float uc = fminf(fmaxf(u, -10.0f), 10.0f);
                yv = (gc / (1.0f + expf(-gc))) * uc;
            } else if (act_kind == 1) {
                yv = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
            } else {
                yv = (g / (1.0f + expf(-g))) * u;
            }
            qm_store_q8_1_warp(act_q8 + (size_t)(wid == 0 ? pr0 : pr1) * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
        }
        __syncthreads();
    }
}

extern "C" __global__ void rad_llm_moe_gu_act_grouped_q4_0_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const q8_1_blk_qm* __restrict__ xq,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    q8_1_blk_qm* __restrict__ act_q8,
    int n_ff, int k_dim, int topk, int act_kind
) {
    int n_tile = blockIdx.x;
    int ai = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_ff || ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nblk = k_dim >> 5;
    int ff_nblk = n_ff >> 5;
    size_t rbytes = qm_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg = w_gate_exps + (size_t)eid * ebytes;
    const uint8_t* wu = w_up_exps + (size_t)eid * ebytes;
    const uint4* gq[4];
    const __half* gd[4];
    const uint4* uq[4];
    const __half* ud[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rc = min(row_base + wid * 4 + j, n_ff - 1);
        size_t off = (size_t)rc * rbytes;
        gq[j] = reinterpret_cast<const uint4*>(wg + off);
        gd[j] = reinterpret_cast<const __half*>(wg + off + (size_t)nblk * 16u);
        uq[j] = reinterpret_cast<const uint4*>(wu + off);
        ud[j] = reinterpret_cast<const __half*>(wu + off + (size_t)nblk * 16u);
    }
    __shared__ q8_1_blk_qm sm_x[8][32];
    __shared__ float sm_g[8][32];
    __shared__ float sm_u[8][32];
    for (int cur = p0; cur < p1; cur += 8) {
        int cnt = min(8, p1 - cur);
        int pairs[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            pairs[m] = (m < cnt) ? d_exp_pairs[cur + m] : d_exp_pairs[cur];
        }
        float ag0[8] = {0}, ag1[8] = {0}, ag2[8] = {0}, ag3[8] = {0};
        float au0[8] = {0}, au1[8] = {0}, au2[8] = {0}, au3[8] = {0};
        for (int b0 = 0; b0 < nblk; b0 += 32) {
            int bi = b0 + lane;
            if (wid < cnt && bi < nblk) {
                sm_x[wid][lane] = xq[(size_t)(pairs[wid] / topk) * nblk + bi];
            }
            __syncthreads();
            if (bi < nblk) {
                uint4 gv0 = gq[0][bi], uv0 = uq[0][bi];
                float gd0 = __half2float(gd[0][bi]), ud0 = __half2float(ud[0][bi]);
                uint4 gv1 = gq[1][bi], uv1 = uq[1][bi];
                float gd1 = __half2float(gd[1][bi]), ud1 = __half2float(ud[1][bi]);
                uint4 gv2 = gq[2][bi], uv2 = uq[2][bi];
                float gd2 = __half2float(gd[2][bi]), ud2 = __half2float(ud[2][bi]);
                uint4 gv3 = gq[3][bi], uv3 = uq[3][bi];
                float gd3 = __half2float(gd[3][bi]), ud3 = __half2float(ud[3][bi]);
                for (int m = 0; m < cnt; ++m) {
                    q8_1_blk_qm xb = sm_x[m][lane];
                    ag0[m] += qm_dot_q4_soa_q8_1(gv0, gd0, xb);
                    au0[m] += qm_dot_q4_soa_q8_1(uv0, ud0, xb);
                    ag1[m] += qm_dot_q4_soa_q8_1(gv1, gd1, xb);
                    au1[m] += qm_dot_q4_soa_q8_1(uv1, ud1, xb);
                    ag2[m] += qm_dot_q4_soa_q8_1(gv2, gd2, xb);
                    au2[m] += qm_dot_q4_soa_q8_1(uv2, ud2, xb);
                    ag3[m] += qm_dot_q4_soa_q8_1(gv3, gd3, xb);
                    au3[m] += qm_dot_q4_soa_q8_1(uv3, ud3, xb);
                }
            }
            __syncthreads();
        }
        for (int m = 0; m < cnt; ++m) {
            float vg0 = qm_warp_sum(ag0[m]), vu0 = qm_warp_sum(au0[m]);
            float vg1 = qm_warp_sum(ag1[m]), vu1 = qm_warp_sum(au1[m]);
            float vg2 = qm_warp_sum(ag2[m]), vu2 = qm_warp_sum(au2[m]);
            float vg3 = qm_warp_sum(ag3[m]), vu3 = qm_warp_sum(au3[m]);
            if (lane == 0) {
                sm_g[m][wid * 4 + 0] = vg0; sm_u[m][wid * 4 + 0] = vu0;
                sm_g[m][wid * 4 + 1] = vg1; sm_u[m][wid * 4 + 1] = vu1;
                sm_g[m][wid * 4 + 2] = vg2; sm_u[m][wid * 4 + 2] = vu2;
                sm_g[m][wid * 4 + 3] = vg3; sm_u[m][wid * 4 + 3] = vu3;
            }
        }
        __syncthreads();
        if (wid < cnt) {
            float g = sm_g[wid][lane];
            float u = sm_u[wid][lane];
            float yv;
            if (act_kind == 3) {
                float gc = fminf(g, 10.0f);
                float uc = fminf(fmaxf(u, -10.0f), 10.0f);
                yv = (gc / (1.0f + expf(-gc))) * uc;
            } else if (act_kind == 1) {
                yv = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
            } else {
                yv = (g / (1.0f + expf(-g))) * u;
            }
            float y = (row_base + lane < n_ff) ? yv : 0.0f;
            qm_store_q8_1_warp(act_q8 + (size_t)pairs[wid] * ff_nblk + n_tile, y, lane);
        }
        __syncthreads();
    }
}

extern "C" __global__ void rad_llm_moe_dn_grouped_q4_0_k(
    const uint8_t* __restrict__ w_down_exps,
    const q8_1_blk_qm* __restrict__ act_q8,
    const float* __restrict__ d_wtop,
    const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets,
    const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act,
    __half* __restrict__ slots_f16,
    float* __restrict__ out_f32,
    int n_embd, int n_ff, int topk
) {
    int ai = blockIdx.y;
    if (ai >= d_n_act[0]) return;
    int eid = d_act_exps[ai];
    int p0 = d_exp_offsets[ai];
    int p1 = d_exp_offsets[ai + 1];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nblk = n_ff >> 5;
    size_t rbytes = qm_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_embd * rbytes;
    if (nblk <= 16) {
        int half_id = lane >> 4;
        int hl = lane & 15;
        int row = blockIdx.x * 16 + wid * 2 + half_id;
        if (row >= n_embd) return;
        uint4 wv = make_uint4(0, 0, 0, 0);
        float wdv = 0.0f;
        if (hl < nblk) {
            const uint8_t* wr = w_down_exps + (size_t)eid * ebytes + (size_t)row * rbytes;
            wv = reinterpret_cast<const uint4*>(wr)[hl];
            wdv = __half2float(reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u)[hl]);
        }
        for (int cur = p0; cur < p1; cur += 8) {
            int cnt = min(8, p1 - cur);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < cnt) {
                    int pr = d_exp_pairs[cur + m];
                    float acc = (hl < nblk) ? qm_dot_q4_soa_q8_1(wv, wdv, act_q8[(size_t)pr * nblk + hl]) : 0.0f;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                    if (hl == 0) {
                        float val = d_wtop[pr] * acc;
                        if (slots_f16 != nullptr) slots_f16[(size_t)pr * n_embd + row] = __float2half(val);
                        else atomicAdd(&out_f32[(size_t)(pr / topk) * n_embd + row], val);
                    }
                }
            }
        }
        return;
    }
    int row = blockIdx.x * 8 + wid;
    if (row >= n_embd) return;
    const uint8_t* wr = w_down_exps + (size_t)eid * ebytes + (size_t)row * rbytes;
    const uint4* wq = reinterpret_cast<const uint4*>(wr);
    const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    for (int cur = p0; cur < p1; cur += 8) {
        int cnt = min(8, p1 - cur);
        int pairs[8];
        float acc[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            pairs[m] = (m < cnt) ? d_exp_pairs[cur + m] : d_exp_pairs[cur];
            acc[m] = 0.0f;
        }
        for (int bi = lane; bi < nblk; bi += 32) {
            uint4 wv = wq[bi];
            float wdv = __half2float(wd[bi]);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < cnt) acc[m] += qm_dot_q4_soa_q8_1(wv, wdv, act_q8[(size_t)pairs[m] * nblk + bi]);
            }
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < cnt) {
                float v = qm_warp_sum(acc[m]);
                if (lane == 0) {
                    int pr = pairs[m];
                    float val = d_wtop[pr] * v;
                    if (slots_f16 != nullptr) slots_f16[(size_t)pr * n_embd + row] = __float2half(val);
                    else atomicAdd(&out_f32[(size_t)(pr / topk) * n_embd + row], val);
                }
            }
        }
    }
}

extern "C" __global__ void rad_flux_adaln_mod_q8_k(
    const float* __restrict__ x,
    const float* __restrict__ mod_vec,
    float* __restrict__ y,
    q8_1_blk_qm* __restrict__ q8_out,
    int dim, int seq_len, float eps, int mode, int write_q8)
{
    int row = blockIdx.x;
    if (row >= seq_len) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    const float* xr = x + (size_t)row * dim;
    float* yr = y + (size_t)row * dim;
    __shared__ float sm[8];
    int no_shift = (mode == 2);
    int shift_off = (mode == 0) ? 0 : dim;
    int scale_off = (mode == 0) ? dim : 0;
    int d4 = dim >> 2;
    int nblk = dim >> 5;
    if ((dim & 31) == 0 && d4 <= 2048) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* sc4 = reinterpret_cast<const float4*>(mod_vec + scale_off);
        const float4* sh4 = no_shift ? nullptr : reinterpret_cast<const float4*>(mod_vec + shift_off);
        float4* y4 = reinterpret_cast<float4*>(yr);
        q8_1_blk_qm* qr = q8_out + (size_t)row * nblk;
        float4 cache[8];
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
        float mean = qm_block_sum256(s, sm) / (float)dim;
        float var = 0.0f;
        for (int it = 0; it < n_it; ++it) {
            int i = it * 256 + tid;
            if (i < d4) {
                float4 v = cache[it];
                float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
                var += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
            }
        }
        float inv = rsqrtf(qm_block_sum256(var, sm) / (float)dim + eps);
        for (int it = 0; it < n_it; ++it) {
            int i = it * 256 + tid;
            if (i < d4) {
                float4 v = cache[it];
                float4 sc = sc4[i];
                float4 sh = sh4 ? sh4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 yv = make_float4(
                    fmaf((v.x - mean) * inv, 1.0f + sc.x, sh.x),
                    fmaf((v.y - mean) * inv, 1.0f + sc.y, sh.y),
                    fmaf((v.z - mean) * inv, 1.0f + sc.z, sh.z),
                    fmaf((v.w - mean) * inv, 1.0f + sc.w, sh.w));
                y4[i] = yv;
                if (write_q8) qm_store_q8_1_quad(qr + (i >> 3), yv, lane);
            }
        }
    }
}

__global__ void rad_llm_mtp_pre_fc_k(
    const float* __restrict__ emb,
    const float* __restrict__ hid,
    const float* __restrict__ w_emb,
    const float* __restrict__ w_hid,
    float* __restrict__ out_concat,
    int n_embd,
    int b_cnt,
    float eps,
    float offset
) {
    int branch = blockIdx.x;
    int tok = blockIdx.y;
    if (tok >= b_cnt) return;
    int tid = threadIdx.x;
    const float* src = (branch == 0 ? emb : hid) + (size_t)tok * n_embd;
    const float* w = (branch == 0 ? w_emb : w_hid);
    float* dst = out_concat + ((size_t)tok * 2 + branch) * n_embd;
    __shared__ float sm[8];
    float ss = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        float v = src[i];
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)n_embd + eps);
    for (int i = tid; i < n_embd; i += 256) {
        dst[i] = src[i] * inv * (w[i] + offset);
    }
}

__global__ void rad_llm_situ_mul_k(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n,
    float beta
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float s = g / (1.0f + expf(-beta * g));
        out[i] = s * up[i];
    }
}

__global__ void rad_llm_sample_topk_topp_k(
    const float* __restrict__ logits,
    int* __restrict__ d_out_tok,
    int vocab,
    int b_cnt,
    float temp,
    int top_k,
    float top_p,
    float min_p,
    uint64_t seed
) {
    int row = blockIdx.x;
    if (row >= b_cnt) return;
    int tid = threadIdx.x;
    const float* row_l = logits + (size_t)row * vocab;
    __shared__ float cand_v[1024];
    __shared__ int cand_i[1024];
    __shared__ float top_v[64];
    __shared__ int top_i[64];
    __shared__ float red_v[8];
    __shared__ int red_i[8];

    if (temp <= 1e-5f) {
        float bv = -1e30f;
        int bi = 0;
        for (int i = tid; i < vocab; i += 256) {
            float v = row_l[i];
            if (v > bv) {
                bv = v;
                bi = i;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        int wid = tid >> 5;
        int lane = tid & 31;
        if (lane == 0) {
            red_v[wid] = bv;
            red_i[wid] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = red_v[0];
            int fi = red_i[0];
            for (int w = 1; w < 8; ++w) {
                if (red_v[w] > fv || (red_v[w] == fv && red_i[w] < fi)) {
                    fv = red_v[w];
                    fi = red_i[w];
                }
            }
            d_out_tok[row] = fi;
        }
        return;
    }

    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int ti[4] = {0, 0, 0, 0};
    for (int i = tid; i < vocab; i += 256) {
        float v = row_l[i];
        if (v > tv[3]) {
            int pos = 3;
            while (pos > 0 && v > tv[pos - 1]) {
                tv[pos] = tv[pos - 1];
                ti[pos] = ti[pos - 1];
                --pos;
            }
            tv[pos] = v;
            ti[pos] = i;
        }
    }
    for (int j = 0; j < 4; ++j) {
        cand_v[tid * 4 + j] = tv[j];
        cand_i[tid * 4 + j] = ti[j];
    }
    __syncthreads();

    int k_eff = (top_k > 0 && top_k <= 64) ? top_k : 64;
    if (k_eff > vocab) k_eff = vocab;
    int wid = tid >> 5;
    int lane = tid & 31;
    for (int r = 0; r < k_eff; ++r) {
        float bv = -1e30f;
        int bslot = -1;
        for (int c = tid; c < 1024; c += 256) {
            float v = cand_v[c];
            if (v > bv) {
                bv = v;
                bslot = c;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int os = __shfl_xor_sync(0xffffffffu, bslot, off);
            if (ov > bv) {
                bv = ov;
                bslot = os;
            }
        }
        if (lane == 0) {
            red_v[wid] = bv;
            red_i[wid] = bslot;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = red_v[0];
            int fs = red_i[0];
            for (int w = 1; w < 8; ++w) {
                if (red_v[w] > fv) {
                    fv = red_v[w];
                    fs = red_i[w];
                }
            }
            top_v[r] = fv;
            top_i[r] = (fs >= 0) ? cand_i[fs] : 0;
            if (fs >= 0) cand_v[fs] = -1e30f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float inv_t = 1.0f / temp;
        float vmax = top_v[0];
        float probs[64];
        float sum_p = 0.0f;
        for (int r = 0; r < k_eff; ++r) {
            float p = expf((top_v[r] - vmax) * inv_t);
            probs[r] = p;
            sum_p += p;
        }
        float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
        for (int r = 0; r < k_eff; ++r) probs[r] *= inv_sum;
        if (min_p > 0.0f) {
            float cut = min_p * probs[0];
            for (int r = 1; r < k_eff; ++r) {
                if (probs[r] < cut) probs[r] = 0.0f;
            }
        }
        int keep = k_eff;
        if (top_p > 0.0f && top_p < 1.0f) {
            float cdf = 0.0f;
            for (int r = 0; r < k_eff; ++r) {
                cdf += probs[r];
                if (cdf >= top_p) {
                    keep = r + 1;
                    break;
                }
            }
        }
        uint64_t row_seed = seed ^ ((uint64_t)row * 0x9e3779b97f4a7c15ULL);
        float best_score = -1.0f;
        int chosen = top_i[0];
        for (int r = 0; r < keep; ++r) {
            if (probs[r] <= 0.0f) continue;
            uint64_t z = (row_seed ^ ((uint64_t)(uint32_t)top_i[r] * 0xbf58476d1ce4e5b9ULL)) + 0x9e3779b97f4a7c15ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            float u = fminf(fmaxf((float)(z >> 40) * (1.0f / 16777216.0f), 1e-7f), 1.0f - 1e-7f);
            float sc = probs[r] / (-logf(u));
            if (sc > best_score) {
                best_score = sc;
                chosen = top_i[r];
            }
        }
        d_out_tok[row] = chosen;
    }
}

__device__ __constant__ int8_t QM_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

extern "C" __global__ void rad_llm_ple_dequant_iq4nl_q8_k(
    const uint8_t* __restrict__ raw,
    q8_1_blk_qm* __restrict__ q8_out,
    int nblk, int b_cnt)
{
    int bi = blockIdx.x;
    int t = blockIdx.y;
    if (bi >= nblk || t >= b_cnt) return;
    int lane = threadIdx.x;
    const uint8_t* bp = raw + ((size_t)t * (size_t)nblk + (size_t)bi) * 18u;
    uint16_t dh = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    float d = __half2float(*reinterpret_cast<const __half*>(&dh));
    uint8_t byte = bp[2 + (lane & 15)];
    int nib = (lane < 16) ? (byte & 0x0f) : (byte >> 4);
    float v = d * (float)QM_IQ4NL_LUT[nib];
    qm_store_q8_1_warp(q8_out + (size_t)t * (size_t)nblk + (size_t)bi, v, lane);
}

extern "C" __global__ void rad_llm_ple_gate_val_k(
    const float* __restrict__ key_normed,
    const float* __restrict__ q_normed,
    const float* __restrict__ val,
    float* __restrict__ gv_out,
    int n_embd, int hc_mult, int b_cnt)
{
    int m = blockIdx.x;
    int t = blockIdx.y;
    if (m >= hc_mult || t >= b_cnt) return;
    int tid = threadIdx.x;
    size_t off = ((size_t)t * (size_t)hc_mult + (size_t)m) * (size_t)n_embd;
    const float* kp = key_normed + off;
    const float* qp = q_normed + off;
    const float* vp = val + (size_t)t * (size_t)n_embd;
    float* gp = gv_out + off;
    __shared__ float sm[8];
    float acc = 0.0f;
    if ((n_embd & 3) == 0) {
        int n4 = n_embd >> 2;
        const float4* k4 = reinterpret_cast<const float4*>(kp);
        const float4* q4 = reinterpret_cast<const float4*>(qp);
        const float4* v4 = reinterpret_cast<const float4*>(vp);
        float4* g4 = reinterpret_cast<float4*>(gp);
        for (int i = tid; i < n4; i += 256) {
            float4 kv = k4[i], qv = q4[i];
            acc = fmaf(kv.x, qv.x, fmaf(kv.y, qv.y, fmaf(kv.z, qv.z, fmaf(kv.w, qv.w, acc))));
        }
        float dot = qm_block_sum256(acc, sm) * rsqrtf((float)n_embd);
        float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
        float g = 1.0f / (1.0f + __expf(-(sgn * mag)));
        for (int i = tid; i < n4; i += 256) {
            float4 vv = v4[i];
            g4[i] = make_float4(g * vv.x, g * vv.y, g * vv.z, g * vv.w);
        }
        return;
    }
    for (int i = tid; i < n_embd; i += 256) acc = fmaf(kp[i], qp[i], acc);
    float dot = qm_block_sum256(acc, sm) * rsqrtf((float)n_embd);
    float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    float g = 1.0f / (1.0f + expf(-(sgn * mag)));
    for (int i = tid; i < n_embd; i += 256) gp[i] = g * vp[i];
}

extern "C" __global__ void rad_llm_ple_conv_add_k(
    const float* __restrict__ gv,
    const float* __restrict__ gv_normed,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ streams,
    int hc_dim, int kern, int dil, int b_cnt)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    int hist = (kern - 1) * dil;
    float w[8];
    const float* cw = conv_w + (size_t)c * (size_t)kern;
    for (int k = 0; k < kern; ++k) w[k] = cw[k];
    for (int t = 0; t < b_cnt; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            int lag = (kern - 1 - k) * dil;
            int st = t - lag;
            float v = (st >= 0) ? gv_normed[(size_t)st * hc_dim + c]
                                : conv_state[(size_t)(hist + st) * hc_dim + c];
            acc = fmaf(v, w[k], acc);
        }
        float co = acc / (1.0f + expf(-acc));
        size_t idx = (size_t)t * hc_dim + c;
        streams[idx] += gv[idx] + co;
    }
    float ns[16];
    for (int h = 0; h < hist; ++h) {
        int pos = b_cnt + h - hist;
        ns[h] = (pos >= 0) ? gv_normed[(size_t)pos * hc_dim + c]
                           : conv_state[(size_t)(hist + pos) * hc_dim + c];
    }
    for (int h = 0; h < hist; ++h) {
        conv_state[(size_t)h * hc_dim + c] = ns[h];
    }
}

extern "C" __global__ void rad_llm_ple_conv_add_tree_k(
    const float* __restrict__ gv,
    const float* __restrict__ gv_normed,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_state,
    const int* __restrict__ d_parent,
    float* __restrict__ streams,
    int hc_dim, int kern, int dil, int b_cnt)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= hc_dim || t >= b_cnt) return;
    int hist = (kern - 1) * dil;
    int taps[8];
    int cur = t;
    taps[kern - 1] = cur;
    for (int step = 1; step <= hist; ++step) {
        cur = (cur >= 0) ? d_parent[cur] : (cur - 1);
        if ((step % dil) == 0) {
            taps[kern - 1 - (step / dil)] = cur;
        }
    }
    const float* cw = conv_w + (size_t)c * (size_t)kern;
    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        int nid = taps[k];
        float v;
        if (nid >= 0) {
            v = gv_normed[(size_t)nid * hc_dim + c];
        } else {
            int hs = hist + nid;
            v = (hs >= 0 && hs < hist) ? conv_state[(size_t)hs * hc_dim + c] : 0.0f;
        }
        acc = fmaf(v, cw[k], acc);
    }
    float co = acc / (1.0f + expf(-acc));
    size_t idx = (size_t)t * hc_dim + c;
    streams[idx] += gv[idx] + co;
}

extern "C" __global__ void rad_llm_ple_conv_commit_k(
    const float* __restrict__ gv_normed,
    const int* __restrict__ d_path,
    float* __restrict__ conv_state,
    int hc_dim, int hist, int n_acc)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float ns[16];
    for (int h = 0; h < hist; ++h) {
        int pos = n_acc + h - hist;
        ns[h] = (pos >= 0) ? gv_normed[(size_t)d_path[pos] * hc_dim + c]
                           : conv_state[(size_t)(hist + pos) * hc_dim + c];
    }
    for (int h = 0; h < hist; ++h) {
        conv_state[(size_t)h * hc_dim + c] = ns[h];
    }
}

extern "C" {

int rad_llm_hc_init(void* s_v, const float* x_in, float* streams, int n_embd, int hc_mult, int b) { rad_llm_hc_init_k<<<dim3((n_embd + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(x_in, streams, n_embd, hc_mult, b); return 0; }
int rad_llm_hc_group_rmsnorm(void* s_v, const float* streams, const float* w_norm, float* norm_buf, int n_embd, int hc_mult, int b, float eps) { rad_llm_hc_group_rmsnorm_k<<<dim3(hc_mult, b), dim3(256), 0, (cudaStream_t)s_v>>>(streams, w_norm, norm_buf, n_embd, hc_mult, b, eps); return 0; }
int rad_llm_hc_scale_silu(void* s_v, float* x, float scale, int n) { rad_llm_hc_scale_silu_k<<<dim3((n + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(x, scale, n); return 0; }
int rad_llm_hc_mean_collapse(void* s_v, const float* src, const float* gate, float* dst, int n_embd, int hc_mult, int b) { rad_llm_hc_mean_collapse_k<<<dim3((n_embd + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(src, gate, dst, n_embd, hc_mult, b); return 0; }
int rad_cu_alloc_xi8(const void* xq, int k, int b, int8_t** out_xi8, float** out_sx);
void rad_cu_invalidate_xi8(const void* xq);
void rad_cu_set_hc_norm_f16(const void* p); void rad_cu_set_hc_norm_i8(const void* p);
static int qm_hc_norm_i8_en() { static int c = -1; if (c < 0) { const char* e = getenv("RAD_HC_NORM_I8"); c = (e && e[0] == '0') ? 0 : 1; } return c; }
void* rad_cu_get_hc_streams_bf16(const float* p);
int rad_llm_hc_group_rmsnorm_q8(void* s_v, const float* streams, const float* w_norm, float* norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) { rad_cu_invalidate_xi8(q8_out); rad_cu_set_hc_norm_f16(nullptr); int do_q8 = (write_q8 != 0 && q8_out != nullptr && (n_embd & 31) == 0) ? 1 : 0; rad_llm_hc_group_rmsnorm_q8_k<<<dim3(hc_mult, b), dim3(256), 0, (cudaStream_t)s_v>>>(streams, w_norm, norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), n_embd, hc_mult, b, eps, do_q8); return 0; }
int rad_llm_hc_scale_silu_inject_q8(void* s_v, const float* low_in, float* low_out, float* inject_g, void* q8_out, int low_stride, int low_rank, int hc_mult, int b, int write_q8) { int do_q8 = (write_q8 != 0 && q8_out != nullptr && (low_rank & 31) == 0) ? 1 : 0; if (do_q8) rad_cu_invalidate_xi8(q8_out); rad_llm_hc_scale_silu_inject_q8_k<<<dim3(b), dim3(256), 0, (cudaStream_t)s_v>>>(low_in, low_out, inject_g, reinterpret_cast<q8_1_blk_qm*>(q8_out), low_stride, low_rank, hc_mult, b, do_q8); return 0; }
int rad_llm_hc_mean_collapse_q8(void* s_v, const float* src, const float* gate, float* dst, void* q8_out, int n_embd, int hc_mult, int b, int write_q8) {
    int do_q8 = (write_q8 != 0 && q8_out != nullptr && (n_embd & 31) == 0) ? 1 : 0; if (do_q8) rad_cu_invalidate_xi8(q8_out);
    if (hc_mult == 4 && gate != nullptr && (n_embd & 31) == 0) { rad_llm_hc_mean_collapse_q8_f4_k<<<dim3(((n_embd >> 2) + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(src, gate, dst, reinterpret_cast<q8_1_blk_qm*>(q8_out), n_embd, b, do_q8); return 0; }
    rad_llm_hc_mean_collapse_q8_k<<<dim3((n_embd + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(src, gate, dst, reinterpret_cast<q8_1_blk_qm*>(q8_out), n_embd, hc_mult, b, do_q8);
    return 0;
}
int rad_llm_hc_inject_scalars(void* s_v, float* streams, const float* delta, const float* inject_g, int n_embd, int hc_mult, int b) { rad_llm_hc_inject_scalars_k<<<dim3((n_embd + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(streams, delta, inject_g, n_embd, hc_mult, b); return 0; }
int rad_llm_hc_inject(void* s_v, float* streams, const float* norm_buf, const float* delta, const float* inject_w, int n_embd, int hc_mult, int b) { rad_llm_hc_inject_k<<<dim3(b), dim3(256), 0, (cudaStream_t)s_v>>>(streams, norm_buf, delta, inject_w, n_embd, hc_mult, b, inject_w != nullptr ? 1 : 0); return 0; }
int rad_llm_shared_gate(void* s_v, const float* norm_buf, const float* gate_w, float* proj_out, int n_embd, int b) { rad_llm_shared_gate_k<<<dim3(b), dim3(256), 0, (cudaStream_t)s_v>>>(norm_buf, gate_w, proj_out, n_embd, b); return 0; }
int rad_llm_moe_route_topk(void* s_v, const float* logits, const float* bias, int* d_itop, float* d_wtop, int n_exp, int topk, int b, int use_sigmoid, int norm_topk, float scale) {
    if (!use_sigmoid && norm_topk && !bias && n_exp <= 512 && topk <= 16) {
        static float pf_tau = -1.0f;
        static int pf_kmin = -1;
        if (pf_tau < 0.0f) {
            const char* et = getenv("RAD_PF_MOE_TAU");
            pf_tau = (et && et[0]) ? strtof(et, nullptr) : 0.0f;
            const char* ek = getenv("RAD_PF_MOE_KMIN");
            pf_kmin = (ek && ek[0]) ? atoi(ek) : 4;
            if (pf_kmin < 1) pf_kmin = 1;
        }
        float eff_tau = (b >= 2048 && pf_tau > 0.0f) ? pf_tau : 0.0f;
        int nk = (norm_topk > 1 && norm_topk < topk) ? norm_topk : topk;
        rad_llm_moe_route_topk_fast_k<<<dim3(b), dim3(32), 0, (cudaStream_t)s_v>>>(logits, d_itop, d_wtop, n_exp, topk, b, scale, eff_tau, pf_kmin, nk);
        return 0;
    }
    rad_llm_moe_route_topk_k<<<dim3(b), dim3(256), 0, (cudaStream_t)s_v>>>(logits, bias, d_itop, d_wtop, n_exp, topk, b, use_sigmoid, norm_topk, scale);
    return 0;
}
int rad_llm_moe_gu_act_q4_0(void* s_v, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq, const int* d_itop, void* act_q8, int n_ff, int k_dim, int topk, int b, int act_kind) { rad_llm_moe_gu_act_q4_0_k<<<dim3((n_ff + 31) / 32, b * topk), dim3(256), 0, (cudaStream_t)s_v>>>(w_gate_exps, w_up_exps, reinterpret_cast<const q8_1_blk_qm*>(xq), d_itop, reinterpret_cast<q8_1_blk_qm*>(act_q8), n_ff, k_dim, topk, b, act_kind); return 0; }
int rad_llm_moe_dn_q4_0(void* s_v, const uint8_t* w_down_exps, const void* act_q8, const int* d_itop, const float* d_wtop, float* out_f32, int n_embd, int n_ff, int topk, int b) { int rpb = ((n_ff >> 5) <= 16) ? 16 : 8; rad_llm_moe_dn_q4_0_k<<<dim3((n_embd + rpb - 1) / rpb, b), dim3(256), 0, (cudaStream_t)s_v>>>(w_down_exps, reinterpret_cast<const q8_1_blk_qm*>(act_q8), d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b); return 0; }
extern "C" void rad_cu_invalidate_xi8(const void* xq);
int rad_flux_adaln_mod_q8(void* s_v, const float* x, const float* mod_vec, float* y, void* q8_out, int dim, int seq_len, float eps, int mode, int write_q8) { int do_q8 = (write_q8 != 0 && q8_out != nullptr && (dim & 31) == 0 && dim <= 8192) ? 1 : 0; if (do_q8) rad_cu_invalidate_xi8(q8_out); rad_flux_adaln_mod_q8_k<<<dim3(seq_len), dim3(256), 0, (cudaStream_t)s_v>>>(x, mod_vec, y, reinterpret_cast<q8_1_blk_qm*>(q8_out), dim, seq_len, eps, mode, do_q8); return 0; }
int rad_llm_mtp_pre_fc(void* s_v, const float* emb, const float* hid, const float* w_emb, const float* w_hid, float* out_concat, int n_embd, int b, float eps, float offset) { rad_llm_mtp_pre_fc_k<<<dim3(2, b), dim3(256), 0, (cudaStream_t)s_v>>>(emb, hid, w_emb, w_hid, out_concat, n_embd, b, eps, offset); return 0; }
int rad_llm_situ_mul(void* s_v, const float* gate, const float* up, float* out, int n, float beta) { rad_llm_situ_mul_k<<<dim3((n + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(gate, up, out, n, beta); return 0; }
int rad_llm_sample_topk_topp(void* s_v, const float* logits, int* d_out_tok, int vocab, int b, float temp, int top_k, float top_p, float min_p, uint64_t seed) { rad_llm_sample_topk_topp_k<<<dim3(b), dim3(256), 0, (cudaStream_t)s_v>>>(logits, d_out_tok, vocab, b, temp, top_k, top_p, min_p, seed); return 0; }
int rad_llm_moe_group_experts(void* s_v, const int* d_itop, int* d_act_exps, int* d_exp_offsets, int* d_exp_pairs, int* d_n_act, int n_exp, int total_pairs) { rad_llm_moe_group_experts_k<<<dim3(1), dim3(256), 0, (cudaStream_t)s_v>>>(d_itop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, n_exp, total_pairs); return 0; }

int rad_cuda_moe_gu_act_wmma_q4_0(
    void* s_v, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    void* act_q8, int n_ff, int k_dim, int topk, int gy, int act_kind);

int rad_cuda_moe_dn_wmma_q4_0(
    void* s_v, const uint8_t* w_down_exps, const void* act_q8, const float* d_wtop,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    float* out_f32, int n_embd, int n_ff, int topk, int gy, int total_pairs);

__half* rad_cuda_moe_get_slots_f16(void* s_v, int total_pairs, int n_embd, int topk);
void rad_cuda_moe_slot_reduce_f16(void* s_v, const __half* slots_f16, float* out_f32, int n_embd, int topk, int b_cnt);
int rad_cuda_ple_conv_add_par(void* s_v, const float* gv, const float* gv_normed, const float* conv_w, float* conv_state, float* streams, int hc_dim, int kern, int dil, int b);

int rad_llm_moe_gu_act_grouped_q4_0(void* s_v, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, void* act_q8, int n_ff, int k_dim, int topk, int n_exp, int total_pairs, int act_kind) {
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    if (total_pairs >= 128 && (n_ff & 63) == 0 && (k_dim & 31) == 0) {
        return rad_cuda_moe_gu_act_wmma_q4_0(s_v, w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, act_q8, n_ff, k_dim, topk, gy, act_kind);
    }
    if (total_pairs <= 16) {
        rad_llm_moe_gu_act_grouped_smallb_q4_0_k<<<dim3((n_ff + 31) / 32, gy), dim3(256), 0, (cudaStream_t)s_v>>>(
            w_gate_exps, w_up_exps, reinterpret_cast<const q8_1_blk_qm*>(xq),
            d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
            reinterpret_cast<q8_1_blk_qm*>(act_q8), n_ff, k_dim, topk, act_kind);
        return 0;
    }
    rad_llm_moe_gu_act_grouped_q4_0_k<<<dim3((n_ff + 31) / 32, gy), dim3(256), 0, (cudaStream_t)s_v>>>(
        w_gate_exps, w_up_exps, reinterpret_cast<const q8_1_blk_qm*>(xq),
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        reinterpret_cast<q8_1_blk_qm*>(act_q8), n_ff, k_dim, topk, act_kind);
    return 0;
}

int rad_llm_moe_dn_grouped_q4_0(void* s_v, const uint8_t* w_down_exps, const void* act_q8, const float* d_wtop, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, float* out_f32, int n_embd, int n_ff, int topk, int n_exp, int total_pairs) {
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    if (total_pairs >= 128 && (n_embd & 63) == 0 && (n_ff & 31) == 0) {
        return rad_cuda_moe_dn_wmma_q4_0(s_v, w_down_exps, act_q8, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, out_f32, n_embd, n_ff, topk, gy, total_pairs);
    }
    __half* slots_ptr = rad_cuda_moe_get_slots_f16(s_v, total_pairs, n_embd, topk);
    if (slots_ptr == nullptr) {
        int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
        cudaMemsetAsync(out_f32, 0, (size_t)b_tok * (size_t)n_embd * sizeof(float), (cudaStream_t)s_v);
    }
    int rows_per_blk = ((n_ff >> 5) <= 16) ? 16 : 8;
    rad_llm_moe_dn_grouped_q4_0_k<<<dim3((n_embd + rows_per_blk - 1) / rows_per_blk, gy), dim3(256), 0, (cudaStream_t)s_v>>>(
        w_down_exps, reinterpret_cast<const q8_1_blk_qm*>(act_q8), d_wtop,
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, slots_ptr, out_f32, n_embd, n_ff, topk);
    if (slots_ptr != nullptr) {
        rad_cuda_moe_slot_reduce_f16(s_v, slots_ptr, out_f32, n_embd, topk, total_pairs / topk);
    }
    return 0;
}

int rad_llm_ple_dequant_iq4nl_q8(void* s_v, const uint8_t* raw, void* q8_out, int dim, int b) {
    if (!raw || !q8_out || dim <= 0 || (dim & 31) != 0 || b <= 0) return 1;
    rad_cu_invalidate_xi8(q8_out);
    int nblk = dim >> 5;
    rad_llm_ple_dequant_iq4nl_q8_k<<<dim3(nblk, b), dim3(32), 0, (cudaStream_t)s_v>>>(
        raw, reinterpret_cast<q8_1_blk_qm*>(q8_out), nblk, b);
    return 0;
}

int rad_llm_ple_gate_val(void* s_v, const float* key_normed, const float* q_normed, const float* val, float* gv_out, int n_embd, int hc_mult, int b) {
    rad_llm_ple_gate_val_k<<<dim3(hc_mult, b), dim3(256), 0, (cudaStream_t)s_v>>>(
        key_normed, q_normed, val, gv_out, n_embd, hc_mult, b);
    return 0;
}

int rad_llm_ple_conv_add(void* s_v, const float* gv, const float* gv_normed, const float* conv_w, float* conv_state, float* streams, int hc_dim, int kern, int dil, int b) {
    if (b >= 16) {
        return rad_cuda_ple_conv_add_par(s_v, gv, gv_normed, conv_w, conv_state, streams, hc_dim, kern, dil, b);
    }
    rad_llm_ple_conv_add_k<<<dim3((hc_dim + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(
        gv, gv_normed, conv_w, conv_state, streams, hc_dim, kern, dil, b);
    return 0;
}

int rad_llm_ple_conv_add_tree(void* s_v, const float* gv, const float* gv_normed, const float* conv_w, const float* conv_state, const int* d_parent, float* streams, int hc_dim, int kern, int dil, int b) {
    rad_llm_ple_conv_add_tree_k<<<dim3((hc_dim + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(
        gv, gv_normed, conv_w, conv_state, d_parent, streams, hc_dim, kern, dil, b);
    return 0;
}

struct GdnMultiPtrs16 {
    float* p[16];
};

__global__ void rad_llm_gdn_conv_silu_multi_k(
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    GdnMultiPtrs16 conv_states,
    float* __restrict__ qkv_out,
    int conv_dim, int d_conv, int b_cnt)
{
    int u = blockIdx.y;
    int c = blockIdx.x * 256 + threadIdx.x;
    if (u >= b_cnt || c >= conv_dim) return;
    int hist = d_conv - 1;
    const float* cw = conv_w + (size_t)c * d_conv;
    float* st = conv_states.p[u];
    float xcur = qkv[(size_t)u * conv_dim + c];
    float acc = 0.0f;
    for (int k = 0; k < hist; ++k) {
        acc = fmaf(st[(size_t)k * conv_dim + c], cw[k], acc);
    }
    acc = fmaf(xcur, cw[hist], acc);
    for (int k = 0; k + 1 < hist; ++k) {
        st[(size_t)k * conv_dim + c] = st[(size_t)(k + 1) * conv_dim + c];
    }
    if (hist > 0) st[(size_t)(hist - 1) * conv_dim + c] = xcur;
    qkv_out[(size_t)u * conv_dim + c] = acc / (1.0f + expf(-acc));
}

__global__ void rad_llm_gdn_recur_multi_k(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    GdnMultiPtrs16 ssm_states,
    float* __restrict__ out,
    int n_k_heads, int n_v_heads, int head_dim, int b_cnt, float eps)
{
    int u = blockIdx.z;
    int hv = blockIdx.y;
    int sg = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + sg) * 4;
    if (u >= b_cnt || hv >= n_v_heads || row0 >= head_dim) return;
    int r1 = min(row0 + 1, head_dim - 1);
    int r2 = min(row0 + 2, head_dim - 1);
    int r3 = min(row0 + 3, head_dim - 1);
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int hk = n_k_heads < 0 ? hv / (n_v_heads / nk) : hv % nk;
    int q_dim = nk * head_dim;
    int v_dim = n_v_heads * head_dim;
    int conv_dim = q_dim * 2 + v_dim;
    float q_scale = rsqrtf((float)head_dim);
    float sa = ssm_a[hv];
    float dt_b = ssm_dt[hv];
    float* ssm_state = ssm_states.p[u];
    size_t h_off = (size_t)hv * (size_t)head_dim * (size_t)head_dim;
    float4* sp0 = reinterpret_cast<float4*>(ssm_state + h_off + (size_t)row0 * head_dim);
    float4* sp1 = reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r1 * head_dim);
    float4* sp2 = reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r2 * head_dim);
    float4* sp3 = reinterpret_cast<float4*>(ssm_state + h_off + (size_t)r3 * head_dim);
    float4 sr0 = sp0[lane], sr1 = sp1[lane], sr2 = sp2[lane], sr3 = sp3[lane];
    const float* qt = qkv_conv + (size_t)u * conv_dim;
    const float4* qh4 = reinterpret_cast<const float4*>(qt + (size_t)hk * head_dim);
    const float4* kh4 = reinterpret_cast<const float4*>(qt + (size_t)q_dim + (size_t)hk * head_dim);
    const float* vh = qt + (size_t)(q_dim * 2) + (size_t)hv * head_dim;
    float4 qv = qh4[lane];
    float4 kv = kh4[lane];
    float qq = qm_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    float kk = qm_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
    float inv_q = rsqrtf(qq + eps) * q_scale;
    float inv_k = rsqrtf(kk + eps);
    qv.x *= inv_q; qv.y *= inv_q; qv.z *= inv_q; qv.w *= inv_q;
    kv.x *= inv_k; kv.y *= inv_k; kv.z *= inv_k; kv.w *= inv_k;
    float a_in = alpha[(size_t)u * n_v_heads + hv] + dt_b;
    float sp = (a_in > 20.0f) ? a_in : logf(1.0f + expf(a_in));
    float decay = expf(sa * sp);
    float bv = 1.0f / (1.0f + expf(-beta[(size_t)u * n_v_heads + hv]));
    sr0.x *= decay; sr0.y *= decay; sr0.z *= decay; sr0.w *= decay;
    sr1.x *= decay; sr1.y *= decay; sr1.z *= decay; sr1.w *= decay;
    sr2.x *= decay; sr2.y *= decay; sr2.z *= decay; sr2.w *= decay;
    sr3.x *= decay; sr3.y *= decay; sr3.z *= decay; sr3.w *= decay;
    float km0 = qm_warp_sum(sr0.x * kv.x + sr0.y * kv.y + sr0.z * kv.z + sr0.w * kv.w);
    float km1 = qm_warp_sum(sr1.x * kv.x + sr1.y * kv.y + sr1.z * kv.z + sr1.w * kv.w);
    float km2 = qm_warp_sum(sr2.x * kv.x + sr2.y * kv.y + sr2.z * kv.z + sr2.w * kv.w);
    float km3 = qm_warp_sum(sr3.x * kv.x + sr3.y * kv.y + sr3.z * kv.z + sr3.w * kv.w);
    float4 v4 = (row0 + 3 < head_dim) ? *reinterpret_cast<const float4*>(vh + row0) : make_float4(vh[row0], vh[r1], vh[r2], vh[r3]);
    float d0 = (v4.x - km0) * bv, d1 = (v4.y - km1) * bv;
    float d2 = (v4.z - km2) * bv, d3 = (v4.w - km3) * bv;
    sr0.x = fmaf(kv.x, d0, sr0.x); sr0.y = fmaf(kv.y, d0, sr0.y); sr0.z = fmaf(kv.z, d0, sr0.z); sr0.w = fmaf(kv.w, d0, sr0.w);
    sr1.x = fmaf(kv.x, d1, sr1.x); sr1.y = fmaf(kv.y, d1, sr1.y); sr1.z = fmaf(kv.z, d1, sr1.z); sr1.w = fmaf(kv.w, d1, sr1.w);
    sr2.x = fmaf(kv.x, d2, sr2.x); sr2.y = fmaf(kv.y, d2, sr2.y); sr2.z = fmaf(kv.z, d2, sr2.z); sr2.w = fmaf(kv.w, d2, sr2.w);
    sr3.x = fmaf(kv.x, d3, sr3.x); sr3.y = fmaf(kv.y, d3, sr3.y); sr3.z = fmaf(kv.z, d3, sr3.z); sr3.w = fmaf(kv.w, d3, sr3.w);
    float y0 = qm_warp_sum(sr0.x * qv.x + sr0.y * qv.y + sr0.z * qv.z + sr0.w * qv.w);
    float y1 = qm_warp_sum(sr1.x * qv.x + sr1.y * qv.y + sr1.z * qv.z + sr1.w * qv.w);
    float y2 = qm_warp_sum(sr2.x * qv.x + sr2.y * qv.y + sr2.z * qv.z + sr2.w * qv.w);
    float y3 = qm_warp_sum(sr3.x * qv.x + sr3.y * qv.y + sr3.z * qv.z + sr3.w * qv.w);
    if (lane == 0) {
        size_t ob = ((size_t)u * n_v_heads + hv) * head_dim + row0;
        if (row0 + 3 < head_dim) *reinterpret_cast<float4*>(out + ob) = make_float4(y0, y1, y2, y3);
        else {
            out[ob] = y0;
            if (row0 + 1 < head_dim) out[ob + 1] = y1;
            if (row0 + 2 < head_dim) out[ob + 2] = y2;
        }
    }
    sp0[lane] = sr0;
    if (row0 + 1 < head_dim) sp1[lane] = sr1;
    if (row0 + 2 < head_dim) sp2[lane] = sr2;
    if (row0 + 3 < head_dim) sp3[lane] = sr3;
}

__global__ void rad_llm_gdn_norm_gate_multi_k(
    float* __restrict__ out, const float* __restrict__ z, const float* __restrict__ ssm_norm,
    int n_v_heads, int head_dim, int b_cnt, float eps)
{
    int hv = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x;
    if (hv >= n_v_heads || t >= b_cnt) return;
    size_t base = ((size_t)t * n_v_heads + hv) * head_dim;
    float4* o4 = reinterpret_cast<float4*>(out + base);
    const float4* z4 = reinterpret_cast<const float4*>(z + base);
    const float4* w4 = reinterpret_cast<const float4*>(ssm_norm);
    float4 yv = o4[lane];
    float ss = qm_warp_sum(yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w);
    float inv = rsqrtf(ss / (float)head_dim + fabsf(eps));
    float4 zv = z4[lane];
    float4 wv = w4[lane];
    float m0 = (eps < 0.0f) ? 1.0f : zv.x;
    float m1 = (eps < 0.0f) ? 1.0f : zv.y;
    float m2 = (eps < 0.0f) ? 1.0f : zv.z;
    float m3 = (eps < 0.0f) ? 1.0f : zv.w;
    o4[lane] = make_float4(
        yv.x * inv * wv.x * (m0 / (1.0f + expf(-zv.x))),
        yv.y * inv * wv.y * (m1 / (1.0f + expf(-zv.y))),
        yv.z * inv * wv.z * (m2 / (1.0f + expf(-zv.z))),
        yv.w * inv * wv.w * (m3 / (1.0f + expf(-zv.w))));
}

int rad_llm_gdn_conv_silu_multi(void* s_v, const float* qkv, const float* conv_w, float* const* conv_ptrs, float* qkv_out, int conv_dim, int d_conv, int b) {
    cudaStream_t s = (cudaStream_t)s_v;
    for (int off = 0; off < b; off += 16) {
        int cnt = (b - off > 16) ? 16 : (b - off);
        GdnMultiPtrs16 mp{};
        for (int i = 0; i < cnt; ++i) mp.p[i] = conv_ptrs[off + i];
        rad_llm_gdn_conv_silu_multi_k<<<dim3((conv_dim + 255) / 256, cnt), dim3(256), 0, s>>>(qkv + (size_t)off * conv_dim, conv_w, mp, qkv_out + (size_t)off * conv_dim, conv_dim, d_conv, cnt);
    }
    return 0;
}
int rad_cuda_gdn_recur_norm_gate_multi_128(void* s_v, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* const* ssm_ptrs, float* out, int n_k_heads, int n_v_heads, int b, float eps);
int rad_llm_gdn_recur_norm_gate_multi(void* s_v, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* const* ssm_ptrs, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps) {
    if (head_dim == 128) return rad_cuda_gdn_recur_norm_gate_multi_128(s_v, qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_ptrs, out, n_k_heads, n_v_heads, b, eps);
    cudaStream_t s = (cudaStream_t)s_v;
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads, conv_dim = nk * head_dim * 2 + n_v_heads * head_dim, v_dim = n_v_heads * head_dim;
    for (int off = 0; off < b; off += 16) {
        int cnt = (b - off > 16) ? 16 : (b - off);
        GdnMultiPtrs16 mp{};
        for (int i = 0; i < cnt; ++i) mp.p[i] = ssm_ptrs[off + i];
        rad_llm_gdn_recur_multi_k<<<dim3((head_dim + 15) / 16, n_v_heads, cnt), dim3(128), 0, s>>>(qkv_conv + (size_t)off * conv_dim, alpha + (size_t)off * n_v_heads, beta + (size_t)off * n_v_heads, ssm_a, ssm_dt, mp, out + (size_t)off * v_dim, n_k_heads, n_v_heads, head_dim, cnt, fabsf(eps));
    }
    rad_llm_gdn_norm_gate_multi_k<<<dim3(n_v_heads, b), dim3(32), 0, s>>>(out, z, ssm_norm, n_v_heads, head_dim, b, eps);
    return 0;
}
int rad_llm_ple_conv_commit(void* s_v, const float* gv_normed, const int* d_path, float* conv_state, int hc_dim, int hist, int n_acc) {
    rad_llm_ple_conv_commit_k<<<dim3((hc_dim + 255) / 256), dim3(256), 0, (cudaStream_t)s_v>>>(gv_normed, d_path, conv_state, hc_dim, hist, n_acc);
    return 0;
}
__global__ void rad_llm_shared_gate_res_hc_inject_k(const float* __restrict__ norm_buf, const float* __restrict__ gate_w, const float* __restrict__ sh_out, const float* __restrict__ moe_accum, float* __restrict__ streams, const float* __restrict__ inject_g, int n_embd, int hc_mult, int b_cnt) {
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x, n4 = n_embd >> 2;
    const float4* nr4 = reinterpret_cast<const float4*>(norm_buf + (size_t)t * n_embd), *gw4 = reinterpret_cast<const float4*>(gate_w);
    const float4* sh4 = reinterpret_cast<const float4*>(sh_out + (size_t)t * n_embd), *ma4 = reinterpret_cast<const float4*>(moe_accum + (size_t)t * n_embd);
    __shared__ float sm[8];
    float acc = 0.0f;
    for (int i = tid; i < n4; i += 256) { float4 a = nr4[i], b = gw4[i]; acc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc)))); }
    float g = 1.0f / (1.0f + expf(-qm_block_sum256(acc, sm)));
    const float* gs = inject_g + (size_t)t * hc_mult;
    float ig0 = gs[0], ig1 = hc_mult > 1 ? gs[1] : 0.0f, ig2 = hc_mult > 2 ? gs[2] : 0.0f, ig3 = hc_mult > 3 ? gs[3] : 0.0f;
    float* st = streams + (size_t)t * (size_t)(hc_mult * n_embd);
    float4 *s0 = reinterpret_cast<float4*>(st), *s1 = reinterpret_cast<float4*>(st + n_embd), *s2 = reinterpret_cast<float4*>(st + (size_t)n_embd * 2u), *s3 = reinterpret_cast<float4*>(st + (size_t)n_embd * 3u);
    for (int i = tid; i < n4; i += 256) {
        float4 shv = sh4[i], mav = ma4[i];
        float4 dv = make_float4(fmaf(g, shv.x, mav.x), fmaf(g, shv.y, mav.y), fmaf(g, shv.z, mav.z), fmaf(g, shv.w, mav.w));
        float4 v0 = s0[i]; s0[i] = make_float4(fmaf(ig0, dv.x, v0.x), fmaf(ig0, dv.y, v0.y), fmaf(ig0, dv.z, v0.z), fmaf(ig0, dv.w, v0.w));
        if (hc_mult > 1) { float4 v1 = s1[i]; s1[i] = make_float4(fmaf(ig1, dv.x, v1.x), fmaf(ig1, dv.y, v1.y), fmaf(ig1, dv.z, v1.z), fmaf(ig1, dv.w, v1.w)); }
        if (hc_mult > 2) { float4 v2 = s2[i]; s2[i] = make_float4(fmaf(ig2, dv.x, v2.x), fmaf(ig2, dv.y, v2.y), fmaf(ig2, dv.z, v2.z), fmaf(ig2, dv.w, v2.w)); }
        if (hc_mult > 3) { float4 v3 = s3[i]; s3[i] = make_float4(fmaf(ig3, dv.x, v3.x), fmaf(ig3, dv.y, v3.y), fmaf(ig3, dv.z, v3.z), fmaf(ig3, dv.w, v3.w)); }
    }
}
static __device__ __forceinline__ float qm_block_max256(float v, float* sm) {
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    v = qm_warp_max(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < 8) ? sm[lane] : 0.0f;
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 4)); x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2)); x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
        if (lane == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}
static __device__ __forceinline__ uint32_t qm_pack_i8x4(float4 o, float inv_q) {
    int q0 = max(-127, min(127, __float2int_rn(o.x * inv_q))), q1 = max(-127, min(127, __float2int_rn(o.y * inv_q)));
    int q2 = max(-127, min(127, __float2int_rn(o.z * inv_q))), q3 = max(-127, min(127, __float2int_rn(o.w * inv_q)));
    return ((uint32_t)(uint8_t)(int8_t)q0) | (((uint32_t)(uint8_t)(int8_t)q1) << 8) | (((uint32_t)(uint8_t)(int8_t)q2) << 16) | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
}

static __device__ __forceinline__ void qm_finish_xi8_smem4(
    const uint2 sm_norm[4][512], int8_t* xi8_out, float* sx_out, float row_am, float* sm, int t, int tid, int n_embd, int n4)
{
    float gm = qm_block_max256(row_am, sm);
    float inv_q = (gm > 1e-8f) ? (127.0f / gm) : 0.0f;
    if (tid == 0) sx_out[t] = gm * (1.0f / 127.0f);
    uint32_t* dx4 = reinterpret_cast<uint32_t*>(xi8_out + (size_t)t * (size_t)(4 * n_embd));
    for (int m = 0; m < 4; ++m) {
        for (int i = tid; i < n4; i += 256) {
            uint2 u = sm_norm[m][i];
            const __half2* h = reinterpret_cast<const __half2*>(&u);
            float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
            dx4[m * n4 + i] = qm_pack_i8x4(make_float4(a.x, a.y, b.x, b.y), inv_q);
        }
    }
}

static __device__ __forceinline__ void qm_finish_xi8_tok(
    const float* norm_buf, int8_t* xi8_out, float* sx_out, float row_am, float* sm,
    int t, int tid, int n_embd, int n4, int hc_mult, int norm_f16)
{
    float gm = qm_block_max256(row_am, sm);
    float inv_q = (gm > 1e-8f) ? (127.0f / gm) : 0.0f;
    if (tid == 0) sx_out[t] = gm * (1.0f / 127.0f);
    size_t tbase = (size_t)t * (size_t)(hc_mult * n_embd);
    uint32_t* dx4 = reinterpret_cast<uint32_t*>(xi8_out + tbase);
    if (norm_f16) {
        const uint2* nyh = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(norm_buf) + tbase);
        for (int i = tid; i < hc_mult * n4; i += 256) {
            uint2 u = nyh[i]; const __half2* h = reinterpret_cast<const __half2*>(&u);
            float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
            dx4[i] = qm_pack_i8x4(make_float4(a.x, a.y, b.x, b.y), inv_q);
        }
    } else {
        const float4* ny4 = reinterpret_cast<const float4*>(norm_buf + tbase);
        for (int i = tid; i < hc_mult * n4; i += 256) dx4[i] = qm_pack_i8x4(ny4[i], inv_q);
    }
}

}

template <int NK>
static __device__ __forceinline__ void qm_hc_inject_norm_body(
    float* __restrict__ streams, uint2* __restrict__ streams_bf16, const float4 dv[NK], const float* __restrict__ inject_g,
    const float* __restrict__ w_norm, float* __restrict__ norm_buf, q8_1_blk_qm* __restrict__ q8_out,
    int8_t* __restrict__ xi8_out, float* __restrict__ sx_out, float* sm,
    int t, int tid, int lane, int n_embd, int n4, int hc_mult, float eps, int write_q8, int norm_f16)
{
    float row_am = 0.0f;
    bool sm_xi8 = (NK == 2 && xi8_out != nullptr && norm_f16 != 0 && hc_mult == 4);
    __shared__ uint2 sm_norm[4][512];
    for (int m = 0; m < hc_mult; ++m) {
        size_t off = ((size_t)t * hc_mult + m) * n_embd;
        float4* x4 = reinterpret_cast<float4*>(streams + off);
        uint2* xb4 = streams_bf16 ? (streams_bf16 + (off >> 2)) : nullptr;
        const float4* w4 = reinterpret_cast<const float4*>(w_norm + (size_t)m * n_embd);
        float4* y4 = reinterpret_cast<float4*>(norm_buf + off);
        uint2* yh4 = reinterpret_cast<uint2*>(reinterpret_cast<__half*>(norm_buf) + off);
        float ig = inject_g[(size_t)t * hc_mult + m], ss = 0.0f;
        float4 vr[NK];
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            int i = tid + k * 256;
            if (i < n4) {
                float4 xv;
                if (xb4) { uint2 bu = xb4[i]; const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bu); float2 fa = __bfloat1622float2(b2[0]), fb = __bfloat1622float2(b2[1]); xv = make_float4(fa.x, fa.y, fb.x, fb.y); } else { xv = x4[i]; }
                float4 d = dv[k];
                float4 v = make_float4(fmaf(ig, d.x, xv.x), fmaf(ig, d.y, xv.y), fmaf(ig, d.z, xv.z), fmaf(ig, d.w, xv.w));
                if (xb4) { uint2 bu; __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&bu); b2[0] = __float22bfloat162_rn(make_float2(v.x, v.y)); b2[1] = __float22bfloat162_rn(make_float2(v.z, v.w)); xb4[i] = bu; } else { x4[i] = v; }
                vr[k] = v;
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
        float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)n_embd + eps);
        size_t qbase = ((size_t)t * hc_mult + m) * (size_t)(n_embd >> 5);
#pragma unroll
        for (int k = 0; k < NK; ++k) {
            int i = tid + k * 256;
            if (i < n4) {
                float4 v = vr[k], wv = w4[i];
                float4 o = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
                if (norm_f16) {
                    uint2 u; __half2* h = reinterpret_cast<__half2*>(&u);
                    h[0] = __float22half2_rn(make_float2(o.x, o.y)); h[1] = __float22half2_rn(make_float2(o.z, o.w));
                    yh4[i] = u;
                    if (sm_xi8) sm_norm[m][i] = u;
                } else { y4[i] = o; }
                if (xi8_out != nullptr) row_am = fmaxf(row_am, fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w))));
                else if (write_q8 && q8_out) qm_store_q8_1_quad(q8_out + qbase + (i >> 3), o, lane);
            }
        }
    }
    if (sm_xi8) qm_finish_xi8_smem4(sm_norm, xi8_out, sx_out, row_am, sm, t, tid, n_embd, n4);
    else if (xi8_out != nullptr) qm_finish_xi8_tok(norm_buf, xi8_out, sx_out, row_am, sm, t, tid, n_embd, n4, hc_mult, norm_f16);
}

template <int NK>
__global__ void rad_llm_hc_inject_group_rmsnorm_q8_tok_k(
    float* __restrict__ streams, uint2* __restrict__ streams_bf16, const float* __restrict__ delta, const float* __restrict__ inject_g,
    const float* __restrict__ w_norm, float* __restrict__ norm_buf, q8_1_blk_qm* __restrict__ q8_out,
    int8_t* __restrict__ xi8_out, float* __restrict__ sx_out,
    int n_embd, int hc_mult, int b_cnt, float eps, int write_q8, int norm_f16)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x, lane = tid & 31, n4 = n_embd >> 2;
    const float4* d4 = reinterpret_cast<const float4*>(delta + (size_t)t * n_embd);
    float4 dv[NK];
#pragma unroll
    for (int k = 0; k < NK; ++k) { int i = tid + k * 256; if (i < n4) dv[k] = d4[i]; }
    __shared__ float sm[8];
    qm_hc_inject_norm_body<NK>(streams, streams_bf16, dv, inject_g, w_norm, norm_buf, q8_out, xi8_out, sx_out, sm, t, tid, lane, n_embd, n4, hc_mult, eps, write_q8, norm_f16);
}

__global__ void rad_llm_hc_inject_group_rmsnorm_q8_k(
    float* __restrict__ streams, const float* __restrict__ delta, const float* __restrict__ inject_g,
    const float* __restrict__ w_norm, float* __restrict__ norm_buf, q8_1_blk_qm* __restrict__ q8_out,
    int n_embd, int hc_mult, int b_cnt, float eps, int write_q8)
{
    int m = blockIdx.x, t = blockIdx.y;
    if (m >= hc_mult || t >= b_cnt) return;
    int tid = threadIdx.x, lane = tid & 31;
    size_t off = ((size_t)t * hc_mult + m) * n_embd;
    float* x = streams + off; const float* del = delta + (size_t)t * n_embd;
    const float* w = w_norm + (size_t)m * n_embd; float* y = norm_buf + off;
    float ig = inject_g[(size_t)t * hc_mult + m];
    __shared__ float sm[8];
    float ss = 0.0f;
    for (int i = tid; i < n_embd; i += 256) { float v = fmaf(ig, del[i], x[i]); x[i] = v; ss = fmaf(v, v, ss); }
    float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)n_embd + eps);
    size_t qbase = ((size_t)t * hc_mult + m) * (size_t)(n_embd >> 5);
    for (int i = tid; i < n_embd; i += 256) {
        float v = x[i] * inv * w[i]; y[i] = v;
        if (write_q8 && q8_out) qm_store_q8_1_warp(q8_out + qbase + (i >> 5), v, lane);
    }
}

template <int NK>
__global__ void rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8_tok_k(
    const float* __restrict__ norm_in, const float* __restrict__ gate_w,
    const float* __restrict__ sh_out, const float* __restrict__ moe_accum,
    float* __restrict__ streams, uint2* __restrict__ streams_bf16, const float* __restrict__ inject_g,
    const float* __restrict__ w_next, float* __restrict__ next_norm_buf, q8_1_blk_qm* __restrict__ q8_out,
    int8_t* __restrict__ xi8_out, float* __restrict__ sx_out,
    int n_embd, int hc_mult, int b_cnt, float eps, int write_q8, int norm_f16)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x, lane = tid & 31, n4 = n_embd >> 2;
    const float4* nr4 = reinterpret_cast<const float4*>(norm_in + (size_t)t * n_embd), *gw4 = reinterpret_cast<const float4*>(gate_w);
    const float4* sh4 = reinterpret_cast<const float4*>(sh_out + (size_t)t * n_embd), *ma4 = reinterpret_cast<const float4*>(moe_accum + (size_t)t * n_embd);
    __shared__ float sm[8];
    float gacc = 0.0f;
    for (int i = tid; i < n4; i += 256) { float4 a = nr4[i], b = gw4[i]; gacc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, gacc)))); }
    float g = 1.0f / (1.0f + __expf(-qm_block_sum256(gacc, sm)));
    float4 dv[NK];
#pragma unroll
    for (int k = 0; k < NK; ++k) { int i = tid + k * 256; if (i < n4) { float4 sv = sh4[i], mv = ma4[i]; dv[k] = make_float4(fmaf(g, sv.x, mv.x), fmaf(g, sv.y, mv.y), fmaf(g, sv.z, mv.z), fmaf(g, sv.w, mv.w)); } }
    qm_hc_inject_norm_body<NK>(streams, streams_bf16, dv, inject_g, w_next, next_norm_buf, q8_out, xi8_out, sx_out, sm, t, tid, lane, n_embd, n4, hc_mult, eps, write_q8, norm_f16);
}

extern "C" {
void rad_cu_bf16_allow(const void* p); int rad_cu_bf16_consume(const void* p); int rad_cu_bf16_no_delta(); int rad_cu_bf16_suppressed(); void rad_cu_moe_slots_allow(const void* dst); const void* rad_cu_moe_slots_consume(const void* dst, int* topk_out); void rad_llm_moe_overlap_sync(void* s_v);
int rad_cuda_hc_inject_norm_fast2048(void*, float*, void*, const void*, int, const float*, const float*, void*, int8_t*, float*, int, float);
int rad_cuda_shared_gate_hc_inject_norm_fast2048(void*, const float*, const float*, const void*, int, const float*, const void*, int, float*, void*, const float*, const float*, void*, int8_t*, float*, int, float);
int rad_cuda_shared_gate_hc_inject_only_fast(void*, const float*, const float*, const void*, int, const float*, const void*, int, float*, const float*, int, int, int);

__global__ void rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8_k(const float* __restrict__ norm_in, const float* __restrict__ gate_w, const float* __restrict__ sh_out, const float* __restrict__ moe_accum, float* __restrict__ streams, const float* __restrict__ inject_g, const float* __restrict__ w_next, float* __restrict__ next_norm_buf, q8_1_blk_qm* __restrict__ q8_out, int n_embd, int hc_mult, int b_cnt, float eps, int write_q8) {
    int m = blockIdx.x, t = blockIdx.y; if (m >= hc_mult || t >= b_cnt) return;
    int tid = threadIdx.x, lane = tid & 31, n4 = n_embd >> 2;
    const float4 *nr4 = reinterpret_cast<const float4*>(norm_in + (size_t)t * n_embd), *gw4 = reinterpret_cast<const float4*>(gate_w);
    __shared__ float sm[8]; float gacc = 0.0f;
    for (int i = tid; i < n4; i += 256) { float4 a = nr4[i], b = gw4[i]; gacc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, gacc)))); }
    float g = 1.0f / (1.0f + __expf(-qm_block_sum256(gacc, sm))), ig = inject_g[(size_t)t * hc_mult + m], ss = 0.0f;
    size_t off = ((size_t)t * hc_mult + m) * n_embd; float *x = streams + off, *y = next_norm_buf + off;
    const float *sh = sh_out + (size_t)t * n_embd, *ma = moe_accum + (size_t)t * n_embd, *w = w_next + (size_t)m * n_embd;
    for (int i = tid; i < n_embd; i += 256) { float v = fmaf(ig, fmaf(g, sh[i], ma[i]), x[i]); x[i] = v; ss = fmaf(v, v, ss); }
    float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)n_embd + eps); size_t qbase = ((size_t)t * hc_mult + m) * (size_t)(n_embd >> 5);
    for (int i = tid; i < n_embd; i += 256) { float v = x[i] * inv * w[i]; y[i] = v; if (write_q8 && q8_out) qm_store_q8_1_warp(q8_out + qbase + (i >> 5), v, lane); }
}
int rad_llm_shared_gate_res_hc_inject(void* s_v, const float* norm_buf, const float* gate_w, const float* sh_out, const float* moe_accum, float* streams, const float* inject_g, int n_embd, int hc_mult, int b) {
    if ((n_embd & 3) != 0 || hc_mult > 4) return 1;
    rad_llm_moe_overlap_sync(s_v);
    int sh_bf = rad_cu_bf16_consume(sh_out), topk = 0; const void* sl = rad_cu_moe_slots_consume(moe_accum, &topk);
    if (sh_bf || sl != nullptr) return rad_cuda_shared_gate_hc_inject_only_fast(s_v, norm_buf, gate_w, sh_out, sh_bf, moe_accum, sl, topk, streams, inject_g, n_embd, hc_mult, b);
    rad_llm_shared_gate_res_hc_inject_k<<<dim3(b), dim3(256), 0, (cudaStream_t)s_v>>>(norm_buf, gate_w, sh_out, moe_accum, streams, inject_g, n_embd, hc_mult, b); return 0;
}
int rad_llm_hc_inject_group_rmsnorm_q8(void* s_v, float* streams, const float* delta, const float* inject_g, const float* w_norm, float* norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) {
    cudaStream_t s = (cudaStream_t)s_v; int d_bf = rad_cu_bf16_consume(delta);
    if (b >= 32 && hc_mult <= 4 && (n_embd & 31) == 0 && n_embd <= 4096) {
        int8_t* xi8 = nullptr; float* sx = nullptr; int nf16 = 0; cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
        bool cap = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
        if (b >= 64 && write_q8 && q8_out != nullptr && !cap && !rad_cu_bf16_no_delta() && !rad_cu_bf16_suppressed()) {
            rad_cu_alloc_xi8(q8_out, hc_mult * n_embd, b, &xi8, &sx);
            if (hc_mult == 4 && n_embd <= 2048 && (n_embd & 63) == 0) { nf16 = 1; rad_cu_set_hc_norm_f16(norm_buf); } else rad_cu_set_hc_norm_f16(nullptr);
        } else { rad_cu_invalidate_xi8(q8_out); rad_cu_set_hc_norm_f16(nullptr); }
        uint2* sb16 = reinterpret_cast<uint2*>(rad_cu_get_hc_streams_bf16(streams));
        if (n_embd == 2048 && hc_mult == 4 && nf16 && xi8 != nullptr) { void* nb = norm_buf; if (b >= 128) { if (!rad_cu_bf16_no_delta()) rad_cu_bf16_allow(delta); if (qm_hc_norm_i8_en()) { rad_cu_set_hc_norm_i8(norm_buf); nb = nullptr; } } return rad_cuda_hc_inject_norm_fast2048(s_v, streams, sb16, delta, d_bf, inject_g, w_norm, nb, xi8, sx, b, eps); }
        if (n_embd <= 2048) rad_llm_hc_inject_group_rmsnorm_q8_tok_k<2><<<dim3(b), dim3(256), 0, s>>>(streams, sb16, delta, inject_g, w_norm, norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), xi8, sx, n_embd, hc_mult, b, eps, write_q8, nf16);
        else rad_llm_hc_inject_group_rmsnorm_q8_tok_k<4><<<dim3(b), dim3(256), 0, s>>>(streams, sb16, delta, inject_g, w_norm, norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), xi8, sx, n_embd, hc_mult, b, eps, write_q8, nf16);
        return 0;
    }
    rad_cu_invalidate_xi8(q8_out); rad_cu_set_hc_norm_f16(nullptr);
    rad_llm_hc_inject_group_rmsnorm_q8_k<<<dim3(hc_mult, b), dim3(256), 0, s>>>(streams, delta, inject_g, w_norm, norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), n_embd, hc_mult, b, eps, write_q8); return 0;
}
int rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8(void* s_v, const float* norm_in, const float* gate_w, const float* sh_out, const float* moe_accum, float* streams, const float* inject_g, const float* w_next, float* next_norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) {
    if ((n_embd & 3) != 0 || hc_mult > 4) return 1;
    rad_llm_moe_overlap_sync(s_v);
    cudaStream_t s = (cudaStream_t)s_v; int sh_bf = rad_cu_bf16_consume(sh_out), topk = 0; const void* sl = rad_cu_moe_slots_consume(moe_accum, &topk);
    if (b >= 32 && (n_embd & 31) == 0 && n_embd <= 4096) {
        int8_t* xi8 = nullptr; float* sx = nullptr; int nf16 = 0; cudaStreamCaptureStatus cstat = cudaStreamCaptureStatusNone;
        bool cap = (cudaStreamIsCapturing(s, &cstat) == cudaSuccess && cstat != cudaStreamCaptureStatusNone);
        if (b >= 64 && write_q8 && q8_out != nullptr && !cap && !rad_cu_bf16_no_delta() && !rad_cu_bf16_suppressed()) {
            rad_cu_alloc_xi8(q8_out, hc_mult * n_embd, b, &xi8, &sx);
            if (hc_mult == 4 && n_embd <= 2048 && (n_embd & 63) == 0) { nf16 = 1; rad_cu_set_hc_norm_f16(next_norm_buf); } else rad_cu_set_hc_norm_f16(nullptr);
        } else { rad_cu_invalidate_xi8(q8_out); rad_cu_set_hc_norm_f16(nullptr); }
        uint2* sb16 = reinterpret_cast<uint2*>(rad_cu_get_hc_streams_bf16(streams));
        if (n_embd == 2048 && hc_mult == 4 && nf16 && xi8 != nullptr) { void* nb = next_norm_buf; if (b >= 128) { if (!rad_cu_bf16_no_delta()) rad_cu_bf16_allow(sh_out); rad_cu_moe_slots_allow(moe_accum); if (qm_hc_norm_i8_en()) { rad_cu_set_hc_norm_i8(next_norm_buf); nb = nullptr; } } return rad_cuda_shared_gate_hc_inject_norm_fast2048(s_v, norm_in, gate_w, sh_out, sh_bf, moe_accum, sl, topk, streams, sb16, inject_g, w_next, nb, xi8, sx, b, eps); }
        if (n_embd <= 2048) rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8_tok_k<2><<<dim3(b), dim3(256), 0, s>>>(norm_in, gate_w, sh_out, moe_accum, streams, sb16, inject_g, w_next, next_norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), xi8, sx, n_embd, hc_mult, b, eps, write_q8, nf16);
        else rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8_tok_k<4><<<dim3(b), dim3(256), 0, s>>>(norm_in, gate_w, sh_out, moe_accum, streams, sb16, inject_g, w_next, next_norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), xi8, sx, n_embd, hc_mult, b, eps, write_q8, nf16);
        return 0;
    }
    rad_cu_invalidate_xi8(q8_out); rad_cu_set_hc_norm_f16(nullptr);
    rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8_k<<<dim3(hc_mult, b), dim3(256), 0, s>>>(norm_in, gate_w, sh_out, moe_accum, streams, inject_g, w_next, next_norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), n_embd, hc_mult, b, eps, write_q8); return 0;
}

}

static __device__ __forceinline__ float dsv41_yarn_angle(int pos, int ri, int rope_dim, float theta, int orig_len, float factor) {
    float freq = exp2f(-((float)(2 * ri) / (float)rope_dim) * log2f(theta));
    if (orig_len > 0 && factor > 1.0f) {
        float orig_ctx = (float)orig_len;
        float inv_2logt = 0.5f / logf(theta);
        float low = fmaxf(floorf((float)rope_dim * logf(orig_ctx / (32.0f * 6.2831853f)) * inv_2logt), 0.0f);
        float high = fminf(ceilf((float)rope_dim * logf(orig_ctx / 6.2831853f) * inv_2logt), (float)(rope_dim - 1));
        float ramp = fminf(fmaxf(((float)ri - low) / fmaxf(high - low, 0.001f), 0.0f), 1.0f);
        freq = (freq / factor) * ramp + freq * (1.0f - ramp);
    }
    return (float)pos * freq;
}

__global__ void dsv41_mhc_pre_mix_k(
    const float* __restrict__ streams,
    float* __restrict__ h_coeff,
    const float* __restrict__ hc_base,
    const float* __restrict__ hc_scale,
    const float* __restrict__ prev_pre,
    const float* __restrict__ norm_w,
    float* __restrict__ next_pre,
    float* __restrict__ norm_out,
    int d,
    float rms_eps,
    float hc_eps
) {
    int mr = blockIdx.x;
    int tid = threadIdx.x;
    int d4 = d * 4;
    const float* sr = streams + (size_t)mr * d4;
    __shared__ float sm[8];
    __shared__ float s_pre[4];

    float ss4 = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        float v = sr[i];
        ss4 = fmaf(v, v, ss4);
    }
    float rsq4 = rsqrtf(qm_block_sum256(ss4, sm) / (float)d4 + rms_eps);
    if (tid < 24) {
        int sc_idx = (tid < 4) ? 0 : ((tid < 8) ? 1 : 2);
        float val = (h_coeff[(size_t)mr * 24 + tid] * rsq4) * hc_scale[sc_idx] + hc_base[tid];
        h_coeff[(size_t)mr * 24 + tid] = val;
        if (tid < 4 && next_pre) {
            next_pre[(size_t)mr * 4 + tid] = 1.0f / (1.0f + expf(-val)) + hc_eps;
        }
    }
    if (tid < 4) {
        s_pre[tid] = prev_pre ? prev_pre[(size_t)mr * 4 + tid] : ((tid == 0) ? 1.0f : 0.0f);
    }
    __syncthreads();
    float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float* yo = norm_out + (size_t)mr * d;
    float ss = 0.0f;
    for (int i = tid; i < d; i += 256) {
        float v = p0 * sr[i] + p1 * sr[d + i] + p2 * sr[2 * d + i] + p3 * sr[3 * d + i];
        yo[i] = v;
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)d + rms_eps);
    for (int i = tid; i < d; i += 256) {
        yo[i] = yo[i] * inv * norm_w[i];
    }
}

__global__ void dsv41_mhc_sinkhorn_mix_k(
    float* __restrict__ streams,
    float* __restrict__ branch_io,
    const float* __restrict__ h_coeff,
    int d,
    int sinkhorn_iters,
    float hc_eps
) {
    int mr = blockIdx.y;
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float* sr = streams + (size_t)mr * 4 * d;
    if (sinkhorn_iters < 0) {
        if (i < d) {
            float v = branch_io[(size_t)mr * d + i];
            sr[i] = v; sr[d + i] = v; sr[2 * d + i] = v; sr[3 * d + i] = v;
        }
        return;
    }
    if (sinkhorn_iters == 0) {
        if (i < d) {
            branch_io[(size_t)mr * d + i] = 0.25f * (sr[i] + sr[d + i] + sr[2 * d + i] + sr[3 * d + i]);
        }
        return;
    }
    __shared__ float s_post[4];
    __shared__ float s_res[16];
    if (tid == 0) {
        const float* hc = h_coeff + (size_t)mr * 24;
        for (int k = 0; k < 4; ++k) s_post[k] = 2.0f / (1.0f + expf(-hc[4 + k]));
        float m[4][4];
        for (int r = 0; r < 4; ++r) {
            float rmax = hc[8 + r * 4];
            for (int c = 1; c < 4; ++c) rmax = fmaxf(rmax, hc[8 + r * 4 + c]);
            float rs = 0.0f;
            for (int c = 0; c < 4; ++c) { m[r][c] = expf(hc[8 + r * 4 + c] - rmax); rs += m[r][c]; }
            float inv = 1.0f / rs;
            for (int c = 0; c < 4; ++c) m[r][c] = m[r][c] * inv + hc_eps;
        }
        for (int c = 0; c < 4; ++c) {
            float inv = 1.0f / (m[0][c] + m[1][c] + m[2][c] + m[3][c] + hc_eps);
            for (int r = 0; r < 4; ++r) m[r][c] *= inv;
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int r = 0; r < 4; ++r) {
                float inv = 1.0f / (m[r][0] + m[r][1] + m[r][2] + m[r][3] + hc_eps);
                for (int c = 0; c < 4; ++c) m[r][c] *= inv;
            }
            for (int c = 0; c < 4; ++c) {
                float inv = 1.0f / (m[0][c] + m[1][c] + m[2][c] + m[3][c] + hc_eps);
                for (int r = 0; r < 4; ++r) m[r][c] *= inv;
            }
        }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                s_res[r * 4 + c] = m[r][c];
    }
    __syncthreads();
    if (i < d) {
        float x0 = sr[i], x1 = sr[d + i], x2 = sr[2 * d + i], x3 = sr[3 * d + i];
        float b = branch_io[(size_t)mr * d + i];
        for (int r = 0; r < 4; ++r) {
            sr[r * d + i] = s_res[r] * x0 + s_res[4 + r] * x1 + s_res[8 + r] * x2 + s_res[12 + r] * x3 + s_post[r] * b;
        }
    }
}

__global__ void dsv41_engram_gate_k(
    float* __restrict__ streams,
    const float* __restrict__ kv,
    const float* __restrict__ gate_w,
    int d,
    float rms_eps
) {
    int r = blockIdx.x;
    int mr = blockIdx.y;
    int tid = threadIdx.x;
    float* sr = streams + ((size_t)mr * 4 + r) * d;
    const float* kr = kv + ((size_t)mr * 5 + r) * d;
    const float* vr = kv + ((size_t)mr * 5 + 4) * d;
    const float* gw = gate_w + (size_t)r * d;
    __shared__ float sm[8];
    float qss = 0.0f, kss = 0.0f;
    for (int i = tid; i < d; i += 256) {
        float qv = sr[i], kvv = kr[i];
        qss = fmaf(qv, qv, qss);
        kss = fmaf(kvv, kvv, kss);
    }
    float qinv = rsqrtf(qm_block_sum256(qss, sm) / (float)d + rms_eps);
    float kinv = rsqrtf(qm_block_sum256(kss, sm) / (float)d + rms_eps);
    float dot = 0.0f;
    for (int i = tid; i < d; i += 256) {
        dot = fmaf((sr[i] * qinv) * (kr[i] * kinv), gw[i], dot);
    }
    float sc = qm_block_sum256(dot, sm) * rsqrtf((float)d);
    float sc_s = copysignf(sqrtf(fmaxf(fabsf(sc), 1e-6f)), sc);
    float gate = 1.0f / (1.0f + expf(-sc_s));
    for (int i = tid; i < d; i += 256) {
        sr[i] += gate * vr[i];
    }
}

__global__ void dsv41_q_rope_k(
    float* __restrict__ q,
    int n_head, int head_dim, int rope_dim, int start_pos,
    float rope_theta, int yarn_orig, float yarn_factor
) {
    int h = blockIdx.x;
    int mr = blockIdx.y;
    int ri = threadIdx.x;
    int half_r = rope_dim >> 1;
    if (ri >= half_r) return;
    int roff = head_dim - rope_dim;
    float* qh = q + ((size_t)mr * n_head + h) * head_dim + roff;
    float ang = dsv41_yarn_angle(start_pos + mr, ri, rope_dim, rope_theta, yarn_orig, yarn_factor);
    float sn, cs;
    sincosf(ang, &sn, &cs);
    float x0 = qh[2 * ri], x1 = qh[2 * ri + 1];
    qh[2 * ri] = x0 * cs - x1 * sn;
    qh[2 * ri + 1] = x0 * sn + x1 * cs;
}

__global__ void dsv41_kv_norm_rope_store_k(
    const float* __restrict__ kv_in,
    const float* __restrict__ norm_w,
    __half* __restrict__ k_dst,
    int head_dim, int rope_dim, int start_pos, int ring,
    float rope_theta, int yarn_orig, float yarn_factor, float rms_eps
) {
    int mr = blockIdx.x;
    int tid = threadIdx.x;
    const float* xi = kv_in + (size_t)mr * head_dim;
    __shared__ float sv[512];
    __shared__ float sm[8];
    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += 256) {
        float v = xi[i];
        sv[i] = v;
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)head_dim + rms_eps);
    for (int i = tid; i < head_dim; i += 256) sv[i] = sv[i] * inv * norm_w[i];
    __syncthreads();
    int half_r = rope_dim >> 1;
    int roff = head_dim - rope_dim;
    if (tid < half_r) {
        float ang = dsv41_yarn_angle(start_pos + mr, tid, rope_dim, rope_theta, yarn_orig, yarn_factor);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float x0 = sv[roff + 2 * tid], x1 = sv[roff + 2 * tid + 1];
        sv[roff + 2 * tid] = x0 * cs - x1 * sn;
        sv[roff + 2 * tid + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    int p = (ring > 0) ? ((start_pos + mr) % ring) : (start_pos + mr);
    __half* dst = k_dst + (size_t)p * head_dim;
    for (int i = tid; i < head_dim; i += 256) dst[i] = __float2half(sv[i]);
}

__global__ void dsv41_raw_scatter_f16_k(
    const float* __restrict__ raw_kv,
    const float* __restrict__ raw_gate,
    __half* __restrict__ dst_kv,
    __half* __restrict__ dst_gate,
    int head_dim, int start_pos, int ring
) {
    int mr = blockIdx.x;
    int tid = threadIdx.x;
    int p = (start_pos + mr) % ring;
    const float* rk = raw_kv + (size_t)mr * head_dim;
    const float* rg = raw_gate + (size_t)mr * head_dim;
    __half* dk = dst_kv + (size_t)p * head_dim;
    __half* dg = dst_gate + (size_t)p * head_dim;
    for (int i = tid; i < head_dim; i += 256) {
        dk[i] = __float2half(rk[i]);
        dg[i] = __float2half(rg[i]);
    }
}

__global__ void dsv41_csa2_pair_k(
    const __half* __restrict__ raw_kv,
    const __half* __restrict__ raw_gate,
    const float* __restrict__ norm_w,
    __half* __restrict__ comp_out,
    int c_start, int raw_ring, int head_dim, int rope_dim,
    float rope_theta, int yarn_orig, float yarn_factor, float rms_eps
) {
    int c = c_start + blockIdx.x;
    int tid = threadIdx.x;
    int r0 = (2 * c) % raw_ring;
    int r1 = (2 * c + 1) % raw_ring;
    const __half* k0 = raw_kv + (size_t)r0 * head_dim;
    const __half* k1 = raw_kv + (size_t)r1 * head_dim;
    const __half* g0 = raw_gate + (size_t)r0 * head_dim;
    const __half* g1 = raw_gate + (size_t)r1 * head_dim;
    __shared__ float sv[512];
    __shared__ float sm[8];
    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += 256) {
        float sc0 = __half2float(g0[i]);
        float sc1 = __half2float(g1[i]);
        float mx = fmaxf(sc0, sc1);
        float e0 = expf(sc0 - mx);
        float e1 = expf(sc1 - mx);
        float w0 = e0 / (e0 + e1);
        float v = w0 * __half2float(k0[i]) + (1.0f - w0) * __half2float(k1[i]);
        sv[i] = v;
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)head_dim + rms_eps);
    for (int i = tid; i < head_dim; i += 256) sv[i] = sv[i] * inv * norm_w[i];
    __syncthreads();
    int half_r = rope_dim >> 1;
    int roff = head_dim - rope_dim;
    if (tid < half_r) {
        float ang = dsv41_yarn_angle(2 * c, tid, rope_dim, rope_theta, yarn_orig, yarn_factor);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        float x0 = sv[roff + 2 * tid], x1 = sv[roff + 2 * tid + 1];
        sv[roff + 2 * tid] = x0 * cs - x1 * sn;
        sv[roff + 2 * tid + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    __half* dst = comp_out + (size_t)c * head_dim;
    for (int i = tid; i < head_dim; i += 256) dst[i] = __float2half(sv[i]);
}

__global__ void dsv41_mqa_attn_k(
    const float* __restrict__ q,
    const __half* __restrict__ k_local,
    const __half* __restrict__ comp_kv,
    const float* __restrict__ sinks,
    float* __restrict__ out,
    int n_head, int head_dim, int rope_dim, int start_pos,
    int raw_ring, int swa_win, int comp_ratio,
    float rope_theta, int yarn_orig, float yarn_factor, float scale
) {
    int h = blockIdx.x;
    int mr = blockIdx.y;
    int tid = threadIdx.x;
    int seq_len = start_pos + mr + 1;
    int p_start = (swa_win > 0 && seq_len > swa_win) ? (seq_len - swa_win) : 0;
    const float* qh = q + ((size_t)mr * n_head + h) * head_dim;
    __shared__ float sm[8];
    float q0 = (2 * tid < head_dim) ? qh[2 * tid] : 0.0f;
    float q1 = (2 * tid + 1 < head_dim) ? qh[2 * tid + 1] : 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    float m_max = sinks ? sinks[h] : -1e30f;
    float l_sum = sinks ? 1.0f : 0.0f;
    for (int p = p_start; p < seq_len; ++p) {
        int pr = p % raw_ring;
        const __half* kp = k_local + (size_t)pr * head_dim;
        float k0 = (2 * tid < head_dim) ? __half2float(kp[2 * tid]) : 0.0f;
        float k1 = (2 * tid + 1 < head_dim) ? __half2float(kp[2 * tid + 1]) : 0.0f;
        float dot = qm_block_sum256(fmaf(q0, k0, q1 * k1), sm) * scale;
        float nm = fmaxf(m_max, dot);
        float alpha = expf(m_max - nm);
        float beta = expf(dot - nm);
        l_sum = l_sum * alpha + beta;
        m_max = nm;
        a0 = fmaf(a0, alpha, beta * k0);
        a1 = fmaf(a1, alpha, beta * k1);
    }
    if (comp_kv && comp_ratio > 0) {
        int n_comp = seq_len / comp_ratio;
        for (int c = 0; c < n_comp; ++c) {
            const __half* kp = comp_kv + (size_t)c * head_dim;
            float k0 = (2 * tid < head_dim) ? __half2float(kp[2 * tid]) : 0.0f;
            float k1 = (2 * tid + 1 < head_dim) ? __half2float(kp[2 * tid + 1]) : 0.0f;
            float dot = qm_block_sum256(fmaf(q0, k0, q1 * k1), sm) * scale;
            float nm = fmaxf(m_max, dot);
            float alpha = expf(m_max - nm);
            float beta = expf(dot - nm);
            l_sum = l_sum * alpha + beta;
            m_max = nm;
            a0 = fmaf(a0, alpha, beta * k0);
            a1 = fmaf(a1, alpha, beta * k1);
        }
    }
    float inv = 1.0f / fmaxf(l_sum, 1e-20f);
    float ox = a0 * inv, oy = a1 * inv;
    int roff2 = (head_dim - rope_dim) >> 1;
    if (rope_dim > 0 && tid >= roff2 && (2 * tid + 1) < head_dim) {
        float ang = dsv41_yarn_angle(start_pos + mr, tid - roff2, rope_dim, rope_theta, yarn_orig, yarn_factor);
        float sn, cs;
        sincosf(ang, &sn, &cs);
        sn = -sn;
        float rx = ox * cs - oy * sn;
        float ry = ox * sn + oy * cs;
        ox = rx; oy = ry;
    }
    float* oh = out + ((size_t)mr * n_head + h) * head_dim;
    if (2 * tid < head_dim) oh[2 * tid] = ox;
    if (2 * tid + 1 < head_dim) oh[2 * tid + 1] = oy;
}

extern "C" {

int rad_llm_dsv41_mhc_pre_mix(
    void* s_v, const float* streams, float* h_coeff, const float* hc_base, const float* hc_scale,
    const float* prev_pre, const float* norm_w, float* next_pre, float* norm_out,
    int d, int b, float rms_eps, float hc_eps
) {
    dsv41_mhc_pre_mix_k<<<dim3(b), dim3(256), 0, (cudaStream_t)s_v>>>(
        streams, h_coeff, hc_base, hc_scale, prev_pre, norm_w, next_pre, norm_out, d, rms_eps, hc_eps);
    return 0;
}

int rad_llm_dsv41_mhc_sinkhorn_mix(
    void* s_v, float* streams, float* branch_io, const float* h_coeff,
    int d, int b, int sinkhorn_iters, float hc_eps
) {
    dsv41_mhc_sinkhorn_mix_k<<<dim3((d + 255) / 256, b), dim3(256), 0, (cudaStream_t)s_v>>>(
        streams, branch_io, h_coeff, d, sinkhorn_iters, hc_eps);
    return 0;
}

int rad_llm_dsv41_engram_gate(
    void* s_v, float* streams, const float* kv, const float* gate_w,
    int d, int b, float rms_eps
) {
    dsv41_engram_gate_k<<<dim3(4, b), dim3(256), 0, (cudaStream_t)s_v>>>(
        streams, kv, gate_w, d, rms_eps);
    return 0;
}

int rad_llm_dsv41_kv_prep(
    void* s_v, float* q, const float* kv_in, const float* kv_norm_w, uint16_t* k_local_f16,
    const float* comp_kv_in, const float* comp_gate_in, uint16_t* comp_raw_kv_f16, uint16_t* comp_raw_gate_f16,
    const float* comp_norm_w, uint16_t* comp_kv_f16,
    int n_head, int head_dim, int rope_dim, int start_pos, int b, int raw_ring, int comp_ratio,
    float rope_theta, int yarn_orig, float yarn_factor, float rms_eps
) {
    cudaStream_t s = (cudaStream_t)s_v;
    if (q && rope_dim > 0) {
        dsv41_q_rope_k<<<dim3(n_head, b), dim3((rope_dim >> 1) > 32 ? (rope_dim >> 1) : 32), 0, s>>>(
            q, n_head, head_dim, rope_dim, start_pos, rope_theta, yarn_orig, yarn_factor);
    }
    if (kv_in && kv_norm_w && k_local_f16) {
        dsv41_kv_norm_rope_store_k<<<dim3(b), dim3(256), 0, s>>>(
            kv_in, kv_norm_w, reinterpret_cast<__half*>(k_local_f16),
            head_dim, rope_dim, start_pos, raw_ring, rope_theta, yarn_orig, yarn_factor, rms_eps);
    }
    if (comp_kv_in && comp_norm_w && comp_kv_f16 && comp_ratio > 0) {
        if (comp_ratio == 1) {
            dsv41_kv_norm_rope_store_k<<<dim3(b), dim3(256), 0, s>>>(
                comp_kv_in, comp_norm_w, reinterpret_cast<__half*>(comp_kv_f16),
                head_dim, rope_dim, start_pos, 0, rope_theta, yarn_orig, yarn_factor, rms_eps);
        } else if (comp_gate_in && comp_raw_kv_f16 && comp_raw_gate_f16) {
            dsv41_raw_scatter_f16_k<<<dim3(b), dim3(256), 0, s>>>(
                comp_kv_in, comp_gate_in,
                reinterpret_cast<__half*>(comp_raw_kv_f16),
                reinterpret_cast<__half*>(comp_raw_gate_f16),
                head_dim, start_pos, raw_ring);
            int cs = start_pos / 2;
            int ce = (start_pos + b) / 2;
            int np = ce - cs;
            if (np > 0) {
                dsv41_csa2_pair_k<<<dim3(np), dim3(256), 0, s>>>(
                    reinterpret_cast<const __half*>(comp_raw_kv_f16),
                    reinterpret_cast<const __half*>(comp_raw_gate_f16),
                    comp_norm_w, reinterpret_cast<__half*>(comp_kv_f16),
                    cs, raw_ring, head_dim, rope_dim, rope_theta, yarn_orig, yarn_factor, rms_eps);
            }
        }
    }
    return 0;
}

int rad_llm_dsv41_mqa_attn(
    void* s_v, const float* q, const uint16_t* k_local_f16, const uint16_t* comp_kv_f16,
    const float* sinks, float* out,
    int n_head, int head_dim, int rope_dim, int start_pos, int b, int raw_ring, int swa_win, int comp_ratio,
    float rope_theta, int yarn_orig, float yarn_factor, float scale
) {
    dsv41_mqa_attn_k<<<dim3(n_head, b), dim3(256), 0, (cudaStream_t)s_v>>>(
        q, reinterpret_cast<const __half*>(k_local_f16),
        reinterpret_cast<const __half*>(comp_kv_f16),
        sinks, out, n_head, head_dim, rope_dim, start_pos, raw_ring, swa_win, comp_ratio,
        rope_theta, yarn_orig, yarn_factor, scale);
    return 0;
}

}
