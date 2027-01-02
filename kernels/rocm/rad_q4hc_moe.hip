#include "rad_wmma_common.cuh"

struct q8_1_blk_qm {
    float d;
    int s;
    int8_t q[32];
};

static __device__ __forceinline__ size_t qm_q4_soa_row_bytes(int nblk) {
    return (size_t)nblk * 16u + (((size_t)nblk * 2u + 15u) & ~15u);
}

static __device__ __forceinline__ float qm_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

static __device__ __forceinline__ int qm_warp_isum(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

static __device__ __forceinline__ float qm_block_sum256(float v, float* sm) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = w_warp_sum32(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float wv = (lane < 8) ? sm[lane] : 0.0f;
    __syncthreads();
    wv += __shfl_xor(wv, 4, 32);
    wv += __shfl_xor(wv, 2, 32);
    wv += __shfl_xor(wv, 1, 32);
    return __shfl(wv, 0, 32);
}

static __device__ __forceinline__ float qm_dot_q4_soa_q8_1(uint4 q4, float dw, const q8_1_blk_qm& xb) {
    const int32_t* xq = reinterpret_cast<const int32_t*>(xb.q);
    int32_t s0 = 0, s1 = 0;
    s0 = rad_sudot4(false, (int32_t)(q4.x & 0x0F0F0F0Fu), true, xq[0], s0, false);
    s1 = rad_sudot4(false, (int32_t)(q4.y & 0x0F0F0F0Fu), true, xq[1], s1, false);
    s0 = rad_sudot4(false, (int32_t)(q4.z & 0x0F0F0F0Fu), true, xq[2], s0, false);
    s1 = rad_sudot4(false, (int32_t)(q4.w & 0x0F0F0F0Fu), true, xq[3], s1, false);
    s0 = rad_sudot4(false, (int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), true, xq[4], s0, false);
    s1 = rad_sudot4(false, (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), true, xq[5], s1, false);
    s0 = rad_sudot4(false, (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), true, xq[6], s0, false);
    s1 = rad_sudot4(false, (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu), true, xq[7], s1, false);
    return dw * xb.d * (float)((s0 + s1) - 8 * xb.s);
}

static __device__ __forceinline__ void qm_store_q8_1_warp(q8_1_blk_qm* dst, float v, int lane) {
    float amax = qm_warp_max(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qi = max(-127, min(127, __float2int_rn(v * inv_q)));
    int qsum = qm_warp_isum(qi);
    int q1 = __shfl_down(qi, 1, 32);
    int q2 = __shfl_down(qi, 2, 32);
    int q3 = __shfl_down(qi, 3, 32);
    int32_t p4 = w_p4i8_top((int8_t)qi, (int8_t)q1, (int8_t)q2, (int8_t)q3);
    int32_t qword = __shfl(p4, (lane - 2) << 2, 32);
    if (lane < 10) {
        int32_t w = (lane == 0) ? __float_as_int(d) : ((lane == 1) ? qsum : qword);
        reinterpret_cast<int32_t*>(dst)[lane] = w;
    }
}

static __device__ __forceinline__ void qm_store_q8_1_quad(q8_1_blk_qm* dst, float4 v, int lane) {
    int sub = lane & 7;
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor(am, 1, 32));
    am = fmaxf(am, __shfl_xor(am, 2, 32));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    float d = am / 127.0f;
    float inv_q = (am > 0.0f) ? (127.0f / am) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv_q)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv_q)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv_q)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv_q)));
    int qs = q0 + q1 + q2 + q3;
    qs += __shfl_xor(qs, 1, 32);
    qs += __shfl_xor(qs, 2, 32);
    qs += __shfl_xor(qs, 4, 32);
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
    if (n_embd == 2048) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y);
        int i0 = tid, i1 = tid + 256;
        float4 v0 = x4[i0], v1 = x4[i1];
        ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
             fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
        float inv = rsqrtf(qm_block_sum256(ss, sm) * (1.0f / 2048.0f) + eps);
        q8_1_blk_qm* qb = write_q8 ? (q8_out + ((size_t)t * (size_t)hc_mult + (size_t)m) * 64u) : nullptr;
        float4 w0 = w4[i0], w1 = w4[i1];
        float4 o0 = make_float4(v0.x * inv * w0.x, v0.y * inv * w0.y, v0.z * inv * w0.z, v0.w * inv * w0.w);
        float4 o1 = make_float4(v1.x * inv * w1.x, v1.y * inv * w1.y, v1.z * inv * w1.z, v1.w * inv * w1.w);
        y4[i0] = o0;
        y4[i1] = o1;
        if (qb != nullptr) {
            qm_store_q8_1_quad(qb + (i0 >> 3), o0, lane);
            qm_store_q8_1_quad(qb + (i1 >> 3), o1, lane);
        }
        return;
    }
    if ((n_embd & 31) == 0 && n_embd <= 4096) {
        int n4 = n_embd >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y);
        for (int i = tid; i < n4; i += 256) {
            float4 v = x4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)n_embd + eps);
        q8_1_blk_qm* qb = write_q8 ? (q8_out + ((size_t)t * (size_t)hc_mult + (size_t)m) * (size_t)(n_embd >> 5)) : nullptr;
        for (int i = tid; i < n4; i += 256) {
            float4 v = x4[i], wv = w4[i];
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
        float v = x[i] * inv * w[i];
        y[i] = v;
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

extern "C" __global__ void rad_llm_hc_mean_collapse_q8_k(
    const float* __restrict__ src,
    const float* __restrict__ gate,
    float* __restrict__ dst,
    q8_1_blk_qm* __restrict__ q8_out,
    int n_embd, int hc_mult, int b_cnt, int write_q8)
{
    int t = blockIdx.y;
    int tid = threadIdx.x;
    if (t >= b_cnt) return;
    int lane = tid & 31;
    if (hc_mult == 4 && (n_embd & 31) == 0) {
        int n4 = n_embd >> 2;
        int j4 = blockIdx.x * 256 + tid;
        if (j4 >= n4) return;
        size_t base4 = (size_t)t * (size_t)(4 * n4);
        const float4* s4 = reinterpret_cast<const float4*>(src) + base4;
        float4 o;
        if (gate != nullptr) {
            const float4* g4 = reinterpret_cast<const float4*>(gate) + base4;
            float4 s0 = s4[j4], s1 = s4[n4 + j4], s2 = s4[2 * n4 + j4], s3 = s4[3 * n4 + j4];
            float4 g0 = g4[j4], g1 = g4[n4 + j4], g2 = g4[2 * n4 + j4], g3 = g4[3 * n4 + j4];
            o.x = 0.25f * (s0.x / (1.0f + __expf(-g0.x)) + s1.x / (1.0f + __expf(-g1.x)) + s2.x / (1.0f + __expf(-g2.x)) + s3.x / (1.0f + __expf(-g3.x)));
            o.y = 0.25f * (s0.y / (1.0f + __expf(-g0.y)) + s1.y / (1.0f + __expf(-g1.y)) + s2.y / (1.0f + __expf(-g2.y)) + s3.y / (1.0f + __expf(-g3.y)));
            o.z = 0.25f * (s0.z / (1.0f + __expf(-g0.z)) + s1.z / (1.0f + __expf(-g1.z)) + s2.z / (1.0f + __expf(-g2.z)) + s3.z / (1.0f + __expf(-g3.z)));
            o.w = 0.25f * (s0.w / (1.0f + __expf(-g0.w)) + s1.w / (1.0f + __expf(-g1.w)) + s2.w / (1.0f + __expf(-g2.w)) + s3.w / (1.0f + __expf(-g3.w)));
        } else {
            float4 s0 = s4[j4], s1 = s4[n4 + j4], s2 = s4[2 * n4 + j4], s3 = s4[3 * n4 + j4];
            o.x = 0.25f * ((s0.x + s1.x) + (s2.x + s3.x));
            o.y = 0.25f * ((s0.y + s1.y) + (s2.y + s3.y));
            o.z = 0.25f * ((s0.z + s1.z) + (s2.z + s3.z));
            o.w = 0.25f * ((s0.w + s1.w) + (s2.w + s3.w));
        }
        reinterpret_cast<float4*>(dst)[(size_t)t * n4 + j4] = o;
        if (write_q8 && q8_out != nullptr) {
            qm_store_q8_1_quad(q8_out + (size_t)t * (size_t)(n_embd >> 5) + (j4 >> 3), o, lane);
        }
        return;
    }
    int j = blockIdx.x * 256 + tid;
    if (j >= n_embd) return;
    size_t base = (size_t)t * (size_t)(hc_mult * n_embd);
    float acc = 0.0f;
    if (gate != nullptr) {
        for (int m = 0; m < hc_mult; ++m) {
            size_t idx = base + (size_t)m * n_embd + j;
            acc = fmaf(src[idx], 1.0f / (1.0f + __expf(-gate[idx])), acc);
        }
    } else {
        for (int m = 0; m < hc_mult; ++m) acc += src[base + (size_t)m * n_embd + j];
    }
    float val = acc / (float)hc_mult;
    dst[(size_t)t * n_embd + j] = val;
    if (write_q8 && q8_out != nullptr) {
        qm_store_q8_1_warp(q8_out + (size_t)t * (size_t)(n_embd >> 5) + (j >> 5), val, lane);
    }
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
    int n_exp, int topk, int b_cnt, float scale)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int lane = threadIdx.x;
    const float* lr = logits + (size_t)t * n_exp;
    int n_slots = (n_exp + 31) >> 5;
    float ss[16];
    for (int j = 0; j < n_slots; ++j) {
        int idx = lane + (j << 5);
        float v = (idx < n_exp) ? lr[idx] : -1e30f;
        ss[j] = (v == v) ? v : -1e30f;
    }
    int sel_i[16];
    float sel_v[16];
    for (int k = 0; k < topk; ++k) {
        float lv = -1e30f;
        int li = (lane < n_exp) ? lane : 0;
        for (int j = 0; j < n_slots; ++j) {
            if (ss[j] > lv) { lv = ss[j]; li = lane + (j << 5); }
        }
        float bv = lv;
        int bi = li;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi < 0 || bi >= n_exp) bi = k % n_exp;
        int wlane = bi & 31;
        int wj = bi >> 5;
        if (lane == wlane && wj < n_slots) ss[wj] = -1e30f;
        if (lane == 0) { sel_i[k] = bi; sel_v[k] = bv; }
    }
    if (lane == 0) {
        float m0 = sel_v[0];
        float ssum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            sel_v[k] = expf(sel_v[k] - m0);
            ssum += sel_v[k];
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
    int wid = tid >> 5;
    int lane = tid & 31;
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
            float ov = __shfl_xor(bv, off, 32);
            int oi = __shfl_xor(bi, off, 32);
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
            if (gi < 0 || gi >= n_exp) gi = k % n_exp;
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
    __shared__ q8_1_blk_qm smx[128];
    bool use_smx = (nblk <= 128);
    if (use_smx && tid < nblk) smx[tid] = xqt[tid];
    __syncthreads();
    for (int bi = lane; bi < nblk; bi += 32) {
        q8_1_blk_qm xb = use_smx ? smx[bi] : xqt[bi];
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
        ag[j] = w_warp_sum32(ag[j]);
        au[j] = w_warp_sum32(au[j]);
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
        int tid = threadIdx.x;
        __shared__ q8_1_blk_qm sm_act[16 * 16];
        __shared__ int sm_eid[16];
        __shared__ float sm_wt[16];
        bool use_sm = (topk <= 16);
        if (use_sm) {
            if (tid < topk) {
                int pair = tok * topk + tid;
                sm_eid[tid] = d_itop[pair];
                sm_wt[tid] = d_wtop[pair];
            }
            int tot_b = topk * nblk;
            const q8_1_blk_qm* xbase = act_q8 + (size_t)(tok * topk) * nblk;
            for (int i = tid; i < tot_b; i += 256) sm_act[i] = xbase[i];
            __syncthreads();
        }
        int half_id = lane >> 4;
        int hl = lane & 15;
        int row = blockIdx.x * 16 + wid * 2 + half_id;
        if (row >= n_embd) return;
        float total = 0.0f;
        for (int s = 0; s < topk; ++s) {
            int pair = tok * topk + s;
            int eid = use_sm ? sm_eid[s] : d_itop[pair];
            float wt = use_sm ? sm_wt[s] : d_wtop[pair];
            float acc = 0.0f;
            if (hl < nblk) {
                const uint8_t* wr = w_down_exps + (size_t)eid * ebytes + (size_t)row * rbytes;
                const uint4* wq = reinterpret_cast<const uint4*>(wr);
                const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
                const q8_1_blk_qm xb = use_sm ? sm_act[s * nblk + hl] : act_q8[(size_t)pair * nblk + hl];
                acc = qm_dot_q4_soa_q8_1(wq[hl], __half2float(wd[hl]), xb);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
            total += wt * acc;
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
        total += wt * w_warp_sum32(acc);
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
            int va = __shfl_up(p_act, off, 32);
            int vo = __shfl_up(p_off, off, 32);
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

extern "C" __global__ __launch_bounds__(256, 4) void rad_llm_moe_gu_act_grouped_smallb256_q4_0_k(
    const uint8_t* __restrict__ w_gate_exps, const uint8_t* __restrict__ w_up_exps,
    const q8_1_blk_qm* __restrict__ xq, const int* __restrict__ d_act_exps,
    const int* __restrict__ d_exp_offsets, const int* __restrict__ d_exp_pairs,
    const int* __restrict__ d_n_act, q8_1_blk_qm* __restrict__ act_q8,
    int n_ff, int k_dim, int topk, int act_kind,
    const uint8_t* __restrict__ sh_wg, const uint8_t* __restrict__ sh_wu,
    q8_1_blk_qm* __restrict__ sh_act_q8, int sh_b)
{
    int n_tile = blockIdx.x, ai_raw = blockIdx.y, row_base = n_tile * 32;
    if (row_base >= n_ff) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int nblk = k_dim >> 5, ff_nblk = n_ff >> 5;
    size_t rbytes = qm_q4_soa_row_bytes(nblk);
    bool is_sh = (sh_b > 0 && ai_raw == 0);
    int p0, p1;
    const uint8_t* wg;
    const uint8_t* wu;
    q8_1_blk_qm* out_q8;
    if (is_sh) {
        p0 = 0;
        p1 = sh_b;
        wg = sh_wg;
        wu = sh_wu;
        out_q8 = sh_act_q8;
    } else {
        int ai = (sh_b > 0) ? (ai_raw - 1) : ai_raw;
        if (ai >= d_n_act[0]) return;
        int eid = d_act_exps[ai];
        p0 = d_exp_offsets[ai];
        p1 = d_exp_offsets[ai + 1];
        if (p0 >= p1) return;
        size_t ebytes = (size_t)n_ff * rbytes;
        wg = w_gate_exps + (size_t)eid * ebytes;
        wu = w_up_exps + (size_t)eid * ebytes;
        out_q8 = act_q8;
    }
    __shared__ union {
        struct {
            q8_1_blk_qm x4[4][64];
            float g[4][32];
            float u[4][32];
        } s;
        struct {
            uint4 wq[2][4][65];
            float dw[2][4][68];
            int2 xq[2][4][4][17];
            float xd[2][4][17];
            int32_t xs[2][4][17];
        } k;
        struct {
            float g[16][32];
            float u[16][32];
        } out;
    } sm;
    int wmma_min = (act_kind >> 8);
    if (wmma_min <= 0) wmma_min = 5;
    act_kind &= 0xFF;
    int tot = p1 - p0;
    if (!is_sh && tot == 1 && nblk == 64) {
        int pr0 = d_exp_pairs[p0];
        if (tid < 64) {
            sm.s.x4[0][tid] = xq[(size_t)(pr0 / topk) * 64u + tid];
        }
        __syncthreads();
        int is_up = wid >> 2;
        int w4 = wid & 3;
        const uint8_t* wb = is_up ? wu : wg;
        int rw = row_base + w4 * 8;
        const q8_1_blk_qm& xb0 = sm.s.x4[0][lane];
        const q8_1_blk_qm& xb1 = sm.s.x4[0][lane + 32];
        size_t off0_c = (size_t)min(rw, n_ff - 1) * rbytes;
        size_t off1_c = (size_t)min(rw + 1, n_ff - 1) * rbytes;
        uint4 q0a = reinterpret_cast<const uint4*>(wb + off0_c)[lane];
        uint4 q0b = reinterpret_cast<const uint4*>(wb + off0_c)[lane + 32];
        uint4 q1a = reinterpret_cast<const uint4*>(wb + off1_c)[lane];
        uint4 q1b = reinterpret_cast<const uint4*>(wb + off1_c)[lane + 32];
        __half h0a = reinterpret_cast<const __half*>(wb + off0_c + 1024u)[lane];
        __half h0b = reinterpret_cast<const __half*>(wb + off0_c + 1024u)[lane + 32];
        __half h1a = reinterpret_cast<const __half*>(wb + off1_c + 1024u)[lane];
        __half h1b = reinterpret_cast<const __half*>(wb + off1_c + 1024u)[lane + 32];
#pragma unroll 1
        for (int j = 0; j < 8; j += 2) {
            uint4 n_q0a = q0a, n_q0b = q0b, n_q1a = q1a, n_q1b = q1b;
            __half n_h0a = h0a, n_h0b = h0b, n_h1a = h1a, n_h1b = h1b;
            if (j + 2 < 8) {
                size_t off0 = (size_t)min(rw + j + 2, n_ff - 1) * rbytes;
                size_t off1 = (size_t)min(rw + j + 3, n_ff - 1) * rbytes;
                const uint4* qp0 = reinterpret_cast<const uint4*>(wb + off0);
                const __half* dp0 = reinterpret_cast<const __half*>(wb + off0 + 1024u);
                const uint4* qp1 = reinterpret_cast<const uint4*>(wb + off1);
                const __half* dp1 = reinterpret_cast<const __half*>(wb + off1 + 1024u);
                n_q0a = qp0[lane]; n_q0b = qp0[lane + 32];
                n_q1a = qp1[lane]; n_q1b = qp1[lane + 32];
                n_h0a = dp0[lane]; n_h0b = dp0[lane + 32];
                n_h1a = dp1[lane]; n_h1b = dp1[lane + 32];
            }
            float d0a = __half2float(h0a), d0b = __half2float(h0b);
            float d1a = __half2float(h1a), d1b = __half2float(h1b);
            float a0 = qm_dot_q4_soa_q8_1(q0a, d0a, xb0) + qm_dot_q4_soa_q8_1(q0b, d0b, xb1);
            float a1 = qm_dot_q4_soa_q8_1(q1a, d1a, xb0) + qm_dot_q4_soa_q8_1(q1b, d1b, xb1);
            q0a = n_q0a; q0b = n_q0b; q1a = n_q1a; q1b = n_q1b;
            h0a = n_h0a; h0b = n_h0b; h1a = n_h1a; h1b = n_h1b;
            float v0 = w_warp_sum32(a0);
            float v1 = w_warp_sum32(a1);
            if (lane == 0) {
                if (is_up) { sm.s.u[0][w4 * 8 + j] = v0; sm.s.u[0][w4 * 8 + j + 1] = v1; }
                else { sm.s.g[0][w4 * 8 + j] = v0; sm.s.g[0][w4 * 8 + j + 1] = v1; }
            }
        }
        __syncthreads();
        if (wid == 0) {
            float g = sm.s.g[0][lane], u = sm.s.u[0][lane];
            float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
            qm_store_q8_1_warp(act_q8 + (size_t)pr0 * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
        }
        return;
    }
    if (!is_sh && tot == 2 && nblk == 64) {
        int pr0 = d_exp_pairs[p0], pr1 = d_exp_pairs[p0 + 1];
        if (tid < 128) {
            int xm_i = tid >> 6;
            int xb_i = tid & 63;
            int pr = xm_i ? pr1 : pr0;
            sm.s.x4[xm_i][xb_i] = xq[(size_t)(pr / topk) * 64u + xb_i];
        }
        __syncthreads();
        int is_up = wid >> 2;
        int w4 = wid & 3;
        const uint8_t* wb = is_up ? wu : wg;
        int rw = row_base + w4 * 8;
        size_t off0_c = (size_t)min(rw, n_ff - 1) * rbytes;
        size_t off1_c = (size_t)min(rw + 1, n_ff - 1) * rbytes;
        uint4 q0a = reinterpret_cast<const uint4*>(wb + off0_c)[lane];
        uint4 q0b = reinterpret_cast<const uint4*>(wb + off0_c)[lane + 32];
        uint4 q1a = reinterpret_cast<const uint4*>(wb + off1_c)[lane];
        uint4 q1b = reinterpret_cast<const uint4*>(wb + off1_c)[lane + 32];
        __half h0a = reinterpret_cast<const __half*>(wb + off0_c + 1024u)[lane];
        __half h0b = reinterpret_cast<const __half*>(wb + off0_c + 1024u)[lane + 32];
        __half h1a = reinterpret_cast<const __half*>(wb + off1_c + 1024u)[lane];
        __half h1b = reinterpret_cast<const __half*>(wb + off1_c + 1024u)[lane + 32];
        const q8_1_blk_qm& xa0 = sm.s.x4[0][lane];
        const q8_1_blk_qm& xa1 = sm.s.x4[1][lane];
        const q8_1_blk_qm& xb0 = sm.s.x4[0][lane + 32];
        const q8_1_blk_qm& xb1 = sm.s.x4[1][lane + 32];
#pragma unroll 1
        for (int j = 0; j < 8; j += 2) {
            uint4 n_q0a = q0a, n_q0b = q0b, n_q1a = q1a, n_q1b = q1b;
            __half n_h0a = h0a, n_h0b = h0b, n_h1a = h1a, n_h1b = h1b;
            if (j + 2 < 8) {
                size_t off0 = (size_t)min(rw + j + 2, n_ff - 1) * rbytes;
                size_t off1 = (size_t)min(rw + j + 3, n_ff - 1) * rbytes;
                const uint4* qp0 = reinterpret_cast<const uint4*>(wb + off0);
                const __half* dp0 = reinterpret_cast<const __half*>(wb + off0 + 1024u);
                const uint4* qp1 = reinterpret_cast<const uint4*>(wb + off1);
                const __half* dp1 = reinterpret_cast<const __half*>(wb + off1 + 1024u);
                n_q0a = qp0[lane]; n_q0b = qp0[lane + 32];
                n_q1a = qp1[lane]; n_q1b = qp1[lane + 32];
                n_h0a = dp0[lane]; n_h0b = dp0[lane + 32];
                n_h1a = dp1[lane]; n_h1b = dp1[lane + 32];
            }
            float d0a = __half2float(h0a), d0b = __half2float(h0b);
            float d1a = __half2float(h1a), d1b = __half2float(h1b);
            float r00, r01, r10, r11;
            {
                const int32_t* p0 = reinterpret_cast<const int32_t*>(xa0.q);
                const int32_t* p1 = reinterpret_cast<const int32_t*>(xa1.q);
                int32_t s0 = 0, s1 = 0, t0 = 0, t1 = 0;
                int32_t w;
                w = (int32_t)(q0a.x & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[0], s0, false); t0 = rad_sudot4(false, w, true, p1[0], t0, false);
                w = (int32_t)(q0a.y & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[1], s1, false); t1 = rad_sudot4(false, w, true, p1[1], t1, false);
                w = (int32_t)(q0a.z & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[2], s0, false); t0 = rad_sudot4(false, w, true, p1[2], t0, false);
                w = (int32_t)(q0a.w & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[3], s1, false); t1 = rad_sudot4(false, w, true, p1[3], t1, false);
                w = (int32_t)((q0a.x >> 4) & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[4], s0, false); t0 = rad_sudot4(false, w, true, p1[4], t0, false);
                w = (int32_t)((q0a.y >> 4) & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[5], s1, false); t1 = rad_sudot4(false, w, true, p1[5], t1, false);
                w = (int32_t)((q0a.z >> 4) & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[6], s0, false); t0 = rad_sudot4(false, w, true, p1[6], t0, false);
                w = (int32_t)((q0a.w >> 4) & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[7], s1, false); t1 = rad_sudot4(false, w, true, p1[7], t1, false);
                r00 = d0a * xa0.d * (float)((s0 + s1) - 8 * xa0.s);
                r01 = d0a * xa1.d * (float)((t0 + t1) - 8 * xa1.s);
                s0 = 0; s1 = 0; t0 = 0; t1 = 0;
                w = (int32_t)(q1a.x & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[0], s0, false); t0 = rad_sudot4(false, w, true, p1[0], t0, false);
                w = (int32_t)(q1a.y & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[1], s1, false); t1 = rad_sudot4(false, w, true, p1[1], t1, false);
                w = (int32_t)(q1a.z & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[2], s0, false); t0 = rad_sudot4(false, w, true, p1[2], t0, false);
                w = (int32_t)(q1a.w & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[3], s1, false); t1 = rad_sudot4(false, w, true, p1[3], t1, false);
                w = (int32_t)((q1a.x >> 4) & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[4], s0, false); t0 = rad_sudot4(false, w, true, p1[4], t0, false);
                w = (int32_t)((q1a.y >> 4) & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[5], s1, false); t1 = rad_sudot4(false, w, true, p1[5], t1, false);
                w = (int32_t)((q1a.z >> 4) & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[6], s0, false); t0 = rad_sudot4(false, w, true, p1[6], t0, false);
                w = (int32_t)((q1a.w >> 4) & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[7], s1, false); t1 = rad_sudot4(false, w, true, p1[7], t1, false);
                r10 = d1a * xa0.d * (float)((s0 + s1) - 8 * xa0.s);
                r11 = d1a * xa1.d * (float)((t0 + t1) - 8 * xa1.s);
            }
            {
                const int32_t* p0 = reinterpret_cast<const int32_t*>(xb0.q);
                const int32_t* p1 = reinterpret_cast<const int32_t*>(xb1.q);
                int32_t s0 = 0, s1 = 0, t0 = 0, t1 = 0;
                int32_t w;
                w = (int32_t)(q0b.x & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[0], s0, false); t0 = rad_sudot4(false, w, true, p1[0], t0, false);
                w = (int32_t)(q0b.y & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[1], s1, false); t1 = rad_sudot4(false, w, true, p1[1], t1, false);
                w = (int32_t)(q0b.z & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[2], s0, false); t0 = rad_sudot4(false, w, true, p1[2], t0, false);
                w = (int32_t)(q0b.w & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[3], s1, false); t1 = rad_sudot4(false, w, true, p1[3], t1, false);
                w = (int32_t)((q0b.x >> 4) & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[4], s0, false); t0 = rad_sudot4(false, w, true, p1[4], t0, false);
                w = (int32_t)((q0b.y >> 4) & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[5], s1, false); t1 = rad_sudot4(false, w, true, p1[5], t1, false);
                w = (int32_t)((q0b.z >> 4) & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[6], s0, false); t0 = rad_sudot4(false, w, true, p1[6], t0, false);
                w = (int32_t)((q0b.w >> 4) & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[7], s1, false); t1 = rad_sudot4(false, w, true, p1[7], t1, false);
                r00 = fmaf(d0b * xb0.d, (float)((s0 + s1) - 8 * xb0.s), r00);
                r01 = fmaf(d0b * xb1.d, (float)((t0 + t1) - 8 * xb1.s), r01);
                s0 = 0; s1 = 0; t0 = 0; t1 = 0;
                w = (int32_t)(q1b.x & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[0], s0, false); t0 = rad_sudot4(false, w, true, p1[0], t0, false);
                w = (int32_t)(q1b.y & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[1], s1, false); t1 = rad_sudot4(false, w, true, p1[1], t1, false);
                w = (int32_t)(q1b.z & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[2], s0, false); t0 = rad_sudot4(false, w, true, p1[2], t0, false);
                w = (int32_t)(q1b.w & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[3], s1, false); t1 = rad_sudot4(false, w, true, p1[3], t1, false);
                w = (int32_t)((q1b.x >> 4) & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[4], s0, false); t0 = rad_sudot4(false, w, true, p1[4], t0, false);
                w = (int32_t)((q1b.y >> 4) & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[5], s1, false); t1 = rad_sudot4(false, w, true, p1[5], t1, false);
                w = (int32_t)((q1b.z >> 4) & 0x0F0F0F0Fu); s0 = rad_sudot4(false, w, true, p0[6], s0, false); t0 = rad_sudot4(false, w, true, p1[6], t0, false);
                w = (int32_t)((q1b.w >> 4) & 0x0F0F0F0Fu); s1 = rad_sudot4(false, w, true, p0[7], s1, false); t1 = rad_sudot4(false, w, true, p1[7], t1, false);
                r10 = fmaf(d1b * xb0.d, (float)((s0 + s1) - 8 * xb0.s), r10);
                r11 = fmaf(d1b * xb1.d, (float)((t0 + t1) - 8 * xb1.s), r11);
            }
            q0a = n_q0a; q0b = n_q0b; q1a = n_q1a; q1b = n_q1b;
            h0a = n_h0a; h0b = n_h0b; h1a = n_h1a; h1b = n_h1b;
            float v00 = w_warp_sum32(r00), v01 = w_warp_sum32(r01);
            float v10 = w_warp_sum32(r10), v11 = w_warp_sum32(r11);
            if (lane == 0) {
                if (is_up) {
                    sm.s.u[0][w4 * 8 + j] = v00; sm.s.u[1][w4 * 8 + j] = v01;
                    sm.s.u[0][w4 * 8 + j + 1] = v10; sm.s.u[1][w4 * 8 + j + 1] = v11;
                } else {
                    sm.s.g[0][w4 * 8 + j] = v00; sm.s.g[1][w4 * 8 + j] = v01;
                    sm.s.g[0][w4 * 8 + j + 1] = v10; sm.s.g[1][w4 * 8 + j + 1] = v11;
                }
            }
        }
        __syncthreads();
        if (wid < 2) {
            int pr = (wid == 0) ? pr0 : pr1;
            float g = sm.s.g[wid][lane], u = sm.s.u[wid][lane];
            float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
            qm_store_q8_1_warp(act_q8 + (size_t)pr * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
        }
        return;
    }
    if (!is_sh && tot == 1 && nblk < 64) {
        int pr0 = d_exp_pairs[p0];
        const q8_1_blk_qm* x0 = xq + (size_t)(pr0 / topk) * nblk;
        if (tid < nblk) sm.s.x4[0][tid] = x0[tid];
        __syncthreads();
        int is_up = wid >> 2;
        int w4 = wid & 3;
        const uint8_t* wb = is_up ? wu : wg;
        int rw = row_base + w4 * 8;
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            size_t off = (size_t)min(rw + j, n_ff - 1) * rbytes;
            const uint4* qp = reinterpret_cast<const uint4*>(wb + off);
            const __half* dp = reinterpret_cast<const __half*>(wb + off + (size_t)nblk * 16u);
            float a = 0.0f;
            for (int bi = lane; bi < nblk; bi += 32) {
                a += qm_dot_q4_soa_q8_1(qp[bi], __half2float(dp[bi]), sm.s.x4[0][bi]);
            }
            float v = w_warp_sum32(a);
            if (lane == 0) {
                if (is_up) sm.s.u[0][w4 * 8 + j] = v;
                else sm.s.g[0][w4 * 8 + j] = v;
            }
        }
        __syncthreads();
        if (wid == 0) {
            float g = sm.s.g[0][lane], u = sm.s.u[0][lane];
            float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
            qm_store_q8_1_warp(act_q8 + (size_t)pr0 * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
        }
        return;
    }
    if (!is_sh && tot >= 3 && tot < wmma_min && tot <= 4 && nblk == 64) {
        int prs[4];
        for (int m = 0; m < 4; ++m) prs[m] = (m < tot) ? d_exp_pairs[p0 + m] : d_exp_pairs[p0];
        int n_x = tot * 64;
        if (tid < n_x) {
            int xm_i = tid >> 6;
            int xb_i = tid & 63;
            sm.s.x4[xm_i][xb_i] = xq[(size_t)(prs[xm_i] / topk) * 64u + xb_i];
        }
        __syncthreads();
        int is_up = wid >> 2;
        int w4 = wid & 3;
        const uint8_t* wb = is_up ? wu : wg;
        int rw = row_base + w4 * 8;
        size_t off_c = (size_t)min(rw, n_ff - 1) * rbytes;
        uint4 qa = reinterpret_cast<const uint4*>(wb + off_c)[lane];
        uint4 qb = reinterpret_cast<const uint4*>(wb + off_c)[lane + 32];
        __half ha = reinterpret_cast<const __half*>(wb + off_c + 1024u)[lane];
        __half hb = reinterpret_cast<const __half*>(wb + off_c + 1024u)[lane + 32];
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            uint4 n_qa = qa, n_qb = qb;
            __half n_ha = ha, n_hb = hb;
            if (j + 1 < 8) {
                size_t off_n = (size_t)min(rw + j + 1, n_ff - 1) * rbytes;
                const uint4* qpn = reinterpret_cast<const uint4*>(wb + off_n);
                const __half* dpn = reinterpret_cast<const __half*>(wb + off_n + 1024u);
                n_qa = qpn[lane]; n_qb = qpn[lane + 32];
                n_ha = dpn[lane]; n_hb = dpn[lane + 32];
            }
            float da = __half2float(ha), db = __half2float(hb);
            float a[4] = {0.f, 0.f, 0.f, 0.f};
            {
                int32_t w0 = (int32_t)(qa.x & 0x0F0F0F0Fu), w1 = (int32_t)(qa.y & 0x0F0F0F0Fu);
                int32_t w2 = (int32_t)(qa.z & 0x0F0F0F0Fu), w3 = (int32_t)(qa.w & 0x0F0F0F0Fu);
                int32_t w4n = (int32_t)((qa.x >> 4) & 0x0F0F0F0Fu), w5 = (int32_t)((qa.y >> 4) & 0x0F0F0F0Fu);
                int32_t w6 = (int32_t)((qa.z >> 4) & 0x0F0F0F0Fu), w7 = (int32_t)((qa.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll 1
                for (int m = 0; m < tot; ++m) {
                    const q8_1_blk_qm& xb = sm.s.x4[m][lane];
                    const int32_t* xqi = reinterpret_cast<const int32_t*>(xb.q);
                    int32_t s0 = 0, s1 = 0;
                    s0 = rad_sudot4(false, w0, true, xqi[0], s0, false);
                    s1 = rad_sudot4(false, w1, true, xqi[1], s1, false);
                    s0 = rad_sudot4(false, w2, true, xqi[2], s0, false);
                    s1 = rad_sudot4(false, w3, true, xqi[3], s1, false);
                    s0 = rad_sudot4(false, w4n, true, xqi[4], s0, false);
                    s1 = rad_sudot4(false, w5, true, xqi[5], s1, false);
                    s0 = rad_sudot4(false, w6, true, xqi[6], s0, false);
                    s1 = rad_sudot4(false, w7, true, xqi[7], s1, false);
                    a[m] = da * xb.d * (float)((s0 + s1) - 8 * xb.s);
                }
            }
            {
                int32_t w0 = (int32_t)(qb.x & 0x0F0F0F0Fu), w1 = (int32_t)(qb.y & 0x0F0F0F0Fu);
                int32_t w2 = (int32_t)(qb.z & 0x0F0F0F0Fu), w3 = (int32_t)(qb.w & 0x0F0F0F0Fu);
                int32_t w4n = (int32_t)((qb.x >> 4) & 0x0F0F0F0Fu), w5 = (int32_t)((qb.y >> 4) & 0x0F0F0F0Fu);
                int32_t w6 = (int32_t)((qb.z >> 4) & 0x0F0F0F0Fu), w7 = (int32_t)((qb.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll 1
                for (int m = 0; m < tot; ++m) {
                    const q8_1_blk_qm& xb = sm.s.x4[m][lane + 32];
                    const int32_t* xqi = reinterpret_cast<const int32_t*>(xb.q);
                    int32_t s0 = 0, s1 = 0;
                    s0 = rad_sudot4(false, w0, true, xqi[0], s0, false);
                    s1 = rad_sudot4(false, w1, true, xqi[1], s1, false);
                    s0 = rad_sudot4(false, w2, true, xqi[2], s0, false);
                    s1 = rad_sudot4(false, w3, true, xqi[3], s1, false);
                    s0 = rad_sudot4(false, w4n, true, xqi[4], s0, false);
                    s1 = rad_sudot4(false, w5, true, xqi[5], s1, false);
                    s0 = rad_sudot4(false, w6, true, xqi[6], s0, false);
                    s1 = rad_sudot4(false, w7, true, xqi[7], s1, false);
                    a[m] = fmaf(db * xb.d, (float)((s0 + s1) - 8 * xb.s), a[m]);
                }
            }
            qa = n_qa; qb = n_qb; ha = n_ha; hb = n_hb;
            for (int m = 0; m < tot; ++m) {
                float v = w_warp_sum32(a[m]);
                if (lane == 0) {
                    if (is_up) sm.s.u[m][w4 * 8 + j] = v;
                    else sm.s.g[m][w4 * 8 + j] = v;
                }
            }
        }
        __syncthreads();
        if (wid < tot) {
            float g = sm.s.g[wid][lane], u = sm.s.u[wid][lane];
            float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
            qm_store_q8_1_warp(act_q8 + (size_t)prs[wid] * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
        }
        return;
    }
    if (!is_sh && tot >= 2 && tot < wmma_min && tot <= 4 && nblk < 64) {
        int prs[4];
        for (int m = 0; m < 4; ++m) prs[m] = (m < tot) ? d_exp_pairs[p0 + m] : d_exp_pairs[p0];
        int n_x = tot * nblk;
        if (tid < n_x) {
            int xm_i = tid / nblk;
            int xb_i = tid - xm_i * nblk;
            sm.s.x4[xm_i][xb_i] = xq[(size_t)(prs[xm_i] / topk) * nblk + xb_i];
        }
        __syncthreads();
        int is_up = wid >> 2;
        int w4 = wid & 3;
        const uint8_t* wb = is_up ? wu : wg;
        int rw = row_base + w4 * 8;
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            size_t off = (size_t)min(rw + j, n_ff - 1) * rbytes;
            const uint4* qp = reinterpret_cast<const uint4*>(wb + off);
            const __half* dp = reinterpret_cast<const __half*>(wb + off + (size_t)nblk * 16u);
            float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int bi = lane; bi < nblk; bi += 32) {
                uint4 wv = qp[bi];
                float dw = __half2float(dp[bi]);
                int32_t w0 = (int32_t)(wv.x & 0x0F0F0F0Fu), w1 = (int32_t)(wv.y & 0x0F0F0F0Fu);
                int32_t w2 = (int32_t)(wv.z & 0x0F0F0F0Fu), w3 = (int32_t)(wv.w & 0x0F0F0F0Fu);
                int32_t w4n = (int32_t)((wv.x >> 4) & 0x0F0F0F0Fu), w5 = (int32_t)((wv.y >> 4) & 0x0F0F0F0Fu);
                int32_t w6 = (int32_t)((wv.z >> 4) & 0x0F0F0F0Fu), w7 = (int32_t)((wv.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll 1
                for (int m = 0; m < tot; ++m) {
                    const q8_1_blk_qm& xb = sm.s.x4[m][bi];
                    const int32_t* xqi = reinterpret_cast<const int32_t*>(xb.q);
                    int32_t s0 = 0, s1 = 0;
                    s0 = rad_sudot4(false, w0, true, xqi[0], s0, false);
                    s1 = rad_sudot4(false, w1, true, xqi[1], s1, false);
                    s0 = rad_sudot4(false, w2, true, xqi[2], s0, false);
                    s1 = rad_sudot4(false, w3, true, xqi[3], s1, false);
                    s0 = rad_sudot4(false, w4n, true, xqi[4], s0, false);
                    s1 = rad_sudot4(false, w5, true, xqi[5], s1, false);
                    s0 = rad_sudot4(false, w6, true, xqi[6], s0, false);
                    s1 = rad_sudot4(false, w7, true, xqi[7], s1, false);
                    a[m] = fmaf(dw * xb.d, (float)((s0 + s1) - 8 * xb.s), a[m]);
                }
            }
            for (int m = 0; m < tot; ++m) {
                float v = w_warp_sum32(a[m]);
                if (lane == 0) {
                    if (is_up) sm.s.u[m][w4 * 8 + j] = v;
                    else sm.s.g[m][w4 * 8 + j] = v;
                }
            }
        }
        __syncthreads();
        if (wid < tot) {
            float g = sm.s.g[wid][lane], u = sm.s.u[wid][lane];
            float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
            qm_store_q8_1_warp(act_q8 + (size_t)prs[wid] * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
        }
        return;
    }
    __shared__ int sm_prs[16];
    __shared__ int sm_toks[16];
    int col = lane & 15;
    int half = lane >> 4;
    int r_loc = tid >> 2;
    int kb_load = tid & 3;
    int r_g = min(row_base + (r_loc & 31), n_ff - 1);
    const uint8_t* wr = ((r_loc >= 32) ? wu : wg) + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    int wk = wid >> 2;
    int wm = wid & 3;
    int m0 = wm * 16;
    bool load_x = (r_loc < 16);
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < cnt) {
            int pr = is_sh ? (cur + tid) : d_exp_pairs[cur + tid];
            sm_prs[tid] = pr;
            sm_toks[tid] = is_sh ? pr : (pr / topk);
        }
        __syncthreads();
        int t_tok = (load_x && r_loc < cnt) ? sm_toks[r_loc] : sm_toks[0];
        const q8_1_blk_qm* xr = xq + (size_t)t_tok * nblk;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint4 pw = make_uint4(0, 0, 0, 0);
        float pd = 0.0f;
        q8_1_blk_qm pxb = {};
        auto prefetch_g = [&](int b0) {
            int b = b0 + kb_load;
            if (b < nblk) {
                pw = qr[b];
                pd = __half2float(dr[b]);
                if (load_x) pxb = xr[b];
            } else {
                pw = make_uint4(0, 0, 0, 0);
                pd = 0.0f;
                if (load_x) { pxb.d = 0.0f; pxb.s = 0; }
            }
        };
        auto commit_lds = [&](int buf) {
            sm.k.wq[buf][kb_load][r_loc] = pw;
            sm.k.dw[buf][kb_load][r_loc] = pd;
            if (load_x) {
                const int32_t* xqi = reinterpret_cast<const int32_t*>(pxb.q);
                sm.k.xq[buf][kb_load][0][r_loc] = make_int2(xqi[0], xqi[1]);
                sm.k.xq[buf][kb_load][1][r_loc] = make_int2(xqi[2], xqi[3]);
                sm.k.xq[buf][kb_load][2][r_loc] = make_int2(xqi[4], xqi[5]);
                sm.k.xq[buf][kb_load][3][r_loc] = make_int2(xqi[6], xqi[7]);
                sm.k.xd[buf][kb_load][r_loc] = pxb.d;
                sm.k.xs[buf][kb_load][r_loc] = 8 * pxb.s;
            }
        };
        if (nblk > 0) {
            prefetch_g(0);
            commit_lds(0);
            __syncthreads();
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 4, ++step) {
                int cb = step & 1;
                int nb = cb ^ 1;
                if (b0 + 4 < nblk) prefetch_g(b0 + 4);
#pragma unroll
                for (int kbi = 0; kbi < 2; ++kbi) {
                    int kb = wk * 2 + kbi;
#if RAD_ROCM_IS_GFX11
                    int src_a = rad_gfx11_src_a(col);
                    uint4 q4 = sm.k.wq[cb][kb][m0 + src_a];
                    wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                    wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                    int2 xl0 = sm.k.xq[cb][kb][0][col], xl1 = sm.k.xq[cb][kb][1][col];
                    int2 xh0 = sm.k.xq[cb][kb][2][col], xh1 = sm.k.xq[cb][kb][3][col];
                    wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                    wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                    wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                    cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                    float xd0 = sm.k.xd[cb][kb][col];
                    int32_t xs0 = sm.k.xs[cb][kb][col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm.k.dw[cb][kb][m0 + half * 8 + i];
                        acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                    }
#else
                    uint2 q2 = reinterpret_cast<const uint2*>(&sm.k.wq[cb][kb][m0 + col])[half];
                    wmma_i2_v a_lo = {(int32_t)(q2.x & 0x0F0F0F0Fu), (int32_t)(q2.y & 0x0F0F0F0Fu)};
                    wmma_i2_v a_hi = {(int32_t)((q2.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q2.y >> 4) & 0x0F0F0F0Fu)};
                    int2 xl = sm.k.xq[cb][kb][half][col];
                    int2 xh = sm.k.xq[cb][kb][2 + half][col];
                    wmma_i2_v b_lo = {xl.x, xl.y};
                    wmma_i2_v b_hi = {xh.x, xh.y};
                    wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                    cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                    float xd0 = sm.k.xd[cb][kb][col];
                    int32_t xs0 = sm.k.xs[cb][kb][col];
                    const float4* dwp = reinterpret_cast<const float4*>(&sm.k.dw[cb][kb][m0 + half * 8]);
                    float4 dw0 = dwp[0], dw1 = dwp[1];
                    acc[0] = fmaf(dw0.x * xd0, (float)(cv[0] - xs0), acc[0]);
                    acc[1] = fmaf(dw0.y * xd0, (float)(cv[1] - xs0), acc[1]);
                    acc[2] = fmaf(dw0.z * xd0, (float)(cv[2] - xs0), acc[2]);
                    acc[3] = fmaf(dw0.w * xd0, (float)(cv[3] - xs0), acc[3]);
                    acc[4] = fmaf(dw1.x * xd0, (float)(cv[4] - xs0), acc[4]);
                    acc[5] = fmaf(dw1.y * xd0, (float)(cv[5] - xs0), acc[5]);
                    acc[6] = fmaf(dw1.z * xd0, (float)(cv[6] - xs0), acc[6]);
                    acc[7] = fmaf(dw1.w * xd0, (float)(cv[7] - xs0), acc[7]);
#endif
                }
                if (b0 + 4 < nblk) { commit_lds(nb); __syncthreads(); }
            }
        }
        __syncthreads();
        if (wk == 1 && col < cnt) {
            int r_w = (wm & 1) * 16 + half * 8;
            if (wm < 2) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.out.g[col][r_w + i] = acc[i];
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.out.u[col][r_w + i] = acc[i];
            }
        }
        __syncthreads();
        if (wk == 0 && col < cnt) {
            int r_w = (wm & 1) * 16 + half * 8;
            if (wm < 2) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.out.g[col][r_w + i] += acc[i];
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.out.u[col][r_w + i] += acc[i];
            }
        }
        __syncthreads();
        for (int t = wid; t < cnt; t += 8) {
            float g = sm.out.g[t][lane], u = sm.out.u[t][lane];
            float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
            qm_store_q8_1_warp(out_q8 + (size_t)sm_prs[t] * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
        }
        if (cur + 16 < p1) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void rad_llm_moe_gu_act_grouped_smallb_q4_0_k(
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
    __shared__ float sm_g[16][32];
    __shared__ float sm_u[16][32];
    __shared__ union {
        q8_1_blk_qm x4[4][64];
        struct {
            uint4 wq[2][2][64];
            float dw[2][2][64];
            int2 xq[2][2][4][18];
            float xd[2][2][16];
            int32_t xs[2][2][16];
        } k;
    } sm;
    int wmma_min = (act_kind >> 8);
    if (wmma_min <= 0) wmma_min = 5;
    act_kind &= 0xFF;
    int tot = p1 - p0;
    if (tot == 1 && nblk == 64) {
        int pr0 = d_exp_pairs[p0];
        const q8_1_blk_qm* x0 = xq + (size_t)(pr0 / topk) * 64u;
        q8_1_blk_qm xb0 = x0[lane];
        q8_1_blk_qm xb1 = x0[lane + 32];
        int rw = row_base + wid * 8;
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            size_t off = (size_t)min(rw + j, n_ff - 1) * rbytes;
            const uint4* gqp = reinterpret_cast<const uint4*>(wg + off);
            const __half* gdp = reinterpret_cast<const __half*>(wg + off + 1024u);
            const uint4* uqp = reinterpret_cast<const uint4*>(wu + off);
            const __half* udp = reinterpret_cast<const __half*>(wu + off + 1024u);
            float ag = qm_dot_q4_soa_q8_1(gqp[lane], __half2float(gdp[lane]), xb0)
                     + qm_dot_q4_soa_q8_1(gqp[lane + 32], __half2float(gdp[lane + 32]), xb1);
            float au = qm_dot_q4_soa_q8_1(uqp[lane], __half2float(udp[lane]), xb0)
                     + qm_dot_q4_soa_q8_1(uqp[lane + 32], __half2float(udp[lane + 32]), xb1);
            float vg = w_warp_sum32(ag);
            float vu = w_warp_sum32(au);
            if (lane == 0) {
                sm_g[0][wid * 8 + j] = vg;
                sm_u[0][wid * 8 + j] = vu;
            }
        }
        __syncthreads();
        if (wid == 0) {
            float g = sm_g[0][lane], u = sm_u[0][lane];
            float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
            qm_store_q8_1_warp(act_q8 + (size_t)pr0 * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
        }
        return;
    }
    if (tot == 1 && nblk < 64) {
        int pr0 = d_exp_pairs[p0];
        const q8_1_blk_qm* x0 = xq + (size_t)(pr0 / topk) * nblk;
        if (tid < nblk) sm.x4[0][tid] = x0[tid];
        __syncthreads();
        int rw = row_base + wid * 8;
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            size_t off = (size_t)min(rw + j, n_ff - 1) * rbytes;
            const uint4* gqp = reinterpret_cast<const uint4*>(wg + off);
            const __half* gdp = reinterpret_cast<const __half*>(wg + off + (size_t)nblk * 16u);
            const uint4* uqp = reinterpret_cast<const uint4*>(wu + off);
            const __half* udp = reinterpret_cast<const __half*>(wu + off + (size_t)nblk * 16u);
            float ag = 0.0f, au = 0.0f;
            for (int bi = lane; bi < nblk; bi += 32) {
                q8_1_blk_qm xb = sm.x4[0][bi];
                ag += qm_dot_q4_soa_q8_1(gqp[bi], __half2float(gdp[bi]), xb);
                au += qm_dot_q4_soa_q8_1(uqp[bi], __half2float(udp[bi]), xb);
            }
            float vg = w_warp_sum32(ag);
            float vu = w_warp_sum32(au);
            if (lane == 0) {
                sm_g[0][wid * 8 + j] = vg;
                sm_u[0][wid * 8 + j] = vu;
            }
        }
        __syncthreads();
        if (wid == 0) {
            float g = sm_g[0][lane], u = sm_u[0][lane];
            float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
            qm_store_q8_1_warp(act_q8 + (size_t)pr0 * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
        }
        return;
    }
    if (tot >= 2 && tot <= 4 && nblk <= 64) {
        int prs[4];
        for (int m = 0; m < 4; ++m) prs[m] = (m < tot) ? d_exp_pairs[p0 + m] : d_exp_pairs[p0];
        for (int m = 0; m < tot; ++m) {
            const q8_1_blk_qm* xm = xq + (size_t)(prs[m] / topk) * nblk;
            if (tid < nblk) sm.x4[m][tid] = xm[tid];
        }
        __syncthreads();
        int rw = row_base + wid * 8;
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            size_t off = (size_t)min(rw + j, n_ff - 1) * rbytes;
            const uint4* gqp = reinterpret_cast<const uint4*>(wg + off);
            const __half* gdp = reinterpret_cast<const __half*>(wg + off + (size_t)nblk * 16u);
            const uint4* uqp = reinterpret_cast<const uint4*>(wu + off);
            const __half* udp = reinterpret_cast<const __half*>(wu + off + (size_t)nblk * 16u);
            float ag[4] = {0.f, 0.f, 0.f, 0.f};
            float au[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int bi = lane; bi < nblk; bi += 32) {
                {
                    uint4 gv = gqp[bi];
                    float dg = __half2float(gdp[bi]);
                    int32_t w0 = (int32_t)(gv.x & 0x0F0F0F0Fu), w1 = (int32_t)(gv.y & 0x0F0F0F0Fu);
                    int32_t w2 = (int32_t)(gv.z & 0x0F0F0F0Fu), w3 = (int32_t)(gv.w & 0x0F0F0F0Fu);
                    int32_t w4 = (int32_t)((gv.x >> 4) & 0x0F0F0F0Fu), w5 = (int32_t)((gv.y >> 4) & 0x0F0F0F0Fu);
                    int32_t w6 = (int32_t)((gv.z >> 4) & 0x0F0F0F0Fu), w7 = (int32_t)((gv.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll 1
                    for (int m = 0; m < tot; ++m) {
                        const q8_1_blk_qm& xb = sm.x4[m][bi];
                        const int32_t* xqi = reinterpret_cast<const int32_t*>(xb.q);
                        int32_t sg = 0;
                        sg = rad_sudot4(false, w0, true, xqi[0], sg, false);
                        sg = rad_sudot4(false, w1, true, xqi[1], sg, false);
                        sg = rad_sudot4(false, w2, true, xqi[2], sg, false);
                        sg = rad_sudot4(false, w3, true, xqi[3], sg, false);
                        sg = rad_sudot4(false, w4, true, xqi[4], sg, false);
                        sg = rad_sudot4(false, w5, true, xqi[5], sg, false);
                        sg = rad_sudot4(false, w6, true, xqi[6], sg, false);
                        sg = rad_sudot4(false, w7, true, xqi[7], sg, false);
                        ag[m] = fmaf(dg * xb.d, (float)(sg - 8 * xb.s), ag[m]);
                    }
                }
                {
                    uint4 uv = uqp[bi];
                    float du = __half2float(udp[bi]);
                    int32_t w0 = (int32_t)(uv.x & 0x0F0F0F0Fu), w1 = (int32_t)(uv.y & 0x0F0F0F0Fu);
                    int32_t w2 = (int32_t)(uv.z & 0x0F0F0F0Fu), w3 = (int32_t)(uv.w & 0x0F0F0F0Fu);
                    int32_t w4 = (int32_t)((uv.x >> 4) & 0x0F0F0F0Fu), w5 = (int32_t)((uv.y >> 4) & 0x0F0F0F0Fu);
                    int32_t w6 = (int32_t)((uv.z >> 4) & 0x0F0F0F0Fu), w7 = (int32_t)((uv.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll 1
                    for (int m = 0; m < tot; ++m) {
                        const q8_1_blk_qm& xb = sm.x4[m][bi];
                        const int32_t* xqi = reinterpret_cast<const int32_t*>(xb.q);
                        int32_t su = 0;
                        su = rad_sudot4(false, w0, true, xqi[0], su, false);
                        su = rad_sudot4(false, w1, true, xqi[1], su, false);
                        su = rad_sudot4(false, w2, true, xqi[2], su, false);
                        su = rad_sudot4(false, w3, true, xqi[3], su, false);
                        su = rad_sudot4(false, w4, true, xqi[4], su, false);
                        su = rad_sudot4(false, w5, true, xqi[5], su, false);
                        su = rad_sudot4(false, w6, true, xqi[6], su, false);
                        su = rad_sudot4(false, w7, true, xqi[7], su, false);
                        au[m] = fmaf(du * xb.d, (float)(su - 8 * xb.s), au[m]);
                    }
                }
            }
            for (int m = 0; m < tot; ++m) {
                float vg = w_warp_sum32(ag[m]), vu = w_warp_sum32(au[m]);
                if (lane == 0) {
                    sm_g[m][wid * 8 + j] = vg;
                    sm_u[m][wid * 8 + j] = vu;
                }
            }
        }
        __syncthreads();
        if (wid < tot) {
            float g = sm_g[wid][lane], u = sm_u[wid][lane];
            float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
            qm_store_q8_1_warp(act_q8 + (size_t)prs[wid] * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
        }
        return;
    }
    __shared__ int sm_prs[16];
    __shared__ int sm_toks[16];
    int col = lane & 15;
    int half = lane >> 4;
    int r_loc = tid >> 1;
    int kb_load = tid & 1;
    int r_g = min(row_base + (r_loc & 31), n_ff - 1);
    const uint8_t* wr = ((r_loc >= 32) ? wu : wg) + (size_t)r_g * rbytes;
    const uint4* qr = reinterpret_cast<const uint4*>(wr);
    const __half* dr = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
    int m0 = wid * 16;
    bool load_x = (r_loc < 16);
    for (int cur = p0; cur < p1; cur += 16) {
        int cnt = min(16, p1 - cur);
        if (tid < cnt) {
            int pr = d_exp_pairs[cur + tid];
            sm_prs[tid] = pr;
            sm_toks[tid] = pr / topk;
        }
        __syncthreads();
        int t_tok = (load_x && r_loc < cnt) ? sm_toks[r_loc] : sm_toks[0];
        const q8_1_blk_qm* xr = xq + (size_t)t_tok * nblk;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint4 pw = make_uint4(0, 0, 0, 0);
        float pd = 0.0f;
        auto prefetch_g = [&](int b0) {
            int b = b0 + kb_load;
            if (b < nblk) {
                pw = qr[b];
                pd = __half2float(dr[b]);
            } else {
                pw = make_uint4(0, 0, 0, 0);
                pd = 0.0f;
            }
        };
        auto commit_lds = [&](int buf, int b0) {
            sm.k.wq[buf][kb_load][r_loc] = pw;
            sm.k.dw[buf][kb_load][r_loc] = pd;
            if (load_x) {
                int b = b0 + kb_load;
                if (b < nblk) {
                    q8_1_blk_qm xb = xr[b];
                    const int32_t* xqi = reinterpret_cast<const int32_t*>(xb.q);
                    sm.k.xq[buf][kb_load][0][r_loc] = make_int2(xqi[0], xqi[1]);
                    sm.k.xq[buf][kb_load][1][r_loc] = make_int2(xqi[2], xqi[3]);
                    sm.k.xq[buf][kb_load][2][r_loc] = make_int2(xqi[4], xqi[5]);
                    sm.k.xq[buf][kb_load][3][r_loc] = make_int2(xqi[6], xqi[7]);
                    sm.k.xd[buf][kb_load][r_loc] = xb.d;
                    sm.k.xs[buf][kb_load][r_loc] = 8 * xb.s;
                } else {
                    sm.k.xd[buf][kb_load][r_loc] = 0.0f;
                    sm.k.xs[buf][kb_load][r_loc] = 0;
                }
            }
        };
        if (nblk > 0) {
            prefetch_g(0);
            commit_lds(0, 0);
            __syncthreads();
            for (int b0 = 0, step = 0; b0 < nblk; b0 += 2, ++step) {
                int cb = step & 1;
                int nb = cb ^ 1;
                if (b0 + 2 < nblk) prefetch_g(b0 + 2);
#pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
#if RAD_ROCM_IS_GFX11
                    int src_a = rad_gfx11_src_a(col);
                    uint4 q4 = sm.k.wq[cb][kb][m0 + src_a];
                    wmma_i4_v a_lo = {(int32_t)(q4.x & 0x0F0F0F0Fu), (int32_t)(q4.y & 0x0F0F0F0Fu), (int32_t)(q4.z & 0x0F0F0F0Fu), (int32_t)(q4.w & 0x0F0F0F0Fu)};
                    wmma_i4_v a_hi = {(int32_t)((q4.x >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.y >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.z >> 4) & 0x0F0F0F0Fu), (int32_t)((q4.w >> 4) & 0x0F0F0F0Fu)};
                    int2 xl0 = sm.k.xq[cb][kb][0][col], xl1 = sm.k.xq[cb][kb][1][col];
                    int2 xh0 = sm.k.xq[cb][kb][2][col], xh1 = sm.k.xq[cb][kb][3][col];
                    wmma_i4_v b_lo = {xl0.x, xl0.y, xl1.x, xl1.y};
                    wmma_i4_v b_hi = {xh0.x, xh0.y, xh1.x, xh1.y};
                    wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_lo, b_lo, cv);
                    cv = rad_wmma_i32_16x16x16_iu8_gfx11<false, true>(a_hi, b_hi, cv);
                    float xd0 = sm.k.xd[cb][kb][col];
                    int32_t xs0 = sm.k.xs[cb][kb][col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm.k.dw[cb][kb][m0 + half * 8 + i];
                        acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                    }
#else
                    uint4 q4 = sm.k.wq[cb][kb][m0 + col];
                    uint32_t w0 = half ? q4.z : q4.x;
                    uint32_t w1 = half ? q4.w : q4.y;
                    wmma_i2_v a_lo = {(int32_t)(w0 & 0x0F0F0F0Fu), (int32_t)(w1 & 0x0F0F0F0Fu)};
                    wmma_i2_v a_hi = {(int32_t)((w0 >> 4) & 0x0F0F0F0Fu), (int32_t)((w1 >> 4) & 0x0F0F0F0Fu)};
                    int2 xl = sm.k.xq[cb][kb][half][col];
                    int2 xh = sm.k.xq[cb][kb][2 + half][col];
                    wmma_i2_v b_lo = {xl.x, xl.y};
                    wmma_i2_v b_hi = {xh.x, xh.y};
                    wmma_i8_v cv = {0, 0, 0, 0, 0, 0, 0, 0};
                    cv = rad_wmma_i32_16x16x16_iu8(false, a_lo, true, b_lo, cv, false);
                    cv = rad_wmma_i32_16x16x16_iu8(false, a_hi, true, b_hi, cv, false);
                    float xd0 = sm.k.xd[cb][kb][col];
                    int32_t xs0 = sm.k.xs[cb][kb][col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float dw_i = sm.k.dw[cb][kb][m0 + half * 8 + i];
                        acc[i] = fmaf(dw_i * xd0, (float)(cv[i] - xs0), acc[i]);
                    }
#endif
                }
                if (b0 + 2 < nblk) { commit_lds(nb, b0 + 2); __syncthreads(); }
            }
        }
        if (col < cnt) {
            int r_w = (wid & 1) * 16 + half * 8;
            if (wid < 2) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_g[col][r_w + i] = acc[i];
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) sm_u[col][r_w + i] = acc[i];
            }
        }
        __syncthreads();
        for (int t = wid; t < cnt; t += 4) {
            float g = sm_g[t][lane], u = sm_u[t][lane];
            float yv = (act_kind == 3) ? ((fminf(g, 10.0f) / (1.0f + __expf(-fminf(g, 10.0f)))) * fminf(fmaxf(u, -10.0f), 10.0f)) : ((act_kind == 1) ? (0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g))) * u) : ((g / (1.0f + __expf(-g))) * u));
            qm_store_q8_1_warp(act_q8 + (size_t)sm_prs[t] * ff_nblk + n_tile, (row_base + lane < n_ff) ? yv : 0.0f, lane);
        }
        if (cur + 16 < p1) __syncthreads();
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
            float vg0 = w_warp_sum32(ag0[m]), vu0 = w_warp_sum32(au0[m]);
            float vg1 = w_warp_sum32(ag1[m]), vu1 = w_warp_sum32(au1[m]);
            float vg2 = w_warp_sum32(ag2[m]), vu2 = w_warp_sum32(au2[m]);
            float vg3 = w_warp_sum32(ag3[m]), vu3 = w_warp_sum32(au3[m]);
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
                    for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
                    if (hl == 0) {
                        int tok = pr / topk;
                        atomicAdd(&out_f32[(size_t)tok * n_embd + row], d_wtop[pr] * acc);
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
                float v = w_warp_sum32(acc[m]);
                if (lane == 0) {
                    int pr = pairs[m];
                    int tok = pr / topk;
                    atomicAdd(&out_f32[(size_t)tok * n_embd + row], d_wtop[pr] * v);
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

__device__ __constant__ int8_t QM_IQ4NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static __device__ __forceinline__ uint64_t rocm_ple_compute_row(
    const int* __restrict__ tokens,
    const int* __restrict__ prev_tokens,
    const uint64_t* __restrict__ multipliers,
    const uint64_t* __restrict__ head_vocab_sizes,
    const uint64_t* __restrict__ head_offsets,
    int i, int h_i, int ngram_size, int heads_per_ngram, int eos_token_id)
{
    int n_prev = ngram_size - 1;
    int ord = (h_i / heads_per_ngram) + 2;
    int t0 = tokens[i];
    uint64_t mixed = (uint64_t)(int64_t)t0 * multipliers[0];
    bool cut = false;
    for (int shift = 1; shift < ord; ++shift) {
        int t;
        if (cut) {
            t = -1;
        } else if (i >= shift) {
            t = tokens[i - shift];
        } else {
            int need_back = shift - i;
            t = (need_back <= n_prev) ? prev_tokens[n_prev - need_back] : -1;
        }
        int cv;
        if (t < 0 || t == eos_token_id) {
            cut = true;
            cv = eos_token_id;
        } else {
            cv = t;
        }
        mixed ^= (uint64_t)(int64_t)cv * multipliers[shift];
    }
    return (mixed % head_vocab_sizes[h_i]) + head_offsets[h_i];
}

extern "C" __global__ void rad_rocm_ple_ngram_gather_gguf_k(
    const int* __restrict__ tokens,
    const int* __restrict__ prev_tokens,
    const uint64_t* __restrict__ multipliers,
    const uint64_t* __restrict__ head_vocab_sizes,
    const uint64_t* __restrict__ head_offsets,
    const uint8_t* __restrict__ table_dev,
    float* __restrict__ dst,
    int b_cnt, int ngram_size, int heads_per_ngram, int n_heads, int head_dim,
    int eos_token_id, int ggml_type, uint64_t table_rows, uint64_t row_bytes)
{
    int h_i = blockIdx.x;
    int tok_i = blockIdx.y;
    if (h_i >= n_heads || tok_i >= b_cnt) return;
    int tid = threadIdx.x;
    uint64_t row = rocm_ple_compute_row(
        tokens, prev_tokens, multipliers, head_vocab_sizes, head_offsets,
        tok_i, h_i, ngram_size, heads_per_ngram, eos_token_id);
    float* out = dst + ((size_t)tok_i * (size_t)n_heads + (size_t)h_i) * (size_t)head_dim;
    if (row >= table_rows) {
        for (int c = tid; c < head_dim; c += 128) out[c] = 0.0f;
        return;
    }
    const uint8_t* rb = table_dev + row * row_bytes;
    if (ggml_type == 20) {
        for (int c = tid; c < head_dim; c += 128) {
            int b = c >> 5;
            int l = c & 31;
            const uint8_t* blk = rb + (size_t)b * 18u;
            uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = __half2float(*reinterpret_cast<const __half*>(&dh));
            uint8_t by = blk[2 + (l & 15)];
            uint32_t q = (l < 16) ? ((uint32_t)by & 0xFu) : ((uint32_t)by >> 4);
            out[c] = d * (float)QM_IQ4NL_LUT[q];
        }
    } else if (ggml_type == 2) {
        for (int c = tid; c < head_dim; c += 128) {
            int b = c >> 5;
            int l = c & 31;
            const uint8_t* blk = rb + (size_t)b * 18u;
            uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = __half2float(*reinterpret_cast<const __half*>(&dh));
            uint8_t by = blk[2 + (l & 15)];
            int q = (l < 16) ? (int)(by & 0xFu) : (int)(by >> 4);
            out[c] = d * (float)(q - 8);
        }
    } else if (ggml_type == 8) {
        for (int c = tid; c < head_dim; c += 128) {
            int b = c >> 5;
            int l = c & 31;
            const uint8_t* blk = rb + (size_t)b * 34u;
            uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = __half2float(*reinterpret_cast<const __half*>(&dh));
            out[c] = d * (float)((int8_t)blk[2 + l]);
        }
    } else if (ggml_type == 30) {
        for (int c = tid; c < head_dim; c += 128) {
            const uint8_t* p = rb + (size_t)c * 2u;
            uint32_t bits = ((uint32_t)p[0] | ((uint32_t)p[1] << 8)) << 16;
            out[c] = __uint_as_float(bits);
        }
    } else if (ggml_type == 1) {
        for (int c = tid; c < head_dim; c += 128) {
            const uint8_t* p = rb + (size_t)c * 2u;
            uint16_t dh = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
            out[c] = __half2float(*reinterpret_cast<const __half*>(&dh));
        }
    } else if (ggml_type == 0) {
        for (int c = tid; c < head_dim; c += 128) {
            const uint8_t* p = rb + (size_t)c * 4u;
            uint32_t bits = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            out[c] = __uint_as_float(bits);
        }
    }
}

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

int rad_llm_hc_init(hipStream_t s, const float* x_in, float* streams, int n_embd, int hc_mult, int b) {
    rad_llm_hc_init_k<<<dim3((n_embd + 255) / 256, b), dim3(256), 0, s>>>(
        x_in, streams, n_embd, hc_mult, b);
    return 0;
}

int rad_llm_hc_group_rmsnorm(hipStream_t s, const float* streams, const float* w_norm, float* norm_buf, int n_embd, int hc_mult, int b, float eps) {
    rad_llm_hc_group_rmsnorm_k<<<dim3(hc_mult, b), dim3(256), 0, s>>>(
        streams, w_norm, norm_buf, n_embd, hc_mult, b, eps);
    return 0;
}

int rad_llm_hc_scale_silu(hipStream_t s, float* x, float scale, int n) {
    rad_llm_hc_scale_silu_k<<<dim3((n + 255) / 256), dim3(256), 0, s>>>(x, scale, n);
    return 0;
}

int rad_llm_hc_mean_collapse(hipStream_t s, const float* src, const float* gate, float* dst, int n_embd, int hc_mult, int b) {
    rad_llm_hc_mean_collapse_k<<<dim3((n_embd + 255) / 256, b), dim3(256), 0, s>>>(
        src, gate, dst, n_embd, hc_mult, b);
    return 0;
}

extern "C" void rad_rocm_invalidate_xi8(const void* xq);
extern "C" void rad_rocm_set_hc_norm_bf16(const float* p);
extern "C" int rad_rocm_w8_is_disabled();

int rad_llm_hc_group_rmsnorm_q8(hipStream_t s, const float* streams, const float* w_norm, float* norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) {
    rad_rocm_set_hc_norm_bf16(nullptr);
    int do_q8 = (write_q8 != 0 && q8_out != nullptr && (n_embd & 31) == 0) ? 1 : 0;
    if (norm_buf) rad_rocm_invalidate_xi8(norm_buf);
    if (do_q8) rad_rocm_invalidate_xi8(q8_out);
    rad_llm_hc_group_rmsnorm_q8_k<<<dim3(hc_mult, b), dim3(256), 0, s>>>(
        streams, w_norm, norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), n_embd, hc_mult, b, eps, do_q8);
    return 0;
}

int rad_llm_hc_scale_silu_inject_q8(hipStream_t s, const float* low_in, float* low_out, float* inject_g, void* q8_out, int low_stride, int low_rank, int hc_mult, int b, int write_q8) {
    int do_q8 = (write_q8 != 0 && q8_out != nullptr && (low_rank & 31) == 0) ? 1 : 0;
    if (low_out) rad_rocm_invalidate_xi8(low_out);
    if (do_q8) rad_rocm_invalidate_xi8(q8_out);
    rad_llm_hc_scale_silu_inject_q8_k<<<dim3(b), dim3(256), 0, s>>>(
        low_in, low_out, inject_g, reinterpret_cast<q8_1_blk_qm*>(q8_out), low_stride, low_rank, hc_mult, b, do_q8);
    return 0;
}

int rad_llm_hc_mean_collapse_q8(hipStream_t s, const float* src, const float* gate, float* dst, void* q8_out, int n_embd, int hc_mult, int b, int write_q8) {
    int do_q8 = (write_q8 != 0 && q8_out != nullptr && (n_embd & 31) == 0) ? 1 : 0;
    if (dst) rad_rocm_invalidate_xi8(dst);
    if (do_q8) rad_rocm_invalidate_xi8(q8_out);
    int gx = (hc_mult == 4 && (n_embd & 31) == 0) ? (((n_embd >> 2) + 255) / 256) : ((n_embd + 255) / 256);
    rad_llm_hc_mean_collapse_q8_k<<<dim3(gx, b), dim3(256), 0, s>>>(
        src, gate, dst, reinterpret_cast<q8_1_blk_qm*>(q8_out), n_embd, hc_mult, b, do_q8);
    return 0;
}

int rad_llm_hc_inject_scalars(hipStream_t s, float* streams, const float* delta, const float* inject_g, int n_embd, int hc_mult, int b) {
    rad_llm_hc_inject_scalars_k<<<dim3((n_embd + 255) / 256, b), dim3(256), 0, s>>>(
        streams, delta, inject_g, n_embd, hc_mult, b);
    return 0;
}

int rad_llm_hc_inject(hipStream_t s, float* streams, const float* norm_buf, const float* delta, const float* inject_w, int n_embd, int hc_mult, int b) {
    rad_llm_hc_inject_k<<<dim3(b), dim3(256), 0, s>>>(
        streams, norm_buf, delta, inject_w, n_embd, hc_mult, b, inject_w != nullptr ? 1 : 0);
    return 0;
}

int rad_llm_shared_gate(hipStream_t s, const float* norm_buf, const float* gate_w, float* proj_out, int n_embd, int b) {
    rad_llm_shared_gate_k<<<dim3(b), dim3(256), 0, s>>>(
        norm_buf, gate_w, proj_out, n_embd, b);
    return 0;
}

int rad_llm_moe_route_topk(hipStream_t s, const float* logits, const float* bias, int* d_itop, float* d_wtop, int n_exp, int topk, int b, int use_sigmoid, int norm_topk, float scale) {
    if (!use_sigmoid && bias == nullptr && norm_topk != 0 && n_exp <= 512 && topk <= 16) {
        rad_llm_moe_route_topk_fast_k<<<dim3(b), dim3(32), 0, s>>>(logits, d_itop, d_wtop, n_exp, topk, b, scale);
        return 0;
    }
    rad_llm_moe_route_topk_k<<<dim3(b), dim3(256), 0, s>>>(
        logits, bias, d_itop, d_wtop, n_exp, topk, b, use_sigmoid, norm_topk, scale);
    return 0;
}

int rad_llm_moe_gu_act_q4_0(hipStream_t s, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq, const int* d_itop, void* act_q8, int n_ff, int k_dim, int topk, int b, int act_kind) {
    rad_llm_moe_gu_act_q4_0_k<<<dim3((n_ff + 31) / 32, b * topk), dim3(256), 0, s>>>(
        w_gate_exps, w_up_exps, reinterpret_cast<const q8_1_blk_qm*>(xq), d_itop,
        reinterpret_cast<q8_1_blk_qm*>(act_q8), n_ff, k_dim, topk, b, act_kind);
    return 0;
}

int rad_llm_moe_dn_q4_0(hipStream_t s, const uint8_t* w_down_exps, const void* act_q8, const int* d_itop, const float* d_wtop, float* out_f32, int n_embd, int n_ff, int topk, int b) {
    int rows_per_blk = ((n_ff >> 5) <= 16) ? 16 : 8;
    rad_llm_moe_dn_q4_0_k<<<dim3((n_embd + rows_per_blk - 1) / rows_per_blk, b), dim3(256), 0, s>>>(
        w_down_exps, reinterpret_cast<const q8_1_blk_qm*>(act_q8), d_itop, d_wtop, out_f32, n_embd, n_ff, topk, b);
    return 0;
}

extern "C" void rad_rocm_invalidate_xi8(const void* xq);
extern "C" int rad_rocm_flux_adaln_m2_try(hipStream_t s, const float* x, const float* mod_vec, void* q8_out, int dim, int seq_len, float eps, int mode, int write_q8);
int rad_flux_adaln_mod_q8(hipStream_t s, const float* x, const float* mod_vec, float* y, void* q8_out, int dim, int seq_len, float eps, int mode, int write_q8) {
    int do_q8 = (write_q8 != 0 && q8_out != nullptr && (dim & 31) == 0 && dim <= 8192) ? 1 : 0;
    if ((write_q8 == 1 || write_q8 == 2) && do_q8 && (mode == 0 || mode == 2) && rad_rocm_flux_adaln_m2_try(s, x, mod_vec, q8_out, dim, seq_len, eps, mode, write_q8)) return 0;
    if (y) rad_rocm_invalidate_xi8(y);
    if (do_q8) rad_rocm_invalidate_xi8(q8_out);
    rad_flux_adaln_mod_q8_k<<<dim3(seq_len), dim3(256), 0, s>>>(
        x, mod_vec, y, reinterpret_cast<q8_1_blk_qm*>(q8_out), dim, seq_len, eps, mode, do_q8);
    return 0;
}

int rad_llm_mtp_pre_fc(hipStream_t s, const float* emb, const float* hid, const float* w_emb, const float* w_hid, float* out_concat, int n_embd, int b, float eps, float offset) {
    rad_llm_mtp_pre_fc_k<<<dim3(2, b), dim3(256), 0, s>>>(
        emb, hid, w_emb, w_hid, out_concat, n_embd, b, eps, offset);
    return 0;
}

int rad_llm_situ_mul(hipStream_t s, const float* gate, const float* up, float* out, int n, float beta) {
    rad_llm_situ_mul_k<<<dim3((n + 255) / 256), dim3(256), 0, s>>>(gate, up, out, n, beta);
    return 0;
}

int rad_llm_moe_group_experts(hipStream_t s, const int* d_itop, int* d_act_exps, int* d_exp_offsets, int* d_exp_pairs, int* d_n_act, int n_exp, int total_pairs) {
    rad_llm_moe_group_experts_k<<<dim3(1), dim3(256), 0, s>>>(
        d_itop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, n_exp, total_pairs);
    return 0;
}

int rad_rocm_moe_gu_act_grouped_wmma(hipStream_t s, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, void* act_q8, int n_ff, int k_dim, int topk, int n_exp, int total_pairs, int act_kind);
int rad_rocm_moe_dn_grouped_wmma(hipStream_t s, const uint8_t* w_down_exps, const void* act_q8, const float* d_wtop, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, float* out_f32, int n_embd, int n_ff, int topk, int n_exp, int total_pairs, int use_wmma);

static int rocm_moe_wmma_min_b() {
    static int v = -1;
    if (v < 0) {
        const char* ev = getenv("RAD_MOE_WMMA_MIN_B");
        int parsed = (ev && ev[0]) ? atoi(ev) : 128;
        v = (parsed >= 32) ? parsed : 32;
    }
    return v;
}

int rad_llm_moe_gu_act_grouped_q4_0(hipStream_t s, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, void* act_q8, int n_ff, int k_dim, int topk, int n_exp, int total_pairs, int act_kind) {
    int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
    int min_b = rocm_moe_wmma_min_b();
    if (b_tok >= min_b && (n_ff & 31) == 0 && (k_dim & 31) == 0) {
        return rad_rocm_moe_gu_act_grouped_wmma(s, w_gate_exps, w_up_exps, xq, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, act_q8, n_ff, k_dim, topk, n_exp, total_pairs, act_kind);
    }
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    if (b_tok < min_b) {
        static int sb256 = -1;
        if (sb256 < 0) {
            const char* ev = getenv("RAD_MOE_SB256");
            sb256 = (ev && ev[0] == '0') ? 0 : 1;
        }
        if (sb256) {
            static int sb_wm = -1;
            if (sb_wm < 0) {
                const char* ev = getenv("RAD_MOE_SB_WMMA_MIN");
                sb_wm = (ev && ev[0]) ? atoi(ev) : 3;
                if (sb_wm < 2 || sb_wm > 5) sb_wm = 3;
            }
            rad_llm_moe_gu_act_grouped_smallb256_q4_0_k<<<dim3((n_ff + 31) / 32, gy), dim3(256), 0, s>>>(
                w_gate_exps, w_up_exps, reinterpret_cast<const q8_1_blk_qm*>(xq),
                d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                reinterpret_cast<q8_1_blk_qm*>(act_q8), n_ff, k_dim, topk, (act_kind & 0xFF) | (sb_wm << 8),
                nullptr, nullptr, nullptr, 0);
        } else {
            rad_llm_moe_gu_act_grouped_smallb_q4_0_k<<<dim3((n_ff + 31) / 32, gy), dim3(128), 0, s>>>(
                w_gate_exps, w_up_exps, reinterpret_cast<const q8_1_blk_qm*>(xq),
                d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
                reinterpret_cast<q8_1_blk_qm*>(act_q8), n_ff, k_dim, topk, act_kind);
        }
        return 0;
    }
    rad_llm_moe_gu_act_grouped_q4_0_k<<<dim3((n_ff + 31) / 32, gy), dim3(256), 0, s>>>(
        w_gate_exps, w_up_exps, reinterpret_cast<const q8_1_blk_qm*>(xq),
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        reinterpret_cast<q8_1_blk_qm*>(act_q8), n_ff, k_dim, topk, act_kind);
    return 0;
}

extern "C" int rad_llm_moe_gu_act_grouped_sh_q4_0(
    hipStream_t s, const uint8_t* w_gate_exps, const uint8_t* w_up_exps, const void* xq,
    const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act,
    void* act_q8, int n_ff, int k_dim, int topk, int n_exp, int total_pairs, int act_kind,
    const uint8_t* sh_wg, const uint8_t* sh_wu, void* sh_act_q8, int sh_b)
{
    int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
    int min_b = rocm_moe_wmma_min_b();
    if (b_tok < 2 || b_tok >= min_b || !sh_wg || !sh_wu || !sh_act_q8 || sh_b <= 0 || (n_ff & 31) != 0 || (k_dim & 31) != 0) {
        return 1;
    }
    static int fuse_sh = -1;
    if (fuse_sh < 0) {
        const char* ev = getenv("RAD_MOE_FUSE_SHARED");
        fuse_sh = (ev && ev[0] == '0') ? 0 : 1;
    }
    if (!fuse_sh) return 1;
    static int sb_wm_sh = -1;
    if (sb_wm_sh < 0) {
        const char* ev = getenv("RAD_MOE_SB_WMMA_MIN");
        sb_wm_sh = (ev && ev[0]) ? atoi(ev) : 3;
        if (sb_wm_sh < 2 || sb_wm_sh > 5) sb_wm_sh = 3;
    }
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    rad_llm_moe_gu_act_grouped_smallb256_q4_0_k<<<dim3((n_ff + 31) / 32, gy + 1), dim3(256), 0, s>>>(
        w_gate_exps, w_up_exps, reinterpret_cast<const q8_1_blk_qm*>(xq),
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act,
        reinterpret_cast<q8_1_blk_qm*>(act_q8), n_ff, k_dim, topk, (act_kind & 0xFF) | (sb_wm_sh << 8),
        sh_wg, sh_wu, reinterpret_cast<q8_1_blk_qm*>(sh_act_q8), sh_b);
    return 0;
}

int rad_llm_moe_dn_grouped_q4_0(hipStream_t s, const uint8_t* w_down_exps, const void* act_q8, const float* d_wtop, const int* d_act_exps, const int* d_exp_offsets, const int* d_exp_pairs, const int* d_n_act, float* out_f32, int n_embd, int n_ff, int topk, int n_exp, int total_pairs) {
    int b_tok = (topk > 0) ? (total_pairs / topk) : total_pairs;
    int min_b = rocm_moe_wmma_min_b();
    if (b_tok >= min_b && (n_embd & 63) == 0 && (n_ff & 31) == 0) {
        if (rad_rocm_moe_dn_grouped_wmma(s, w_down_exps, act_q8, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, out_f32, n_embd, n_ff, topk, n_exp, total_pairs, 1) == 0) return 0;
    }
    if (b_tok >= 2 && (n_embd & 3) == 0 && (n_ff >> 5) <= 16) {
        if (rad_rocm_moe_dn_grouped_wmma(s, w_down_exps, act_q8, d_wtop, d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, out_f32, n_embd, n_ff, topk, n_exp, total_pairs, 0) == 0) return 0;
    }
    (void)hipMemsetAsync(out_f32, 0, (size_t)b_tok * (size_t)n_embd * sizeof(float), s);
    int rows_per_blk = ((n_ff >> 5) <= 16) ? 16 : 8;
    int gy = (n_exp < total_pairs) ? n_exp : total_pairs;
    rad_llm_moe_dn_grouped_q4_0_k<<<dim3((n_embd + rows_per_blk - 1) / rows_per_blk, gy), dim3(256), 0, s>>>(
        w_down_exps, reinterpret_cast<const q8_1_blk_qm*>(act_q8), d_wtop,
        d_act_exps, d_exp_offsets, d_exp_pairs, d_n_act, out_f32, n_embd, n_ff, topk);
    return 0;
}

int rad_rocm_ple_register_host(const void* ptr, size_t len, void** out_reg_ptr, void** out_dev_ptr) {
    if (!ptr || len == 0 || !out_reg_ptr || !out_dev_ptr) return 1;
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t base = addr & ~(uintptr_t)4095u;
    size_t off = (size_t)(addr - base);
    size_t reg_len = (len + off + 4095u) & ~(size_t)4095u;
    void* reg_ptr = reinterpret_cast<void*>(base);
    hipError_t e = hipHostRegister(reg_ptr, reg_len, hipHostRegisterMapped | hipHostRegisterReadOnly);
    if (e != hipSuccess) {
        e = hipHostRegister(reg_ptr, reg_len, hipHostRegisterMapped);
    }
    if (e != hipSuccess) return 1;
    void* dptr = nullptr;
    e = hipHostGetDevicePointer(&dptr, reg_ptr, 0);
    if (e != hipSuccess || !dptr) {
        (void)hipHostUnregister(reg_ptr);
        return 1;
    }
    *out_reg_ptr = reg_ptr;
    *out_dev_ptr = reinterpret_cast<uint8_t*>(dptr) + off;
    return 0;
}

void rad_rocm_ple_unregister_host(void* reg_ptr) {
    if (reg_ptr) {
        (void)hipHostUnregister(reg_ptr);
    }
}

int rad_rocm_ple_ngram_gather_gguf(
    hipStream_t s,
    const int* d_tokens,
    const int* d_prev,
    const uint64_t* d_mult,
    const uint64_t* d_voc,
    const uint64_t* d_offs,
    const void* table_dev,
    float* d_dst,
    int b,
    int ngram_size,
    int heads_per_ngram,
    int n_heads,
    int head_dim,
    int eos_token_id,
    int ggml_type,
    uint64_t table_rows,
    uint64_t row_bytes)
{
    if (!d_tokens || !d_prev || !d_mult || !d_voc || !d_offs || !table_dev || !d_dst || b <= 0 || n_heads <= 0 || head_dim <= 0) {
        return 1;
    }
    rad_rocm_invalidate_xi8(d_dst);
    rad_rocm_ple_ngram_gather_gguf_k<<<dim3(n_heads, b), dim3(128), 0, s>>>(
        d_tokens, d_prev, d_mult, d_voc, d_offs,
        reinterpret_cast<const uint8_t*>(table_dev), d_dst,
        b, ngram_size, heads_per_ngram, n_heads, head_dim,
        eos_token_id, ggml_type, table_rows, row_bytes);
    return 0;
}

int rad_llm_ple_dequant_iq4nl_q8(hipStream_t s, const uint8_t* raw, void* q8_out, int dim, int b) {
    if (!raw || !q8_out || dim <= 0 || (dim & 31) != 0 || b <= 0) return 1;
    rad_rocm_invalidate_xi8(q8_out);
    int nblk = dim >> 5;
    rad_llm_ple_dequant_iq4nl_q8_k<<<dim3(nblk, b), dim3(32), 0, s>>>(
        raw, reinterpret_cast<q8_1_blk_qm*>(q8_out), nblk, b);
    return 0;
}

int rad_llm_ple_gate_val(hipStream_t s, const float* key_normed, const float* q_normed, const float* val, float* gv_out, int n_embd, int hc_mult, int b) {
    rad_llm_ple_gate_val_k<<<dim3(hc_mult, b), dim3(256), 0, s>>>(
        key_normed, q_normed, val, gv_out, n_embd, hc_mult, b);
    return 0;
}

extern "C" void rad_rocm_ple_conv_add_fast(hipStream_t s, const float* gv, const float* gv_normed, const float* conv_w, float* conv_state, float* streams, int hc_dim, int kern, int dil, int b);
int rad_llm_ple_conv_add(hipStream_t s, const float* gv, const float* gv_normed, const float* conv_w, float* conv_state, float* streams, int hc_dim, int kern, int dil, int b) {
    if (b >= 32) {
        rad_rocm_ple_conv_add_fast(s, gv, gv_normed, conv_w, conv_state, streams, hc_dim, kern, dil, b);
        return 0;
    }
    rad_llm_ple_conv_add_k<<<dim3((hc_dim + 255) / 256), dim3(256), 0, s>>>(
        gv, gv_normed, conv_w, conv_state, streams, hc_dim, kern, dil, b);
    return 0;
}

int rad_llm_ple_conv_add_tree(hipStream_t s, const float* gv, const float* gv_normed, const float* conv_w, const float* conv_state, const int* d_parent, float* streams, int hc_dim, int kern, int dil, int b) {
    rad_llm_ple_conv_add_tree_k<<<dim3((hc_dim + 255) / 256, b), dim3(256), 0, s>>>(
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
    float* st = conv_states.p[u];
    float xcur = qkv[(size_t)u * conv_dim + c];
    if (d_conv == 4) {
        float4 w4 = reinterpret_cast<const float4*>(conv_w)[c];
        float s0 = st[c];
        float s1 = st[(size_t)conv_dim + c];
        float s2 = st[(size_t)conv_dim * 2u + c];
        float acc = fmaf(s0, w4.x, fmaf(s1, w4.y, fmaf(s2, w4.z, xcur * w4.w)));
        st[c] = s1;
        st[(size_t)conv_dim + c] = s2;
        st[(size_t)conv_dim * 2u + c] = xcur;
        qkv_out[(size_t)u * conv_dim + c] = acc / (1.0f + __expf(-acc));
        return;
    }
    int hist = d_conv - 1;
    const float* cw = conv_w + (size_t)c * d_conv;
    float acc = 0.0f;
    for (int k = 0; k < hist; ++k) {
        acc = fmaf(st[(size_t)k * conv_dim + c], cw[k], acc);
    }
    acc = fmaf(xcur, cw[hist], acc);
    for (int k = 0; k + 1 < hist; ++k) {
        st[(size_t)k * conv_dim + c] = st[(size_t)(k + 1) * conv_dim + c];
    }
    if (hist > 0) st[(size_t)(hist - 1) * conv_dim + c] = xcur;
    qkv_out[(size_t)u * conv_dim + c] = acc / (1.0f + __expf(-acc));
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
    float qq = w_warp_sum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    float kk = w_warp_sum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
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
    float km0 = w_warp_sum32(sr0.x * kv.x + sr0.y * kv.y + sr0.z * kv.z + sr0.w * kv.w);
    float km1 = w_warp_sum32(sr1.x * kv.x + sr1.y * kv.y + sr1.z * kv.z + sr1.w * kv.w);
    float km2 = w_warp_sum32(sr2.x * kv.x + sr2.y * kv.y + sr2.z * kv.z + sr2.w * kv.w);
    float km3 = w_warp_sum32(sr3.x * kv.x + sr3.y * kv.y + sr3.z * kv.z + sr3.w * kv.w);
    float4 v4 = (row0 + 3 < head_dim) ? *reinterpret_cast<const float4*>(vh + row0) : make_float4(vh[row0], vh[r1], vh[r2], vh[r3]);
    float d0 = (v4.x - km0) * bv, d1 = (v4.y - km1) * bv;
    float d2 = (v4.z - km2) * bv, d3 = (v4.w - km3) * bv;
    sr0.x = fmaf(kv.x, d0, sr0.x); sr0.y = fmaf(kv.y, d0, sr0.y); sr0.z = fmaf(kv.z, d0, sr0.z); sr0.w = fmaf(kv.w, d0, sr0.w);
    sr1.x = fmaf(kv.x, d1, sr1.x); sr1.y = fmaf(kv.y, d1, sr1.y); sr1.z = fmaf(kv.z, d1, sr1.z); sr1.w = fmaf(kv.w, d1, sr1.w);
    sr2.x = fmaf(kv.x, d2, sr2.x); sr2.y = fmaf(kv.y, d2, sr2.y); sr2.z = fmaf(kv.z, d2, sr2.z); sr2.w = fmaf(kv.w, d2, sr2.w);
    sr3.x = fmaf(kv.x, d3, sr3.x); sr3.y = fmaf(kv.y, d3, sr3.y); sr3.z = fmaf(kv.z, d3, sr3.z); sr3.w = fmaf(kv.w, d3, sr3.w);
    float y0 = w_warp_sum32(sr0.x * qv.x + sr0.y * qv.y + sr0.z * qv.z + sr0.w * qv.w);
    float y1 = w_warp_sum32(sr1.x * qv.x + sr1.y * qv.y + sr1.z * qv.z + sr1.w * qv.w);
    float y2 = w_warp_sum32(sr2.x * qv.x + sr2.y * qv.y + sr2.z * qv.z + sr2.w * qv.w);
    float y3 = w_warp_sum32(sr3.x * qv.x + sr3.y * qv.y + sr3.z * qv.z + sr3.w * qv.w);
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
    float ss = w_warp_sum32(yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w);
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

int rad_llm_gdn_conv_silu_multi(hipStream_t s, const float* qkv, const float* conv_w, float* const* conv_ptrs, float* qkv_out, int conv_dim, int d_conv, int b) {
    int off = 0;
    while (off < b) {
        int cnt = (b - off > 16) ? 16 : (b - off);
        GdnMultiPtrs16 mp{};
        for (int i = 0; i < cnt; ++i) mp.p[i] = conv_ptrs[off + i];
        rad_llm_gdn_conv_silu_multi_k<<<dim3((conv_dim + 255) / 256, cnt), dim3(256), 0, s>>>(
            qkv + (size_t)off * conv_dim, conv_w, mp, qkv_out + (size_t)off * conv_dim, conv_dim, d_conv, cnt);
        off += cnt;
    }
    return 0;
}

extern "C" int rad_rocm_gdn_recur_norm_gate_multi_128(hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* const* ssm_ptrs, float* out, int n_k_heads, int n_v_heads, int b, float eps);

int rad_llm_gdn_recur_norm_gate_multi(hipStream_t s, const float* qkv_conv, const float* z, const float* alpha, const float* beta, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* const* ssm_ptrs, float* out, int n_k_heads, int n_v_heads, int head_dim, int b, float eps) {
    if (out) rad_rocm_invalidate_xi8(out);
    if (head_dim == 128) {
        rad_rocm_gdn_recur_norm_gate_multi_128(s, qkv_conv, z, alpha, beta, ssm_a, ssm_dt, ssm_norm, ssm_ptrs, out, n_k_heads, n_v_heads, b, eps);
        return 0;
    }
    int nk = n_k_heads < 0 ? -n_k_heads : n_k_heads;
    int conv_dim = nk * head_dim * 2 + n_v_heads * head_dim;
    int v_dim = n_v_heads * head_dim;
    int off = 0;
    while (off < b) {
        int cnt = (b - off > 16) ? 16 : (b - off);
        GdnMultiPtrs16 mp{};
        for (int i = 0; i < cnt; ++i) mp.p[i] = ssm_ptrs[off + i];
        rad_llm_gdn_recur_multi_k<<<dim3((head_dim + 15) / 16, n_v_heads, cnt), dim3(128), 0, s>>>(
            qkv_conv + (size_t)off * conv_dim, alpha + (size_t)off * n_v_heads, beta + (size_t)off * n_v_heads,
            ssm_a, ssm_dt, mp, out + (size_t)off * v_dim, n_k_heads, n_v_heads, head_dim, cnt, fabsf(eps));
        off += cnt;
    }
    rad_llm_gdn_norm_gate_multi_k<<<dim3(n_v_heads, b), dim3(32), 0, s>>>(
        out, z, ssm_norm, n_v_heads, head_dim, b, eps);
    return 0;
}

int rad_llm_ple_conv_commit(hipStream_t s, const float* gv_normed, const int* d_path, float* conv_state, int hc_dim, int hist, int n_acc) {
    rad_llm_ple_conv_commit_k<<<dim3((hc_dim + 255) / 256), dim3(256), 0, s>>>(
        gv_normed, d_path, conv_state, hc_dim, hist, n_acc);
    return 0;
}

extern "C" int rad_rocm_moe_take_pending_slots(const float* out_f32, const __half** slots_out, int* topk_out);

static __device__ __forceinline__ float4 qm_sum_moe_slots4(const __half* __restrict__ slots, int t, int topk, int n_embd, int i4) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t p_base = (size_t)t * (size_t)topk;
    for (int k = 0; k < topk; ++k) {
        uint2 v = reinterpret_cast<const uint2*>(slots + (p_base + (size_t)k) * (size_t)n_embd)[i4];
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
    }
    return make_float4(s0, s1, s2, s3);
}

__global__ void rad_llm_shared_gate_res_hc_inject_k(
    const float* __restrict__ norm_buf, const float* __restrict__ gate_w,
    const float* __restrict__ sh_out, const float* __restrict__ moe_accum,
    const __half* __restrict__ moe_slots, int moe_topk,
    float* __restrict__ streams, const float* __restrict__ inject_g,
    int n_embd, int hc_mult, int b_cnt)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x;
    int n4 = n_embd >> 2;
    const float4* nr4 = reinterpret_cast<const float4*>(norm_buf + (size_t)t * n_embd);
    const float4* gw4 = reinterpret_cast<const float4*>(gate_w);
    const float4* sh4 = reinterpret_cast<const float4*>(sh_out + (size_t)t * n_embd);
    const float4* ma4 = reinterpret_cast<const float4*>(moe_accum + (size_t)t * n_embd);
    __shared__ float sm[8];
    float acc = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 a = nr4[i], b = gw4[i];
        acc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
    }
    float g = 1.0f / (1.0f + __expf(-qm_block_sum256(acc, sm)));
    const float* gs = inject_g + (size_t)t * hc_mult;
    float ig0 = gs[0], ig1 = hc_mult > 1 ? gs[1] : 0.0f, ig2 = hc_mult > 2 ? gs[2] : 0.0f, ig3 = hc_mult > 3 ? gs[3] : 0.0f;
    float* st = streams + (size_t)t * (size_t)(hc_mult * n_embd);
    float4* s0 = reinterpret_cast<float4*>(st);
    float4* s1 = reinterpret_cast<float4*>(st + n_embd);
    float4* s2 = reinterpret_cast<float4*>(st + (size_t)n_embd * 2u);
    float4* s3 = reinterpret_cast<float4*>(st + (size_t)n_embd * 3u);
    for (int i = tid; i < n4; i += 256) {
        float4 shv = sh4[i];
        float4 mav = moe_slots ? qm_sum_moe_slots4(moe_slots, t, moe_topk, n_embd, i) : ma4[i];
        float4 dv = make_float4(fmaf(g, shv.x, mav.x), fmaf(g, shv.y, mav.y), fmaf(g, shv.z, mav.z), fmaf(g, shv.w, mav.w));
        float4 v0 = s0[i]; s0[i] = make_float4(fmaf(ig0, dv.x, v0.x), fmaf(ig0, dv.y, v0.y), fmaf(ig0, dv.z, v0.z), fmaf(ig0, dv.w, v0.w));
        if (hc_mult > 1) { float4 v1 = s1[i]; s1[i] = make_float4(fmaf(ig1, dv.x, v1.x), fmaf(ig1, dv.y, v1.y), fmaf(ig1, dv.z, v1.z), fmaf(ig1, dv.w, v1.w)); }
        if (hc_mult > 2) { float4 v2 = s2[i]; s2[i] = make_float4(fmaf(ig2, dv.x, v2.x), fmaf(ig2, dv.y, v2.y), fmaf(ig2, dv.z, v2.z), fmaf(ig2, dv.w, v2.w)); }
        if (hc_mult > 3) { float4 v3 = s3[i]; s3[i] = make_float4(fmaf(ig3, dv.x, v3.x), fmaf(ig3, dv.y, v3.y), fmaf(ig3, dv.z, v3.z), fmaf(ig3, dv.w, v3.w)); }
    }
}

extern "C" void* rad_rocm_get_hc_streams_bf16(const float* p);

static __device__ __forceinline__ float4 qm_load4_bf16(const uint2* p, int i) {
    uint2 v = p[i];
    return make_float4(
        __uint_as_float((v.x & 0xFFFFu) << 16),
        __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float((v.y & 0xFFFFu) << 16),
        __uint_as_float(v.y & 0xFFFF0000u));
}

static __device__ __forceinline__ void qm_store4_bf16(uint2* p, int i, float4 v) {
    uint32_t ux = __float_as_uint(v.x), uy = __float_as_uint(v.y), uz = __float_as_uint(v.z), uw = __float_as_uint(v.w);
    uint32_t lo = ((ux + 0x7FFFu + ((ux >> 16) & 1u)) >> 16) | (((uy + 0x7FFFu + ((uy >> 16) & 1u)) >> 16) << 16);
    uint32_t hi = ((uz + 0x7FFFu + ((uz >> 16) & 1u)) >> 16) | (((uw + 0x7FFFu + ((uw >> 16) & 1u)) >> 16) << 16);
    p[i] = make_uint2(lo, hi);
}

__global__ void rad_llm_hc4_inject_rmsnorm_q8_k(
    const float* __restrict__ norm_in, const float* __restrict__ gate_w,
    const float* __restrict__ sh_or_delta, const float* __restrict__ moe_accum,
    const __half* __restrict__ moe_slots, int moe_topk,
    float* __restrict__ streams, uint2* __restrict__ streams_bf16, const float* __restrict__ inject_g,
    const float* __restrict__ w_norm, float* __restrict__ norm_buf, q8_1_blk_qm* __restrict__ q8_out,
    int n_embd, int b_cnt, float eps, int write_q8, int with_sh, int norm_bf16)
{
    int t = blockIdx.x;
    if (t >= b_cnt) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n4 = n_embd >> 2;
    __shared__ float sm[4][8];
    float g = 1.0f;
    if (with_sh) {
        const float4* nr4 = reinterpret_cast<const float4*>(norm_in + (size_t)t * n_embd);
        const float4* gw4 = reinterpret_cast<const float4*>(gate_w);
        float gacc = 0.0f;
        for (int i = tid; i < n4; i += 256) {
            float4 a = nr4[i], b = gw4[i];
            gacc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, gacc))));
        }
        g = 1.0f / (1.0f + __expf(-qm_block_sum256(gacc, sm[0])));
    }
    const float4* s04 = reinterpret_cast<const float4*>(sh_or_delta + (size_t)t * n_embd);
    const float4* ma4 = with_sh ? reinterpret_cast<const float4*>(moe_accum + (size_t)t * n_embd) : nullptr;
    const float* igp = inject_g + (size_t)t * 4u;
    size_t st_base = (size_t)t * 4u * (size_t)n_embd;
    size_t st_base4 = (size_t)t * 4u * (size_t)n4;
    if (n4 == 512) {
        int i0 = tid, i1 = tid + 256;
        float4 d0 = s04[i0], d1 = s04[i1];
        if (with_sh) {
            float4 b0 = moe_slots ? qm_sum_moe_slots4(moe_slots, t, moe_topk, 2048, i0) : ma4[i0];
            float4 b1 = moe_slots ? qm_sum_moe_slots4(moe_slots, t, moe_topk, 2048, i1) : ma4[i1];
            d0 = make_float4(fmaf(g, d0.x, b0.x), fmaf(g, d0.y, b0.y), fmaf(g, d0.z, b0.z), fmaf(g, d0.w, b0.w));
            d1 = make_float4(fmaf(g, d1.x, b1.x), fmaf(g, d1.y, b1.y), fmaf(g, d1.z, b1.z), fmaf(g, d1.w, b1.w));
        }
        float4 vr0_0, vr0_1, vr1_0, vr1_1, vr2_0, vr2_1, vr3_0, vr3_1;
        auto do_stream = [&](int m, float4& v0, float4& v1) {
            float ig = igp[m];
            if (streams_bf16 != nullptr) {
                uint2* xb = streams_bf16 + st_base4 + (size_t)m * 512u;
                float4 x0 = qm_load4_bf16(xb, i0), x1 = qm_load4_bf16(xb, i1);
                v0 = make_float4(fmaf(ig, d0.x, x0.x), fmaf(ig, d0.y, x0.y), fmaf(ig, d0.z, x0.z), fmaf(ig, d0.w, x0.w));
                v1 = make_float4(fmaf(ig, d1.x, x1.x), fmaf(ig, d1.y, x1.y), fmaf(ig, d1.z, x1.z), fmaf(ig, d1.w, x1.w));
                qm_store4_bf16(xb, i0, v0);
                qm_store4_bf16(xb, i1, v1);
            } else {
                float4* x4 = reinterpret_cast<float4*>(streams + st_base + (size_t)m * 2048u);
                float4 x0 = x4[i0], x1 = x4[i1];
                v0 = make_float4(fmaf(ig, d0.x, x0.x), fmaf(ig, d0.y, x0.y), fmaf(ig, d0.z, x0.z), fmaf(ig, d0.w, x0.w));
                v1 = make_float4(fmaf(ig, d1.x, x1.x), fmaf(ig, d1.y, x1.y), fmaf(ig, d1.z, x1.z), fmaf(ig, d1.w, x1.w));
                x4[i0] = v0;
                x4[i1] = v1;
            }
            float s = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                      fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));
            float ws = w_warp_sum32(s);
            if (lane == 0) sm[m][wid] = ws;
        };
        do_stream(0, vr0_0, vr0_1);
        do_stream(1, vr1_0, vr1_1);
        do_stream(2, vr2_0, vr2_1);
        do_stream(3, vr3_0, vr3_1);
        __syncthreads();
        auto out_stream = [&](int m, float4 v0, float4 v1) {
            float wv = (lane < 8) ? sm[m][lane] : 0.0f;
            wv += __shfl_xor(wv, 4, 32); wv += __shfl_xor(wv, 2, 32); wv += __shfl_xor(wv, 1, 32);
            float iv = rsqrtf(__shfl(wv, 0, 32) * (1.0f / 2048.0f) + eps);
            const float4* w4 = reinterpret_cast<const float4*>(w_norm + (size_t)m * 2048u);
            float4 w0 = w4[i0], w1 = w4[i1];
            float4 o0 = make_float4(v0.x * iv * w0.x, v0.y * iv * w0.y, v0.z * iv * w0.z, v0.w * iv * w0.w);
            float4 o1 = make_float4(v1.x * iv * w1.x, v1.y * iv * w1.y, v1.z * iv * w1.z, v1.w * iv * w1.w);
            if (norm_bf16) {
                uint2* yb = reinterpret_cast<uint2*>(norm_buf) + st_base4 + (size_t)m * 512u;
                qm_store4_bf16(yb, i0, o0);
                qm_store4_bf16(yb, i1, o1);
            } else {
                float4* y4 = reinterpret_cast<float4*>(norm_buf + st_base + (size_t)m * 2048u);
                y4[i0] = o0;
                y4[i1] = o1;
            }
            if (write_q8 && q8_out) {
                size_t qbase = ((size_t)t * 4u + (size_t)m) * 64u;
                qm_store_q8_1_quad(q8_out + qbase + (i0 >> 3), o0, lane);
                qm_store_q8_1_quad(q8_out + qbase + (i1 >> 3), o1, lane);
            }
        };
        out_stream(0, vr0_0, vr0_1);
        out_stream(1, vr1_0, vr1_1);
        out_stream(2, vr2_0, vr2_1);
        out_stream(3, vr3_0, vr3_1);
        return;
    }
    float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float ig = igp[m];
        if (streams_bf16 != nullptr) {
            uint2* xb = streams_bf16 + st_base4 + (size_t)m * (size_t)n4;
            for (int i = tid; i < n4; i += 256) {
                float4 a = s04[i];
                float4 d = with_sh ? make_float4(fmaf(g, a.x, ma4[i].x), fmaf(g, a.y, ma4[i].y), fmaf(g, a.z, ma4[i].z), fmaf(g, a.w, ma4[i].w)) : a;
                float4 xv = qm_load4_bf16(xb, i);
                float4 v = make_float4(fmaf(ig, d.x, xv.x), fmaf(ig, d.y, xv.y), fmaf(ig, d.z, xv.z), fmaf(ig, d.w, xv.w));
                qm_store4_bf16(xb, i, v);
                ss[m] = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss[m]))));
            }
        } else {
            float4* x4 = reinterpret_cast<float4*>(streams + st_base + (size_t)m * n_embd);
            for (int i = tid; i < n4; i += 256) {
                float4 a = s04[i];
                float4 d = with_sh ? make_float4(fmaf(g, a.x, ma4[i].x), fmaf(g, a.y, ma4[i].y), fmaf(g, a.z, ma4[i].z), fmaf(g, a.w, ma4[i].w)) : a;
                float4 xv = x4[i];
                float4 v = make_float4(fmaf(ig, d.x, xv.x), fmaf(ig, d.y, xv.y), fmaf(ig, d.z, xv.z), fmaf(ig, d.w, xv.w));
                x4[i] = v;
                ss[m] = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss[m]))));
            }
        }
        float ws = w_warp_sum32(ss[m]);
        if (lane == 0) sm[m][wid] = ws;
    }
    __syncthreads();
    float inv[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float wv = (lane < 8) ? sm[m][lane] : 0.0f;
        wv += __shfl_xor(wv, 4, 32); wv += __shfl_xor(wv, 2, 32); wv += __shfl_xor(wv, 1, 32);
        inv[m] = rsqrtf(__shfl(wv, 0, 32) / (float)n_embd + eps);
    }
    size_t nblk = (size_t)(n_embd >> 5);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float4* x4 = reinterpret_cast<const float4*>(streams + st_base + (size_t)m * n_embd);
        const uint2* xb = streams_bf16 ? (streams_bf16 + st_base4 + (size_t)m * (size_t)n4) : nullptr;
        const float4* w4 = reinterpret_cast<const float4*>(w_norm + (size_t)m * n_embd);
        float4* y4 = reinterpret_cast<float4*>(norm_buf + st_base + (size_t)m * n_embd);
        uint2* yb = reinterpret_cast<uint2*>(norm_buf) + st_base4 + (size_t)m * (size_t)n4;
        size_t qbase = ((size_t)t * 4u + m) * nblk;
        float iv = inv[m];
        for (int i = tid; i < n4; i += 256) {
            float4 v = xb ? qm_load4_bf16(xb, i) : x4[i];
            float4 wv = w4[i];
            float4 o = make_float4(v.x * iv * wv.x, v.y * iv * wv.y, v.z * iv * wv.z, v.w * iv * wv.w);
            if (norm_bf16) qm_store4_bf16(yb, i, o);
            else y4[i] = o;
            if (write_q8 && q8_out) qm_store_q8_1_quad(q8_out + qbase + (i >> 3), o, lane);
        }
    }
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
    if (n_embd == 2048) {
        float4* x4 = reinterpret_cast<float4*>(x); const float4* d4 = reinterpret_cast<const float4*>(del);
        const float4* w4 = reinterpret_cast<const float4*>(w); float4* y4 = reinterpret_cast<float4*>(y);
        int i0 = tid, i1 = tid + 256;
        float4 xv0 = x4[i0], dv0 = d4[i0];
        float4 v0 = make_float4(fmaf(ig, dv0.x, xv0.x), fmaf(ig, dv0.y, xv0.y), fmaf(ig, dv0.z, xv0.z), fmaf(ig, dv0.w, xv0.w));
        x4[i0] = v0;
        float4 xv1 = x4[i1], dv1 = d4[i1];
        float4 v1 = make_float4(fmaf(ig, dv1.x, xv1.x), fmaf(ig, dv1.y, xv1.y), fmaf(ig, dv1.z, xv1.z), fmaf(ig, dv1.w, xv1.w));
        x4[i1] = v1;
        ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, ss))));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        float inv = rsqrtf(qm_block_sum256(ss, sm) / 2048.0f + eps);
        size_t qbase = ((size_t)t * hc_mult + m) * 64u;
        float4 wv0 = w4[i0];
        float4 o0 = make_float4(v0.x * inv * wv0.x, v0.y * inv * wv0.y, v0.z * inv * wv0.z, v0.w * inv * wv0.w);
        y4[i0] = o0;
        if (write_q8 && q8_out) qm_store_q8_1_quad(q8_out + qbase + (i0 >> 3), o0, lane);
        float4 wv1 = w4[i1];
        float4 o1 = make_float4(v1.x * inv * wv1.x, v1.y * inv * wv1.y, v1.z * inv * wv1.z, v1.w * inv * wv1.w);
        y4[i1] = o1;
        if (write_q8 && q8_out) qm_store_q8_1_quad(q8_out + qbase + (i1 >> 3), o1, lane);
        return;
    }
    if ((n_embd & 31) == 0 && n_embd <= 4096) {
        int n4 = n_embd >> 2;
        float4* x4 = reinterpret_cast<float4*>(x); const float4* d4 = reinterpret_cast<const float4*>(del);
        const float4* w4 = reinterpret_cast<const float4*>(w); float4* y4 = reinterpret_cast<float4*>(y);
        for (int i = tid; i < n4; i += 256) {
            float4 xv = x4[i], dv = d4[i];
            float4 v = make_float4(fmaf(ig, dv.x, xv.x), fmaf(ig, dv.y, xv.y), fmaf(ig, dv.z, xv.z), fmaf(ig, dv.w, xv.w));
            x4[i] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)n_embd + eps);
        size_t qbase = ((size_t)t * hc_mult + m) * (size_t)(n_embd >> 5);
        for (int i = tid; i < n4; i += 256) {
            float4 v = x4[i], wv = w4[i];
            float4 o = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
            y4[i] = o;
            if (write_q8 && q8_out) qm_store_q8_1_quad(q8_out + qbase + (i >> 3), o, lane);
        }
        return;
    }
    for (int i = tid; i < n_embd; i += 256) { float v = fmaf(ig, del[i], x[i]); x[i] = v; ss = fmaf(v, v, ss); }
    float inv = rsqrtf(qm_block_sum256(ss, sm) / (float)n_embd + eps);
    size_t qbase = ((size_t)t * hc_mult + m) * (size_t)(n_embd >> 5);
    for (int i = tid; i < n_embd; i += 256) {
        float v = x[i] * inv * w[i]; y[i] = v;
        if (write_q8 && q8_out) qm_store_q8_1_warp(q8_out + qbase + (i >> 5), v, lane);
    }
}

__global__ void rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8_k(
    const float* __restrict__ norm_in, const float* __restrict__ gate_w,
    const float* __restrict__ sh_out, const float* __restrict__ moe_accum,
    const __half* __restrict__ moe_slots, int moe_topk,
    float* __restrict__ streams, const float* __restrict__ inject_g,
    const float* __restrict__ w_next, float* __restrict__ next_norm_buf, q8_1_blk_qm* __restrict__ q8_out,
    int n_embd, int hc_mult, int b_cnt, float eps, int write_q8)
{
    int m = blockIdx.x, t = blockIdx.y;
    if (m >= hc_mult || t >= b_cnt) return;
    int tid = threadIdx.x, lane = tid & 31;
    int n4 = n_embd >> 2;
    const float4* nr4 = reinterpret_cast<const float4*>(norm_in + (size_t)t * n_embd);
    const float4* gw4 = reinterpret_cast<const float4*>(gate_w);
    __shared__ float sm_g[8]; __shared__ float sm_s[8];
    float gacc = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 a = nr4[i], b = gw4[i];
        gacc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, gacc))));
    }
    float g = 1.0f / (1.0f + __expf(-qm_block_sum256(gacc, sm_g)));
    float ig = inject_g[(size_t)t * hc_mult + m];
    size_t off = ((size_t)t * hc_mult + m) * n_embd;
    float* x = streams + off; const float* sh = sh_out + (size_t)t * n_embd;
    const float* ma = moe_accum + (size_t)t * n_embd; const float* w = w_next + (size_t)m * n_embd;
    float* y = next_norm_buf + off;
    float ss = 0.0f;
    if (n_embd == 2048) {
        float4* x4 = reinterpret_cast<float4*>(x); const float4* sh4 = reinterpret_cast<const float4*>(sh);
        const float4* ma4 = reinterpret_cast<const float4*>(ma); const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y);
        int i0 = tid, i1 = tid + 256;
        float4 xv0 = x4[i0], sv0 = sh4[i0];
        float4 mv0 = moe_slots ? qm_sum_moe_slots4(moe_slots, t, moe_topk, 2048, i0) : ma4[i0];
        float4 v0 = make_float4(fmaf(ig, fmaf(g, sv0.x, mv0.x), xv0.x), fmaf(ig, fmaf(g, sv0.y, mv0.y), xv0.y), fmaf(ig, fmaf(g, sv0.z, mv0.z), xv0.z), fmaf(ig, fmaf(g, sv0.w, mv0.w), xv0.w));
        x4[i0] = v0;
        float4 xv1 = x4[i1], sv1 = sh4[i1];
        float4 mv1 = moe_slots ? qm_sum_moe_slots4(moe_slots, t, moe_topk, 2048, i1) : ma4[i1];
        float4 v1 = make_float4(fmaf(ig, fmaf(g, sv1.x, mv1.x), xv1.x), fmaf(ig, fmaf(g, sv1.y, mv1.y), xv1.y), fmaf(ig, fmaf(g, sv1.z, mv1.z), xv1.z), fmaf(ig, fmaf(g, sv1.w, mv1.w), xv1.w));
        x4[i1] = v1;
        ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, ss))));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        float inv = rsqrtf(qm_block_sum256(ss, sm_s) / 2048.0f + eps);
        size_t qbase = ((size_t)t * hc_mult + m) * 64u;
        float4 wv0 = w4[i0];
        float4 o0 = make_float4(v0.x * inv * wv0.x, v0.y * inv * wv0.y, v0.z * inv * wv0.z, v0.w * inv * wv0.w);
        y4[i0] = o0;
        if (write_q8 && q8_out) qm_store_q8_1_quad(q8_out + qbase + (i0 >> 3), o0, lane);
        float4 wv1 = w4[i1];
        float4 o1 = make_float4(v1.x * inv * wv1.x, v1.y * inv * wv1.y, v1.z * inv * wv1.z, v1.w * inv * wv1.w);
        y4[i1] = o1;
        if (write_q8 && q8_out) qm_store_q8_1_quad(q8_out + qbase + (i1 >> 3), o1, lane);
        return;
    }
    if ((n_embd & 31) == 0 && n_embd <= 4096) {
        float4* x4 = reinterpret_cast<float4*>(x); const float4* sh4 = reinterpret_cast<const float4*>(sh);
        const float4* ma4 = reinterpret_cast<const float4*>(ma); const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y);
        for (int i = tid; i < n4; i += 256) {
            float4 xv = x4[i], sv = sh4[i];
            float4 mv = moe_slots ? qm_sum_moe_slots4(moe_slots, t, moe_topk, n_embd, i) : ma4[i];
            float4 v = make_float4(fmaf(ig, fmaf(g, sv.x, mv.x), xv.x), fmaf(ig, fmaf(g, sv.y, mv.y), xv.y), fmaf(ig, fmaf(g, sv.z, mv.z), xv.z), fmaf(ig, fmaf(g, sv.w, mv.w), xv.w));
            x4[i] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        float inv = rsqrtf(qm_block_sum256(ss, sm_s) / (float)n_embd + eps);
        size_t qbase = ((size_t)t * hc_mult + m) * (size_t)(n_embd >> 5);
        for (int i = tid; i < n4; i += 256) {
            float4 v = x4[i], wv = w4[i];
            float4 o = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
            y4[i] = o;
            if (write_q8 && q8_out) qm_store_q8_1_quad(q8_out + qbase + (i >> 3), o, lane);
        }
        return;
    }
    for (int i = tid; i < n_embd; i += 256) { float v = fmaf(ig, fmaf(g, sh[i], ma[i]), x[i]); x[i] = v; ss = fmaf(v, v, ss); }
    float inv = rsqrtf(qm_block_sum256(ss, sm_s) / (float)n_embd + eps);
    size_t qbase = ((size_t)t * hc_mult + m) * (size_t)(n_embd >> 5);
    for (int i = tid; i < n_embd; i += 256) {
        float v = x[i] * inv * w[i]; y[i] = v;
        if (write_q8 && q8_out) qm_store_q8_1_warp(q8_out + qbase + (i >> 5), v, lane);
    }
}

int rad_llm_shared_gate_res_hc_inject(hipStream_t s, const float* norm_buf, const float* gate_w, const float* sh_out, const float* moe_accum, float* streams, const float* inject_g, int n_embd, int hc_mult, int b) {
    if ((n_embd & 3) != 0 || hc_mult > 4) return 1;
    const __half* p_slots = nullptr;
    int p_topk = 0;
    rad_rocm_moe_take_pending_slots(moe_accum, &p_slots, &p_topk);
    rad_llm_shared_gate_res_hc_inject_k<<<dim3(b), dim3(256), 0, s>>>(norm_buf, gate_w, sh_out, moe_accum, p_slots, p_topk, streams, inject_g, n_embd, hc_mult, b);
    return 0;
}

int rad_llm_hc_inject_group_rmsnorm_q8(hipStream_t s, float* streams, const float* delta, const float* inject_g, const float* w_norm, float* norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) {
    if (write_q8 && q8_out) rad_rocm_invalidate_xi8(q8_out);
    static int hc4_min_b = -1;
    if (hc4_min_b < 0) {
        const char* ev = getenv("RAD_HC4_MIN_B");
        hc4_min_b = (ev && ev[0]) ? atoi(ev) : 64;
    }
    if (b >= hc4_min_b && hc_mult == 4 && (n_embd & 31) == 0 && n_embd <= 4096) {
        uint2* sb16 = (b >= 64) ? reinterpret_cast<uint2*>(rad_rocm_get_hc_streams_bf16(streams)) : nullptr;
        int nbf16 = (sb16 != nullptr && b >= 64 && (n_embd & 63) == 0 && rad_rocm_w8_is_disabled() == 0) ? 1 : 0;
        rad_rocm_set_hc_norm_bf16(nbf16 ? norm_buf : nullptr);
        rad_llm_hc4_inject_rmsnorm_q8_k<<<dim3(b), dim3(256), 0, s>>>(nullptr, nullptr, delta, nullptr, nullptr, 0, streams, sb16, inject_g, w_norm, norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), n_embd, b, eps, write_q8, 0, nbf16);
        return 0;
    }
    rad_rocm_set_hc_norm_bf16(nullptr);
    rad_llm_hc_inject_group_rmsnorm_q8_k<<<dim3(hc_mult, b), dim3(256), 0, s>>>(streams, delta, inject_g, w_norm, norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), n_embd, hc_mult, b, eps, write_q8);
    return 0;
}

int rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8(hipStream_t s, const float* norm_in, const float* gate_w, const float* sh_out, const float* moe_accum, float* streams, const float* inject_g, const float* w_next, float* next_norm_buf, void* q8_out, int n_embd, int hc_mult, int b, float eps, int write_q8) {
    if ((n_embd & 3) != 0 || hc_mult > 4) return 1;
    if (write_q8 && q8_out) rad_rocm_invalidate_xi8(q8_out);
    const __half* p_slots = nullptr;
    int p_topk = 0;
    rad_rocm_moe_take_pending_slots(moe_accum, &p_slots, &p_topk);
    static int hc4_min_b = -1;
    if (hc4_min_b < 0) {
        const char* ev = getenv("RAD_HC4_MIN_B");
        hc4_min_b = (ev && ev[0]) ? atoi(ev) : 64;
    }
    if (b >= hc4_min_b && hc_mult == 4 && (n_embd & 31) == 0 && n_embd <= 4096) {
        uint2* sb16 = (b >= 64) ? reinterpret_cast<uint2*>(rad_rocm_get_hc_streams_bf16(streams)) : nullptr;
        int nbf16 = (sb16 != nullptr && b >= 64 && (n_embd & 63) == 0 && rad_rocm_w8_is_disabled() == 0) ? 1 : 0;
        rad_rocm_set_hc_norm_bf16(nbf16 ? next_norm_buf : nullptr);
        rad_llm_hc4_inject_rmsnorm_q8_k<<<dim3(b), dim3(256), 0, s>>>(norm_in, gate_w, sh_out, moe_accum, p_slots, p_topk, streams, sb16, inject_g, w_next, next_norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), n_embd, b, eps, write_q8, 1, nbf16);
        return 0;
    }
    rad_rocm_set_hc_norm_bf16(nullptr);
    rad_llm_shared_gate_res_hc_inject_group_rmsnorm_q8_k<<<dim3(hc_mult, b), dim3(256), 0, s>>>(norm_in, gate_w, sh_out, moe_accum, p_slots, p_topk, streams, inject_g, w_next, next_norm_buf, reinterpret_cast<q8_1_blk_qm*>(q8_out), n_embd, hc_mult, b, eps, write_q8);
    return 0;
}

int rad_llm_moe_nvfp4_supported() { return 0; }
int rad_llm_moe_gu_act_nvfp4(hipStream_t, const uint8_t*, const uint8_t*, const float*, const float*, const float*, const int*, void*, int, int, int, int, int) { return 1; }
int rad_llm_moe_dn_nvfp4(hipStream_t, const uint8_t*, const float*, const void*, const int*, const float*, float*, int, int, int, int) { return 1; }
int rad_llm_moe_gu_act_grouped_nvfp4(hipStream_t, const uint8_t*, const uint8_t*, const float*, const float*, const float*, const int*, const int*, const int*, const int*, void*, int, int, int, int, int, int) { return 1; }
int rad_llm_moe_dn_grouped_nvfp4(hipStream_t, const uint8_t*, const float*, const void*, const float*, const int*, const int*, const int*, const int*, float*, int, int, int, int, int) { return 1; }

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
    hipStream_t s, const float* streams, float* h_coeff, const float* hc_base, const float* hc_scale,
    const float* prev_pre, const float* norm_w, float* next_pre, float* norm_out,
    int d, int b, float rms_eps, float hc_eps
) {
    dsv41_mhc_pre_mix_k<<<dim3(b), dim3(256), 0, s>>>(
        streams, h_coeff, hc_base, hc_scale, prev_pre, norm_w, next_pre, norm_out, d, rms_eps, hc_eps);
    return 0;
}

int rad_llm_dsv41_mhc_sinkhorn_mix(
    hipStream_t s, float* streams, float* branch_io, const float* h_coeff,
    int d, int b, int sinkhorn_iters, float hc_eps
) {
    dsv41_mhc_sinkhorn_mix_k<<<dim3((d + 255) / 256, b), dim3(256), 0, s>>>(
        streams, branch_io, h_coeff, d, sinkhorn_iters, hc_eps);
    return 0;
}

int rad_llm_dsv41_engram_gate(
    hipStream_t s, float* streams, const float* kv, const float* gate_w,
    int d, int b, float rms_eps
) {
    dsv41_engram_gate_k<<<dim3(4, b), dim3(256), 0, s>>>(
        streams, kv, gate_w, d, rms_eps);
    return 0;
}

int rad_llm_dsv41_kv_prep(
    hipStream_t s, float* q, const float* kv_in, const float* kv_norm_w, uint16_t* k_local_f16,
    const float* comp_kv_in, const float* comp_gate_in, uint16_t* comp_raw_kv_f16, uint16_t* comp_raw_gate_f16,
    const float* comp_norm_w, uint16_t* comp_kv_f16,
    int n_head, int head_dim, int rope_dim, int start_pos, int b, int raw_ring, int comp_ratio,
    float rope_theta, int yarn_orig, float yarn_factor, float rms_eps
) {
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
    hipStream_t s, const float* q, const uint16_t* k_local_f16, const uint16_t* comp_kv_f16,
    const float* sinks, float* out,
    int n_head, int head_dim, int rope_dim, int start_pos, int b, int raw_ring, int swa_win, int comp_ratio,
    float rope_theta, int yarn_orig, float yarn_factor, float scale
) {
    dsv41_mqa_attn_k<<<dim3(n_head, b), dim3(256), 0, s>>>(
        q, reinterpret_cast<const __half*>(k_local_f16),
        reinterpret_cast<const __half*>(comp_kv_f16),
        sinks, out, n_head, head_dim, rope_dim, start_pos, raw_ring, swa_win, comp_ratio,
        rope_theta, yarn_orig, yarn_factor, scale);
    return 0;
}

}

__global__ void rad_rocm_ple_mix_k(
    const float* __restrict__ d_key,
    float* __restrict__ streams,
    const float* __restrict__ d_val,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ d_gv,
    float* __restrict__ d_gv_norm,
    int n_embd,
    int hc_mult,
    int b_cnt,
    int kern,
    int dil,
    float eps,
    int fuse_conv
) {
    int m = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    if (m >= hc_mult || t >= b_cnt) return;
    int hc_dim = hc_mult * n_embd;
    size_t stream_off = ((size_t)t * hc_mult + m) * n_embd;
    size_t w_off = (size_t)m * n_embd;
    const float* kp = d_key + stream_off;
    float* qp = streams + stream_off;
    const float* vp = d_val + (size_t)t * n_embd;
    const float* nkp = norm_key + w_off;
    const float* nqp = norm_query + w_off;
    const float* ncp = norm_conv + w_off;

    float v_reg[8];
    float q_reg[8];
    bool exact2048 = (n_embd == 2048);
    float ss_k = 0.0f, ss_q = 0.0f, ss_v = 0.0f, raw_dot = 0.0f;
    if (exact2048) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int i = tid + k * 256;
            float kv = kp[i];
            float qv = qp[i];
            float vv = vp[i];
            v_reg[k] = vv;
            q_reg[k] = qv;
            ss_k = fmaf(kv, kv, ss_k);
            ss_q = fmaf(qv, qv, ss_q);
            ss_v = fmaf(vv, vv, ss_v);
            raw_dot = fmaf(kv * nkp[i], qv * nqp[i], raw_dot);
        }
    } else {
        for (int i = tid; i < n_embd; i += 256) {
            float kv = kp[i];
            float qv = qp[i];
            float vv = vp[i];
            ss_k = fmaf(kv, kv, ss_k);
            ss_q = fmaf(qv, qv, ss_q);
            ss_v = fmaf(vv, vv, ss_v);
            raw_dot = fmaf(kv * nkp[i], qv * nqp[i], raw_dot);
        }
    }
    __shared__ float sm[4][8];
    int wid = tid >> 5;
    int lane = tid & 31;
    float wk = w_warp_sum32(ss_k);
    float wq = w_warp_sum32(ss_q);
    float wv = w_warp_sum32(ss_v);
    float wd = w_warp_sum32(raw_dot);
    if (lane == 0) {
        sm[0][wid] = wk;
        sm[1][wid] = wq;
        sm[2][wid] = wv;
        sm[3][wid] = wd;
    }
    __syncthreads();
    __shared__ float sc[2];
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f, tv = 0.0f, td = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tk += sm[0][w];
            tq += sm[1][w];
            tv += sm[2][w];
            td += sm[3][w];
        }
        float inv_e = 1.0f / (float)n_embd;
        float inv_k = rsqrtf(tk * inv_e + eps);
        float inv_q = rsqrtf(tq * inv_e + eps);
        float dot_v = (td * inv_k * inv_q) * rsqrtf((float)n_embd);
        float mag = sqrtf(fmaxf(fabsf(dot_v), 1e-6f));
        float sgn = (dot_v > 0.0f) ? 1.0f : ((dot_v < 0.0f) ? -1.0f : 0.0f);
        float g = 1.0f / (1.0f + __expf(-(sgn * mag)));
        float inv_gv = rsqrtf((g * g * tv) * inv_e + eps);
        sc[0] = g;
        sc[1] = g * inv_gv;
    }
    __syncthreads();
    float g = sc[0];
    float g_scale = sc[1];
    if (fuse_conv != 0 && b_cnt == 1) {
        int hist = (kern - 1) * dil;
        auto do_fuse = [&](int i, float vv, float qv) {
            float gv = g * vv;
            float gvn = vv * g_scale * ncp[i];
            int c = m * n_embd + i;
            const float* cw = conv_w + (size_t)c * kern;
            float acc = gvn * cw[kern - 1];
            for (int k = 0; k + 1 < kern; ++k) {
                int lag = (kern - 1 - k) * dil;
                float hv = conv_state[(size_t)(hist - lag) * hc_dim + c];
                acc = fmaf(hv, cw[k], acc);
            }
            float co = acc / (1.0f + __expf(-acc));
            qp[i] = qv + gv + co;
            for (int h = 0; h + 1 < hist; ++h) {
                conv_state[(size_t)h * hc_dim + c] = conv_state[(size_t)(h + 1) * hc_dim + c];
            }
            if (hist > 0) {
                conv_state[(size_t)(hist - 1) * hc_dim + c] = gvn;
            }
        };
        if (exact2048) {
#pragma unroll
            for (int k = 0; k < 8; ++k) do_fuse(tid + k * 256, v_reg[k], q_reg[k]);
        } else {
            for (int i = tid; i < n_embd; i += 256) do_fuse(i, vp[i], qp[i]);
        }
        return;
    }
    float* gvp = d_gv + stream_off;
    float* gvnp = d_gv_norm + stream_off;
    if (exact2048) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int i = tid + k * 256;
            float vv = v_reg[k];
            gvp[i] = g * vv;
            gvnp[i] = vv * g_scale * ncp[i];
        }
    } else {
        for (int i = tid; i < n_embd; i += 256) {
            float vv = vp[i];
            gvp[i] = g * vv;
            gvnp[i] = vv * g_scale * ncp[i];
        }
    }
}

__global__ void rad_rocm_mtp_anchor_residual_k(
    const float* __restrict__ last_target,
    const float* __restrict__ target_mix,
    const float* __restrict__ head_mix,
    float* __restrict__ out_res,
    int n_embd,
    int hc_mult,
    float strength
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_embd) return;
    float delta = strength * (head_mix[j] - target_mix[j]);
    for (int m = 0; m < hc_mult; ++m) {
        size_t idx = (size_t)m * n_embd + j;
        out_res[idx] = last_target[idx] + delta;
    }
}

__global__ void rad_rocm_moe_gu_act_b1_sh_q4_0_k(
    const uint8_t* __restrict__ w_gate_exps,
    const uint8_t* __restrict__ w_up_exps,
    const q8_1_blk_qm* __restrict__ xq,
    const int* __restrict__ d_itop,
    q8_1_blk_qm* __restrict__ act_q8,
    const uint8_t* __restrict__ sh_w_gate,
    const uint8_t* __restrict__ sh_w_up,
    q8_1_blk_qm* __restrict__ sh_act_q8,
    int n_ff, int k_dim, int topk, int act_kind
) {
    int n_tile = blockIdx.x;
    int slot = blockIdx.y;
    int row_base = n_tile * 32;
    if (row_base >= n_ff || slot > topk) return;
    bool is_sh = (slot == topk);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nblk = k_dim >> 5;
    size_t rbytes = qm_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_ff * rbytes;
    const uint8_t* wg = is_sh ? sh_w_gate : (w_gate_exps + (size_t)d_itop[slot] * ebytes);
    const uint8_t* wu = is_sh ? sh_w_up : (w_up_exps + (size_t)d_itop[slot] * ebytes);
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
    __shared__ q8_1_blk_qm smx[128];
    bool use_smx = (nblk <= 128);
    if (use_smx && tid < nblk) smx[tid] = xq[tid];
    __syncthreads();
    for (int bi = lane; bi < nblk; bi += 32) {
        q8_1_blk_qm xb = use_smx ? smx[bi] : xq[bi];
        uint4 gv[4], uv[4];
        __half gdv[4], udv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            gv[j] = gq[j][bi]; gdv[j] = gd[j][bi];
            uv[j] = uq[j][bi]; udv[j] = ud[j][bi];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ag[j] += qm_dot_q4_soa_q8_1(gv[j], __half2float(gdv[j]), xb);
            au[j] += qm_dot_q4_soa_q8_1(uv[j], __half2float(udv[j]), xb);
        }
    }
    __shared__ float sm_g[32];
    __shared__ float sm_u[32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ag[j] = w_warp_sum32(ag[j]);
        au[j] = w_warp_sum32(au[j]);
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
        q8_1_blk_qm* dst = is_sh ? (sh_act_q8 + n_tile) : (act_q8 + (size_t)slot * ff_nblk + n_tile);
        qm_store_q8_1_warp(dst, y, tid);
    }
}

__global__ void rad_rocm_moe_dn_b1_sh_q4_0_k(
    const uint8_t* __restrict__ w_down_exps,
    const q8_1_blk_qm* __restrict__ act_q8,
    const int* __restrict__ d_itop,
    const float* __restrict__ d_wtop,
    float* __restrict__ out_f32,
    const uint8_t* __restrict__ sh_w_down,
    const q8_1_blk_qm* __restrict__ sh_act_q8,
    float* __restrict__ sh_out_f32,
    int n_embd, int n_ff, int topk
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    bool is_sh = (blockIdx.y != 0);
    int nblk = n_ff >> 5;
    size_t rbytes = qm_q4_soa_row_bytes(nblk);
    size_t ebytes = (size_t)n_embd * rbytes;
    if (nblk <= 16) {
        int tid = threadIdx.x;
        int half_id = lane >> 4;
        int hl = lane & 15;
        int row = blockIdx.x * 16 + wid * 2 + half_id;
        if (is_sh) {
            __shared__ q8_1_blk_qm sm_sh[16];
            if (tid < nblk) sm_sh[tid] = sh_act_q8[tid];
            __syncthreads();
            if (row >= n_embd) return;
            float acc = 0.0f;
            if (hl < nblk) {
                const uint8_t* wr = sh_w_down + (size_t)row * rbytes;
                const uint4* wq = reinterpret_cast<const uint4*>(wr);
                const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
                acc = qm_dot_q4_soa_q8_1(wq[hl], __half2float(wd[hl]), sm_sh[hl]);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
            if (hl == 0) sh_out_f32[row] = acc;
            return;
        }
        __shared__ q8_1_blk_qm sm_act[16 * 16];
        __shared__ int sm_eid[16];
        __shared__ float sm_wt[16];
        bool use_sm = (topk <= 16);
        if (use_sm) {
            if (tid < topk) {
                sm_eid[tid] = d_itop[tid];
                sm_wt[tid] = d_wtop[tid];
            }
            int tot_b = topk * nblk;
            for (int i = tid; i < tot_b; i += 256) sm_act[i] = act_q8[i];
            __syncthreads();
        }
        if (row >= n_embd) return;
        float total = 0.0f;
        uint4 cur_wq = make_uint4(0u, 0u, 0u, 0u);
        __half cur_wd = __float2half(0.0f);
        if (topk > 0 && hl < nblk) {
            int eid0 = use_sm ? sm_eid[0] : d_itop[0];
            const uint8_t* wr0 = w_down_exps + (size_t)eid0 * ebytes + (size_t)row * rbytes;
            cur_wq = reinterpret_cast<const uint4*>(wr0)[hl];
            cur_wd = reinterpret_cast<const __half*>(wr0 + (size_t)nblk * 16u)[hl];
        }
        for (int s = 0; s < topk; ++s) {
            float wt = use_sm ? sm_wt[s] : d_wtop[s];
            uint4 nxt_wq = make_uint4(0u, 0u, 0u, 0u);
            __half nxt_wd = __float2half(0.0f);
            if (s + 1 < topk && hl < nblk) {
                int eidn = use_sm ? sm_eid[s + 1] : d_itop[s + 1];
                const uint8_t* wrn = w_down_exps + (size_t)eidn * ebytes + (size_t)row * rbytes;
                nxt_wq = reinterpret_cast<const uint4*>(wrn)[hl];
                nxt_wd = reinterpret_cast<const __half*>(wrn + (size_t)nblk * 16u)[hl];
            }
            float acc = 0.0f;
            if (hl < nblk) {
                const q8_1_blk_qm xb = use_sm ? sm_act[s * nblk + hl] : act_q8[(size_t)s * nblk + hl];
                acc = qm_dot_q4_soa_q8_1(cur_wq, __half2float(cur_wd), xb);
            }
            cur_wq = nxt_wq;
            cur_wd = nxt_wd;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
            total += wt * acc;
        }
        if (hl == 0) out_f32[row] = total;
        return;
    }
    int row = blockIdx.x * 8 + wid;
    if (row >= n_embd) return;
    if (is_sh) {
        const uint8_t* wr = sh_w_down + (size_t)row * rbytes;
        const uint4* wq = reinterpret_cast<const uint4*>(wr);
        const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
        float acc = 0.0f;
        for (int bi = lane; bi < nblk; bi += 32) {
            acc += qm_dot_q4_soa_q8_1(wq[bi], __half2float(wd[bi]), sh_act_q8[bi]);
        }
        float v = w_warp_sum32(acc);
        if (lane == 0) sh_out_f32[row] = v;
        return;
    }
    float total = 0.0f;
    for (int s = 0; s < topk; ++s) {
        int eid = d_itop[s];
        float wt = d_wtop[s];
        const uint8_t* wr = w_down_exps + (size_t)eid * ebytes + (size_t)row * rbytes;
        const uint4* wq = reinterpret_cast<const uint4*>(wr);
        const __half* wd = reinterpret_cast<const __half*>(wr + (size_t)nblk * 16u);
        const q8_1_blk_qm* xq = act_q8 + (size_t)s * nblk;
        float acc = 0.0f;
        for (int bi = lane; bi < nblk; bi += 32) {
            acc += qm_dot_q4_soa_q8_1(wq[bi], __half2float(wd[bi]), xq[bi]);
        }
        total += wt * w_warp_sum32(acc);
    }
    if (lane == 0) out_f32[row] = total;
}

extern "C" {

int rad_llm_ple_mix(
    hipStream_t s,
    const float* d_key,
    float* streams,
    const float* d_val,
    const float* norm_key,
    const float* norm_query,
    const float* norm_conv,
    const float* conv_w,
    float* conv_state,
    float* d_gv,
    float* d_gv_norm,
    int n_embd,
    int hc_mult,
    int b,
    int kern,
    int dil,
    float eps,
    int fuse_conv
) {
    if (!d_key || !streams || !d_val || !norm_key || !norm_query || !norm_conv || !d_gv || !d_gv_norm) return 1;
    if (n_embd <= 0 || hc_mult <= 0 || b <= 0 || kern <= 0 || kern > 8) return 1;
    if (fuse_conv != 0 && (b != 1 || !conv_w || !conv_state)) return 1;
    rad_rocm_ple_mix_k<<<dim3(hc_mult, b), dim3(256), 0, s>>>(
        d_key, streams, d_val, norm_key, norm_query, norm_conv, conv_w, conv_state, d_gv, d_gv_norm,
        n_embd, hc_mult, b, kern, dil, eps, fuse_conv);
    return 0;
}

int rad_llm_mtp_anchor_residual(
    hipStream_t s,
    const float* last_target,
    const float* target_mix,
    const float* head_mix,
    float* out_res,
    int n_embd,
    int hc_mult,
    float strength
) {
    if (!last_target || !target_mix || !head_mix || !out_res || n_embd <= 0 || hc_mult <= 0) return 1;
    rad_rocm_mtp_anchor_residual_k<<<dim3((n_embd + 255) / 256), dim3(256), 0, s>>>(
        last_target, target_mix, head_mix, out_res, n_embd, hc_mult, strength);
    return 0;
}

int rad_rocm_moe_gu_act_b1_sh_q4_0(
    hipStream_t s,
    const uint8_t* w_gate_exps,
    const uint8_t* w_up_exps,
    const void* xq,
    const int* d_itop,
    void* act_q8,
    int n_ff,
    int n_embd,
    int topk,
    int act_kind,
    const uint8_t* sh_w_gate,
    const uint8_t* sh_w_up,
    void* sh_act_q8
) {
    if (!w_gate_exps || !w_up_exps || !xq || !d_itop || !act_q8 || !sh_w_gate || !sh_w_up || !sh_act_q8) return 1;
    if ((n_ff & 31) != 0 || (n_embd & 31) != 0 || topk <= 0) return 1;
    rad_rocm_moe_gu_act_b1_sh_q4_0_k<<<dim3((n_ff + 31) / 32, topk + 1), dim3(256), 0, s>>>(
        w_gate_exps, w_up_exps, reinterpret_cast<const q8_1_blk_qm*>(xq), d_itop,
        reinterpret_cast<q8_1_blk_qm*>(act_q8), sh_w_gate, sh_w_up,
        reinterpret_cast<q8_1_blk_qm*>(sh_act_q8), n_ff, n_embd, topk, act_kind);
    return 0;
}

int rad_rocm_moe_dn_b1_sh_q4_0(
    hipStream_t s,
    const uint8_t* w_down_exps,
    const void* act_q8,
    const int* d_itop,
    const float* d_wtop,
    float* out_f32,
    int n_embd,
    int n_ff,
    int topk,
    const uint8_t* sh_w_down,
    const void* sh_act_q8,
    float* sh_out_f32
) {
    if (!w_down_exps || !act_q8 || !d_itop || !d_wtop || !out_f32 || !sh_w_down || !sh_act_q8 || !sh_out_f32) return 1;
    if ((n_embd & 31) != 0 || (n_ff & 31) != 0 || topk <= 0) return 1;
    int rows_per_blk = ((n_ff >> 5) <= 16) ? 16 : 8;
    rad_rocm_moe_dn_b1_sh_q4_0_k<<<dim3((n_embd + rows_per_blk - 1) / rows_per_blk, 2), dim3(256), 0, s>>>(
        w_down_exps, reinterpret_cast<const q8_1_blk_qm*>(act_q8), d_itop, d_wtop, out_f32,
        sh_w_down, reinterpret_cast<const q8_1_blk_qm*>(sh_act_q8), sh_out_f32,
        n_embd, n_ff, topk);
    return 0;
}

}
